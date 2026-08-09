/**
 * WebGPU capture backend.
 *
 * The interception model is fundamentally different from WebGL's immediate mode:
 * work is recorded into command encoders and submitted later, so nothing can be
 * read at the moment a draw is issued.
 *
 * Two consequences shape this design:
 *
 *  1. **Descriptors must be patched at creation.** A GPUBuffer without
 *     COPY_SRC can never be read back, and usage is immutable once the
 *     resource exists. So every createBuffer/createTexture call has COPY_SRC
 *     folded into its usage before it reaches the device. Miss this and the
 *     capture is impossible later, not merely degraded.
 *  2. **Readback is deferred and asynchronous.** Buffers referenced by captured
 *     draws are copied into MAP_READ staging buffers after the frame is
 *     submitted, then mapped. MAP_READ may only be combined with COPY_DST, so
 *     the app's own buffer can never be mapped directly.
 *
 * The upside: GPUVertexBufferLayout declares each attribute's format, offset,
 * stride and shader location, so none of WebGL's layout guesswork applies.
 */

import { intercept, override } from '../interceptor.js';
import { log } from '../../shared/log.js';
import { Semantic } from '../../shared/ir.js';
import { decodeVertexAttribute, decodeIndices, topologyToMode, describeFormat } from './formats.js';
import { analyzeWGSL, semanticFromFormat } from './wgsl.js';

const COPY_SRC = 0x0004;          // GPUBufferUsage.COPY_SRC
const MAP_READ = 0x0001;          // GPUBufferUsage.MAP_READ
const COPY_DST = 0x0008;          // GPUBufferUsage.COPY_DST
const TEXTURE_COPY_SRC = 0x0001;  // GPUTextureUsage.COPY_SRC

export class GPURipper {
	constructor(device, { onDrawWhileArmed } = {}) {
		this.device = device;
		this.onDrawWhileArmed = onDrawWhileArmed ?? (() => {});
		this.enabled = true;
		this.armed = false;
		this.capturing = false;
		this.settings = null;

		/** GPURenderPipeline -> { layouts, semantics, topology } */
		this.pipelines = new WeakMap();
		/** GPUShaderModule -> WGSL source */
		this.shaderSource = new WeakMap();
		/** Buffers we could not patch, which will be unreadable. */
		this.unpatched = 0;

		this.draws = [];
		this.stats = { draws: 0, skippedNoLayout: 0, skippedMode: 0 };

		this._installDeviceHooks();
	}

	arm(settings) {
		this.settings = settings;
		this.armed = true;
	}

	cancel() {
		this.armed = false;
		this.capturing = false;
		this.draws = [];
	}

	beginFrame() {
		if (!this.armed || this.capturing) return;
		this.capturing = true;
		this.armed = false;
		this.draws = [];
		this.stats = { draws: 0, skippedNoLayout: 0, skippedMode: 0 };
		log.info('capture', 'WebGPU frame capture started');
	}

	/**
	 * Resolve the frame into meshes. Async, because buffer readback requires a
	 * submit followed by mapAsync.
	 */
	async endFrame() {
		if (!this.capturing) return null;
		this.capturing = false;

		const draws = this.draws;
		this.draws = [];
		if (!draws.length) {
			log.info('capture', 'WebGPU frame contained no capturable draws', this.stats);
			return { draws: [], collector: null, stats: { ...this.stats, unknownAttributes: [] } };
		}

		const needed = new Map(); // GPUBuffer -> byteLength required
		for (const draw of draws) {
			for (const binding of draw.vertexBuffers.values()) {
				const end = binding.offset + binding.size;
				needed.set(binding.buffer, Math.max(needed.get(binding.buffer) ?? 0, end));
			}
			if (draw.indexBuffer) {
				const end = draw.indexBuffer.offset + draw.indexBuffer.size;
				needed.set(draw.indexBuffer.buffer, Math.max(needed.get(draw.indexBuffer.buffer) ?? 0, end));
			}
		}

		const contents = await this._readBuffers(needed);
		const meshes = [];

		for (const draw of draws) {
			const mesh = this._buildMesh(draw, contents);
			if (mesh) meshes.push(mesh);
		}

		log.info('capture', `WebGPU frame produced ${meshes.length} meshes`, this.stats);
		return {
			draws: meshes,
			collector: null,
			stats: { ...this.stats, unknownAttributes: [], texturesRead: 0, texturesSkipped: 0 },
		};
	}

	// -------------------------------------------------------------- readback

	/** Copy each needed buffer into a staging buffer and map it. */
	async _readBuffers(needed) {
		const contents = new Map();
		if (!needed.size) return contents;

		const device = this.device;
		const staging = [];

		let encoder;
		try {
			encoder = device.createCommandEncoder({ label: 'webgl-ripper-readback' });
		} catch (error) {
			log.error('capture', 'could not create readback encoder:', error);
			return contents;
		}

		for (const [buffer, requiredBytes] of needed) {
			// copyBufferToBuffer requires a 4-byte multiple.
			const size = Math.min(buffer.size ?? requiredBytes, Math.ceil(requiredBytes / 4) * 4);
			if (!size) continue;

			if (buffer.usage !== undefined && !(buffer.usage & COPY_SRC)) {
				this.unpatched++;
				log.warn('capture', 'a vertex buffer lacks COPY_SRC and cannot be read; it was created before the hook installed');
				continue;
			}

			try {
				const target = device.createBuffer({
					size,
					usage: MAP_READ | COPY_DST,
					label: 'webgl-ripper-staging',
				});
				encoder.copyBufferToBuffer(buffer, 0, target, 0, size);
				staging.push({ source: buffer, target, size });
			} catch (error) {
				log.debug('capture', 'could not stage a buffer for readback:', error);
			}
		}

		if (!staging.length) return contents;

		try {
			device.queue.submit([encoder.finish()]);
		} catch (error) {
			log.error('capture', 'readback submit failed:', error);
			return contents;
		}

		for (const entry of staging) {
			try {
				await entry.target.mapAsync(1 /* GPUMapMode.READ */);
				// The mapped range is invalidated by unmap, so copy it out.
				contents.set(entry.source, entry.target.getMappedRange().slice(0));
				entry.target.unmap();
			} catch (error) {
				log.debug('capture', 'buffer map failed:', error);
			} finally {
				try { entry.target.destroy(); } catch { /* already gone */ }
			}
		}

		log.debug('capture', `read back ${contents.size}/${needed.size} WebGPU buffers`);
		return contents;
	}

	// ------------------------------------------------------------ assembly

	_buildMesh(draw, contents) {
		const info = this.pipelines.get(draw.pipeline);
		if (!info?.layouts?.length) {
			this.stats.skippedNoLayout++;
			return null;
		}

		const mode = topologyToMode(info.topology);
		if (mode !== 4 && mode !== 5) {
			this.stats.skippedMode++;
			return null;
		}

		let indices = null;
		let first = draw.firstVertex ?? 0;
		let count = draw.vertexCount ?? 0;

		if (draw.indexed && draw.indexBuffer) {
			const buffer = contents.get(draw.indexBuffer.buffer);
			if (!buffer) return null;
			indices = decodeIndices(
				buffer,
				draw.indexBuffer.format,
				draw.indexBuffer.offset + (draw.firstIndex ?? 0) * (draw.indexBuffer.format === 'uint16' ? 2 : 4),
				draw.indexCount ?? 0
			);
			if (!indices?.length) return null;
			first = 0;
			count = indices.reduce((max, v) => (v > max ? v : max), 0) + 1;
		}

		if (count <= 0) return null;

		const attributes = {};
		for (let slot = 0; slot < info.layouts.length; slot++) {
			const layout = info.layouts[slot];
			if (!layout) continue;

			const binding = draw.vertexBuffers.get(slot);
			if (!binding) continue;

			const buffer = contents.get(binding.buffer);
			if (!buffer) continue;

			// The binding's own offset shifts where vertex 0 starts.
			const view = binding.offset
				? buffer.slice(binding.offset)
				: buffer;

			for (const attribute of layout.attributes ?? []) {
				const semantic = info.semantics.get(attribute.shaderLocation)
					?? semanticFromFormat(attribute.format, attribute.shaderLocation);
				if (!semantic || attributes[semantic]) continue;

				const data = decodeVertexAttribute(view, attribute, layout.arrayStride, first, count);
				if (data) attributes[semantic] = data;
			}
		}

		if (!attributes[Semantic.POSITION]) return null;

		this.stats.draws++;
		return {
			mode,
			attributes,
			indices,
			material: null,
			transform: null,
			skin: null,
			instanceCount: draw.instanceCount ?? 1,
			instanceMatrices: null,
			dedupeKey: null,
		};
	}

	// --------------------------------------------------------------- hooks

	_installDeviceHooks() {
		const device = this.device;
		const self = this;

		intercept(device, 'createBuffer', (ctx, [descriptor], original) => {
			// Fold in COPY_SRC before the resource exists; usage is immutable.
			if (descriptor && typeof descriptor.usage === 'number' && !(descriptor.usage & COPY_SRC)) {
				// MAP_READ may only pair with COPY_DST, so leave those alone.
				if (!(descriptor.usage & MAP_READ)) {
					descriptor = { ...descriptor, usage: descriptor.usage | COPY_SRC };
				}
			}
			return override(original.call(ctx, descriptor));
		}, { label: 'GPUDevice.createBuffer' });

		intercept(device, 'createTexture', (ctx, [descriptor], original) => {
			if (descriptor && typeof descriptor.usage === 'number' && !(descriptor.usage & TEXTURE_COPY_SRC)) {
				descriptor = { ...descriptor, usage: descriptor.usage | TEXTURE_COPY_SRC };
			}
			return override(original.call(ctx, descriptor));
		}, { label: 'GPUDevice.createTexture' });

		intercept(device, 'createShaderModule', (ctx, [descriptor], original) => {
			const module = original.call(ctx, descriptor);
			if (descriptor?.code) self.shaderSource.set(module, descriptor.code);
			return override(module);
		}, { label: 'GPUDevice.createShaderModule' });

		const recordPipeline = (pipeline, descriptor) => {
			try {
				const vertex = descriptor?.vertex ?? {};
				const code = vertex.module ? self.shaderSource.get(vertex.module) : null;
				const semantics = code ? analyzeWGSL(code, vertex.entryPoint) : new Map();

				self.pipelines.set(pipeline, {
					layouts: vertex.buffers ?? [],
					semantics,
					topology: descriptor?.primitive?.topology ?? 'triangle-list',
				});

				if (semantics.size) {
					log.debug('geometry', 'WGSL analysis identified locations:', Object.fromEntries(semantics));
				}
			} catch (error) {
				log.debug('hooks', 'could not record pipeline layout:', error);
			}
		};

		intercept(device, 'createRenderPipeline', (ctx, [descriptor], original) => {
			const pipeline = original.call(ctx, descriptor);
			recordPipeline(pipeline, descriptor);
			return override(pipeline);
		}, { label: 'GPUDevice.createRenderPipeline' });

		intercept(device, 'createRenderPipelineAsync', (ctx, [descriptor], original) => {
			const promise = original.call(ctx, descriptor);
			promise.then(pipeline => recordPipeline(pipeline, descriptor)).catch(() => {});
			return override(promise);
		}, { label: 'GPUDevice.createRenderPipelineAsync' });

		intercept(device, 'createCommandEncoder', (ctx, args, original) => {
			const encoder = original.apply(ctx, args);
			self._hookEncoder(encoder);
			return override(encoder);
		}, { label: 'GPUDevice.createCommandEncoder' });

		log.info('hooks', 'attached to a WebGPU device');
	}

	_hookEncoder(encoder) {
		const self = this;
		intercept(encoder, 'beginRenderPass', (ctx, args, original) => {
			const pass = original.apply(ctx, args);
			self._hookRenderPass(pass);
			return override(pass);
		}, { label: 'GPUCommandEncoder.beginRenderPass' });
	}

	_hookRenderPass(pass) {
		const self = this;

		// Per-pass binding state, mirroring what the encoder tracks internally.
		const state = {
			pipeline: null,
			vertexBuffers: new Map(),
			indexBuffer: null,
		};

		intercept(pass, 'setPipeline', (_ctx, [pipeline]) => {
			state.pipeline = pipeline;
		}, { label: 'GPURenderPassEncoder.setPipeline' });

		intercept(pass, 'setVertexBuffer', (_ctx, [slot, buffer, offset, size]) => {
			if (!buffer) { state.vertexBuffers.delete(slot); return; }
			state.vertexBuffers.set(slot, {
				buffer,
				offset: offset ?? 0,
				size: size ?? Math.max(0, (buffer.size ?? 0) - (offset ?? 0)),
			});
		}, { label: 'GPURenderPassEncoder.setVertexBuffer' });

		intercept(pass, 'setIndexBuffer', (_ctx, [buffer, format, offset, size]) => {
			if (!buffer) { state.indexBuffer = null; return; }
			state.indexBuffer = {
				buffer,
				format: format ?? 'uint16',
				offset: offset ?? 0,
				size: size ?? Math.max(0, (buffer.size ?? 0) - (offset ?? 0)),
			};
		}, { label: 'GPURenderPassEncoder.setIndexBuffer' });

		intercept(pass, 'draw', (_ctx, [vertexCount, instanceCount, firstVertex]) => {
			self._record(state, {
				indexed: false,
				vertexCount,
				instanceCount: instanceCount ?? 1,
				firstVertex: firstVertex ?? 0,
			});
		}, { label: 'GPURenderPassEncoder.draw' });

		intercept(pass, 'drawIndexed', (_ctx, [indexCount, instanceCount, firstIndex]) => {
			self._record(state, {
				indexed: true,
				indexCount,
				instanceCount: instanceCount ?? 1,
				firstIndex: firstIndex ?? 0,
			});
		}, { label: 'GPURenderPassEncoder.drawIndexed' });
	}

	_record(state, draw) {
		if (!state.pipeline) return;
		if (!this.capturing) {
			if (this.armed) this.onDrawWhileArmed();
			if (!this.capturing) return;
		}
		if (this.draws.length >= (this.settings?.maxDrawCallsPerCapture ?? 20000)) return;

		this.draws.push({
			pipeline: state.pipeline,
			// Snapshot the bindings: the encoder will keep mutating them.
			vertexBuffers: new Map(state.vertexBuffers),
			indexBuffer: state.indexBuffer ? { ...state.indexBuffer } : null,
			...draw,
		});
	}
}

export { describeFormat };

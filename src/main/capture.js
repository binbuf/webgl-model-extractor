/**
 * Capture orchestration for this frame (document, not animation frame).
 *
 * Owns the trigger, the frame boundary, scene assembly and delivery, and
 * reports progress at every stage. The old design failed silently at four
 * separate points — no ripper in this frame, the app never calling clear, no
 * recognisable attributes, and a blocked multi-file download — all of which
 * looked identical to the user. Every one of those now produces a specific,
 * visible message.
 */

import { Scene, Semantic } from '../shared/ir.js';
import { Stage } from '../shared/protocol.js';
import { log } from '../shared/log.js';
import { getSettings, reportStatus, sendDiagnostics } from './runtime.js';
import { activeRippers, rippers } from './gl/context.js';
import { activeGPURippers, gpuRippers } from './gpu/context.js';
import { encodePNG } from './gl/textures.js';
import { exportGLB } from '../exporters/glb.js';
import { exportOBJ } from '../exporters/obj.js';
import { deliver, buildBasename, formatBytes } from './download.js';

/** How long to wait for an animation frame before falling back. */
const RAF_TIMEOUT_MS = 1500;

export class CaptureController {
	constructor({ onStage } = {}) {
		this.busy = false;
		this.cancelled = false;
		this.pendingResults = [];
		this.expecting = 0;
		this.onStage = onStage ?? (() => {});
		this.frameHookInstalled = false;
		this._fallbackTimer = null;
	}

	// ------------------------------------------------------------- reporting

	setStage(stage, detail = {}) {
		const payload = { stage, ...detail };
		this.onStage(payload);
		reportStatus(payload);
		if (stage === Stage.FAILED) log.error('capture', detail.message ?? 'capture failed');
	}

	// --------------------------------------------------------------- trigger

	trigger() {
		if (this.busy) {
			log.warn('capture', 'a capture is already in progress');
			return;
		}

		const settings = getSettings();
		const live = activeRippers();
		const liveGPU = activeGPURippers();
		const total = live.length + liveGPU.length;

		if (!total) {
			const message = (rippers.length || gpuRippers.length)
				? 'This frame had a graphics context but it has been lost.'
				: 'No WebGL or WebGPU context in this frame. If the 3D view is inside an iframe, the capture must be triggered there.';
			log.warn('capture', message);
			this.setStage(Stage.FAILED, { message, reason: 'no-context' });
			return;
		}

		this.busy = true;
		this.cancelled = false;
		this.pendingResults = [];
		this.expecting = total;

		for (const ripper of live) ripper.arm(settings);
		for (const ripper of liveGPU) ripper.arm(settings);

		const kinds = [
			live.length ? `${live.length} WebGL` : null,
			liveGPU.length ? `${liveGPU.length} WebGPU` : null,
		].filter(Boolean).join(', ');

		this.setStage(Stage.ARMED, {
			message: `Armed on ${kinds} context${total === 1 ? '' : 's'}`,
			contexts: total,
		});

		this._installFrameHook();
		this._armFallback(settings);
	}

	cancel() {
		if (!this.busy) return;
		this.cancelled = true;
		for (const ripper of rippers) ripper.cancel();
		for (const ripper of gpuRippers) ripper.cancel();
		this._clearFallback();
		this.busy = false;
		this.setStage(Stage.CANCELLED, { message: 'Capture cancelled' });
	}

	// --------------------------------------------------------- frame driver

	/**
	 * Delimit frames with requestAnimationFrame. Driving capture off gl.clear
	 * (as the original did) never fires on a viewer that renders once and idles,
	 * which is a large fraction of real model-viewer pages.
	 */
	_installFrameHook() {
		if (this.frameHookInstalled) return;
		this.frameHookInstalled = true;

		const original = window.requestAnimationFrame;
		if (typeof original !== 'function') return;

		let frameOpen = false;
		const controller = this;

		window.requestAnimationFrame = function (callback) {
			return original.call(window, function (timestamp) {
				if (!frameOpen && controller.busy) {
					frameOpen = true;
					controller._beginFrame();
					// All rAF callbacks for one frame run in a single task, so a
					// zero-delay timeout lands after the last of them.
					setTimeout(() => {
						frameOpen = false;
						controller._endFrame();
					}, 0);
				}
				return callback.call(this, timestamp);
			});
		};

		try {
			window.requestAnimationFrame.toString = original.toString.bind(original);
		} catch { /* not critical */ }
	}

	_beginFrame() {
		for (const ripper of activeRippers()) ripper.beginFrame();
		for (const ripper of activeGPURippers()) ripper.beginFrame();
		this.setStage(Stage.CAPTURING, { message: 'Recording draw calls' });
	}

	_endFrame() {
		if (!this.busy || this.cancelled) return;
		this._clearFallback();

		// WebGL readback is synchronous; WebGPU has to submit a copy and await a
		// buffer map, so the two paths are collected differently.
		const results = [];
		for (const ripper of activeRippers()) {
			const result = ripper.endFrame();
			if (result) results.push(result);
		}

		const gpuPending = activeGPURippers()
			.filter(ripper => ripper.capturing)
			.map(ripper => ripper.endFrame());

		if (!results.length && !gpuPending.length) return;

		const collect = gpuPending.length
			? (this.setStage(Stage.READING_BUFFERS, { message: 'Reading GPU buffers' }),
				Promise.all(gpuPending).then(gpuResults => results.concat(gpuResults.filter(Boolean))))
			: Promise.resolve(results);

		collect
			.then(all => this._finish(all))
			.catch(error => {
				log.error('capture', 'capture failed:', error);
				this.busy = false;
				this.setStage(Stage.FAILED, { message: String(error?.message ?? error) });
			});
	}

	/** If the page never schedules an animation frame, say so rather than hanging. */
	_armFallback(settings) {
		this._clearFallback();
		if (settings.frameBoundary === 'clear') return;

		this._fallbackTimer = setTimeout(() => {
			if (!this.busy || this.cancelled) return;

			const anyCapturing = activeRippers().some(r => r.capturing)
				|| activeGPURippers().some(r => r.capturing);
			if (anyCapturing) return;

			const message = 'The page has not drawn a frame since the capture was triggered. Interact with the scene (orbit or move the camera) and try again.';
			log.warn('capture', message);
			for (const ripper of rippers) ripper.cancel();
			for (const ripper of gpuRippers) ripper.cancel();
			this.busy = false;
			this.setStage(Stage.FAILED, { message, reason: 'no-frame' });
		}, RAF_TIMEOUT_MS);
	}

	_clearFallback() {
		if (this._fallbackTimer !== null) {
			clearTimeout(this._fallbackTimer);
			this._fallbackTimer = null;
		}
	}

	// ------------------------------------------------------------- assembly

	async _finish(results) {
		const settings = getSettings();
		const totalDraws = results.reduce((sum, r) => sum + r.draws.length, 0);

		if (!totalDraws) {
			const unknown = [...new Set(results.flatMap(r => r.stats.unknownAttributes))];
			const skippedNoPosition = results.reduce((s, r) => s + r.stats.skippedNoPosition, 0);

			let message = 'The frame contained no capturable geometry.';
			if (unknown.length) {
				message += ` Unidentified vertex attributes: ${unknown.slice(0, 6).join(', ')}.`;
			} else if (skippedNoPosition) {
				message += ` ${skippedNoPosition} draw calls had no identifiable position attribute.`;
			}

			this.busy = false;
			this.setStage(Stage.FAILED, { message, reason: 'no-geometry', unknownAttributes: unknown });
			return;
		}

		this.setStage(Stage.READING_TEXTURES, { message: 'Encoding textures', draws: totalDraws });

		const scene = new Scene();
		const imageIndexByKey = new Map();

		// Textures were read back synchronously during the frame; encoding is
		// deferred to here so it never stalls the page mid-render.
		for (const result of results) {
			for (const entry of result.collector?.entries() ?? []) {
				if (imageIndexByKey.has(entry.key)) continue;
				try {
					const png = await encodePNG(entry.pixels, entry.width, entry.height);
					if (!png) continue;
					const index = scene.addImage({
						name: entry.key,
						mimeType: 'image/png',
						data: png,
						width: entry.width,
						height: entry.height,
						key: entry.key,
					});
					imageIndexByKey.set(entry.key, index);
					if (entry.inferredSize) {
						scene.warn(`texture ${entry.key} used a fallback size of ${entry.width}x${entry.height}`);
					}
				} catch (error) {
					log.warn('textures', `failed to encode ${entry.key}:`, error);
				}
			}
		}

		this.setStage(Stage.BUILDING, { message: 'Building scene' });

		let usedModelViewOnly = false;

		for (const result of results) {
			for (const draw of result.draws) {
				let materialIndex = null;
				if (draw.material) {
					const textures = {};
					for (const [slot, key] of Object.entries(draw.material.textures)) {
						const index = imageIndexByKey.get(key);
						if (index !== undefined) textures[slot] = index;
					}
					if (Object.keys(textures).length) {
						materialIndex = scene.addMaterial({
							name: draw.material.name,
							textures,
							key: draw.material.key,
						});
					}
				}

				let skinIndex = null;
				if (draw.skin?.matrices?.length) {
					skinIndex = scene.addSkin({
						name: `skin_${scene.skins.length}`,
						matrices: draw.skin.matrices,
					});
				}

				const meshIndex = scene.addMesh({
					name: `mesh_${scene.meshes.length}`,
					attributes: draw.attributes,
					indices: draw.indices,
					mode: draw.mode,
					material: materialIndex,
					skin: skinIndex,
					// A skinned mesh's pose is part of its identity, so two draws
					// sharing geometry but not a pose must not be merged.
					dedupeKey: draw.dedupeKey && skinIndex === null ? draw.dedupeKey : null,
				});

				if (draw.instanceMatrices?.length) {
					draw.instanceMatrices.forEach((matrix, i) => {
						scene.addNode({ name: `instance_${meshIndex}_${i}`, mesh: meshIndex, matrix });
					});
				} else {
					let matrix = null;
					if (draw.transform) {
						matrix = draw.transform.matrix;
						if (draw.transform.isModelView) usedModelViewOnly = true;
					}
					scene.addNode({ name: `object_${scene.nodes.length}`, mesh: meshIndex, matrix });
				}
			}
		}

		if (usedModelViewOnly) {
			scene.warn('some objects were placed using a modelView matrix, so the scene is oriented in camera space');
			log.info('capture', 'only a modelView matrix was available; the scene is in camera space');
		}

		if (scene.isEmpty()) {
			this.busy = false;
			this.setStage(Stage.FAILED, { message: 'Scene assembly produced no meshes.', reason: 'empty-scene' });
			return;
		}

		const stats = scene.stats;
		log.info('export', 'scene assembled', stats);

		this.setStage(Stage.ENCODING, { message: 'Encoding file', stats });

		const basename = buildBasename(settings);
		const exported = settings.exportFormat === 'obj'
			? exportOBJ(scene, { basename })
			: exportGLB(scene, { basename });

		this.setStage(Stage.DOWNLOADING, { message: 'Preparing download', stats });

		const { filename, bytes } = await deliver(exported.files, settings, basename);

		this.busy = false;
		this.setStage(Stage.DONE, {
			message: `Saved ${filename} (${formatBytes(bytes)})`,
			filename,
			bytes,
			stats,
			warnings: scene.warnings,
		});

		sendDiagnostics(log.dump({ filename, ...stats }));
	}
}

export { Semantic };

/**
 * Per-context capture.
 *
 * One instance wraps one WebGLRenderingContext / WebGL2RenderingContext. It
 * shadows the state it needs, and while armed it turns each draw call into a
 * mesh in the shared Scene IR.
 */

import { interceptAll, override } from '../interceptor.js';
import { log } from '../../shared/log.js';
import { Semantic, PrimitiveMode } from '../../shared/ir.js';
import { GLState } from './state.js';
import { TextureReader } from './textures.js';
import { TextureCollector, extractMaterial } from './materials.js';
import { extractAttribute, extractIndices, maxIndex, GLType, GL_TYPE_NAMES, decodeOctahedralNormals, compactIndexedMesh } from './geometry.js';
import { analyzeShaders, resolveSemantic, findPositionDecode, choosePositionFallback, findDecodeByName } from './semantics.js';
import { readBoneMatrices, compactSkin } from './skinning.js';
import { ShaderCapture } from './transformfeedback.js';

/** Loggable view of an attribute resolution; the raw entry holds typed arrays. */
function summarise(entry) {
	return {
		name: entry.name,
		loc: entry.loc,
		semantic: entry.semantic ?? 'unresolved',
		tier: entry.tier,
		components: entry.components,
		glType: entry.glType,
		normalized: entry.normalized,
	};
}

/** Uniform names that carry an object's world transform, by engine convention. */
const MODEL_MATRIX_NAMES = new Set([
	'modelmatrix', 'model', 'umodelmatrix', 'u_model', 'world', 'worldmatrix',
	'matrix_model', 'uworld', 'objectmatrix', 'mmatrix',
]);

/** three.js exposes view*model rather than model; usable only with the view inverse. */
const MODEL_VIEW_NAMES = new Set(['modelviewmatrix', 'umodelviewmatrix', 'mvmatrix', 'modelview']);

/**
 * Ceiling on the vertex count a single draw may imply. Indices that decode to
 * something larger mean the index buffer was misread, and continuing would
 * allocate hundreds of megabytes to build a mesh of noise.
 */
const MAX_PLAUSIBLE_VERTICES = 8_000_000;

/** vec2/vec3/vec4, mat3, mat4 — anything that could carry a transform or decode. */
const TRANSFORM_UNIFORM_TYPES = new Set([0x8b50, 0x8b51, 0x8b52, 0x8b5b, 0x8b5c]);

export class GLRipper {
	constructor(gl, isWebGL2, { onFrameCaptured, onDrawWhileArmed } = {}) {
		this.gl = gl;
		this.isWebGL2 = isWebGL2;
		this.state = new GLState(gl, isWebGL2);
		this.reader = new TextureReader(gl, isWebGL2);
		this.onFrameCaptured = onFrameCaptured ?? (() => {});
		this.onDrawWhileArmed = onDrawWhileArmed ?? (() => {});

		this.enabled = true;
		this.armed = false;
		this.capturing = false;

		/** Draws collected for the frame in progress. */
		this.draws = [];
		this.collector = null;
		this.settings = null;

		/** Per-frame buffer read cache; getBufferSubData stalls the pipeline. */
		this.bufferCache = new Map();
		/** WebGLProgram -> reflection + shader semantics. */
		this.programInfo = new WeakMap();
		/** WebGLProgram -> resolved sampler uniform locations. */
		this.samplerCache = new WeakMap();
		/** Runs the page's own vertex shader to capture what it computes. */
		this.shaderCapture = isWebGL2 ? new ShaderCapture(gl, this.state) : null;

		this.clearCount = 0;
		this.captureMs = 0;
		this.stats = {
			draws: 0, skippedNoPosition: 0, skippedMode: 0, skippedScreenSpace: 0,
			skippedImplausible: 0, decodedDraws: 0, shaderCaptured: 0, unknownAttributes: new Set(),
			attributesDisabled: new Set(), attributesWithoutBuffer: new Set(),
			attributesUnreadable: new Set(), semanticsCaptured: new Set(),
			misresolved: new Set(), positionFallbacks: new Set(), verticesCompacted: 0,
		};

		this._install();
	}

	// ------------------------------------------------------------ lifecycle

	arm(settings) {
		this.settings = settings;
		this.armed = true;
		this.clearCount = 0;
		log.trace('capture', 'ripper armed');
	}

	cancel() {
		this.armed = false;
		this.capturing = false;
		this.draws = [];
		this.bufferCache.clear();
		this.collector = null;
	}

	beginFrame() {
		if (!this.armed || this.capturing) return;
		this.capturing = true;
		this.armed = false;
		this.draws = [];
		this.bufferCache.clear();
		this.collector = new TextureCollector(this.gl, this.state, this.reader, this.settings);
		this.captureMs = 0;
		this.state.attribFastPath = 0;
		this.state.attribSlowPath = 0;
		this.stats = {
			draws: 0, skippedNoPosition: 0, skippedMode: 0, skippedScreenSpace: 0,
			skippedImplausible: 0, decodedDraws: 0, shaderCaptured: 0, unknownAttributes: new Set(),
			attributesDisabled: new Set(), attributesWithoutBuffer: new Set(),
			attributesUnreadable: new Set(), semanticsCaptured: new Set(),
			misresolved: new Set(), positionFallbacks: new Set(), verticesCompacted: 0,
		};
		// Trace, not info: an armed capture re-opens a frame on every animation
		// frame until one produces draws, so at info this alone evicted the entire
		// diagnostic ring within seconds on an idle page.
		log.trace('capture', 'frame capture started');
	}

	endFrame() {
		if (!this.capturing) return null;
		this.capturing = false;

		const result = {
			draws: this.draws,
			collector: this.collector,
			stats: {
				...this.stats,
				unknownAttributes: [...this.stats.unknownAttributes],
				semanticsCaptured: [...this.stats.semanticsCaptured],
				attributesDisabled: [...this.stats.attributesDisabled],
				attributesWithoutBuffer: [...this.stats.attributesWithoutBuffer],
				attributesUnreadable: [...this.stats.attributesUnreadable],
				misresolved: [...this.stats.misresolved],
				positionFallbacks: [...this.stats.positionFallbacks],
				texturesPending: this.collector?.pendingCount ?? 0,
				texturesSkipped: this.collector?.skipped ?? 0,
				samplersWithoutTexture: this.collector?.samplersWithoutTexture ?? 0,
				// Where the frame went. If captureMs is large, the freeze is
				// draw-time work; if it is small, the cost is downstream.
				captureMs: Math.round(this.captureMs),
				buffersRead: this.bufferCache.size,
				attribFastPath: this.state.attribFastPath,
				attribSlowPath: this.state.attribSlowPath,
				shaderCaptured: this.stats.shaderCaptured,
			},
		};

		this.draws = [];
		this.bufferCache.clear();
		this.collector = null;

		// Same reasoning: a frame that captured nothing is the common case while
		// waiting, and only the one that did is worth keeping.
		if (result.draws.length) {
			log.info('capture', `frame capture finished: ${result.draws.length} usable draws`, result.stats);
		} else {
			log.trace('capture', 'frame capture finished with no draws', result.stats);
		}
		this.onFrameCaptured(result, this);
		return result;
	}

	// -------------------------------------------------------------- helpers

	_readBuffer(buffer) {
		if (!buffer) return null;
		if (this.bufferCache.has(buffer)) return this.bufferCache.get(buffer);
		const data = this.state.readBuffer(buffer);
		this.bufferCache.set(buffer, data);
		return data;
	}

	/** Reflect a program once and cache: attributes, uniforms, shader semantics. */
	_getProgramInfo(program) {
		let info = this.programInfo.get(program);
		if (info) return info;

		const gl = this.gl;
		const attributes = [];
		const uniforms = [];

		try {
			const attributeCount = gl.getProgramParameter(program, gl.ACTIVE_ATTRIBUTES) ?? 0;
			for (let i = 0; i < attributeCount; i++) {
				const active = gl.getActiveAttrib(program, i);
				if (!active) continue;
				const loc = gl.getAttribLocation(program, active.name);
				if (loc < 0) continue;
				attributes.push({ name: active.name, loc, size: active.size, type: active.type });
			}

			const uniformCount = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS) ?? 0;
			for (let i = 0; i < uniformCount; i++) {
				const active = gl.getActiveUniform(program, i);
				if (!active) continue;
				uniforms.push({ name: active.name, size: active.size, type: active.type });
			}
		} catch (error) {
			log.debug('geometry', 'program reflection failed:', error);
		}

		const sources = this.state.getProgramSources(program);
		const semantics = analyzeShaders(sources);

		// Quantized meshes are reconstructed in the shader as scale * v + offset.
		// Find those uniforms so the exported positions are decoded rather than
		// left in their packed integer space.
		const vectorUniforms = new Set(
			uniforms.filter(u => u.type === gl.FLOAT_VEC3 || u.type === gl.FLOAT_VEC4)
				.map(u => u.name.replace(/\[\d*\]$/, ''))
		);
		// Dataflow first; names only when there is no source to read.
		const decodeNames = findPositionDecode(sources?.vertex, vectorUniforms)
			?? findDecodeByName(vectorUniforms);
		let decode = null;
		if (decodeNames) {
			try {
				decode = {
					scale: gl.getUniformLocation(program, decodeNames.scale),
					offset: gl.getUniformLocation(program, decodeNames.offset),
					names: decodeNames,
				};
				log.info('geometry', `position decode found: value * ${decodeNames.scale} + ${decodeNames.offset}`);
			} catch (error) {
				log.debug('geometry', 'could not locate decode uniforms:', error);
			}
		}

		if (semantics.size) {
			log.debug('geometry', 'shader analysis identified:', Object.fromEntries(semantics));
		} else if (sources?.vertex) {
			log.debug('geometry', 'shader analysis found nothing; falling back to heuristics');
		} else {
			// Losing the source costs all three of the things that make a capture
			// work — tier-1 semantics, shader capture and quantization decode — and
			// it used to log nothing at all, so a program that fell back to pure
			// guesswork was indistinguishable from one that did not need to.
			log.warn('geometry', 'no vertex shader source for this program; tier-1 semantics, shader capture and decode detection are all unavailable', {
				attributes: attributes.map(a => a.name),
				uniformNames: uniforms.map(u => u.name).slice(0, 40),
			});
		}

		info = { attributes, uniforms, semantics, decode };
		this.programInfo.set(program, info);
		return info;
	}

	/**
	 * Expand quantized positions in place: value * scale + offset.
	 *
	 * Only the first three components are touched; a packed position is often
	 * stored as four normalized shorts whose w carries no spatial meaning.
	 */
	_applyPositionDecode(program, decode, position) {
		const gl = this.gl;
		let scale;
		let offset;

		try {
			scale = decode.scale ? gl.getUniform(program, decode.scale) : null;
			offset = decode.offset ? gl.getUniform(program, decode.offset) : null;
		} catch (error) {
			log.debug('geometry', 'could not read decode uniforms:', error);
			return;
		}

		if (!scale || !offset || scale.length < 3 || offset.length < 3) return;

		const array = position.array;
		const stride = position.components || 3;
		for (let i = 0; i + 2 < array.length; i += stride) {
			array[i] = array[i] * scale[0] + offset[0];
			array[i + 1] = array[i + 1] * scale[1] + offset[1];
			array[i + 2] = array[i + 2] * scale[2] + offset[2];
		}

		this.stats.decodedDraws++;
		log.trace('geometry', `decoded positions with scale ${Array.from(scale).slice(0, 3)} offset ${Array.from(offset).slice(0, 3)}`);
	}

	/** Look for a world-transform uniform to use as the node matrix. */
	_readModelMatrix(program, uniforms) {
		const gl = this.gl;
		for (const uniform of uniforms) {
			if (uniform.type !== gl.FLOAT_MAT4) continue;
			const normalized = uniform.name.toLowerCase().replace(/\[\d*\]$/, '');
			const isModel = MODEL_MATRIX_NAMES.has(normalized);
			const isModelView = MODEL_VIEW_NAMES.has(normalized);
			if (!isModel && !isModelView) continue;

			try {
				const location = gl.getUniformLocation(program, uniform.name);
				if (!location) continue;
				const value = gl.getUniform(program, location);
				if (!value || value.length !== 16) continue;
				// A modelView matrix places geometry in camera space, which is not
				// what we want; only use it when nothing better is available.
				return { matrix: Array.from(value), isModelView };
			} catch { /* uniform not readable */ }
		}
		return null;
	}

	// ---------------------------------------------------------- draw capture

	_capture(draw) {
		if (!this.capturing) {
			if (this.armed) this.onDrawWhileArmed();
			if (!this.capturing) return;
		}
		// Draw-time work happens inside the page's own frame callback, so its
		// cost is the page's frame time. Measured so a slow capture reports
		// where the time went instead of just feeling frozen.
		const started = performance.now();
		try {
			this._captureInner(draw);
		} finally {
			this.captureMs += performance.now() - started;
		}
	}

	_captureInner({ mode, first, count, indexType, indexByteOffset, instanceCount }) {
		if (!this.capturing) {
			// A draw arriving while armed means the page is rendering by some
			// route our frame hook did not see. Open the frame here so this draw
			// is still captured rather than waiting for a callback that may never
			// route through us.
			if (this.armed) this.onDrawWhileArmed();
			if (!this.capturing) return;
		}
		if (this.draws.length >= (this.settings?.maxDrawCallsPerCapture ?? 20000)) return;

		const gl = this.gl;

		switch (mode) {
			case PrimitiveMode.TRIANGLES:
			case PrimitiveMode.TRIANGLE_STRIP:
			case PrimitiveMode.TRIANGLE_FAN:
				break;
			default:
				this.stats.skippedMode++;
				log.trace('geometry', 'skipping non-triangle draw mode', mode);
				return;
		}

		const program = gl.getParameter(gl.CURRENT_PROGRAM);
		if (!program) return;

		const info = this._getProgramInfo(program);
		if (!info.attributes.length) return;

		// --- indices ------------------------------------------------------
		let indices = null;
		let vertexFirst = first ?? 0;
		let vertexCount = count ?? 0;

		// Identity, not shape: two meshes sharing a vertex layout are still two
		// meshes. Keying on counts alone merged them into one.
		const dedupeParts = [mode];
		/**
		 * Identity of the geometry alone, independent of the program that drew it,
		 * so a depth prepass and the shaded pass over one mesh can be recognised as
		 * the same object. It must still name the *vertex* buffer: two different
		 * meshes drawn through one shared index buffer are not the same geometry,
		 * and keying on indices alone merged them.
		 */
		let indexKey = null;
		let positionKey = null;

		if (indexType !== undefined && indexType !== null) {
			const indexBuffer = gl.getParameter(gl.ELEMENT_ARRAY_BUFFER_BINDING);
			const indexData = this._readBuffer(indexBuffer);
			if (!indexData) {
				log.debug('geometry', 'indexed draw with unreadable element buffer');
				return;
			}
			indices = extractIndices(indexData, indexType, indexByteOffset ?? 0, count);
			if (!indices || !indices.length) return;
			vertexFirst = 0;
			vertexCount = maxIndex(indices) + 1;

			if (vertexCount > MAX_PLAUSIBLE_VERTICES) {
				log.warn('geometry', `discarding a draw whose indices reach vertex ${vertexCount}; the index buffer did not read cleanly`);
				this.stats.skippedImplausible++;
				return;
			}

			dedupeParts.push(`i:${this.state.bufferId(indexBuffer)}:${indexByteOffset ?? 0}:${count}:${indexType}`);
			indexKey = `i:${this.state.bufferId(indexBuffer)}:${indexByteOffset ?? 0}:${count}:${indexType}`;
		} else {
			dedupeParts.push(`a:${vertexFirst}:${vertexCount}`);
			indexKey = `a:${vertexFirst}:${vertexCount}`;
		}

		if (vertexCount <= 0) return;

		// --- vertex attributes --------------------------------------------
		const attributes = {};
		const sourceTypes = {};
		const instanceAttributes = [];
		/** Per-attribute resolution, kept so a "no position" draw can explain itself. */
		const resolution = [];

		for (const attribute of info.attributes) {
			const live = this.state.getAttribState(attribute.loc);

			// Silently skipping these hid a missing UV set entirely: the export
			// simply had no TEXCOORD_0 and nothing said why. An attribute the
			// shader declares but that carries no buffer is worth reporting.
			if (!live) {
				this.stats.attributesUnreadable.add(attribute.name);
				continue;
			}
			if (!live.enabled) {
				this.stats.attributesDisabled.add(attribute.name);
				continue;
			}
			if (!live.buffer) {
				this.stats.attributesWithoutBuffer.add(attribute.name);
				continue;
			}

			if (live.divisor > 0) {
				instanceAttributes.push({ attribute, live });
				continue;
			}

			const buffer = this._readBuffer(live.buffer);
			if (!buffer) continue;

			const data = extractAttribute(buffer, live, vertexFirst, vertexCount);
			if (!data) continue;

			const { semantic, tier } = resolveSemantic(attribute.name, info.semantics, data, live);

			resolution.push({
				name: attribute.name,
				loc: attribute.loc,
				semantic: semantic ?? null,
				tier,
				components: live.size,
				glType: GL_TYPE_NAMES[live.type] ?? live.type,
				normalized: Boolean(live.normalized),
				data,
				live,
			});

			if (!semantic) {
				this.stats.unknownAttributes.add(attribute.name);
				log.trace('geometry', `unidentified attribute "${attribute.name}" (${live.size} x type ${live.type})`);
				continue;
			}
			if (attributes[semantic]) continue;

			// A two-component normal is octahedron-encoded, not a direction; it has
			// to be expanded before anything downstream can use it.
			attributes[semantic] = semantic === Semantic.NORMAL && data.components === 2
				? decodeOctahedralNormals(data)
				: data;
			if (semantic === Semantic.POSITION) {
				positionKey = `${this.state.bufferId(live.buffer)}:${live.offset}:${live.stride}:${live.type}`;
			}
			this.stats.semanticsCaptured.add(semantic);
			sourceTypes[semantic] = {
				glType: live.type,
				normalized: Boolean(live.normalized),
				components: live.size,
				stride: live.stride,
			};
			dedupeParts.push(
				`${semantic}:${this.state.bufferId(live.buffer)}:${live.offset}:${live.stride}:${live.type}`
			);

			if (tier > 1) {
				log.trace('geometry', `"${attribute.name}" resolved to ${semantic} via tier ${tier}`);
			}
		}

		let position = attributes[Semantic.POSITION];

		if (!position) {
			// Rather than discard the draw, take the most position-like attribute
			// there is. A wrong guess is no worse than the alternative, which is
			// losing the mesh, its UVs and its material outright.
			const fallback = choosePositionFallback(resolution);
			if (fallback) {
				if (fallback.semantic) delete attributes[fallback.semantic];
				attributes[Semantic.POSITION] = fallback.data;
				sourceTypes[Semantic.POSITION] = {
					glType: fallback.live.type,
					normalized: Boolean(fallback.live.normalized),
					components: fallback.live.size,
					stride: fallback.live.stride,
				};
				position = fallback.data;
				positionKey = `${this.state.bufferId(fallback.live.buffer)}:${fallback.live.offset}:${fallback.live.stride}:${fallback.live.type}`;
				this.stats.positionFallbacks.add(`${fallback.name} (was ${fallback.semantic ?? 'unresolved'})`);
				log.warn('geometry', `no attribute resolved to POSITION; using "${fallback.name}" instead`, resolution.map(summarise));
			}
		}

		if (!position) {
			this.stats.skippedNoPosition++;
			// The interesting case is not "nothing resolved" — that is already
			// counted as an unknown attribute — but "everything resolved, just
			// never to POSITION", which is what happens when a quantized position
			// is mistaken for something else. Without this the draw vanishes with
			// no trace of what it looked like.
			for (const entry of resolution) this.stats.misresolved.add(`${entry.name}->${entry.semantic ?? 'unresolved'}`);
			log.debug('geometry', 'draw skipped: no attribute resolved to POSITION', resolution.map(summarise));
			return;
		}

		// A two-component position is a screen-space quad, not model geometry:
		// post-processing passes (TAA, tonemapping, bloom, SSAO) draw a triangle
		// or quad in NDC with a vec2 attribute. Capturing those stacks the
		// compositor's internals into the scene and can easily outnumber the
		// real meshes, which is exactly what made a Sketchfab rip unreadable.
		if (position.components < 3) {
			this.stats.skippedScreenSpace++;
			log.trace('geometry', `skipping a screen-space pass (${position.components}-component position)`);
			return;
		}

		// --- shader capture --------------------------------------------------
		// Re-run the page's own vertex shader and take what it computes, rather
		// than reproducing its arithmetic ourselves. Whatever the shader does to
		// the raw attribute — quantization decode, skinning, deformation — is
		// already applied in the result.
		let shaderResult = null;
		if (this.shaderCapture && this.settings?.shaderCapture !== false) {
			// The same vertex range the attributes were read from, so the captured
			// positions line up one-to-one with them and with the index buffer.
			shaderResult = this.shaderCapture.capture({
				realProgram: program,
				sources: this.state.getProgramSources(program),
				uniforms: info.uniforms,
				attributes: info.attributes,
				first: vertexFirst,
				count: vertexCount,
			});
		}

		let dedupeKey = this.settings?.dedupeMeshes ? dedupeParts.join('|') : null;
		let shaderTransform = null;

		if (shaderResult) {
			attributes[Semantic.POSITION] = {
				array: shaderResult.positions,
				components: 3,
			};
			// Captured positions depend on this draw's uniforms, not only on its
			// buffers, so two draws sharing geometry are no longer necessarily
			// the same mesh.
			dedupeKey = null;
			shaderTransform = shaderResult.viewMatrix
				? { matrix: shaderResult.viewMatrix, isModelView: !shaderResult.isModel }
				: null;

			this.stats.shaderCaptured++;
		}

		// --- quantization decode --------------------------------------------
		// The shader reconstructs packed positions as value * scale + offset.
		// The uniforms change per mesh, so they are read per draw rather than
		// cached with the program.
		// Only needed when the shader was not run for us; if it was, the decode
		// is already baked into the captured positions.
		if (info.decode && !shaderResult) {
			this._applyPositionDecode(program, info.decode, position);
		}

		// --- material ------------------------------------------------------
		let material = null;
		if (this.settings?.captureTextures && this.collector) {
			material = extractMaterial(gl, this.state, program, info.uniforms, this.collector, this.samplerCache);
		}

		// --- transform -----------------------------------------------------
		let transform = null;
		if (this.settings?.preserveTransforms) {
			// Shader capture neutralised the camera to get object-space positions,
			// so the matrix it set aside is the one that places this object.
			transform = shaderTransform ?? this._readModelMatrix(program, info.uniforms);
		}

		// --- skinning ------------------------------------------------------
		let skin = null;
		if (this.settings?.captureSkinning && attributes[Semantic.JOINTS_0]) {
			const bones = readBoneMatrices(gl, program, info.uniforms);
			if (bones) {
				const compacted = compactSkin(bones.matrices, attributes[Semantic.JOINTS_0]);
				if (compacted) {
					// Rewrite joint indices to match the compacted joint list.
					attributes[Semantic.JOINTS_0] = {
						array: compacted.remapped,
						components: attributes[Semantic.JOINTS_0].components,
					};
					skin = { matrices: compacted.matrices, uniform: bones.uniform };
				}
			}
		}

		// --- instancing ----------------------------------------------------
		let instanceMatrices = null;
		if (this.settings?.captureInstances && instanceCount > 1 && instanceAttributes.length) {
			instanceMatrices = this._readInstanceTransforms(instanceAttributes, instanceCount);
		}

		// Trim vertices this draw never references before anything downstream has
		// to carry them.
		const compacted = compactIndexedMesh(attributes, indices);
		if (compacted.removed) this.stats.verticesCompacted += compacted.removed;

		this.stats.draws++;
		this.draws.push({
			mode,
			attributes: compacted.attributes,
			indices: compacted.indices,
			geometryKey: indexKey && positionKey ? `${indexKey}|p:${positionKey}` : null,
			material,
			transform,
			skin,
			// Back-face-only rendering is how a toon outline is drawn: the same mesh
			// again, slightly fattened, with the front faces culled away.
			cullsFrontFaces: this.state.cullEnabled && this.state.cullMode === gl.FRONT,
			// Kept for the geometry report: a quantized mesh and a mis-transformed
			// mesh both look wrong, but need opposite fixes, and the source
			// attribute type plus the uniforms in play distinguish them.
			sourceTypes,
			// Quantized meshes are expanded by a decode uniform, which is often a
			// vec3/vec4 scale and offset rather than a matrix — so reporting only
			// mat4 names hid the very thing needed to identify it.
			transformUniforms: info.uniforms
				.filter(u => TRANSFORM_UNIFORM_TYPES.has(u.type))
				.map(u => u.name),
			instanceCount: instanceCount ?? 1,
			instanceMatrices,
			dedupeKey,
			shaderCaptured: Boolean(shaderResult),
		});
	}

	/**
	 * Turn per-instance attributes into transforms. Engines almost always upload
	 * either four vec4 columns of a mat4, or a bare vec3 translation.
	 */
	_readInstanceTransforms(instanceAttributes, instanceCount) {
		const columns = instanceAttributes
			.filter(({ live }) => live.size === 4)
			.sort((a, b) => a.attribute.loc - b.attribute.loc);

		if (columns.length >= 4) {
			const parts = columns.slice(0, 4).map(({ live }) => {
				const buffer = this._readBuffer(live.buffer);
				return buffer ? extractAttribute(buffer, live, 0, instanceCount) : null;
			});
			if (parts.every(Boolean)) {
				const matrices = [];
				for (let i = 0; i < instanceCount; i++) {
					const m = new Array(16);
					for (let c = 0; c < 4; c++) {
						for (let r = 0; r < 4; r++) m[c * 4 + r] = parts[c].array[i * 4 + r];
					}
					matrices.push(m);
				}
				log.debug('geometry', `expanded ${instanceCount} instance matrices`);
				return matrices;
			}
		}

		const translation = instanceAttributes.find(({ live }) => live.size === 3);
		if (translation) {
			const buffer = this._readBuffer(translation.live.buffer);
			const data = buffer ? extractAttribute(buffer, translation.live, 0, instanceCount) : null;
			if (data) {
				const matrices = [];
				for (let i = 0; i < instanceCount; i++) {
					matrices.push([
						1, 0, 0, 0,
						0, 1, 0, 0,
						0, 0, 1, 0,
						data.array[i * 3], data.array[i * 3 + 1], data.array[i * 3 + 2], 1,
					]);
				}
				log.debug('geometry', `expanded ${instanceCount} instance translations`);
				return matrices;
			}
		}

		log.debug('geometry', `instanced draw of ${instanceCount} with no recognisable transform attribute`);
		return null;
	}

	// ----------------------------------------------------------------- hooks

	_install() {
		const gl = this.gl;
		const state = this.state;
		const self = this;

		const installed = interceptAll(gl, {
			// --- buffers
			createBuffer: (ctx, args, original) => {
				const buffer = original.apply(ctx, args);
				state.noteBufferCreated();
				return override(buffer);
			},
			bindBuffer: (_ctx, [target, buffer]) => { state.bindBuffer(target, buffer); },
			bufferData: (_ctx, args) => { state.setBufferData(args[0], args[1]); },
			bufferSubData: (_ctx, args) => { state.setBufferSubData(args[0], args[1], args[2]); },
			deleteBuffer: (_ctx, [buffer]) => { state.deleteBuffer(buffer); },

			// --- shaders and programs
			shaderSource: (_ctx, [shader, source]) => { state.setShaderSource(shader, source); },
			// Recorded rather than read back at link time: getAttachedShaders does
			// not reliably return the same JS wrappers that were passed to
			// shaderSource, so matching on object identity lost the sources of whole
			// programs. See GLState.linkProgram.
			attachShader: (_ctx, [program, shader]) => { state.attachShader(program, shader); },
			detachShader: (_ctx, [program, shader]) => { state.detachShader(program, shader); },
			createShader: (ctx, args, original) => {
				const shader = original.apply(ctx, args);
				state.noteShaderType(shader, args[0]);
				return override(shader);
			},
			linkProgram: (ctx, args, original) => {
				const result = original.apply(ctx, args);
				state.linkProgram(args[0]);
				return override(result);
			},

			// --- textures
			activeTexture: (_ctx, [unit]) => { state.setActiveTexture(unit - gl.TEXTURE0); },
			bindTexture: (_ctx, [target, texture]) => { state.bindTexture(target, texture); },
			texImage2D: (_ctx, args) => { self._noteTexImage(args); },
			texSubImage2D: (_ctx, args) => { self._noteTexSubImage(args); },
			texStorage2D: (_ctx, [target, levels, internalFormat, width, height]) => {
				if (target === gl.TEXTURE_2D) {
					state.noteTextureSize(width, height, { levels, internalFormat, immutable: true });
				}
			},
			compressedTexImage2D: (_ctx, [target, level, internalFormat, width, height]) => {
				if (target === gl.TEXTURE_2D && level === 0) {
					state.noteTextureSize(width, height, { internalFormat, compressed: true });
				}
			},
			copyTexImage2D: (_ctx, [target, level, internalFormat, , , width, height]) => {
				if (target === gl.TEXTURE_2D && level === 0) {
					state.noteTextureSize(width, height, { internalFormat });
				}
			},
			// Array and 3D uploads were not watched at all, so a texture bound to
			// either target had no recorded size and no layer count — the two things
			// a readback needs before it can even be attempted.
			texImage3D: (_ctx, [target, level, internalFormat, width, height, depth]) => {
				if (level === 0) self._noteTex3D(target, width, height, depth, { internalFormat });
			},
			texStorage3D: (_ctx, [target, levels, internalFormat, width, height, depth]) => {
				self._noteTex3D(target, width, height, depth, { levels, internalFormat, immutable: true });
			},
			compressedTexImage3D: (_ctx, [target, level, internalFormat, width, height, depth]) => {
				if (level === 0) self._noteTex3D(target, width, height, depth, { internalFormat, compressed: true });
			},

			// --- rasterizer state
			// Shadowed rather than queried at draw time: getParameter is a
			// synchronous driver round trip and a frame has thousands of draws.
			// Unlike attribute enables, face culling is global, not per-VAO.
			enable: (_ctx, [cap]) => { if (cap === gl.CULL_FACE) state.cullEnabled = true; },
			disable: (_ctx, [cap]) => { if (cap === gl.CULL_FACE) state.cullEnabled = false; },
			cullFace: (_ctx, [mode]) => { state.cullMode = mode; },

			// --- attribute state
			// Enable state and pointers are per-VAO, so the VAO binding has to be
			// tracked for the shadow to mean anything.
			bindVertexArray: (_ctx, [vao]) => { state.bindVertexArray(vao); },
			bindVertexArrayOES: (_ctx, [vao]) => { state.bindVertexArray(vao); },
			enableVertexAttribArray: (_ctx, [index]) => { state.setAttribEnabled(index, true); },
			disableVertexAttribArray: (_ctx, [index]) => { state.setAttribEnabled(index, false); },
			vertexAttribPointer: (_ctx, [index, size, type, normalized, stride, offset]) => {
				state.setAttribPointer(index, { size, type, normalized, stride, offset });
			},
			vertexAttribIPointer: (_ctx, [index, size, type, stride, offset]) => {
				state.setAttribPointer(index, { size, type, normalized: false, stride, offset });
			},
			vertexAttribDivisor: (_ctx, [index, divisor]) => { state.setAttribDivisor(index, divisor); },
			vertexAttribDivisorANGLE: (_ctx, [index, divisor]) => { state.setAttribDivisor(index, divisor); },

			// --- draws
			drawArrays: (_ctx, [mode, first, count]) => {
				self._capture({ mode, first, count });
			},
			drawArraysInstanced: (_ctx, [mode, first, count, instanceCount]) => {
				self._capture({ mode, first, count, instanceCount });
			},
			drawArraysInstancedANGLE: (_ctx, [mode, first, count, instanceCount]) => {
				self._capture({ mode, first, count, instanceCount });
			},
			drawElements: (_ctx, [mode, count, type, offset]) => {
				self._capture({ mode, count, indexType: type, indexByteOffset: offset });
			},
			drawElementsInstanced: (_ctx, [mode, count, type, offset, instanceCount]) => {
				self._capture({ mode, count, indexType: type, indexByteOffset: offset, instanceCount });
			},
			drawElementsInstancedANGLE: (_ctx, [mode, count, type, offset, instanceCount]) => {
				self._capture({ mode, count, indexType: type, indexByteOffset: offset, instanceCount });
			},
			drawRangeElements: (_ctx, [mode, , , count, type, offset]) => {
				self._capture({ mode, count, indexType: type, indexByteOffset: offset });
			},

			// --- frame boundary fallback
			clear: () => {
				self.clearCount++;
				if (self.settings?.frameBoundary === 'clear') self._clearBoundary();
			},

			viewport: (_ctx, [x, y, width, height]) => {
				state.viewport = { x, y, width, height };
			},
		});

		log.debug('hooks', `installed ${installed} hooks on ${isWebGL2Label(this.isWebGL2)} context`);
	}

	/** Legacy clear-driven boundary: arm on one clear, finish on the next. */
	_clearBoundary() {
		const minimum = this.settings?.minimumClears ?? 1;
		if (this.capturing && this.draws.length > 0 && this.clearCount >= minimum) {
			this.endFrame();
			return;
		}
		if (this.armed) this.beginFrame();
	}

	_noteTexImage(args) {
		const gl = this.gl;
		if (args[0] !== gl.TEXTURE_2D) return;

		// Long form: target, level, internalFormat, width, height, border, format, type, pixels
		if (args.length >= 8 && typeof args[3] === 'number' && typeof args[4] === 'number') {
			if (args[1] === 0) {
				this.state.noteTextureSize(args[3], args[4], { internalFormat: args[2], format: args[6], type: args[7] });
			}
			return;
		}

		// Short form: target, level, internalFormat, format, type, source
		const source = args[5];
		if (!source || args[1] !== 0) return;
		const width = source.width ?? source.videoWidth ?? source.naturalWidth ?? 0;
		const height = source.height ?? source.videoHeight ?? source.naturalHeight ?? 0;
		if (width && height) {
			this.state.noteTextureSize(width, height, { internalFormat: args[2], format: args[3], type: args[4] });
		}
	}

	/**
	 * Record an array or 3D upload against whatever is bound to that target.
	 *
	 * `depth` is the layer count for TEXTURE_2D_ARRAY and the slice count for
	 * TEXTURE_3D; either way it is what a reader would have to iterate.
	 */
	_noteTex3D(target, width, height, depth, extra) {
		const gl = this.gl;
		if (target !== gl.TEXTURE_2D_ARRAY && target !== gl.TEXTURE_3D) return;
		if (!(width > 0) || !(height > 0)) return;

		const texture = this.state.boundTexture(target);
		if (!texture) return;
		this.state.noteTextureSizeFor(texture, width, height, { ...extra, depth: depth || 0, target });
	}

	_noteTexSubImage(args) {
		const gl = this.gl;
		if (args[0] !== gl.TEXTURE_2D || args[1] !== 0) return;

		// target, level, xoffset, yoffset, width, height, format, type, pixels
		if (args.length >= 8 && typeof args[4] === 'number' && typeof args[5] === 'number') {
			this.state.noteTextureSize(args[2] + args[4], args[3] + args[5]);
			return;
		}
		// target, level, xoffset, yoffset, format, type, source
		const source = args[6];
		if (!source) return;
		const width = source.width ?? source.videoWidth ?? source.naturalWidth ?? 0;
		const height = source.height ?? source.videoHeight ?? source.naturalHeight ?? 0;
		if (width && height) this.state.noteTextureSize(args[2] + width, args[3] + height);
	}

	dispose() {
		this.reader.dispose();
		this.shaderCapture?.dispose();
		this.cancel();
	}
}

function isWebGL2Label(isWebGL2) {
	return isWebGL2 ? 'WebGL2' : 'WebGL1';
}

export { GLType };

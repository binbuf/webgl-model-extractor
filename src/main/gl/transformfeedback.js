/**
 * Capture geometry by running the page's own vertex shader.
 *
 * Reading raw vertex attributes means reproducing whatever the shader does to
 * them — quantization decode, skinning, morph targets, procedural deformation.
 * Each of those is a separate guess, and each guess is engine-specific and
 * fragile; a single unrecognised scheme exports a model as noise.
 *
 * Transform feedback removes the guessing. A copy of the page's vertex shader is
 * linked with gl_Position captured into a buffer, the draw is re-issued with
 * rasterization off, and the result is read back. Whatever the shader computed
 * is what we get.
 *
 * The one thing that must be undone is the camera: gl_Position is clip space.
 * The projection and modelView uniforms are identified by name and forced to
 * identity in the shadow program, so the captured value is the position *before*
 * the camera was applied. The real modelView is then used as the object's node
 * transform, which puts each mesh where it belongs. Names are a weak signal in
 * general, but "projection" and "modelView" are near-universal conventions,
 * unlike the endless variety of decode schemes.
 */

import { log } from '../../shared/log.js';

const PROJECTION_NAMES = new Set([
	'projectionmatrix', 'uprojectionmatrix', 'projection', 'uprojection',
	'matrix_projection', 'pmatrix', 'upmatrix', 'projmatrix', 'uprojmatrix',
	'camera_projection', 'projmat', 'proj', 'uproj', 'projectionmat',
	'uprojectionmat', 'p', 'up',
]);

/**
 * Matrices that place geometry somewhere other than its own object space.
 *
 * Split into model and view because a shader routinely declares both, and which
 * one becomes the node transform is not interchangeable: a model matrix puts the
 * object in the world, a modelView puts it in front of the camera.
 */
const MODEL_NAMES = new Set([
	'modelmatrix', 'umodelmatrix', 'matrix_model', 'worldmatrix', 'uworldmatrix',
	'world', 'uworld', 'objectmatrix', 'mmatrix', 'ummatrix',
]);

const VIEW_NAMES = new Set([
	'modelviewmatrix', 'umodelviewmatrix', 'modelview', 'umodelview', 'mvmatrix',
	'umvmatrix', 'viewmatrix', 'uviewmatrix', 'matrix_view', 'matrix_viewprojection',
	'modelviewprojectionmatrix', 'umodelviewprojectionmatrix', 'mvpmatrix', 'umvpmatrix',
]);

const IDENTITY4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const IDENTITY3 = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);

/** The output we add to the shader and capture. */
const CAPTURE_VARYING = 'wgr_capturedPosition';

/**
 * Rewrite a vertex shader so it writes gl_Position to a capturable output.
 *
 * Desktop GL lets transform feedback name gl_Position directly, but GLSL ES 3.00
 * captures only user-defined outputs. Naming gl_Position there links without
 * error and then captures nothing, leaving the buffer zero-filled — a silent
 * failure that looks exactly like geometry collapsed to the origin.
 *
 * The original main is renamed and called from a new one, so the rewrite never
 * has to understand the body — early returns, nested braces and preprocessor
 * conditionals all pass through untouched.
 *
 * @returns {string|null} null when the shader is not ES 3.00 or has no main
 */
export function buildCaptureSource(vertexSource) {
	if (!vertexSource) return null;
	// ES 1.00 shaders use `varying` and are not worth special-casing; those
	// contexts fall back to reading raw attributes.
	if (!/^\s*#version\s+300\s+es/.test(vertexSource)) return null;

	const renamed = vertexSource.replace(
		/\bvoid\s+main\s*\(\s*(?:void)?\s*\)/,
		'void wgr_originalMain()'
	);
	if (renamed === vertexSource) return null;

	return `${renamed}
out vec4 ${CAPTURE_VARYING};
void main() {
	wgr_originalMain();
	${CAPTURE_VARYING} = gl_Position;
}
`;
}

function normalizeName(name) {
	return String(name ?? '').toLowerCase().replace(/\[\d*\]$/, '');
}

export function isProjectionUniform(name) {
	return PROJECTION_NAMES.has(normalizeName(name));
}

export function isViewUniform(name) {
	const normalized = normalizeName(name);
	return VIEW_NAMES.has(normalized) || MODEL_NAMES.has(normalized);
}

export function isModelUniform(name) {
	return MODEL_NAMES.has(normalizeName(name));
}

/**
 * Normal matrices ride alongside the transforms and must be neutralised too.
 *
 * They do not move the position directly, but shaders that derive anything
 * positional from them (billboarding, view-dependent offsets) would otherwise
 * keep a camera term the rest of this is trying to remove.
 */
function isNormalMatrixUniform(name) {
	return /normalmatrix$/.test(normalizeName(name));
}

// Note on how the draw is re-issued:
//
// OpenGL ES 3.0 — and therefore WebGL2 — forbids indexed draws while transform
// feedback is active; drawElements raises INVALID_OPERATION and writes nothing.
// So the capture runs the vertex range as POINTS instead. That is not merely a
// workaround: one output per vertex keeps the page's own index buffer valid and
// leaves every other attribute aligned, where capturing triangles would have
// forced each of them to be de-indexed to match.

export class ShaderCapture {
	constructor(gl, state) {
		this.gl = gl;
		this.state = state;
		/** real WebGLProgram -> shadow program record, or null if unusable. */
		this.shadows = new WeakMap();
		this.feedbackObject = null;
		this.feedbackBuffer = null;
		this.feedbackCapacity = 0;
		this.available = true;
		this.failures = 0;
	}

	/**
	 * Build (once) a copy of a program that captures gl_Position.
	 * @returns {{program: WebGLProgram, uniforms: Array, projection: string|null, view: string|null}|null}
	 */
	_shadowFor(realProgram, sources, uniforms, attributes) {
		if (this.shadows.has(realProgram)) return this.shadows.get(realProgram);

		const gl = this.gl;
		let record = null;

		try {
			if (!sources?.vertex) throw new Error('vertex shader source was not captured');

			const captureSource = buildCaptureSource(sources.vertex);
			if (!captureSource) throw new Error('shader is not GLSL ES 3.00, or has no main()');

			const compile = (type, source) => {
				const shader = gl.createShader(type);
				gl.shaderSource(shader, source);
				gl.compileShader(shader);
				if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
					throw new Error(gl.getShaderInfoLog(shader) ?? 'compile failed');
				}
				return shader;
			};

			// A minimal fragment shader keeps the link valid; nothing is rasterized.
			const fragmentSource = '#version 300 es\nprecision mediump float;\nout vec4 c;\nvoid main(){c=vec4(1.0);}';

			const program = gl.createProgram();
			const vs = compile(gl.VERTEX_SHADER, captureSource);
			const fs = compile(gl.FRAGMENT_SHADER, fragmentSource);
			gl.attachShader(program, vs);
			gl.attachShader(program, fs);

			// Attribute locations must match the real program, because the draw
			// re-uses whatever vertex array the page has already bound.
			for (const attribute of attributes) {
				gl.bindAttribLocation(program, attribute.loc, attribute.name);
			}

			gl.transformFeedbackVaryings(program, [CAPTURE_VARYING], gl.SEPARATE_ATTRIBS);
			gl.linkProgram(program);

			if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
				throw new Error(gl.getProgramInfoLog(program) ?? 'link failed');
			}

			gl.deleteShader(vs);
			gl.deleteShader(fs);

			// Only uniforms the vertex stage actually mentions need copying; the
			// rest are fragment-side and cost a driver round trip each.
			const vertexSource = sources.vertex;
			const relevant = uniforms
				.filter(u => vertexSource.includes(u.name.replace(/\[\d*\]$/, '')))
				.map(u => ({
					name: u.name,
					type: u.type,
					size: u.size,
					from: gl.getUniformLocation(realProgram, u.name),
					to: gl.getUniformLocation(program, u.name),
				}))
				.filter(u => u.from && u.to);

			// Every camera-space matrix has to be neutralised, not just the first
			// one found. Shaders commonly declare uModelMatrix *and*
			// uModelViewMatrix; blanking only whichever appeared first left the
			// other applied, so the "object space" positions came back still
			// carrying the camera — a mesh flattened along the view direction that
			// nonetheless looked like a plausible capture.
			const neutralised = relevant.filter(u =>
				u.type === gl.FLOAT_MAT4 && (isProjectionUniform(u.name) || isViewUniform(u.name))
				|| isNormalMatrixUniform(u.name)
			);

			const projection = neutralised.find(u => isProjectionUniform(u.name)) ?? null;
			// The node transform: a model matrix places the object in the world,
			// which is what we want. A modelView only places it relative to the
			// camera, so it is the fallback and is flagged as such.
			const model = neutralised.find(u => isModelUniform(u.name)) ?? null;
			const view = model ?? neutralised.find(u => isViewUniform(u.name)) ?? null;

			// Without a camera matrix to neutralise, gl_Position is clip space —
			// perspective-divided, view-dependent, and useless as geometry. It
			// would still export as a plausible-looking mesh, which is worse than
			// not using this path at all, so fall back to raw attributes instead.
			if (!projection && !view) {
				throw new Error('no projection or view uniform identified, so clip space could not be undone');
			}

			record = { program, uniforms: relevant, projection, view, neutralised, isModel: Boolean(model) };

			log.info('geometry', 'shadow program linked for shader capture', {
				uniforms: relevant.length,
				projection: projection?.name ?? null,
				transform: view?.name ?? null,
				transformIsModel: Boolean(model),
				neutralised: neutralised.map(u => u.name),
			});
		} catch (error) {
			log.warn('geometry', 'could not build a shadow program; falling back to raw attributes:', error);
			record = null;
		}

		this.shadows.set(realProgram, record);
		return record;
	}

	/** Mirror the real program's uniform values onto the shadow program. */
	_copyUniforms(realProgram, shadow) {
		const gl = this.gl;

		for (const uniform of shadow.uniforms) {
			// The camera is deliberately neutralised: the captured position must
			// be the object's own, not its projected screen position.
			if (shadow.neutralised.includes(uniform)) {
				if (uniform.type === gl.FLOAT_MAT4) gl.uniformMatrix4fv(uniform.to, false, IDENTITY4);
				else if (uniform.type === gl.FLOAT_MAT3) gl.uniformMatrix3fv(uniform.to, false, IDENTITY3);
				continue;
			}

			let value;
			try {
				value = gl.getUniform(realProgram, uniform.from);
			} catch {
				continue;
			}
			if (value === null || value === undefined) continue;

			try {
				this._setUniform(uniform.to, uniform.type, value);
			} catch (error) {
				log.trace('geometry', `could not copy uniform ${uniform.name}:`, error);
			}
		}
	}

	_setUniform(location, type, value) {
		const gl = this.gl;
		const array = typeof value === 'number' || typeof value === 'boolean'
			? [Number(value)]
			: value;

		switch (type) {
			case gl.FLOAT: gl.uniform1fv(location, array); break;
			case gl.FLOAT_VEC2: gl.uniform2fv(location, array); break;
			case gl.FLOAT_VEC3: gl.uniform3fv(location, array); break;
			case gl.FLOAT_VEC4: gl.uniform4fv(location, array); break;
			case gl.FLOAT_MAT2: gl.uniformMatrix2fv(location, false, array); break;
			case gl.FLOAT_MAT3: gl.uniformMatrix3fv(location, false, array); break;
			case gl.FLOAT_MAT4: gl.uniformMatrix4fv(location, false, array); break;
			case gl.INT:
			case gl.BOOL:
			case gl.SAMPLER_2D:
			case gl.SAMPLER_CUBE:
			case gl.SAMPLER_2D_ARRAY:
			case gl.SAMPLER_3D: gl.uniform1iv(location, Int32Array.from(array)); break;
			case gl.INT_VEC2:
			case gl.BOOL_VEC2: gl.uniform2iv(location, Int32Array.from(array)); break;
			case gl.INT_VEC3:
			case gl.BOOL_VEC3: gl.uniform3iv(location, Int32Array.from(array)); break;
			case gl.INT_VEC4:
			case gl.BOOL_VEC4: gl.uniform4iv(location, Int32Array.from(array)); break;
			default: break;
		}
	}

	/**
	 * The capture buffer must only ever touch TRANSFORM_FEEDBACK_BUFFER.
	 *
	 * WebGL forbids a buffer from being bound to TRANSFORM_FEEDBACK_BUFFER and
	 * any other target — the same target-typing rule that applies to index
	 * buffers. Allocating through ARRAY_BUFFER types it, the later bindBufferBase
	 * fails, and transform feedback writes nowhere. The read-back then returns
	 * the zero-filled allocation, which looks exactly like geometry collapsed
	 * onto the origin rather than like an error.
	 */
	_ensureFeedbackBuffer(byteLength) {
		const gl = this.gl;
		if (!this.feedbackObject) this.feedbackObject = gl.createTransformFeedback();

		if (!this.feedbackBuffer || this.feedbackCapacity < byteLength) {
			if (this.feedbackBuffer) gl.deleteBuffer(this.feedbackBuffer);
			this.feedbackBuffer = gl.createBuffer();
			gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, this.feedbackBuffer);
			gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER, byteLength, gl.DYNAMIC_COPY);
			gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, null);
			this.feedbackCapacity = byteLength;
		}
		return this.feedbackBuffer;
	}

	/**
	 * Re-issue a draw with the shadow program and read back the positions.
	 *
	 * @returns {{positions: Float32Array, vertexCount: number, viewMatrix: number[]|null}|null}
	 *          positions is a flat triangle soup of vec3.
	 */
	capture({ realProgram, sources, uniforms, attributes, first, count }) {
		if (!this.available) return null;

		const gl = this.gl;
		const outputVertices = count;
		if (!Number.isFinite(outputVertices) || outputVertices <= 0) return null;

		const shadow = this._shadowFor(realProgram, sources, uniforms, attributes);
		if (!shadow) return null;

		// Everything the capture touches, so the page's own rendering is unaffected.
		const previous = {
			program: gl.getParameter(gl.CURRENT_PROGRAM),
			feedback: gl.getParameter(gl.TRANSFORM_FEEDBACK_BINDING),
			arrayBuffer: gl.getParameter(gl.ARRAY_BUFFER_BINDING),
			discard: gl.getParameter(gl.RASTERIZER_DISCARD),
		};

		let viewMatrix = null;
		try {
			if (shadow.view) {
				const value = gl.getUniform(realProgram, shadow.view.from);
				if (value && value.length === 16) viewMatrix = Array.from(value);
			}

			const byteLength = outputVertices * 4 * 4;
			const buffer = this._ensureFeedbackBuffer(byteLength);

			gl.useProgram(shadow.program);
			this._copyUniforms(realProgram, shadow);

			gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, this.feedbackObject);
			gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, buffer);

			gl.enable(gl.RASTERIZER_DISCARD);
			gl.beginTransformFeedback(gl.POINTS);

			// The original function, not our hook: re-entering the capture here
			// would recurse indefinitely.
			const drawArrays = gl.drawArrays.__wgrOriginal ?? gl.drawArrays;
			drawArrays.call(gl, gl.POINTS, first ?? 0, outputVertices);

			gl.endTransformFeedback();
			gl.disable(gl.RASTERIZER_DISCARD);
			gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, null);
			gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, previous.feedback);

			// Read through the same target it was allocated on, for the reason above.
			const raw = new Float32Array(outputVertices * 4);
			gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, buffer);
			gl.getBufferSubData(gl.TRANSFORM_FEEDBACK_BUFFER, 0, raw);
			gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, null);

			// vec4 -> vec3. w should be 1 with the camera neutralised, but a
			// shader may still fold a perspective term in, so divide when it is
			// meaningfully different.
			const positions = new Float32Array(outputVertices * 3);
			let degenerate = 0;
			for (let v = 0; v < outputVertices; v++) {
				const w = raw[v * 4 + 3];
				const scale = Number.isFinite(w) && Math.abs(w) > 1e-6 && Math.abs(w - 1) > 1e-6
					? 1 / w
					: 1;
				positions[v * 3 + 0] = raw[v * 4 + 0] * scale;
				positions[v * 3 + 1] = raw[v * 4 + 1] * scale;
				positions[v * 3 + 2] = raw[v * 4 + 2] * scale;
				if (!Number.isFinite(positions[v * 3])) degenerate++;
			}

			if (degenerate === outputVertices) {
				log.debug('geometry', 'shader capture produced no finite positions');
				return null;
			}

			return { positions, vertexCount: outputVertices, viewMatrix, isModel: shadow.isModel };
		} catch (error) {
			this.failures++;
			log.warn('geometry', 'shader capture failed:', error);
			if (this.failures >= 3) {
				this.available = false;
				log.warn('geometry', 'disabling shader capture after repeated failures; falling back to raw attributes');
			}
			return null;
		} finally {
			try {
				gl.disable(gl.RASTERIZER_DISCARD);
				if (!previous.discard) gl.disable(gl.RASTERIZER_DISCARD);
				else gl.enable(gl.RASTERIZER_DISCARD);
				gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, previous.feedback);
				gl.useProgram(previous.program);
				gl.bindBuffer(gl.ARRAY_BUFFER, previous.arrayBuffer);
			} catch { /* context lost */ }
		}
	}

	dispose() {
		const gl = this.gl;
		try {
			if (this.feedbackBuffer) gl.deleteBuffer(this.feedbackBuffer);
			if (this.feedbackObject) gl.deleteTransformFeedback(this.feedbackObject);
		} catch { /* already gone */ }
		this.feedbackBuffer = null;
		this.feedbackObject = null;
	}
}

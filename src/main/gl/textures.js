/**
 * Texture readback.
 *
 * Two problems with the original approach — attach the texture to a framebuffer
 * and readPixels it:
 *
 *  1. It only works for color-renderable formats. Compressed (S3TC/ETC/ASTC),
 *     float, sRGB and depth textures all fail checkFramebufferStatus, and the
 *     old code simply returned null and dropped the texture.
 *  2. It restored the framebuffer binding to null rather than to whatever the
 *     page had bound, corrupting the frame for any app rendering into an FBO.
 *
 * The blit path fixes both: draw the texture through a passthrough shader into
 * our own RGBA8 target — which works for anything sampleable — and restore every
 * piece of state we touched.
 */

import { log } from '../../shared/log.js';

const VERTEX_SHADER = `
attribute vec2 aPos;
varying vec2 vUV;
uniform float uFlip;
void main() {
	vec2 uv = aPos * 0.5 + 0.5;
	vUV = vec2(uv.x, mix(uv.y, 1.0 - uv.y, uFlip));
	gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const FRAGMENT_SHADER = `
precision highp float;
uniform sampler2D uTex;
varying vec2 vUV;
void main() {
	gl_FragColor = texture2D(uTex, vUV);
}`;

/** Everything the blit disturbs, captured so it can be put back exactly. */
function saveState(gl) {
	const state = {
		framebuffer: gl.getParameter(gl.FRAMEBUFFER_BINDING),
		renderbuffer: gl.getParameter(gl.RENDERBUFFER_BINDING),
		program: gl.getParameter(gl.CURRENT_PROGRAM),
		arrayBuffer: gl.getParameter(gl.ARRAY_BUFFER_BINDING),
		activeTexture: gl.getParameter(gl.ACTIVE_TEXTURE),
		viewport: gl.getParameter(gl.VIEWPORT),
		blend: gl.getParameter(gl.BLEND),
		depthTest: gl.getParameter(gl.DEPTH_TEST),
		cullFace: gl.getParameter(gl.CULL_FACE),
		scissorTest: gl.getParameter(gl.SCISSOR_TEST),
		ditherTest: gl.getParameter(gl.DITHER),
		colorMask: gl.getParameter(gl.COLOR_WRITEMASK),
		vao: null,
		hasVAO: false,
		texture2D: null,
		textureUnit0: null,
		attrib0: null,
	};

	// `null` is a real value here — it means the default VAO — so whether the
	// query succeeded has to be tracked separately. Treating null as "nothing to
	// restore" left the reader's own VAO bound and the page drawing through it.
	if (gl.VERTEX_ARRAY_BINDING !== undefined) {
		try {
			state.vao = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
			state.hasVAO = true;
		} catch { /* WebGL1 without the extension */ }
	}

	try { state.texture2D = gl.getParameter(gl.TEXTURE_BINDING_2D); } catch { /* ignore */ }

	// The blit samples through unit 0 regardless of which unit the page had
	// active, so unit 0's binding has to be saved even when it is not the active
	// one — otherwise the page is left with our source texture bound there.
	try {
		gl.activeTexture(gl.TEXTURE0);
		state.textureUnit0 = gl.getParameter(gl.TEXTURE_BINDING_2D);
		gl.activeTexture(state.activeTexture);
	} catch { /* ignore */ }

	try {
		state.attrib0 = {
			enabled: gl.getVertexAttrib(0, gl.VERTEX_ATTRIB_ARRAY_ENABLED),
			buffer: gl.getVertexAttrib(0, gl.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING),
			size: gl.getVertexAttrib(0, gl.VERTEX_ATTRIB_ARRAY_SIZE),
			type: gl.getVertexAttrib(0, gl.VERTEX_ATTRIB_ARRAY_TYPE),
			normalized: gl.getVertexAttrib(0, gl.VERTEX_ATTRIB_ARRAY_NORMALIZED),
			stride: gl.getVertexAttrib(0, gl.VERTEX_ATTRIB_ARRAY_STRIDE),
			offset: gl.getVertexAttribOffset(0, gl.VERTEX_ATTRIB_ARRAY_POINTER),
		};
	} catch { /* ignore */ }

	return state;
}

function restoreState(gl, state) {
	const toggle = (cap, on) => (on ? gl.enable(cap) : gl.disable(cap));
	try {
		gl.bindFramebuffer(gl.FRAMEBUFFER, state.framebuffer);
		gl.bindRenderbuffer(gl.RENDERBUFFER, state.renderbuffer);
		gl.useProgram(state.program);

		// Rebind even when it is null: null is the default VAO, and leaving the
		// reader's VAO bound instead corrupts every subsequent draw the page makes.
		if (state.hasVAO && gl.bindVertexArray) gl.bindVertexArray(state.vao);

		gl.bindBuffer(gl.ARRAY_BUFFER, state.arrayBuffer);

		// Attribute 0 lives in whichever VAO is now bound. Only the default VAO
		// needs repairing, because that is the only one the blit wrote into.
		if (state.attrib0 && (!state.hasVAO || state.vao === null)) {
			if (state.attrib0.buffer) {
				gl.bindBuffer(gl.ARRAY_BUFFER, state.attrib0.buffer);
				gl.vertexAttribPointer(
					0, state.attrib0.size, state.attrib0.type,
					state.attrib0.normalized, state.attrib0.stride, state.attrib0.offset
				);
				gl.bindBuffer(gl.ARRAY_BUFFER, state.arrayBuffer);
			}
			if (state.attrib0.enabled) gl.enableVertexAttribArray(0);
			else gl.disableVertexAttribArray(0);
		}

		gl.activeTexture(gl.TEXTURE0);
		gl.bindTexture(gl.TEXTURE_2D, state.textureUnit0);

		gl.activeTexture(state.activeTexture);
		if (state.texture2D !== null) gl.bindTexture(gl.TEXTURE_2D, state.texture2D);

		const [x, y, w, h] = state.viewport;
		gl.viewport(x, y, w, h);

		toggle(gl.BLEND, state.blend);
		toggle(gl.DEPTH_TEST, state.depthTest);
		toggle(gl.CULL_FACE, state.cullFace);
		toggle(gl.SCISSOR_TEST, state.scissorTest);
		toggle(gl.DITHER, state.ditherTest);
		gl.colorMask(...state.colorMask);
	} catch (error) {
		log.warn('textures', 'could not fully restore GL state after readback:', error);
	}
}

export class TextureReader {
	constructor(gl, isWebGL2) {
		this.gl = gl;
		this.isWebGL2 = isWebGL2;
		this.resources = null;
		this.failed = false;
	}

	/** Lazily build the blit program, quad and target FBO. Reused across textures. */
	_ensureResources() {
		if (this.resources || this.failed) return this.resources;
		const gl = this.gl;

		try {
			const compile = (type, source) => {
				const shader = gl.createShader(type);
				gl.shaderSource(shader, source);
				gl.compileShader(shader);
				if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
					throw new Error(gl.getShaderInfoLog(shader) ?? 'shader compile failed');
				}
				return shader;
			};

			const program = gl.createProgram();
			const vs = compile(gl.VERTEX_SHADER, VERTEX_SHADER);
			const fs = compile(gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
			gl.attachShader(program, vs);
			gl.attachShader(program, fs);
			gl.bindAttribLocation(program, 0, 'aPos');
			gl.linkProgram(program);
			if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
				throw new Error(gl.getProgramInfoLog(program) ?? 'program link failed');
			}
			gl.deleteShader(vs);
			gl.deleteShader(fs);

			const quad = gl.createBuffer();
			const previousBuffer = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
			gl.bindBuffer(gl.ARRAY_BUFFER, quad);
			gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
			gl.bindBuffer(gl.ARRAY_BUFFER, previousBuffer);

			this.resources = {
				program,
				quad,
				framebuffer: gl.createFramebuffer(),
				target: gl.createTexture(),
				uTex: gl.getUniformLocation(program, 'uTex'),
				uFlip: gl.getUniformLocation(program, 'uFlip'),
				vao: gl.createVertexArray ? gl.createVertexArray() : null,
				targetWidth: 0,
				targetHeight: 0,
			};
		} catch (error) {
			this.failed = true;
			log.warn('textures', 'blit readback unavailable, falling back to direct attach:', error);
		}
		return this.resources;
	}

	/**
	 * @returns {Uint8Array|null} RGBA8 pixels, top-left origin when `flip`.
	 */
	read(texture, width, height, { flip = true, method = 'blit' } = {}) {
		if (!texture || width <= 0 || height <= 0) return null;
		const gl = this.gl;
		const state = saveState(gl);

		try {
			const pixels = method === 'blit'
				? this._readViaBlit(texture, width, height, flip)
				: this._readViaAttach(texture, width, height, flip);
			return pixels;
		} catch (error) {
			log.debug('textures', 'texture readback failed:', error);
			return null;
		} finally {
			restoreState(gl, state);
		}
	}

	_readViaBlit(texture, width, height, flip) {
		const gl = this.gl;
		const res = this._ensureResources();
		if (!res) return this._readViaAttach(texture, width, height, flip);

		if (res.targetWidth !== width || res.targetHeight !== height) {
			gl.bindTexture(gl.TEXTURE_2D, res.target);
			gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
			gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
			gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
			gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
			gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
			res.targetWidth = width;
			res.targetHeight = height;
		}

		gl.bindFramebuffer(gl.FRAMEBUFFER, res.framebuffer);
		gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, res.target, 0);
		if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
			throw new Error('blit target framebuffer incomplete');
		}

		if (res.vao) gl.bindVertexArray(res.vao);

		gl.useProgram(res.program);
		gl.viewport(0, 0, width, height);
		gl.disable(gl.BLEND);
		gl.disable(gl.DEPTH_TEST);
		gl.disable(gl.CULL_FACE);
		gl.disable(gl.SCISSOR_TEST);
		gl.colorMask(true, true, true, true);

		gl.bindBuffer(gl.ARRAY_BUFFER, res.quad);
		gl.enableVertexAttribArray(0);
		gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

		gl.activeTexture(gl.TEXTURE0);
		gl.bindTexture(gl.TEXTURE_2D, texture);

		// Sampling a mip-incomplete texture returns black, so a usable filter has
		// to be forced — but this is the *page's* texture, and leaving it filtered
		// differently than the page set it changes how the page renders from here
		// on. Put it back.
		let minFilter = null;
		try { minFilter = gl.getTexParameter(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER); } catch { /* ignore */ }
		if (minFilter !== gl.LINEAR) gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);

		gl.uniform1i(res.uTex, 0);
		gl.uniform1f(res.uFlip, flip ? 1 : 0);

		gl.drawArrays(gl.TRIANGLES, 0, 3);

		const pixels = new Uint8Array(width * height * 4);
		gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);

		if (minFilter !== null && minFilter !== gl.LINEAR) {
			gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, minFilter);
		}
		return pixels;
	}

	_readViaAttach(texture, width, height, flip) {
		const gl = this.gl;
		const fb = gl.createFramebuffer();
		try {
			gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
			gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
			if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) return null;

			const pixels = new Uint8Array(width * height * 4);
			gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
			if (flip) flipRows(pixels, width, height);
			return pixels;
		} finally {
			gl.deleteFramebuffer(fb);
		}
	}

	dispose() {
		const res = this.resources;
		if (!res) return;
		const gl = this.gl;
		try {
			gl.deleteProgram(res.program);
			gl.deleteBuffer(res.quad);
			gl.deleteFramebuffer(res.framebuffer);
			gl.deleteTexture(res.target);
			if (res.vao && gl.deleteVertexArray) gl.deleteVertexArray(res.vao);
		} catch { /* context already gone */ }
		this.resources = null;
	}
}

/**
 * In-place vertical flip.
 *
 * Note this is *not* needed to reconcile GL with glTF, which is the intuitive
 * reason to reach for it and is wrong: readPixels already returns rows
 * bottom-up, so writing them straight into a PNG lands GL's V=0 on the image's
 * top row, which is where glTF samples V=0 from. The two flips cancel. This
 * exists for pages that uploaded with UNPACK_FLIP_Y_WEBGL, where they do not.
 */
export function flipRows(pixels, width, height) {
	const bytesPerRow = width * 4;
	const temp = new Uint8Array(bytesPerRow);
	const halfHeight = height >> 1;
	for (let y = 0; y < halfHeight; y++) {
		const top = y * bytesPerRow;
		const bottom = (height - y - 1) * bytesPerRow;
		temp.set(pixels.subarray(top, top + bytesPerRow));
		pixels.copyWithin(top, bottom, bottom + bytesPerRow);
		pixels.set(temp, bottom);
	}
}

/**
 * True when no channel carries information — usually a failed readback.
 *
 * This used to test alpha alone, which silently destroyed data maps: engines
 * pack normals as DXT5nm (`R=1, G=y, A=x`) or stash roughness and occlusion in
 * channels that leave alpha at zero across the whole image. Such a texture has
 * perfectly good RGB and was being thrown away as "a failed read".
 *
 * A genuine failed readback is uniform — every texel identical, almost always
 * all-zero. That is what this looks for instead, which still catches the case
 * the alpha test was aiming at (all-transparent *and* all-black) without
 * condemning a texture for the state of one channel.
 */
export function isBlank(pixels) {
	if (pixels.length < 4) return true;
	const r = pixels[0];
	const g = pixels[1];
	const b = pixels[2];
	const a = pixels[3];
	for (let i = 4; i < pixels.length; i += 4) {
		if (pixels[i] !== r || pixels[i + 1] !== g || pixels[i + 2] !== b || pixels[i + 3] !== a) {
			return false;
		}
	}
	return true;
}

/** Encode RGBA8 pixels as PNG bytes. */
export async function encodePNG(pixels, width, height) {
	const imageData = new ImageData(new Uint8ClampedArray(pixels.buffer, pixels.byteOffset, pixels.byteLength), width, height);

	if (typeof OffscreenCanvas !== 'undefined') {
		const canvas = new OffscreenCanvas(width, height);
		canvas.getContext('2d').putImageData(imageData, 0, 0);
		const blob = await canvas.convertToBlob({ type: 'image/png' });
		return new Uint8Array(await blob.arrayBuffer());
	}

	const canvas = document.createElement('canvas');
	canvas.width = width;
	canvas.height = height;
	canvas.getContext('2d').putImageData(imageData, 0, 0);

	const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
	if (!blob) return null;
	return new Uint8Array(await blob.arrayBuffer());
}

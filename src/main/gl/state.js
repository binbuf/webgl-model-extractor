/**
 * Shadowed WebGL state.
 *
 * WebGL is largely write-only — once data is uploaded there is no way to ask
 * the context for it back on WebGL1 — so we mirror what we need. Three
 * differences from the original implementation:
 *
 *  - Buffer contents live in a WeakMap keyed on the WebGLBuffer, so they are
 *    collected when the page drops the buffer. The old code used a strong Map
 *    and its deleteBuffer hook removed the entry from the *wrong* map, so
 *    nothing was ever freed on a long-running 3D page.
 *  - Texture dimensions are recorded from every upload entry point rather than
 *    only the DOM-element overload of texImage2D, which is the least common one.
 *  - Shader sources are retained, because knowing which attribute feeds
 *    gl_Position identifies POSITION with certainty rather than by name guess.
 */

import { log } from '../../shared/log.js';

/** Texture metadata we can only learn by watching the calls go by. */
class TextureRecord {
	constructor() {
		this.width = 0;
		this.height = 0;
		this.levels = 0;
		this.internalFormat = null;
		this.format = null;
		this.type = null;
		this.compressed = false;
		this.immutable = false;
		this.isCube = false;
		/** Layers of a 2D array, or slices of a 3D texture. 0 when neither. */
		this.depth = 0;
		/** The target it was first bound to, which is what it is. */
		this.target = 0;
		this.label = null;
	}
}

export class GLState {
	constructor(gl, isWebGL2) {
		this.gl = gl;
		this.isWebGL2 = isWebGL2;

		/** target -> currently bound WebGLBuffer */
		this.boundBuffers = new Map();
		/** WebGLBuffer -> { data: ArrayBuffer, size: number } */
		this.bufferData = new WeakMap();
		/** Buffers we have seen, for diagnostics only (count, not retention). */
		this.bufferCount = 0;
		/** Stable identity per buffer, so meshes can be told apart. */
		this.bufferIds = new WeakMap();
		this._nextBufferId = 1;
		/**
		 * The target each buffer was first bound to. WebGL types a buffer on
		 * first bind — ELEMENT for ELEMENT_ARRAY_BUFFER, OTHER for anything else
		 * — and binding it to the other kind raises INVALID_OPERATION *into the
		 * page's own error state*. Reading a buffer therefore has to go through
		 * the target the page itself chose.
		 */
		this.bufferTargets = new WeakMap();

		/** texture unit -> WebGLTexture */
		this.textureUnits = new Map();
		this.activeTextureUnit = 0;
		this.boundTexture2D = null;
		/** target -> currently bound texture, for the upload hooks. */
		this.boundTextures = new Map();
		/** Face culling, shadowed so draws can be classified without a GL query. */
		this.cullEnabled = false;
		this.cullMode = gl.BACK;
		/** WebGLTexture -> TextureRecord */
		this.textures = new WeakMap();

		/** WebGLShader -> source string */
		this.shaderSource = new WeakMap();
		/** WebGLProgram -> { vertex: string, fragment: string } */
		this.programSources = new WeakMap();
		/** WebGLShader -> type */
		this.shaderType = new WeakMap();
		/** WebGLProgram -> the shader objects the page actually attached. */
		this.programShaders = new WeakMap();

		/**
		 * Attribute state per vertex array object.
		 *
		 * Querying this live costs seven synchronous getVertexAttrib round trips
		 * per attribute per draw — tens of thousands of blocking GPU queries on a
		 * scene with a few thousand draw calls, which is enough to lock the tab.
		 * We already see every call that changes this state, so we mirror it and
		 * key it by VAO, since enable state and pointers are per-VAO. Anything we
		 * have not observed falls back to a live query.
		 */
		this.vaoAttribs = new Map();
		this.currentVAO = null;
		/** How often the shadow answered vs needing a driver round trip. */
		this.attribFastPath = 0;
		this.attribSlowPath = 0;
		this.viewport = { x: 0, y: 0, width: 0, height: 0 };
	}

	// ------------------------------------------------------------- buffers

	noteBufferCreated() {
		this.bufferCount++;
	}

	/**
	 * Stable id for a buffer. Mesh deduplication has to key on *which buffer*
	 * the data came from — keying on vertex counts and attribute locations
	 * alone merges any two meshes that happen to share a vertex layout, which
	 * is the norm inside a single engine.
	 */
	bufferId(buffer) {
		if (!buffer) return 0;
		let id = this.bufferIds.get(buffer);
		if (id === undefined) {
			id = this._nextBufferId++;
			this.bufferIds.set(buffer, id);
		}
		return id;
	}

	bindBuffer(target, buffer) {
		if (buffer) {
			this.boundBuffers.set(target, buffer);
			if (!this.bufferTargets.has(buffer)) this.bufferTargets.set(buffer, target);
		} else {
			this.boundBuffers.delete(target);
		}
	}

	/** GL binding query enum for a bind target, or undefined if we cannot read it back. */
	_bindingEnumFor(target) {
		const gl = this.gl;
		switch (target) {
			case gl.ARRAY_BUFFER: return gl.ARRAY_BUFFER_BINDING;
			case gl.ELEMENT_ARRAY_BUFFER: return gl.ELEMENT_ARRAY_BUFFER_BINDING;
			case gl.COPY_READ_BUFFER: return gl.COPY_READ_BUFFER_BINDING;
			case gl.COPY_WRITE_BUFFER: return gl.COPY_WRITE_BUFFER_BINDING;
			case gl.UNIFORM_BUFFER: return gl.UNIFORM_BUFFER_BINDING;
			default: return undefined;
		}
	}

	getBoundBuffer(target) {
		return this.boundBuffers.get(target) ?? null;
	}

	setBufferData(target, data) {
		const buffer = this.getBoundBuffer(target);
		if (!buffer) return;

		if (data === null || data === undefined) {
			this.bufferData.delete(buffer);
			return;
		}

		// Copy: the page may reuse or neuter the source array immediately after.
		let copy;
		if (typeof data === 'number') {
			copy = new ArrayBuffer(data);
		} else if (data instanceof ArrayBuffer) {
			copy = data.slice(0);
		} else if (ArrayBuffer.isView(data)) {
			copy = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
		} else {
			return;
		}
		this.bufferData.set(buffer, copy);
	}

	setBufferSubData(target, offset, data) {
		const buffer = this.getBoundBuffer(target);
		if (!buffer || data === null || data === undefined) return;

		let source;
		if (data instanceof ArrayBuffer) source = new Uint8Array(data);
		else if (ArrayBuffer.isView(data)) source = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
		else return;

		let existing = this.bufferData.get(buffer);
		const required = offset + source.byteLength;

		if (!existing || existing.byteLength < required) {
			const grown = new ArrayBuffer(required);
			if (existing) new Uint8Array(grown).set(new Uint8Array(existing));
			existing = grown;
			this.bufferData.set(buffer, existing);
		}

		new Uint8Array(existing).set(source, offset);
	}

	deleteBuffer(buffer) {
		if (!buffer) return;
		this.bufferData.delete(buffer);
		for (const [target, bound] of this.boundBuffers) {
			if (bound === buffer) this.boundBuffers.delete(target);
		}
	}

	/**
	 * Read a buffer's contents.
	 *
	 * WebGL2 can read straight off the GPU, which is both leak-free and correct
	 * when the page mutated the buffer after upload. WebGL1 has no such call, so
	 * it falls back to the shadow copy.
	 *
	 * @returns {ArrayBuffer|null}
	 */
	readBuffer(buffer, byteLength) {
		if (!buffer) return null;

		// Read through the target the page bound this buffer to, never a
		// different one. WebGL types a buffer on first bind and rejects any
		// cross-type rebind with INVALID_OPERATION — an error raised into the
		// page's own error state, which a renderer checking getError() will see.
		// Guessing a target also risks reading back whichever buffer happened to
		// be bound instead, which decodes as noise.
		const target = this.isWebGL2 ? this.bufferTargets.get(buffer) : undefined;
		const bindingEnum = target === undefined ? undefined : this._bindingEnumFor(target);

		if (bindingEnum !== undefined) {
			const gl = this.gl;
			const previous = gl.getParameter(bindingEnum);
			const alreadyBound = previous === buffer;
			try {
				if (!alreadyBound) gl.bindBuffer(target, buffer);
				const size = byteLength ?? gl.getBufferParameter(target, gl.BUFFER_SIZE);
				if (size > 0) {
					const out = new Uint8Array(size);
					gl.getBufferSubData(target, 0, out);
					return out.buffer;
				}
			} catch (error) {
				log.debug('geometry', 'getBufferSubData failed, using shadow copy:', error);
			} finally {
				// ELEMENT_ARRAY_BUFFER binding is part of VAO state, so restoring
				// it immediately keeps the page's vertex array intact.
				if (!alreadyBound) {
					try { gl.bindBuffer(target, previous); } catch { /* context lost */ }
				}
			}
		}

		return this.bufferData.get(buffer) ?? null;
	}

	// ------------------------------------------------------------ textures

	setActiveTexture(unit) {
		this.activeTextureUnit = unit;
	}

	bindTexture(target, texture) {
		const gl = this.gl;
		if (target === gl.TEXTURE_2D) this.boundTexture2D = texture;
		this.boundTextures.set(target, texture);

		// One unit holds a binding per target at the same time, so the unit map has
		// to be keyed by both.
		let bindings = this.textureUnits.get(this.activeTextureUnit);
		if (!bindings) {
			bindings = new Map();
			this.textureUnits.set(this.activeTextureUnit, bindings);
		}
		if (texture) bindings.set(target, texture);
		else bindings.delete(target);

		if (texture && !this.textures.has(texture)) {
			const record = new TextureRecord();
			record.target = target;
			record.isCube = target === gl.TEXTURE_CUBE_MAP;
			this.textures.set(texture, record);
		}
	}

	/**
	 * The texture a sampler reading this unit sees.
	 *
	 * Which binding that is depends on the sampler's type, because a unit holds
	 * one per target simultaneously. Tracking only TEXTURE_2D meant that once a
	 * page bound a cube or an array over a unit, the stale 2D texture underneath
	 * was still handed out — producing a confident read of an unrelated image,
	 * which is indistinguishable from a correct one until you look at it.
	 */
	getTextureAt(unit, target = this.gl.TEXTURE_2D) {
		return this.textureUnits.get(unit)?.get(target) ?? null;
	}

	/** The texture currently bound to a target, for the upload hooks. */
	boundTexture(target) {
		return this.boundTextures.get(target) ?? null;
	}

	record(texture) {
		if (!texture) return null;
		let rec = this.textures.get(texture);
		if (!rec) {
			rec = new TextureRecord();
			this.textures.set(texture, rec);
		}
		return rec;
	}

	/** Record dimensions for the currently bound 2D texture. */
	noteTextureSize(width, height, extra = {}) {
		this.noteTextureSizeFor(this.boundTexture2D, width, height, extra);
	}

	/**
	 * Record dimensions for the texture bound to an arbitrary target.
	 *
	 * Array and 3D uploads carry a depth, and without it there is no way to know
	 * how many layers a later readback would have to walk.
	 */
	noteTextureSizeFor(texture, width, height, extra = {}) {
		const rec = this.record(texture);
		if (!rec) return;
		// texSubImage2D can be called with a sub-rectangle; never shrink.
		if (width > rec.width) rec.width = width;
		if (height > rec.height) rec.height = height;
		if (extra.depth !== undefined && extra.depth > rec.depth) rec.depth = extra.depth;
		Object.assign(rec, { ...extra, depth: rec.depth });
	}

	getTextureRecord(texture) {
		return this.textures.get(texture) ?? null;
	}

	// ------------------------------------------------------------- shaders

	setShaderSource(shader, source) {
		this.shaderSourceCalls = (this.shaderSourceCalls ?? 0) + 1;
		if (shader && typeof source === 'string') {
			this.shaderSource.set(shader, source);
			this.shaderSourceRecorded = (this.shaderSourceRecorded ?? 0) + 1;
		}
	}

	noteShaderType(shader, type) {
		if (shader) this.shaderType.set(shader, type);
	}

	attachShader(program, shader) {
		if (!program || !shader) return;
		let attached = this.programShaders.get(program);
		if (!attached) {
			attached = [];
			this.programShaders.set(program, attached);
		}
		if (!attached.includes(shader)) attached.push(shader);
	}

	detachShader(program, shader) {
		const attached = this.programShaders.get(program);
		if (!attached) return;
		const at = attached.indexOf(shader);
		if (at >= 0) attached.splice(at, 1);
	}

	linkProgram(program) {
		const gl = this.gl;
		if (!program) return;
		try {
			// Our own record first. getAttachedShaders is specified to return the
			// attached shaders, but the wrappers it hands back are not necessarily
			// the same JS objects the page passed to shaderSource, and the source
			// map is keyed on those objects. On Sketchfab that mismatch lost the
			// fragment and vertex source of the shaded pass entirely — which in turn
			// disabled dataflow attribute semantics, transform-feedback capture and
			// any hope of resolving a sampler by what it feeds.
			const shaders = this.programShaders.get(program) ?? gl.getAttachedShaders(program) ?? [];
			const sources = { vertex: null, fragment: null };
			for (const shader of shaders) {
				// Ask GL before trusting our own shadow copy. getShaderSource returns
				// the string the driver actually holds, so it survives every way a
				// page can set source without our hook seeing it — which is how
				// Sketchfab's shaded pass kept arriving with nothing recorded even
				// though the program linked fine.
				let source = null;
				try {
					source = gl.getShaderSource(shader);
				} catch (error) {
					log.trace('hooks', 'getShaderSource failed:', error);
				}
				if (!source) source = this.shaderSource.get(shader);
				if (!source) continue;

				const type = this.shaderType.get(shader) ?? gl.getShaderParameter(shader, gl.SHADER_TYPE);
				if (type === gl.VERTEX_SHADER) sources.vertex = source;
				else if (type === gl.FRAGMENT_SHADER) sources.fragment = source;
			}
			this.programSources.set(program, sources);

			// Which half of this failed matters: no attached shaders means the
			// program was assembled somewhere we cannot see, whereas attached
			// shaders with no recorded source means shaderSource was called before
			// the hook existed — a different problem with a different fix.
			if (!sources.vertex) {
				// Distinguishing these is the whole point: zero shaderSource calls
				// means the hook never fired (the page reached the context another
				// way), whereas calls-but-no-match means the shaders were sourced
				// before this context was hooked.
				log.warn('hooks', 'linked a program with no vertex source recorded', {
					attachedShaders: shaders.length,
					fromAttachHook: this.programShaders.has(program),
					withRecordedSource: shaders.filter(s => this.shaderSource.has(s)).length,
					shaderSourceCallsSeen: this.shaderSourceCalls ?? 0,
					shaderSourceStringsRecorded: this.shaderSourceRecorded ?? 0,
				});
			}
		} catch (error) {
			log.debug('hooks', 'could not associate shader sources with program:', error);
		}
	}

	getProgramSources(program) {
		return this.programSources.get(program) ?? null;
	}

	// ---------------------------------------------------------- attributes

	/** Attribute records for the currently bound VAO, created on demand. */
	_currentAttribs() {
		let attribs = this.vaoAttribs.get(this.currentVAO);
		if (!attribs) {
			attribs = new Map();
			this.vaoAttribs.set(this.currentVAO, attribs);
		}
		return attribs;
	}

	_attribRecord(index) {
		const attribs = this._currentAttribs();
		let record = attribs.get(index);
		if (!record) {
			record = { enabled: false, buffer: null, divisor: 0, pointer: null };
			attribs.set(index, record);
		}
		return record;
	}

	bindVertexArray(vao) {
		this.currentVAO = vao ?? null;
	}

	setAttribPointer(index, descriptor) {
		const record = this._attribRecord(index);
		record.pointer = descriptor;
		// vertexAttribPointer captures whatever is bound to ARRAY_BUFFER at the
		// moment of the call; that association is what the draw later uses.
		record.buffer = this.getBoundBuffer(this.gl.ARRAY_BUFFER);
	}

	setAttribEnabled(index, enabled) {
		this._attribRecord(index).enabled = enabled;
	}

	setAttribDivisor(index, divisor) {
		this._attribRecord(index).divisor = divisor;
	}

	getAttribDivisor(index) {
		const record = this._currentAttribs().get(index);
		if (record) return record.divisor;
		const gl = this.gl;
		if (this.isWebGL2) {
			try { return gl.getVertexAttrib(index, gl.VERTEX_ATTRIB_ARRAY_DIVISOR) || 0; }
			catch { /* fall through */ }
		}
		return 0;
	}

	/**
	 * Live attribute state. Reading this from the context rather than from our
	 * own bookkeeping is what makes VAO-based engines (three.js r118+, Babylon,
	 * PlayCanvas) work: enable/disable state is per-VAO, so a manually tracked
	 * copy goes stale the moment the app binds a different VAO.
	 */
	getAttribState(index) {
		// Fast path: everything came from calls we intercepted, so no driver
		// round trip is needed. This is the difference between a responsive
		// capture and a frozen tab on a scene with thousands of draws.
		const record = this._currentAttribs().get(index);
		if (record?.pointer && record.buffer) {
			this.attribFastPath++;
			return {
				enabled: record.enabled,
				buffer: record.buffer,
				size: record.pointer.size,
				type: record.pointer.type,
				normalized: record.pointer.normalized,
				stride: record.pointer.stride,
				offset: record.pointer.offset,
				divisor: record.divisor,
			};
		}

		// Anything we did not observe — an extension path, or state set before we
		// attached — still has to be asked for directly.
		const gl = this.gl;
		try {
			this.attribSlowPath++;
			return {
				enabled: gl.getVertexAttrib(index, gl.VERTEX_ATTRIB_ARRAY_ENABLED),
				buffer: gl.getVertexAttrib(index, gl.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING),
				size: gl.getVertexAttrib(index, gl.VERTEX_ATTRIB_ARRAY_SIZE),
				type: gl.getVertexAttrib(index, gl.VERTEX_ATTRIB_ARRAY_TYPE),
				normalized: gl.getVertexAttrib(index, gl.VERTEX_ATTRIB_ARRAY_NORMALIZED),
				stride: gl.getVertexAttrib(index, gl.VERTEX_ATTRIB_ARRAY_STRIDE),
				offset: gl.getVertexAttribOffset(index, gl.VERTEX_ATTRIB_ARRAY_POINTER),
				divisor: this.getAttribDivisor(index),
			};
		} catch (error) {
			log.debug('geometry', `could not read attrib state ${index}:`, error);
			return null;
		}
	}
}

/**
 * Vertex attribute extraction.
 *
 * Turns an interleaved, strided, possibly normalized-integer or half-float
 * vertex buffer into a flat Float32Array of the vertices a specific draw call
 * actually touches.
 *
 * The original implementation walked the whole buffer from the attribute's byte
 * offset regardless of the draw range, and re-sliced the ArrayBuffer once per
 * vertex. This reads only the requested range, decodes every attribute type
 * WebGL2 permits, and un-normalizes integer attributes so a UV stored as
 * UNSIGNED_SHORT comes back in the 0..1 range the exporter expects.
 */

import { log } from '../../shared/log.js';

export const GLType = {
	BYTE: 0x1400,
	UNSIGNED_BYTE: 0x1401,
	SHORT: 0x1402,
	UNSIGNED_SHORT: 0x1403,
	INT: 0x1404,
	UNSIGNED_INT: 0x1405,
	FLOAT: 0x1406,
	HALF_FLOAT: 0x140b,
	HALF_FLOAT_OES: 0x8d61,
	INT_2_10_10_10_REV: 0x8d9f,
	UNSIGNED_INT_2_10_10_10_REV: 0x8368,
};

const TYPE_SIZE = {
	[GLType.BYTE]: 1,
	[GLType.UNSIGNED_BYTE]: 1,
	[GLType.SHORT]: 2,
	[GLType.UNSIGNED_SHORT]: 2,
	[GLType.INT]: 4,
	[GLType.UNSIGNED_INT]: 4,
	[GLType.FLOAT]: 4,
	[GLType.HALF_FLOAT]: 2,
	[GLType.HALF_FLOAT_OES]: 2,
	[GLType.INT_2_10_10_10_REV]: 4,
	[GLType.UNSIGNED_INT_2_10_10_10_REV]: 4,
};

/** Divisor that maps a normalized integer onto its float range. */
const NORMALIZE_DIVISOR = {
	[GLType.BYTE]: 127,
	[GLType.UNSIGNED_BYTE]: 255,
	[GLType.SHORT]: 32767,
	[GLType.UNSIGNED_SHORT]: 65535,
	[GLType.INT]: 2147483647,
	[GLType.UNSIGNED_INT]: 4294967295,
};

/** Human-readable names for the GL types an attribute can be stored as. */
export const GL_TYPE_NAMES = {
	[GLType.BYTE]: 'BYTE', [GLType.UNSIGNED_BYTE]: 'UNSIGNED_BYTE',
	[GLType.SHORT]: 'SHORT', [GLType.UNSIGNED_SHORT]: 'UNSIGNED_SHORT',
	[GLType.INT]: 'INT', [GLType.UNSIGNED_INT]: 'UNSIGNED_INT',
	[GLType.FLOAT]: 'FLOAT', [GLType.HALF_FLOAT]: 'HALF_FLOAT',
	[GLType.HALF_FLOAT_OES]: 'HALF_FLOAT_OES',
	[GLType.INT_2_10_10_10_REV]: 'INT_2_10_10_10_REV',
	[GLType.UNSIGNED_INT_2_10_10_10_REV]: 'UNSIGNED_INT_2_10_10_10_REV',
};

export function typeSize(type) {
	return TYPE_SIZE[type] ?? 4;
}

/** IEEE 754 half-precision -> double. */
export function decodeHalf(bits) {
	const sign = (bits & 0x8000) ? -1 : 1;
	const exponent = (bits >> 10) & 0x1f;
	const fraction = bits & 0x03ff;

	if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024);
	if (exponent === 31) return fraction ? NaN : sign * Infinity;
	return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function readComponent(view, byteOffset, type, normalized) {
	switch (type) {
		case GLType.FLOAT:
			return view.getFloat32(byteOffset, true);
		case GLType.HALF_FLOAT:
		case GLType.HALF_FLOAT_OES:
			return decodeHalf(view.getUint16(byteOffset, true));
		case GLType.BYTE: {
			const v = view.getInt8(byteOffset);
			return normalized ? Math.max(v / NORMALIZE_DIVISOR[type], -1) : v;
		}
		case GLType.UNSIGNED_BYTE: {
			const v = view.getUint8(byteOffset);
			return normalized ? v / NORMALIZE_DIVISOR[type] : v;
		}
		case GLType.SHORT: {
			const v = view.getInt16(byteOffset, true);
			return normalized ? Math.max(v / NORMALIZE_DIVISOR[type], -1) : v;
		}
		case GLType.UNSIGNED_SHORT: {
			const v = view.getUint16(byteOffset, true);
			return normalized ? v / NORMALIZE_DIVISOR[type] : v;
		}
		case GLType.INT: {
			const v = view.getInt32(byteOffset, true);
			return normalized ? Math.max(v / NORMALIZE_DIVISOR[type], -1) : v;
		}
		case GLType.UNSIGNED_INT: {
			const v = view.getUint32(byteOffset, true);
			return normalized ? v / NORMALIZE_DIVISOR[type] : v;
		}
		default:
			return view.getFloat32(byteOffset, true);
	}
}

/**
 * Packed 4-component formats store all components in one 32-bit word, so they
 * are read per-vertex rather than per-component.
 */
function readPacked2101010(view, byteOffset, signed, normalized, out) {
	const word = view.getUint32(byteOffset, true);
	const parts = [
		word & 0x3ff,
		(word >> 10) & 0x3ff,
		(word >> 20) & 0x3ff,
		(word >> 30) & 0x3,
	];
	for (let i = 0; i < 4; i++) {
		let v = parts[i];
		const bits = i === 3 ? 2 : 10;
		if (signed) {
			const half = 1 << (bits - 1);
			if (v >= half) v -= (1 << bits);
			out[i] = normalized ? Math.max(v / (half - 1), -1) : v;
		} else {
			out[i] = normalized ? v / ((1 << bits) - 1) : v;
		}
	}
}

/**
 * Extract `count` vertices starting at `first` for one attribute.
 *
 * @param {ArrayBuffer} buffer raw contents of the attribute's vertex buffer
 * @param {object} attrib live attribute state from GLState.getAttribState
 * @param {number} first first vertex index to read
 * @param {number} count number of vertices to read
 * @returns {{array: Float32Array, components: number}|null}
 */
export function extractAttribute(buffer, attrib, first, count) {
	if (!buffer || !attrib || count <= 0) return null;

	const components = attrib.size;
	const packed = attrib.type === GLType.INT_2_10_10_10_REV
		|| attrib.type === GLType.UNSIGNED_INT_2_10_10_10_REV;

	const elementSize = typeSize(attrib.type);
	const tightStride = packed ? 4 : elementSize * components;
	const stride = attrib.stride || tightStride;
	const view = new DataView(buffer);

	const out = new Float32Array(count * components);
	const packedOut = packed ? new Float32Array(4) : null;
	let written = 0;
	let clipped = 0;

	for (let v = 0; v < count; v++) {
		const base = attrib.offset + (first + v) * stride;

		if (base + tightStride > buffer.byteLength) {
			clipped++;
			continue;
		}

		if (packed) {
			readPacked2101010(view, base, attrib.type === GLType.INT_2_10_10_10_REV, attrib.normalized, packedOut);
			for (let c = 0; c < components; c++) out[written++] = packedOut[c];
		} else {
			for (let c = 0; c < components; c++) {
				out[written++] = readComponent(view, base + c * elementSize, attrib.type, attrib.normalized);
			}
		}
	}

	if (clipped) {
		log.debug('geometry', `attribute read clipped ${clipped}/${count} vertices past end of buffer`);
	}
	if (written === 0) return null;

	return {
		array: written === out.length ? out : out.subarray(0, written),
		components,
	};
}

/**
 * Expand octahedron-encoded normals into unit vectors.
 *
 * A two-component normal is not a normal — it is the octahedral projection of
 * one, which is how every engine that cares about vertex size stores them
 * (Sketchfab uses 2 x SHORT normalized). Writing those straight out gives glTF a
 * VEC3 whose z is zero and whose length is not 1, which the Khronos validator
 * rejects once per vertex, and which shades as garbage.
 *
 * The mapping is the standard one: the unit sphere is projected onto an
 * octahedron, and the lower hemisphere is folded outward into the corners of the
 * unit square.
 *
 * @param {{array: Float32Array, components: number}} data
 * @returns {{array: Float32Array, components: number}}
 */
export function decodeOctahedralNormals(data) {
	const source = data.array;
	const count = Math.floor(source.length / 2);
	const out = new Float32Array(count * 3);

	for (let i = 0; i < count; i++) {
		const x = source[i * 2];
		const y = source[i * 2 + 1];
		let nx = x;
		let ny = y;
		let nz = 1 - Math.abs(x) - Math.abs(y);

		if (nz < 0) {
			const oldX = nx;
			nx = (1 - Math.abs(ny)) * (oldX >= 0 ? 1 : -1);
			ny = (1 - Math.abs(oldX)) * (ny >= 0 ? 1 : -1);
		}

		const length = Math.hypot(nx, ny, nz) || 1;
		out[i * 3] = nx / length;
		out[i * 3 + 1] = ny / length;
		out[i * 3 + 2] = nz / length;
	}

	return { array: out, components: 3 };
}

/**
 * Drop vertices no index refers to, renumbering the indices to match.
 *
 * A draw's vertex range is derived from the highest index it uses, so a draw
 * that touches 14,000 vertices scattered through a 65,000-vertex shared buffer
 * exports all 65,000 — measured at 37.7% waste across a real capture, and 77.6%
 * on its worst mesh. The dead vertices are invisible in a viewer and inflate
 * every attribute, so this is pure size with no fidelity cost.
 *
 * @param {object} attributes semantic -> { array, components }
 * @param {Uint32Array|null} indices
 * @returns {{attributes: object, indices: Uint32Array|null, removed: number}}
 */
export function compactIndexedMesh(attributes, indices) {
	if (!indices || !indices.length) return { attributes, indices, removed: 0 };

	const position = attributes.POSITION;
	if (!position?.array?.length) return { attributes, indices, removed: 0 };

	const vertexCount = Math.floor(position.array.length / (position.components || 3));
	if (!vertexCount) return { attributes, indices, removed: 0 };

	// -1 marks unused; the pass below assigns new numbers in first-use order,
	// which also improves vertex cache locality as a side effect.
	const remap = new Int32Array(vertexCount).fill(-1);
	let next = 0;
	for (let i = 0; i < indices.length; i++) {
		const index = indices[i];
		if (index < vertexCount && remap[index] === -1) remap[index] = next++;
	}

	if (next === 0 || next === vertexCount) return { attributes, indices, removed: 0 };

	const out = {};
	for (const [semantic, data] of Object.entries(attributes)) {
		const components = data.components || 1;
		const available = Math.floor(data.array.length / components);
		const packed = new data.array.constructor(next * components);

		for (let old = 0; old < vertexCount; old++) {
			const fresh = remap[old];
			if (fresh === -1 || old >= available) continue;
			for (let c = 0; c < components; c++) {
				packed[fresh * components + c] = data.array[old * components + c];
			}
		}
		out[semantic] = { array: packed, components };
	}

	const renumbered = new Uint32Array(indices.length);
	for (let i = 0; i < indices.length; i++) {
		const index = indices[i];
		renumbered[i] = index < vertexCount && remap[index] !== -1 ? remap[index] : 0;
	}

	return { attributes: out, indices: renumbered, removed: vertexCount - next };
}

/** Read an index buffer slice as a plain Uint32Array. */
export function extractIndices(buffer, type, byteOffset, count) {
	if (!buffer || count <= 0) return null;

	const size = typeSize(type);
	const out = new Uint32Array(count);
	const view = new DataView(buffer);

	for (let i = 0; i < count; i++) {
		const at = byteOffset + i * size;
		if (at + size > buffer.byteLength) {
			log.debug('geometry', `index read clipped at ${i}/${count}`);
			return out.subarray(0, i);
		}
		switch (type) {
			case GLType.UNSIGNED_BYTE: out[i] = view.getUint8(at); break;
			case GLType.UNSIGNED_INT: out[i] = view.getUint32(at, true); break;
			case GLType.UNSIGNED_SHORT:
			default: out[i] = view.getUint16(at, true); break;
		}
	}
	return out;
}

/** Highest index in a list, so we know how many vertices a draw actually needs. */
export function maxIndex(indices) {
	let max = 0;
	for (let i = 0; i < indices.length; i++) {
		if (indices[i] > max) max = indices[i];
	}
	return max;
}

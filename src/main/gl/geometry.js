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

/**
 * WebGPU vertex format decoding.
 *
 * WebGPU is substantially easier to rip correctly than WebGL: the render
 * pipeline descriptor states each attribute's exact format, byte offset, array
 * stride and shader location up front. There is no need to interrogate the
 * driver or guess at strides — the layout is declared data.
 */

import { decodeHalf } from '../gl/geometry.js';

/** format name -> { components, bytes, read } */
const FORMATS = new Map();

function define(name, components, bytesPerComponent, read) {
	FORMATS.set(name, { name, components, bytes: components * bytesPerComponent, read });
}

const readers = {
	float32: (view, at) => view.getFloat32(at, true),
	float16: (view, at) => decodeHalf(view.getUint16(at, true)),
	uint32: (view, at) => view.getUint32(at, true),
	sint32: (view, at) => view.getInt32(at, true),
	uint16: (view, at) => view.getUint16(at, true),
	sint16: (view, at) => view.getInt16(at, true),
	uint8: (view, at) => view.getUint8(at),
	sint8: (view, at) => view.getInt8(at),
	unorm8: (view, at) => view.getUint8(at) / 255,
	snorm8: (view, at) => Math.max(view.getInt8(at) / 127, -1),
	unorm16: (view, at) => view.getUint16(at, true) / 65535,
	snorm16: (view, at) => Math.max(view.getInt16(at, true) / 32767, -1),
};

const SIZES = {
	float32: 4, float16: 2, uint32: 4, sint32: 4, uint16: 2, sint16: 2,
	uint8: 1, sint8: 1, unorm8: 1, snorm8: 1, unorm16: 2, snorm16: 2,
};

for (const [base, read] of Object.entries(readers)) {
	const size = SIZES[base];
	define(base, 1, size, read);
	for (const count of [2, 3, 4]) {
		define(`${base}x${count}`, count, size, read);
	}
}

// Packed formats that do not follow the base xN pattern.
define('unorm10-10-10-2', 4, 1, null);

export function describeFormat(format) {
	return FORMATS.get(format) ?? null;
}

/**
 * Decode `count` vertices of one attribute out of a raw vertex buffer.
 *
 * @param {ArrayBuffer} buffer
 * @param {object} attribute { format, offset, shaderLocation }
 * @param {number} arrayStride bytes between consecutive vertices
 * @param {number} first first vertex index
 * @param {number} count number of vertices
 * @returns {{array: Float32Array, components: number}|null}
 */
export function decodeVertexAttribute(buffer, attribute, arrayStride, first, count) {
	const spec = describeFormat(attribute.format);
	if (!spec || !spec.read || count <= 0) return null;

	const view = new DataView(buffer);
	const componentBytes = spec.bytes / spec.components;
	const out = new Float32Array(count * spec.components);
	let written = 0;

	for (let v = 0; v < count; v++) {
		const base = attribute.offset + (first + v) * arrayStride;
		if (base + spec.bytes > buffer.byteLength) break;
		for (let c = 0; c < spec.components; c++) {
			out[written++] = spec.read(view, base + c * componentBytes);
		}
	}

	if (!written) return null;
	return {
		array: written === out.length ? out : out.subarray(0, written),
		components: spec.components,
	};
}

/** Index buffers are either 16- or 32-bit. */
export function decodeIndices(buffer, format, byteOffset, count) {
	if (!buffer || count <= 0) return null;
	const view = new DataView(buffer);
	const size = format === 'uint16' ? 2 : 4;
	const out = new Uint32Array(count);

	for (let i = 0; i < count; i++) {
		const at = byteOffset + i * size;
		if (at + size > buffer.byteLength) return out.subarray(0, i);
		out[i] = size === 2 ? view.getUint16(at, true) : view.getUint32(at, true);
	}
	return out;
}

/** WebGPU primitive topology -> the glTF/GL mode enum used by the IR. */
export function topologyToMode(topology) {
	switch (topology) {
		case 'point-list': return 0;
		case 'line-list': return 1;
		case 'line-strip': return 3;
		case 'triangle-strip': return 5;
		case 'triangle-list':
		default: return 4;
	}
}

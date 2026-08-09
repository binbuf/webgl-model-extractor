/**
 * Structural metrics for a captured GLB.
 *
 * These exist because "the model looks messy" is not something you can iterate
 * against. Every number here corresponds to a specific way a capture goes wrong,
 * and every one of them was chosen after measuring `docs/reference/test.glb`:
 *
 *   unreferencedVertexRatio  vertices exported that no index ever points at
 *   duplicateDrawRatio       the same draw captured more than once in a frame
 *   distinctNodeMatrices     per-object placement, or one camera matrix repeated
 *   attributeCoverage        how many primitives carry UVs and normals at all
 *   bytesPerTriangle         the compound effect of all of the above
 *
 * Nothing here validates the file — glTF-Validator does that, and it is a
 * separate axis: the reference capture is a perfectly *valid* glTF that is also
 * unusable.
 */

import { createHash } from 'node:crypto';

const COMPONENT_SIZE = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const COMPONENT_ARRAY = {
	5120: Int8Array, 5121: Uint8Array, 5122: Int16Array,
	5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array,
};
const TYPE_COMPONENTS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };

const TRIANGLE_MODES = new Set([4, 5, 6]);

/** Split a GLB into its JSON document and binary chunk. */
export function parseGLB(buffer) {
	const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);

	if (view.getUint32(0, true) !== 0x46546c67) throw new Error('not a GLB: bad magic');
	if (view.getUint32(4, true) !== 2) throw new Error(`unsupported GLB version ${view.getUint32(4, true)}`);

	const declared = view.getUint32(8, true);
	const jsonLength = view.getUint32(12, true);
	if (view.getUint32(16, true) !== 0x4e4f534a) throw new Error('first chunk is not JSON');

	const json = JSON.parse(buffer.subarray(20, 20 + jsonLength).toString('utf8'));

	let bin = Buffer.alloc(0);
	const binOffset = 20 + jsonLength;
	if (binOffset + 8 <= buffer.byteLength) {
		const binLength = view.getUint32(binOffset, true);
		if (view.getUint32(binOffset + 4, true) === 0x004e4942) {
			bin = buffer.subarray(binOffset + 8, binOffset + 8 + binLength);
		}
	}

	return { json, bin, declaredLength: declared };
}

function accessorBytes(json, bin, index) {
	const accessor = json.accessors?.[index];
	if (!accessor || accessor.bufferView === undefined) return null;
	const view = json.bufferViews[accessor.bufferView];
	const components = TYPE_COMPONENTS[accessor.type] ?? 1;
	const size = COMPONENT_SIZE[accessor.componentType] ?? 4;
	const stride = view.byteStride ?? components * size;
	const start = (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0);
	// Interleaved accessors are not produced by this exporter, but reading a
	// stride-aware length keeps the metric honest if that ever changes.
	const length = stride * (accessor.count - 1) + components * size;
	return { bytes: bin.subarray(start, start + length), accessor, components, size, stride };
}

function readScalars(json, bin, index) {
	const slice = accessorBytes(json, bin, index);
	if (!slice) return null;
	const Ctor = COMPONENT_ARRAY[slice.accessor.componentType];
	if (!Ctor) return null;
	// Copy: the chunk offset is rarely aligned to the element size.
	const copy = Buffer.from(slice.bytes);
	return new Ctor(copy.buffer, copy.byteOffset, Math.floor(copy.byteLength / slice.size));
}

const sha1 = data => createHash('sha1').update(data).digest('hex');

/**
 * @param {Buffer} buffer raw .glb bytes
 * @returns {object} a flat, diffable scorecard
 */
export function measure(buffer) {
	const { json, bin } = parseGLB(buffer);

	const counts = {
		nodes: json.nodes?.length ?? 0,
		meshes: json.meshes?.length ?? 0,
		materials: json.materials?.length ?? 0,
		textures: json.textures?.length ?? 0,
		images: json.images?.length ?? 0,
		samplers: json.samplers?.length ?? 0,
		accessors: json.accessors?.length ?? 0,
		skins: json.skins?.length ?? 0,
	};

	let declaredVertices = 0;
	let referencedVertices = 0;
	let triangles = 0;
	let primitives = 0;
	let nonTrianglePrimitives = 0;

	const withAttribute = { NORMAL: 0, TEXCOORD_0: 0, TEXCOORD_1: 0, COLOR_0: 0, TANGENT: 0 };
	const withMaterial = { count: 0 };
	const geometryHashes = new Map();
	const indexHashes = new Map();

	const bounds = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };

	for (const mesh of json.meshes ?? []) {
		for (const primitive of mesh.primitives ?? []) {
			primitives++;
			const mode = primitive.mode ?? 4;
			if (!TRIANGLE_MODES.has(mode)) nonTrianglePrimitives++;

			const positionIndex = primitive.attributes?.POSITION;
			if (positionIndex === undefined) continue;

			const position = json.accessors[positionIndex];
			declaredVertices += position.count;

			if (Array.isArray(position.min) && Array.isArray(position.max)) {
				for (let c = 0; c < 3; c++) {
					bounds.min[c] = Math.min(bounds.min[c], position.min[c]);
					bounds.max[c] = Math.max(bounds.max[c], position.max[c]);
				}
			}

			for (const semantic of Object.keys(withAttribute)) {
				if (primitive.attributes[semantic] !== undefined) withAttribute[semantic]++;
			}
			if (primitive.material !== undefined) withMaterial.count++;

			const positionSlice = accessorBytes(json, bin, positionIndex);
			if (positionSlice) {
				const key = sha1(positionSlice.bytes);
				geometryHashes.set(key, (geometryHashes.get(key) ?? 0) + 1);
			}

			if (primitive.indices !== undefined) {
				const indices = readScalars(json, bin, primitive.indices);
				const indexSlice = accessorBytes(json, bin, primitive.indices);
				if (indexSlice) {
					const key = sha1(indexSlice.bytes);
					indexHashes.set(key, (indexHashes.get(key) ?? 0) + 1);
				}
				if (indices) {
					referencedVertices += new Set(indices).size;
					triangles += countTriangles(mode, indices.length);
				}
			} else {
				referencedVertices += position.count;
				triangles += countTriangles(mode, position.count);
			}
		}
	}

	const imageBytes = (json.images ?? []).reduce((sum, image) => {
		if (image.bufferView === undefined) return sum;
		return sum + (json.bufferViews[image.bufferView]?.byteLength ?? 0);
	}, 0);

	const matrices = new Set(
		(json.nodes ?? []).filter(node => node.matrix).map(node => JSON.stringify(node.matrix.map(round6)))
	);

	const extent = bounds.max.map((v, i) => (Number.isFinite(v) && Number.isFinite(bounds.min[i]) ? v - bounds.min[i] : 0));

	return {
		fileBytes: buffer.byteLength,
		generator: json.asset?.generator ?? null,
		source: json.asset?.extras?.source ?? null,

		counts,

		geometry: {
			primitives,
			nonTrianglePrimitives,
			triangles,
			declaredVertices,
			referencedVertices,
			unreferencedVertexRatio: ratio(declaredVertices - referencedVertices, declaredVertices),
			duplicateDrawRatio: duplicateRatio(indexHashes, primitives),
			duplicateGeometryRatio: duplicateRatio(geometryHashes, primitives),
			bytesPerTriangle: triangles ? Math.round(buffer.byteLength / triangles) : null,
		},

		attributes: {
			// Fractions, because "12 of 17 primitives have UVs" is the actionable form.
			normal: ratio(withAttribute.NORMAL, primitives),
			texcoord0: ratio(withAttribute.TEXCOORD_0, primitives),
			texcoord1: ratio(withAttribute.TEXCOORD_1, primitives),
			color0: ratio(withAttribute.COLOR_0, primitives),
			tangent: ratio(withAttribute.TANGENT, primitives),
			material: ratio(withMaterial.count, primitives),
		},

		scene: {
			nodesWithMatrix: (json.nodes ?? []).filter(node => node.matrix).length,
			distinctNodeMatrices: matrices.size,
			maxDepth: sceneDepth(json),
			extent: extent.map(round3),
		},

		images: {
			count: counts.images,
			bytes: imageBytes,
			shareOfFile: ratio(imageBytes, buffer.byteLength),
			mimeTypes: [...new Set((json.images ?? []).map(image => image.mimeType ?? 'unknown'))],
		},
	};
}

function countTriangles(mode, count) {
	if (mode === 4) return Math.floor(count / 3);
	if (mode === 5 || mode === 6) return Math.max(0, count - 2);
	return 0;
}

function duplicateRatio(hashes, primitives) {
	if (!primitives) return 0;
	let duplicated = 0;
	for (const seen of hashes.values()) if (seen > 1) duplicated += seen - 1;
	return ratio(duplicated, primitives);
}

function sceneDepth(json) {
	const nodes = json.nodes ?? [];
	if (!nodes.length) return 0;
	const roots = json.scenes?.[json.scene ?? 0]?.nodes ?? [];
	let deepest = 0;
	const walk = (index, depth, seen) => {
		if (seen.has(index)) return;
		seen.add(index);
		deepest = Math.max(deepest, depth);
		for (const child of nodes[index]?.children ?? []) walk(child, depth + 1, seen);
	};
	for (const root of roots) walk(root, 1, new Set());
	return deepest;
}

const ratio = (part, whole) => (whole ? Number((part / whole).toFixed(4)) : 0);
const round3 = n => (Number.isFinite(n) ? Number(n.toFixed(3)) : 0);
const round6 = n => (Number.isFinite(n) ? Number(n.toFixed(6)) : 0);

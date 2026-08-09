/**
 * glTF 2.0 binary (.glb) writer.
 *
 * Produces a single self-contained file: geometry, materials, node hierarchy
 * and embedded PNG images in one binary chunk. Unlike OBJ this can express
 * PBR materials, multiple UV sets, vertex colors, per-node transforms and
 * skinning, which is what makes a faithful copy possible at all.
 *
 * Care is taken to emit output the Khronos validator accepts:
 *  - every attribute of a primitive has the same vertex count
 *  - POSITION carries the required min/max bounds
 *  - JOINTS_0 is an integer type, not float
 *  - accessor offsets respect component alignment, bufferViews are 4-aligned
 */

import { Semantic, PrimitiveMode } from '../shared/ir.js';

const MAGIC = 0x46546c67;      // 'glTF'
const CHUNK_JSON = 0x4e4f534a; // 'JSON'
const CHUNK_BIN = 0x004e4942;  // 'BIN\0'

const ComponentType = {
	BYTE: 5120,
	UNSIGNED_BYTE: 5121,
	SHORT: 5122,
	UNSIGNED_SHORT: 5123,
	UNSIGNED_INT: 5125,
	FLOAT: 5126,
};

const COMPONENT_SIZE = {
	[ComponentType.BYTE]: 1,
	[ComponentType.UNSIGNED_BYTE]: 1,
	[ComponentType.SHORT]: 2,
	[ComponentType.UNSIGNED_SHORT]: 2,
	[ComponentType.UNSIGNED_INT]: 4,
	[ComponentType.FLOAT]: 4,
};

const TYPE_NAME = { 1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4', 16: 'MAT4' };

/** Required shape per semantic: [components, componentType, normalized]. */
const ATTRIBUTE_SPEC = {
	[Semantic.POSITION]: [3, ComponentType.FLOAT, false],
	[Semantic.NORMAL]: [3, ComponentType.FLOAT, false],
	[Semantic.TANGENT]: [4, ComponentType.FLOAT, false],
	[Semantic.TEXCOORD_0]: [2, ComponentType.FLOAT, false],
	[Semantic.TEXCOORD_1]: [2, ComponentType.FLOAT, false],
	[Semantic.COLOR_0]: [4, ComponentType.FLOAT, false],
	[Semantic.JOINTS_0]: [4, ComponentType.UNSIGNED_SHORT, false],
	[Semantic.WEIGHTS_0]: [4, ComponentType.FLOAT, false],
};

/** Accumulates the binary chunk, handing back bufferView indices. */
class BinaryWriter {
	constructor() {
		this.chunks = [];
		this.length = 0;
		this.bufferViews = [];
	}

	_align(alignment) {
		const remainder = this.length % alignment;
		if (remainder === 0) return;
		const padding = alignment - remainder;
		this.chunks.push(new Uint8Array(padding));
		this.length += padding;
	}

	/** @returns {number} bufferView index */
	addView(typedArray, target) {
		this._align(4);
		const bytes = new Uint8Array(
			typedArray.buffer,
			typedArray.byteOffset,
			typedArray.byteLength
		);
		const view = { buffer: 0, byteOffset: this.length, byteLength: bytes.byteLength };
		if (target) view.target = target;

		this.chunks.push(bytes);
		this.length += bytes.byteLength;
		this.bufferViews.push(view);
		return this.bufferViews.length - 1;
	}

	concat() {
		this._align(4);
		const out = new Uint8Array(this.length);
		let offset = 0;
		for (const chunk of this.chunks) {
			out.set(chunk, offset);
			offset += chunk.byteLength;
		}
		return out;
	}
}

/** Reshape an extracted attribute into exactly what glTF requires. */
function coerceAttribute(data, semantic, vertexCount) {
	const spec = ATTRIBUTE_SPEC[semantic];
	if (!spec) return null;
	const [components, componentType] = spec;

	const sourceComponents = data.components || components;
	const source = data.array;

	const Constructor = componentType === ComponentType.UNSIGNED_SHORT ? Uint16Array : Float32Array;
	const out = new Constructor(vertexCount * components);

	for (let v = 0; v < vertexCount; v++) {
		for (let c = 0; c < components; c++) {
			let value = c < sourceComponents ? source[v * sourceComponents + c] : defaultFor(semantic, c);
			if (!Number.isFinite(value)) value = defaultFor(semantic, c);
			out[v * components + c] = componentType === ComponentType.UNSIGNED_SHORT
				? Math.max(0, Math.min(65535, Math.round(value)))
				: value;
		}
	}

	// glTF requires NORMAL and the xyz of TANGENT to be unit length, and the
	// validator reports a violation *per vertex* — one encoding mistake upstream
	// turns into hundreds of thousands of errors and an unopenable file. Whatever
	// arrives here, it leaves normalised.
	if (semantic === Semantic.NORMAL || semantic === Semantic.TANGENT) {
		normalizeVectors(out, components);
	}

	return { array: out, components, componentType };
}

/** Normalise the first three components of each element, in place. */
function normalizeVectors(array, components) {
	for (let i = 0; i + 2 < array.length; i += components) {
		const x = array[i];
		const y = array[i + 1];
		const z = array[i + 2];
		const length = Math.sqrt(x * x + y * y + z * z);
		if (length > 1e-6) {
			array[i] = x / length;
			array[i + 1] = y / length;
			array[i + 2] = z / length;
		} else {
			// A zero-length normal is meaningless; any unit vector is better than
			// an invalid one.
			array[i] = 0;
			array[i + 1] = 0;
			array[i + 2] = 1;
		}
	}
}

function defaultFor(semantic, component) {
	if (semantic === Semantic.COLOR_0) return component === 3 ? 1 : 1;
	if (semantic === Semantic.TANGENT) return component === 3 ? 1 : 0;
	if (semantic === Semantic.WEIGHTS_0) return component === 0 ? 1 : 0;
	return 0;
}

function boundsOf(array, components) {
	const min = new Array(components).fill(Infinity);
	const max = new Array(components).fill(-Infinity);
	for (let i = 0; i < array.length; i += components) {
		for (let c = 0; c < components; c++) {
			const value = array[i + c];
			if (value < min[c]) min[c] = value;
			if (value > max[c]) max[c] = value;
		}
	}
	// A degenerate/empty mesh would otherwise emit Infinity, which is invalid.
	for (let c = 0; c < components; c++) {
		if (!Number.isFinite(min[c])) min[c] = 0;
		if (!Number.isFinite(max[c])) max[c] = 0;
	}
	return { min, max };
}

/**
 * @param {import('../shared/ir.js').Scene} scene
 * @returns {{files: Array<{name: string, data: Uint8Array}>}}
 */
export function exportGLB(scene, { basename = 'rip', generator = 'WebGL Ripper' } = {}) {
	const bin = new BinaryWriter();

	const json = {
		asset: {
			version: '2.0',
			generator,
			extras: { source: scene.meta.source, captured: scene.meta.createdAt },
		},
		scene: 0,
		scenes: [{ nodes: [] }],
		nodes: [],
		meshes: [],
		accessors: [],
		bufferViews: [],
		buffers: [],
		materials: [],
		textures: [],
		images: [],
		samplers: [{ magFilter: 9729, minFilter: 9987, wrapS: 10497, wrapT: 10497 }],
	};

	const addAccessor = (accessor) => {
		json.accessors.push(accessor);
		return json.accessors.length - 1;
	};

	// ----------------------------------------------------------- images
	const imageIndexMap = new Map();
	scene.images.forEach((image, index) => {
		if (!image.data || !image.data.byteLength) return;
		const viewIndex = bin.addView(image.data);
		json.images.push({ name: image.name, mimeType: image.mimeType, bufferView: viewIndex });
		json.textures.push({ sampler: 0, source: json.images.length - 1 });
		imageIndexMap.set(index, json.textures.length - 1);
	});

	// -------------------------------------------------------- materials
	const materialIndexMap = new Map();
	scene.materials.forEach((material, index) => {
		const pbr = {
			baseColorFactor: material.baseColorFactor,
			metallicFactor: material.metallicFactor,
			roughnessFactor: material.roughnessFactor,
		};

		const baseColor = imageIndexMap.get(material.textures?.baseColor);
		if (baseColor !== undefined) pbr.baseColorTexture = { index: baseColor };

		const metallicRoughness = imageIndexMap.get(material.textures?.metallicRoughness);
		if (metallicRoughness !== undefined) pbr.metallicRoughnessTexture = { index: metallicRoughness };

		const entry = {
			name: material.name,
			pbrMetallicRoughness: pbr,
			doubleSided: material.doubleSided,
			alphaMode: material.alphaMode,
		};

		// glTF defaults the cutoff to 0.5, but stating it keeps the intent visible
		// to anyone editing the file, and MASK is meaningless without it.
		if (material.alphaMode === 'MASK') entry.alphaCutoff = material.alphaCutoff ?? 0.5;

		const normal = imageIndexMap.get(material.textures?.normal);
		if (normal !== undefined) entry.normalTexture = { index: normal };

		const occlusion = imageIndexMap.get(material.textures?.occlusion);
		if (occlusion !== undefined) entry.occlusionTexture = { index: occlusion };

		const emissive = imageIndexMap.get(material.textures?.emissive);
		if (emissive !== undefined) {
			entry.emissiveTexture = { index: emissive };
			entry.emissiveFactor = material.emissiveFactor?.some(v => v > 0)
				? material.emissiveFactor
				: [1, 1, 1];
		}

		// Textures that were captured but could not be identified well enough to
		// wire into a PBR slot. They are recorded rather than discarded: getting
		// the pixels out of the page is the hard part, and a human can rewire an
		// `extras` entry in seconds.
		const extras = {};
		for (const [slot, key] of Object.entries(material.textures ?? {})) {
			if (!slot.startsWith('extra:')) continue;
			const index = imageIndexMap.get(key);
			if (index !== undefined) extras[slot.slice('extra:'.length)] = index;
		}
		if (Object.keys(extras).length) entry.extras = { unassignedTextures: extras };

		json.materials.push(entry);
		materialIndexMap.set(index, json.materials.length - 1);
	});

	// ----------------------------------------------------------- meshes
	const meshIndexMap = new Map();
	scene.meshes.forEach((mesh, index) => {
		const position = mesh.attributes[Semantic.POSITION];
		if (!position || !position.array.length) return;

		// glTF requires every attribute of a primitive to share a vertex count.
		let vertexCount = Math.floor(position.array.length / (position.components || 3));
		for (const [semantic, data] of Object.entries(mesh.attributes)) {
			if (!ATTRIBUTE_SPEC[semantic] || !data?.array?.length) continue;
			vertexCount = Math.min(vertexCount, Math.floor(data.array.length / (data.components || 1)));
		}
		if (vertexCount <= 0) return;

		const attributes = {};
		for (const [semantic, data] of Object.entries(mesh.attributes)) {
			if (!ATTRIBUTE_SPEC[semantic] || !data?.array?.length) continue;

			const coerced = coerceAttribute(data, semantic, vertexCount);
			if (!coerced) continue;

			const viewIndex = bin.addView(coerced.array, 34962 /* ARRAY_BUFFER */);
			const accessor = {
				bufferView: viewIndex,
				componentType: coerced.componentType,
				count: vertexCount,
				type: TYPE_NAME[coerced.components],
			};

			if (semantic === Semantic.POSITION) {
				Object.assign(accessor, boundsOf(coerced.array, coerced.components));
			}

			attributes[semantic] = addAccessor(accessor);
		}

		if (attributes[Semantic.POSITION] === undefined) return;

		const primitive = { attributes, mode: mesh.mode ?? PrimitiveMode.TRIANGLES };

		if (mesh.indices && mesh.indices.length) {
			// Drop indices that point past the vertices we actually captured —
			// but whole primitives at a time. Dropping them individually shifts
			// every later index into the wrong triangle, quietly rewriting the
			// mesh into a shredded version of itself rather than losing one face.
			const useShort = vertexCount <= 65535;
			const Constructor = useShort ? Uint16Array : Uint32Array;
			const indices = new Constructor(mesh.indices.length);
			const perPrimitive = primitive.mode === PrimitiveMode.TRIANGLES ? 3 : 1;
			let written = 0;

			for (let i = 0; i + perPrimitive <= mesh.indices.length; i += perPrimitive) {
				let valid = true;
				for (let c = 0; c < perPrimitive; c++) {
					if (mesh.indices[i + c] >= vertexCount) { valid = false; break; }
				}
				if (!valid) continue;
				for (let c = 0; c < perPrimitive; c++) indices[written++] = mesh.indices[i + c];
			}

			if (written > 0) {
				const slice = indices.subarray(0, written);
				const viewIndex = bin.addView(slice, 34963 /* ELEMENT_ARRAY_BUFFER */);
				primitive.indices = addAccessor({
					bufferView: viewIndex,
					componentType: useShort ? ComponentType.UNSIGNED_SHORT : ComponentType.UNSIGNED_INT,
					count: written,
					type: 'SCALAR',
				});
			}
		}

		if (mesh.material !== null && materialIndexMap.has(mesh.material)) {
			primitive.material = materialIndexMap.get(mesh.material);
		}

		json.meshes.push({ name: mesh.name, primitives: [primitive] });
		meshIndexMap.set(index, json.meshes.length - 1);
	});

	// ------------------------------------------------------------ nodes
	const nodes = scene.nodes.length
		? scene.nodes
		: scene.meshes.map((mesh, i) => ({ name: mesh.name, mesh: i, matrix: null }));

	for (const node of nodes) {
		const meshIndex = meshIndexMap.get(node.mesh);
		if (meshIndex === undefined) continue;

		const entry = { name: node.name, mesh: meshIndex };
		if (node.matrix && node.matrix.length === 16 && node.matrix.every(Number.isFinite)) {
			const isIdentity = node.matrix.every((v, i) => Math.abs(v - (i % 5 === 0 ? 1 : 0)) < 1e-9);
			if (!isIdentity) entry.matrix = node.matrix;
		}

		json.nodes.push(entry);
		json.scenes[0].nodes.push(json.nodes.length - 1);
	}

	// ------------------------------------------------------------- skins
	//
	// Engines upload skinning matrices that already fold in each bone's inverse
	// bind matrix, so a joint node carrying that matrix with an identity IBM
	// reproduces the captured pose exactly while keeping the rig posable.
	if (scene.skins.length) {
		json.skins = [];

		scene.skins.forEach((skin, skinIndex) => {
			if (!skin.matrices.length) return;

			const jointNodes = skin.matrices.map((matrix, jointIndex) => {
				const entry = { name: `${skin.name}_joint_${jointIndex}` };
				const usable = Array.isArray(matrix) && matrix.length === 16 && matrix.every(Number.isFinite);
				if (usable) entry.matrix = matrix;
				json.nodes.push(entry);
				const nodeIndex = json.nodes.length - 1;
				json.scenes[0].nodes.push(nodeIndex);
				return nodeIndex;
			});

			const inverseBind = new Float32Array(skin.matrices.length * 16);
			for (let i = 0; i < skin.matrices.length; i++) {
				for (let c = 0; c < 16; c++) inverseBind[i * 16 + c] = c % 5 === 0 ? 1 : 0;
			}

			const viewIndex = bin.addView(inverseBind);
			const accessorIndex = addAccessor({
				bufferView: viewIndex,
				componentType: ComponentType.FLOAT,
				count: skin.matrices.length,
				type: 'MAT4',
			});

			json.skins.push({
				name: skin.name,
				joints: jointNodes,
				inverseBindMatrices: accessorIndex,
			});

			// Attach the skin to every node whose mesh declares it.
			scene.meshes.forEach((mesh, meshSourceIndex) => {
				if (mesh.skin !== skinIndex) return;
				const targetMesh = meshIndexMap.get(meshSourceIndex);
				if (targetMesh === undefined) return;
				for (const node of json.nodes) {
					if (node.mesh === targetMesh) node.skin = json.skins.length - 1;
				}
			});
		});

		if (!json.skins.length) delete json.skins;
	}

	// Nothing survived; emit a valid but empty document rather than a broken one.
	if (!json.nodes.length) {
		json.scenes[0].nodes = [];
	}

	// ---------------------------------------------------------- assemble
	const binary = bin.concat();
	json.bufferViews = bin.bufferViews;
	json.buffers = binary.byteLength ? [{ byteLength: binary.byteLength }] : [];

	// Empty arrays are invalid in glTF; drop them entirely.
	for (const key of ['materials', 'textures', 'images', 'samplers', 'accessors', 'bufferViews', 'buffers', 'meshes', 'nodes']) {
		if (Array.isArray(json[key]) && json[key].length === 0) delete json[key];
	}

	const jsonBytes = padTo4(new TextEncoder().encode(JSON.stringify(json)), 0x20);
	const binBytes = binary.byteLength ? padTo4(binary, 0x00) : null;

	const totalLength = 12 + 8 + jsonBytes.byteLength + (binBytes ? 8 + binBytes.byteLength : 0);
	const out = new Uint8Array(totalLength);
	const view = new DataView(out.buffer);
	let offset = 0;

	view.setUint32(offset, MAGIC, true); offset += 4;
	view.setUint32(offset, 2, true); offset += 4;
	view.setUint32(offset, totalLength, true); offset += 4;

	view.setUint32(offset, jsonBytes.byteLength, true); offset += 4;
	view.setUint32(offset, CHUNK_JSON, true); offset += 4;
	out.set(jsonBytes, offset); offset += jsonBytes.byteLength;

	if (binBytes) {
		view.setUint32(offset, binBytes.byteLength, true); offset += 4;
		view.setUint32(offset, CHUNK_BIN, true); offset += 4;
		out.set(binBytes, offset);
	}

	return { files: [{ name: `${basename}.glb`, data: out }] };
}

function padTo4(bytes, fill) {
	const remainder = bytes.byteLength % 4;
	if (remainder === 0) return bytes;
	const padded = new Uint8Array(bytes.byteLength + (4 - remainder));
	padded.set(bytes);
	padded.fill(fill, bytes.byteLength);
	return padded;
}

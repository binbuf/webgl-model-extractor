/**
 * Backend-agnostic scene representation.
 *
 * Both the WebGL and WebGPU capture paths produce this; every exporter consumes
 * only this. Its shape deliberately mirrors glTF's object graph (nodes ->
 * meshes -> primitives -> accessors/materials) so the GLB writer is close to a
 * direct serialisation, while remaining simple enough for the OBJ writer.
 */

export const PrimitiveMode = {
	POINTS: 0,
	LINES: 1,
	LINE_LOOP: 2,
	LINE_STRIP: 3,
	TRIANGLES: 4,
	TRIANGLE_STRIP: 5,
	TRIANGLE_FAN: 6,
};

/** Semantic attribute names, matching glTF conventions. */
export const Semantic = {
	POSITION: 'POSITION',
	NORMAL: 'NORMAL',
	TANGENT: 'TANGENT',
	TEXCOORD_0: 'TEXCOORD_0',
	TEXCOORD_1: 'TEXCOORD_1',
	COLOR_0: 'COLOR_0',
	JOINTS_0: 'JOINTS_0',
	WEIGHTS_0: 'WEIGHTS_0',
};

export const IDENTITY = Object.freeze([
	1, 0, 0, 0,
	0, 1, 0, 0,
	0, 0, 1, 0,
	0, 0, 0, 1,
]);

export class Scene {
	constructor(meta = {}) {
		this.meta = {
			source: typeof location !== 'undefined' ? location.href : '',
			createdAt: new Date().toISOString(),
			...meta,
		};
		this.nodes = [];
		this.meshes = [];
		this.materials = [];
		this.images = [];
		this.samplers = [];
		this.skins = [];

		/** meshKey -> mesh index, for deduplication. */
		this._meshIndex = new Map();
		/** image cache key -> image index. */
		this._imageIndex = new Map();
		/** material cache key -> material index. */
		this._materialIndex = new Map();

		this.warnings = [];
	}

	warn(message, detail) {
		this.warnings.push(detail === undefined ? message : `${message}: ${detail}`);
	}

	/**
	 * @param {object} image { name, mimeType, data: Uint8Array, width, height, key }
	 * @returns {number} image index
	 */
	addImage(image) {
		if (image.key && this._imageIndex.has(image.key)) return this._imageIndex.get(image.key);
		const index = this.images.length;
		this.images.push({
			name: image.name ?? `image_${index}`,
			mimeType: image.mimeType ?? 'image/png',
			data: image.data,
			width: image.width ?? 0,
			height: image.height ?? 0,
		});
		if (image.key) this._imageIndex.set(image.key, index);
		return index;
	}

	/**
	 * @param {object} material glTF-ish material description. Texture slots hold
	 *   image indices: { baseColor, normal, metallicRoughness, emissive, occlusion }
	 */
	addMaterial(material) {
		const key = material.key ?? JSON.stringify({
			t: material.textures ?? null,
			c: material.baseColorFactor ?? null,
		});
		if (this._materialIndex.has(key)) {
			// Fill any slot the existing material left empty rather than returning it
			// untouched. Two draws can agree on a key while one of them resolved a
			// texture the other could not — a first-wins cache silently kept the
			// poorer of the two.
			const existing = this.materials[this._materialIndex.get(key)];
			for (const [slot, image] of Object.entries(material.textures ?? {})) {
				if (existing.textures[slot] === undefined) existing.textures[slot] = image;
			}
			return this._materialIndex.get(key);
		}

		const index = this.materials.length;
		this.materials.push({
			name: material.name ?? `material_${index}`,
			baseColorFactor: material.baseColorFactor ?? [1, 1, 1, 1],
			metallicFactor: material.metallicFactor ?? 0,
			roughnessFactor: material.roughnessFactor ?? 1,
			emissiveFactor: material.emissiveFactor ?? [0, 0, 0],
			doubleSided: material.doubleSided ?? true,
			alphaMode: material.alphaMode ?? 'OPAQUE',
			textures: material.textures ?? {},
		});
		this._materialIndex.set(key, index);
		return index;
	}

	/**
	 * @param {object} mesh
	 *   { name, attributes: { POSITION: {array, components}, ... },
	 *     indices: TypedArray|null, mode, material, dedupeKey }
	 * @returns {number} mesh index
	 */
	addMesh(mesh) {
		if (mesh.dedupeKey && this._meshIndex.has(mesh.dedupeKey)) {
			return this._meshIndex.get(mesh.dedupeKey);
		}
		const index = this.meshes.length;
		this.meshes.push({
			name: mesh.name ?? `mesh_${index}`,
			attributes: mesh.attributes ?? {},
			indices: mesh.indices ?? null,
			mode: mesh.mode ?? PrimitiveMode.TRIANGLES,
			material: mesh.material ?? null,
			skin: mesh.skin ?? null,
		});
		if (mesh.dedupeKey) this._meshIndex.set(mesh.dedupeKey, index);
		return index;
	}

	/**
	 * @param {object} skin { name, matrices: number[][] } — one skinning matrix
	 *   per joint, already combining the bone's world transform with its inverse
	 *   bind matrix (which is what engines upload to the shader).
	 * @returns {number} skin index
	 */
	addSkin(skin) {
		const index = this.skins.length;
		this.skins.push({
			name: skin.name ?? `skin_${index}`,
			matrices: skin.matrices ?? [],
		});
		return index;
	}

	/** @returns {number} node index */
	addNode(node) {
		const index = this.nodes.length;
		this.nodes.push({
			name: node.name ?? `node_${index}`,
			mesh: node.mesh ?? null,
			matrix: node.matrix ? Array.from(node.matrix) : null,
			skin: node.skin ?? null,
			children: node.children ?? [],
		});
		return index;
	}

	get stats() {
		let vertices = 0;
		let triangles = 0;
		for (const mesh of this.meshes) {
			const position = mesh.attributes[Semantic.POSITION];
			if (position) vertices += position.array.length / (position.components || 3);
			const count = mesh.indices
				? mesh.indices.length
				: (position ? position.array.length / (position.components || 3) : 0);
			switch (mesh.mode) {
				case PrimitiveMode.TRIANGLES: triangles += Math.floor(count / 3); break;
				case PrimitiveMode.TRIANGLE_STRIP:
				case PrimitiveMode.TRIANGLE_FAN: triangles += Math.max(0, count - 2); break;
				default: break;
			}
		}
		return {
			nodes: this.nodes.length,
			meshes: this.meshes.length,
			materials: this.materials.length,
			images: this.images.length,
			vertices: Math.round(vertices),
			triangles,
			warnings: this.warnings.length,
		};
	}

	isEmpty() {
		return this.meshes.length === 0;
	}
}

/** Column-major mat4 * vec3 (w assumed 1), matching WebGL uniform layout. */
export function transformPoint(m, x, y, z) {
	return [
		m[0] * x + m[4] * y + m[8] * z + m[12],
		m[1] * x + m[5] * y + m[9] * z + m[13],
		m[2] * x + m[6] * y + m[10] * z + m[14],
	];
}

export function isIdentity(m) {
	if (!m) return true;
	for (let i = 0; i < 16; i++) {
		if (Math.abs(m[i] - IDENTITY[i]) > 1e-6) return false;
	}
	return true;
}

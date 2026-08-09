/**
 * Wavefront OBJ + MTL writer (legacy path).
 *
 * Ported from the original BuildOBJ/BuildMTL, now reading the shared Scene IR.
 * Retained for tools that cannot ingest glTF, but note the format's ceiling:
 * one UV set, no PBR, no vertex colors, no skinning, no node hierarchy. Node
 * transforms are therefore baked into positions here, since OBJ has nowhere
 * else to put them.
 */

import { PrimitiveMode, Semantic, transformPoint, isIdentity } from '../shared/ir.js';

/** Expand a primitive's index list into flat triangles. */
function triangleIndices(mesh, vertexCount) {
	const source = mesh.indices ?? null;
	const count = source ? source.length : vertexCount;
	const at = i => (source ? source[i] : i);
	const out = [];

	switch (mesh.mode) {
		case PrimitiveMode.TRIANGLES:
			for (let i = 0; i + 2 < count; i += 3) out.push(at(i), at(i + 1), at(i + 2));
			break;
		case PrimitiveMode.TRIANGLE_STRIP:
			for (let i = 0; i + 2 < count; i++) {
				// Every other triangle is wound backwards.
				if (i % 2 === 0) out.push(at(i), at(i + 1), at(i + 2));
				else out.push(at(i), at(i + 2), at(i + 1));
			}
			break;
		case PrimitiveMode.TRIANGLE_FAN:
			for (let i = 1; i + 1 < count; i++) out.push(at(0), at(i), at(i + 1));
			break;
		default:
			break; // points and lines have no OBJ face representation
	}
	return out;
}

function formatFloat(n) {
	if (!Number.isFinite(n)) return '0';
	// Six decimals is beyond the precision of the float32 source data.
	return Number(n.toFixed(6)).toString();
}

/**
 * @param {import('../shared/ir.js').Scene} scene
 * @returns {{files: Array<{name: string, data: string|Uint8Array}>}}
 */
export function exportOBJ(scene, { basename = 'rip' } = {}) {
	const files = [];
	const obj = [];
	const mtl = [];
	const usedMaterials = new Set();

	obj.push(`# WebGL Ripper`);
	obj.push(`# source: ${scene.meta.source}`);
	obj.push(`# captured: ${scene.meta.createdAt}`);
	obj.push(`mtllib ${basename}.mtl`);

	// OBJ indices are file-global and 1-based, so we accumulate offsets.
	let positionBase = 1;
	let normalBase = 1;
	let uvBase = 1;

	const nodes = scene.nodes.length
		? scene.nodes
		: scene.meshes.map((_, i) => ({ name: `mesh_${i}`, mesh: i, matrix: null }));

	for (const node of nodes) {
		if (node.mesh === null || node.mesh === undefined) continue;
		const mesh = scene.meshes[node.mesh];
		if (!mesh) continue;

		const position = mesh.attributes[Semantic.POSITION];
		if (!position || !position.array.length) continue;

		const normal = mesh.attributes[Semantic.NORMAL] ?? null;
		const uv = mesh.attributes[Semantic.TEXCOORD_0] ?? null;
		const pComponents = position.components || 3;
		const vertexCount = Math.floor(position.array.length / pComponents);

		obj.push(`o ${sanitize(node.name)}`);

		const matrix = isIdentity(node.matrix) ? null : node.matrix;
		for (let v = 0; v < vertexCount; v++) {
			const i = v * pComponents;
			let x = position.array[i];
			let y = position.array[i + 1];
			let z = pComponents > 2 ? position.array[i + 2] : 0;
			if (matrix) [x, y, z] = transformPoint(matrix, x, y, z);
			obj.push(`v ${formatFloat(x)} ${formatFloat(y)} ${formatFloat(z)}`);
		}

		if (normal) {
			const nComponents = normal.components || 3;
			const normalCount = Math.floor(normal.array.length / nComponents);
			for (let v = 0; v < normalCount; v++) {
				const i = v * nComponents;
				obj.push(`vn ${formatFloat(normal.array[i])} ${formatFloat(normal.array[i + 1])} ${formatFloat(normal.array[i + 2] ?? 0)}`);
			}
		}

		if (uv) {
			const uComponents = uv.components || 2;
			const uvCount = Math.floor(uv.array.length / uComponents);
			for (let v = 0; v < uvCount; v++) {
				const i = v * uComponents;
				obj.push(`vt ${formatFloat(uv.array[i])} ${formatFloat(uv.array[i + 1] ?? 0)}`);
			}
		}

		const materialName = mesh.material !== null && scene.materials[mesh.material]
			? sanitize(scene.materials[mesh.material].name)
			: 'default';
		obj.push(`usemtl ${materialName}`);
		obj.push('s 1');
		if (mesh.material !== null) usedMaterials.add(mesh.material);

		const tris = triangleIndices(mesh, vertexCount);
		const hasNormals = Boolean(normal);
		const hasUVs = Boolean(uv);

		for (let i = 0; i + 2 < tris.length; i += 3) {
			const parts = [];
			for (let k = 0; k < 3; k++) {
				const idx = tris[i + k];
				const p = positionBase + idx;
				if (hasUVs && hasNormals) parts.push(`${p}/${uvBase + idx}/${normalBase + idx}`);
				else if (hasUVs) parts.push(`${p}/${uvBase + idx}`);
				else if (hasNormals) parts.push(`${p}//${normalBase + idx}`);
				else parts.push(`${p}`);
			}
			obj.push(`f ${parts.join(' ')}`);
		}

		positionBase += vertexCount;
		if (normal) normalBase += Math.floor(normal.array.length / (normal.components || 3));
		if (uv) uvBase += Math.floor(uv.array.length / (uv.components || 2));
	}

	// ------------------------------------------------------------------ MTL
	mtl.push('# WebGL Ripper');
	if (!usedMaterials.size) {
		mtl.push('newmtl default', 'Kd 0.8 0.8 0.8');
	}
	for (const index of usedMaterials) {
		const material = scene.materials[index];
		if (!material) continue;
		mtl.push(`newmtl ${sanitize(material.name)}`);
		const [r, g, b] = material.baseColorFactor;
		mtl.push(`Kd ${formatFloat(r)} ${formatFloat(g)} ${formatFloat(b)}`);
		mtl.push(`d ${formatFloat(material.baseColorFactor[3] ?? 1)}`);

		const slots = [
			['baseColor', 'map_Kd'],
			['normal', 'norm'],
			['metallicRoughness', 'map_Pr'],
			['emissive', 'map_Ke'],
		];
		for (const [slot, keyword] of slots) {
			const imageIndex = material.textures?.[slot];
			if (imageIndex === undefined || imageIndex === null) continue;
			const image = scene.images[imageIndex];
			if (!image) continue;
			mtl.push(`${keyword} ${imageFilename(image, imageIndex)}`);
		}
	}

	files.push({ name: `${basename}.obj`, data: obj.join('\n') + '\n' });
	files.push({ name: `${basename}.mtl`, data: mtl.join('\n') + '\n' });

	scene.images.forEach((image, index) => {
		if (image.data) files.push({ name: imageFilename(image, index), data: image.data });
	});

	return { files };
}

function imageFilename(image, index) {
	const ext = image.mimeType === 'image/jpeg' ? 'jpg' : 'png';
	return `${sanitize(image.name) || `image_${index}`}.${ext}`;
}

function sanitize(name) {
	return String(name ?? '').replace(/[^\w.-]/g, '_');
}

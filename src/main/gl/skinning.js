/**
 * Skinned mesh capture.
 *
 * A rigged character whose vertices are exported as-is comes out in bind pose,
 * because the skinning happens in the vertex shader and never touches the
 * buffer we read. There are two ways to recover the real thing, and this module
 * takes the one that keeps the rig usable rather than freezing a single frame.
 *
 * Engines upload the *skinning matrix* per bone — already the product of the
 * bone's world transform and its inverse bind matrix:
 *
 *     v' = sum_i weight_i * boneMatrix[joint_i] * v
 *
 * glTF computes the same sum as `jointMatrix_i = jointNodeGlobal_i * IBM_i`.
 * So emitting one joint node per bone carrying `boneMatrix[i]` as its transform,
 * with identity inverse bind matrices, reproduces the pose exactly — and leaves
 * the joints addressable, so the result is still posable in a DCC tool.
 */

import { log } from '../../shared/log.js';

/** Uniform names that hold an array of bone/skinning matrices. */
const BONE_MATRIX_NAMES = new Set([
	'bonematrices', 'bonematrix', 'bones', 'ubones', 'u_bones', 'boneglobalmatrices',
	'jointmatrix', 'jointmatrices', 'ujointmatrix', 'skinmatrices', 'matrix_pose',
	'bonetransforms', 'u_bonematrices', 'boneglobaltransforms', 'skinningmatrices',
]);

/** Engines that exceed the uniform limit pack bones into a texture instead. */
const BONE_TEXTURE_NAMES = new Set(['bonetexture', 'ubonetexture', 'jointtexture', 'texture_pose']);

export function looksLikeBoneMatrixUniform(name) {
	const normalized = String(name ?? '').toLowerCase().replace(/\[\d*\]$/, '');
	if (BONE_MATRIX_NAMES.has(normalized)) return true;
	const stripped = normalized.replace(/^(u_|u|s_)/, '');
	return BONE_MATRIX_NAMES.has(stripped);
}

export function looksLikeBoneTextureUniform(name) {
	const normalized = String(name ?? '').toLowerCase().replace(/\[\d*\]$/, '');
	return BONE_TEXTURE_NAMES.has(normalized)
		|| BONE_TEXTURE_NAMES.has(normalized.replace(/^(u_|u|s_)/, ''));
}

/**
 * Read the bone matrix array bound to the current program.
 *
 * @returns {{matrices: number[][], uniform: string}|null}
 */
export function readBoneMatrices(gl, program, uniforms) {
	if (!program || !uniforms?.length) return null;

	for (const uniform of uniforms) {
		if (uniform.type !== gl.FLOAT_MAT4) continue;
		if (uniform.size <= 1) continue;
		if (!looksLikeBoneMatrixUniform(uniform.name)) continue;

		try {
			// Array uniforms are addressed by their first element.
			const base = uniform.name.replace(/\[\d*\]$/, '');
			const location = gl.getUniformLocation(program, `${base}[0]`)
				?? gl.getUniformLocation(program, base);
			if (!location) continue;

			const flat = gl.getUniform(program, location);
			if (!flat || flat.length < 16) continue;

			const count = Math.floor(flat.length / 16);
			const matrices = [];
			for (let i = 0; i < count; i++) {
				matrices.push(Array.from(flat.subarray(i * 16, i * 16 + 16)));
			}

			log.debug('geometry', `read ${count} bone matrices from "${base}"`);
			return { matrices, uniform: base };
		} catch (error) {
			log.debug('geometry', `could not read bone matrices from ${uniform.name}:`, error);
		}
	}

	// Bone textures need a separate decode path; say so rather than silently
	// exporting a bind-pose mesh that looks broken.
	for (const uniform of uniforms) {
		if (uniform.type === gl.SAMPLER_2D && looksLikeBoneTextureUniform(uniform.name)) {
			log.info('geometry', `skeleton is stored in a bone texture ("${uniform.name}"); exporting bind pose with skin data`);
			return null;
		}
	}

	return null;
}

/**
 * Restrict a skin to the joints a mesh actually references, and remap its
 * JOINTS_0 indices to match. Shaders commonly declare far more bone slots than
 * any one mesh uses, and glTF validators flag joints that nothing references.
 *
 * @returns {{matrices: number[][], remapped: Uint16Array}|null}
 */
export function compactSkin(boneMatrices, jointsAttribute) {
	if (!boneMatrices?.length || !jointsAttribute?.array?.length) return null;

	const source = jointsAttribute.array;
	const used = new Map(); // original index -> compact index
	const remapped = new Uint16Array(source.length);

	for (let i = 0; i < source.length; i++) {
		const original = Math.max(0, Math.round(source[i]));
		if (original >= boneMatrices.length) {
			// Out-of-range joint: pin to 0, whose weight is usually the dominant one.
			remapped[i] = 0;
			if (!used.has(0)) used.set(0, used.size);
			remapped[i] = used.get(0);
			continue;
		}
		if (!used.has(original)) used.set(original, used.size);
		remapped[i] = used.get(original);
	}

	const matrices = new Array(used.size);
	for (const [original, compact] of used) matrices[compact] = boneMatrices[original];

	log.debug('geometry', `skin compacted from ${boneMatrices.length} to ${matrices.length} joints`);
	return { matrices, remapped };
}

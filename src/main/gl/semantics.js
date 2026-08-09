/**
 * Deciding what each vertex attribute *means*.
 *
 * This is the single biggest determinant of whether a capture works at all. The
 * original approach was one hardcoded list of attribute names, annotated with
 * the specific sites it had been reverse-engineered against — so any engine
 * using different or minified names produced zero geometry with no explanation.
 *
 * Three tiers, most authoritative first:
 *
 *   1. Shader analysis. The attribute that flows into gl_Position *is* the
 *      position, whatever it is called. Likewise, the attribute that reaches a
 *      texture sampler's coordinate argument is a UV. This is derived from the
 *      shader the page itself compiled, so it holds for minified code.
 *   2. Structural inference. Component count, type and value distribution:
 *      unit-length 3-vectors are normals, 2-vectors clustered in 0..1 are UVs,
 *      4-component normalized ubytes are colors, and so on.
 *   3. The legacy name tables, as a last resort.
 */

import { Semantic } from '../../shared/ir.js';
import { log } from '../../shared/log.js';
import { GLType } from './geometry.js';

const isByteType = type => type === GLType.UNSIGNED_BYTE || type === GLType.BYTE;

// ------------------------------------------------------------ tier 3 tables

const NAME_TABLE = new Map();

function registerNames(semantic, names) {
	for (const name of names) NAME_TABLE.set(name, semantic);
}

registerNames(Semantic.POSITION, [
	'position', 'vertex', 'avertexposition', 'avertex', 'aposition', 'vposition',
	'vertexposition', 'vertex_position', 's_attribute_0', 'a_pos', 'a_position',
	'in_position', 'inposition', 'pos', 'p',
]);
registerNames(Semantic.NORMAL, [
	'normal', 'anormal', 'avertexnormal', 'vnormal', 'vertexnormal',
	'vertex_normal', 's_attribute_1', 'a_normal', 'in_normal', 'innormal',
]);
registerNames(Semantic.TEXCOORD_0, [
	'uv', 'uv0', 'texcoord', 'texcoords', 'texcoord0', 'atexturecoord',
	'atexcoord', 'vtexcoord', 'vertextexcoord', 'vertex_texcoord0', 'a_uv',
	'a_texcoord', 'in_texcoord', 'intexcoord', 'st',
]);
registerNames(Semantic.TEXCOORD_1, ['uv1', 'texcoord1', 'vertex_texcoord1', 'a_uv1', 'atexcoord1']);
registerNames(Semantic.TANGENT, ['tangent', 'atangent', 'vertex_tangent', 'a_tangent', 'in_tangent']);
registerNames(Semantic.COLOR_0, ['color', 'acolor', 'vertexcolor', 'vertex_color', 'a_color', 'in_color', 'colour']);
registerNames(Semantic.JOINTS_0, [
	'joints', 'joint', 'ajoint', 'boneindices', 'bone_indices', 'skinindex',
	'skinindices', 'a_joints', 'vertex_boneindices', 'blendindices',
]);
registerNames(Semantic.WEIGHTS_0, [
	'weights', 'weight', 'aweight', 'boneweights', 'bone_weights', 'skinweight',
	'skinweights', 'a_weights', 'vertex_boneweights', 'blendweights',
]);

function byName(name) {
	if (!name) return null;
	const normalized = String(name).toLowerCase().replace(/\[\d*\]$/, '');
	if (NAME_TABLE.has(normalized)) return NAME_TABLE.get(normalized);
	// Tolerate common prefixes that carry no meaning.
	const stripped = normalized.replace(/^(a_|a|v_|in_|i_|attr_|vs_)/, '');
	return NAME_TABLE.get(stripped) ?? null;
}

// --------------------------------------------------------- shader analysis

function stripComments(source) {
	return source
		.replace(/\/\*[\s\S]*?\*\//g, ' ')
		.replace(/\/\/[^\n]*/g, ' ');
}

const IDENTIFIER = /[A-Za-z_][A-Za-z0-9_]*/g;

/** GLSL keywords and builtins that are never a data dependency we care about. */
const NOISE = new Set([
	'if', 'else', 'for', 'while', 'do', 'return', 'break', 'continue', 'discard',
	'void', 'bool', 'int', 'uint', 'float', 'double', 'true', 'false',
	'vec2', 'vec3', 'vec4', 'ivec2', 'ivec3', 'ivec4', 'uvec2', 'uvec3', 'uvec4',
	'bvec2', 'bvec3', 'bvec4', 'mat2', 'mat3', 'mat4', 'mat3x3', 'mat4x4',
	'sampler2D', 'samplerCube', 'sampler2DArray', 'sampler3D',
	'highp', 'mediump', 'lowp', 'precision', 'uniform', 'attribute', 'varying',
	'in', 'out', 'inout', 'const', 'struct', 'layout', 'location', 'flat',
	'smooth', 'centroid', 'invariant', 'xyz', 'xy', 'xyzw', 'rgb', 'rgba', 'st',
	'normalize', 'length', 'dot', 'cross', 'mix', 'clamp', 'min', 'max', 'abs',
	'pow', 'sqrt', 'floor', 'ceil', 'mod', 'fract', 'sin', 'cos', 'tan',
	'texture', 'texture2D', 'textureCube', 'textureLod', 'texture2DLod',
	'gl_Position', 'gl_PointSize', 'gl_FragColor', 'gl_FragData', 'gl_VertexID',
	'gl_InstanceID', 'gl_FrontFacing', 'gl_PointCoord', 'gl_FragCoord',
]);

function identifiersIn(expression) {
	const out = new Set();
	IDENTIFIER.lastIndex = 0;
	let match;
	while ((match = IDENTIFIER.exec(expression))) {
		const id = match[0];
		if (!NOISE.has(id)) out.add(id);
	}
	return out;
}

/**
 * Top-level declarations of `attribute`/`in` and `varying`/`out`.
 * Brace depth is tracked so function parameters and locals are ignored.
 */
function parseDeclarations(source) {
	const attributes = new Map(); // name -> { type, location }
	const varyings = new Map();   // name -> { type }

	let depth = 0;
	for (const rawLine of source.split(/[;\n]/)) {
		const line = rawLine.trim();
		for (const ch of line) {
			if (ch === '{') depth++;
			else if (ch === '}') depth = Math.max(0, depth - 1);
		}
		if (depth > 0 || !line) continue;
		if (line.includes('(')) continue; // function signature or call

		const location = /layout\s*\(\s*location\s*=\s*(\d+)\s*\)/.exec(line);
		const decl = /(?:^|\s)(attribute|in|varying|out)\s+(?:(?:highp|mediump|lowp|flat|smooth|centroid)\s+)*(\w+)\s+(\w+)\s*$/
			.exec(line.replace(/layout\s*\([^)]*\)/, ' '));
		if (!decl) continue;

		const [, qualifier, type, name] = decl;
		if (qualifier === 'attribute' || qualifier === 'in') {
			attributes.set(name, { type, location: location ? Number(location[1]) : null });
		} else {
			varyings.set(name, { type });
		}
	}

	return { attributes, varyings };
}

/** Map of assigned identifier -> identifiers its value depends on. */
function buildDependencies(source) {
	const deps = new Map();

	const add = (target, expression) => {
		if (!target) return;
		const base = target.split(/[.[]/)[0].trim();
		if (!base || NOISE.has(base) && base !== 'gl_Position') return;
		if (!deps.has(base)) deps.set(base, new Set());
		for (const id of identifiersIn(expression)) deps.get(base).add(id);
	};

	// Split on braces as well as semicolons: the first statement of a block is
	// otherwise glued to the `{` that opens it ("void main() {  vUv = uv"),
	// and the leading tokens stop the assignment pattern from matching.
	for (const statement of source.split(/[;{}]/)) {
		const line = statement.trim();
		if (!line) continue;

		// Declaration with initializer: `vec4 worldPos = model * vec4(...)`.
		const declared = /^(?:(?:highp|mediump|lowp|const)\s+)*(?:vec[234]|mat[234]|float|int|uint|bool|ivec[234]|uvec[234])\s+(\w+)\s*=\s*([\s\S]+)$/
			.exec(line);
		if (declared) {
			add(declared[1], declared[2]);
			continue;
		}

		// Plain assignment, including compound forms.
		const assigned = /^([\w.[\]]+)\s*(?:\+|-|\*|\/)?=\s*([\s\S]+)$/.exec(line);
		if (assigned && !assigned[1].includes('(')) add(assigned[1], assigned[2]);
	}

	return deps;
}

/** Identifiers reachable from `root` through the dependency graph. */
function reachableFrom(deps, root, limit = 512) {
	const seen = new Set();
	const stack = [root];
	while (stack.length && seen.size < limit) {
		const current = stack.pop();
		const edges = deps.get(current);
		if (!edges) continue;
		for (const next of edges) {
			if (seen.has(next)) continue;
			seen.add(next);
			stack.push(next);
		}
	}
	return seen;
}

/** Varyings used as the coordinate argument of a texture sample. */
function textureCoordVaryings(fragmentSource) {
	const out = new Set();
	const call = /\btexture(?:2D|Cube|Lod|2DLod)?\s*\(\s*([^,]+),\s*([^),]+)/g;
	let match;
	while ((match = call.exec(fragmentSource))) {
		for (const id of identifiersIn(match[2])) out.add(id);
	}
	return out;
}

/**
 * Analyse a linked program's shader pair.
 * @returns {Map<string, string>} attribute name -> Semantic
 */
export function analyzeShaders(sources) {
	const result = new Map();
	if (!sources?.vertex) return result;

	try {
		const vertex = stripComments(sources.vertex);
		const fragment = sources.fragment ? stripComments(sources.fragment) : '';

		const { attributes, varyings } = parseDeclarations(vertex);
		if (!attributes.size) return result;

		const deps = buildDependencies(vertex);

		// --- POSITION: whatever gl_Position transitively depends on.
		const positionDeps = reachableFrom(deps, 'gl_Position');
		const positionCandidates = [...attributes.keys()].filter(name => positionDeps.has(name));
		if (positionCandidates.length) {
			// Prefer a 3- or 4-component candidate; skinning shaders also pull in
			// joints and weights, which are typically 4-component too, so break
			// ties on how directly the value reaches gl_Position.
			const ranked = positionCandidates
				.map(name => ({
					name,
					type: attributes.get(name).type,
					depth: distanceTo(deps, 'gl_Position', name),
				}))
				.filter(c => /^vec[34]$/.test(c.type))
				.sort((a, b) => a.depth - b.depth);
			if (ranked.length) result.set(ranked[0].name, Semantic.POSITION);
		}

		// --- TEXCOORD: attributes feeding a varying that is sampled with.
		if (fragment) {
			const coordVaryings = textureCoordVaryings(fragment);
			let slot = 0;
			for (const varyingName of coordVaryings) {
				if (!varyings.has(varyingName) && !deps.has(varyingName)) continue;
				const feeds = reachableFrom(deps, varyingName);
				for (const name of attributes.keys()) {
					if (!feeds.has(name) || result.has(name)) continue;
					if (!/^vec[23]$/.test(attributes.get(name).type)) continue;
					result.set(name, slot === 0 ? Semantic.TEXCOORD_0 : Semantic.TEXCOORD_1);
					slot++;
					break;
				}
				if (slot > 1) break;
			}
		}

		// --- Remaining attributes fall back to their names, which is still
		//     better than nothing when a shader is too convoluted to trace.
		for (const name of attributes.keys()) {
			if (result.has(name)) continue;
			const guess = byName(name);
			if (guess && ![...result.values()].includes(guess)) result.set(name, guess);
		}
	} catch (error) {
		log.debug('geometry', 'shader analysis failed, falling back to names:', error);
	}

	return result;
}

/** Shortest hop count from `root` to `target` in the dependency graph. */
function distanceTo(deps, root, target, limit = 32) {
	const queue = [[root, 0]];
	const seen = new Set([root]);
	while (queue.length) {
		const [current, depth] = queue.shift();
		if (depth > limit) break;
		for (const next of deps.get(current) ?? []) {
			if (next === target) return depth + 1;
			if (seen.has(next)) continue;
			seen.add(next);
			queue.push([next, depth + 1]);
		}
	}
	return limit + 1;
}

// -------------------------------------------------------- tier 2 structural

/**
 * Infer a semantic from the extracted values themselves.
 * @param {{array: Float32Array, components: number}} data
 * @param {object} attrib live attribute state (type, normalized)
 */
export function inferFromData(data, attrib) {
	if (!data || !data.array.length) return null;
	const { array, components } = data;
	const sampleCount = Math.min(64, Math.floor(array.length / components));
	if (!sampleCount) return null;

	let unitLength = 0;
	let inUnitRange = 0;
	let allIntegral = true;
	let sum01 = 0;

	for (let v = 0; v < sampleCount; v++) {
		const i = v * components;

		if (components === 3) {
			const x = array[i], y = array[i + 1], z = array[i + 2];
			const len = Math.hypot(x, y, z);
			if (Math.abs(len - 1) < 0.02) unitLength++;
		}

		if (components === 2) {
			const u = array[i], t = array[i + 1];
			if (u >= -0.001 && u <= 1.001 && t >= -0.001 && t <= 1.001) inUnitRange++;
		}

		for (let c = 0; c < components; c++) {
			const value = array[i + c];
			if (!Number.isInteger(value)) allIntegral = false;
			if (value >= 0 && value <= 1) sum01++;
		}
	}

	const fraction01 = sum01 / (sampleCount * components);

	if (components === 3 && unitLength / sampleCount > 0.9) return Semantic.NORMAL;
	if (components === 2 && inUnitRange / sampleCount > 0.8) return Semantic.TEXCOORD_0;
	// Restricted to byte-sized components on purpose. Any normalized integer is
	// by definition inside 0..1 once un-normalized, so "4 normalized components
	// in 0..1" also describes a quantized *position* — which is how Sketchfab
	// stores geometry, and matching it here classified every position as a colour
	// and dropped the entire draw for having none. Vertex colours in the wild are
	// 4 x UNSIGNED_BYTE; wider types are packed data, not colour.
	if (components === 4 && attrib?.normalized && fraction01 > 0.95 && isByteType(attrib?.type)) {
		return Semantic.COLOR_0;
	}
	if (components === 4 && allIntegral && !attrib?.normalized) return Semantic.JOINTS_0;
	if (components === 4 && fraction01 > 0.95 && !allIntegral) return Semantic.WEIGHTS_0;

	return null;
}

/**
 * Resolve a semantic for one attribute, trying each tier in order.
 *
 * @param {string} name declared attribute name
 * @param {Map<string,string>} shaderMap result of analyzeShaders
 * @param {object|null} data extracted values, for structural inference
 * @param {object} attrib live attribute state
 * @returns {{semantic: string|null, tier: number}}
 */
export function resolveSemantic(name, shaderMap, data, attrib) {
	const fromShader = shaderMap?.get(name);
	if (fromShader) return { semantic: fromShader, tier: 1 };

	const fromData = inferFromData(data, attrib);
	const fromName = byName(name);

	// Structural inference normally outranks the name table, because minified
	// engines name things arbitrarily. POSITION is the exception, and the
	// asymmetry is the reason: a draw whose position is mistaken for something
	// else is discarded whole, whereas a mislabelled colour costs one attribute.
	// So when the declared name is a recognised position spelling, it wins.
	if (fromName === Semantic.POSITION && fromData !== Semantic.POSITION) {
		return { semantic: Semantic.POSITION, tier: 3 };
	}

	if (fromData) return { semantic: fromData, tier: 2 };
	if (fromName) return { semantic: fromName, tier: 3 };

	return { semantic: null, tier: 0 };
}

export { byName as semanticFromName };

/**
 * Last-resort pick of which attribute is the position.
 *
 * A draw with no POSITION is discarded entirely, so when every tier has had its
 * say and none of them produced one, guessing is strictly better than throwing
 * the geometry away — the mesh is unusable either way if the guess is wrong, and
 * correct if it is right.
 *
 * Ranking, strongest signal first: attribute location 0 (essentially universal
 * for position), a position-ish name, and a component count that can describe a
 * point. Anything already claimed by a stronger semantic is left alone.
 *
 * @param {Array<{name: string, loc: number, semantic: string|null, components: number}>} candidates
 * @returns {object|null} the entry to reassign, or null when nothing is plausible
 */
export function choosePositionFallback(candidates) {
	let best = null;
	let bestScore = 0;

	for (const candidate of candidates) {
		if (candidate.semantic === Semantic.POSITION) return null;
		// Joints and weights are never a position, and reassigning a UV would
		// produce flat geometry rather than a recognisable model.
		if (candidate.semantic === Semantic.JOINTS_0 || candidate.semantic === Semantic.WEIGHTS_0) continue;
		if (candidate.components < 2) continue;

		let score = 0;
		if (candidate.loc === 0) score += 4;
		if (/vert|pos|xyz/i.test(candidate.name)) score += 4;
		if (candidate.components >= 3) score += 2;
		if (candidate.semantic === null) score += 1;

		if (score > bestScore) {
			bestScore = score;
			best = candidate;
		}
	}

	// A bare "it has three components" is not evidence; require a real signal.
	return bestScore >= 4 ? best : null;
}

// ------------------------------------------------------- quantization decode

/**
 * Decode uniform spellings, for when the shader source is unavailable.
 *
 * `findPositionDecode` reads the multiply-add out of the shader itself, which is
 * the right way round — but it needs the source, and a program whose source was
 * never observed still has its uniforms exposed through reflection. Falling back
 * to names recovers the decode for engines that ship a consistent vocabulary;
 * Sketchfab's `uQVS`/`uQVT` (quantized-vertex scale/translate) is the case this
 * was written against, where losing the decode leaves every mesh crushed into
 * the unit cube.
 */
const DECODE_SCALE_NAMES = /^u?(qvs|quantscale|quantizationscale|posscale|positionscale|decodescale|dequantscale)$/i;
const DECODE_OFFSET_NAMES = /^u?(qvt|quanttranslate|quantoffset|quantizationoffset|posoffset|positionoffset|decodeoffset|dequantoffset)$/i;

/**
 * @param {Array<{name: string}>} vectorUniformNames vec3/vec4 uniform names
 * @returns {{scale: string, offset: string}|null}
 */
export function findDecodeByName(vectorUniformNames) {
	let scale = null;
	let offset = null;
	for (const name of vectorUniformNames) {
		if (!scale && DECODE_SCALE_NAMES.test(name)) scale = name;
		if (!offset && DECODE_OFFSET_NAMES.test(name)) offset = name;
	}
	return scale && offset ? { scale, offset } : null;
}

/**
 * Find the scale/offset uniforms that expand a quantized position.
 *
 * Compressed meshes store positions as normalized integers and reconstruct them
 * in the vertex shader as `position * scale + offset`. Exporting the attribute
 * as read gives pre-decode values — a blob crammed into the unit cube rather
 * than a model.
 *
 * This matches the multiply-add itself rather than any engine's uniform names,
 * so it works wherever the pattern holds. The decode is frequently wrapped in a
 * helper function, meaning the multiplied operand is a parameter rather than the
 * attribute; requiring both operands to be declared uniforms is what keeps that
 * general without matching unrelated arithmetic.
 *
 * @param {string} vertexSource
 * @param {Set<string>} vectorUniforms names of vec3/vec4 uniforms
 * @returns {{scale: string, offset: string}|null}
 */
export function findPositionDecode(vertexSource, vectorUniforms) {
	if (!vertexSource || !vectorUniforms?.size) return null;

	try {
		const source = stripComments(vertexSource);
		const pattern = /([A-Za-z_]\w*)(?:\.[xyzw]+)?\s*\*\s*([A-Za-z_]\w*)(?:\.[xyzw]+)?\s*\+\s*([A-Za-z_]\w*)(?:\.[xyzw]+)?/g;

		const candidates = [];
		let match;
		while ((match = pattern.exec(source))) {
			const [, left, right, addend] = match;
			if (!vectorUniforms.has(addend)) continue;

			// Either operand may carry the scale: `v * uScale` or `uScale * v`.
			if (vectorUniforms.has(right) && !vectorUniforms.has(left)) {
				candidates.push({ scale: right, offset: addend, operand: left });
			} else if (vectorUniforms.has(left) && !vectorUniforms.has(right)) {
				candidates.push({ scale: left, offset: addend, operand: right });
			}
		}

		if (!candidates.length) return null;

		// Deduplicate: the same decode often appears in several expressions.
		const unique = new Map();
		for (const candidate of candidates) {
			unique.set(`${candidate.scale}|${candidate.offset}`, candidate);
		}

		const list = [...unique.values()];
		if (list.length > 1) {
			log.debug('geometry', `several decode candidates found, using the first: ${list.map(c => `${c.scale}/${c.offset}`).join(', ')}`);
		}

		return { scale: list[0].scale, offset: list[0].offset };
	} catch (error) {
		log.debug('geometry', 'decode detection failed:', error);
		return null;
	}
}

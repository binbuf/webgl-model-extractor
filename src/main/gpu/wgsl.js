/**
 * WGSL vertex shader analysis.
 *
 * The WebGPU equivalent of the GLSL dataflow pass: find which `@location(n)`
 * input reaches the `@builtin(position)` output, since that input *is* the
 * position regardless of naming. WGSL makes this more tractable than GLSL —
 * locations are explicit integers, so the result maps directly onto the
 * shaderLocation values in the pipeline's vertex layout.
 */

import { Semantic } from '../../shared/ir.js';
import { log } from '../../shared/log.js';

function stripComments(source) {
	return source
		.replace(/\/\*[\s\S]*?\*\//g, ' ')
		.replace(/\/\/[^\n]*/g, ' ');
}

const IDENTIFIER = /[A-Za-z_][A-Za-z0-9_]*/g;

const NOISE = new Set([
	'let', 'var', 'const', 'fn', 'return', 'struct', 'if', 'else', 'for', 'while',
	'loop', 'break', 'continue', 'switch', 'case', 'default', 'discard',
	'f32', 'f16', 'i32', 'u32', 'bool', 'vec2', 'vec3', 'vec4', 'mat2x2', 'mat3x3',
	'mat4x4', 'mat3x4', 'mat4x3', 'array', 'ptr', 'atomic', 'sampler',
	'texture_2d', 'texture_cube', 'textureSample', 'textureLoad', 'normalize',
	'length', 'dot', 'cross', 'mix', 'clamp', 'min', 'max', 'abs', 'pow', 'sqrt',
	'floor', 'ceil', 'fract', 'sin', 'cos', 'tan', 'select', 'position',
	'vertex', 'fragment', 'compute', 'builtin', 'location', 'group', 'binding',
	'xyz', 'xy', 'xyzw', 'rgb', 'rgba', 'w', 'x', 'y', 'z',
]);

function identifiersIn(expression) {
	const out = new Set();
	IDENTIFIER.lastIndex = 0;
	let match;
	while ((match = IDENTIFIER.exec(expression))) {
		if (!NOISE.has(match[0])) out.add(match[0]);
	}
	return out;
}

/**
 * Struct field and parameter declarations carrying `@location(n)`.
 * @returns {Map<string, number>} identifier -> shader location
 */
function parseLocations(source) {
	const locations = new Map();
	const pattern = /@location\s*\(\s*(\d+)\s*\)\s*(?:@\w+(?:\([^)]*\))?\s*)*([A-Za-z_]\w*)\s*:/g;
	let match;
	while ((match = pattern.exec(source))) {
		locations.set(match[2], Number(match[1]));
	}
	return locations;
}

/** Structs whose fields carry locations, so `input.foo` can be resolved. */
function parseInputStructs(source) {
	const structs = new Map(); // struct name -> Map(field -> location)
	const pattern = /struct\s+([A-Za-z_]\w*)\s*\{([^}]*)\}/g;
	let match;
	while ((match = pattern.exec(source))) {
		const fields = parseLocations(match[2]);
		if (fields.size) structs.set(match[1], fields);
	}
	return structs;
}

/** Parameter name -> struct type, for `fn vs(in: VertexInput)`. */
function parseParamTypes(signature) {
	const types = new Map();
	const pattern = /([A-Za-z_]\w*)\s*:\s*([A-Za-z_]\w*)/g;
	let match;
	while ((match = pattern.exec(signature))) types.set(match[1], match[2]);
	return types;
}

function buildDependencies(body) {
	const deps = new Map();

	const add = (target, expression) => {
		const base = target.trim();
		if (!base) return;
		if (!deps.has(base)) deps.set(base, new Set());
		for (const id of identifiersIn(expression)) deps.get(base).add(id);
		// Field accesses matter: `out.position = ...` depends on `in.pos`.
		for (const access of expression.matchAll(/([A-Za-z_]\w*)\s*\.\s*([A-Za-z_]\w*)/g)) {
			deps.get(base).add(`${access[1]}.${access[2]}`);
		}
	};

	for (const statement of body.split(/[;{}]/)) {
		const line = statement.trim();
		if (!line) continue;

		const declared = /^(?:let|var|const)\s+([A-Za-z_]\w*)(?:\s*:\s*[^=]+)?=\s*([\s\S]+)$/.exec(line);
		if (declared) {
			add(declared[1], declared[2]);
			continue;
		}

		const assigned = /^([A-Za-z_][\w.]*)\s*=\s*([\s\S]+)$/.exec(line);
		if (assigned) {
			add(assigned[1], assigned[2]);
			continue;
		}

		const returned = /^return\s+([\s\S]+)$/.exec(line);
		if (returned) add('@return', returned[1]);
	}

	return deps;
}

function reachableFrom(deps, roots, limit = 512) {
	const seen = new Set();
	const stack = [...roots];
	while (stack.length && seen.size < limit) {
		const current = stack.pop();
		for (const next of deps.get(current) ?? []) {
			if (seen.has(next)) continue;
			seen.add(next);
			stack.push(next);
			// `in.pos` also implies a dependency on `in`.
			const dot = next.indexOf('.');
			if (dot > 0 && !seen.has(next.slice(0, dot))) stack.push(next.slice(0, dot));
		}
	}
	return seen;
}

/**
 * @param {string} code WGSL source
 * @param {string} entryPoint vertex entry point name, if known
 * @returns {Map<number, string>} shader location -> Semantic
 */
export function analyzeWGSL(code, entryPoint) {
	const result = new Map();
	if (!code) return result;

	try {
		const source = stripComments(code);
		const structs = parseInputStructs(source);

		// Locate the vertex entry point and its body.
		const entryPattern = entryPoint
			? new RegExp(`@vertex[\\s\\S]{0,200}?fn\\s+${entryPoint}\\s*\\(([\\s\\S]*?)\\)([\\s\\S]*)`, 'm')
			: /@vertex[\s\S]{0,200}?fn\s+\w+\s*\(([\s\S]*?)\)([\s\S]*)/m;
		const entry = entryPattern.exec(source);
		if (!entry) return result;

		const signature = entry[1];
		const rest = entry[2];
		const bodyStart = rest.indexOf('{');
		const body = bodyStart === -1 ? '' : rest.slice(bodyStart);

		const paramTypes = parseParamTypes(signature);
		const paramLocations = parseLocations(signature);

		// Only the *input* side counts. Vertex output locations live in a
		// separate namespace and routinely reuse the same numbers — an output
		// `@location(0) uv` must never be mistaken for input location 0.
		const inputStructNames = new Set(
			[...paramTypes.values()].filter(type => structs.has(type))
		);
		const inputLocations = new Map(paramLocations);
		for (const name of inputStructNames) {
			for (const [field, location] of structs.get(name)) {
				if (!inputLocations.has(field)) inputLocations.set(field, location);
			}
		}
		// A shader with no struct parameters still declares its inputs somewhere.
		if (!inputLocations.size) {
			for (const [field, location] of parseLocations(source)) inputLocations.set(field, location);
		}

		/** Resolve an identifier (possibly `in.pos`) to an input shader location. */
		const locationOf = (identifier) => {
			if (inputLocations.has(identifier)) return inputLocations.get(identifier);

			const dot = identifier.indexOf('.');
			if (dot > 0) {
				const object = identifier.slice(0, dot);
				const field = identifier.slice(dot + 1);
				const structName = paramTypes.get(object);
				if (structName && inputStructNames.has(structName)) {
					const fields = structs.get(structName);
					if (fields?.has(field)) return fields.get(field);
				}
				if (inputLocations.has(field)) return inputLocations.get(field);
			}
			return null;
		};

		const deps = buildDependencies(body);

		// --- POSITION: whatever the position builtin depends on. The builtin can
		// carry any field name, so find what it is actually called.
		const builtinName = /@builtin\s*\(\s*position\s*\)\s*(?:@\w+(?:\([^)]*\))?\s*)*([A-Za-z_]\w*)\s*:/
			.exec(source)?.[1];

		const positionRoots = ['@return'];
		for (const key of deps.keys()) {
			if (builtinName && (key === builtinName || key.endsWith(`.${builtinName}`))) {
				positionRoots.push(key);
			} else if (/\.(position|Position)$/.test(key) || key === 'position') {
				positionRoots.push(key);
			}
		}

		const positionDeps = reachableFrom(deps, positionRoots);
		const positionCandidates = [];
		for (const identifier of positionDeps) {
			const location = locationOf(identifier);
			if (location !== null) positionCandidates.push({ identifier, location });
		}

		if (positionCandidates.length) {
			// Lowest location wins ties; engines overwhelmingly bind position first.
			positionCandidates.sort((a, b) => a.location - b.location);
			result.set(positionCandidates[0].location, Semantic.POSITION);
		}

		// --- TEXCOORD: inputs feeding a texture sample coordinate.
		const sampleCoords = new Set();
		for (const call of source.matchAll(/textureSample\w*\s*\(\s*[^,]+,\s*[^,]+,\s*([^),]+)/g)) {
			for (const id of identifiersIn(call[1])) sampleCoords.add(id);
		}

		let uvSlot = 0;
		for (const coord of sampleCoords) {
			const direct = locationOf(coord);
			const candidates = direct !== null
				? [direct]
				: [...reachableFrom(deps, [coord])].map(locationOf).filter(l => l !== null);

			for (const location of candidates) {
				if (result.has(location)) continue;
				result.set(location, uvSlot === 0 ? Semantic.TEXCOORD_0 : Semantic.TEXCOORD_1);
				uvSlot++;
				break;
			}
			if (uvSlot > 1) break;
		}

		// --- Remaining locations fall back to their declared names.
		const nameHints = [
			[/normal/i, Semantic.NORMAL],
			[/tangent/i, Semantic.TANGENT],
			[/(uv|texcoord|texcoords)/i, Semantic.TEXCOORD_0],
			[/colou?r/i, Semantic.COLOR_0],
			[/(joint|bone|skinindex|blendindices)/i, Semantic.JOINTS_0],
			[/(weight|skinweight|blendweight)/i, Semantic.WEIGHTS_0],
			[/(position|pos|vertex)/i, Semantic.POSITION],
		];

		for (const [name, location] of inputLocations) {
			if (result.has(location)) continue;
			for (const [pattern, semantic] of nameHints) {
				if (!pattern.test(name)) continue;
				if ([...result.values()].includes(semantic)) break;
				result.set(location, semantic);
				break;
			}
		}
	} catch (error) {
		log.debug('geometry', 'WGSL analysis failed:', error);
	}

	return result;
}

/** Structural guess from a vertex format, when the shader tells us nothing. */
export function semanticFromFormat(format, location) {
	if (/^float32x3$/.test(format)) return location === 0 ? Semantic.POSITION : Semantic.NORMAL;
	if (/^float32x2$/.test(format)) return Semantic.TEXCOORD_0;
	if (/^(unorm8x4|unorm16x4)$/.test(format)) return Semantic.COLOR_0;
	if (/^(uint8x4|uint16x4)$/.test(format)) return Semantic.JOINTS_0;
	if (/^float32x4$/.test(format)) return location === 0 ? Semantic.POSITION : null;
	return null;
}

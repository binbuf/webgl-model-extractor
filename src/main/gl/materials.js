/**
 * Material and texture association.
 *
 * Sampler uniforms are matched to glTF material slots. Pixels are read back
 * synchronously while the frame is still live (readPixels is synchronous and the
 * texture may be replaced later), but PNG encoding is deferred to the end of the
 * capture so it does not stall the page mid-frame. Each texture is read at most
 * once per capture regardless of how many draws reference it.
 */

import { log } from '../../shared/log.js';
import { isBlank } from './textures.js';

/** Uniform name (lowercased) -> glTF material slot. */
const SLOT_TABLE = new Map();

function registerSlots(slot, names) {
	for (const name of names) SLOT_TABLE.set(name, slot);
}

registerSlots('baseColor', [
	'map', 'texture', 'utexture', 'usampler', 'source', 'diffuse', 'diffusemap',
	'diffusesampler', 'ambientsampler', 'albedo', 'albedomap', 'albedosampler',
	'basecolortexture', 'basecolormap', 'maintex', 'u_texture', 'u_maintex',
	'texture_diffusemap', 'colormap', 'tdiffuse', 'bonesampler', 'bonetexture',
	'texture_envatlas',
]);
registerSlots('normal', [
	'normalmap', 'normaltexture', 'normalsampler', 'bumpmap', 'tnormal',
	'texture_normalmap', 'u_normalmap',
]);
registerSlots('metallicRoughness', [
	'roughnessmap', 'metalnessmap', 'metallicmap', 'metallicroughnessmap',
	'metallicroughnesstexture', 'texture_metalnessmap', 'ormmap', 'tmetallic',
]);
registerSlots('emissive', ['emissivemap', 'emissivetexture', 'emissionmap', 'texture_emissivemap', 'temissive']);
registerSlots('occlusion', ['aomap', 'occlusionmap', 'occlusiontexture', 'texture_aomap']);

/** Numbered generic samplers (texture0..texture31) all read as base color. */
for (let i = 0; i < 32; i++) {
	SLOT_TABLE.set(`texture${i}`, 'baseColor');
	SLOT_TABLE.set(`utexture${i}`, 'baseColor');
	SLOT_TABLE.set(`sampler${i}`, 'baseColor');
}

/**
 * Pattern fallback, most specific first. An exact-match table alone is far too
 * brittle: `uTex`, `tDiffuse`, `s_baseColour` and a hundred other spellings are
 * all ordinary, and an unrecognised sampler means the mesh exports with no
 * texture at all — which reads as a capture failure rather than a naming gap.
 * Order matters, because the base-color pattern is deliberately a catch-all.
 */
const SLOT_PATTERNS = [
	[/norm|bump/, 'normal'],
	[/rough|metal|specular|\borm\b|\barm\b/, 'metallicRoughness'],
	[/emissi|glow/, 'emissive'],
	[/occlusion|(^|[^a-z])ao([^a-z]|$)|lightmap/, 'occlusion'],
	[/albedo|basecolou?r|diffuse|colou?r|main|sampler|texture|tex|map|image/, 'baseColor'],
];

export function slotForUniform(name) {
	if (!name) return null;

	const normalized = String(name).toLowerCase().replace(/\[\d*\]$/, '');
	if (SLOT_TABLE.has(normalized)) return SLOT_TABLE.get(normalized);

	// Common decorations that carry no meaning: u_/uTex, s_/t_ prefixes,
	// trailing digits, and separator noise.
	const stripped = normalized
		.replace(/^(u_|s_|t_|tex_|in_|g_)/, '')
		.replace(/^[ust](?=[a-z])/, '')
		.replace(/[_\s]/g, '')
		.replace(/\d+$/, '');

	if (SLOT_TABLE.has(stripped)) return SLOT_TABLE.get(stripped);

	for (const [pattern, slot] of SLOT_PATTERNS) {
		if (pattern.test(normalized) || pattern.test(stripped)) return slot;
	}
	return null;
}

/**
 * Collects texture pixels once per capture and hands out stable image keys.
 */
export class TextureCollector {
	constructor(gl, state, reader, settings) {
		this.gl = gl;
		this.state = state;
		this.reader = reader;
		this.settings = settings;
		/** WebGLTexture -> { key, pixels, width, height } | null (known-failed) */
		this.cache = new Map();
		this.skipped = 0;
		this.read = 0;
		this._nextKey = 0;
	}

	/** @returns {{key: string, pixels: Uint8Array, width: number, height: number}|null} */
	acquire(texture) {
		if (!texture) return null;
		if (this.cache.has(texture)) return this.cache.get(texture);

		const record = this.state.getTextureRecord(texture);
		const fallback = Number(this.settings.fallbackTextureSize) || 1024;
		const max = Number(this.settings.maxTextureSize) || 8192;

		let width = record?.width || 0;
		let height = record?.height || 0;
		let inferred = false;

		if (!width || !height) {
			width = height = fallback;
			inferred = true;
		}

		if (width > max || height > max) {
			log.warn('textures', `skipping ${width}x${height} texture: exceeds the ${max}px limit`);
			this.cache.set(texture, null);
			this.skipped++;
			return null;
		}

		const pixels = this.reader.read(texture, width, height, {
			flip: this.settings.unflipTextures,
			method: this.settings.textureReadback,
		});

		if (!pixels) {
			log.debug('textures', `readback returned nothing for a ${width}x${height} texture`);
			this.cache.set(texture, null);
			this.skipped++;
			return null;
		}

		if (isBlank(pixels)) {
			log.debug('textures', `readback produced a fully transparent ${width}x${height} image; dropping`);
			this.cache.set(texture, null);
			this.skipped++;
			return null;
		}

		const entry = {
			key: `tex_${this._nextKey++}`,
			pixels,
			width,
			height,
			inferredSize: inferred,
		};
		this.cache.set(texture, entry);
		this.read++;
		if (inferred) {
			log.debug('textures', `used fallback size ${width}x${height}; true dimensions were never observed`);
		}
		return entry;
	}

	entries() {
		return [...this.cache.values()].filter(Boolean);
	}
}

/**
 * Build a material description for the currently bound program.
 *
 * @returns {{textures: object, key: string, name: string}|null}
 */
export function extractMaterial(gl, state, program, uniforms, collector) {
	if (!program || !uniforms?.length) return null;

	const textures = {};
	const parts = [];

	for (const uniform of uniforms) {
		if (uniform.type !== gl.SAMPLER_2D) continue;

		const slot = slotForUniform(uniform.name);
		if (!slot) {
			log.trace('materials', 'unmapped sampler uniform:', uniform.name);
			continue;
		}
		if (textures[slot] !== undefined) continue;

		let unit;
		try {
			const location = gl.getUniformLocation(program, uniform.name);
			if (!location) continue;
			unit = gl.getUniform(program, location);
		} catch (error) {
			log.trace('materials', `could not read sampler ${uniform.name}:`, error);
			continue;
		}

		if (typeof unit !== 'number' || unit < 0 || unit > 31) continue;

		const texture = state.getTextureAt(unit);
		if (!texture) continue;

		const entry = collector.acquire(texture);
		if (!entry) continue;

		textures[slot] = entry.key;
		parts.push(`${slot}:${entry.key}`);
	}

	if (!parts.length) return null;

	return {
		textures,
		key: parts.sort().join('|'),
		name: `material_${parts.length}_${textures.baseColor ?? parts[0]}`,
	};
}

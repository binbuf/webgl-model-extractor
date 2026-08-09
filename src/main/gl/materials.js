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

/**
 * Sampler types the texture reader can handle: it blits through a TEXTURE_2D,
 * so anything that samples a plain 2D texture works regardless of its component
 * type.
 */
const SAMPLER_2D_TYPES = new Set([
	0x8b5e, // SAMPLER_2D
	0x8dca, // INT_SAMPLER_2D
	0x8dd2, // UNSIGNED_INT_SAMPLER_2D
	0x8b62, // SAMPLER_2D_SHADOW
]);

/** Recognised but not yet readable; reported so the gap is visible. */
const OTHER_SAMPLER_TYPES = new Set([
	0x8b60, // SAMPLER_CUBE
	0x8b5f, // SAMPLER_3D
	0x8dc1, // SAMPLER_2D_ARRAY
	0x8dc4, // SAMPLER_2D_ARRAY_SHADOW
	0x8dc5, // SAMPLER_CUBE_SHADOW
	0x8dd7, // UNSIGNED_INT_SAMPLER_2D_ARRAY
	0x8dcf, // INT_SAMPLER_2D_ARRAY
]);

const SAMPLER_TYPE_NAMES = {
	0x8b60: 'samplerCube', 0x8b5f: 'sampler3D', 0x8dc1: 'sampler2DArray',
	0x8dc4: 'sampler2DArrayShadow', 0x8dc5: 'samplerCubeShadow',
	0x8dd7: 'usampler2DArray', 0x8dcf: 'isampler2DArray',
};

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

/** Let the browser paint and run input between units of work. */
function yieldToBrowser() {
	return new Promise(resolve => setTimeout(resolve, 0));
}

/**
 * Collects texture pixels once per capture and hands out stable image keys.
 *
 * Readback is *deferred*. Doing it inside the draw hook meant a blit, a
 * synchronous readPixels stall and a width x height x 4 allocation — up to
 * 268MB apiece — all inside the page's own frame callback, so the tab froze
 * solid and no overlay update could paint. Draws now only note which texture
 * they need; resolve() reads them afterwards, yielding between each.
 */
export class TextureCollector {
	constructor(gl, state, reader, settings) {
		this.gl = gl;
		this.state = state;
		this.reader = reader;
		this.settings = settings;
		/** WebGLTexture -> entry (pixels filled in by resolve) | null if rejected */
		this.cache = new Map();
		this.skipped = 0;
		this.read = 0;
		this.samplersWithoutTexture = 0;
		this._nextKey = 0;
		this._pending = [];
	}

	/**
	 * Note that a texture is needed. Cheap: no GL work happens here.
	 * @returns {{key: string}|null}
	 */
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

		const entry = {
			key: `tex_${this._nextKey++}`,
			texture,
			width,
			height,
			inferredSize: inferred,
			pixels: null,
		};
		this.cache.set(texture, entry);
		this._pending.push(entry);
		return entry;
	}

	get pendingCount() {
		return this._pending.length;
	}

	/**
	 * Read every noted texture, yielding to the browser between each so the page
	 * keeps painting and the progress overlay stays live.
	 *
	 * @param {(done: number, total: number) => void} onProgress
	 */
	async resolve(onProgress) {
		const total = this._pending.length;
		let done = 0;

		for (const entry of this._pending) {
			if (this.cancelled) break;

			try {
				const pixels = this.reader.read(entry.texture, entry.width, entry.height, {
					flip: this.settings.unflipTextures,
					method: this.settings.textureReadback,
				});

				if (!pixels) {
					log.debug('textures', `readback returned nothing for a ${entry.width}x${entry.height} texture`);
					this.cache.set(entry.texture, null);
					this.skipped++;
				} else if (isBlank(pixels)) {
					log.debug('textures', `readback produced a fully transparent ${entry.width}x${entry.height} image; dropping`);
					this.cache.set(entry.texture, null);
					this.skipped++;
				} else {
					entry.pixels = pixels;
					this.read++;
					if (entry.inferredSize) {
						log.debug('textures', `used fallback size ${entry.width}x${entry.height}; true dimensions were never observed`);
					}
				}
			} catch (error) {
				log.debug('textures', 'texture readback threw:', error);
				this.cache.set(entry.texture, null);
				this.skipped++;
			}

			done++;
			onProgress?.(done, total);
			// The texture reference is no longer needed and would otherwise pin
			// a GPU resource for the lifetime of the capture.
			entry.texture = null;
			await yieldToBrowser();
		}

		this._pending = [];
	}

	entries() {
		return [...this.cache.values()].filter(entry => entry && entry.pixels);
	}
}

export { yieldToBrowser };

/**
 * Build a material description for the currently bound program.
 *
 * @returns {{textures: object, key: string, name: string}|null}
 */
export function extractMaterial(gl, state, program, uniforms, collector, samplerCache) {
	if (!program || !uniforms?.length) return null;

	const textures = {};
	const parts = [];

	// Sampler uniform locations are stable for a linked program, and
	// getUniformLocation is a synchronous driver query. Resolving them once per
	// program instead of once per draw removes thousands of round trips from a
	// scene with many draw calls.
	let samplers = samplerCache?.get(program);
	if (!samplers) {
		samplers = [];
		const unmapped = [];

		const unsupported = [];

		for (const uniform of uniforms) {
			// Accepting only SAMPLER_2D found nothing at all on a real site: WebGL2
			// shaders reach for integer and array samplers routinely, and a
			// program whose samplers are all of another type looked identical to
			// a program with no textures.
			if (!SAMPLER_2D_TYPES.has(uniform.type)) {
				if (OTHER_SAMPLER_TYPES.has(uniform.type)) {
					unsupported.push(`${uniform.name}:${SAMPLER_TYPE_NAMES[uniform.type] ?? uniform.type}`);
				}
				continue;
			}

			const slot = slotForUniform(uniform.name);
			let location = null;
			try {
				location = gl.getUniformLocation(program, uniform.name);
			} catch (error) {
				log.trace('materials', `could not locate sampler ${uniform.name}:`, error);
			}
			if (!location) continue;

			if (slot) {
				samplers.push({ name: uniform.name, slot, location });
			} else {
				unmapped.push({ name: uniform.name, slot: null, location });
			}
		}

		// A mesh exported with no texture reads as a broken capture, when the
		// real problem is only that a sampler was named something unfamiliar.
		// Rather than drop them, the first unrecognised sampler that actually has
		// a texture bound is taken as the base color.
		if (!samplers.length && unmapped.length) {
			samplers.push({ ...unmapped[0], slot: 'baseColor', guessed: true });
		}

		// Reported at info, not trace: this is the first thing worth knowing when
		// geometry arrives without materials. When nothing at all was found, the
		// full uniform list goes with it — an empty result is otherwise
		// indistinguishable between "no textures", "samplers of a type we skip",
		// and "reflection returned nothing".
		const report = {
			mapped: samplers.map(s => `${s.name}->${s.slot}${s.guessed ? ' (guessed)' : ''}`),
			unmapped: unmapped.map(u => u.name),
		};
		if (unsupported.length) report.unsupportedSamplers = unsupported;
		if (!samplers.length && !unmapped.length) {
			report.allUniforms = uniforms.map(u => `${u.name}:0x${u.type.toString(16)}`).slice(0, 40);
		}
		log.info('materials', 'sampler uniforms in this program', report);

		samplerCache?.set(program, samplers);
	}

	for (const sampler of samplers) {
		const slot = sampler.slot;
		if (textures[slot] !== undefined) continue;

		let unit;
		try {
			unit = gl.getUniform(program, sampler.location);
		} catch (error) {
			log.trace('materials', `could not read sampler ${sampler.name}:`, error);
			continue;
		}

		if (typeof unit !== 'number' || unit < 0 || unit > 31) continue;

		const texture = state.getTextureAt(unit);
		if (!texture) {
			collector.samplersWithoutTexture++;
			log.debug('materials', `sampler ${sampler.name} points at unit ${unit}, but no texture is bound there`);
			continue;
		}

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

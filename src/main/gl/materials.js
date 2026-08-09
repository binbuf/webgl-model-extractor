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
		/** Samplers whose slot was taken; resolved by content once pixels exist. */
		this._contested = [];
		this.classified = [];
	}

	/**
	 * Note textures that could not claim their preferred slot.
	 *
	 * They cannot be filed yet: deciding what an unlabelled texture is requires
	 * its pixels, and readback is deliberately deferred out of the draw hook. The
	 * material's slot map is handed over by reference and filled in later, which
	 * works because scene assembly reads it only after `resolve()` has run.
	 */
	defer(list, textures) {
		this._contested.push({ list, textures });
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

				// Both drops are data loss, so they are reported at warn. At debug they
				// were invisible in exactly the situation that needs explaining: a
				// model that exports with a texture missing and no stated reason.
				// A flat colour is checked for before blankness, because a 1x1 colour
				// *is* a uniform image and would otherwise be thrown away as a failed
				// readback. It is the colour that matters, not the pixels.
				const swatch = pixels && readColorSwatch(pixels, entry.width, entry.height);

				if (!pixels) {
					log.warn('textures', `readback returned nothing for a ${entry.width}x${entry.height} texture; dropping ${entry.key}`);
					this.cache.set(entry.texture, null);
					this.skipped++;
				} else if (swatch) {
					entry.pixels = pixels;
					entry.swatch = swatch;
					this.read++;
				} else if (isBlank(pixels)) {
					log.warn('textures', `readback produced a uniform ${entry.width}x${entry.height} image; dropping ${entry.key}`);
					this.cache.set(entry.texture, null);
					this.skipped++;
				} else {
					entry.pixels = pixels;
					entry.alphaMode = classifyAlpha(pixels);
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
		this._assignContested();
	}

	/** Slots an unlabelled texture may be filed into, best first. */
	static SPARE_SLOTS = ['normal', 'metallicRoughness', 'occlusion', 'emissive'];

	_assignContested() {
		for (const { list, textures } of this._contested) {
			for (const { name, entry } of list) {
				if (!entry?.pixels) continue;

				const guess = classifyTexture(entry.pixels, entry.width);

				// Only file into a PBR slot on positive evidence. Dropping a second
				// colour texture into `normal` because the slot happened to be free
				// is worse than not filing it: the renderer would shade the model
				// through it. Unplaceable textures are still exported, just not
				// wired into a slot they demonstrably do not belong in.
				const slot = guess.slot !== 'baseColor' && textures[guess.slot] === undefined ? guess.slot : null;

				if (!slot) {
					textures[`extra:${name}`] = entry.key;
					this.classified.push(`${name}->unplaced (looks like ${guess.slot})`);
					continue;
				}

				textures[slot] = entry.key;
				this.classified.push(`${name}->${slot} (confidence ${guess.confidence.toFixed(2)})`);
			}
		}

		if (this.classified.length) {
			log.info('materials', 'filed unlabelled textures by content', this.classified);
		}
		this._contested = [];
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

			// A sampler array reflects as one entry named `uTex[0]` carrying
			// `size: N`. Resolving that single location captured element 0 and
			// silently ignored the rest of the array, which for an engine that
			// indexes its textures is most of the material.
			const base = uniform.name.replace(/\[\d+\]$/, '');
			const count = Math.max(1, uniform.size | 0);
			const isArray = count > 1 || /\[\d+\]$/.test(uniform.name);

			for (let element = 0; element < count; element++) {
				const name = isArray ? `${base}[${element}]` : base;
				const slot = slotForUniform(name);
				let location = null;
				try {
					location = gl.getUniformLocation(program, name);
				} catch (error) {
					log.trace('materials', `could not locate sampler ${name}:`, error);
				}
				if (!location) continue;

				if (slot) {
					samplers.push({ name, slot, location });
				} else {
					unmapped.push({ name, slot: null, location });
				}
			}
		}

		// Unrecognised samplers are kept, not dropped. A sampler with a texture
		// bound is evidence of a material whatever it happens to be called, and
		// content classification can place it once its pixels exist. Keeping only
		// the first threw away the normal and roughness maps of every engine whose
		// sampler names we had no table entry for.
		if (!samplers.length && unmapped.length) {
			// Nothing mapped at all: a mesh exported with no texture reads as a
			// broken capture, so the first bound sampler is taken as the base color
			// rather than left for the classifier to be unsure about.
			samplers.push({ ...unmapped[0], slot: 'baseColor', guessed: true }, ...unmapped.slice(1));
		} else {
			samplers.push(...unmapped);
		}

		// Reported at info, not trace: this is the first thing worth knowing when
		// geometry arrives without materials. When nothing at all was found, the
		// full uniform list goes with it — an empty result is otherwise
		// indistinguishable between "no textures", "samplers of a type we skip",
		// and "reflection returned nothing".
		const report = {
			mapped: samplers.filter(s => s.slot).map(s => `${s.name}->${s.slot}${s.guessed ? ' (guessed)' : ''}`),
			byContent: samplers.filter(s => !s.slot).map(s => s.name),
		};
		if (unsupported.length) report.unsupportedSamplers = unsupported;
		if (!samplers.length) {
			report.allUniforms = uniforms.map(u => `${u.name}:0x${u.type.toString(16)}`).slice(0, 40);
		}
		log.info('materials', 'sampler uniforms in this program', report);

		samplerCache?.set(program, samplers);
	}

	/** Samplers whose preferred slot was already taken, resolved by content below. */
	const contested = [];

	for (const sampler of samplers) {
		const slot = sampler.slot;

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

		// Every bound texture is read back, even when its preferred slot is taken.
		// Generic names like Texture0/Texture7 all resolve to baseColor, so the
		// old first-wins rule captured exactly one image from a PBR material that
		// had four — and a missing texture is far worse than a misfiled one.
		// A sampler with no slot is not a failure, just one the names could not
		// place; it goes to the classifier alongside the ones whose slot was taken.
		if (slot && textures[slot] === undefined) {
			textures[slot] = entry.key;
			parts.push(`${slot}:${entry.key}`);
		} else {
			contested.push({ name: sampler.name, entry });
		}
	}

	if (contested.length) {
		collector.defer(contested, textures);
	}

	if (!parts.length && !contested.length) return null;

	// No key or name here: both depend on slots that content classification has
	// not filed yet. See describeMaterial.
	return { textures };
}

/**
 * Identity for a material, derived from its *resolved* slot map.
 *
 * This must run after `TextureCollector.resolve()` has filed the contested
 * textures. Building these strings during extraction — before classification
 * had pixels to work with — meant two materials differing only in their normal
 * or roughness map produced identical keys and were interned into one by
 * `Scene.addMaterial`. The old `material_1_tex_0` names were the symptom: one
 * slot filled, everything else still pending.
 */
export function describeMaterial(textures) {
	const parts = Object.entries(textures).map(([slot, key]) => `${slot}:${key}`).sort();
	// A material can legitimately have no textures at all — a flat colour becomes
	// a factor rather than an image — so the label has to survive an empty map.
	const label = textures.baseColor ?? Object.values(textures)[0] ?? 'color';
	return {
		key: parts.join('|'),
		name: `material_${parts.length}_${label}`,
	};
}

/**
 * Decide what an unlabelled texture is by looking at its pixels.
 *
 * When two samplers are both called something like `Texture0`, the name carries
 * no information and the shader source that would have disambiguated them is
 * often unavailable. The images themselves are not ambiguous: a tangent-space
 * normal map is overwhelmingly blue with red and green centred on 0.5, and a
 * roughness/metalness/occlusion map is grey. This is the same
 * structure-beats-names principle the vertex attribute tiers already use.
 *
 * Two things this deliberately does not do:
 *
 *  - It does not skip pixels whose alpha is zero. Engines pack normals as
 *    DXT5nm (`R=1, G=y, A=x`) and routinely leave alpha at zero across a data
 *    map. Skipping those discarded 97% of a real Sketchfab normal map, leaving
 *    too little signal to type it, and it was filed as base color.
 *  - It does not assume blue dominance. Only the plain RGB packing looks like
 *    that. The general case is "two channels carry a unit vector", which is
 *    what `packedNormalScore` looks for.
 *
 * @param {Uint8Array} pixels RGBA8
 * @param {number} [width] Row length in texels. When given, an incoherent image
 *   is refused a PBR slot outright — see isSpatiallyCoherent.
 * @returns {{slot: 'normal'|'metallicRoughness'|'baseColor', confidence: number}}
 */
export function classifyTexture(pixels, width = 0) {
	const stride = Math.max(4, Math.floor(pixels.length / 4 / 4096) * 4);
	const sum = [0, 0, 0, 0];
	const sumSquares = [0, 0, 0, 0];
	let samples = 0;
	let normalLike = 0;
	let greyLike = 0;

	for (let i = 0; i + 3 < pixels.length; i += stride) {
		const r = pixels[i];
		const g = pixels[i + 1];
		const b = pixels[i + 2];

		// Atlases are mostly unused space, padded to flat white or black. Counting
		// it drowns the signal — a normal map that covers a fifth of its atlas
		// reads as "mostly grey" and lands in the wrong slot.
		const max = Math.max(r, g, b);
		const min = Math.min(r, g, b);
		if (min > 250 || max < 5) continue;

		samples++;
		for (let channel = 0; channel < 4; channel++) {
			const value = pixels[i + channel];
			sum[channel] += value;
			sumSquares[channel] += value * value;
		}

		// Tangent-space normals point mostly +Z, so blue dominates and red/green
		// sit around the midpoint. `>=` rather than `>` matters: exactly-equal
		// channels are common after compression.
		if (b >= r && b >= g && b > 140 && Math.abs(r - 128) < 100 && Math.abs(g - 128) < 100) normalLike++;
		if (max - min < 12) greyLike++;
	}

	// Too little real content to judge; the safe answer is the one that is never
	// actively wrong.
	if (samples < 64) return { slot: 'baseColor', confidence: 0 };

	// Every signature below can be produced by accident, so coherence is checked
	// first: an image that is not spatially smooth is not material data at all.
	if (width > 1 && !isSpatiallyCoherent(pixels, width)) {
		return { slot: 'baseColor', confidence: 0 };
	}

	const blueDominant = normalLike / samples;
	if (blueDominant > 0.6) return { slot: 'normal', confidence: blueDominant };

	const packed = packedNormalScore(pixels, stride, samples, sum, sumSquares);
	if (packed > 0.7) return { slot: 'normal', confidence: packed };

	const grey = greyLike / samples;
	if (grey > 0.85) return { slot: 'metallicRoughness', confidence: grey };

	return { slot: 'baseColor', confidence: 1 - Math.max(blueDominant, packed, grey) };
}

/**
 * A flat material colour uploaded as a tiny texture, rather than a real image.
 *
 * Engines routinely hand a constant colour to the shader as a 1x1 or 4x1
 * texture — Sketchfab pads them to four texels and leaves the rest black. Wired
 * up as a `baseColorTexture` and sampled with the mesh's own UVs, those black
 * padding texels get stretched across most of the surface, so a white shoe or a
 * brown iris exports as a mostly-black mesh. The colour belongs in
 * `baseColorFactor`, where no UVs are involved.
 *
 * Texel 0 is the colour: it is the one every such swatch observed carries, and
 * the padding is what follows it.
 *
 * @returns {number[]|null} Linear RGBA, or null if this is a real image.
 */
export function readColorSwatch(pixels, width, height) {
	// Big enough to hold detail is big enough to be an image. A 4x4 LUT is not.
	if (!(width > 0) || !(height > 0) || width * height > 16) return null;
	if (pixels.length < 4) return null;

	// Size alone is not enough — a 2x2 of four distinct colours is a real, if
	// tiny, image. Only two shapes are a flat colour: every texel identical, or
	// one coloured texel followed by black padding, which is how a 1x1 constant
	// gets padded up to a row.
	const texels = Math.min(width * height, Math.floor(pixels.length / 4));
	let uniform = true;
	let paddedWithBlack = true;
	for (let t = 1; t < texels; t++) {
		const i = t * 4;
		if (pixels[i] !== pixels[0] || pixels[i + 1] !== pixels[1]
			|| pixels[i + 2] !== pixels[2] || pixels[i + 3] !== pixels[3]) uniform = false;
		if (pixels[i] || pixels[i + 1] || pixels[i + 2]) paddedWithBlack = false;
		if (!uniform && !paddedWithBlack) return null;
	}

	// glTF factors are linear; the texel is sRGB, and skipping the conversion
	// makes every swatch noticeably too bright.
	const toLinear = v => {
		const c = v / 255;
		return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
	};

	return [toLinear(pixels[0]), toLinear(pixels[1]), toLinear(pixels[2]), pixels[3] / 255];
}

/**
 * Decide whether an alpha channel carries coverage or data.
 *
 * Both look identical to a test for "alpha is not 255", and getting it wrong is
 * expensive in both directions: treat a cutout as opaque and hair cards and
 * eyelashes export as solid rectangles, treat a data channel as coverage and a
 * perfectly good model turns semi-transparent.
 *
 * Shape separates them. A cutout is bimodal — texels are either fully opaque or
 * fully cut away, with a thin antialiased fringe. A packed data channel (DXT5nm
 * puts normal X in alpha) clusters mid-range and never reaches either extreme.
 * Measured on one capture: a jersey's packed normal had 180 distinct alpha
 * values spanning 21..231 with *nothing* at zero, while a genuine cutout had 11
 * values with 3.3% of them zero.
 *
 * @returns {'OPAQUE'|'MASK'|'BLEND'}
 */
export function classifyAlpha(pixels) {
	const stride = Math.max(4, Math.floor(pixels.length / 4 / 4096) * 4);
	let samples = 0;
	let transparent = 0;
	let partial = 0;

	for (let i = 3; i < pixels.length; i += stride) {
		const alpha = pixels[i];
		samples++;
		if (alpha <= 8) transparent++;
		else if (alpha < 248) partial++;
	}

	if (!samples) return 'OPAQUE';

	// Nothing is cut away, so whatever alpha holds, it is not coverage.
	if (transparent / samples < 0.005) return 'OPAQUE';

	// Mostly hard edges is a cutout; broad partial coverage is real blending.
	return partial / samples > 0.25 ? 'BLEND' : 'MASK';
}

/**
 * True when neighbouring texels resemble each other.
 *
 * Every statistical test in this file can be satisfied by accident, and one of
 * them is satisfied by the worst possible input: uncorrelated noise centred on
 * 128 sits inside the unit disk and correlates at zero, which is precisely the
 * fingerprint of a packed normal map. A real capture hit exactly that — a
 * garbled readback was confidently filed as a normal map and darkened the whole
 * model once a renderer shaded through it.
 *
 * Real texture content is spatially smooth; a failed readback is not. Comparing
 * the average step between horizontal neighbours against the image's overall
 * spread separates them by an order of magnitude. Measured on one capture: the
 * albedo atlas scores 0.22, the garbled image 1.62.
 */
function isSpatiallyCoherent(pixels, width) {
	const total = Math.floor(pixels.length / 4);
	if (width < 2 || total < width * 2) return true;

	const step = Math.max(1, Math.floor(total / 4096));
	let deltas = 0;
	let sum = 0;
	let sumSquares = 0;
	let counted = 0;

	for (let pixel = 0; pixel + 1 < total; pixel += step) {
		// The last texel of a row has no right-hand neighbour; the one across the
		// wrap is unrelated to it.
		if ((pixel + 1) % width === 0) continue;

		const i = pixel * 4;
		const g = pixels[i + 1];
		const b = pixels[i + 2];
		if (Math.min(pixels[i], g, b) > 250 || Math.max(pixels[i], g, b) < 5) continue;

		deltas += Math.abs(g - pixels[i + 5]) + Math.abs(b - pixels[i + 6]);
		sum += g + b;
		sumSquares += g * g + b * b;
		counted += 2;
	}

	// Not enough real content to judge; assume coherent rather than condemn it.
	if (counted < 128) return true;

	const mean = sum / counted;
	const deviation = Math.sqrt(Math.max(1, sumSquares / counted - mean * mean));
	return (deltas / (counted / 2)) / deviation < 1;
}

/**
 * Score how well a texture looks like a normal map with X and Y in two
 * arbitrary channels — BC5/RG two-channel maps and DXT5nm alike, neither of
 * which is blue-dominant.
 *
 * The two channels carrying the most variance are the candidate pair. For a
 * normal map they are centred on 128 (the encoding of zero), they genuinely
 * vary, and remapped to [-1, 1] they fall inside the unit disk, because the
 * vector they encode has unit length.
 *
 * Correlation is the guard that makes the disk test safe. A grey data map also
 * sits mostly inside the disk — equal channels put it on the diagonal — but
 * equal channels correlate at 1.0, whereas a normal map's X and Y are
 * independent. Measured on real captures: Sketchfab normal map 0.00, albedo
 * atlas 0.91, synthetic grey map 1.00.
 */
function packedNormalScore(pixels, stride, samples, sum, sumSquares) {
	const mean = sum.map(total => total / samples);
	const deviation = sumSquares.map((total, channel) =>
		Math.sqrt(Math.max(0, total / samples - mean[channel] * mean[channel])));

	const [x, y] = [0, 1, 2, 3].sort((a, b) => deviation[b] - deviation[a]);

	// Both channels must actually carry data and encode a signed value. A
	// near-constant channel trivially sits at the centre of the disk.
	if (deviation[x] < 30 || deviation[y] < 30) return 0;
	if (Math.abs(mean[x] - 128) > 22 || Math.abs(mean[y] - 128) > 22) return 0;

	let inside = 0;
	let covariance = 0;
	let counted = 0;

	for (let i = 0; i + 3 < pixels.length; i += stride) {
		const r = pixels[i];
		const g = pixels[i + 1];
		const b = pixels[i + 2];
		if (Math.min(r, g, b) > 250 || Math.max(r, g, b) < 5) continue;

		covariance += (pixels[i + x] - mean[x]) * (pixels[i + y] - mean[y]);
		counted++;

		const nx = pixels[i + x] / 127.5 - 1;
		const ny = pixels[i + y] / 127.5 - 1;
		if (nx * nx + ny * ny <= 1.1) inside++;
	}

	if (!counted) return 0;
	const correlation = Math.abs(covariance / counted) / (deviation[x] * deviation[y]);
	if (correlation > 0.6) return 0;

	return inside / counted;
}

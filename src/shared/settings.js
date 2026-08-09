/**
 * Single source of truth for every user-facing setting.
 *
 * DEFAULTS is derived from this schema, and every read goes through
 * `storage.sync.get(DEFAULTS)`. That matters: `storage.get` only returns keys
 * you explicitly ask for, so a hand-maintained key list silently drops any
 * setting someone forgets to add to it. Deriving the request from the schema
 * makes that whole class of bug impossible.
 */

export const LOG_LEVELS = ['silent', 'error', 'warn', 'info', 'debug', 'trace'];

export const LOG_CATEGORIES = [
	'hooks',
	'capture',
	'geometry',
	'textures',
	'materials',
	'export',
	'download',
	'ui',
];

export const GROUPS = ['Export', 'Capture', 'Textures', 'Trigger', 'Interface', 'Diagnostics'];

export const SETTINGS = {
	// ---------------------------------------------------------------- Export
	exportFormat: {
		group: 'Export',
		type: 'select',
		default: 'glb',
		label: 'Export format',
		options: [
			['glb', 'glTF Binary (.glb) — full fidelity'],
			['obj', 'Wavefront OBJ + MTL (legacy)'],
		],
		help: 'GLB is a single self-contained file that preserves PBR materials, scene hierarchy, vertex colors, multiple UV sets and skinning. OBJ can carry none of those.',
	},
	embedTextures: {
		group: 'Export',
		type: 'bool',
		default: true,
		label: 'Embed textures in the model file',
		help: 'GLB only. Off writes textures as sibling PNG files inside the archive instead.',
	},
	packageAsZip: {
		group: 'Export',
		type: 'bool',
		default: false,
		label: 'Package output as a .zip',
		help: 'Always on for OBJ mode, which is inherently multi-file. GLB downloads as a single file by default.',
	},
	filenamePrefix: {
		group: 'Export',
		type: 'text',
		default: 'rip',
		label: 'Filename prefix',
		help: 'Output is named <prefix>-<hostname>-<timestamp>.',
	},

	// --------------------------------------------------------------- Capture
	frameBoundary: {
		group: 'Capture',
		type: 'select',
		default: 'raf',
		label: 'Frame boundary detection',
		options: [
			['raf', 'requestAnimationFrame (recommended)'],
			['clear', 'gl.clear() calls (legacy)'],
		],
		help: 'How a frame is delimited. requestAnimationFrame is universal; the clear-based method never fires on viewers that render once and then idle.',
	},
	minimumClears: {
		group: 'Capture',
		type: 'range',
		default: 1,
		min: 1,
		max: 10,
		label: 'Minimum clears',
		help: 'Legacy clear-based boundary only: how many clear() calls to wait for before finishing a capture.',
	},
	shaderCapture: {
		group: 'Capture',
		type: 'bool',
		default: true,
		label: 'Run the page\'s shader to capture geometry',
		help: 'Re-runs the vertex shader with rasterization off and reads back what it computed. Handles compressed meshes, skinning and any procedural deformation without having to recognise each engine\'s scheme. WebGL2 only; falls back to reading raw vertex attributes.',
	},
	dedupeMeshes: {
		group: 'Capture',
		type: 'bool',
		default: true,
		label: 'Deduplicate repeated meshes',
		help: 'A mesh drawn 500 times is exported once and referenced by 500 nodes, rather than copied 500 times.',
	},
	captureInstances: {
		group: 'Capture',
		type: 'bool',
		default: true,
		label: 'Expand instanced draws',
		help: 'Reads per-instance attributes so foliage, crowds and particles land at their real positions instead of collapsing onto one another.',
	},
	preserveTransforms: {
		group: 'Capture',
		type: 'bool',
		default: true,
		label: 'Preserve scene transforms',
		help: 'Exports per-object transforms as a node hierarchy rather than baking them into vertex positions.',
	},
	captureSkinning: {
		group: 'Capture',
		type: 'bool',
		default: true,
		label: 'Capture skinned meshes',
		help: 'Exports joints, weights and bone matrices so rigged characters stay posable. GLB only.',
	},
	maxDrawCallsPerCapture: {
		group: 'Capture',
		type: 'number',
		default: 20000,
		min: 100,
		max: 500000,
		label: 'Draw call limit',
		help: 'Safety valve for very heavy scenes. Capture stops collecting past this many draws in a single frame.',
	},

	// -------------------------------------------------------------- Textures
	captureTextures: {
		group: 'Textures',
		type: 'bool',
		default: true,
		label: 'Capture textures',
	},
	unflipTextures: {
		group: 'Textures',
		type: 'bool',
		default: false,
		label: 'Flip textures vertically',
		help: 'Off is correct for almost every page, and is the default for that reason. The two vertical flips involved already cancel: readPixels returns rows bottom-up, so writing them straight into a PNG puts GL\'s V=0 on the image\'s top row — which is exactly where glTF expects it. Flipping again scrambles every UV, which on an atlased model looks like the texture was shuffled. Turn this on only for a page that uploads with UNPACK_FLIP_Y_WEBGL.',
	},
	textureReadback: {
		group: 'Textures',
		type: 'select',
		default: 'blit',
		label: 'Texture readback method',
		options: [
			['blit', 'Shader blit (works for all formats)'],
			['framebuffer', 'Direct framebuffer attach (legacy)'],
		],
		help: 'Direct attach fails on compressed, float, sRGB and depth textures. The shader blit renders through a passthrough shader into an RGBA8 target, which works for anything sampleable.',
	},
	fallbackTextureSize: {
		group: 'Textures',
		type: 'select',
		default: 1024,
		label: 'Fallback texture size',
		options: [
			[256, '256 x 256'],
			[512, '512 x 512'],
			[1024, '1024 x 1024'],
			[2048, '2048 x 2048'],
			[4096, '4096 x 4096'],
		],
		help: 'Only used when a texture\'s true dimensions cannot be determined. Real dimensions are tracked from the GL calls themselves, so this should rarely apply. Large values allocate width x height x 4 bytes per texture and can exhaust memory.',
	},
	maxTextureSize: {
		group: 'Textures',
		type: 'select',
		default: 8192,
		label: 'Maximum texture size',
		options: [
			[1024, '1024 x 1024'],
			[2048, '2048 x 2048'],
			[4096, '4096 x 4096'],
			[8192, '8192 x 8192'],
			[16384, '16384 x 16384'],
		],
		help: 'Hard clamp. Textures larger than this are skipped rather than risking an out-of-memory tab crash.',
	},

	// --------------------------------------------------------------- Trigger
	hotkeyEnabled: {
		group: 'Trigger',
		type: 'bool',
		default: true,
		label: 'Enable in-page hotkey',
		help: 'The extension shortcut (configurable at chrome://extensions/shortcuts) always works regardless of this setting.',
	},
	hotkey: {
		group: 'Trigger',
		type: 'hotkey',
		default: { code: 'F8', ctrl: false, shift: false, alt: false, meta: false },
		label: 'In-page hotkey',
		help: 'Recorded as a physical key code, so it works on any keyboard layout. Never fires while a text field is focused.',
	},

	// ------------------------------------------------------------- Interface
	overlayEnabled: {
		group: 'Interface',
		type: 'bool',
		default: true,
		label: 'Show progress overlay',
		help: 'An in-page panel showing capture stage, counts and progress. Rendered in a shadow root so page styles cannot affect it.',
	},
	overlayPosition: {
		group: 'Interface',
		type: 'select',
		default: 'top-right',
		label: 'Overlay position',
		options: [
			['top-left', 'Top left'],
			['top-right', 'Top right'],
			['bottom-left', 'Bottom left'],
			['bottom-right', 'Bottom right'],
		],
	},
	overlayAutoHide: {
		group: 'Interface',
		type: 'number',
		default: 8,
		min: 0,
		max: 120,
		label: 'Auto-hide after (seconds)',
		help: '0 keeps the result panel open until dismissed.',
	},

	// ----------------------------------------------------------- Diagnostics
	logLevel: {
		group: 'Diagnostics',
		type: 'select',
		default: 'info',
		label: 'Console log level',
		options: LOG_LEVELS.map(l => [l, l]),
		help: 'Recent messages are always retained in memory regardless of this setting, so a failed capture can be diagnosed after the fact via "Copy diagnostics".',
	},
	logCategories: {
		group: 'Diagnostics',
		type: 'multicheck',
		default: Object.fromEntries(LOG_CATEGORIES.map(c => [c, true])),
		label: 'Log categories',
		options: LOG_CATEGORIES.map(c => [c, c]),
	},
	logRingSize: {
		group: 'Diagnostics',
		type: 'number',
		default: 2000,
		min: 100,
		max: 20000,
		label: 'Retained log entries',
	},
	warnOnUnknownAttributes: {
		group: 'Diagnostics',
		type: 'bool',
		default: true,
		label: 'Warn about unidentified vertex attributes',
		help: 'Surfaces the most common reason a capture comes back empty.',
	},
};

/** Every default, keyed by setting name. Also the exact key set we request from storage. */
export const DEFAULTS = Object.freeze(
	Object.fromEntries(Object.entries(SETTINGS).map(([key, def]) => [key, structuredClone(def.default)]))
);

/** Settings grouped for rendering, preserving GROUPS order. */
export function groupedSettings() {
	const out = new Map(GROUPS.map(g => [g, []]));
	for (const [key, def] of Object.entries(SETTINGS)) {
		if (!out.has(def.group)) out.set(def.group, []);
		out.get(def.group).push({ key, ...def });
	}
	return out;
}

/** Clamp/repair a settings object so a corrupt stored value can never break capture. */
export function coerce(raw) {
	const out = { ...DEFAULTS };
	if (!raw || typeof raw !== 'object') return out;

	for (const [key, def] of Object.entries(SETTINGS)) {
		if (!(key in raw)) continue;
		const value = raw[key];

		switch (def.type) {
			case 'bool':
				out[key] = Boolean(value);
				break;
			case 'number':
			case 'range': {
				const n = Number(value);
				if (!Number.isFinite(n)) break;
				out[key] = Math.min(def.max ?? Infinity, Math.max(def.min ?? -Infinity, n));
				break;
			}
			case 'select': {
				const allowed = def.options.map(([v]) => v);
				// Stored values may arrive as strings even for numeric options.
				const match = allowed.find(v => String(v) === String(value));
				if (match !== undefined) out[key] = match;
				break;
			}
			case 'text':
				out[key] = String(value).slice(0, 64).replace(/[^\w.-]/g, '') || def.default;
				break;
			case 'hotkey':
				if (value && typeof value === 'object' && typeof value.code === 'string') {
					out[key] = {
						code: value.code,
						ctrl: Boolean(value.ctrl),
						shift: Boolean(value.shift),
						alt: Boolean(value.alt),
						meta: Boolean(value.meta),
					};
				}
				break;
			case 'multicheck':
				if (value && typeof value === 'object') {
					out[key] = Object.fromEntries(
						def.options.map(([k]) => [k, k in value ? Boolean(value[k]) : true])
					);
				}
				break;
			default:
				out[key] = value;
		}
	}
	return out;
}

/** Read all settings from extension storage. `api` is `chrome` or `browser`. */
export async function loadSettings(api) {
	try {
		const stored = await api.storage.sync.get(DEFAULTS);
		return coerce(stored);
	} catch {
		return { ...DEFAULTS };
	}
}

export function describeHotkey(hk) {
	if (!hk || !hk.code) return 'unset';
	const parts = [];
	if (hk.ctrl) parts.push('Ctrl');
	if (hk.alt) parts.push('Alt');
	if (hk.shift) parts.push('Shift');
	if (hk.meta) parts.push('Meta');
	parts.push(hk.code.replace(/^(Key|Digit)/, ''));
	return parts.join(' + ');
}

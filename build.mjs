import * as esbuild from 'esbuild';
import { mkdir, writeFile, copyFile, rm, readdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';

const WATCH = process.argv.includes('--watch');
const VERSION = JSON.parse(await import('node:fs').then(fs => fs.promises.readFile('package.json', 'utf8'))).version;

/** Compact local timestamp, e.g. 0804-1523. Identifies which build is running. */
const BUILD_ID = (() => {
	const d = new Date();
	const pad = n => String(n).padStart(2, '0');
	return `${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}`;
})();

const TARGETS = ['chrome', 'firefox'];

/** Bundle entry points. All are IIFE classic scripts so they can be used as
 *  MAIN-world content scripts (which cannot be ES modules) and as a Firefox
 *  background script without a `type: module` declaration. */
const ENTRIES = {
	'main-world': 'src/main/index.js',
	'bridge': 'src/isolated/bridge.js',
	'service-worker': 'src/worker/service-worker.js',
	'options': 'src/ui/options.js',
	'popup': 'src/ui/popup.js',
};

const STATIC = [
	['src/ui/options.html', 'options.html'],
	['src/ui/popup.html', 'popup.html'],
	['src/ui/ui.css', 'ui.css'],
	['icon.png', 'icon.png'],
];

function manifest(target) {
	const base = {
		manifest_version: 3,
		name: 'WebGL Ripper',
		description: 'Rip models and textures from WebGL and WebGPU applications',
		author: 'Rilshrink',
		version: VERSION,
		icons: { 16: 'icon.png', 48: 'icon.png', 128: 'icon.png' },
		content_scripts: [
			{
				// The capture core. MAIN world so that patching
				// HTMLCanvasElement.prototype.getContext is visible to page scripts.
				// document_start guarantees we install before any page script runs.
				matches: ['<all_urls>'],
				js: ['main-world.js'],
				run_at: 'document_start',
				all_frames: true,
				world: 'MAIN',
			},
			{
				// Relay between the MAIN world (no chrome.* access) and the worker.
				matches: ['<all_urls>'],
				js: ['bridge.js'],
				run_at: 'document_start',
				all_frames: true,
				world: 'ISOLATED',
			},
		],
		action: { default_popup: 'popup.html', default_title: 'WebGL Ripper' },
		options_ui: { page: 'options.html', open_in_tab: true },
		commands: {
			'capture-scene': {
				suggested_key: { default: 'Alt+Shift+R' },
				description: 'Capture the 3D scene in the active tab',
			},
		},
		permissions: ['storage', 'contextMenus', 'activeTab'],
		host_permissions: ['<all_urls>'],
	};

	if (target === 'chrome') {
		base.background = { service_worker: 'service-worker.js' };
	} else {
		// Firefox MV3 uses an event page rather than a service worker.
		base.background = { scripts: ['service-worker.js'] };
		base.browser_specific_settings = {
			gecko: { id: 'rilshrink@webglripper', strict_min_version: '128.0' },
		};
	}

	return base;
}

async function copyStatic(outdir) {
	for (const [from, to] of STATIC) {
		if (!existsSync(from)) {
			console.warn(`  ! missing static file: ${from}`);
			continue;
		}
		await copyFile(from, path.join(outdir, to));
	}
}

async function buildTarget(target) {
	const outdir = path.join('dist', target);
	await mkdir(outdir, { recursive: true });

	const ctx = await esbuild.context({
		entryPoints: Object.fromEntries(
			Object.entries(ENTRIES).map(([name, entry]) => [name, entry])
		),
		outdir,
		bundle: true,
		format: 'iife',
		target: ['chrome111', 'firefox128'],
		platform: 'browser',
		sourcemap: WATCH ? 'inline' : false,
		minify: !WATCH,
		legalComments: 'none',
		logLevel: 'warning',
		define: {
			__BUILD_TARGET__: JSON.stringify(target),
			__VERSION__: JSON.stringify(VERSION),
			// Surfaced in the console banner and diagnostics header. Reloading an
			// unpacked extension needs both an extension reload *and* a page
			// reload, and a stale content script is otherwise indistinguishable
			// from a bug — this makes it obvious at a glance.
			__BUILD_ID__: JSON.stringify(BUILD_ID),
		},
	});

	await ctx.rebuild();
	await writeFile(
		path.join(outdir, 'manifest.json'),
		JSON.stringify(manifest(target), null, '\t')
	);
	await copyStatic(outdir);

	if (WATCH) {
		await ctx.watch();
		console.log(`  watching ${target}...`);
	} else {
		await ctx.dispose();
	}
	console.log(`  built dist/${target}`);
}

await rm('dist', { recursive: true, force: true });
console.log(`WebGL Ripper ${VERSION}`);
for (const t of TARGETS) await buildTarget(t);

if (WATCH) {
	console.log('\nWatching for changes. Load dist/chrome or dist/firefox as an unpacked extension.');
} else {
	console.log('\nLoad dist/chrome (chrome://extensions) or dist/firefox (about:debugging) as an unpacked extension.');
}

/**
 * Playwright driver for capturing from a real page.
 *
 * The e2e suite already proves the extension can be driven from Playwright, but
 * it does so against local fixtures it wrote itself. This is the same machinery
 * generalised to an arbitrary URL, which is what makes "capture, measure, change
 * something, capture again" possible without a human holding the browser.
 *
 * Three things differ from the e2e setup, and all three are what real sites need:
 *
 *  1. The canvas is usually in a cross-origin iframe, so the capturing frame has
 *     to be found rather than assumed, and the trigger issued *in that frame*.
 *  2. The delivered bytes are read out of the page rather than through Chrome's
 *     download machinery. A blob download initiated from inside a sandboxed
 *     iframe — which is how Sketchfab embeds — is blocked outright, so the
 *     anchor click the bridge performs may never produce a file. The blob URL is
 *     posted alongside it, so we fetch it ourselves and keep the download event
 *     only as a fallback.
 *  3. Viewers that render on demand need a nudge before they will draw a frame.
 */

import { chromium } from '@playwright/test';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
export const EXTENSION = path.join(ROOT, 'dist', 'chrome');

/** Bytes per round trip when reading the captured file out of the page. */
const CHUNK = 4 * 1024 * 1024;

/**
 * GPU backends.
 *
 * SwiftShader is deterministic and headless, which is what CI wants. It is also
 * a lie: it advertises a different renderer string and no compressed-texture
 * extensions, so engines take different code paths and some refuse to start at
 * all. Real sites get hardware, which on macOS means ANGLE-on-Metal and a headed
 * browser — Chrome will not hand out a hardware context to a headless one here.
 */
const GPU_ARGS = {
	swiftshader: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'],
	hardware: ['--use-angle=default', '--ignore-gpu-blocklist', '--enable-gpu-rasterization'],
};

/**
 * @param {object} options
 * @param {'swiftshader'|'hardware'} options.gpu
 * @param {boolean} [options.headless] defaults to true only for swiftshader
 * @param {string} [options.downloadsPath]
 * @returns {Promise<import('@playwright/test').BrowserContext>}
 */
export async function launchBrowser({ gpu = 'swiftshader', headless, downloadsPath } = {}) {
	if (!GPU_ARGS[gpu]) throw new Error(`unknown gpu mode "${gpu}" (expected swiftshader or hardware)`);

	// `channel: 'chromium'` matters: the default headless build is the headless
	// *shell*, which cannot load extensions at all, and stable Chrome 137+ no
	// longer honours --load-extension.
	return chromium.launchPersistentContext('', {
		channel: 'chromium',
		headless: headless ?? gpu === 'swiftshader',
		acceptDownloads: true,
		downloadsPath,
		viewport: { width: 1280, height: 900 },
		args: [
			`--disable-extensions-except=${EXTENSION}`,
			`--load-extension=${EXTENSION}`,
			...GPU_ARGS[gpu],
		],
	});
}

/**
 * The extension's own id, taken from whichever extension context registered first.
 * Needed to reach the options page, which is the only place `chrome.storage` is
 * reachable — and therefore the only supported way to change settings.
 */
export async function extensionId(context, timeout = 15_000) {
	const deadline = Date.now() + timeout;
	while (Date.now() < deadline) {
		const contexts = [...context.serviceWorkers(), ...context.backgroundPages()];
		for (const target of contexts) {
			const match = /^chrome-extension:\/\/([a-z]{32})\//.exec(target.url());
			if (match) return match[1];
		}
		await new Promise(resolve => setTimeout(resolve, 100));
	}
	throw new Error('the extension never registered a service worker; is dist/chrome built?');
}

/**
 * Write settings through the real storage the extension reads from.
 *
 * Capture reads settings once per trigger via `getSettings()`, and the bridge
 * pushes them on `storage.onChanged`, so this takes effect without a reload.
 */
export async function applySettings(context, id, settings) {
	if (!settings || !Object.keys(settings).length) return;
	const page = await context.newPage();
	try {
		await page.goto(`chrome-extension://${id}/options.html`);
		await page.evaluate(async values => {
			await chrome.storage.sync.set(values);
		}, settings);
	} finally {
		await page.close();
	}
	// The bridge relays the change to the MAIN world asynchronously.
	await new Promise(resolve => setTimeout(resolve, 250));
}

/**
 * Rank the frames that could plausibly be the one rendering.
 *
 * Taking the first frame with a context is wrong on exactly the sites that
 * matter. A Sketchfab model page creates a throwaway WebGL1 capability probe in
 * the top frame and renders the actual model in a cross-origin embed iframe — so
 * "first frame with a context" arms the probe, waits 30 seconds and reports that
 * the page is animating but never drew.
 *
 * The discriminator is a *large, on-screen canvas*, not a context count. Frames
 * are returned best-first so the caller can fall through to the next one when a
 * capture comes back empty.
 */
export async function findCaptureFrames(page, { timeout = 45_000 } = {}) {
	const deadline = Date.now() + timeout;
	let best = [];

	while (Date.now() < deadline) {
		const candidates = [];

		for (const frame of page.frames()) {
			let info = null;
			try {
				info = await frame.evaluate(() => {
					const ripper = window.__webglRipper;
					let area = 0;
					for (const canvas of document.querySelectorAll('canvas')) {
						const rect = canvas.getBoundingClientRect();
						area = Math.max(area, rect.width * rect.height);
					}
					return {
						contexts: (ripper?.contexts ?? 0) + (ripper?.gpuDevices ?? 0),
						hooked: Boolean(ripper),
						canvasArea: area,
					};
				});
			} catch {
				// Frame navigated or detached mid-poll; it will come round again.
				continue;
			}

			if (!info.hooked) continue;
			if (!info.contexts && info.canvasArea < 1) continue;

			// A canvas big enough to be a viewport outweighs any number of
			// contexts; below that, a context is still better than nothing.
			const score = (info.canvasArea >= 40_000 ? 1_000_000 : 0)
				+ Math.min(info.canvasArea, 900_000)
				+ info.contexts;

			candidates.push({ frame, score, ...info });
		}

		candidates.sort((a, b) => b.score - a.score);
		if (candidates.length > best.length) best = candidates;

		// A frame with a real viewport-sized canvas is as good as it gets; stop
		// waiting for a better one.
		if (candidates[0]?.canvasArea >= 40_000) return candidates;

		await new Promise(resolve => setTimeout(resolve, 400));
	}

	if (best.length) return best;

	throw new Error(
		`no frame reported a graphics context or canvas within ${timeout}ms ` +
		`(${page.frames().length} frames)`
	);
}

/** Backwards-compatible single-frame lookup. */
export async function findCaptureFrame(page, options) {
	const [first] = await findCaptureFrames(page, options);
	return first.frame;
}

/**
 * Make an on-demand renderer draw.
 *
 * Model viewers render once and then idle, which is the documented reason a
 * capture has to be armed and then the camera orbited. Dragging across the
 * canvas is the generic version of that, and it costs nothing on a page that
 * was already animating.
 */
export async function nudge(page, frame) {
	const canvas = frame.locator('canvas').first();
	let box = null;
	try {
		box = await canvas.boundingBox({ timeout: 5_000 });
	} catch {
		box = null;
	}
	if (!box || box.width < 8 || box.height < 8) return false;

	const cx = box.x + box.width / 2;
	const cy = box.y + box.height / 2;

	await page.mouse.move(cx, cy);
	await page.mouse.down();
	for (let i = 1; i <= 8; i++) {
		await page.mouse.move(cx + i * 6, cy + i * 2);
		await new Promise(resolve => setTimeout(resolve, 16));
	}
	await page.mouse.up();
	await page.mouse.wheel(0, -120);
	return true;
}

/**
 * Arm the listeners the capture will report through, trigger it, and wait.
 *
 * @returns {Promise<{ok: boolean, filename: string|null, data: Buffer|null,
 *                    stages: object[], failure: object|null}>}
 */
export async function captureFrom(frame, { timeout = 180_000 } = {}) {
	await frame.evaluate(() => {
		window.__wgrHarness = { download: null, stages: [] };
		window.addEventListener('message', event => {
			const data = event.data;
			if (data?.channel !== 'webgl-ripper') return;
			if (data.type === 'main:download') {
				window.__wgrHarness.download = data.payload;
			} else if (data.type === 'main:status') {
				window.__wgrHarness.stages.push(data.payload);
			}
		});
	});

	await frame.evaluate(() => window.__webglRipper.capture());

	// Terminal states are download-delivered, failed, or cancelled. Anything else
	// means the capture is still working and the timeout is the only backstop.
	await frame.waitForFunction(
		() => {
			const h = window.__wgrHarness;
			if (!h) return false;
			if (h.download) return true;
			return h.stages.some(s => s.stage === 'failed' || s.stage === 'cancelled');
		},
		null,
		{ timeout }
	);

	const { download, stages } = await frame.evaluate(() => ({
		download: window.__wgrHarness.download,
		stages: window.__wgrHarness.stages,
	}));

	if (!download) {
		const failure = stages.findLast?.(s => s.stage === 'failed' || s.stage === 'cancelled')
			?? [...stages].reverse().find(s => s.stage === 'failed' || s.stage === 'cancelled')
			?? null;
		return { ok: false, filename: null, data: null, stages, failure };
	}

	const data = await readBlob(frame, download.url);
	return { ok: true, filename: download.filename, data, stages, failure: null };
}

/**
 * Pull a blob URL's bytes out of the page in chunks.
 *
 * Whole-array transfer through `evaluate` is quadratic-ish on large payloads and
 * a capture is routinely tens of megabytes, so the bytes are staged in the page
 * and handed back a chunk at a time as base64.
 */
async function readBlob(frame, url) {
	const total = await frame.evaluate(async u => {
		const response = await fetch(u);
		window.__wgrBytes = new Uint8Array(await response.arrayBuffer());
		return window.__wgrBytes.byteLength;
	}, url);

	const parts = [];
	for (let offset = 0; offset < total; offset += CHUNK) {
		const base64 = await frame.evaluate(
			([start, size]) => {
				const slice = window.__wgrBytes.subarray(start, start + size);
				let binary = '';
				// String.fromCharCode.apply blows the argument limit past ~64k.
				const step = 0x8000;
				for (let i = 0; i < slice.length; i += step) {
					binary += String.fromCharCode.apply(null, slice.subarray(i, i + step));
				}
				return btoa(binary);
			},
			[offset, Math.min(CHUNK, total - offset)]
		);
		parts.push(Buffer.from(base64, 'base64'));
	}

	await frame.evaluate(() => { delete window.__wgrBytes; });
	return Buffer.concat(parts);
}

/** Everything the extension knows about what just happened. */
export async function diagnostics(frame) {
	try {
		return await frame.evaluate(() => window.__webglRipper.diagnostics());
	} catch (error) {
		return `diagnostics unavailable: ${error.message}`;
	}
}

/**
 * One capture, start to finish, with everything persisted.
 *
 * Writes on failure too — a rip that produced nothing is exactly when the
 * diagnostics matter, and the extension already distinguishes no-context from
 * no-frame from no-draws from no-geometry.
 */
export async function rip({
	url,
	out,
	gpu = 'swiftshader',
	headless,
	settleMs = 6_000,
	shouldNudge = true,
	settings = {},
	timeout = 180_000,
	attempts = 3,
	retryDelayMs = 4_000,
	onLog = () => {},
}) {
	await mkdir(out, { recursive: true });

	const context = await launchBrowser({ gpu, headless, downloadsPath: path.join(out, 'downloads') });
	const consoleLines = [];

	try {
		const id = await extensionId(context);
		onLog(`extension ${id}`);

		// Debug logging is the whole point of an evidence run; the default `info`
		// hides the per-attribute and per-sampler decisions. The ring is raised to
		// its maximum because a viewer that idles before it draws can still emit
		// thousands of lines while we wait, and the interesting ones are early.
		await applySettings(context, id, { logLevel: 'debug', logRingSize: 20_000, ...settings });

		const page = context.pages()[0] ?? await context.newPage();
		page.on('console', message => {
			consoleLines.push(`[${message.type()}] ${message.text()}`);
		});
		page.on('pageerror', error => consoleLines.push(`[pageerror] ${error.message}`));

		onLog(`navigating to ${url}`);
		await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60_000 });

		// Let the scene finish streaming in. A viewer that is still downloading
		// geometry will happily render a frame containing almost nothing — and on
		// a page whose viewer lives in an iframe, the iframe may not even exist yet.
		await page.waitForTimeout(settleMs);

		const candidates = await findCaptureFrames(page);
		onLog(
			`candidate frames: ${candidates
				.map(c => `${short(c.frame.url())} (canvas ${Math.round(c.canvasArea)}px², ${c.contexts} ctx)`)
				.join('; ')}`
		);

		let result = null;
		let frame = null;

		// A frame that holds only a discarded capability probe looks identical to
		// the real one until you try it, so fall through the ranking rather than
		// betting everything on the top candidate.
		//
		// Attempts within a frame matter separately: a streaming viewer may still
		// be loading geometry, and a capture that lands early gets a frame that
		// drew almost nothing. Re-nudging between attempts also covers viewers
		// that stop rendering the moment the pointer leaves.
		outer:
		for (const candidate of candidates) {
			frame = candidate.frame;
			onLog(`trying frame ${short(frame.url())}`);

			for (let attempt = 1; attempt <= attempts; attempt++) {
				if (shouldNudge) {
					const nudged = await nudge(page, frame);
					if (attempt === 1) onLog(nudged ? '  nudged the canvas' : '  no canvas to nudge');
					await page.waitForTimeout(500);
				}

				result = await captureFrom(frame, { timeout });
				if (result.ok) break outer;

				onLog(`  attempt ${attempt}/${attempts} produced nothing: ${result.failure?.message ?? 'unknown'}`);
				if (attempt < attempts) await page.waitForTimeout(retryDelayMs);
			}
		}

		const dump = await diagnostics(frame);

		await writeFile(path.join(out, 'diagnostics.txt'), dump);
		await writeFile(path.join(out, 'console.log'), consoleLines.join('\n'));
		await writeFile(
			path.join(out, 'stages.json'),
			JSON.stringify({ url, gpu, ok: result?.ok ?? false, failure: result?.failure, stages: result?.stages ?? [] }, null, '\t')
		);

		if (result?.ok) {
			const base = path.join(out, sanitize(result.filename ?? 'capture.glb'));
			await writeFile(base, result.data);
			onLog(`wrote ${base} (${result.data.length} bytes)`);
			return { ...result, path: base, diagnostics: dump, console: consoleLines };
		}

		onLog(`capture failed: ${result?.failure?.message ?? 'unknown reason'}`);
		return { ...(result ?? { ok: false, stages: [], failure: null }), path: null, diagnostics: dump, console: consoleLines };
	} finally {
		await context.close();
	}
}

function sanitize(name) {
	return String(name).replace(/[/\\]/g, '_').replace(/[^\w.\- ]/g, '') || 'capture.glb';
}

function short(url) {
	return String(url).slice(0, 90);
}

/**
 * Point a viewer page at the thing that actually renders.
 *
 * A Sketchfab *model* page is a marketing page: the viewer sits behind a lazily
 * mounted, click-to-start iframe, and the top frame only ever holds a discarded
 * capability probe. The embed URL with `autostart=1` is the same viewer without
 * the ceremony, and is what a capture from that page ends up recording anyway.
 */
export function normalizeUrl(url) {
	const sketchfab = /^https?:\/\/(?:www\.)?sketchfab\.com\/3d-models\/[^/?#]*-([0-9a-f]{32})/i.exec(url);
	if (sketchfab) {
		const id = sketchfab[1];
		const params = new URLSearchParams({
			autostart: '1',
			ui_infos: '0',
			ui_controls: '0',
			ui_watermark: '0',
			ui_hint: '0',
			dnt: '1',
		});
		return `https://sketchfab.com/models/${id}/embed?${params}`;
	}
	return url;
}

#!/usr/bin/env node
/**
 * Capture a model from a URL.
 *
 *   npm run rip -- <url> [--out dir] [--gpu hardware] [--no-nudge] [--settle ms]
 *
 * Everything lands in the output directory: the .glb, the extension's own
 * diagnostics dump, the page console, and the capture's stage timeline. A failed
 * run still writes all of those, because that is when they are worth having.
 */

import path from 'node:path';
import { rip, ROOT, normalizeUrl } from './driver.mjs';

const args = process.argv.slice(2);

function flag(name, fallback = null) {
	const index = args.indexOf(`--${name}`);
	if (index === -1) return fallback;
	const value = args[index + 1];
	return value && !value.startsWith('--') ? value : true;
}

const requested = args.find(arg => !arg.startsWith('--') && /^https?:|^file:/.test(arg));

if (!requested) {
	console.error('usage: npm run rip -- <url> [--out dir] [--gpu swiftshader|hardware] [--no-nudge] [--settle ms] [--raw-url]');
	process.exit(2);
}

// Viewer pages often wrap the real renderer; --raw-url opts out of the rewrite.
const url = args.includes('--raw-url') ? requested : normalizeUrl(requested);
if (url !== requested) console.log(`  (viewer URL: ${url})`);

/**
 * `--set key=value` overrides an extension setting for this run.
 *
 * A/B-ing the capture paths against a real site is the only way to tell which
 * one is responsible for a given artefact, and editing options in a throwaway
 * browser profile by hand is not repeatable.
 */
const settings = {};
for (let i = 0; i < args.length; i++) {
	if (args[i] !== '--set') continue;
	const [key, ...rest] = String(args[i + 1] ?? '').split('=');
	if (!key || !rest.length) continue;
	const raw = rest.join('=');
	settings[key] = raw === 'true' ? true : raw === 'false' ? false : Number.isFinite(Number(raw)) ? Number(raw) : raw;
}

const gpu = flag('gpu', 'swiftshader');
const out = path.resolve(ROOT, flag('out', path.join('artifacts', hostSlug(url))));
const settleMs = Number(flag('settle', 6_000));
const shouldNudge = !args.includes('--no-nudge');
const headless = args.includes('--headed') ? false : undefined;

console.log(`rip ${url}`);
console.log(`  gpu=${gpu} out=${out} settle=${settleMs}ms nudge=${shouldNudge}`);
if (Object.keys(settings).length) console.log(`  settings: ${JSON.stringify(settings)}`);

const result = await rip({
	url,
	out,
	gpu,
	headless,
	settleMs,
	shouldNudge,
	settings,
	onLog: message => console.log(`  ${message}`),
});

if (!result.ok) {
	console.error(`\nFAILED: ${result.failure?.message ?? 'no file was produced'}`);
	console.error(`  reason: ${result.failure?.reason ?? 'unknown'}`);
	console.error(`  diagnostics: ${path.join(out, 'diagnostics.txt')}`);
	process.exit(1);
}

console.log(`\nOK ${result.path}`);

function hostSlug(target) {
	try {
		return new URL(target).hostname.replace(/[^\w.-]/g, '_');
	} catch {
		return 'capture';
	}
}

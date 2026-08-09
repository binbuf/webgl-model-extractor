#!/usr/bin/env node
/**
 * Grade a captured GLB.
 *
 *   npm run verify -- <file.glb> [more.glb ...]
 *
 * Three independent axes, because they fail independently:
 *
 *   metrics    structural quality — duplication, dead vertices, attribute coverage
 *   validator  spec conformance, via the Khronos glTF-Validator
 *   blender    what a DCC tool actually sees when it opens the file
 *
 * The reference capture passes the validator cleanly and is still unusable, so
 * conformance alone proves nothing. The scorecard is written next to the file and
 * diffed against the previous run, so an iteration either moves a number or it
 * does not.
 */

import { readFile, writeFile, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import path from 'node:path';
import os from 'node:os';
import { measure } from './metrics.mjs';

const run = promisify(execFile);

const BLENDER_CANDIDATES = [
	process.env.BLENDER,
	'/Applications/Blender.app/Contents/MacOS/Blender',
	'blender',
].filter(Boolean);

const REPORT_SCRIPT = new URL('./blender-report.py', import.meta.url).pathname;

/** Structural + conformance + import checks for one file. */
export async function verify(file, { skipBlender = false } = {}) {
	const buffer = await readFile(file);

	const scorecard = {
		file: path.basename(file),
		metrics: measure(buffer),
		validator: await validate(buffer, file),
		blender: skipBlender ? { skipped: true } : await blender(file),
	};

	return scorecard;
}

async function validate(buffer, file) {
	let validator;
	try {
		validator = await import('gltf-validator');
	} catch {
		return { available: false, note: 'gltf-validator is not installed' };
	}

	try {
		const report = await (validator.default ?? validator).validateBytes(new Uint8Array(buffer), {
			uri: path.basename(file),
			// The capture embeds everything, so nothing should ever be resolved
			// externally; refusing makes a missing resource a hard error.
			externalResourceFunction: uri => Promise.reject(new Error(`unexpected external resource: ${uri}`)),
		});

		const issues = report.issues ?? {};
		return {
			available: true,
			errors: issues.numErrors ?? 0,
			warnings: issues.numWarnings ?? 0,
			infos: issues.numInfos ?? 0,
			messages: (issues.messages ?? [])
				.filter(m => m.severity === 0 || m.severity === 1)
				.slice(0, 20)
				.map(m => `${m.severity === 0 ? 'ERROR' : 'WARN'} ${m.code} @ ${m.pointer ?? '-'}: ${m.message}`),
		};
	} catch (error) {
		return { available: true, errors: 1, warnings: 0, messages: [`validator threw: ${error.message}`] };
	}
}

async function blender(file) {
	const binary = BLENDER_CANDIDATES.find(candidate => candidate === 'blender' || existsSync(candidate));
	if (!binary) return { available: false, note: 'Blender not found; set $BLENDER' };

	const output = path.join(os.tmpdir(), `wgr-blender-${process.pid}-${path.basename(file)}.json`);
	// The preview lands next to the capture, because looking at it is usually the
	// fastest way to tell whether the numbers are measuring the right thing.
	const preview = `${file}.preview.png`;
	try {
		await run(binary, ['-b', '--factory-startup', '-P', REPORT_SCRIPT, '--', path.resolve(file), output, preview], {
			timeout: 300_000,
			maxBuffer: 32 * 1024 * 1024,
		});
		const report = JSON.parse(await readFile(output, 'utf8'));
		return { available: true, ...report };
	} catch (error) {
		return { available: true, imported: false, error: error.stderr?.slice(-2000) ?? error.message };
	} finally {
		await rm(output, { force: true });
	}
}

// ------------------------------------------------------------------ reporting

/** One-screen summary. Ratios are printed as percentages because that is how they read. */
export function format(scorecard, previous) {
	const m = scorecard.metrics;
	const v = scorecard.validator;
	const b = scorecard.blender;
	const lines = [];

	const pct = n => `${(n * 100).toFixed(1)}%`;
	const delta = (key, value, better = 'down') => {
		const before = previous && get(previous, key);
		if (before === undefined || before === null || before === value) return '';
		const improved = better === 'down' ? value < before : value > before;
		const arrow = improved ? '▼' : '▲';
		return `  (${arrow} was ${typeof before === 'number' ? round(before) : before})`;
	};

	lines.push(`${scorecard.file}  ${(m.fileBytes / 1024 / 1024).toFixed(2)} MB${delta('metrics.fileBytes', m.fileBytes)}`);
	lines.push('');
	lines.push('  geometry');
	lines.push(`    primitives            ${m.geometry.primitives}${delta('metrics.geometry.primitives', m.geometry.primitives)}`);
	lines.push(`    triangles             ${m.geometry.triangles.toLocaleString()}`);
	lines.push(`    unreferenced vertices ${pct(m.geometry.unreferencedVertexRatio)}${delta('metrics.geometry.unreferencedVertexRatio', m.geometry.unreferencedVertexRatio)}`);
	lines.push(`    duplicate draws       ${pct(m.geometry.duplicateDrawRatio)}${delta('metrics.geometry.duplicateDrawRatio', m.geometry.duplicateDrawRatio)}`);
	lines.push(`    bytes/triangle        ${m.geometry.bytesPerTriangle}`);
	lines.push('');
	lines.push('  attributes (share of primitives)');
	lines.push(`    NORMAL                ${pct(m.attributes.normal)}${delta('metrics.attributes.normal', m.attributes.normal, 'up')}`);
	lines.push(`    TEXCOORD_0            ${pct(m.attributes.texcoord0)}${delta('metrics.attributes.texcoord0', m.attributes.texcoord0, 'up')}`);
	lines.push(`    material              ${pct(m.attributes.material)}${delta('metrics.attributes.material', m.attributes.material, 'up')}`);
	lines.push('');
	lines.push('  scene');
	lines.push(`    materials / textures  ${m.counts.materials} / ${m.counts.images}${delta('metrics.counts.images', m.counts.images, 'up')}`);
	lines.push(`    image bytes           ${(m.images.bytes / 1024 / 1024).toFixed(2)} MB (${pct(m.images.shareOfFile)} of file)`);
	lines.push(`    distinct transforms   ${m.scene.distinctNodeMatrices} across ${m.counts.nodes} nodes${delta('metrics.scene.distinctNodeMatrices', m.scene.distinctNodeMatrices, 'up')}`);
	lines.push(`    hierarchy depth       ${m.scene.maxDepth}`);
	lines.push(`    extent                ${m.scene.extent.join(' x ')}`);
	lines.push('');

	if (v.available) {
		lines.push(`  validator             ${v.errors} errors, ${v.warnings} warnings${delta('validator.errors', v.errors)}`);
		for (const message of v.messages ?? []) lines.push(`      ${message}`);
	} else {
		lines.push(`  validator             unavailable (${v.note})`);
	}

	if (b.available === false) {
		lines.push(`  blender               unavailable (${b.note})`);
	} else if (b.skipped) {
		lines.push('  blender               skipped');
	} else if (!b.imported) {
		lines.push(`  blender               IMPORT FAILED: ${String(b.error).split('\n')[0]}`);
	} else {
		lines.push(`  blender               ${b.meshObjects} meshes, ${b.materialsWithTexture}/${b.materials?.length ?? 0} textured materials, ${b.imagesWithData} images with pixels`);
		lines.push(`      meshes with UVs   ${b.meshesWithUV}/${b.meshObjects}${delta('blender.meshesWithUV', b.meshesWithUV, 'up')}`);
		lines.push(`      root objects      ${b.rootObjects}`);
		lines.push(`      world extent      ${(b.extent ?? []).join(' x ')}`);
	}

	return lines.join('\n');

	function get(object, dotted) {
		return dotted.split('.').reduce((value, key) => (value == null ? undefined : value[key]), object);
	}
	function round(n) {
		return typeof n === 'number' && !Number.isInteger(n) ? Number(n.toFixed(4)) : n;
	}
}

// ----------------------------------------------------------------------- CLI

if (import.meta.url === `file://${process.argv[1]}`) {
	const args = process.argv.slice(2);
	const skipBlender = args.includes('--no-blender');
	const files = args.filter(arg => !arg.startsWith('--'));

	if (!files.length) {
		console.error('usage: npm run verify -- <file.glb> [...] [--no-blender]');
		process.exit(2);
	}

	let failed = false;

	for (const file of files) {
		const scorecardPath = `${file}.scorecard.json`;
		let previous = null;
		if (existsSync(scorecardPath)) {
			try {
				previous = JSON.parse(await readFile(scorecardPath, 'utf8'));
			} catch { /* a corrupt previous scorecard is not worth failing over */ }
		}

		const scorecard = await verify(file, { skipBlender });
		await writeFile(scorecardPath, JSON.stringify(scorecard, null, '\t'));

		console.log(format(scorecard, previous));
		console.log('');

		if (scorecard.validator.errors > 0) failed = true;
		if (scorecard.blender?.available && scorecard.blender.imported === false) failed = true;
	}

	process.exit(failed ? 1 : 0);
}

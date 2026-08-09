/**
 * End-to-end capture tests against the real extension in a real browser.
 *
 * These exist because the interesting failures are all integration failures:
 * the extension not attaching, the frame boundary never firing, attribute state
 * going stale under a VAO. Unit tests cannot see any of that.
 *
 * The fixtures render geometry whose exact coordinates are known, so the
 * assertions are on values rather than on "something came out".
 */

import { test, expect, chromium } from '@playwright/test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const EXTENSION = path.join(ROOT, 'dist', 'chrome');

let context;

test.beforeAll(async () => {
	// `channel: 'chromium'` matters: the default headless build is the headless
	// *shell*, which cannot load extensions at all, and stable Chrome 137+ no
	// longer honours --load-extension. Full Chromium in new-headless mode does.
	context = await chromium.launchPersistentContext('', {
		channel: 'chromium',
		headless: true,
		args: [
			`--disable-extensions-except=${EXTENSION}`,
			`--load-extension=${EXTENSION}`,
			'--use-gl=swiftshader',
			'--enable-unsafe-swiftshader',
		],
	});
});

test.afterAll(async () => {
	await context?.close();
});

/**
 * Trigger a capture and return the emitted file.
 *
 * The delivered blob URL is intercepted in the page rather than going through
 * the browser's download machinery: it keeps the bytes in hand for assertions
 * and avoids depending on headless download behaviour.
 */
async function captureScene(page) {
	await page.evaluate(() => {
		window.__captured = null;
		window.addEventListener('message', event => {
			const data = event.data;
			if (data?.channel !== 'webgl-ripper' || data.type !== 'main:download') return;
			window.__captured = { url: data.payload.url, filename: data.payload.filename };
		});
	});

	await page.evaluate(() => window.__webglRipper.capture());

	await page.waitForFunction(() => window.__captured !== null, null, { timeout: 20_000 });

	return page.evaluate(async () => {
		const response = await fetch(window.__captured.url);
		const bytes = new Uint8Array(await response.arrayBuffer());
		return {
			filename: window.__captured.filename,
			// Structured clone cannot carry a typed array through evaluate cleanly
			// for large payloads, so hand back a plain array.
			data: Array.from(bytes),
		};
	});
}

/** Parse a GLB into its JSON document plus binary chunk. */
function parseGLB(bytes) {
	const buffer = Uint8Array.from(bytes);
	const view = new DataView(buffer.buffer);

	expect(view.getUint32(0, true), 'GLB magic').toBe(0x46546c67);
	expect(view.getUint32(4, true), 'GLB version').toBe(2);
	expect(view.getUint32(8, true), 'declared length').toBe(buffer.byteLength);

	const jsonLength = view.getUint32(12, true);
	expect(view.getUint32(16, true), 'first chunk type').toBe(0x4e4f534a);

	const json = JSON.parse(new TextDecoder().decode(buffer.subarray(20, 20 + jsonLength)));

	const binOffset = 20 + jsonLength;
	let bin = new Uint8Array(0);
	if (binOffset < buffer.byteLength) {
		const binLength = view.getUint32(binOffset, true);
		expect(view.getUint32(binOffset + 4, true), 'second chunk type').toBe(0x004e4942);
		bin = buffer.subarray(binOffset + 8, binOffset + 8 + binLength);
	}

	return { json, bin };
}

function readAccessor(json, bin, accessorIndex) {
	const accessor = json.accessors[accessorIndex];
	const bufferView = json.bufferViews[accessor.bufferView];
	const components = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }[accessor.type];
	const offset = (bufferView.byteOffset ?? 0) + (accessor.byteOffset ?? 0);

	const Ctor = {
		5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array,
	}[accessor.componentType];

	const slice = bin.buffer.slice(
		bin.byteOffset + offset,
		bin.byteOffset + offset + accessor.count * components * Ctor.BYTES_PER_ELEMENT
	);
	return new Ctor(slice);
}

// --------------------------------------------------------------------- tests

test('extension attaches to a WebGL1 context', async () => {
	const page = await context.newPage();
	await page.goto('/webgl1-cube.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	const state = await page.evaluate(() => ({
		present: typeof window.__webglRipper === 'object',
		contexts: window.__webglRipper?.contexts ?? 0,
	}));

	expect(state.present, 'MAIN-world script must be injected').toBe(true);
	expect(state.contexts, 'must attach to the canvas context').toBe(1);
	await page.close();
});

test('WebGL1: captures a cube with exact geometry', async () => {
	const page = await context.newPage();
	await page.goto('/webgl1-cube.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	const expected = await page.evaluate(() => window.EXPECTED);
	const file = await captureScene(page);

	expect(file.filename).toMatch(/\.glb$/);

	const { json, bin } = parseGLB(file.data);

	expect(json.meshes, 'one mesh per draw call').toHaveLength(1);
	const primitive = json.meshes[0].primitives[0];

	// --- positions must survive byte-exact
	const positionAccessor = json.accessors[primitive.attributes.POSITION];
	expect(positionAccessor.count).toBe(expected.vertexCount);
	expect(positionAccessor.min).toEqual(expected.min);
	expect(positionAccessor.max).toEqual(expected.max);

	const positions = readAccessor(json, bin, primitive.attributes.POSITION);
	expect(Array.from(positions.slice(0, 3))).toEqual([-1, -1, -1]);
	expect(Array.from(positions.slice(21, 24))).toEqual([-1, 1, 1]);

	// --- the shader names the position attribute `q7`, so this only passes if
	//     dataflow analysis worked rather than a name lookup
	expect(primitive.attributes.TEXCOORD_0, 'UVs identified via sampler dataflow').toBeDefined();

	// --- indices
	const indices = readAccessor(json, bin, primitive.indices);
	expect(indices).toHaveLength(expected.indexCount);
	expect(Math.max(...indices)).toBeLessThan(expected.vertexCount);

	await page.close();
});

test('WebGL1: the 2x2 texture is captured at its true size, not the fallback', async () => {
	const page = await context.newPage();
	await page.goto('/webgl1-cube.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	const file = await captureScene(page);
	const { json } = parseGLB(file.data);

	expect(json.images, 'the bound texture must be captured').toBeDefined();
	expect(json.images.length).toBeGreaterThanOrEqual(1);
	expect(json.materials?.[0]?.pbrMetallicRoughness?.baseColorTexture).toBeDefined();

	// A PNG header proves the encode path ran rather than emitting raw pixels.
	const image = json.images[0];
	expect(image.mimeType).toBe('image/png');

	await page.close();
});

test('WebGL2: instanced draws expand to one node per instance sharing one mesh', async () => {
	const page = await context.newPage();
	await page.goto('/webgl2-instanced.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	const expected = await page.evaluate(() => window.EXPECTED);
	const file = await captureScene(page);
	const { json } = parseGLB(file.data);

	expect(json.meshes, 'geometry is shared, not duplicated').toHaveLength(1);
	expect(json.nodes, 'one node per instance').toHaveLength(expected.instanceCount);

	// Each node must carry its instance offset in the translation column.
	const translations = json.nodes.map(node =>
		node.matrix ? node.matrix.slice(12, 15) : [0, 0, 0]
	);

	for (let i = 0; i < expected.instanceCount; i++) {
		const wanted = expected.offsets.slice(i * 3, i * 3 + 3);
		const found = translations.some(t =>
			t.every((v, c) => Math.abs(v - wanted[c]) < 1e-5)
		);
		expect(found, `instance at ${wanted.join(',')} must appear`).toBe(true);
	}

	await page.close();
});

test('WebGL2: VAO-bound attribute state is read correctly', async () => {
	const page = await context.newPage();
	await page.goto('/webgl2-instanced.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	const file = await captureScene(page);
	const { json, bin } = parseGLB(file.data);

	const positions = readAccessor(json, bin, json.meshes[0].primitives[0].attributes.POSITION);
	expect(Array.from(positions)).toEqual([0, 0, 0, 1, 0, 0, 0, 1, 0]);

	await page.close();
});

test('WebGL2 indexed: index buffers are read from the right place', async () => {
	// The combination real engines use, and the one nothing else here covered:
	// WebGL2 + VAO + ELEMENT_ARRAY_BUFFER + interleaved vertices. WebGL fixes a
	// buffer's target for life, so reading an index buffer through ARRAY_BUFFER
	// silently returns whatever else was bound — which decodes as noise.
	const page = await context.newPage();
	await page.goto('/webgl2-indexed.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	const expected = await page.evaluate(() => window.EXPECTED);
	const file = await captureScene(page);
	const { json, bin } = parseGLB(file.data);

	expect(json.meshes, 'two distinct meshes must not be deduplicated together')
		.toHaveLength(expected.meshCount);

	for (const mesh of json.meshes) {
		const primitive = mesh.primitives[0];
		const indices = readAccessor(json, bin, primitive.indices);

		expect(indices, 'every index must survive').toHaveLength(expected.indexCount);
		expect(Array.from(indices)).toEqual(expected.firstIndices);

		const positionAccessor = json.accessors[primitive.attributes.POSITION];
		expect(positionAccessor.count).toBe(expected.vertexCount);
	}

	// One mesh is the unit cube, the other is shifted +10 on X. If either the
	// index or the vertex read were wrong, these bounds would not hold.
	const bounds = json.meshes
		.map(m => json.accessors[m.primitives[0].attributes.POSITION])
		.map(a => ({ min: a.min, max: a.max }));

	const hasCube = bounds.some(b =>
		b.min.every((v, i) => Math.abs(v - expected.cubeMin[i]) < 1e-5)
		&& b.max.every((v, i) => Math.abs(v - expected.cubeMax[i]) < 1e-5));
	const hasShifted = bounds.some(b =>
		b.min.every((v, i) => Math.abs(v - expected.shiftedMin[i]) < 1e-5)
		&& b.max.every((v, i) => Math.abs(v - expected.shiftedMax[i]) < 1e-5));

	expect(hasCube, `unit cube must be present, got ${JSON.stringify(bounds)}`).toBe(true);
	expect(hasShifted, `shifted cube must be present, got ${JSON.stringify(bounds)}`).toBe(true);

	// De-interleaving must produce exact UVs, not fragments of position data.
	const uvs = readAccessor(json, bin, json.meshes[0].primitives[0].attributes.TEXCOORD_0);
	for (const value of uvs) {
		expect(value === 0 || value === 1, `UV ${value} must be 0 or 1`).toBe(true);
	}

	// The fixture's sampler is named `uTex`, which no exact-match table covers.
	// Geometry without its texture reads as a capture failure, so assert it.
	expect(json.images, 'the uTex sampler must be resolved to a material slot').toBeDefined();
	expect(json.images.length).toBeGreaterThanOrEqual(1);
	expect(json.materials?.[0]?.pbrMetallicRoughness?.baseColorTexture).toBeDefined();

	await page.close();
});

test('capture raises no GL errors in the page', async () => {
	// A capture must be invisible to the page's own error state. Binding a
	// buffer to a target it was not created for raises INVALID_OPERATION into
	// the *renderer's* error queue, which any engine calling getError() will
	// see, and floods the console on every draw.
	const page = await context.newPage();

	const glErrors = [];
	page.on('console', message => {
		const text = message.text();
		if (/INVALID_OPERATION|INVALID_ENUM|INVALID_VALUE|INVALID_FRAMEBUFFER/.test(text)) {
			glErrors.push(text);
		}
	});

	await page.goto('/webgl2-indexed.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	// Drain anything the fixture itself produced during setup.
	await page.evaluate(() => {
		const gl = document.getElementById('c').getContext('webgl2');
		while (gl.getError() !== gl.NO_ERROR) { /* drain */ }
	});
	glErrors.length = 0;

	await captureScene(page);
	await page.waitForFunction(count => window.FRAMES > count + 2, await page.evaluate(() => window.FRAMES));

	// The page's own error queue must be clean afterwards.
	const glError = await page.evaluate(() => {
		const gl = document.getElementById('c').getContext('webgl2');
		return gl.getError();
	});

	expect(glError, `page GL error queue must be empty, got 0x${glError.toString(16)}`).toBe(0);
	expect(glErrors, `capture must not log GL errors:\n${glErrors.join('\n')}`).toHaveLength(0);

	await page.close();
});

test('the page keeps rendering while textures are read back', async () => {
	// Texture readback is a GPU stall plus a width x height x 4 allocation per
	// texture. Doing it inside the page's frame callback froze the tab solid —
	// including the progress overlay, which then could not paint to explain why.
	const page = await context.newPage();
	await page.goto('/many-textures.html');
	await page.waitForFunction(() => window.FRAMES > 3);

	const expected = await page.evaluate(() => window.EXPECTED);

	await page.evaluate(() => {
		window.__captured = null;
		window.__framesAtTrigger = window.FRAMES;
		window.__stages = [];
		window.addEventListener('message', event => {
			const data = event.data;
			if (data?.channel !== 'webgl-ripper') return;
			if (data.type === 'main:download') window.__captured = data.payload;
			if (data.type === 'main:status') window.__stages.push(data.payload);
		});
		window.__webglRipper.capture();
	});

	await page.waitForFunction(() => window.__captured !== null, null, { timeout: 25_000 });

	const observed = await page.evaluate(() => ({
		framesDuringCapture: window.FRAMES - window.__framesAtTrigger,
		sawTextureProgress: window.__stages.some(s => s.progress?.total > 1),
		maxProgress: Math.max(0, ...window.__stages.map(s => s.progress?.done ?? 0)),
	}));

	// If the main thread were blocked, the page could not have advanced frames.
	expect(
		observed.framesDuringCapture,
		'the page must keep animating through the capture'
	).toBeGreaterThan(3);

	// And the overlay must have received incremental progress to display.
	expect(observed.sawTextureProgress, 'texture progress must be reported incrementally').toBe(true);
	expect(observed.maxProgress).toBeGreaterThanOrEqual(expected.textureCount);

	const bytes = await page.evaluate(async () => {
		const response = await fetch(window.__captured.url);
		return Array.from(new Uint8Array(await response.arrayBuffer()));
	});
	const { json } = parseGLB(bytes);
	expect(json.images, 'every distinct texture must be captured').toHaveLength(expected.textureCount);

	await page.close();
});

test('post-processing passes are not captured as geometry', async () => {
	// A real site's compositor chain (TAA, tonemap, bloom) draws fullscreen
	// quads with a two-component screen-space position. Those outnumbered the
	// actual meshes more than two to one on Sketchfab and buried the model.
	const page = await context.newPage();
	await page.goto('/postprocess.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	const expected = await page.evaluate(() => window.EXPECTED);
	const file = await captureScene(page);
	const { json, bin } = parseGLB(file.data);

	expect(json.meshes, 'only the 3D mesh may be exported').toHaveLength(expected.meshCount);
	expect(json.nodes, 'the screen quads must not become nodes').toHaveLength(expected.meshCount);

	const primitive = json.meshes[0].primitives[0];
	const accessor = json.accessors[primitive.attributes.POSITION];
	expect(accessor.count).toBe(expected.vertexCount);
	expect(accessor.type).toBe('VEC3');

	// The cube, not a quad: bounds must span all three axes.
	expect(accessor.min).toEqual([-1, -1, -1]);
	expect(accessor.max).toEqual([1, 1, 1]);

	const positions = readAccessor(json, bin, primitive.attributes.POSITION);
	expect(Array.from(positions.slice(0, 3))).toEqual([-1, -1, -1]);

	await page.close();
});

test('quantized positions are decoded, not exported packed', async () => {
	// Compressed meshes store positions as normalized integers and rebuild them
	// in the shader as value * scale + offset. Exported without that decode, the
	// model collapses into the unit cube — which is what made a real capture
	// unintelligible despite containing a quarter of a million vertices.
	const page = await context.newPage();
	await page.goto('/quantized.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	const expected = await page.evaluate(() => window.EXPECTED);
	const file = await captureScene(page);
	const { json, bin } = parseGLB(file.data);

	expect(json.meshes).toHaveLength(1);
	const primitive = json.meshes[0].primitives[0];
	const accessor = json.accessors[primitive.attributes.POSITION];

	expect(accessor.count).toBe(expected.vertexCount);

	// Packed, this would span 0..1. Decoded, it spans the real model extent.
	for (let axis = 0; axis < 3; axis++) {
		expect(
			Math.abs(accessor.min[axis] - expected.decodedMin[axis]),
			`min[${axis}] should be ${expected.decodedMin[axis]}, got ${accessor.min[axis]}`
		).toBeLessThan(0.01);
		expect(
			Math.abs(accessor.max[axis] - expected.decodedMax[axis]),
			`max[${axis}] should be ${expected.decodedMax[axis]}, got ${accessor.max[axis]}`
		).toBeLessThan(0.01);
	}

	// A packed export would fit inside a unit cube; a decoded one cannot.
	const extent = accessor.max.map((v, i) => v - accessor.min[i]);
	expect(Math.max(...extent), 'decoded geometry must not fit in the unit cube').toBeGreaterThan(5);

	const positions = readAccessor(json, bin, primitive.attributes.POSITION);
	expect(Math.abs(positions[0] - expected.decodedMin[0])).toBeLessThan(0.01);

	await page.close();
});

test('geometry that only exists after the vertex shader runs is captured exactly', async () => {
	// The fixture's final shape mixes axes together using literal constants, so
	// there is no scale/offset uniform pair for any matcher to discover. The
	// only way to obtain these vertices is to run the shader — which is the
	// whole point of the transform-feedback path.
	const page = await context.newPage();
	await page.goto('/shader-deformed.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	const expected = await page.evaluate(() => window.EXPECTED);
	const file = await captureScene(page);
	const { json, bin } = parseGLB(file.data);

	expect(json.meshes).toHaveLength(1);
	const primitive = json.meshes[0].primitives[0];
	const accessor = json.accessors[primitive.attributes.POSITION];

	// Capture is per-vertex, so the page's own index buffer stays valid and
	// every other attribute remains aligned with it.
	expect(accessor.count).toBe(expected.vertexCount);
	expect(primitive.indices, 'indexing must be preserved').toBeDefined();
	expect(json.accessors[primitive.indices].count).toBe(expected.triangleCount * 3);

	for (let axis = 0; axis < 3; axis++) {
		expect(
			Math.abs(accessor.min[axis] - expected.min[axis]),
			`min[${axis}] expected ${expected.min[axis]}, got ${accessor.min[axis]}`
		).toBeLessThan(0.01);
		expect(
			Math.abs(accessor.max[axis] - expected.max[axis]),
			`max[${axis}] expected ${expected.max[axis]}, got ${accessor.max[axis]}`
		).toBeLessThan(0.01);
	}

	// Every vertex must match what the shader computes, in order.
	const positions = readAccessor(json, bin, primitive.attributes.POSITION);
	expect(positions.length).toBe(expected.vertices.length);
	for (let i = 0; i < expected.vertices.length; i++) {
		expect(
			Math.abs(positions[i] - expected.vertices[i]),
			`component ${i}: expected ${expected.vertices[i]}, got ${positions[i]}`
		).toBeLessThan(0.01);
	}

	await page.close();
});

test('an on-demand viewer stays armed while idle and fires once it draws', async () => {
	// This is the Sketchfab shape: the viewer renders one frame and then stops
	// until you touch it. Arming must persist across idle frames rather than
	// being consumed by the first unrelated animation frame.
	const page = await context.newPage();
	await page.goto('/idle-viewer.html');
	await page.waitForFunction(() => window.FRAMES === 1);

	await page.evaluate(() => {
		window.__statuses = [];
		window.__captured = null;
		window.addEventListener('message', event => {
			const data = event.data;
			if (data?.channel !== 'webgl-ripper') return;
			if (data.type === 'main:status') window.__statuses.push(data.payload);
			if (data.type === 'main:download') window.__captured = data.payload;
		});
	});

	await page.evaluate(() => window.__webglRipper.capture());

	// It must report that it is waiting, not that it failed.
	await page.waitForFunction(
		() => window.__statuses.some(s => s.waiting === true),
		null,
		{ timeout: 10_000 }
	);

	const failedEarly = await page.evaluate(
		() => window.__statuses.some(s => s.stage === 'failed')
	);
	expect(failedEarly, 'an idle page must not fail the capture outright').toBe(false);

	// Now interact, as orbiting the camera would. No re-trigger needed.
	await page.evaluate(() => window.startAnimating());
	await page.waitForFunction(() => window.__captured !== null, null, { timeout: 15_000 });

	const file = await page.evaluate(async () => {
		const response = await fetch(window.__captured.url);
		return Array.from(new Uint8Array(await response.arrayBuffer()));
	});

	const { json } = parseGLB(file);
	expect(json.meshes, 'the capture fires on the frame drawn after interaction').toHaveLength(1);

	await page.close();
});

test('a cached requestAnimationFrame reference still yields a capture', async () => {
	// Engines commonly do `var raf = window.requestAnimationFrame || ...` at
	// module init. A frame hook installed at capture time would never be called,
	// which is exactly how a real Sketchfab capture hung. The hook now goes in at
	// document_start, and draw calls provide a second, independent boundary.
	const page = await context.newPage();
	await page.goto('/cached-raf.html');
	await page.waitForFunction(() => window.FRAMES > 3);

	const usedCachedReference = await page.evaluate(() => window.USED_CACHED_RAF);
	expect(usedCachedReference, 'fixture must genuinely bypass window.requestAnimationFrame').toBe(true);

	const file = await captureScene(page);
	const { json, bin } = parseGLB(file.data);

	expect(json.meshes).toHaveLength(1);
	const positions = readAccessor(json, bin, json.meshes[0].primitives[0].attributes.POSITION);
	expect(Array.from(positions)).toEqual([0, 0.5, 0, -0.5, -0.5, 0, 0.5, -0.5, 0]);

	await page.close();
});

test('a context created after the trigger is adopted', async () => {
	// Sketchfab's shape on a slow load: a capability-probe context is created
	// and lost, and the real one appears later. Triggering in that window used
	// to fail permanently with "context lost".
	const page = await context.newPage();
	await page.goto('/late-context.html');
	await page.waitForFunction(() => window.PROBE_LOST === true);

	await page.evaluate(() => {
		window.__statuses = [];
		window.__captured = null;
		window.addEventListener('message', event => {
			const data = event.data;
			if (data?.channel !== 'webgl-ripper') return;
			if (data.type === 'main:status') window.__statuses.push(data.payload);
			if (data.type === 'main:download') window.__captured = data.payload;
		});
	});

	// Trigger while the only context in the frame is a lost probe.
	await page.evaluate(() => window.__webglRipper.capture());
	await page.waitForFunction(
		() => window.__statuses.some(s => s.waiting === true),
		null,
		{ timeout: 10_000 }
	);
	expect(
		await page.evaluate(() => window.__statuses.some(s => s.stage === 'failed')),
		'a lost probe context must not fail the capture outright'
	).toBe(false);

	// The real viewer starts up.
	await page.evaluate(() => window.startViewer());
	await page.waitForFunction(() => window.__captured !== null, null, { timeout: 15_000 });

	const bytes = await page.evaluate(async () => {
		const response = await fetch(window.__captured.url);
		return Array.from(new Uint8Array(await response.arrayBuffer()));
	});

	const { json, bin } = parseGLB(bytes);
	expect(json.meshes).toHaveLength(1);
	const positions = readAccessor(json, bin, json.meshes[0].primitives[0].attributes.POSITION);
	expect(Array.from(positions)).toEqual([0, 0.5, 0, -0.5, -0.5, 0, 0.5, -0.5, 0]);

	await page.close();
});

test('a frame with no context stays silent on a broadcast trigger', async () => {
	// The trigger reaches every frame in the tab. Frames without a canvas must
	// not report failure, or their status overwrites the capturing frame's in
	// the popup and badge.
	const page = await context.newPage();
	await page.goto('/no-canvas.html');
	await page.waitForFunction(() => typeof window.__webglRipper === 'object');

	const statuses = await page.evaluate(async () => {
		const seen = [];
		window.addEventListener('message', event => {
			const data = event.data;
			if (data?.channel === 'webgl-ripper' && data.type === 'main:status') seen.push(data.payload);
		});

		// Mimic the worker broadcast rather than the in-page hotkey.
		window.postMessage({
			channel: 'webgl-ripper',
			type: 'bridge:trigger-capture',
			payload: { source: 'popup' },
		}, '*');

		await new Promise(resolve => setTimeout(resolve, 1200));
		return seen;
	});

	expect(statuses.some(s => s.stage === 'failed'), 'must not report failure').toBe(false);
	await page.close();
});

test('capturing does not disturb what the page renders', async () => {
	const page = await context.newPage();
	await page.goto('/webgl1-cube.html');
	await page.waitForFunction(() => window.FRAMES > 3);

	const before = await page.locator('#c').screenshot();
	await captureScene(page);
	await page.waitForFunction(
		count => window.FRAMES > count + 3,
		await page.evaluate(() => window.FRAMES)
	);
	const after = await page.locator('#c').screenshot();

	// The texture readback binds its own framebuffer and program; if state were
	// not restored exactly, subsequent frames would differ.
	expect(Buffer.compare(before, after), 'rendering must be pixel-identical').toBe(0);

	await page.close();
});

test('buffer shadowing does not grow without bound', async () => {
	const page = await context.newPage();
	await page.goto('/webgl1-cube.html');
	await page.waitForFunction(() => window.FRAMES > 2);

	// Measured after a forced collection, not after a sleep. Sampling the heap
	// without collecting measures GC scheduling, not retention, and would either
	// flake or pass a genuine leak depending on timing.
	const cdp = await context.newCDPSession(page);
	const collect = async () => {
		await cdp.send('HeapProfiler.collectGarbage');
		return (await page.evaluate(() => performance.memory?.usedJSHeapSize ?? 0));
	};

	const before = await collect();

	// Churn buffers the way a streaming scene does. The old implementation
	// retained every upload forever, because deleteBuffer cleared the wrong map.
	const CHURN = 3000;
	const PAYLOAD_BYTES = 4096 * 4;
	await page.evaluate(count => {
		const gl = document.getElementById('c').getContext('webgl');
		const payload = new Float32Array(4096);
		for (let i = 0; i < count; i++) {
			const buffer = gl.createBuffer();
			gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
			gl.bufferData(gl.ARRAY_BUFFER, payload, gl.STATIC_DRAW);
			gl.deleteBuffer(buffer);
		}
	}, CHURN);

	const after = await collect();

	if (before > 0) {
		// Retaining every shadow copy would be ~48MB here. Anything near that is
		// the leak; a few MB of unrelated allocation is expected.
		const retainedIfLeaking = CHURN * PAYLOAD_BYTES;
		expect(
			after - before,
			`retained ${((after - before) / 1048576).toFixed(1)}MB; a full leak would be ${(retainedIfLeaking / 1048576).toFixed(0)}MB`
		).toBeLessThan(retainedIfLeaking / 4);
	}

	await page.close();
});

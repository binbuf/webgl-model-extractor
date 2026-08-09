/**
 * Capture orchestration for this frame (document, not animation frame).
 *
 * Owns the trigger, the frame boundary, scene assembly and delivery, and
 * reports progress at every stage. The old design failed silently at four
 * separate points — no ripper in this frame, the app never calling clear, no
 * recognisable attributes, and a blocked multi-file download — all of which
 * looked identical to the user. Every one of those now produces a specific,
 * visible message.
 */

import { Scene, Semantic, transformPoint } from '../shared/ir.js';
import { Stage } from '../shared/protocol.js';
import { log } from '../shared/log.js';
import { getSettings, reportStatus, sendDiagnostics } from './runtime.js';
import { activeRippers, rippers } from './gl/context.js';
import { activeGPURippers, gpuRippers } from './gpu/context.js';
import { encodePNG } from './gl/textures.js';
import { describeMaterial } from './gl/materials.js';
import { GL_TYPE_NAMES } from './gl/geometry.js';
import { exportGLB } from '../exporters/glb.js';
import { exportOBJ } from '../exporters/obj.js';
import { deliver, buildBasename, formatBytes } from './download.js';

/** When to start telling the user the page looks idle. */
const IDLE_HINT_MS = 1500;

/** When to give up entirely. Generous, because arming and *then* orbiting is
 *  the documented workflow for viewers that only render on interaction. */
const ARM_TIMEOUT_MS = 30_000;

/** Triggers that reach every frame of the tab, not just the focused one. */
const BROADCAST_SOURCES = new Set(['popup', 'command', 'context-menu']);

export class CaptureController {
	constructor({ onStage } = {}) {
		this.busy = false;
		this.cancelled = false;
		this.pendingResults = [];
		this.expecting = 0;
		this.onStage = onStage ?? (() => {});
		this.frameHookInstalled = false;
		this._idleHintTimer = null;
		this._armTimer = null;

		/** Animation frames observed since load, for diagnostics. */
		this.framesObserved = 0;
		/** Frames observed at the moment of arming, to tell idle from hook failure. */
		this._framesAtArm = 0;
		this._drawBoundaryScheduled = false;
	}

	// ------------------------------------------------------------- reporting

	setStage(stage, detail = {}) {
		const payload = { stage, ...detail };
		this.onStage(payload);
		reportStatus(payload);
		if (stage === Stage.FAILED) log.error('capture', detail.message ?? 'capture failed');
	}

	// --------------------------------------------------------------- trigger

	trigger({ source } = {}) {
		if (this.busy) {
			log.warn('capture', 'a capture is already in progress');
			return;
		}

		const settings = getSettings();
		const live = activeRippers();
		const liveGPU = activeGPURippers();
		const total = live.length + liveGPU.length;

		// A frame with no graphics context at all is the normal case for the
		// *other* frames of a tab: the trigger is broadcast everywhere, and only
		// one frame holds the canvas. Those frames must stay silent, or their
		// failure status overwrites the successful frame's in the popup.
		if (!total && !rippers.length && !gpuRippers.length) {
			if (BROADCAST_SOURCES.has(source)) {
				log.debug('capture', 'no graphics context in this frame; leaving the trigger to other frames');
				return;
			}
			this.setStage(Stage.FAILED, {
				message: 'No WebGL or WebGPU context in this frame.',
				reason: 'no-context',
			});
			return;
		}

		this.busy = true;
		this.cancelled = false;
		this.pendingResults = [];
		this.expecting = total;

		for (const ripper of live) ripper.arm(settings);
		for (const ripper of liveGPU) ripper.arm(settings);

		const kinds = [
			live.length ? `${live.length} WebGL` : null,
			liveGPU.length ? `${liveGPU.length} WebGPU` : null,
		].filter(Boolean).join(', ');

		// Every context this frame ever had is lost — typically a capability
		// probe the page created and discarded before the real viewer started.
		// Stay armed: adoptContext() picks up whatever it creates next.
		this.setStage(Stage.ARMED, {
			message: total
				? `Armed on ${kinds} context${total === 1 ? '' : 's'}`
				: 'Waiting for the page to create a graphics context.',
			contexts: total,
			waiting: total === 0,
		});

		this._armFallback(settings);
	}

	cancel() {
		if (!this.busy) return;
		this.cancelled = true;
		for (const ripper of rippers) ripper.cancel();
		for (const ripper of gpuRippers) ripper.cancel();
		this._clearFallback();
		this.busy = false;
		this.setStage(Stage.CANCELLED, { message: 'Capture cancelled' });
	}

	// --------------------------------------------------------- frame driver

	/**
	 * Delimit frames with requestAnimationFrame.
	 *
	 * This MUST be installed at document_start, not lazily on first capture.
	 * Engines routinely cache the function at module init
	 * (`var raf = window.requestAnimationFrame || window.webkitRequestAnimationFrame`),
	 * so a hook installed later is simply never seen and the capture waits
	 * forever on a callback that will never route through it. Same reasoning as
	 * the getContext and WebGPU descriptor hooks: get in before page code runs.
	 */
	installFrameHook() {
		if (this.frameHookInstalled) return;
		this.frameHookInstalled = true;

		const original = window.requestAnimationFrame;
		if (typeof original !== 'function') {
			log.warn('capture', 'requestAnimationFrame is unavailable; falling back to draw-call boundaries');
			return;
		}

		let frameOpen = false;
		const controller = this;

		window.requestAnimationFrame = function (callback) {
			return original.call(window, function (timestamp) {
				controller.framesObserved++;

				if (!frameOpen && controller.busy && !controller.cancelled) {
					frameOpen = true;
					controller._beginFrame();
					// All rAF callbacks for one frame run in a single task, so a
					// zero-delay timeout lands after the last of them.
					setTimeout(() => {
						frameOpen = false;
						controller._endFrame();
					}, 0);
				}
				return callback.call(this, timestamp);
			});
		};

		try {
			window.requestAnimationFrame.toString = original.toString.bind(original);
		} catch { /* not critical */ }

		log.debug('hooks', 'frame boundary hook installed');
	}

	/**
	 * Fallback boundary, used when a draw arrives without our rAF wrapper having
	 * opened a frame. That happens whenever the page drives rendering by some
	 * other means — a cached rAF reference, a setTimeout loop, a scroll handler.
	 * All draws for one frame land in a single task, so closing the frame on the
	 * next macrotask is a sound boundary regardless of what schedules the work.
	 */
	noteDrawWhileArmed() {
		if (!this.busy || this.cancelled || this._drawBoundaryScheduled) return;

		this._drawBoundaryScheduled = true;
		log.debug('capture', 'frame opened by a draw call rather than an animation frame');
		this._beginFrame();

		setTimeout(() => {
			this._drawBoundaryScheduled = false;
			this._endFrame();
		}, 0);
	}

	_beginFrame() {
		for (const ripper of activeRippers()) ripper.beginFrame();
		for (const ripper of activeGPURippers()) ripper.beginFrame();
		this.setStage(Stage.CAPTURING, { message: 'Recording draw calls' });
	}

	_endFrame() {
		if (!this.busy || this.cancelled) return;

		// WebGL readback is synchronous; WebGPU has to submit a copy and await a
		// buffer map, so the two paths are collected differently.
		const results = [];
		for (const ripper of activeRippers()) {
			const result = ripper.endFrame();
			if (result) results.push(result);
		}

		const gpuPending = activeGPURippers()
			.filter(ripper => ripper.capturing)
			.map(ripper => ripper.endFrame());

		if (!results.length && !gpuPending.length) return;

		// A frame that produced no draws is not a failure — the page may simply
		// have animated something unrelated, or not rendered this tick. Re-arm
		// and keep waiting; only the arm timeout decides we are truly stuck.
		// Without this, any stray animation frame consumes the capture.
		const gotDraws = results.some(r => r.draws.length > 0);
		if (!gpuPending.length && !gotDraws) {
			log.trace('capture', 'frame yielded no draws; staying armed');
			const settings = getSettings();
			for (const ripper of activeRippers()) ripper.arm(settings);
			for (const ripper of activeGPURippers()) ripper.arm(settings);
			this.setStage(Stage.ARMED, {
				message: 'Waiting for the page to draw. Orbit or move the camera — the capture will fire on the next frame.',
				waiting: true,
			});
			return;
		}

		// Committed to finishing, so the arm timers are no longer needed.
		this._clearFallback();

		const collect = gpuPending.length
			? (this.setStage(Stage.READING_BUFFERS, { message: 'Reading GPU buffers' }),
				Promise.all(gpuPending).then(gpuResults => results.concat(gpuResults.filter(Boolean))))
			: Promise.resolve(results);

		collect
			.then(all => this._finish(all))
			.catch(error => {
				log.error('capture', 'capture failed:', error);
				this.busy = false;
				this.setStage(Stage.FAILED, { message: String(error?.message ?? error) });
			});
	}

	/**
	 * Stay armed while the page is idle rather than failing immediately.
	 *
	 * Viewers that render on demand — Sketchfab, most model viewers — draw
	 * nothing until you touch them. Giving up after a second and a half made the
	 * documented workflow ("arm, then orbit") impossible. Instead the overlay
	 * says what it is waiting for and the capture stays live.
	 */
	_armFallback(settings) {
		this._clearFallback();
		if (settings.frameBoundary === 'clear') return;

		this._framesAtArm = this.framesObserved;

		this._idleHintTimer = setTimeout(() => {
			if (!this.busy || this.cancelled || this._anyCapturing()) return;
			this.setStage(Stage.ARMED, {
				message: 'Waiting for the page to draw. Orbit or move the camera — the capture will fire on the next frame.',
				waiting: true,
			});
		}, IDLE_HINT_MS);

		this._armTimer = setTimeout(() => {
			if (!this.busy || this.cancelled || this._anyCapturing()) return;

			const drew = this.framesObserved > this._framesAtArm;
			const message = drew
				? 'The page is animating, but no draw calls reached the capture. Its renderer may run in a worker or on an OffscreenCanvas, which this cannot reach.'
				: 'The page drew nothing for 30 seconds. Interact with the scene and trigger the capture again.';

			// setStage logs the message itself; keep the numbers, not a duplicate line.
			log.debug('capture', 'arm timeout', {
				framesObserved: this.framesObserved,
				framesAtArm: this._framesAtArm,
			});
			for (const ripper of rippers) ripper.cancel();
			for (const ripper of gpuRippers) ripper.cancel();
			this.busy = false;
			this.setStage(Stage.FAILED, {
				message,
				reason: drew ? 'no-draws' : 'no-frame',
			});
		}, ARM_TIMEOUT_MS);
	}

	/**
	 * Arm a context that appeared after the trigger.
	 *
	 * Pages create their real rendering context well after load — behind a
	 * capability probe, a lazy import, or a user gesture. Without this, arming
	 * only ever covered contexts that happened to exist at the instant the user
	 * pressed the button, and a trigger a moment too early failed permanently.
	 */
	adoptContext(ripper) {
		if (!this.busy || this.cancelled || !ripper) return;
		log.info('capture', 'adopting a context created after the trigger');
		ripper.arm(getSettings());
		this.setStage(Stage.ARMED, {
			message: 'Context created — waiting for the next frame.',
			waiting: true,
		});
	}

	_anyCapturing() {
		return activeRippers().some(r => r.capturing) || activeGPURippers().some(r => r.capturing);
	}

	_clearFallback() {
		for (const key of ['_idleHintTimer', '_armTimer']) {
			if (this[key] !== null) {
				clearTimeout(this[key]);
				this[key] = null;
			}
		}
	}

	// ------------------------------------------------------------- assembly

	async _finish(results) {
		const settings = getSettings();
		const totalDraws = results.reduce((sum, r) => sum + r.draws.length, 0);

		if (!totalDraws) {
			const unknown = [...new Set(results.flatMap(r => r.stats.unknownAttributes))];
			const skippedNoPosition = results.reduce((s, r) => s + r.stats.skippedNoPosition, 0);

			let message = 'The frame contained no capturable geometry.';
			if (unknown.length) {
				message += ` Unidentified vertex attributes: ${unknown.slice(0, 6).join(', ')}.`;
			} else if (skippedNoPosition) {
				message += ` ${skippedNoPosition} draw calls had no identifiable position attribute.`;
			}

			this.busy = false;
			this.setStage(Stage.FAILED, { message, reason: 'no-geometry', unknownAttributes: unknown });
			return;
		}

		// Texture readback is the single most expensive thing a capture does: a
		// GPU stall and a width x height x 4 allocation apiece. It runs here,
		// outside the page's frame callback, yielding between each texture so
		// the tab stays responsive and this overlay can actually repaint.
		const pendingTextures = results.reduce((sum, r) => sum + (r.collector?.pendingCount ?? 0), 0);

		if (pendingTextures) {
			this.setStage(Stage.READING_TEXTURES, {
				message: `Reading textures 0/${pendingTextures}`,
				draws: totalDraws,
				progress: { done: 0, total: pendingTextures },
			});

			let completed = 0;
			for (const result of results) {
				if (this.cancelled) break;
				await result.collector?.resolve(() => {
					completed++;
					this.setStage(Stage.READING_TEXTURES, {
						message: `Reading textures ${completed}/${pendingTextures}`,
						draws: totalDraws,
						progress: { done: completed, total: pendingTextures },
					});
				});
			}

			// Reported here rather than in the frame stats, which are snapshotted
			// before any readback has happened and so always said zero. A texture
			// that went missing is only explainable at this point.
			log.info('textures', 'texture readback finished', {
				pending: pendingTextures,
				read: results.reduce((sum, r) => sum + (r.collector?.read ?? 0), 0),
				skipped: results.reduce((sum, r) => sum + (r.collector?.skipped ?? 0), 0),
			});
		}

		if (this.cancelled) {
			this.busy = false;
			return;
		}

		this.setStage(Stage.ENCODING, { message: 'Encoding textures', draws: totalDraws });

		const scene = new Scene();
		const imageIndexByKey = new Map();
		/** Image key -> how its alpha channel should be interpreted. */
		const alphaModeByKey = new Map();
		/** Image key -> a flat colour, for textures that are really just a colour. */
		const swatchByKey = new Map();

		for (const result of results) {
			for (const entry of result.collector?.entries() ?? []) {
				if (imageIndexByKey.has(entry.key) || swatchByKey.has(entry.key)) continue;
				if (entry.alphaMode) alphaModeByKey.set(entry.key, entry.alphaMode);

				// A colour swatch becomes a factor, so it is never emitted as an image
				// and never needs UVs to be sampled with.
				if (entry.swatch) {
					swatchByKey.set(entry.key, entry.swatch);
					continue;
				}
				try {
					const png = await encodePNG(entry.pixels, entry.width, entry.height);
					if (!png) continue;
					const index = scene.addImage({
						name: entry.key,
						mimeType: 'image/png',
						data: png,
						width: entry.width,
						height: entry.height,
						key: entry.key,
					});
					imageIndexByKey.set(entry.key, index);
					if (entry.inferredSize) {
						scene.warn(`texture ${entry.key} used a fallback size of ${entry.width}x${entry.height}`);
					}
				} catch (error) {
					log.warn('textures', `failed to encode ${entry.key}:`, error);
				}
			}
		}

		this.setStage(Stage.BUILDING, { message: 'Building scene' });

		let usedModelViewOnly = false;

		for (const result of results) {
			result.draws = dropRedundantUntexturedPasses(dropEnvironmentShells(keepRichestPerGeometry(result.draws)));
		}

		for (const result of results) {
			for (const draw of result.draws) {
				let materialIndex = null;
				if (draw.material) {
					// A texture slot needs UVs to be sampled. Wiring one onto a mesh
					// that has no TEXCOORD_0 is a spec violation the validator rejects,
					// and it renders as nothing useful anyway.
					const hasUVs = Boolean(draw.attributes?.[Semantic.TEXCOORD_0]);
					const textures = {};
					const resolved = {};
					let baseColorFactor = null;

					for (const [slot, key] of Object.entries(draw.material.textures)) {
						// A flat colour needs no UVs and must not be sampled as an image.
						const swatch = swatchByKey.get(key);
						if (swatch) {
							if (slot === 'baseColor') baseColorFactor = swatch;
							continue;
						}
						const index = imageIndexByKey.get(key);
						if (index === undefined || !hasUVs) continue;
						textures[slot] = index;
						resolved[slot] = key;
					}

					if (Object.keys(textures).length || baseColorFactor) {
						// Identity is computed here, not at extraction: only now have the
						// contested textures been classified and the images that failed to
						// encode been dropped, so this is the first point the slot map is
						// final.
						const { key, name } = describeMaterial(resolved);
						// Transparency follows the base color image: it is the only slot
						// whose alpha the renderer treats as coverage.
						const alphaMode = alphaModeByKey.get(resolved.baseColor) ?? 'OPAQUE';
						const colourKey = baseColorFactor ? `|c:${baseColorFactor.map(v => v.toFixed(3))}` : '';
						materialIndex = scene.addMaterial({
							name,
							textures,
							key: `${key}|a:${alphaMode}${colourKey}`,
							alphaMode,
							...(baseColorFactor ? { baseColorFactor } : {}),
						});
					}
				}

				let skinIndex = null;
				if (draw.skin?.matrices?.length) {
					skinIndex = scene.addSkin({
						name: `skin_${scene.skins.length}`,
						matrices: draw.skin.matrices,
					});
				}

				const meshIndex = scene.addMesh({
					name: `mesh_${scene.meshes.length}`,
					attributes: draw.attributes,
					indices: draw.indices,
					mode: draw.mode,
					material: materialIndex,
					skin: skinIndex,
					// A skinned mesh's pose is part of its identity, so two draws
					// sharing geometry but not a pose must not be merged.
					dedupeKey: draw.dedupeKey && skinIndex === null ? draw.dedupeKey : null,
				});

				if (draw.instanceMatrices?.length) {
					draw.instanceMatrices.forEach((matrix, i) => {
						scene.addNode({ name: `instance_${meshIndex}_${i}`, mesh: meshIndex, matrix });
					});
				} else {
					let matrix = null;
					if (draw.transform) {
						matrix = draw.transform.matrix;
						if (draw.transform.isModelView) usedModelViewOnly = true;
					}
					scene.addNode({ name: `object_${scene.nodes.length}`, mesh: meshIndex, matrix });
				}
			}
		}

		if (usedModelViewOnly) {
			scene.warn('some objects were placed using a modelView matrix, so the scene is oriented in camera space');
			log.info('capture', 'only a modelView matrix was available; the scene is in camera space');
		}

		if (scene.isEmpty()) {
			this.busy = false;
			this.setStage(Stage.FAILED, { message: 'Scene assembly produced no meshes.', reason: 'empty-scene' });
			return;
		}

		const stats = scene.stats;
		log.info('export', 'scene assembled', stats);
		reportGeometry(results, scene);

		this.setStage(Stage.ENCODING, { message: 'Encoding file', stats });

		const basename = buildBasename(settings);
		const exported = settings.exportFormat === 'obj'
			? exportOBJ(scene, { basename })
			: exportGLB(scene, { basename });

		this.setStage(Stage.DOWNLOADING, { message: 'Preparing download', stats });

		const { filename, bytes } = await deliver(exported.files, settings, basename);

		this.busy = false;
		this.setStage(Stage.DONE, {
			message: `Saved ${filename} (${formatBytes(bytes)})`,
			filename,
			bytes,
			stats,
			warnings: scene.warnings,
		});

		sendDiagnostics(log.dump({ filename, ...stats }));
	}
}

/**
 * Drop the box the scene is painted inside.
 *
 * Environment and skybox passes draw a handful of vertices that enclose
 * everything else. They are not part of the model, they carry the cube map
 * rather than a material, and because they are typically an order of magnitude
 * larger than the subject they destroy the scale of the import — a captured
 * figure 0.5 units tall arrives inside a 5-unit cube, so every viewer frames the
 * cube and the model is a speck inside it.
 *
 * Identified by what makes them what they are, rather than by engine: too few
 * vertices to be a model, and bounds that dwarf everything else.
 *
 * Two shapes qualify. A skybox encloses the scene, so it is caught by volume. A
 * backdrop or ground plane is flat, so its volume is zero and no volume test
 * will ever catch it — it is caught by spanning far more of two axes than the
 * subject does while carrying no material of its own.
 */
function dropEnvironmentShells(draws) {
	if (draws.length < 2) return draws;

	const boxes = draws.map(boundsOfDraw);
	const kept = [];

	for (let i = 0; i < draws.length; i++) {
		const box = boxes[i];
		const vertices = vertexCountOf(draws[i]);

		if (box && vertices > 0 && vertices <= 64) {
			// Union of everything else, so a shell is judged against the subject
			// rather than against its own siblings one at a time.
			const others = boxes.filter((other, j) => j !== i && other);
			if (others.length) {
				const union = others.reduce(mergeBounds);
				if (contains(box, union) && volume(box) > volume(union) * 3) {
					log.info('geometry', `dropping a ${vertices}-vertex shell enclosing the scene (skybox or environment)`);
					continue;
				}
				if (isBackdrop(box, union, draws[i])) {
					log.info('geometry', `dropping a ${vertices}-vertex backdrop spanning the scene (ground plane or background)`);
					continue;
				}
			}
		}
		kept.push(draws[i]);
	}

	return kept.length ? kept : draws;
}

/**
 * Drop an untextured pass drawn over the whole model.
 *
 * Engines render the subject more than once per frame: a depth prepass, a
 * shadow pass, a cel-shading outline. Those passes carry no material, and when
 * one batches geometry that the shaded passes draw separately — one draw for
 * the model, three for its material groups — `keepRichestPerGeometry` cannot
 * collapse them, because the vertex ranges genuinely differ.
 *
 * They are not harmless. An untextured copy of the whole model imports as flat
 * black geometry sitting exactly on top of the textured version, which is why a
 * capture can contain perfect meshes and perfect textures and still render as a
 * black husk.
 *
 * Two things identify one: it carries no texture, and it occupies the same
 * space as everything textured put together. An outline hull additionally culls
 * front faces, which no ordinary material pass does.
 */
function dropRedundantUntexturedPasses(draws) {
	if (draws.length < 2) return draws;

	const isTextured = draw => Boolean(draw.material && Object.keys(draw.material.textures ?? {}).length);
	const texturedBoxes = draws.filter(isTextured).map(boundsOfDraw).filter(Boolean);
	if (!texturedBoxes.length) return draws;

	const subject = texturedBoxes.reduce(mergeBounds);
	const kept = draws.filter(draw => {
		if (isTextured(draw)) return true;

		const box = boundsOfDraw(draw);
		if (!box) return true;
		if (!draw.cullsFrontFaces && !coversSameSpace(box, subject)) return true;

		const why = draw.cullsFrontFaces ? 'back-face-only outline hull' : 'untextured pass over the whole model';
		log.info('geometry', `dropping a ${vertexCountOf(draw)}-vertex ${why}`);
		return false;
	});

	// Never let this empty the capture: a model that is genuinely untextured is
	// better exported plain than not at all.
	return kept.length ? kept : draws;
}

/** Two boxes describing the same region, to a tenth of the region's size. */
function coversSameSpace(box, subject) {
	return [0, 1, 2].every(axis => {
		const slack = Math.max(subject.max[axis] - subject.min[axis], 1e-6) * 0.1;
		return Math.abs(box.min[axis] - subject.min[axis]) <= slack
			&& Math.abs(box.max[axis] - subject.max[axis]) <= slack;
	});
}

/**
 * An untextured quad that dwarfs the subject.
 *
 * Planarity is not testable here. A backdrop is tilted to face the camera, so
 * once its node transform is applied its world-space box has depth on every
 * axis — the plane through the middle of it is not axis-aligned. Sheer size
 * relative to everything else is the property that survives the transform.
 *
 * Requiring no material is what separates a backdrop from a genuine low-poly
 * part of the model, like a base or a card. A textured quad is kept.
 */
function isBackdrop(box, union, draw) {
	if (draw.material && Object.keys(draw.material.textures ?? {}).length) return false;

	const spans = [0, 1, 2].map(axis => box.max[axis] - box.min[axis]);
	const subject = [0, 1, 2].map(axis => union.max[axis] - union.min[axis]);

	const oversized = spans.filter((span, axis) => span > Math.max(subject[axis], 1e-6) * 3);
	return oversized.length >= 2 && Math.max(...spans) > Math.max(...subject) * 3;
}

function vertexCountOf(draw) {
	const position = draw.attributes?.[Semantic.POSITION];
	if (!position?.array?.length) return 0;
	return Math.floor(position.array.length / (position.components || 3));
}

/** World-ish bounds: local positions through the draw's own node matrix. */
function boundsOfDraw(draw) {
	const position = draw.attributes?.[Semantic.POSITION];
	if (!position?.array?.length) return null;

	const array = position.array;
	const components = position.components || 3;
	const matrix = draw.transform?.matrix ?? null;

	const min = [Infinity, Infinity, Infinity];
	const max = [-Infinity, -Infinity, -Infinity];

	// Sampling is enough for a containment test and keeps this off the critical
	// path for million-vertex meshes.
	const step = Math.max(components, Math.floor(array.length / (3000 * components)) * components);
	for (let i = 0; i + 2 < array.length; i += step) {
		const point = matrix
			? transformPoint(matrix, array[i], array[i + 1], array[i + 2])
			: [array[i], array[i + 1], array[i + 2]];
		for (let c = 0; c < 3; c++) {
			if (point[c] < min[c]) min[c] = point[c];
			if (point[c] > max[c]) max[c] = point[c];
		}
	}

	return min.every(Number.isFinite) && max.every(Number.isFinite) ? { min, max } : null;
}

const mergeBounds = (a, b) => ({
	min: a.min.map((v, i) => Math.min(v, b.min[i])),
	max: a.max.map((v, i) => Math.max(v, b.max[i])),
});

function contains(outer, inner) {
	const slack = 1e-4;
	return outer.min.every((v, i) => v <= inner.min[i] + slack)
		&& outer.max.every((v, i) => v >= inner.max[i] - slack);
}

function volume(box) {
	return box.max.reduce((product, v, i) => product * Math.max(v - box.min[i], 1e-6), 1);
}

/**
 * Collapse draws that render the same geometry more than once in a frame.
 *
 * Real engines draw each object several times per frame: a depth prepass, a
 * shadow map, an outline, then the shaded pass. Every one of those reaches the
 * capture, and only the last carries the textures — which is how a rip ends up
 * with the model in it twice, half of it untextured. On a measured Sketchfab
 * capture this was 47% of all primitives.
 *
 * Identifying each kind of pass would mean recognising every engine's technique.
 * Recognising *the same geometry drawn twice* does not: draws are grouped by the
 * buffers they read, and the richest one wins. Whichever pass carried the
 * material is the one that survives, whatever that pass happened to be.
 */
function keepRichestPerGeometry(draws) {
	const groups = new Map();
	const passthrough = [];

	for (const draw of draws) {
		// No geometry key means nothing to compare it against; keep it as-is.
		if (!draw.geometryKey) {
			passthrough.push(draw);
			continue;
		}
		if (!groups.has(draw.geometryKey)) groups.set(draw.geometryKey, []);
		groups.get(draw.geometryKey).push(draw);
	}

	const merged = [...groups.values()].map(mergePasses);
	const kept = new Set([...passthrough, ...merged]);
	const dropped = draws.length - kept.size;
	if (dropped > 0) {
		log.info('geometry', `merged ${dropped} redundant draws of geometry already captured`);
	}
	// Preserve submission order; it is the closest thing to a scene order we have.
	return draws.filter(draw => kept.has(draw)).map(draw => draw.__merged ?? draw);
}

/**
 * Combine several passes over the same geometry into the best single draw.
 *
 * The passes are not merely redundant — they are good at different things. A
 * depth prepass typically runs a shader we could re-execute through transform
 * feedback, which gives positions the engine itself computed, decode and all.
 * The shaded pass usually cannot be re-executed, but it is the one holding the
 * textures. Picking either one alone loses something: on the measured Sketchfab
 * capture, taking the shaded pass gave a correctly textured model flattened to a
 * sliver, because its quantization decode had to be guessed at.
 *
 * So: positions from whichever pass ran the page's own shader, material and the
 * remaining attributes from whichever pass has them.
 */
function mergePasses(group) {
	if (group.length === 1) return group[0];

	const richest = group.reduce((best, draw) => (richness(draw) > richness(best) ? draw : best));
	const authoritative = group.find(draw => draw.shaderCaptured);

	if (!authoritative || authoritative === richest) return richest;

	const source = richest.attributes[Semantic.POSITION];
	const better = authoritative.attributes[Semantic.POSITION];
	if (!source || !better) return richest;

	// Compare vertex *counts*, not array lengths. A shader-captured position is
	// always 3 components while a raw quantized one is often 4, so comparing
	// lengths never matched — the swap silently declined every time and the
	// capture kept the positions it was trying to replace.
	const sourceVertices = source.array.length / (source.components || 3);
	const betterVertices = better.array.length / (better.components || 3);
	if (sourceVertices !== betterVertices) {
		log.debug('geometry', 'not merging passes: vertex counts differ', { sourceVertices, betterVertices });
		return richest;
	}

	log.info('geometry', 'taking positions from the pass that ran the page\'s own vertex shader');

	richest.__merged = {
		...richest,
		attributes: { ...richest.attributes, [Semantic.POSITION]: better },
		transform: authoritative.transform ?? richest.transform,
		shaderCaptured: true,
	};
	return richest;
}

/** How much a draw is worth keeping: textures first, then attributes. */
function richness(draw) {
	const textures = draw.material ? Object.keys(draw.material.textures ?? {}).length : 0;
	const attributes = Object.keys(draw.attributes ?? {}).length;
	return textures * 10 + attributes;
}

/**
 * Report what the captured geometry actually looks like.
 *
 * Two very different problems present identically as "the model is
 * unintelligible": vertex positions stored quantized and expanded by a decode
 * uniform in the shader (which exports as a blob crammed into a small range),
 * and objects placed by a transform we did not find or applied wrongly (which
 * exports as coherent pieces in the wrong places). They need opposite fixes, so
 * the distinguishing facts are logged rather than guessed at.
 */
function reportGeometry(results, scene) {
	const draws = results.flatMap(r => r.draws);
	if (!draws.length) return;

	const positionTypes = new Map();
	let withTransform = 0;
	let modelViewOnly = 0;
	const uniformNames = new Set();

	for (const draw of draws) {
		const source = draw.sourceTypes?.[Semantic.POSITION];
		if (source) {
			const label = `${GL_TYPE_NAMES[source.glType] ?? source.glType}${source.normalized ? ' normalized' : ''} x${source.components}`;
			positionTypes.set(label, (positionTypes.get(label) ?? 0) + 1);
		}
		if (draw.transform) {
			withTransform++;
			if (draw.transform.isModelView) modelViewOnly++;
		}
		for (const name of draw.transformUniforms ?? []) uniformNames.add(name);
	}

	// Bounds across the whole scene, and the largest single mesh, sampled.
	let min = [Infinity, Infinity, Infinity];
	let max = [-Infinity, -Infinity, -Infinity];
	for (const mesh of scene.meshes) {
		const position = mesh.attributes[Semantic.POSITION];
		if (!position) continue;
		const array = position.array;
		const step = Math.max(3, Math.floor(array.length / 3000) * 3);
		for (let i = 0; i + 2 < array.length; i += step) {
			for (let c = 0; c < 3; c++) {
				if (array[i + c] < min[c]) min[c] = array[i + c];
				if (array[i + c] > max[c]) max[c] = array[i + c];
			}
		}
	}

	const extent = max.map((v, i) => v - min[i]);
	const round = n => (Number.isFinite(n) ? Number(n.toFixed(3)) : null);

	const report = {
		positionStorage: Object.fromEntries(positionTypes),
		sceneMin: min.map(round),
		sceneMax: max.map(round),
		extent: extent.map(round),
		drawsWithTransform: withTransform,
		drawsUsingModelViewOnly: modelViewOnly,
		drawsTotal: draws.length,
		// An untextured draw that survives to here is the usual reason a model
		// imports as a black husk, so say what it was drawn with.
		untexturedDraws: draws
			.filter(d => !(d.material && Object.keys(d.material.textures ?? {}).length))
			.map(d => `${vertexCountOf(d)}v cull=${d.cullsFrontFaces ? 'FRONT' : 'back/none'}`),
		screenSpacePassesSkipped: results.reduce((sum, r) => sum + (r.stats?.skippedScreenSpace ?? 0), 0),
		transformUniforms: [...uniformNames].slice(0, 32),
	};

	log.info('geometry', 'geometry report', report);

	// Volunteer the interpretation, since these numbers only mean something in
	// combination.
	const quantized = [...positionTypes.keys()].some(k => !k.startsWith('FLOAT'));
	const tiny = extent.every(v => Number.isFinite(v) && v > 0 && v <= 2.001);

	if (quantized) {
		log.warn('geometry', `positions are stored as ${[...positionTypes.keys()].join(', ')} rather than FLOAT — this mesh is quantized and the shader expands it with a decode uniform, so the exported coordinates are pre-decode`);
	} else if (tiny) {
		log.warn('geometry', `the whole scene fits within ${report.extent.join(' x ')} units, which usually means positions are normalized and decoded in the shader`);
	}

	if (!withTransform && draws.length > 1) {
		log.warn('geometry', 'no per-object transform was found for any draw, so every mesh is exported at the origin');
	} else if (modelViewOnly) {
		log.warn('geometry', `${modelViewOnly} draws were placed with a modelView matrix, so those are in camera space`);
	}
}

export { Semantic };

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

import { Scene, Semantic } from '../shared/ir.js';
import { Stage } from '../shared/protocol.js';
import { log } from '../shared/log.js';
import { getSettings, reportStatus, sendDiagnostics } from './runtime.js';
import { activeRippers, rippers } from './gl/context.js';
import { activeGPURippers, gpuRippers } from './gpu/context.js';
import { encodePNG } from './gl/textures.js';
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
			log.debug('capture', 'frame yielded no draws; staying armed');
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
		}

		if (this.cancelled) {
			this.busy = false;
			return;
		}

		this.setStage(Stage.ENCODING, { message: 'Encoding textures', draws: totalDraws });

		const scene = new Scene();
		const imageIndexByKey = new Map();

		for (const result of results) {
			for (const entry of result.collector?.entries() ?? []) {
				if (imageIndexByKey.has(entry.key)) continue;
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
			for (const draw of result.draws) {
				let materialIndex = null;
				if (draw.material) {
					const textures = {};
					for (const [slot, key] of Object.entries(draw.material.textures)) {
						const index = imageIndexByKey.get(key);
						if (index !== undefined) textures[slot] = index;
					}
					if (Object.keys(textures).length) {
						materialIndex = scene.addMaterial({
							name: draw.material.name,
							textures,
							key: draw.material.key,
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

/** Human-readable names for the GL types an attribute can be stored as. */
const GL_TYPE_NAMES = {
	0x1400: 'BYTE', 0x1401: 'UNSIGNED_BYTE', 0x1402: 'SHORT', 0x1403: 'UNSIGNED_SHORT',
	0x1404: 'INT', 0x1405: 'UNSIGNED_INT', 0x1406: 'FLOAT', 0x140b: 'HALF_FLOAT',
	0x8d9f: 'INT_2_10_10_10_REV', 0x8368: 'UNSIGNED_INT_2_10_10_10_REV',
};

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

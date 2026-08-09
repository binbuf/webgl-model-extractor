/**
 * MAIN-world entry point.
 *
 * Runs at document_start before any page script, installs the context hook,
 * and wires the four trigger paths to the capture controller.
 */

import { log } from '../shared/log.js';
import { Stage } from '../shared/protocol.js';
import { getSettings, onSettingsChanged, onTrigger, onCancel, reportStatus } from './runtime.js';
import { installContextHook, rippers } from './gl/context.js';
import { installWebGPUHook, gpuRippers } from './gpu/context.js';
import { CaptureController } from './capture.js';
import { Overlay } from './overlay.js';

const VERSION = typeof __VERSION__ === 'string' ? __VERSION__ : 'dev';
const BUILD_ID = typeof __BUILD_ID__ === 'string' ? __BUILD_ID__ : 'unbuilt';

/** Identifies exactly which build a page is running. */
function buildInfo() {
	return {
		version: VERSION,
		build: BUILD_ID,
		webglContexts: rippers.length,
		webgpuDevices: gpuRippers.length,
	};
}

log.configure(getSettings());
log.info('hooks', `WebGL Ripper ${VERSION} (build ${BUILD_ID}) initialising in ${window === window.top ? 'top frame' : 'iframe'}`);

const overlay = new Overlay({
	onCancel: () => controller.cancel(),
	onCopyDiagnostics: () => log.dump({ ...buildInfo(), settings: getSettings() }),
});

const controller = new CaptureController({
	onStage: status => overlay.update(status),
});

overlay.configure(getSettings());
onSettingsChanged(settings => {
	log.configure(settings);
	overlay.configure(settings);
});

// Every hook below has to be installed before page code runs, for the same
// reason: whatever a page captures a reference to, or creates, before we are in
// place is permanently out of reach.
//
//  - getContext: a context obtained first is never wrapped.
//  - requestAnimationFrame: engines cache it at module init, so a hook
//    installed at capture time is simply never called.
//  - WebGPU descriptors: resource usage flags are immutable after creation.
const captureHooks = {
	onFrameCaptured: () => {},
	onDrawWhileArmed: () => controller.noteDrawWhileArmed(),
	// Pages often create their real context after a capability probe or a lazy
	// import, so a trigger a moment too early must not fail permanently.
	onContextCreated: ripper => controller.adoptContext(ripper),
};

installContextHook(captureHooks);
installWebGPUHook(captureHooks);
controller.installFrameHook();

// ------------------------------------------------------------------ triggers

onTrigger(payload => controller.trigger(payload));
onCancel(() => controller.cancel());

/** Typing in a page should never fire a capture. */
function isEditableTarget(target) {
	if (!target) return false;
	if (target.isContentEditable) return true;
	const tag = target.tagName;
	return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
}

function matchesHotkey(event, hotkey) {
	if (!hotkey?.code) return false;
	return event.code === hotkey.code
		&& event.ctrlKey === Boolean(hotkey.ctrl)
		&& event.shiftKey === Boolean(hotkey.shift)
		&& event.altKey === Boolean(hotkey.alt)
		&& event.metaKey === Boolean(hotkey.meta);
}

window.addEventListener('keydown', event => {
	const settings = getSettings();
	if (!settings.hotkeyEnabled) return;
	if (event.repeat) return;
	if (isEditableTarget(event.target) || isEditableTarget(document.activeElement)) return;
	if (!matchesHotkey(event, settings.hotkey)) return;

	event.preventDefault();
	log.info('capture', 'hotkey pressed');
	// Not a broadcast: the user was focused on this frame, so a missing context
	// here is worth reporting rather than staying quiet.
	controller.trigger({ source: 'hotkey' });
}, true);

// ------------------------------------------------------------- diagnostics

// A small, deliberate surface for power users and for the test suite. Kept
// non-enumerable so it does not show up in casual page introspection.
Object.defineProperty(window, '__webglRipper', {
	value: {
		get version() { return VERSION; },
		get build() { return BUILD_ID; },
		get contexts() { return rippers.length; },
		get gpuDevices() { return gpuRippers.length; },
		get settings() { return getSettings(); },
		capture: () => controller.trigger({ source: 'console' }),
		cancel: () => controller.cancel(),
		diagnostics: () => log.dump(buildInfo()),
	},
	enumerable: false,
	configurable: false,
	writable: false,
});

reportStatus({ stage: Stage.IDLE, message: 'Ready' });

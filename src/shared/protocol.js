/**
 * Message contract between the three execution contexts.
 *
 *   MAIN world  <-- window.postMessage -->  ISOLATED bridge  <-- runtime -->  worker
 *
 * The MAIN world has no chrome.* access, so every privileged operation is
 * relayed through the bridge. The bridge deliberately exposes a *fixed*
 * verb list rather than a generic passthrough: page scripts share the MAIN
 * world and can forge these messages, so the relay must never become an
 * arbitrary extension-API gateway.
 */

export const CHANNEL = 'webgl-ripper';

/** MAIN world -> bridge */
export const FromMain = {
	READY: 'main:ready',
	REQUEST_SETTINGS: 'main:request-settings',
	DOWNLOAD: 'main:download',
	STATUS: 'main:status',
	DIAGNOSTICS: 'main:diagnostics',
};

/** bridge -> MAIN world */
export const ToMain = {
	SETTINGS: 'bridge:settings',
	TRIGGER_CAPTURE: 'bridge:trigger-capture',
	CANCEL_CAPTURE: 'bridge:cancel-capture',
	REQUEST_STATUS: 'bridge:request-status',
};

/** bridge <-> worker */
export const Runtime = {
	TRIGGER_CAPTURE: 'worker:trigger-capture',
	CANCEL_CAPTURE: 'worker:cancel-capture',
	STATUS_UPDATE: 'bridge:status-update',
	QUERY_STATUS: 'worker:query-status',
};

/** Capture lifecycle stages, in order. Drives the overlay and the popup. */
export const Stage = {
	IDLE: 'idle',
	ARMED: 'armed',
	CAPTURING: 'capturing',
	READING_BUFFERS: 'reading-buffers',
	READING_TEXTURES: 'reading-textures',
	BUILDING: 'building',
	ENCODING: 'encoding',
	DOWNLOADING: 'downloading',
	DONE: 'done',
	FAILED: 'failed',
	CANCELLED: 'cancelled',
};

export const STAGE_LABEL = {
	[Stage.IDLE]: 'Idle',
	[Stage.ARMED]: 'Armed — waiting for next frame',
	[Stage.CAPTURING]: 'Capturing draw calls',
	[Stage.READING_BUFFERS]: 'Reading vertex buffers',
	[Stage.READING_TEXTURES]: 'Reading textures',
	[Stage.BUILDING]: 'Building scene',
	[Stage.ENCODING]: 'Encoding file',
	[Stage.DOWNLOADING]: 'Downloading',
	[Stage.DONE]: 'Complete',
	[Stage.FAILED]: 'Failed',
	[Stage.CANCELLED]: 'Cancelled',
};

export function isTerminalStage(stage) {
	return stage === Stage.DONE || stage === Stage.FAILED || stage === Stage.CANCELLED;
}

/** Post a message to the other side of the window boundary. */
export function postToWindow(type, payload) {
	window.postMessage({ channel: CHANNEL, type, payload }, window.location.origin || '*');
}

/** Narrow an incoming window message to ours, returning null otherwise. */
export function readWindowMessage(event, expectedTypes) {
	if (event.source !== window) return null;
	const data = event.data;
	if (!data || data.channel !== CHANNEL || typeof data.type !== 'string') return null;
	if (expectedTypes && !expectedTypes.includes(data.type)) return null;
	return data;
}

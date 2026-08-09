/**
 * ISOLATED-world content script.
 *
 * The capture core runs in the MAIN world so its patch of
 * HTMLCanvasElement.prototype.getContext is visible to page scripts — but the
 * MAIN world has no chrome.* access. This bridge is the only path between the
 * two, and it exposes a fixed verb list rather than a generic passthrough:
 * page scripts share the MAIN world and can forge these messages, so the relay
 * must never become an arbitrary extension-API gateway.
 */

import { CHANNEL, FromMain, ToMain, Runtime, readWindowMessage } from '../shared/protocol.js';
import { loadSettings } from '../shared/settings.js';

const api = globalThis.chrome ?? globalThis.browser;

/** Downloads the page can trigger per minute, to blunt forged DOWNLOAD messages. */
const DOWNLOAD_BUDGET = 20;
let downloadTokens = DOWNLOAD_BUDGET;
setInterval(() => { downloadTokens = DOWNLOAD_BUDGET; }, 60_000);

let lastStatus = null;

function toMain(type, payload) {
	window.postMessage({ channel: CHANNEL, type, payload }, window.location.origin || '*');
}

async function pushSettings() {
	const settings = await loadSettings(api);
	toMain(ToMain.SETTINGS, settings);
}

// ---------------------------------------------------------------- MAIN world

window.addEventListener('message', event => {
	const msg = readWindowMessage(event, Object.values(FromMain));
	if (!msg) return;

	switch (msg.type) {
		case FromMain.READY:
		case FromMain.REQUEST_SETTINGS:
			pushSettings();
			break;

		case FromMain.STATUS:
			lastStatus = msg.payload;
			// The popup may not be open; a closed port is not an error here.
			api.runtime.sendMessage({ type: Runtime.STATUS_UPDATE, payload: msg.payload })
				.catch(() => {});
			break;

		case FromMain.DOWNLOAD:
			handleDownload(msg.payload);
			break;

		case FromMain.DIAGNOSTICS:
			// Surfaced through the popup rather than written anywhere privileged.
			lastStatus = { ...(lastStatus ?? {}), diagnostics: msg.payload };
			break;
	}
});

/**
 * The MAIN world creates the blob and its object URL, because a blob URL minted
 * in the page context cannot be resolved from the service worker in MV3.
 * We only ever hand the anchor a blob: URL we were given alongside a filename
 * we sanitise here.
 */
function handleDownload({ url, filename } = {}) {
	if (typeof url !== 'string' || !url.startsWith('blob:')) return;
	if (downloadTokens <= 0) return;
	downloadTokens--;

	const safe = String(filename ?? 'rip.glb')
		.replace(/[/\\]/g, '_')
		.replace(/[^\w.\- ]/g, '')
		.slice(0, 120) || 'rip.glb';

	const a = document.createElement('a');
	a.href = url;
	a.download = safe;
	a.style.display = 'none';
	document.documentElement.appendChild(a);
	a.click();
	a.remove();
}

// -------------------------------------------------------------- worker side

api.runtime.onMessage.addListener((message, _sender, sendResponse) => {
	switch (message?.type) {
		case Runtime.TRIGGER_CAPTURE:
			toMain(ToMain.TRIGGER_CAPTURE, message.payload ?? {});
			sendResponse?.({ ok: true });
			break;
		case Runtime.CANCEL_CAPTURE:
			toMain(ToMain.CANCEL_CAPTURE, {});
			sendResponse?.({ ok: true });
			break;
		case Runtime.QUERY_STATUS:
			sendResponse?.({ ok: true, status: lastStatus });
			break;
		default:
			return false;
	}
	return true;
});

api.storage.onChanged.addListener((_changes, area) => {
	if (area === 'sync') pushSettings();
});

// The MAIN world script may have initialised before this one; push immediately
// so it does not have to wait for its own READY round-trip.
pushSettings();

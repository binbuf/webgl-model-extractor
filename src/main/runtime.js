/**
 * MAIN-world side of the bridge: settings in, status out.
 *
 * Settings start at the compiled-in defaults so the capture core is fully
 * functional from the first instruction at document_start, then upgrade in
 * place when the bridge delivers the user's stored values. The previous design
 * read settings out of a hidden DOM node, which meant page scripts could both
 * read and tamper with them.
 */

import { DEFAULTS } from '../shared/settings.js';
import { log } from '../shared/log.js';
import { CHANNEL, FromMain, ToMain, Stage, readWindowMessage } from '../shared/protocol.js';

let settings = { ...DEFAULTS };
const settingsListeners = new Set();
const triggerListeners = new Set();
const cancelListeners = new Set();

let settingsResolved = false;
let resolveFirstSettings;
const firstSettings = new Promise(resolve => { resolveFirstSettings = resolve; });

export function getSettings() {
	return settings;
}

export function whenSettingsReady() {
	return settingsResolved ? Promise.resolve(settings) : firstSettings;
}

export function onSettingsChanged(fn) {
	settingsListeners.add(fn);
	return () => settingsListeners.delete(fn);
}

export function onTrigger(fn) {
	triggerListeners.add(fn);
	return () => triggerListeners.delete(fn);
}

export function onCancel(fn) {
	cancelListeners.add(fn);
	return () => cancelListeners.delete(fn);
}

function post(type, payload) {
	try {
		window.postMessage({ channel: CHANNEL, type, payload }, window.location.origin || '*');
	} catch (error) {
		log.debug('hooks', 'postMessage to bridge failed:', error);
	}
}

/** Report capture progress. Coalesced by the bridge into the popup and badge. */
export function reportStatus(status) {
	post(FromMain.STATUS, {
		stage: Stage.IDLE,
		...status,
		href: location.href,
		frame: window === window.top ? 'top' : 'iframe',
	});
}

export function sendDownload(url, filename) {
	post(FromMain.DOWNLOAD, { url, filename });
}

export function sendDiagnostics(text) {
	post(FromMain.DIAGNOSTICS, text);
}

window.addEventListener('message', event => {
	const msg = readWindowMessage(event, Object.values(ToMain));
	if (!msg) return;

	switch (msg.type) {
		case ToMain.SETTINGS: {
			settings = { ...DEFAULTS, ...(msg.payload ?? {}) };
			log.configure(settings);
			if (!settingsResolved) {
				settingsResolved = true;
				resolveFirstSettings(settings);
				log.info('hooks', 'settings loaded', settings);
			} else {
				log.debug('hooks', 'settings updated');
			}
			for (const fn of settingsListeners) {
				try { fn(settings); } catch (e) { log.error('hooks', 'settings listener threw:', e); }
			}
			break;
		}

		case ToMain.TRIGGER_CAPTURE:
			log.info('capture', 'capture triggered via', msg.payload?.source ?? 'unknown');
			for (const fn of triggerListeners) {
				try { fn(msg.payload ?? {}); } catch (e) { log.error('capture', 'trigger listener threw:', e); }
			}
			break;

		case ToMain.CANCEL_CAPTURE:
			for (const fn of cancelListeners) {
				try { fn(); } catch (e) { log.error('capture', 'cancel listener threw:', e); }
			}
			break;
	}
});

// Announce ourselves; the bridge also pushes settings unprompted, so this is
// only needed when the bridge initialised first.
post(FromMain.READY, { version: typeof __VERSION__ === 'string' ? __VERSION__ : 'dev' });

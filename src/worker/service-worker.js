/**
 * Background worker (service worker on Chrome, event page on Firefox).
 *
 * Owns the four trigger paths and, critically, broadcasts to *every frame* of
 * the target tab. The previous keydown-only trigger died whenever the 3D canvas
 * lived in an iframe: the top document received the keypress while the ripper
 * instance lived in the child frame.
 */

import { Runtime, Stage } from '../shared/protocol.js';

const api = globalThis.chrome ?? globalThis.browser;

const MENU_ID = 'webgl-ripper-capture';

/** Latest status per tab, so the popup can render immediately when opened. */
const tabStatus = new Map();

function setup() {
	api.contextMenus.removeAll(() => {
		api.contextMenus.create({
			id: MENU_ID,
			title: 'Capture 3D scene',
			contexts: ['page', 'frame', 'image', 'video'],
		});
	});
}

api.runtime.onInstalled.addListener(setup);
api.runtime.onStartup?.addListener(setup);

async function activeTabId() {
	const [tab] = await api.tabs.query({ active: true, lastFocusedWindow: true });
	return tab?.id;
}

/** Fan the trigger out to every frame; frames without a ripper simply ignore it. */
async function triggerCapture(tabId, source) {
	if (tabId === undefined) tabId = await activeTabId();
	if (tabId === undefined) return;

	try {
		await api.tabs.sendMessage(tabId, {
			type: Runtime.TRIGGER_CAPTURE,
			payload: { source },
		});
	} catch {
		// No content script in this tab (chrome:// page, PDF viewer, store page).
		setBadge(tabId, '?', '#888888');
	}
}

async function cancelCapture(tabId) {
	if (tabId === undefined) tabId = await activeTabId();
	if (tabId === undefined) return;
	try {
		await api.tabs.sendMessage(tabId, { type: Runtime.CANCEL_CAPTURE });
	} catch { /* nothing listening */ }
}

api.commands.onCommand.addListener((command, tab) => {
	if (command === 'capture-scene') triggerCapture(tab?.id, 'command');
});

api.contextMenus.onClicked.addListener((info, tab) => {
	if (info.menuItemId === MENU_ID) triggerCapture(tab?.id, 'context-menu');
});

api.runtime.onMessage.addListener((message, sender, sendResponse) => {
	switch (message?.type) {
		case Runtime.STATUS_UPDATE: {
			const tabId = sender?.tab?.id;
			if (tabId !== undefined) {
				tabStatus.set(tabId, { ...message.payload, at: Date.now() });
				reflectBadge(tabId, message.payload);
			}
			break;
		}
		case Runtime.TRIGGER_CAPTURE:
			// Sent by the popup, which has no tab of its own.
			triggerCapture(message.tabId, 'popup');
			sendResponse?.({ ok: true });
			return true;
		case Runtime.CANCEL_CAPTURE:
			cancelCapture(message.tabId);
			sendResponse?.({ ok: true });
			return true;
		case Runtime.QUERY_STATUS:
			sendResponse?.({ ok: true, status: tabStatus.get(message.tabId) ?? null });
			return true;
	}
	return false;
});

api.tabs.onRemoved.addListener(tabId => tabStatus.delete(tabId));

// ------------------------------------------------------------------- badge

function setBadge(tabId, text, color) {
	try {
		api.action.setBadgeText({ tabId, text });
		if (color) api.action.setBadgeBackgroundColor({ tabId, color });
	} catch { /* tab closed mid-update */ }
}

function reflectBadge(tabId, status) {
	if (!status) return setBadge(tabId, '');

	switch (status.stage) {
		case Stage.IDLE:
			return setBadge(tabId, '');
		case Stage.DONE:
			setBadge(tabId, 'OK', '#2e7d32');
			setTimeout(() => setBadge(tabId, ''), 5000);
			return;
		case Stage.FAILED:
			return setBadge(tabId, '!', '#c62828');
		case Stage.CANCELLED:
			setBadge(tabId, '', '#888888');
			return;
		default:
			return setBadge(tabId, '...', '#1565c0');
	}
}

setup();

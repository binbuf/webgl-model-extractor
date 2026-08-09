/**
 * Toolbar popup: one-click capture plus live status for the active tab.
 */

import { Runtime, Stage, STAGE_LABEL, isTerminalStage } from '../shared/protocol.js';
import { describeHotkey, loadSettings } from '../shared/settings.js';

const api = globalThis.chrome ?? globalThis.browser;

const ui = {
	dot: document.getElementById('dot'),
	stage: document.getElementById('stage'),
	message: document.getElementById('message'),
	stats: document.getElementById('stats'),
	meshes: document.getElementById('s-meshes'),
	tris: document.getElementById('s-tris'),
	tex: document.getElementById('s-tex'),
	capture: document.getElementById('capture'),
};

let tabId = null;

function paint(status) {
	if (!status) return;

	const stage = status.stage ?? Stage.IDLE;
	ui.stage.textContent = STAGE_LABEL[stage] ?? stage;
	if (status.message) ui.message.textContent = status.message;

	ui.dot.className = 'dot';
	if (stage === Stage.DONE) ui.dot.classList.add('ok');
	else if (stage === Stage.FAILED) ui.dot.classList.add('err');
	else if (!isTerminalStage(stage) && stage !== Stage.IDLE) ui.dot.classList.add('busy');

	if (status.stats) {
		ui.stats.classList.remove('hidden');
		ui.meshes.textContent = format(status.stats.meshes);
		ui.tris.textContent = format(status.stats.triangles);
		ui.tex.textContent = format(status.stats.images);
	}
}

function format(n) {
	if (!Number.isFinite(n)) return '0';
	if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
	if (n >= 10_000) return `${(n / 1000).toFixed(0)}k`;
	return String(n);
}

ui.capture.addEventListener('click', async () => {
	ui.message.textContent = 'Triggering capture…';
	try {
		await api.runtime.sendMessage({ type: Runtime.TRIGGER_CAPTURE, tabId });
	} catch (error) {
		ui.message.textContent = `Could not reach the page: ${error.message}`;
	}
});

document.getElementById('options').addEventListener('click', () => {
	api.runtime.openOptionsPage?.();
	window.close();
});

document.getElementById('shortcuts').addEventListener('click', async () => {
	try {
		await navigator.clipboard.writeText('chrome://extensions/shortcuts');
		ui.message.textContent = 'Shortcut settings address copied to clipboard.';
	} catch {
		ui.message.textContent = 'Open chrome://extensions/shortcuts to rebind.';
	}
});

api.runtime.onMessage.addListener(message => {
	if (message?.type === Runtime.STATUS_UPDATE) paint(message.payload);
});

(async function init() {
	const [tab] = await api.tabs.query({ active: true, lastFocusedWindow: true });
	tabId = tab?.id ?? null;

	const settings = await loadSettings(api);
	if (settings.hotkeyEnabled) {
		ui.message.textContent = `Press capture, or use ${describeHotkey(settings.hotkey)} in the page.`;
	}

	if (tabId !== null) {
		try {
			const response = await api.runtime.sendMessage({ type: Runtime.QUERY_STATUS, tabId });
			if (response?.status) paint(response.status);
		} catch { /* worker asleep; nothing to show yet */ }
	}
})();

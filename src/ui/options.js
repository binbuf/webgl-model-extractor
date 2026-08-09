/**
 * Options page. The form is generated from the settings schema, so adding a
 * setting in one place gives it storage, coercion and a control automatically.
 */

import { SETTINGS, DEFAULTS, groupedSettings, loadSettings, coerce, describeHotkey } from '../shared/settings.js';

const api = globalThis.chrome ?? globalThis.browser;

const form = document.getElementById('form');
const statusEl = document.getElementById('status');

let current = { ...DEFAULTS };
let recordingFor = null;

function el(tag, props = {}, children = []) {
	const node = document.createElement(tag);
	Object.assign(node, props);
	for (const child of [].concat(children)) {
		node.append(child instanceof Node ? child : document.createTextNode(String(child)));
	}
	return node;
}

function control(setting) {
	const { key, type, label, help } = setting;
	const row = el('div', { className: 'row' });

	switch (type) {
		case 'bool': {
			const input = el('input', { type: 'checkbox', id: key, checked: Boolean(current[key]) });
			row.append(el('label', { className: 'main', htmlFor: key }, [input, label]));
			break;
		}

		case 'select': {
			const select = el('select', { id: key });
			for (const [value, text] of setting.options) {
				select.append(el('option', { value: String(value), textContent: text }));
			}
			select.value = String(current[key]);
			row.append(el('div', { className: 'inline' }, [
				el('label', { className: 'grow', htmlFor: key, textContent: label }),
				select,
			]));
			break;
		}

		case 'range': {
			const input = el('input', {
				type: 'range', id: key,
				min: setting.min, max: setting.max, value: current[key],
			});
			const readout = el('span', { textContent: String(current[key]) });
			input.addEventListener('input', () => { readout.textContent = input.value; });
			row.append(el('div', { className: 'inline' }, [
				el('label', { className: 'grow', htmlFor: key, textContent: label }),
				input, readout,
			]));
			break;
		}

		case 'number': {
			const input = el('input', {
				type: 'number', id: key,
				min: setting.min, max: setting.max, value: current[key],
			});
			row.append(el('div', { className: 'inline' }, [
				el('label', { className: 'grow', htmlFor: key, textContent: label }),
				input,
			]));
			break;
		}

		case 'text': {
			const input = el('input', { type: 'text', id: key, value: current[key] });
			row.append(el('div', { className: 'inline' }, [
				el('label', { className: 'grow', htmlFor: key, textContent: label }),
				input,
			]));
			break;
		}

		case 'hotkey': {
			const button = el('button', {
				type: 'button', id: key, className: 'secondary',
				textContent: describeHotkey(current[key]),
			});
			button.addEventListener('click', () => {
				recordingFor = key;
				button.textContent = 'Press a key…';
				button.focus();
			});
			button.addEventListener('keydown', event => {
				if (recordingFor !== key) return;
				event.preventDefault();
				event.stopPropagation();
				// Ignore bare modifier presses; wait for a real key.
				if (['ControlLeft', 'ControlRight', 'ShiftLeft', 'ShiftRight', 'AltLeft', 'AltRight', 'MetaLeft', 'MetaRight'].includes(event.code)) return;
				current[key] = {
					code: event.code,
					ctrl: event.ctrlKey,
					shift: event.shiftKey,
					alt: event.altKey,
					meta: event.metaKey,
				};
				recordingFor = null;
				button.textContent = describeHotkey(current[key]);
			});
			button.addEventListener('blur', () => {
				if (recordingFor !== key) return;
				recordingFor = null;
				button.textContent = describeHotkey(current[key]);
			});
			row.append(el('div', { className: 'inline' }, [
				el('label', { className: 'grow', textContent: label }),
				button,
			]));
			break;
		}

		case 'multicheck': {
			row.append(el('label', { className: 'grow', textContent: label }));
			const box = el('div', { className: 'checks' });
			for (const [value] of setting.options) {
				const id = `${key}__${value}`;
				const input = el('input', {
					type: 'checkbox', id,
					checked: Boolean(current[key]?.[value]),
					dataset: undefined,
				});
				input.setAttribute('data-multi', key);
				input.setAttribute('data-value', value);
				box.append(el('label', { htmlFor: id }, [input, value]));
			}
			row.append(box);
			break;
		}

		default:
			return null;
	}

	if (help) row.append(el('div', { className: 'help', textContent: help }));
	return row;
}

function render() {
	form.textContent = '';
	for (const [group, settings] of groupedSettings()) {
		if (!settings.length) continue;
		const fieldset = el('fieldset', {}, [el('legend', { textContent: group })]);
		for (const setting of settings) {
			const node = control(setting);
			if (node) fieldset.append(node);
		}
		form.append(fieldset);
	}
}

function collect() {
	const out = { ...current };

	for (const [key, setting] of Object.entries(SETTINGS)) {
		if (setting.type === 'hotkey') continue; // maintained live in `current`

		if (setting.type === 'multicheck') {
			const values = {};
			for (const input of form.querySelectorAll(`[data-multi="${key}"]`)) {
				values[input.getAttribute('data-value')] = input.checked;
			}
			out[key] = values;
			continue;
		}

		const input = form.querySelector(`#${CSS.escape(key)}`);
		if (!input) continue;

		if (setting.type === 'bool') out[key] = input.checked;
		else out[key] = input.value;
	}

	return coerce(out);
}

function flash(message, isError = false) {
	statusEl.textContent = message;
	statusEl.style.color = isError ? 'var(--danger)' : 'var(--ok)';
	setTimeout(() => { statusEl.textContent = ''; }, 2200);
}

document.getElementById('save').addEventListener('click', async () => {
	current = collect();
	try {
		await api.storage.sync.set(current);
		flash('Saved');
	} catch (error) {
		flash(`Could not save: ${error.message}`, true);
	}
});

document.getElementById('reset').addEventListener('click', async () => {
	current = { ...DEFAULTS };
	render();
	try {
		await api.storage.sync.set(current);
		flash('Defaults restored');
	} catch (error) {
		flash(`Could not save: ${error.message}`, true);
	}
});

document.getElementById('shortcuts').addEventListener('click', event => {
	event.preventDefault();
	// Extensions cannot navigate to chrome:// URLs directly; offer the path.
	navigator.clipboard?.writeText('chrome://extensions/shortcuts')
		.then(() => flash('Address copied to clipboard — paste it into a new tab'))
		.catch(() => flash('Open chrome://extensions/shortcuts in a new tab'));
});

(async function init() {
	current = await loadSettings(api);
	render();
})();

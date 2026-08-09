/**
 * In-page progress overlay.
 *
 * Rendered inside a shadow root so the host page's stylesheets cannot reach it
 * and ours cannot leak out. Deliberately non-interactive except for its own
 * controls: pointer-events are off on the container so it never intercepts
 * clicks meant for the page underneath.
 */

import { Stage, STAGE_LABEL, isTerminalStage } from '../shared/protocol.js';
import { log } from '../shared/log.js';

const STYLE = `
:host { all: initial; }
.panel {
	position: fixed;
	z-index: 2147483647;
	min-width: 250px;
	max-width: 340px;
	padding: 12px 14px;
	border-radius: 10px;
	background: rgba(18, 20, 24, 0.94);
	color: #f2f4f7;
	font: 13px/1.45 ui-sans-serif, -apple-system, "Segoe UI", Roboto, sans-serif;
	box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
	border: 1px solid rgba(255, 255, 255, 0.12);
	pointer-events: auto;
	transition: opacity 160ms ease;
}
.panel.top-left { top: 16px; left: 16px; }
.panel.top-right { top: 16px; right: 16px; }
.panel.bottom-left { bottom: 16px; left: 16px; }
.panel.bottom-right { bottom: 16px; right: 16px; }
.hidden { display: none; }

.head { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: #4c8dff; flex: none; }
.dot.spin { animation: pulse 1s ease-in-out infinite; }
.dot.ok { background: #4caf50; animation: none; }
.dot.err { background: #ef5350; animation: none; }
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }

.title { font-weight: 600; letter-spacing: 0.01em; flex: 1; }
.close {
	background: none; border: none; color: #98a2b3; cursor: pointer;
	font-size: 15px; line-height: 1; padding: 2px 4px; border-radius: 4px;
}
.close:hover { background: rgba(255,255,255,0.1); color: #fff; }

.stage { color: #cbd5e1; margin-bottom: 8px; }
.message { color: #94a3b8; font-size: 12px; margin-bottom: 8px; word-break: break-word; }
.message.error { color: #fca5a5; }

.bar { height: 3px; border-radius: 2px; background: rgba(255,255,255,0.12); overflow: hidden; margin-bottom: 10px; }
.bar > i { display: block; height: 100%; background: #4c8dff; width: 0%; transition: width 200ms ease; }
.bar.err > i { background: #ef5350; }
.bar.ok > i { background: #4caf50; }

.grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px 10px; margin-bottom: 8px; }
.cell { min-width: 0; }
.cell b { display: block; font-size: 14px; font-weight: 600; color: #f8fafc; font-variant-numeric: tabular-nums; }
.cell span { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: #8b95a5; }

.actions { display: flex; gap: 6px; }
button.act {
	flex: 1; padding: 5px 8px; border-radius: 6px; cursor: pointer;
	background: rgba(255,255,255,0.09); color: #e2e8f0;
	border: 1px solid rgba(255,255,255,0.14); font-size: 11px; font-family: inherit;
}
button.act:hover { background: rgba(255,255,255,0.16); }
.warn { color: #fbbf24; font-size: 11px; margin-top: 6px; }
`;

/** Rough progress weighting per stage, purely for the bar. */
const STAGE_PROGRESS = {
	[Stage.IDLE]: 0,
	[Stage.ARMED]: 8,
	[Stage.CAPTURING]: 30,
	[Stage.READING_BUFFERS]: 45,
	[Stage.READING_TEXTURES]: 62,
	[Stage.BUILDING]: 78,
	[Stage.ENCODING]: 88,
	[Stage.DOWNLOADING]: 96,
	[Stage.DONE]: 100,
	[Stage.FAILED]: 100,
	[Stage.CANCELLED]: 100,
};

export class Overlay {
	constructor({ onCancel, onCopyDiagnostics } = {}) {
		this.host = null;
		this.root = null;
		this.el = {};
		this.hideTimer = null;
		this.onCancel = onCancel ?? (() => {});
		this.onCopyDiagnostics = onCopyDiagnostics ?? (() => {});
		this.settings = { overlayEnabled: true, overlayPosition: 'top-right', overlayAutoHide: 8 };
	}

	configure(settings) {
		this.settings = settings;
		if (this.el.panel) {
			this.el.panel.className = `panel ${settings.overlayPosition}`;
		}
		if (!settings.overlayEnabled) this.hide();
	}

	_ensure() {
		if (this.root) return true;
		if (!document.documentElement) return false;

		try {
			this.host = document.createElement('div');
			this.host.style.cssText = 'position:fixed;top:0;left:0;width:0;height:0;pointer-events:none;';
			this.host.setAttribute('data-webgl-ripper', '');
			this.root = this.host.attachShadow({ mode: 'closed' });

			const style = document.createElement('style');
			style.textContent = STYLE;
			this.root.appendChild(style);

			const panel = document.createElement('div');
			panel.className = `panel ${this.settings.overlayPosition}`;
			panel.innerHTML = `
				<div class="head">
					<span class="dot"></span>
					<span class="title">WebGL Ripper</span>
					<button class="close" title="Dismiss">&times;</button>
				</div>
				<div class="stage"></div>
				<div class="bar"><i></i></div>
				<div class="grid">
					<div class="cell"><b data-k="meshes">0</b><span>meshes</span></div>
					<div class="cell"><b data-k="triangles">0</b><span>triangles</span></div>
					<div class="cell"><b data-k="images">0</b><span>textures</span></div>
				</div>
				<div class="message"></div>
				<div class="warn hidden"></div>
				<div class="actions">
					<button class="act cancel">Cancel</button>
					<button class="act diag">Copy diagnostics</button>
				</div>`;

			this.root.appendChild(panel);
			(document.body ?? document.documentElement).appendChild(this.host);

			this.el = {
				panel,
				dot: panel.querySelector('.dot'),
				stage: panel.querySelector('.stage'),
				bar: panel.querySelector('.bar'),
				fill: panel.querySelector('.bar > i'),
				message: panel.querySelector('.message'),
				warn: panel.querySelector('.warn'),
				cancel: panel.querySelector('.cancel'),
				diag: panel.querySelector('.diag'),
				close: panel.querySelector('.close'),
				counts: {
					meshes: panel.querySelector('[data-k="meshes"]'),
					triangles: panel.querySelector('[data-k="triangles"]'),
					images: panel.querySelector('[data-k="images"]'),
				},
			};

			this.el.cancel.addEventListener('click', () => this.onCancel());
			this.el.close.addEventListener('click', () => this.hide());
			this.el.diag.addEventListener('click', async () => {
				const text = this.onCopyDiagnostics();
				try {
					await navigator.clipboard.writeText(text);
					this.el.diag.textContent = 'Copied';
					setTimeout(() => { this.el.diag.textContent = 'Copy diagnostics'; }, 1500);
				} catch {
					// Clipboard is gated on some pages; the console is always available.
					console.log(text);
					this.el.diag.textContent = 'Logged to console';
					setTimeout(() => { this.el.diag.textContent = 'Copy diagnostics'; }, 1800);
				}
			});

			return true;
		} catch (error) {
			log.debug('ui', 'could not create overlay:', error);
			return false;
		}
	}

	update(status) {
		if (!this.settings.overlayEnabled) return;
		if (!this._ensure()) return;

		const { stage, message, stats, warnings } = status;
		const terminal = isTerminalStage(stage);
		const failed = stage === Stage.FAILED;

		this.el.panel.classList.remove('hidden');
		this.el.stage.textContent = STAGE_LABEL[stage] ?? stage;
		this.el.message.textContent = message ?? '';
		this.el.message.classList.toggle('error', failed);

		this.el.dot.className = `dot ${failed ? 'err' : stage === Stage.DONE ? 'ok' : 'spin'}`;
		this.el.bar.className = `bar ${failed ? 'err' : stage === Stage.DONE ? 'ok' : ''}`;
		this.el.fill.style.width = `${STAGE_PROGRESS[stage] ?? 0}%`;

		if (stats) {
			this.el.counts.meshes.textContent = formatCount(stats.meshes);
			this.el.counts.triangles.textContent = formatCount(stats.triangles);
			this.el.counts.images.textContent = formatCount(stats.images);
		}

		if (warnings?.length) {
			this.el.warn.classList.remove('hidden');
			this.el.warn.textContent = warnings.length === 1
				? warnings[0]
				: `${warnings.length} warnings — see diagnostics`;
		} else {
			this.el.warn.classList.add('hidden');
		}

		this.el.cancel.classList.toggle('hidden', terminal);

		clearTimeout(this.hideTimer);
		const autoHide = Number(this.settings.overlayAutoHide) || 0;
		if (terminal && autoHide > 0) {
			this.hideTimer = setTimeout(() => this.hide(), autoHide * 1000);
		}
	}

	hide() {
		clearTimeout(this.hideTimer);
		if (this.el.panel) this.el.panel.classList.add('hidden');
	}
}

function formatCount(n) {
	if (!Number.isFinite(n)) return '0';
	if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
	if (n >= 10_000) return `${(n / 1000).toFixed(0)}k`;
	return String(n);
}

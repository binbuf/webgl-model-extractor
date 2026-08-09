/**
 * Leveled, category-filtered logger with a retained ring buffer.
 *
 * The previous implementation had a single `isDebug` boolean that was written
 * *after* the settings-loaded message, so under default settings that message
 * was the last output the extension ever produced. Here the buffer records
 * regardless of console level, so a capture that fails on a user's machine can
 * still be diagnosed without asking them to re-run with logging turned on.
 */

import { LOG_LEVELS, LOG_CATEGORIES } from './settings.js';

const LEVEL_VALUE = Object.fromEntries(LOG_LEVELS.map((name, i) => [name, i]));
const CONSOLE_METHOD = {
	error: 'error',
	warn: 'warn',
	info: 'log',
	debug: 'log',
	trace: 'log',
};

/** Levels at or below this are always kept in the ring buffer. */
const RING_LEVEL = LEVEL_VALUE.debug;

export class Logger {
	constructor(prefix = 'WebGLRipper') {
		this.prefix = prefix;
		this.level = LEVEL_VALUE.info;
		this.categories = new Set(LOG_CATEGORIES);
		this.ring = [];
		this.ringSize = 2000;
		this.counts = { error: 0, warn: 0 };
		this.startedAt = performance.now();
	}

	configure({ logLevel, logCategories, logRingSize } = {}) {
		if (logLevel && logLevel in LEVEL_VALUE) this.level = LEVEL_VALUE[logLevel];
		if (logCategories && typeof logCategories === 'object') {
			this.categories = new Set(
				Object.entries(logCategories).filter(([, on]) => on).map(([c]) => c)
			);
		}
		if (Number.isFinite(logRingSize)) {
			this.ringSize = Math.max(100, Math.min(20000, logRingSize));
			this._trim();
		}
	}

	_trim() {
		const overflow = this.ring.length - this.ringSize;
		if (overflow > 0) this.ring.splice(0, overflow);
	}

	_emit(levelName, category, args) {
		const value = LEVEL_VALUE[levelName];
		if (levelName === 'error' || levelName === 'warn') this.counts[levelName]++;

		if (value <= RING_LEVEL || value <= this.level) {
			this.ring.push({
				t: Math.round(performance.now() - this.startedAt),
				level: levelName,
				category,
				message: args.map(safeStringify).join(' '),
			});
			this._trim();
		}

		if (value > this.level) return;
		if (!this.categories.has(category)) return;

		const method = CONSOLE_METHOD[levelName] ?? 'log';
		console[method](`[${this.prefix}:${category}]`, ...args);
	}

	error(category, ...args) { this._emit('error', category, args); }
	warn(category, ...args) { this._emit('warn', category, args); }
	info(category, ...args) { this._emit('info', category, args); }
	debug(category, ...args) { this._emit('debug', category, args); }
	trace(category, ...args) { this._emit('trace', category, args); }

	/** True when a trace-level call would be visible — lets hot paths skip building messages. */
	wants(levelName, category) {
		return LEVEL_VALUE[levelName] <= this.level && this.categories.has(category);
	}

	/** Human-readable dump of the retained buffer, for the "copy diagnostics" button. */
	dump(meta = {}) {
		const header = [
			`WebGL Ripper diagnostics`,
			`url: ${location.href}`,
			`agent: ${navigator.userAgent}`,
			`errors: ${this.counts.error}  warnings: ${this.counts.warn}`,
			...Object.entries(meta).map(([k, v]) => `${k}: ${safeStringify(v)}`),
			'',
		].join('\n');

		const body = this.ring
			.map(e => `${String(e.t).padStart(7)}ms ${e.level.padEnd(5)} ${e.category.padEnd(9)} ${e.message}`)
			.join('\n');

		return `${header}${body}`;
	}

	reset() {
		this.ring.length = 0;
		this.counts.error = 0;
		this.counts.warn = 0;
		this.startedAt = performance.now();
	}
}

function safeStringify(value) {
	if (typeof value === 'string') return value;
	if (value === null || value === undefined) return String(value);
	if (typeof value === 'number' || typeof value === 'boolean') return String(value);
	if (ArrayBuffer.isView(value)) return `${value.constructor.name}(${value.length})`;
	if (value instanceof ArrayBuffer) return `ArrayBuffer(${value.byteLength})`;
	if (value instanceof Error) return `${value.name}: ${value.message}`;
	try {
		const seen = new WeakSet();
		return JSON.stringify(value, (_k, v) => {
			if (typeof v === 'object' && v !== null) {
				if (seen.has(v)) return '[circular]';
				seen.add(v);
			}
			if (ArrayBuffer.isView(v)) return `${v.constructor.name}(${v.length})`;
			return v;
		});
	} catch {
		return Object.prototype.toString.call(value);
	}
}

export const log = new Logger();

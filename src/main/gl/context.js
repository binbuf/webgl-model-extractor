/**
 * Context interception.
 *
 * Patching getContext is the correct entry point: it is the only place where we
 * are guaranteed to see a context before the page has issued a single call
 * against it. Runs at document_start in the MAIN world so no page script can
 * have obtained a context first.
 */

import { intercept, override } from '../interceptor.js';
import { log } from '../../shared/log.js';
import { GLRipper } from './ripper.js';

const WEBGL_CONTEXTS = new Set(['webgl', 'webgl2', 'experimental-webgl', 'experimental-webgl2']);

/** Every ripper created in this frame. */
export const rippers = [];

let onRipperCreated = () => {};

export function setRipperCallback(fn) {
	onRipperCreated = fn;
}

function attach(gl, contextType, hooks) {
	if (!gl || gl.__wgrRipper) return gl.__wgrRipper ?? null;

	const isWebGL2 = contextType.includes('2')
		|| (typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext);

	let ripper;
	try {
		ripper = new GLRipper(gl, isWebGL2, hooks);
	} catch (error) {
		log.error('hooks', 'failed to attach to context:', error);
		return null;
	}

	Object.defineProperty(gl, '__wgrRipper', { value: ripper, enumerable: false, configurable: true });
	rippers.push(ripper);
	log.info('hooks', `attached to a ${isWebGL2 ? 'WebGL2' : 'WebGL'} context (${rippers.length} total in this frame)`);
	onRipperCreated(ripper);
	hooks.onContextCreated?.(ripper);
	return ripper;
}

export function installContextHook(hooks) {
	const targets = [];
	if (typeof HTMLCanvasElement !== 'undefined') targets.push(HTMLCanvasElement.prototype);
	if (typeof OffscreenCanvas !== 'undefined') targets.push(OffscreenCanvas.prototype);

	for (const target of targets) {
		intercept(target, 'getContext', (canvas, args, original) => {
			const requested = String(args[0] ?? '').toLowerCase();
			if (!WEBGL_CONTEXTS.has(requested)) return undefined;

			const gl = original.apply(canvas, args);
			if (!gl) return override(gl);

			attach(gl, requested, hooks);
			return override(gl);
		}, { label: `${target.constructor?.name ?? 'Canvas'}.getContext` });
	}

	log.debug('hooks', 'context hook installed');
}

/** Rippers that currently have a live context, pruned of lost ones. */
export function activeRippers() {
	return rippers.filter(r => {
		try { return r.enabled && !r.gl.isContextLost(); }
		catch { return false; }
	});
}

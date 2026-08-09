/**
 * Generalized method interception.
 *
 * Derived from the original RegisterGLFunction/hideHook pair, with two
 * additions that matter in practice:
 *
 *  - Handlers are wrapped in try/catch. A throw inside a hook previously
 *    propagated into the page's own draw call and broke rendering outright
 *    (the crypto.randomUUID-on-http case did exactly this). A capture tool
 *    must never be able to break the page it is observing.
 *  - Override is explicit. The original used `if (rv) return rv`, so any hook
 *    returning a falsy-but-meaningful value silently fell through to the
 *    original function.
 */

import { log } from '../shared/log.js';

/** Wrap a handler result to replace the original call's return value. */
export function override(result) {
	return { __override: true, result };
}

/** Make a patched function stringify as the original, for sites that check. */
export function hideHook(patched, original) {
	try {
		patched.toString = original.toString.bind(original);
	} catch { /* frozen function; harmless */ }
}

/**
 * Patch `target[method]`.
 *
 * @param handler (self, args, original) => undefined | ReturnType<override>
 *        `self` is the receiver (the GL context, the encoder, ...).
 *        Return nothing to let the original run; return override(v) to replace it.
 */
export function intercept(target, method, handler, { label = method } = {}) {
	const original = target[method];
	if (typeof original !== 'function') {
		log.trace('hooks', `skipping ${label}: not present on this context`);
		return false;
	}
	if (original.__wgrPatched) return true;

	const patched = function (...args) {
		let outcome;
		try {
			outcome = handler(this, args, original);
		} catch (error) {
			log.error('hooks', `hook for ${label} threw, falling through:`, error);
			outcome = undefined;
		}

		if (outcome && outcome.__override) return outcome.result;
		return original.apply(this, args);
	};

	patched.__wgrPatched = true;
	patched.__wgrOriginal = original;
	hideHook(patched, original);

	try {
		target[method] = patched;
	} catch (error) {
		log.warn('hooks', `could not install hook for ${label}:`, error);
		return false;
	}

	log.trace('hooks', `hooked ${label}`);
	return true;
}

/** Install many hooks at once from a { methodName: handler } map. */
export function interceptAll(target, handlers, { prefix = '' } = {}) {
	let installed = 0;
	for (const [method, handler] of Object.entries(handlers)) {
		if (intercept(target, method, handler, { label: `${prefix}${method}` })) installed++;
	}
	return installed;
}

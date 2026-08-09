/**
 * WebGPU device interception.
 *
 * navigator.gpu.requestDevice is the equivalent of getContext: the earliest
 * point at which we can wrap a device before the page uses it. Because WebGPU
 * resource usage flags are immutable after creation, installing here rather
 * than later is not an optimisation but a correctness requirement — buffers
 * created before the hook can never be read back.
 */

import { intercept, override } from '../interceptor.js';
import { log } from '../../shared/log.js';
import { GPURipper } from './ripper.js';

export const gpuRippers = [];

export function installWebGPUHook(hooks = {}) {
	if (typeof navigator === 'undefined' || !navigator.gpu) {
		log.debug('hooks', 'WebGPU is not available in this browser');
		return false;
	}

	const attach = (device) => {
		if (!device || device.__wgrRipper) return device;
		try {
			const ripper = new GPURipper(device, hooks);
			Object.defineProperty(device, '__wgrRipper', {
				value: ripper, enumerable: false, configurable: true,
			});
			gpuRippers.push(ripper);
			log.info('hooks', `attached to a WebGPU device (${gpuRippers.length} total in this frame)`);
			hooks.onContextCreated?.(ripper);
		} catch (error) {
			log.error('hooks', 'failed to attach to WebGPU device:', error);
		}
		return device;
	};

	// requestDevice lives on GPUAdapter instances, so wrap the adapter first.
	intercept(navigator.gpu, 'requestAdapter', (ctx, args, original) => {
		const promise = original.apply(ctx, args);
		return override(promise.then(adapter => {
			if (!adapter) return adapter;
			intercept(adapter, 'requestDevice', (adapterCtx, deviceArgs, requestDevice) => {
				const devicePromise = requestDevice.apply(adapterCtx, deviceArgs);
				return override(devicePromise.then(attach));
			}, { label: 'GPUAdapter.requestDevice' });
			return adapter;
		}));
	}, { label: 'navigator.gpu.requestAdapter' });

	log.debug('hooks', 'WebGPU hook installed');
	return true;
}

export function activeGPURippers() {
	return gpuRippers.filter(r => r.enabled);
}

/**
 * Delivering the finished file.
 *
 * The original clicked one synthetic anchor per model with a 500 ms pause
 * between each, which trips Chrome's "download multiple files?" prompt — and if
 * the user missed or blocked that prompt, the capture reported success while
 * nothing reached disk. Everything now leaves as a *single* file: GLB natively,
 * or a ZIP for the inherently multi-file OBJ path.
 *
 * The blob is created here in the MAIN world because a blob URL minted in the
 * page context cannot be resolved from the service worker under MV3; the bridge
 * only performs the click.
 */

import { log } from '../shared/log.js';
import { sendDownload } from './runtime.js';
import { createZip } from '../exporters/zip.js';

function timestamp() {
	const d = new Date();
	const pad = n => String(n).padStart(2, '0');
	return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
}

export function buildBasename(settings) {
	const prefix = settings.filenamePrefix || 'rip';
	const host = (location.hostname || 'local').replace(/[^\w.-]/g, '_');
	return `${prefix}-${host}-${timestamp()}`;
}

/**
 * Deliver a completed export.
 *
 * @param {Array<{name, data}>} files
 * @param {object} settings
 * @param {string} basename
 * @returns {Promise<{filename: string, bytes: number}>}
 */
export async function deliver(files, settings, basename) {
	if (!files.length) throw new Error('nothing to download');

	let blob;
	let filename;

	const mustZip = files.length > 1 || settings.packageAsZip;

	if (mustZip) {
		blob = await createZip(files);
		filename = `${basename}.zip`;
	} else {
		const only = files[0];
		const data = typeof only.data === 'string' ? only.data : only.data;
		blob = new Blob([data], { type: mimeFor(only.name) });
		filename = only.name.startsWith(basename) ? only.name : `${basename}${extensionOf(only.name)}`;
	}

	const url = URL.createObjectURL(blob);
	sendDownload(url, filename);
	log.info('download', `delivered ${filename} (${formatBytes(blob.size)})`);

	// The anchor click happens in the bridge, synchronously on receipt; a
	// generous delay before revoking covers slower download initiation.
	setTimeout(() => URL.revokeObjectURL(url), 60_000);

	return { filename, bytes: blob.size };
}

function extensionOf(name) {
	const dot = name.lastIndexOf('.');
	return dot === -1 ? '' : name.slice(dot);
}

function mimeFor(name) {
	if (name.endsWith('.glb')) return 'model/gltf-binary';
	if (name.endsWith('.gltf')) return 'model/gltf+json';
	if (name.endsWith('.zip')) return 'application/zip';
	if (name.endsWith('.png')) return 'image/png';
	return 'text/plain';
}

export function formatBytes(bytes) {
	if (bytes < 1024) return `${bytes} B`;
	if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
	return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/**
 * Minimal ZIP writer.
 *
 * Replaces the vendored JSZip build. Compression uses the platform's own
 * CompressionStream('deflate-raw'), so there is no third-party code to audit or
 * keep current, and no web-accessible resource to expose. Falls back to stored
 * (uncompressed) entries where the API is unavailable.
 */

const CRC_TABLE = (() => {
	const table = new Uint32Array(256);
	for (let n = 0; n < 256; n++) {
		let c = n;
		for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
		table[n] = c >>> 0;
	}
	return table;
})();

export function crc32(bytes) {
	let crc = 0xffffffff;
	for (let i = 0; i < bytes.length; i++) {
		crc = CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
	}
	return (crc ^ 0xffffffff) >>> 0;
}

async function deflateRaw(bytes) {
	if (typeof CompressionStream === 'undefined') return null;
	try {
		const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('deflate-raw'));
		return new Uint8Array(await new Response(stream).arrayBuffer());
	} catch {
		return null;
	}
}

/** MS-DOS date/time, which is what the ZIP format stores. */
function dosDateTime(date) {
	const time = ((date.getHours() & 0x1f) << 11)
		| ((date.getMinutes() & 0x3f) << 5)
		| ((date.getSeconds() / 2) & 0x1f);
	const day = (((date.getFullYear() - 1980) & 0x7f) << 9)
		| (((date.getMonth() + 1) & 0x0f) << 5)
		| (date.getDate() & 0x1f);
	return { time, day };
}

function toBytes(data) {
	if (typeof data === 'string') return new TextEncoder().encode(data);
	if (data instanceof Uint8Array) return data;
	if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
	if (data instanceof ArrayBuffer) return new Uint8Array(data);
	return new TextEncoder().encode(String(data));
}

/**
 * @param {Array<{name: string, data: string|Uint8Array|ArrayBuffer}>} files
 * @returns {Promise<Blob>}
 */
export async function createZip(files, { compress = true } = {}) {
	const encoder = new TextEncoder();
	const now = new Date();
	const { time, day } = dosDateTime(now);

	const parts = [];
	const central = [];
	let offset = 0;

	for (const file of files) {
		const nameBytes = encoder.encode(file.name);
		const raw = toBytes(file.data);
		const checksum = crc32(raw);

		let payload = raw;
		let method = 0;
		if (compress && raw.byteLength > 256) {
			const deflated = await deflateRaw(raw);
			if (deflated && deflated.byteLength < raw.byteLength) {
				payload = deflated;
				method = 8;
			}
		}

		// Local file header
		const local = new Uint8Array(30 + nameBytes.length);
		const localView = new DataView(local.buffer);
		localView.setUint32(0, 0x04034b50, true);
		localView.setUint16(4, 20, true);          // version needed
		localView.setUint16(6, 0, true);           // flags
		localView.setUint16(8, method, true);
		localView.setUint16(10, time, true);
		localView.setUint16(12, day, true);
		localView.setUint32(14, checksum, true);
		localView.setUint32(18, payload.byteLength, true);
		localView.setUint32(22, raw.byteLength, true);
		localView.setUint16(26, nameBytes.length, true);
		localView.setUint16(28, 0, true);          // extra length
		local.set(nameBytes, 30);

		parts.push(local, payload);

		// Central directory record
		const record = new Uint8Array(46 + nameBytes.length);
		const recordView = new DataView(record.buffer);
		recordView.setUint32(0, 0x02014b50, true);
		recordView.setUint16(4, 20, true);         // version made by
		recordView.setUint16(6, 20, true);         // version needed
		recordView.setUint16(8, 0, true);
		recordView.setUint16(10, method, true);
		recordView.setUint16(12, time, true);
		recordView.setUint16(14, day, true);
		recordView.setUint32(16, checksum, true);
		recordView.setUint32(20, payload.byteLength, true);
		recordView.setUint32(24, raw.byteLength, true);
		recordView.setUint16(28, nameBytes.length, true);
		recordView.setUint32(42, offset, true);    // local header offset
		record.set(nameBytes, 46);
		central.push(record);

		offset += local.byteLength + payload.byteLength;
	}

	const centralSize = central.reduce((sum, r) => sum + r.byteLength, 0);

	const end = new Uint8Array(22);
	const endView = new DataView(end.buffer);
	endView.setUint32(0, 0x06054b50, true);
	endView.setUint16(8, files.length, true);
	endView.setUint16(10, files.length, true);
	endView.setUint32(12, centralSize, true);
	endView.setUint32(16, offset, true);

	return new Blob([...parts, ...central, end], { type: 'application/zip' });
}

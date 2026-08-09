/**
 * Static server for the e2e fixtures.
 *
 * Content scripts declared for <all_urls> do not match file:// URLs unless the
 * user grants file access, so fixtures must be served over HTTP for the
 * extension to attach at all.
 */

import http from 'node:http';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), 'fixtures');
const PORT = Number(process.env.FIXTURE_PORT ?? 8931);

const MIME = {
	'.html': 'text/html; charset=utf-8',
	'.js': 'text/javascript; charset=utf-8',
	'.css': 'text/css; charset=utf-8',
	'.png': 'image/png',
};

const server = http.createServer(async (request, response) => {
	try {
		const url = new URL(request.url, `http://localhost:${PORT}`);
		const relative = decodeURIComponent(url.pathname).replace(/^\/+/, '') || 'index.html';
		const resolved = path.join(ROOT, relative);

		if (!resolved.startsWith(ROOT)) {
			response.writeHead(403).end('forbidden');
			return;
		}

		const body = await readFile(resolved);
		response.writeHead(200, {
			'Content-Type': MIME[path.extname(resolved)] ?? 'application/octet-stream',
			'Cache-Control': 'no-store',
		});
		response.end(body);
	} catch {
		response.writeHead(404).end('not found');
	}
});

server.listen(PORT, () => {
	console.log(`fixtures on http://localhost:${PORT}`);
});

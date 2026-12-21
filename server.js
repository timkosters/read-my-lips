// Local webcam demo. No credentials, remote inference, recordings or transcript logs.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createReader, maxFrames, pixels } from './reader.js';
import { modelPath } from './setup.js';

const vision = new URL(import.meta.resolve('@mediapipe/tasks-vision'));
const site = new Map([
  ['/vision.mjs', vision],
  ['/tracker.task', modelPath('face_landmarker.task')],
]);
for (const file of [
  'index.html',
  'style.css',
  'mark.svg',
  'client.js',
  'camera.js',
  'core.js',
  'analysis.js',
  'second.js',
  'sync.js',
  'tracking.js',
]) {
  site.set('/' + file, new URL('./public/' + file, import.meta.url));
}
site.set('/', site.get('/index.html'));
for (const variant of ['', '_nosimd', '_module']) {
  for (const suffix of ['.js', '.wasm']) {
    const path = '/wasm/vision_wasm' + variant + '_internal' + suffix;
    site.set(path, new URL('.' + path, vision));
  }
}
const types = {
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
  '.task': 'application/octet-stream',
};
const policy = {
  'Cache-Control': 'no-store',
  'Cross-Origin-Resource-Policy': 'same-origin',
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'no-referrer',
  'Permissions-Policy': 'microphone=(), camera=(self), display-capture=(), geolocation=()',
  'Content-Security-Policy':
    "default-src 'self'; connect-src 'self'; script-src 'self' 'wasm-unsafe-eval'; " +
    "img-src 'self' blob: data:; worker-src 'self' blob:; media-src 'self' blob:; frame-ancestors 'none'; " +
    "object-src 'none'; base-uri 'none'; form-action 'none'",
};

export function buildServer(read) {
  let busy = false;
  return createServer({ requestTimeout: 10000, headersTimeout: 8000 }, async (req, res) => {
    const send = (code, body = '', type = 'text/plain') => {
      if (!res.destroyed) res.writeHead(code, { ...policy, 'Content-Type': type }).end(body);
    };
    const host = '127.0.0.1:' + req.socket.localPort;
    const h = req.headers;
    if (h.host !== host) return send(403);
    if (req.method === 'GET' && site.has(req.url)) {
      try {
        return send(
          200,
          await readFile(site.get(req.url)),
          types[extname(req.url)] || types['.html'],
        );
      } catch {
        return send(404);
      }
    }
    if (req.url !== '/read' || req.method !== 'POST') return send(404);
    if (
      h.origin !== 'http://' + host ||
      (h['sec-fetch-site'] && h['sec-fetch-site'] !== 'same-origin')
    )
      return send(403);
    const count = Number(h['x-frames']);
    const size = Number(h['content-length']);
    const one = count * pixels;
    if (
      !Number.isInteger(count) ||
      count < 1 ||
      count > maxFrames ||
      h['content-type'] !== 'application/octet-stream' ||
      (size !== one && size !== one * 2)
    )
      return send(400);
    if (busy) return send(429);
    busy = true;
    try {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      const data = Buffer.concat(chunks);
      if (data.length !== size) return send(400);
      const result = await read(data.subarray(0, one), size > one ? data.subarray(one) : undefined);
      send(200, JSON.stringify(result), 'application/json');
    } catch {
      send(500);
    } finally {
      busy = false;
    }
  });
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const reader = await createReader();
  const port = Number(process.env.PORT || 4321);
  buildServer(reader.read).listen(port, '127.0.0.1', function () {
    console.log(
      'Open http://127.0.0.1:' + this.address().port + ' in Chrome. Press Ctrl+C to stop.',
    );
    console.log(
      'Research use only. Turn on your camera only with the consent of everyone in view.',
    );
  });
}

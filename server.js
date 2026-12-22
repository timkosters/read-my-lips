// Loopback only. No credentials, remote inference or transcript logs.
import { installedMode } from './advanced/assets.js';
import { Calibration } from './advanced/calibration.js';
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
  'calibrate.js',
  'review.js',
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

export function buildServer(read, session = new Calibration('basic')) {
  let busy = false;
  const server = createServer({ requestTimeout: 10000, headersTimeout: 8000 }, async (req, res) => {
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
    const path = req.url;
    if (
      req.method !== 'POST' ||
      !['/read', '/session', '/warm', '/clip', '/profile'].includes(path)
    )
      return send(404);
    if (
      h.origin !== 'http://' + host ||
      (h['sec-fetch-site'] && h['sec-fetch-site'] !== 'same-origin')
    )
      return send(403);
    if (path !== '/read' && h['x-read-my-lips'] !== '1') return send(403);
    const mode = h['x-reader'] ?? 'basic';
    const revision = Number(h['x-revision']);
    const personal = h['x-personal'] === '1';
    const json = (code, value) => send(code, JSON.stringify(value), 'application/json');
    if (path === '/session') return json(200, session.status());
    if (busy) return send(429);
    if (session.task && path !== '/profile') return send(409);
    busy = true;
    let streamed = false;
    const event = (data, done = false) => {
      if (res.destroyed || res.writableEnded) return;
      if (!streamed) {
        res.writeHead(200, { ...policy, 'Content-Type': 'application/x-ndjson' });
        streamed = true;
      }
      res.write(JSON.stringify(data) + '\n');
      if (done) res.end();
    };
    try {
      if (path === '/profile') {
        const status = await session.action(h['x-action'], revision, mode);
        return json(status, session.status());
      }
      if (path === '/warm') {
        if (!session.supports(mode)) return send(400);
        await session.warm(mode, personal);
        return json(200, { ready: true });
      }
      const count = Number(h['x-frames']);
      const size = Number(h['content-length']);
      const live = path === '/clip' ? Number(h['x-live-frames']) : 0;
      if (
        path === '/clip' &&
        (!Number.isInteger(live) || live < 24 || live > 206 || count < 24 || count > 206)
      )
        return send(400);
      const one = (count + live) * pixels;
      const advanced = path === '/read' && mode !== 'basic';
      if (
        !Number.isInteger(count) ||
        count < 1 ||
        count > maxFrames ||
        (advanced && (!session.supports(mode) || count < 8 || count > 206)) ||
        h['content-type'] !== 'application/octet-stream' ||
        (size !== one && size !== one * 2)
      )
        return send(400);
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      const data = Buffer.concat(chunks);
      if (data.length !== size) return send(400);
      const views = size / one;
      if (path === '/clip') {
        if (revision !== session.revision) return send(409);
        const code = session.record(data, count, views, Number(h['x-index']), live);
        return json(code, session.status());
      }
      if (!advanced) {
        const result = await read(
          data.subarray(0, one),
          size > one ? data.subarray(one) : undefined,
        );
        return json(200, result);
      }
      const worker = await session.warm(mode, personal);
      const options = { views, personal, preview: h['x-preview'] === '1' };
      const result = await worker.read(data, count, options, (interim) => event({ interim }));
      event({ result }, true);
    } catch {
      if (streamed) event({ error: true }, true);
      else send(500);
    } finally {
      busy = false;
    }
  });
  server.once('close', () => session.close());
  return server;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const reader = await createReader();
  const session = await new Calibration(await installedMode()).initialize();
  const port = Number(process.env.PORT || 4321);
  buildServer(reader.read, session).listen(port, '127.0.0.1', function () {
    console.log(
      'Open http://127.0.0.1:' + this.address().port + ' in Chrome. Press Ctrl+C to stop.',
    );
    console.log('Highest available mode · ' + session.mode);
    console.log(
      'Research use only. Turn on your camera only with the consent of everyone in view.',
    );
  });
  for (const signal of ['SIGINT', 'SIGTERM'])
    process.once(signal, () => {
      session.close();
      process.exit(0);
    });
}

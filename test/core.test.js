import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { existsSync } from 'node:fs';
import { search } from '../decode.js';
import { defaults, Phrases, sample, trimReading, stamp, subtitles } from '../public/core.js';
import { align, matchedView } from '../public/sync.js';
import { createReader, fuse, pixels, maxFrames } from '../reader.js';
import { modelPath } from '../setup.js';
import { buildServer } from '../server.js';

test('CTC repeats collapse until a blank separates them', () => {
  const labels = ['<blank>', '<unk>', '▁go', '▁now', '<eos>'];
  const scores = [2, 2, 0, 2, 3].flatMap((id) => labels.map((_, i) => (i === id ? 0 : -50)));
  assert.deepEqual(search(scores, labels)[0], [
    { text: 'go', at: 0 },
    { text: 'go', at: 120 },
    { text: 'now', at: 160 },
  ]);
});

test('visual overlap trims duplicates but keeps later repetitions', () => {
  const path = [
    { text: 'yes', at: 550 },
    { text: 'yes', at: 800 },
    { text: 'again', at: 1300 },
  ];
  const result = trimReading(
    { paths: [path] },
    { origin: 500, start: 1000, more: true, end: 1700 },
    [{ text: 'yes', at: 955 }],
  );
  assert.equal(result.text, 'Yes');
  assert.equal(result.words[0].at, 1300);
});

test('stillness emits nothing, motion gives previews and a final after a pause', () => {
  const lines = [],
    previews = [];
  const p = new Phrases(
    (_, r) => lines.push(r),
    (_, r) => previews.push(r),
    defaults,
  );
  for (let t = 0; t < 6500; t += 40) {
    const moving = t >= 2000 && t < 4200;
    p.add({ t, width: 0.6, gap: moving && t % 80 ? 0.17 : 0 });
    if (t < 2000) assert.equal(p.active, false);
  }
  p.finish();
  assert.ok(previews.length);
  assert.equal(lines.length, 1);
  assert.ok(lines[0].start >= 1500 && lines[0].end < 5000);
});

test('long uninterrupted phrases fit the model and keep continuous timings', () => {
  const ranges = [];
  const p = new Phrases(
    (frames, range) => {
      ranges.push(range);
      assert.ok(sample(frames, 25).length <= maxFrames);
    },
    () => true,
    { ...defaults, accelerated: true, longHistory: true },
  );
  for (let t = 0; t < 28500; t += 40) p.add({ t, width: 0.6, gap: t % 80 ? 0.14 : 0 });
  p.finish();
  assert.ok(ranges.length > 3);
  for (let i = 1; i < ranges.length; i++) assert.equal(ranges[i].start, ranges[i - 1].end);
});

test('the second view needs a matching motion signal and time coverage', () => {
  const a = Array.from({ length: 65 }, (_, i) => ({
    t: i * 40,
    gap: 0.16 + 0.1 * Math.cos(i * i * 0.31),
    pixels: i,
  }));
  const b = a.map((f) => ({ ...f, t: f.t + 80 }));
  const m = matchedView(a, b);
  assert.equal(m.lag, 80);
  assert.deepEqual(
    align(a, m),
    a.map(({ t, pixels }) => ({ t, pixels })),
  );
  assert.deepEqual(
    matchedView(
      a,
      b.map((f) => ({ ...f, gap: 0 })),
    ).frames,
    [],
  );
  assert.deepEqual(matchedView(a, b.slice(0, 11)).frames, []);
  assert.throws(() => fuse([1], [2, 3]));
  assert.deepEqual(fuse([0, 5], [5, 0]), [1, 4]);
});

test('SRT uses capture timestamps, includes hours and skips blanks', () => {
  assert.equal(stamp(3600011, true), '01:00:00,011');
  assert.equal(
    subtitles([{}, { start: 400, end: 1000, local: { text: 'Hello' } }], 'local'),
    '1\n00:00:00,400 --> 00:00:01,000\nHello\n',
  );
});

test('only same-origin bounded crops are accepted, only public assets are served', async (t) => {
  let calls = 0;
  const server = buildServer(async (front, side) => {
    calls++;
    assert.equal(front.length, 8 * pixels);
    return { paths: [[]], views: side ? 2 : 1 };
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => {
    server.close();
    server.closeAllConnections();
  });
  const origin = 'http://127.0.0.1:' + server.address().port;
  const home = await fetch(origin);
  assert.equal(home.status, 200);
  assert.match(home.headers.get('permissions-policy'), /microphone=\(\)/);
  assert.match(home.headers.get('content-security-policy'), /connect-src 'self'/);
  assert.match(await home.text(), /Start camera/);
  for (const path of ['/package.json', '/server.js', '/models/tokens.json', '/read', '/unknown'])
    assert.equal((await fetch(origin + path)).status, 404);
  const send = (len, override = {}) =>
    fetch(origin + '/read', {
      method: 'POST',
      body: Buffer.alloc(len),
      headers: { origin, 'x-frames': '8', 'content-type': 'application/octet-stream', ...override },
    });
  const size = 8 * pixels;
  assert.equal((await send(size, { origin: 'https://example.org' })).status, 403);
  assert.equal((await send(size, { 'content-type': 'text/plain' })).status, 400);
  assert.equal((await send(size, { 'x-frames': String(maxFrames + 1) })).status, 400);
  assert.equal((await send(size - 1)).status, 400);
  assert.equal(calls, 0);
  assert.equal((await (await send(size)).json()).views, 1);
  assert.equal((await (await send(size * 2)).json()).views, 2);
  assert.equal(calls, 2);
});

test(
  'installed model runs entirely on CPU for one or two views',
  {
    skip: existsSync(modelPath('lipread_ctc.int8.onnx'))
      ? false
      : 'Run npm run setup to test the model',
  },
  async () => {
    const reader = await createReader();
    try {
      const input = Buffer.alloc(pixels * 16, 100);
      const one = await reader.read(input),
        two = await reader.read(input, input);
      assert.equal(one.views, 1);
      assert.equal(two.views, 2);
      assert.deepEqual(one.paths, two.paths);
      await assert.rejects(reader.read(Buffer.alloc(1)), /frame count/);
    } finally {
      await reader.close();
    }
  },
);

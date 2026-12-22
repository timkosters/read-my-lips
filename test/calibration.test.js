import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createHash } from 'node:crypto';
import { mkdtemp, chmod, readFile, readdir, stat, symlink, unlink, rmdir } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { Calibration, eligible } from '../advanced/calibration.js';
import { pixels } from '../reader.js';
import { buildServer } from '../server.js';
import { streamResult, reviewed, change } from '../public/review.js';

const clip = (n, views = 1) => {
  const b = Buffer.alloc(pixels * 24 * views);
  for (let i = 0; i < views; i++) b[i * 24 * pixels] = n + i * 100 + 1;
  return Buffer.concat([b, b]);
};
const weights = Buffer.from('test-only');
const testProfile = () => {
  const score = { lines: 8, words: 50, before: 9, after: 5, partial: 0, approved: true };
  return {
    encoder: weights.toString('base64'),
    report: {
      version: 1,
      encoder: createHash('sha256').update(weights).digest('hex'),
      views: {
        front: {
          quick: { ...score, live: score },
          practice: { ...score, lines: 20 },
          motion: false,
        },
      },
    },
  };
};

async function serve(t, state) {
  const server = buildServer(() => {
    throw Error('Basic should not run');
  }, state);
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => {
    server.close();
    server.closeAllConnections();
  });
  const origin = 'http://127.0.0.1:' + server.address().port;
  return (path, body, headers = {}) =>
    fetch(origin + path, {
      method: 'POST',
      headers: { origin, 'X-Read-My-Lips': '1', ...headers },
      body,
    });
}

test('calibration APIs require the local origin, exact revisions and bounded inputs', async (t) => {
  const state = new Calibration('deep');
  const post = await serve(t, state);
  assert.equal((await post('/session', null, { origin: 'https://example.org' })).status, 403);
  assert.equal((await post('/session', null, { 'X-Read-My-Lips': '0' })).status, 403);
  for (const path of [
    '/profile.json',
    '/advanced/prompts.json',
    '/advanced/worker.py',
    '/models/flare.safetensors',
  ]) {
    assert.equal((await post(path)).status, 404);
  }
  const headers = {
    'content-type': 'application/octet-stream',
    'x-index': '0',
    'x-revision': '0',
    'x-frames': '24',
    'x-live-frames': '24',
  };
  assert.equal((await post('/clip', clip(1), { ...headers, 'x-frames': '23' })).status, 400);
  assert.equal((await post('/clip', Buffer.alloc(48 * pixels), headers)).status, 422);
  assert.equal((await post('/clip', clip(0), headers)).status, 200);
  assert.equal((await post('/clip', clip(2), headers)).status, 409);
  assert.equal(
    (await post('/clip', clip(0), { ...headers, 'x-index': '1', 'x-revision': '1' })).status,
    422,
  );
  assert.equal(
    (await post('/clip', clip(3, 2), { ...headers, 'x-index': '1', 'x-revision': '1' })).status,
    409,
  );
  const progress = await (await post('/session')).json();
  assert.equal(progress.index, 1);
  assert.equal(progress.clips, undefined);
  assert.equal(
    (await post('/profile', null, { 'x-revision': '1', 'x-action': 'train', 'x-reader': 'deep' }))
      .status,
    409,
  );
  assert.equal(
    (await post('/profile', null, { 'x-revision': '1', 'x-action': 'undo' })).status,
    200,
  );
  assert.equal(state.clips.length, 0);
  assert.equal((await post('/read', clip(0), { ...headers, 'x-reader': 'unknown' })).status, 400);
});

test('drafts stay in RAM, saving is explicit, profile survives restart, forgetting removes it', async (t) => {
  const home = await mkdtemp(join(tmpdir(), 'reader-test-'));
  const file = join(home, '.read-my-lips', 'profile.json');
  const trainer = async (mode, clips, progress) => {
    assert.equal(mode, 'quick');
    assert.equal(clips.length, 28);
    progress('folds', 5, 20);
    return testProfile();
  };
  const state = await new Calibration('quick', { home, trainer }).initialize();
  t.after(() => state.close());
  for (let i = 0; i < 28; i++) assert.equal(state.record(clip(i), 24, 1, i, 24), 200);
  const first = state.clips[0].data;
  assert.equal(await state.action('train', 28, 'quick'), 200);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(state.clips.length, 0);
  assert.ok(first.every((x) => !x));
  assert.ok(eligible(state.status().candidate));
  assert.ok(!JSON.stringify(state.status()).includes(weights.toString('base64')));
  assert.deepEqual(await readdir(home), []);
  assert.equal(await state.action('save', state.revision), 200);
  assert.equal((await stat(file)).mode & 0o777, 0o600);
  const resume = await new Calibration('quick', { home }).initialize();
  assert.ok(eligible(resume.status().profile));
  assert.equal(resume.status().candidate, null);
  assert.equal(await resume.action('forget', resume.revision), 200);
  assert.deepEqual(await readdir(join(home, '.read-my-lips')), []);
  // Do not follow a profile link to another file.
  await symlink(new URL('../package.json', import.meta.url), file);
  const link = await new Calibration('quick', { home }).initialize();
  assert.ok(link.invalid && !link.profile);
  await unlink(file);
  await chmod(join(home, '.read-my-lips'), 0o755);
  const openDir = await new Calibration('quick', { home }).initialize();
  assert.ok(openDir.invalid);
  await rmdir(join(home, '.read-my-lips'));
  await rmdir(home);
});

test('unapproved settings cannot overwrite a working profile or become active', async () => {
  const c = new Calibration('quick');
  c.candidate = testProfile();
  c.candidate.report.views.front.quick.approved = false;
  assert.equal(await c.action('save', 0), 409);
  assert.equal(c.profile, undefined);
  c.close();
});

test('cancelling an active fit clears clips and ignores a late training result', async () => {
  let complete;
  const c = new Calibration('quick', {
    trainer: () => new Promise((resolve) => (complete = resolve)),
  });
  for (let i = 0; i < 28; i++) c.record(clip(i), 24, 1, i, 24);
  await c.action('train', 28, 'quick');
  assert.equal(await c.action('undo', c.revision), 409);
  assert.equal(await c.action('discard', c.revision), 200);
  complete(testProfile());
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(c.status().candidate, null);
  assert.equal(c.status().progress, null);
  assert.equal(c.status().index, 0);
  c.close();
});

test('quick results reach the screen before deep results and only the final reading is selected', async (t) => {
  const path = (t) => [{ text: t, at: 120 }];
  const quick = { paths: [path('mark')], review: path('park'), views: 1 };
  const deep = { ...quick, quick: quick.review, review: path('bark'), deep: true };
  let release;
  const gate = new Promise((resolve) => (release = resolve));
  class Stub {
    constructor(mode) {
      this.mode = mode;
    }
    async read(data, n, options, interim) {
      assert.equal(data.length, 24 * pixels);
      assert.equal(n, 24);
      assert.equal(options.preview, false);
      interim(quick);
      await gate;
      return deep;
    }
    stop() {}
  }
  const post = await serve(t, new Calibration('deep', { Reader: Stub }));
  const res = await post('/read', clip(1).subarray(0, pixels * 24), {
    'x-frames': '24',
    'x-reader': 'deep',
    'content-type': 'application/octet-stream',
  });
  assert.equal(res.status, 200);
  let seen = false;
  const result = await streamResult(res.body, (v) => {
    assert.deepEqual(v, quick);
    seen = true;
    release();
  });
  assert.ok(seen);
  assert.deepEqual(result, deep);
  const reading = reviewed(result, { start: 0, origin: 0, end: 500 });
  assert.equal(reading.text, 'Bark');
  assert.equal(reading.raw, 'Mark');
  assert.equal(change(reading.quick, reading.text), 'Park → Bark');
  assert.equal(change('go to the park', 'go to the park'), '');
});

test('28 distinct public prompts have a separate test split', async () => {
  const { practice, check } = JSON.parse(
    await readFile(new URL('../advanced/prompts.json', import.meta.url), 'utf8'),
  );
  assert.equal(practice.length, 20);
  assert.equal(check.length, 8);
  assert.equal(new Set(practice.concat(check)).size, 28);
  assert.ok(check.join(' ').split(/\s+/).length >= 40);
});

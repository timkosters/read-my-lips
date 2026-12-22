import { createHash, randomUUID } from 'node:crypto';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { constants, readFileSync } from 'node:fs';
import { lstat, mkdir, open, rename, unlink, writeFile } from 'node:fs/promises';
import { train, Worker } from './process.js';
import { pixels } from '../reader.js';

const { practice, check } = JSON.parse(
  readFileSync(new URL('./prompts.json', import.meta.url), 'utf8'),
);
const prompts = practice.concat(check);
const digest = (data) => createHash('sha256').update(data).digest('hex');
const validMetric = (m, n) =>
  m?.lines === n &&
  Number.isSafeInteger(m.words) &&
  m.words >= 40 &&
  ['before', 'after', 'partial'].every((k) => Number.isSafeInteger(m[k]) && m[k] >= 0);
export function eligible(result) {
  return Object.values(result?.views ?? {}).some((v) => v.quick?.approved || v.deep?.approved);
}

// Only numerical metrics and per-view availability can leave this module.
// Never echo an arbitrary local file, private profile, or a captured frame.
function summary(profile) {
  if (!profile) return null;
  const { report } = profile;
  if (report.version !== 1) throw Error('Unsupported profile');
  for (const name of ['encoder', 'motion']) {
    if (name === 'motion' && !report.motion) continue;
    const bytes = Buffer.from(profile[name], 'base64');
    if (bytes.length > 150000 || digest(bytes) !== report[name]) throw Error('Invalid weights');
  }
  const views = {};
  for (const view of ['front', 'pair']) {
    const entry = report.views[view];
    if (!entry && view === 'pair') continue;
    const result = { motion: entry.motion === true };
    if (result.motion && !report.motion) throw Error('Missing motion weights');
    for (const mode of ['practice', 'quick', 'deep']) {
      const m = entry[mode];
      if (!m && mode === 'deep') continue;
      if (!validMetric(m, mode === 'practice' ? 20 : 8)) throw Error('Invalid evaluation');
      const { lines, words, before, after, partial } = m;
      result[mode] = { lines, words, before, after, partial, approved: m.approved === true };
      if (mode !== 'practice') {
        if (!validMetric(m.live, 8) || m.live.words !== words)
          throw Error('Invalid live evaluation');
        const { before: base, after: tuned, partial: missed } = m.live;
        result[mode].live = { before: base, after: tuned, partial: missed };
      }
    }
    views[view] = result;
  }
  return { views };
}

export class Calibration {
  constructor(mode, { home = homedir(), trainer = train, Reader = Worker } = {}) {
    this.mode = mode;
    this.dir = join(home, '.read-my-lips');
    this.file = join(this.dir, 'profile.json');
    this.clips = [];
    this.trainer = trainer;
    this.Reader = Reader;
    this.revision = 0;
  }
  async initialize() {
    if (this.mode === 'basic') return this;
    try {
      await this.checkDir();
      const file = await open(
        this.file,
        constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK,
      );
      try {
        const st = await file.stat();
        if (!st.isFile() || st.size > 300000 || st.uid !== process.getuid() || st.mode & 0o077)
          throw Error();
        const saved = JSON.parse(await file.readFile('utf8'));
        if (!eligible(summary(saved))) throw Error();
        this.profile = saved;
      } finally {
        await file.close();
      }
    } catch (error) {
      if (error.code !== 'ENOENT') this.invalid = true;
    }
    return this;
  }
  async checkDir() {
    const st = await lstat(this.dir);
    if (!st.isDirectory() || st.uid !== process.getuid() || st.mode & 0o077)
      throw Error('Private folder required');
  }
  supports(mode) {
    return mode !== 'basic' && this.mode !== 'basic' && (mode === 'quick' || mode === this.mode);
  }
  status() {
    const index = this.clips.length;
    return {
      mode: this.mode,
      revision: this.revision,
      invalid: Boolean(this.invalid),
      profile: summary(this.profile),
      candidate: summary(this.candidate),
      progress: this.progress || null,
      failed: Boolean(this.failed),
      index,
      practice: practice.length,
      total: prompts.length,
      prompt: prompts[index] ?? null,
      views: this.clips[0]?.views ?? null,
    };
  }
  record(data, frames, views, index, live) {
    if (
      this.mode === 'basic' ||
      this.task ||
      this.candidate ||
      index !== this.clips.length ||
      index >= prompts.length
    )
      return 409;
    if (
      ![frames, live].every((n) => Number.isInteger(n) && n >= 24 && n <= 206) ||
      ![1, 2].includes(views) ||
      data.length !== (frames + live) * views * pixels
    )
      return 400;
    if (index && views !== this.clips[0].views) return 409;
    const hashes = [];
    let at = 0;
    for (const count of [frames, live]) {
      const group = [];
      for (let k = 0; k < views; k++) {
        const stream = data.subarray(at, at + count * pixels);
        at += count * pixels;
        if (stream.subarray(pixels).equals(stream.subarray(0, -pixels))) return 422;
        const id = digest(stream);
        if (group.includes(id) || this.clips.some((c) => c.hashes.includes(id))) return 422;
        group.push(id);
      }
      hashes.push(...group);
    }
    this.clips.push({ data, frames, live, views, hashes });
    this.revision++;
    this.failed = false;
    this.expire();
    return 200;
  }
  expire() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.discard(), 30 * 60000);
    this.timer.unref();
  }
  clearClips() {
    for (const c of this.clips) c.data.fill(0);
    this.clips = [];
  }
  discard() {
    this.task?.abort();
    this.task = null;
    this.progress = null;
    this.failed = false;
    this.clearClips();
    this.candidate = null;
    this.revision++;
    clearTimeout(this.timer);
  }
  begin(mode) {
    clearTimeout(this.timer);
    this.worker?.stop();
    this.failed = false;
    this.progress = { stage: 'loading', count: 0, total: 1 };
    const task = (this.task = new AbortController());
    const progress = (stage, count, total) => {
      if (this.task !== task) return;
      if (
        !['loading', 'encode', 'folds', 'fit', 'check'].includes(stage) ||
        !Number.isInteger(count) ||
        !Number.isInteger(total) ||
        count < 0 ||
        count > total ||
        total > 20
      )
        throw Error('Invalid progress');
      this.progress = { stage, count, total };
    };
    this.trainer(mode, this.clips, progress, task.signal)
      .then((profile) => {
        if (this.task !== task) return;
        summary(profile);
        this.candidate = profile;
        this.clearClips();
      })
      .catch(() => {
        if (this.task === task) this.failed = true;
      })
      .finally(() => {
        if (this.task !== task) return;
        this.task = null;
        this.progress = null;
        this.revision++;
        this.expire();
      });
  }
  async action(command, revision, mode) {
    if (this.mode === 'basic' || revision !== this.revision) return 409;
    if (command === 'discard') {
      this.discard();
      return 200;
    }
    if (this.task) return 409;
    if (command === 'undo' && this.clips.length) {
      this.clips.pop().data.fill(0);
      this.failed = false;
      this.expire();
    } else if (command === 'train' && this.supports(mode) && this.clips.length === prompts.length) {
      this.begin(mode);
    } else if (command === 'save' && eligible(summary(this.candidate))) {
      await mkdir(this.dir, { mode: 0o700, recursive: true });
      await this.checkDir();
      const tmp = join(this.dir, randomUUID() + '.tmp');
      const selected = this.candidate;
      try {
        await writeFile(tmp, JSON.stringify(selected), { flag: 'wx', mode: 0o600 });
        await rename(tmp, this.file);
      } finally {
        await unlink(tmp).catch(() => {});
      }
      this.worker?.stop();
      this.profile = selected;
      this.invalid = false;
      this.discard();
      return 200;
    } else if (command === 'forget' && (this.profile || this.invalid)) {
      await this.checkDir();
      try {
        await unlink(this.file);
      } catch (e) {
        if (e.code !== 'ENOENT') throw e;
      }
      this.worker?.stop();
      this.profile = null;
      this.invalid = false;
    } else return 409;
    this.revision++;
    return 200;
  }
  async warm(mode, personal) {
    if (!this.supports(mode) || this.task) throw Error('Unavailable reader');
    const custom = Boolean(personal && this.profile);
    if (this.worker?.mode !== mode || this.custom !== custom || this.worker?.closed) {
      this.worker?.stop();
      this.custom = custom;
      this.worker = new this.Reader(mode, custom ? this.profile : null);
    }
    await this.worker.ready;
    return this.worker;
  }
  close() {
    this.discard();
    this.worker?.stop();
  }
}

import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { python, root } from './assets.js';
import { pixels } from '../reader.js';

function launch(script, mode) {
  const env = {
    PYTHONNOUSERSITE: '1',
    HF_HUB_OFFLINE: '1',
    TOKENIZERS_PARALLELISM: 'false',
    OMP_NUM_THREADS: '2',
  };
  for (const name of ['PATH', 'HOME', 'TMPDIR', 'LANG'])
    if (process.env[name]) env[name] = process.env[name];
  return spawn(python, ['-B', '-u', 'advanced/' + script + '.py', mode], {
    cwd: root,
    env,
    stdio: ['pipe', 'pipe', 'ignore'],
  });
}

export class Worker {
  constructor(mode, profile) {
    this.mode = mode;
    this.child = launch('worker', mode);
    this.child.once('error', () => this.stop());
    this.child.once('exit', () => this.stop());
    this.child.stdin.on('error', () => this.stop());
    createInterface({ input: this.child.stdout }).on('line', (line) => {
      if (!this.pending) return;
      try {
        const data = JSON.parse(line);
        if (data.interim) return this.pending.interim?.(data.interim);
        const result = data[this.pending.key];
        if (!result) return this.stop();
        clearTimeout(this.timeout);
        this.pending.resolve(result);
        this.pending = null;
        this.timeout = setTimeout(() => this.stop(), 300000);
        this.timeout.unref();
      } catch {
        this.stop();
      }
    });
    this.ready = this.waitFor('ready');
    const bytes = Buffer.from(profile ? JSON.stringify(profile) : '');
    const size = Buffer.alloc(4);
    size.writeUInt32LE(bytes.length);
    this.child.stdin.write(size);
    if (bytes.length) this.child.stdin.write(bytes);
  }
  waitFor(key, interim) {
    if (this.closed || this.pending) throw Error('Local reader unavailable');
    clearTimeout(this.timeout);
    this.timeout = setTimeout(() => this.stop(), 90000);
    return new Promise((resolve, reject) => {
      this.pending = { key, interim, resolve, reject };
    });
  }
  async read(data, frames, options, interim) {
    await this.ready;
    const response = this.waitFor('result', interim);
    const header = Buffer.alloc(8);
    header.writeUInt32LE(frames);
    header.writeUInt16LE(options.views, 4);
    header.writeUInt16LE(
      Number(options.preview) + (this.mode === 'deep' ? 2 : 0) + (options.personal ? 4 : 0),
      6,
    );
    this.child.stdin.write(header);
    this.child.stdin.write(data);
    return response;
  }
  stop() {
    if (this.closed) return;
    this.closed = true;
    clearTimeout(this.timeout);
    this.pending?.reject(Error('Local reader stopped'));
    this.pending = null;
    this.child.stdin.destroy();
    this.child.kill();
  }
}

// Never forward training stdout to the browser. It includes the proposed
// numerical profile, which is private even though it contains no video.
export function train(mode, clips, progress, signal) {
  return new Promise((resolve, reject) => {
    const child = launch('train', mode);
    let result;
    const fail = () => {
      child.kill();
      reject(Error('Training interrupted'));
    };
    const timer = setTimeout(fail, 3600000);
    signal.addEventListener('abort', fail, { once: true });
    child.once('error', fail);
    child.stdin.on('error', fail);
    createInterface({ input: child.stdout }).on('line', (line) => {
      try {
        if (line.length > 300050) throw Error();
        const event = JSON.parse(line);
        if (event.profile) result = event.profile;
        else progress(event.stage, event.count, event.total);
      } catch {
        fail();
      }
    });
    child.once('close', (code) => {
      signal.removeEventListener('abort', fail);
      clearTimeout(timer);
      if (!signal.aborted && code === 0 && result) resolve(result);
      else reject(Error('Training unavailable'));
    });
    for (const { frames, live, views, data } of clips) {
      let at = 0;
      for (const n of [frames, live]) {
        const header = Buffer.alloc(8);
        header.writeUInt32LE(n);
        header.writeUInt32LE(views, 4);
        child.stdin.write(header);
        const end = at + n * views * pixels;
        child.stdin.write(data.subarray(at, end));
        at = end;
      }
    }
    child.stdin.end();
  });
}

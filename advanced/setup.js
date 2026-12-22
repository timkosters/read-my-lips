import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { rename, mkdir, rm } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { download, digest, modelPath } from '../setup.js';
import { root, python, personal, deep } from './assets.js';

const withDeep = process.argv[2] === 'deep';
if (process.platform !== 'darwin' || process.arch !== 'arm64')
  throw Error(
    'Local MLX review requires an Apple Silicon Mac with native arm64 Node. Use npm run setup for the CPU reader.',
  );
const options = { cwd: root, stdio: 'inherit' };
try {
  execFileSync('uv', ['--version'], options);
} catch {
  throw Error('Install uv first (https://docs.astral.sh/uv/). Then retry the setup command.');
}
console.log('Noncommercial research only. Model sources and terms are in README.md.');
if (withDeep) console.log('Includes FLARE and FLARE-LLM (CC BY-NC 4.0).');
await download({ extra: true });
if (!existsSync(python)) execFileSync('uv', ['venv', '--python', '3.12', '.venv'], options);
execFileSync(
  'uv',
  ['pip', 'install', '--python', python, '-r', 'advanced/requirements.txt'],
  options,
);

async function fetchChecked(url, path, sha) {
  if ((await digest(path)) === sha) return;
  await mkdir(dirname(path), { recursive: true });
  const tmp = path + '.' + randomUUID() + '.part';
  try {
    execFileSync(
      'curl',
      [
        '--disable',
        '--proto',
        '=https',
        '--proto-redir',
        '=https',
        '--retry',
        '3',
        '--connect-timeout',
        '30',
        '--max-time',
        '7200',
        '-fsSL',
        url,
        '-o',
        tmp,
      ],
      options,
    );
    if ((await digest(tmp)) !== sha) throw Error('Model checksum mismatch. Retry setup.');
    await rename(tmp, path);
  } finally {
    await rm(tmp, { force: true });
  }
}

for (const item of [...personal, ...(withDeep ? deep : [])]) {
  const path = modelPath(item.name);
  if ((await digest(path)) === item.sha) continue;
  console.log('Preparing ' + item.name);
  if (!item.convert) {
    await fetchChecked(item.url, path, item.sha);
    continue;
  }
  const source = modelPath(item.source);
  await fetchChecked(item.url, source, item.input);
  const tmp = path + '.' + randomUUID() + '.part';
  try {
    execFileSync(python, ['-B', join(root, 'advanced', item.convert), source, tmp], options);
    if ((await digest(tmp)) !== item.sha)
      throw Error('Conversion did not match the expected weights for ' + item.name);
    await rename(tmp, path);
  } finally {
    await rm(tmp, { force: true });
  }
}
execFileSync(
  python,
  ['-B', '-c', 'import mlx.core as mx; print("MLX ready:", mx.default_device())'],
  options,
);
console.log('Verified the model files. Run npm start.');

// Read My Lips · local research demo. Node.js 22+, npm, curl, recent Chrome.
// In the extracted folder, run these commands in order:
//   npm ci --ignore-scripts
//   npm run setup
//   npm test
//   npm start
// Open http://127.0.0.1:4321 in Chrome. Use Ctrl+C to stop the server.
// MediaPipe tracks face geometry. Auto-AVSR reads silent mouth crops.
// For optional local language review and calibration see the setup commands in README.md.
// https://github.com/mpc001/auto_avsr
// https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
// Review the model card before downloading. These weights are limited to
// noncommercial research. This sample includes no model files.
import { createHash, randomUUID } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdir, rename, rm } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';

const card = 'https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx';
const checkpoint = card + '/resolve/9359b251b8d9b8e2d63bada99013bb92eee3b087/';
const mediaPipe =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/';
const assets = [
  [
    'face_landmarker.task',
    mediaPipe,
    '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff',
  ],
  ['tokens.json', checkpoint, '97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c'],
  [
    'lipread_ctc.int8.onnx',
    checkpoint,
    'da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b',
  ],
];
const local = dirname(fileURLToPath(import.meta.url));
export function modelPath(name) {
  return resolve(local, 'models', name);
}

export async function digest(path) {
  const hash = createHash('sha256');
  try {
    for await (const chunk of createReadStream(path)) hash.update(chunk);
    return hash.digest('hex');
  } catch (e) {
    if (e.code === 'ENOENT') return null;
    throw e;
  }
}

export async function verifyModels() {
  for (const [name, , expected] of assets) {
    if ((await digest(modelPath(name))) !== expected) {
      throw Error(
        'Missing or unverified ' +
          name +
          '. For noncommercial research run npm run setup. Terms at ' +
          card,
      );
    }
  }
}

export async function download({ extra = false } = {}) {
  console.log('Fetching public model files (~207 MB) for noncommercial research only.\n' + card);
  await mkdir(modelPath('.'), { recursive: true });
  for (const [name, base, expected] of assets) {
    const path = modelPath(name);
    if ((await digest(path)) === expected) continue;
    const tmp = path + '.' + randomUUID() + '.part';
    try {
      console.log('Downloading ' + name);
      execFileSync(
        'curl',
        [
          '--disable',
          '--proto',
          '=https',
          '--proto-redir',
          '=https',
          '--retry',
          '2',
          '--max-time',
          '300',
          '-fsSL',
          base + name,
          '-o',
          tmp,
        ],
        { stdio: 'inherit' },
      );
      if ((await digest(tmp)) !== expected) throw Error('Checksum mismatch for ' + name);
      await rename(tmp, path);
    } finally {
      await rm(tmp, { force: true });
    }
  }
  await verifyModels();
  if (!extra) console.log('All three files verified. Run npm start.');
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await download();
}

import { readFile } from 'node:fs/promises';
import { search } from './decode.js';
import { modelPath, verifyModels } from './setup.js';

export const pixels = 88 * 88;
export const maxFrames = 210;

// A second view can rescue an occluded lip edge, but can also be noisy.
// Only combine aligned frames. The front view carries most of the weight.
export function fuse(front, side) {
  if (side.length !== front.length) throw Error('Mismatched views');
  for (let i = 0; i < front.length; i++) front[i] = 0.8 * front[i] + 0.2 * side[i];
  return front;
}

export async function createReader() {
  await verifyModels();
  process.env.ORT_DISABLE_TELEMETRY = '1';
  const ort = await import('onnxruntime-node');
  const labels = JSON.parse(await readFile(modelPath('tokens.json'), 'utf8'));
  const session = await ort.InferenceSession.create(modelPath('lipread_ctc.int8.onnx'), {
    executionProviders: ['cpu'],
    intraOpNumThreads: 4,
    interOpNumThreads: 1,
    graphOptimizationLevel: 'all',
    enableCpuMemArena: false,
    enableMemPattern: false,
  });

  async function scores(bytes) {
    const n = bytes.length / pixels;
    if (!Number.isInteger(n) || n < 1 || n > maxFrames) throw Error('Unexpected frame count');
    const data = Float32Array.from(bytes, (x) => (x / 255 - 0.421) / 0.165);
    const video = new ort.Tensor('float32', data, [1, 1, n, 88, 88]);
    let log_probs;
    try {
      ({ log_probs } = await session.run({ video }, ['log_probs']));
      if (log_probs.data.length !== n * labels.length) throw Error('Unexpected model output');
      return log_probs.data.slice();
    } finally {
      video.dispose();
      log_probs?.dispose();
    }
  }

  async function read(front, side) {
    const data = await scores(front);
    if (side) fuse(data, await scores(side));
    return { paths: search(data, labels), views: side ? 2 : 1 };
  }
  return { read, close: () => session.release() };
}

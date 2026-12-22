import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { modelPath, digest } from '../setup.js';

export const root = fileURLToPath(new URL('../', import.meta.url));
export const python = fileURLToPath(new URL('../.venv/bin/python', import.meta.url));
const hf = (name, revision) => 'https://huggingface.co/' + name + '/resolve/' + revision + '/';
const flare = hf('Anony94/FLARE-checkpoints', '6187ad650dc1786a8efc8b6bfbee37bbf62c4b2e');
const labels =
  'https://raw.githubusercontent.com/jxzhanggg/FLARE/7c8f76c788a01f9270a3badfd2eeab45a979c44a/flare/data_demo/';

const vocabularyDigest = 'a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf';
function qwen(size, revision, config, weights) {
  const name = 'Qwen2.5-' + size + 'B-4bit';
  const base = hf('mlx-community/' + name, revision);
  return [
    ['config.json', config],
    ['model.safetensors', weights],
    ['tokenizer.json', vocabularyDigest],
  ].map(([file, sha]) => ({ name: name + '/' + file, url: base + file, sha }));
}

// The downloaded Torch checkpoints and converted tensors are checked separately.
// An installed reader only needs the conversion output, never the source pickle.
export const personal = [
  {
    name: 'unigram5000.model',
    url: 'https://raw.githubusercontent.com/mpc001/auto_avsr/182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram/unigram5000.model',
    sha: '2c1d648ccf5fdce6612ecbea2ffbd1cab5aabc90458781186175c3911c4bdb1e',
  },
  {
    name: 'visual-mlx.safetensors',
    sha: '8dc0716231c391975a6341b99fc7f6151e1a5d8edc0cf7fca6f061e43e9a2b46',
    convert: 'metal_prepare.py',
    source: 'auto-full.pth',
    input: 'e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3',
    url: hf('Amanvir/LRS3_V_WER19.1', 'c0b413f56b164565865a63f00774ee55a9738cc5') + 'model.pth',
  },
  ...qwen(
    '0.5',
    '8b4323d7cf06a376179d6eb5358ed1c66902529a',
    'b449f86f2a2f6a36d10d7c4c92e4ecea0efbaadb1aaa415a0e5005eacbd0d4d8',
    'f12df4ce5d791cef82d4679abbb666128db18d864b5cdbf11c2ceaf58c6a49ea',
  ),
];
export const deep = [
  {
    name: 'dict.wrd.txt',
    sha: 'aa0e4c431a21162c1c89f79416209a05219546afb63b6847ea3a26bce155ba4e',
    url: labels + 'tsv_merge_face_lip_dataset/dict.wrd.txt',
  },
  {
    name: 'spm_unigram1000.model',
    sha: '2a9036f4b50ae0de2a430fc3e9b1e87891e3ecbf56935496e824d9efe032056a',
    url: labels + 'bpe_model/spm_unigram1000.model',
  },
  {
    name: 'flare.safetensors',
    sha: 'c9b9e4ecd937b88485f1665e02030246506017b99524324d369a5d816f3301da',
    convert: 'flare_prepare.py',
    source: 'flare-large.pt',
    input: 'ceaaf364ab47cda05dddc05dc109752cede57c989d7f9481b765e29e227cbf25',
    url: flare + 'exp_22_2_large/finetuned/checkpoints/checkpoint_last.pt',
  },
  {
    name: 'flare-llm.safetensors',
    sha: '6ddddb890e99323c303dac3cbc88653a96c696cfb3b6e8209e0fe250b7cfafa5',
    convert: 'expert_prepare.py',
    source: 'flare-llm.pt',
    input: '412a92e1591a5365f53f3e968c83925b4a97b0cc9c8846690736b58dffe0c4c4',
    url: flare + 'lipreading_exp_2_large_face_lip_s2/checkpoints/checkpoint_4_60000.pt',
  },
  ...qwen(
    '7',
    'fd815ff0a73b38d0fb29c00a57cca80fe778462c',
    '1a6b1197aa7aa82dba3bb5bcbc181973c14dbe98a4e659977ced12b4d48ae4e7',
    '7a2b362810f9ef98971aff4e2aa2c7bf3f881dec59b299e3909e72e51c5f14a9',
  ),
];

async function verified(group) {
  for (const { name, sha } of group) if ((await digest(modelPath(name))) !== sha) return false;
  return true;
}
export async function installedMode() {
  if (
    process.platform !== 'darwin' ||
    process.arch !== 'arm64' ||
    !existsSync(python) ||
    !(await verified(personal))
  )
    return 'basic';
  return (await verified(deep)) ? 'deep' : 'quick';
}

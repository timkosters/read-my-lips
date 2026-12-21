// CTC prefix search: accumulate the probability of different frame alignments
// for the same token sequence, keeping blank and nonblank endings separate.
// A representative path supplies approximate word times for overlapping windows.
const low = -Infinity;
function sum(a, b) {
  if (a === low) return b;
  if (b === low) return a;
  return Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
}
function candidates(data, offset, n) {
  const top = [];
  for (let i = 2; i < n - 1; i++) {
    const prob = data[offset + i];
    if (prob < -11 || (top.length >= 10 && prob <= top.at(-1).prob)) continue;
    let j = top.length;
    while (j && top[j - 1].prob < prob) j--;
    top.splice(j, 0, { id: i, prob });
    if (top.length > 10) top.pop();
  }
  return top;
}
function toWords(tokens, labels) {
  const words = [];
  for (const { id, t } of tokens) {
    const piece = labels[id];
    if (!words.length || piece.startsWith('▁')) words.push({ text: '', at: t * 40 });
    const w = words.at(-1);
    w.text += piece.replaceAll('▁', '').toLowerCase();
  }
  return words.filter((w) => w.text).map((w) => ({ ...w, text: w.text.replace(/^i\b/, 'I') }));
}
export function search(data, labels, bonus = 0, withTokens = false) {
  const n = labels.length;
  let beam = [{ key: '', tokens: [], blank: 0, spoken: low, score: 0 }];
  for (let offset = 0; offset < data.length; offset += n) {
    const t = offset / n;
    const next = new Map(),
      options = candidates(data, offset, n);
    function append(path, key, id, blank, prob) {
      if (!Number.isFinite(prob)) return;
      let dst = next.get(key);
      if (!dst) {
        dst = { key, tokens: null, best: low, blank: low, spoken: low };
        next.set(key, dst);
      }
      const field = blank ? 'blank' : 'spoken';
      dst[field] = sum(dst[field], prob);
      if (prob > dst.best) {
        dst.best = prob;
        dst.tokens = id === null ? path.tokens : [...path.tokens, { id, t }];
      }
    }
    for (const path of beam) {
      const final = path.tokens.at(-1)?.id;
      append(path, path.key, null, true, path.score + data[offset]);
      if (final != null) append(path, path.key, null, false, path.spoken + data[offset + final]);
      for (const { id, prob } of options) {
        const from = id === final ? path.blank : path.score;
        // Apply a small fitted token insertion bonus only on new emissions.
        append(path, path.key + ',' + id, id, false, from + prob + bonus);
      }
    }
    beam = [...next.values()];
    for (const path of beam) path.score = sum(path.blank, path.spoken);
    beam.sort((a, b) => b.score - a.score);
    beam = beam.slice(0, 12);
  }
  const seen = new Set(),
    paths = [];
  for (const b of beam) {
    if (b.score < beam[0].score - 4) break;
    const words = toWords(b.tokens, labels);
    const text = words.map((w) => w.text).join(' ');
    if (!seen.has(text)) {
      seen.add(text);
      paths.push(withTokens ? { words, tokens: b.tokens, score: b.score } : words);
    }
    if (paths.length === 6) break;
  }
  return paths.length ? paths : withTokens ? [{ words: [], tokens: [], score: low }] : [[]];
}

import { motion, trimReading } from './core.js';

// Retain the quieter movements near either edge of a prompted recording.
// The ordinary Phrases window is tested independently on the same line.
export function wholeLine(frames) {
  let prior = 0;
  const moving = frames.map((f, i) => {
    while (prior + 1 < i && frames[prior + 1].t <= f.t - 120) prior++;
    return Math.max(motion(f, frames[prior]), motion(f, frames[i - 1])) > 0.015;
  });
  const first = moving.indexOf(true);
  if (first < 0) return [];
  const last = moving.lastIndexOf(true);
  return frames.filter((f) => f.t >= frames[first].t - 420 && f.t <= frames[last].t + 280);
}

export async function session(path = '/session', headers = {}, body) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'X-Read-My-Lips': '1', ...headers },
    body,
    signal: AbortSignal.timeout(path === '/warm' ? 95000 : 12000),
  });
  if (!res.ok) {
    const err = Error('Local request failed');
    err.code = res.status;
    throw err;
  }
  return res.json();
}

export function modeHeaders(take) {
  return { 'X-Reader': take.mode, 'X-Personal': take.personal ? '1' : '0' };
}

export async function streamResult(body, show) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let text = '',
    result;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      text += value;
      const lines = text.split('\n');
      text = lines.pop();
      for (const line of lines) {
        const data = JSON.parse(line);
        if (data.error) throw Error('Reader failed');
        if (data.interim) show(data.interim);
        if (data.result) result = data.result;
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (!result || text.trim()) throw Error('Incomplete review');
  return result;
}

export async function readClip(body, frames, take, preview, show) {
  const response = await fetch('/read', {
    method: 'POST',
    body,
    signal: AbortSignal.timeout(95000),
    headers: {
      'Content-Type': 'application/octet-stream',
      'X-Frames': String(frames),
      ...modeHeaders(take),
      'X-Preview': preview ? '1' : '0',
    },
  });
  if (!response.ok) throw Error('Reader failed');
  if (take.mode === 'basic') return response.json();
  return streamResult(response.body, show);
}

export function reviewed(result, range, previous) {
  const raw = trimReading(result, range, previous);
  if (!result.review) return raw;
  const selected = trimReading(
    { paths: [result.review, ...(result.alternatives || []), ...result.paths] },
    range,
    previous,
  );
  const quick = result.quick ? trimReading({ paths: [result.quick] }, range, previous) : null;
  return {
    ...selected,
    raw: raw.text,
    quick: quick?.text,
    mode: result.deep ? 'Deep' : 'Quick',
    adapted: result.adapted,
    motion: result.motion,
    candidates: result.candidates,
    ms: Math.round(result.computeMs),
  };
}

export function describe(reading) {
  if (!reading.mode) return '';
  const parts = [reading.mode + ' review'];
  if (reading.adapted) parts.push(reading.motion ? 'Personal + motion' : 'Personal');
  else parts.push('General');
  parts.push(reading.candidates + ' candidates', reading.ms + ' ms');
  return parts.join(' · ');
}

export function change(before, after) {
  if (!before || !after || before === after) return '';
  const a = before.split(' '),
    b = after.split(' ');
  let start = 0;
  while (start < Math.min(a.length, b.length) && a[start].toLowerCase() === b[start].toLowerCase())
    start++;
  while (
    a.length > start &&
    b.length > start &&
    a.at(-1).toLowerCase() === b.at(-1).toLowerCase()
  ) {
    a.pop();
    b.pop();
  }
  if (start === a.length && start === b.length) return '';
  return (a.slice(start).join(' ') || '…') + ' → ' + (b.slice(start).join(' ') || '…');
}

import { cameraStream, stopCamera, loadTracker, Tracker, encode, clearBuffers } from './camera.js';
import { Scope, paintTrace } from './analysis.js';
import { Phrases, defaults, trimReading, stamp, subtitles, draftTail } from './core.js';
import { secondary } from './second.js';
import { align } from './sync.js';

const el = (id) => document.getElementById(id);
const video = el('camera'),
  overlay = el('trace'),
  caption = el('caption');
const toggle = el('toggle'),
  save = el('save'),
  side = secondary();
const entries = el('entries'),
  message = el('message');
let active,
  lines = [];

function showCaption(text = '', tail = 0) {
  const words = text.split(/\s+/).slice(-14);
  const fixed = Math.max(0, words.length - tail);
  el('stable').textContent = words.slice(0, fixed).join(' ');
  el('draft').textContent =
    fixed < words.length ? (fixed ? ' ' : '') + words.slice(fixed).join(' ') : '';
  caption.hidden = !text;
}

function append(range, reading, views, ms) {
  if (!reading.text) return;
  lines.push({ start: range.start, end: range.end, local: { text: reading.text } });
  const row = document.createElement('article');
  const time = document.createElement('time');
  time.textContent = stamp(range.start) + (views === 2 ? ' · Two views' : '');
  row.append(time, document.createTextNode(reading.text));
  entries.append(row);
  entries.scrollTop = entries.scrollHeight;
  el('empty').hidden = true;
  el('stats').textContent =
    'Last read · ' + ms + ' ms   /   ' + (views === 2 ? 'Both cameras' : 'Front camera');
  save.disabled = false;
}

// Serialize model calls. Fast displays may drop a provisional reading, never
// an already queued final one. A newer phrase invalidates stale previews.
function pipeline(take) {
  let pending = 0,
    chain = Promise.resolve(),
    previous,
    lastDraft = '';
  let newest = 0;
  function queue(frames, range, final) {
    if (!final && pending) return false;
    const front = encode(frames);
    const sideFrames = final && side.active ? align(frames, side.pair(frames)) : [];
    const body = sideFrames.length ? new Uint8Array(front.length * 2) : front;
    if (sideFrames.length) {
      body.set(front);
      body.set(encode(sideFrames), front.length);
    }
    const ticket = ++newest;
    pending++;
    chain = chain
      .then(async () => {
        if (!final && (ticket !== newest || take.stopped)) return;
        const t = performance.now();
        const response = await fetch('/read', {
          method: 'POST',
          body,
          signal: AbortSignal.timeout(20000),
          headers: {
            'Content-Type': 'application/octet-stream',
            'X-Frames': String(front.length / 7744),
          },
        });
        if (!response.ok) throw Error('Reader failed');
        const result = await response.json();
        const ms = Math.round(performance.now() - t);
        const reading = trimReading(result, range, previous);
        if (final) {
          append(range, reading, result.views, ms);
          previous = range.more ? reading.words : undefined;
          lastDraft = '';
          if (!take.stopped && ticket === newest) showCaption(reading.text);
        } else if (ticket === newest && !take.stopped) {
          take.phrases.observe(range, reading.text);
          const tail = draftTail(reading.text, lastDraft, reading.choices[1] || reading.text);
          showCaption(reading.text, tail);
          lastDraft = reading.text;
        }
      })
      .catch(() => {
        if (final) take.lost++;
        message.textContent = 'A reading failed. Check that the local server is still running.';
      })
      .finally(() => {
        pending--;
      });
    return true;
  }
  return {
    phrases: new Phrases(
      (f, r) => queue(f, r, true),
      (f, r) => queue(f, r, false),
      { ...defaults, accelerated: true, waitForClosure: true, longHistory: true },
    ),
    drained: () => chain,
  };
}

function frame(take, now) {
  if (active !== take || take.stopped) return;
  try {
    const t = Math.max(0, now - take.begin);
    const { frame: f, xy, hint, span, aperture } = take.tracker.read(video, t);
    const fps = take.scope.update(f, t, xy);
    if (f) {
      take.phrases.add(f);
      if (el('mesh').checked) {
        el('crop').getContext('2d').putImageData(f.pixels, 0, -28);
        el('gap').textContent = 'Gap ' + Math.round(aperture);
        el('width').textContent = 'Width ' + Math.round(span);
      }
    } else take.phrases.lose(t);
    const trace = el('mesh').checked;
    overlay.hidden = !trace;
    el('scope').hidden = !trace || !f;
    if (trace) paintTrace(overlay, video, xy, take.scope.history, t, caption);
    const state = hint || (take.phrases.active ? 'Reading' : 'Ready');
    el('state').textContent = state + (fps ? ' · ' + fps + ' fps' : '');
    el('clock').textContent = stamp(t);
    take.tick = video.requestVideoFrameCallback((next) => frame(take, next));
  } catch {
    stop('The video feed stopped. Try restarting the camera.');
  }
}

async function start() {
  const take = { controller: new AbortController(), stopped: false, lost: 0 };
  active = take;
  const { signal } = take.controller;
  toggle.textContent = 'Cancel';
  el('dual').disabled = true;
  el('state').textContent = 'Loading';
  message.textContent = 'Preparing the local face tracker…';
  try {
    if (!navigator.mediaDevices || !video.requestVideoFrameCallback)
      return stop('Use a recent version of Chrome at the local address printed by npm start.');
    await loadTracker();
    if (signal.aborted) return;
    message.textContent = 'Allow camera access in your browser.';
    const stream = await cameraStream(signal);
    if (signal.aborted) {
      stopCamera(stream);
      return;
    }
    take.stream = stream;
    stream.getVideoTracks()[0].onended = () => {
      if (active === take) stop('The camera disconnected.');
    };
    video.srcObject = stream;
    await video.play();
    if (signal.aborted) return;
    const single = 'Violet words can change. Pause to finish a line.';
    message.textContent = single;
    if (el('dual').checked) {
      message.textContent = 'Opening a second camera…';
      try {
        await side.open(stream, signal);
        if (signal.aborted) return;
        message.textContent =
          'Live drafts use the front camera. Completed lines use both views when they align.';
      } catch {
        if (signal.aborted) return;
        side.close();
        message.textContent = 'Second camera unavailable. Continuing with the front camera.';
      }
    }
    lines = [];
    save.disabled = true;
    entries.replaceChildren(el('empty'));
    el('empty').hidden = false;
    el('stats').textContent = 'Check the words before sharing. Similar movements can look alike.';
    video.hidden = false;
    el('intro').hidden = true;
    el('stage').classList.add('live');
    toggle.classList.add('stop');
    toggle.textContent = 'Stop';
    take.begin = performance.now();
    take.tracker = new Tracker();
    take.scope = new Scope(el('plot'));
    Object.assign(take, pipeline(take));
    side.start(take.begin, () => {
      message.textContent = 'Second camera disconnected. Front view is active.';
    });
    take.tick = video.requestVideoFrameCallback((now) => frame(take, now));
  } catch (e) {
    if (!signal.aborted)
      stop(
        e.name === 'CameraInUse'
          ? e.message
          : e.name === 'NotAllowedError'
            ? 'Camera access was blocked. Allow it in the site settings and retry.'
            : 'Camera setup failed. Check your webcam, browser and local model files.',
      );
  }
}

async function stop(reason) {
  const take = active;
  if (!take || take.stopped) return;
  take.stopped = true;
  toggle.disabled = true;
  take.controller.abort();
  if (take.tick != null) video.cancelVideoFrameCallback(take.tick);
  stopCamera(take.stream);
  video.srcObject = null;
  video.hidden = true;
  try {
    take.phrases?.finish();
  } catch {
    take.lost++;
  }
  side.close();
  clearBuffers();
  for (const canvas of [overlay, el('plot'), el('crop')]) {
    canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  }
  overlay.hidden = true;
  el('scope').hidden = true;
  showCaption();
  el('stage').classList.remove('live');
  el('intro').hidden = false;
  el('state').textContent = 'Camera off';
  el('headline').textContent = 'Finishing…';
  toggle.textContent = 'Finishing…';
  toggle.classList.remove('stop');
  await take.drained?.();
  el('headline').textContent = lines.length ? 'Take complete.' : 'Speak silently.';
  toggle.textContent = lines.length ? 'New take' : 'Start camera';
  message.textContent =
    reason ||
    (take.lost
      ? 'Some lines could not be read. Check your local server.'
      : lines.length
        ? 'Camera off. Save the subtitles before starting another take.'
        : 'Camera off. Center your face and try a full sentence with good lighting.');
  active = null;
  toggle.disabled = false;
  el('dual').disabled = false;
}

toggle.addEventListener('click', () => (active ? stop() : start()));
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stop('Camera stopped when this tab was hidden.');
});
window.addEventListener('pagehide', () => stop());
save.addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(
    new Blob([subtitles(lines, 'local')], { type: 'text/plain;charset=utf-8' }),
  );
  a.download = 'read-my-lips.srt';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
});

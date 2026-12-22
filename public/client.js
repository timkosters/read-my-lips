import { cameraStream, stopCamera, loadTracker, Tracker, encode, clearBuffers } from './camera.js';
import { Scope, paintTrace } from './analysis.js';
import { Phrases, defaults, stamp, subtitles, draftTail } from './core.js';
import { readClip, session, modeHeaders, reviewed, change, describe } from './review.js';
import { configureCalibration } from './calibrate.js';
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

const settings = configureCalibration();
function showReview(reading, waiting = false) {
  const badge = el('review');
  badge.hidden = !reading?.mode;
  badge.textContent = reading ? describe(reading) + (waiting ? ' · Checking…' : '') : '';
}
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
  if (reading.mode) {
    const detail = document.createElement('details');
    const heading = document.createElement('summary');
    heading.textContent = describe(reading);
    detail.append(heading);
    for (const [name, text] of [
      ['Visual', reading.raw],
      ['Quick review', reading.quick],
    ]) {
      if (!text) continue;
      const version = document.createElement('p');
      version.textContent = name + ' · ' + text;
      detail.append(version);
    }
    row.append(detail);
    const diff =
      change(reading.quick || reading.raw, reading.text) || change(reading.raw, reading.text);
    if (diff) {
      const edit = document.createElement('small');
      edit.textContent = diff;
      row.append(edit);
    }
  }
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
  let newest = 0,
    settled;
  function queue(frames, range, final) {
    if (!final && pending) return false;
    const front = encode(frames);
    const count = front.length / 7744;
    const advanced = take.mode !== 'basic';
    if (advanced && count < 8) return false;
    const complete = final || Boolean(range.settled && advanced);
    const sideFrames = complete && side.active ? align(frames, side.pair(frames)) : [];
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
        const interim = (data) => {
          if (!take.stopped && ticket === newest) {
            const guess = reviewed(data, range, previous);
            showReview(guess, true);
            showCaption(guess.text, 1);
          }
        };
        // A natural pause may have already delivered this exact window.
        // Reuse it only if *both* cameras still supply identical bytes.
        const reuse =
          final &&
          settled?.origin === range.origin &&
          settled.end === range.end &&
          settled.body.length === body.length &&
          settled.body.every((b, i) => body[i] === b);
        let result, ms;
        if (reuse) {
          ({ result, ms } = settled);
        } else {
          try {
            result = await readClip(body, count, take, !complete, interim);
          } catch (e) {
            if (!advanced) throw e;
            message.textContent = 'Review unavailable. Using Basic for this take.';
            take.mode = 'basic';
            take.fallback = true;
            result = await readClip(body, count, take, !complete, interim);
          }
          ms = Math.round(performance.now() - t);
        }
        settled =
          range.settled && advanced
            ? { origin: range.origin, end: range.end, body, result, ms }
            : null;
        const reading = reviewed(result, range, previous);
        if (!take.stopped && ticket === newest) showReview(reading);
        if (complete && take.mode === 'deep' && !result.deep) {
          message.textContent = 'Deep review could not verify this line. Showing Quick review.';
        }
        if (final) {
          append(range, reading, result.views, ms);
          previous = range.more ? reading.words : undefined;
          lastDraft = '';
          if (!take.stopped && ticket === newest) showCaption(reading.text);
        } else if (ticket === newest && !take.stopped) {
          take.phrases.observe(range, reading.text);
          const tail = draftTail(
            reading.text,
            lastDraft,
            reading.choices[1] || reading.text,
            reading.raw || reading.text,
          );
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
  const take = {
    controller: new AbortController(),
    stopped: false,
    lost: 0,
    mode: el('reader').value,
    personal: el('personal').checked,
  };
  settings.lock(true);
  active = take;
  const { signal } = take.controller;
  toggle.textContent = 'Cancel';
  el('dual').disabled = true;
  el('state').textContent = 'Loading';
  message.textContent = 'Preparing the local face tracker…';
  try {
    if (!navigator.mediaDevices || !video.requestVideoFrameCallback)
      return stop('Use a recent version of Chrome at the local address printed by npm start.');
    if (take.mode !== 'basic') {
      message.textContent =
        'Loading ' + (take.mode === 'deep' ? 'Deep' : 'Quick') + ' review locally…';
      try {
        await session('/warm', modeHeaders(take));
      } catch {
        if (!signal.aborted)
          stop(
            'Could not load the selected model. Try Basic, or rerun the setup command and restart the server.',
          );
        return;
      }
      if (signal.aborted) return;
    }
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
  showReview();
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
    (take.fallback
      ? 'Camera off. Review was unavailable. Basic captions were used for part of this take.'
      : take.lost
        ? 'Some lines could not be read. Check your local server.'
        : lines.length
          ? 'Camera off. Save the subtitles before starting another take.'
          : 'Camera off. Center your face and try a full sentence with good lighting.');
  active = null;
  toggle.disabled = false;
  el('dual').disabled = false;
  settings.lock(false);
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

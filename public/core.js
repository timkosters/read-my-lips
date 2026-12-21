// Timings are milliseconds on the captured video timeline, independent of inference latency.
export function sample(frames, fps) {
  if (!frames.length) return [];
  let i = 0;
  const result = [];
  for (let t = frames[0].t; t <= frames.at(-1).t + 0.01; t += 1000 / fps) {
    while (i < frames.length - 1 && Math.abs(frames[i + 1].t - t) < Math.abs(frames[i].t - t)) i++;
    result.push(frames[i]);
  }
  return result;
}

export const defaults = { motion: 0.031, pause: 1250, zoom: 1 };
export function motion(frame, prev) {
  if (!prev) return 0;
  return Math.max(Math.abs(frame.gap - prev.gap), Math.abs(frame.width - prev.width) * 0.72);
}
export class Phrases {
  constructor(emit, preview, profile = defaults) {
    this.emit = emit;
    this.preview = preview;
    this.profile = profile;
    this.reset();
  }
  reset() {
    this.settled = null;
    this.history = [];
    this.frames = [];
    this.active = false;
    this.lastPreviewEnd = null;
    this.lastMotion = -Infinity;
    this.previewAt = 0;
    this.hits = 0;
    this.continuation = false;
    this.group = null;
    this.start = null;
  }
  // Retain a short thinking pause after an unfinished clause. Do not carry an
  // old preview into another line, even when the camera temporarily loses the face.
  observe(range, text) {
    if (range.start !== this.start || range.group !== this.group) return;
    this.continuation =
      /\b(a|an|the|of|and|or|but|to|if|my|your|can|will|would|could|i|we|they|for|that|you|he|she|because|when|which|how|are|is|was|have|with|what|want|from|this)$/i.test(
        text.trim(),
      );
  }
  lose(t) {
    if (this.frames.length && t - this.frames.at(-1).t > 390) this.finish();
  }
  readyToReview(quiet, gap) {
    // A vowel can hold the lips open long enough to trigger a full review
    // in the middle of a word. Keep taking normal previews during the hold.
    // Only scheduling changes. Both reads still end at lastMotion + 280.
    return quiet >= 280 && (!this.profile.waitForClosure || gap <= 0.06 || quiet >= 480);
  }
  add(frame) {
    const { t, gap } = frame;
    this.lose(t);
    const prev = this.frames.findLast((p) => t - p.t >= 85);
    frame.delta = motion(frame, prev);
    this.frames.push(frame);
    if (!this.active && t - this.lastMotion > 210) this.hits = 0;
    if (frame.delta > this.profile.motion && Math.max(gap, prev?.gap || 0) > 0.02) {
      this.lastMotion = t;
      this.hits++;
    }
    if (!this.active) {
      this.frames = this.frames.filter((p) => p.t >= t - 420);
      if (this.hits >= 2) {
        this.active = true;
        this.start = this.group = this.frames[0].t;
        // The stored preroll can include 420 ms of stillness. Count observation
        // time from detected motion, then sample more often for the first word.
        this.previewAt = this.profile.accelerated ? t + 500 : this.start + 680;
      }
    }
    if (this.active) {
      const age = t - this.frames[0].t,
        quiet = t - this.lastMotion;
      // If a natural pause is developing at a rollover, let it finish.
      // Never send a second window containing only the old overlap and stillness.
      if (
        quiet >= this.profile.pause + (this.continuation ? 850 : 0) ||
        (age >= 7750 && quiet >= 500)
      )
        this.finish();
      else if (age >= 6900 && quiet < 500) this.advance(t);
      else if (
        this.profile.accelerated &&
        this.readyToReview(quiet, gap) &&
        this.settled !== this.lastMotion &&
        this.hits >= 3
      ) {
        const frames = this.frames.filter((f) => f.t <= this.lastMotion + 280);
        if (
          frames.length >= 8 &&
          this.preview(
            ...this.withHistory(frames, {
              ...this.range(frames.at(-1).t, false),
              settled: true,
              lastMotion: this.lastMotion,
            }),
          ) !== false
        )
          this.settled = this.lastMotion;
      } else if (
        t >= this.previewAt &&
        quiet < 470 &&
        this.hits >= 3 &&
        this.settled !== this.lastMotion
      ) {
        const quick = this.profile.accelerated;
        const held = quick && this.profile.waitForClosure && quiet >= 280;
        const frames = held
          ? this.frames.filter((f) => f.t <= this.lastMotion + 280)
          : this.frames.slice();
        const end = frames.at(-1).t;
        // A long vowel can span two preview ticks with exactly the same
        // capped frame. Repetition isn't independent evidence for a word.
        if (held && end === this.lastPreviewEnd) return frame.delta;
        const accepted = this.preview(frames, this.range(end, false));
        if (accepted !== false) this.lastPreviewEnd = end;
        // When another request is busy, the callback didn't submit this
        // frame. Retry with the newest frames instead of losing a full tick.
        if (!quick || !this.profile.waitForClosure || accepted !== false)
          this.previewAt = t + (quick ? (age < 1700 ? 155 : 240) : 380);
      }
    }
    return frame.delta;
  }
  range(end, more) {
    return { start: this.start, end, more, group: this.group, origin: this.frames[0].t };
  }
  get extended() {
    return this.profile.longHistory === true && this.profile.accelerated;
  }
  withHistory(frames, range) {
    // Give a completed clip extra past pixels without moving the seam,
    // delaying a draft or admitting any video from the previous utterance.
    if (!this.extended || !this.history.length) return [frames, range];
    const earliest = Math.max(range.group, range.start - 2520, frames.at(-1).t - 7960);
    const prefix = this.history.filter((f) => f.t >= earliest && f.t < frames[0].t);
    if (!prefix.length) return [frames, range];
    return [prefix.concat(frames), { ...range, origin: prefix[0].t }];
  }
  advance(t) {
    // Pick the lowest-motion seam in a short band, with visual context to
    // either side. It never starts a new transcript paragraph.
    const tail = this.frames.filter((f) => t - f.t >= 650 && t - f.t <= 1390);
    if (!tail.length) return this.finish();
    const cost = (f) => f.delta + f.gap * 0.18 + Math.abs(t - f.t - 1000) * 0.00004;
    const cut = tail.reduce((a, b) => (cost(a) < cost(b) ? a : b)).t;
    const range = this.range(cut, true);
    const full = this.frames;
    const delivery = this.withHistory(full, range);
    this.frames = full.filter((f) => f.t >= cut - 1100);
    this.history = this.extended
      ? full.filter((f) => f.t >= cut - 2520 && f.t < this.frames[0].t)
      : [];
    this.start = cut;
    this.lastPreviewEnd = null;
    this.continuation = false;
    this.previewAt = t + 180;
    this.emit(...delivery);
  }
  finish() {
    const frames = this.frames.filter((f) => f.t <= this.lastMotion + 280);
    const end = frames.at(-1)?.t;
    const valid =
      this.active &&
      this.lastMotion > this.start &&
      this.hits >= 3 &&
      frames.length >= 8 &&
      end - this.start >= (this.start === this.group ? 340 : 60);
    const delivery = valid
      ? this.withHistory(frames, { ...this.range(end, false), lastMotion: this.lastMotion })
      : null;
    this.reset();
    if (delivery) this.emit(...delivery);
  }
}

export const sentence = (words) =>
  words
    .map((w) => w.text)
    .join(' ')
    .replace(/^./, (c) => c.toUpperCase());
export function trimReading(result, range, previous) {
  if (!result.paths) return result;
  const cut = (words) => {
    const timed = words.map((w) => ({ ...w, at: range.origin + w.at }));
    const from = range.start;
    let first = timed.findIndex((w) => w.at >= from);
    if (first < 0) first = timed.length;
    // Anchor to the last detected word when it reappears in the overlap.
    // Its timestamp can shift between passes. Keep intentional repetitions.
    const anchor = previous?.at(-1);
    if (anchor && anchor.at > from - 950) {
      let nearest = -1,
        dist = 190;
      for (let i = 0; i < timed.length; i++) {
        const d = Math.abs(timed[i].at - anchor.at);
        if (d < dist && timed[i].text === anchor.text) {
          nearest = i;
          dist = d;
        }
      }
      if (nearest >= 0) first = nearest + 1;
    }
    return timed.slice(first).filter((w) => !range.more || w.at < range.end);
  };
  const words = cut(result.paths[0]);
  const choices = [...new Set(result.paths.map((path) => sentence(cut(path))).filter(Boolean))];
  return { words, text: sentence(words), choices };
}
// Only a visual cue. A guess remains revisable even after it agrees with
// a previous frame and another path through the decoder. A spelling change
// or dropped word invalidates agreement from that position onwards.
export function draftTail(text, previous, alternative, primary = text) {
  const clean = (s) =>
    s?.match(/\S+/g)?.map((w) =>
      w
        .toLowerCase()
        .replaceAll('’', "'")
        .replace(/[^a-z0-9']/g, ''),
    ) || [];
  const current = clean(text);
  const paths = [previous, alternative, primary].map(clean);
  const until = current.findIndex((w, i) => !w || paths.some((path) => path[i] !== w));
  return until < 0 ? 0 : current.length - until;
}
export function stamp(ms, subtitle = false) {
  const n = Math.max(0, Math.round(ms));
  const pad = (i) => String(i).padStart(2, '0');
  const mmss = pad(Math.floor(n / 60000) % 60) + ':' + pad(Math.floor(n / 1000) % 60);
  if (!subtitle && n >= 3600000) return pad(Math.floor(n / 3600000)) + ':' + mmss;
  return subtitle
    ? pad(Math.floor(n / 3600000)) + ':' + mmss + ',' + String(n % 1000).padStart(3, '0')
    : mmss;
}
export function subtitles(takes, key) {
  return takes
    .filter((x) => x[key]?.text)
    .map((x, i) =>
      [i + 1, stamp(x.start, true) + ' --> ' + stamp(x.end, true), x[key].text, ''].join('\n'),
    )
    .join('\n');
}

// Coordinates are normalized once, in the camera's native orientation. CSS
// mirrors the preview and its canvas together. Model input stays unflipped.
let mesh, contours, lips, lipNodes;
export function configure(Face) {
  const pairs = (names) =>
    names.flatMap((key) =>
      Face['FACE_LANDMARKS_' + key].map(({ start, end }) => [2 * start, 2 * end]),
    );
  mesh = pairs(['TESSELATION']).filter(([a, b]) => a < b);
  contours = pairs([
    'FACE_OVAL',
    'LEFT_EYE',
    'RIGHT_EYE',
    'LEFT_EYEBROW',
    'RIGHT_EYEBROW',
    'LEFT_IRIS',
    'RIGHT_IRIS',
  ]);
  lips = pairs(['LIPS']);
  lipNodes = [...new Set(lips.flat())];
}
export function geometry(points) {
  const xy = new Uint16Array(points.length * 2);
  for (let i = 0; i < points.length; i++) {
    xy[i * 2] = Math.round(65535 * Math.min(1, Math.max(0, points[i].x)));
    xy[i * 2 + 1] = Math.round(65535 * Math.min(1, Math.max(0, points[i].y)));
  }
  return xy;
}
const reducedMotion = globalThis.matchMedia?.('(prefers-reduced-motion: reduce)');
const channels = [
  ['Lips', '#ffb399', [13, 14, 61, 291]],
  ['Cheeks', '#92ffea', [205, 425]],
  ['Jaw', '#d8baff', [152]],
];
const historyMs = 1500;

// Express points relative to the eye corners. Translation, in-plane rotation
// and scale should not drive the plots. Head turns can still affect them.
function basis(xy, w, h) {
  const left = xy[66],
    top = xy[67],
    dx = (xy[526] - left) * w,
    dy = (xy[527] - top) * h;
  const d = dx * dx + dy * dy;
  if (!d) return null;
  return (i) => {
    const x = (xy[i] - left) * w,
      y = (xy[i + 1] - top) * h;
    return [(dx * x + dy * y) / d, (dx * y - dy * x) / d];
  };
}
function upperBound(log, t) {
  let lo = 0,
    hi = log.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (log[mid].t <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
// Shared by live, scrubbing and export. Never use later frames or reach
// through missing tracking data, even on a backwards seek.
export function motionProfile(log, t, w, h) {
  const end = upperBound(log, t);
  let start = end;
  while (
    start > 0 &&
    log[start - 1].xy &&
    log[start - 1].t >= t - historyMs - 200 &&
    (start === end ? t : log[start].t) - log[start - 1].t < 160
  )
    start--;
  const frames = [];
  let prev = 0;
  for (let i = start; i < end; i++) {
    const sample = log[i],
      point = basis(sample.xy, w, h);
    if (!point) {
      frames.length = prev = 0;
      continue;
    }
    while (prev + 1 < frames.length && frames[prev + 1].t <= sample.t - 85) prev++;
    const old = frames[prev];
    const values =
      old && sample.t - old.t >= 85
        ? channels.map(([, , ids]) => {
            let delta = 0;
            for (const id of ids) {
              const [a, b] = point(id * 2),
                [c, d] = old.point(id * 2);
              delta += Math.hypot(a - c, b - d);
            }
            return delta / ids.length;
          })
        : null;
    frames.push({ t: sample.t, point, values });
  }
  return frames.filter((f) => f.t >= t - historyMs);
}

function lipHistory(ctx, frames, t, mirror) {
  // Stabilize the center, but keep width, aperture and asymmetry intact.
  const echoes = reducedMotion?.matches ? [0] : [270, 180, 90, 0];
  // Fit the union of the shapes so a wide opening never clips and the
  // contour trail keeps its relative motion at the same magnification.
  const shapes = [];
  let mag = 202;
  for (const offset of echoes) {
    const frame = frames.findLast((f) => f.t <= t - offset);
    if (!frame) continue;
    const point = frame.point;
    const [a, b] = point(122),
      [c, d] = point(582);
    const coords = new Map();
    for (const i of lipNodes) {
      const [u, v] = point(i),
        x = (u - (a + c) / 2) * (mirror ? -1 : 1),
        y = v - (b + d) / 2;
      mag = Math.min(mag, 63 / Math.max(0.01, Math.abs(x)), 32 / Math.max(0.01, Math.abs(y)));
      coords.set(i, [x, y]);
    }
    shapes.push({ coords, offset });
  }
  for (const { coords, offset } of shapes) {
    const px = (i) => {
      const [x, y] = coords.get(i);
      return [76 + x * mag, 60 + y * mag];
    };
    ctx.beginPath();
    for (const [i, j] of lips) {
      ctx.moveTo(...px(i));
      ctx.lineTo(...px(j));
    }
    ctx.lineWidth = offset ? 1 : 1.35;
    ctx.strokeStyle = offset ? 'rgba(194,164,255,' + (0.5 - offset / 800) + ')' : '#ffb399';
    ctx.stroke();
    if (!offset) {
      ctx.fillStyle = '#fff7e9';
      for (const i of lipNodes) {
        ctx.beginPath();
        ctx.arc(...px(i), 1.3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}
function motionLines(ctx, frames, t) {
  channels.forEach(([label, color], j) => {
    const base = 43 + j * 22;
    ctx.fillStyle = color;
    ctx.fillText(label, 11, base - 3);
    ctx.beginPath();
    let x, y;
    for (const f of frames) {
      if (!f.values) continue;
      x = 141 - ((t - f.t) * 81) / historyMs;
      y = base - 16 * Math.min(1, f.values[j] * 10);
      ctx.lineTo(x, y);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    if (x !== undefined) {
      ctx.beginPath();
      ctx.arc(x, y, 2.3, 0, 2 * Math.PI);
      ctx.fill();
    }
  });
}
function instruments(
  ctx,
  frames,
  w,
  h,
  x,
  y,
  { t, mirror, scale = 1, screenW = w, screenH = h, caption },
) {
  if (!frames.length) return;
  // Work in visible CSS pixels, including both cover cropping and contain
  // letterboxing. Undo the preview mirror for type and time axes only.
  const W = Math.min(screenW, w * scale),
    H = Math.min(screenH, h * scale);
  if (W < 490 || H < 265) return;
  const unit = Math.min(1.35, Math.max(0.82, W / 900)),
    width = 152 * unit,
    height = 98 * unit;
  const dx = (w * scale - W) / 2,
    dy = (h * scale - H) / 2,
    inset = Math.max(12, W * 0.024);
  const X = (id) => (mirror ? w - x(id * 2) : x(id * 2)) * scale - dx,
    Y = (id) => y(id * 2) * scale - dy;
  const left = Math.min(X(234), X(454)),
    right = Math.max(X(234), X(454));
  let low = !caption ? Math.max(55, w * 0.065) : 70,
    high = H - (mirror ? 105 : 32);
  if (caption && !caption.hidden) {
    const top = caption.offsetTop - (screenH - H) / 2;
    if (caption.classList.contains('above')) low = Math.max(low, top + caption.offsetHeight + 10);
    else high = Math.min(high, top - 10);
  }
  if (high - low < height) return;
  // If the head moves off center, place both instruments on the open
  // side when there is vertical space. Keep the face and subtitles clear.
  const required = width + inset + 9;
  const stacked =
    high - low >= 2 * height + 12 &&
    Math.min(left, W - right) < required &&
    Math.max(left, W - right) >= required;
  const total = stacked ? 2 * height + 12 : height;
  const top = Math.min(high - total, Math.max(low, H * 0.45 - total / 2));
  ctx.save();
  if (mirror) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
  }
  ctx.scale(1 / scale, 1 / scale);
  ctx.translate(dx, dy);
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  for (const lip of [true, false]) {
    const onLeft = stacked ? left > W - right : lip;
    const space = onLeft ? left : W - right;
    if (space < required) continue;
    const sx = onLeft ? inset : W - inset - width,
      sy = top + (stacked && lip ? height + 12 : 0);
    const near = onLeft !== !!mirror;
    const id = lip ? (near ? 61 : 291) : near ? 205 : 425;
    const ax = X(id),
      ay = Y(id);
    const tone = lip ? '#ffb399' : '#92ffea';
    const edge = onLeft ? sx + width : sx,
      mid = sy + height * 0.55;
    ctx.save();
    ctx.globalAlpha = Math.min(1, (space - required) / 12);
    ctx.beginPath();
    ctx.moveTo(edge, mid);
    ctx.lineTo(edge + (ax - edge) * 0.32, mid);
    ctx.lineTo(ax + (edge - ax) * 0.22, ay);
    ctx.lineTo(ax, ay);
    ctx.lineWidth = 2.3;
    ctx.strokeStyle = '#17132555';
    ctx.stroke();
    ctx.strokeStyle = tone;
    ctx.lineWidth = 0.95;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(ax, ay, 4 * unit, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.translate(sx, sy);
    ctx.scale(unit, unit);
    ctx.beginPath();
    ctx.roundRect(0, 0, 152, 98, 12);
    ctx.fillStyle = 'rgba(11,13,27,.79)';
    ctx.fill();
    ctx.strokeStyle = tone + '88';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.clip();
    ctx.font = '600 11px ui-monospace,monospace';
    ctx.fillStyle = '#fbfaff';
    ctx.fillText(lip ? 'LIP CONTOUR' : 'MOTION', 11, 14);
    ctx.fillStyle = tone;
    ctx.font = '11px ui-monospace,monospace';
    ctx.textAlign = 'right';
    ctx.fillText(lip ? lipNodes.length + ' pts' : '1.5 s', 141, 14);
    ctx.textAlign = 'left';
    ctx.beginPath();
    for (let i = 0; i <= 6; i++) {
      const col = lip ? 10 + i * 22 : 60 + i * 13.5;
      ctx.moveTo(col, 28);
      ctx.lineTo(col, 91);
    }
    for (let i = 0; i <= 3; i++) {
      const line = lip ? 28 + 21 * i : 21 + 22 * i;
      ctx.moveTo(lip ? 10 : 60, line);
      ctx.lineTo(142, line);
    }
    ctx.lineWidth = 0.7;
    ctx.strokeStyle = '#dad9ff36';
    ctx.stroke();
    if (lip) {
      ctx.beginPath();
      ctx.rect(6, 24, 140, 72);
      ctx.clip();
      lipHistory(ctx, frames, t, mirror);
    } else motionLines(ctx, frames, t);
    ctx.restore();
  }
  ctx.restore();
}

export function draw(ctx, xy, w, h, options = {}) {
  if (!xy || !mesh) return;
  ctx.save();
  const x = (i) => (xy[i] * w) / 65535,
    y = (i) => (xy[i + 1] * h) / 65535;
  const span = Math.max(12, Math.abs(x(2 * 291) - x(2 * 61)));
  const u = Math.min(2.4, Math.max(w / 1280, span / 100));
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  function edges(lines, color, width) {
    ctx.beginPath();
    for (const [a, b] of lines) {
      ctx.moveTo(x(a), y(a));
      ctx.lineTo(x(b), y(b));
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = width * u;
    ctx.stroke();
  }
  function dots(nodes, color, r) {
    ctx.beginPath();
    for (const n of nodes) {
      ctx.moveTo(x(n) + r * u, y(n));
      ctx.arc(x(n), y(n), r * u, 0, 2 * Math.PI);
    }
    ctx.fillStyle = color;
    ctx.fill();
  }
  const { t = 0, log = [] } = options;
  const frames = motionProfile(log, t, w, h);
  let color = 'rgba(172,225,255,0.35)';
  if (!reducedMotion?.matches) {
    // Decorative sweep over real triangles, synchronized to the video clock.
    const phase = (t % 3200) / 3200,
      top = y(20),
      chin = y(304);
    const sweep = top + (chin - top) * (phase * 1.42 - 0.21),
      band = Math.max(u * 20, Math.abs(chin - top) * 0.18);
    const g = ctx.createLinearGradient(0, sweep - band, 0, sweep + band);
    g.addColorStop(0, 'rgba(196,187,255,.28)');
    g.addColorStop(0.39, 'rgba(138,241,254,.53)');
    g.addColorStop(0.5, 'rgba(171,255,241,.92)');
    g.addColorStop(0.67, 'rgba(138,241,254,.42)');
    g.addColorStop(1, 'rgba(174,213,255,.26)');
    color = g;
  }
  edges(mesh, color, 1.05);
  const activity = frames.at(-1)?.values;
  // Double-track the lower jaw with short outward ticks following the oval.
  const jaw = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361,
    323, 454,
  ];
  ctx.beginPath();
  for (const [j, id] of jaw.entries()) {
    const i = id * 2,
      vx = x(i) - x(2),
      vy = y(i) - y(2),
      r = Math.max(1, Math.hypot(vx, vy));
    const len = u * (j % 5 === 0 ? 10 : 4);
    ctx.moveTo(x(i) + (vx / r) * 4 * u, y(i) + (vy / r) * 4 * u);
    ctx.lineTo(x(i) + (vx / r) * (4 * u + len), y(i) + (vy / r) * (4 * u + len));
  }
  ctx.strokeStyle = '#b6faedbd';
  ctx.lineWidth = u * 1.2;
  ctx.stroke();
  for (const [j, [, tone, ids]] of channels.entries()) {
    const amount = Math.min(1, (activity?.[j] || 0) * 10);
    ctx.strokeStyle = tone;
    ctx.lineWidth = u;
    for (const id of j === 0 ? [61, 291] : ids) {
      const i = id * 2;
      ctx.beginPath();
      ctx.arc(x(i), y(i), u * (4.5 + amount * 6), 0, 2 * Math.PI);
      ctx.stroke();
    }
  }
  edges(contours, 'rgba(229,220,255,0.70)', 1.0);
  dots(
    [33, 133, 263, 362, 1, 4, 168, 152, 234, 454, 10, 105, 334, 70, 300, 172, 397].map(
      (n) => n * 2,
    ),
    '#d6f4ff',
    1.8,
  );
  edges(lips, 'rgba(53,8,50,.64)', 3.6);
  edges(lips, '#ffab83', 1.9);
  dots(lipNodes, '#fff1df', 1.55);
  const ax = x(26),
    ay = y(26),
    bx = x(28),
    by = y(28);
  ctx.strokeStyle = '#92fff0';
  ctx.lineWidth = 1.4 * u;
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(bx, by);
  ctx.stroke();
  dots([26, 28, 122, 582], '#92fff0', 2.45);
  const cx = (x(122) + x(582)) / 2,
    cy = (ay + by) / 2;
  const rx = span * 0.83,
    ry = Math.max(span * 0.5, Math.abs(by - ay) * 1.25);
  ctx.strokeStyle = 'rgba(255,235,221,.9)';
  ctx.lineWidth = 1.4 * u;
  ctx.beginPath();
  for (const s of [-1, 1])
    for (const d of [-1, 1]) {
      ctx.moveTo(cx + s * rx, cy + d * (ry - 9 * u));
      ctx.lineTo(cx + s * rx, cy + d * ry);
      ctx.lineTo(cx + s * (rx - 9 * u), cy + d * ry);
    }
  ctx.stroke();
  instruments(ctx, frames, w, h, x, y, options);
  ctx.restore();
}
export function traceAt(log, t) {
  const lo = upperBound(log, t);
  const entry = log[lo - 1];
  return entry && t - entry.t < 120 ? entry.xy : null;
}
export function paintTrace(canvas, video, xy, log, t, caption) {
  // Keep type legible on low-resolution feeds without upscaling camera
  // pixels or changing the resolution seen by the reader.
  const density = video.videoWidth < 960 ? 2 : 1;
  const w = video.videoWidth * density,
    h = video.videoHeight * density;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  if (!xy || !w || !h) return;
  const mirror = !canvas.classList.contains('review'),
    screenW = canvas.clientWidth,
    screenH = canvas.clientHeight;
  const scale = (mirror ? Math.max : Math.min)(screenW / w, screenH / h);
  if (scale > 0) draw(ctx, xy, w, h, { log, t, mirror, scale, screenW, screenH, caption });
}
export class Scope {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.samples = [];
    this.times = [];
    this.history = [];
  }
  update(f, t, xy) {
    if (!xy) this.history.length = 0;
    else this.history.push({ t, xy });
    while (this.history[0]?.t < t - historyMs - 200) this.history.shift();
    this.samples.push({ t, gap: f?.gap || 0, width: f?.width || 0 });
    while (this.samples[0]?.t < t - 2200) this.samples.shift();
    this.times.push(t);
    while (this.times[0] < t - 1000) this.times.shift();
    const ctx = this.ctx,
      w = this.canvas.width,
      h = this.canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = '#ffffff2b';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= 4; i++) {
      ctx.moveTo(0, (i * h) / 4);
      ctx.lineTo(w, (i * h) / 4);
    }
    for (let i = 0; i <= 8; i++) {
      ctx.moveTo((i * w) / 8, 0);
      ctx.lineTo((i * w) / 8, h);
    }
    ctx.stroke();
    for (const [key, color] of [
      ['gap', '#ffb193'],
      ['width', '#cfbbff'],
    ]) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      let y;
      for (const d of this.samples) {
        const v = key === 'gap' ? d.gap / 0.5 : (d.width - 0.44) / 0.85;
        y = h - 4 - Math.max(0, Math.min(1, v)) * (h - 8);
        ctx.lineTo((1 - (t - d.t) / 2200) * (w - 5), y);
      }
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(w - 5, y, 4.5, 0, 2 * Math.PI);
      ctx.fill();
    }
    const dt = t - this.times[0];
    return dt > 350 ? Math.round((1000 * (this.times.length - 1)) / dt) : null;
  }
}

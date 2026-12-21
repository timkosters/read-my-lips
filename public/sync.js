// Both camera callbacks use the page's monotonic clock. Estimate the delay
// still introduced by the phone stream from the motion of the inner lips.
export function matchedView(front, source) {
  const off = { frames: [], lag: 0, score: 0 };
  if (front.length < 10 || source.length < 10) return off;
  const a = front[0].t,
    b = front.at(-1).t;
  const side = source.filter((f) => f.t >= a - 255 && f.t <= b + 255);
  if (side.length < 10 || b - a < 480) return off;
  let best = -Infinity,
    lag = 0,
    score = 0;
  for (let dt = -200; dt <= 200; dt += 20) {
    let i = 0,
      n = 0,
      x = 0,
      y = 0,
      xx = 0,
      yy = 0,
      xy = 0;
    for (const f of front) {
      const t = f.t + dt;
      while (i + 1 < side.length && Math.abs(side[i + 1].t - t) < Math.abs(side[i].t - t)) i++;
      const other = side[i];
      if (Math.abs(other.t - t) > 40) continue;
      const u = f.gap,
        v = other.gap;
      x += u;
      y += v;
      xx += u * u;
      yy += v * v;
      xy += u * v;
      n++;
    }
    if (n < Math.max(10, front.length * 0.72)) continue;
    const vx = xx / n - (x / n) ** 2,
      vy = yy / n - (y / n) ** 2;
    if (Math.min(vx, vy) < 0.000055) continue;
    const r = (xy / n - (x * y) / n / n) / Math.sqrt(vx * vy);
    const value = r - Math.abs(dt) * 0.00032;
    if (value > best) {
      best = value;
      score = r;
      lag = dt;
    }
  }
  const frames = side.filter((f) => f.t >= a + lag - 20 && f.t <= b + lag + 20);
  if (
    score < (b - a < 950 ? 0.72 : 0.55) ||
    frames.length < 10 ||
    Math.abs(frames[0].t - lag - a) > 145 ||
    Math.abs(frames.at(-1).t - lag - b) > 145 ||
    frames.some((f, i) => i > 0 && f.t - frames[i - 1].t > 170) ||
    frames.length / ((b - a) * 0.001) < 13
  )
    return off;
  return { frames, lag, score };
}

// Resample the matched camera to front timestamps before encoding both views.
export function align(front, match) {
  if (!match.frames.length) return [];
  let i = 0;
  const side = match.frames;
  return front.map(({ t }) => {
    const target = t + match.lag;
    while (i + 1 < side.length && Math.abs(side[i + 1].t - target) < Math.abs(side[i].t - target))
      i++;
    return { t, pixels: side[i].pixels };
  });
}

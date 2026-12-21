import { configure, geometry } from './analysis.js';
import { sample } from './core.js';
let landmarker;
export async function createDetector() {
  const { FaceLandmarker, FilesetResolver } = await import('/vision.mjs');
  configure(FaceLandmarker);
  const wasm = await FilesetResolver.forVisionTasks('/wasm', typeof document === 'undefined');
  return FaceLandmarker.createFromOptions(wasm, {
    baseOptions: { modelAssetPath: '/tracker.task', delegate: 'CPU' },
    runningMode: 'VIDEO',
    numFaces: 2,
    minFaceDetectionConfidence: 0.6,
    minFacePresenceConfidence: 0.6,
  });
}
export async function loadTracker() {
  landmarker ??= await createDetector();
}
export async function sideTracker() {
  // The second landmark pass can take almost a full display frame.
  // Drop stale work instead of allowing frames to queue behind the tracker.
  let worker,
    local,
    pending,
    timer,
    closed = false,
    busy = false;
  const fail = () => {
    clearTimeout(timer);
    worker?.terminate();
    worker = null;
    pending?.(null);
    pending = null;
  };
  const wait = (ms) =>
    new Promise((resolve) => {
      pending = resolve;
      timer = setTimeout(fail, ms);
    });
  if (globalThis.Worker && globalThis.VideoFrame && globalThis.OffscreenCanvas) {
    try {
      worker = new Worker('/tracking.js', { type: 'module' });
      worker.onerror = fail;
      worker.onmessageerror = fail;
      worker.onmessage = ({ data }) => {
        if (data.failed) return fail();
        clearTimeout(timer);
        pending?.(data.ready || data.result);
        pending = null;
      };
      await wait(5500);
    } catch {
      fail();
    }
  }
  if (!worker) local = new Tracker(await createDetector(), true);
  return {
    reset() {
      if (local) local.smooth = null;
      worker?.postMessage({ reset: true });
    },
    close() {
      closed = true;
      fail();
      local?.detector.close();
      local = null;
    },
    async read(video, t) {
      if (closed || busy) return {};
      busy = true;
      try {
        if (worker) {
          let image;
          try {
            image = new VideoFrame(video, { timestamp: Math.round(t * 1000) });
            const result = wait(850);
            worker.postMessage({ time: t, image }, [image]);
            const frame = await result;
            if (frame) return frame;
          } catch {
            image?.close();
            fail();
          }
        }
        if (closed) return {};
        if (!local) {
          const d = await createDetector();
          if (closed) {
            d.close();
            return {};
          }
          local = new Tracker(d, true);
          // A frame copied before initialization would have an old timestamp.
          return {};
        }
        return local.read(video, t);
      } finally {
        busy = false;
      }
    },
  };
}

// Two visible tabs could compete for a camera. Take an exclusive
// same-origin lock before starting capture.
const unlocks = new WeakMap();
export function stopCamera(stream) {
  if (!stream) return;
  stream.getTracks().forEach((t) => t.stop());
  unlocks.get(stream)?.();
  unlocks.delete(stream);
}
export async function cameraStream(signal) {
  if (!navigator.locks?.request) return openCamera(signal);
  return new Promise((resolve, reject) => {
    navigator.locks
      .request('read-my-lips-camera', { ifAvailable: true }, async (lock) => {
        if (!lock)
          throw new DOMException(
            'Another Read My Lips tab is using the camera. Stop that take first.',
            'CameraInUse',
          );
        // Permission prompts can outlive the dialog. Release the lock on
        // cancellation while openCamera still disposes of any late stream.
        const pending = openCamera(signal);
        let cancel;
        const aborted = new Promise((_, fail) => {
          cancel = () => fail(new DOMException('Camera setup stopped', 'AbortError'));
          if (signal?.aborted) cancel();
          else signal?.addEventListener('abort', cancel, { once: true });
        });
        const stream = await Promise.race([pending, aborted]).finally(() =>
          signal?.removeEventListener('abort', cancel),
        );
        return new Promise((release) => {
          unlocks.set(stream, release);
          stream.getVideoTracks()[0].addEventListener('ended', release, { once: true });
          resolve(stream);
        });
      })
      .catch(reject);
  });
}
async function openCamera(signal) {
  // The default device may be a Continuity Camera. Prefer the Studio Display,
  // then the laptop camera, and never select a Desk View device by name.
  const choose = (devices) =>
    devices.find((d) => d.kind === 'videoinput' && /^Studio Display Camera$/i.test(d.label)) ||
    devices.find(
      (d) =>
        d.kind === 'videoinput' &&
        !/desk view/i.test(d.label) &&
        /macbook|facetime hd|built.in/i.test(d.label),
    );
  const devices = () => navigator.mediaDevices.enumerateDevices().catch(() => []);
  let stream,
    cancelled = false;
  const release = () => stream?.getTracks().forEach((t) => t.stop());
  function cancel() {
    cancelled = true;
    release();
  }
  function hidden() {
    if (document.hidden) cancel();
  }
  function check() {
    if (document.hidden || cancelled || signal?.aborted)
      throw new DOMException('Camera setup stopped', 'AbortError');
  }
  async function open(device) {
    check();
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        ...(device?.deviceId
          ? { deviceId: { exact: device.deviceId } }
          : { facingMode: { ideal: 'user' } }),
        width: { ideal: 1920 },
        height: { ideal: 1080 },
        frameRate: { ideal: 30, max: 30 },
      },
    });
    check();
  }
  window.addEventListener('pagehide', cancel);
  document.addEventListener('visibilitychange', hidden);
  signal?.addEventListener('abort', cancel);
  try {
    const first = choose(await devices());
    await open(first);
    if (!first?.deviceId) {
      const preferred = choose(await devices());
      check();
      if (
        preferred?.deviceId &&
        stream.getVideoTracks()[0].getSettings().deviceId !== preferred.deviceId
      ) {
        release();
        await open(preferred);
      }
    }
    check();
    return stream;
  } catch (e) {
    release();
    throw e;
  } finally {
    window.removeEventListener('pagehide', cancel);
    document.removeEventListener('visibilitychange', hidden);
    signal?.removeEventListener('abort', cancel);
  }
}
function surface(w, h) {
  const canvas =
    typeof document === 'undefined' ? new OffscreenCanvas(w, h) : document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  return canvas.getContext('2d', { willReadFrequently: true, alpha: false });
}
const overview = surface(768, 432),
  search = surface(512, 512),
  patch = surface(160, 160),
  gray = surface(88, 88);
function clear(ctx) {
  ctx.resetTransform();
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
}
export function clearBuffers() {
  for (const ctx of [overview, search, patch, gray]) clear(ctx);
}
export class Tracker {
  constructor(detector = landmarker, side = false) {
    this.detector = detector;
    this.side = side;
    this.smooth = null;
  }
  read(video, t) {
    // Detect on a smaller copy of the full frame. The normalized landmarks
    // still point into the original camera image for every lip crop.
    const w = video.videoWidth ?? video.displayWidth,
      h = video.videoHeight ?? video.displayHeight;
    const ratio = 768 / Math.max(w, h);
    let source = video;
    if (ratio < 1) {
      const width = Math.round(w * ratio),
        height = Math.round(h * ratio);
      if (overview.canvas.width !== width || overview.canvas.height !== height) {
        overview.canvas.width = width;
        overview.canvas.height = height;
      }
      overview.drawImage(video, 0, 0, width, height);
      source = overview.canvas;
    }
    let faces = this.detector.detectForVideo(source, performance.now()).faceLandmarks;
    if (!faces.length && source !== video)
      faces = this.detector.detectForVideo(video, performance.now()).faceLandmarks;
    // If the wide shot misses a small face, search the center at higher
    // magnification. Keep the full-frame multi-face check and source geometry.
    if (!faces.length) {
      const size = Math.round(Math.min(w, h) * 0.78);
      const x = Math.round((w - size) / 2),
        y = Math.round((h - size) * 0.42);
      search.drawImage(video, x, y, size, size, 0, 0, 512, 512);
      faces = this.detector.detectForVideo(search.canvas, performance.now()).faceLandmarks;
      for (const points of faces)
        for (const p of points) {
          p.x = (x + p.x * size) / w;
          p.y = (y + p.y * size) / h;
        }
    }
    if (faces.length !== 1) {
      this.smooth = null;
      return { hint: faces.length ? 'One person at a time' : 'Face the camera' };
    }
    const points = faces[0];
    const point = (i) => [points[i].x * w, points[i].y * h];
    const mid = (i, j) => point(i).map((v, k) => (v + point(j)[k]) / 2);
    const distance = ([x, y], [u, v]) => Math.hypot(x - u, y - v);
    const L = mid(33, 133),
      R = mid(362, 263),
      eyes = distance(L, R);
    const corners = mid(61, 291),
      lips = mid(13, 14);
    const nose = point(1),
      center = mid(33, 263);
    // The reader needs actual source detail. A percentage of the entire
    // frame used to reject good pixels on high-resolution wide cameras.
    if (eyes < 34) return { hint: 'Too little detail · check lighting or camera resolution' };
    if (Math.abs(nose[0] - center[0]) > eyes * (this.side ? 1.1 : 0.36))
      return { hint: 'Look straight ahead' };
    if (Math.min(corners[0], w - corners[0], corners[1], h - corners[1]) < eyes * 0.65)
      return { hint: 'Center your mouth' };
    const angle = Math.atan2(R[1] - L[1], R[0] - L[0]);
    // Training geometry has a 54px interocular span per 88px mouth crop.
    // Stabilize pose and scale, but follow translation to keep the mouth centered.
    const x = lips[0] * 0.6 + corners[0] * 0.4,
      y = lips[1] * 0.6 + corners[1] * 0.4;
    // An oblique view foreshortens the distance between the eyes. Bound the
    // correction using the other, vertical face dimension.
    const scaleEyes = this.side
      ? Math.max(eyes, Math.min(1.5 * eyes, distance(center, lips) * 0.92))
      : eyes;
    const next = [scaleEyes, angle, x - center[0], y - center[1]];
    const smooth = next.map((v, i) => (this.smooth ? this.smooth[i] * 0.78 + 0.22 * v : v));
    this.smooth = smooth;
    clear(patch);
    patch.setTransform(1, 0, 0, 1, 80, 80);
    patch.rotate(-smooth[1]);
    const scale = (160 * 54) / (88 * smooth[0]);
    patch.scale(scale, scale);
    patch.drawImage(video, -center[0] - smooth[2], -center[1] - smooth[3]);
    const pixels = patch.getImageData(0, 0, 160, 160);
    const gap = distance(point(13), point(14)) / eyes;
    const width = distance(point(61), point(291)) / eyes;
    return {
      frame: { t, gap, width, pixels },
      xy: geometry(points),
      aperture: gap * eyes,
      span: width * eyes,
    };
  }
}
const encodedFrames = new WeakMap();
export function encode(frames, zoom = 1) {
  const inputs = sample(frames, 25);
  const out = new Uint8Array(88 * 88 * inputs.length);
  let index = 0;
  for (const f of inputs) {
    const cached = encodedFrames.get(f);
    if (cached?.zoom === zoom) {
      out.set(cached.bytes, index);
      index += 88 * 88;
      continue;
    }
    const start = index;
    patch.putImageData(f.pixels, 0, 0);
    const edge = 80 * (1 - 1 / zoom);
    gray.drawImage(patch.canvas, edge, edge, 160 - 2 * edge, 160 - 2 * edge, 0, 0, 88, 88);
    const { data } = gray.getImageData(0, 0, 88, 88);
    for (let i = 0; i < data.length; i += 4)
      out[index++] = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
    encodedFrames.set(f, { zoom, bytes: out.slice(start, index) });
  }
  return out;
}

import { sideTracker, stopCamera } from './camera.js';
import { matchedView } from './sync.js';
const get = (id) => document.getElementById(id);
export function secondary(player = get('sideCamera')) {
  let stream,
    tracker,
    tick,
    frames = [],
    epoch = 0;
  function close() {
    ++epoch;
    if (tick != null) player.cancelVideoFrameCallback(tick);
    tick = null;
    stopCamera(stream);
    stream = null;
    tracker?.close();
    tracker = null;
    player.srcObject = null;
    player.hidden = true;
    frames = [];
  }
  async function open(main, signal) {
    const current = ++epoch;
    const list = await navigator.mediaDevices.enumerateDevices();
    const primary = main.getVideoTracks()[0].getSettings().deviceId;
    const choices = list.filter(
      (d) =>
        d.kind === 'videoinput' &&
        d.deviceId &&
        primary &&
        d.deviceId !== primary &&
        !/desk view/i.test(d.label),
    );
    choices.sort((a, b) => Number(/iphone/i.test(b.label)) - Number(/iphone/i.test(a.label)));
    if (!choices.length) throw Error('No second camera found');
    if (current !== epoch || signal.aborted) return;
    const media = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        deviceId: { exact: choices[0].deviceId },
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 30 },
      },
    });
    if (current !== epoch || signal.aborted) {
      stopCamera(media);
      return;
    }
    stream = media;
    if (
      media.getVideoTracks()[0]?.readyState !== 'live' ||
      media.getVideoTracks()[0].getSettings().deviceId !== choices[0].deviceId
    )
      throw Error('Camera already in use');
    const detector = await sideTracker();
    if (current !== epoch || signal.aborted) {
      detector.close();
      return;
    }
    tracker = detector;
    player.srcObject = stream;
    player.hidden = false;
    await player.play();
    if (!player.requestVideoFrameCallback) throw Error('Camera synchronization unavailable');
  }
  function start(startTime, onLost) {
    if (!stream || !tracker) return;
    const current = epoch;
    const lose = () => {
      if (current !== epoch) return;
      close();
      onLost();
    };
    stream.getVideoTracks()[0].onended = lose;
    async function frame(now) {
      if (current !== epoch) return;
      const t = now - startTime;
      try {
        tick = player.requestVideoFrameCallback(frame);
        if (t > 0 && (!frames.length || t > frames.at(-1).t)) {
          const { frame: f } = await tracker.read(player, t);
          if (current !== epoch) return;
          if (f) frames.push(f);
          while (frames.length > 270 || (frames.length && frames[0].t < t - 8600)) frames.shift();
        }
      } catch {
        lose();
      }
    }
    tick = player.requestVideoFrameCallback(frame);
  }
  return {
    open,
    close,
    start,
    pair: (front) => matchedView(front, frames),
    ready: (t) => frames.length >= 3 && t - frames.at(-1).t < 250,
    get active() {
      return !!stream;
    },
  };
}

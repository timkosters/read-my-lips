// This worker accepts only transferable camera frames. The drawing surface
// stays private and each full frame is closed before the next can arrive.
import { Tracker, createDetector } from './camera.js';
const tracker = new Tracker(await createDetector(), true);
self.onmessage = ({ data }) => {
  if (data.reset) {
    tracker.smooth = null;
    return;
  }
  const { image, time } = data;
  try {
    const { frame, hint } = tracker.read(image, time);
    self.postMessage({ result: { frame, hint } }, frame ? [frame.pixels.data.buffer] : []);
  } catch {
    self.postMessage({ failed: true });
  } finally {
    image.close();
  }
};
self.postMessage({ ready: true });

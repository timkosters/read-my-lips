import { cameraStream, stopCamera, loadTracker, Tracker, encode, clearBuffers } from './camera.js';
import { Phrases, defaults } from './core.js';
import { secondary } from './second.js';
import { align } from './sync.js';
import { session, wholeLine } from './review.js';

const get = (id) => document.getElementById(id);
const stages = {
  loading: 'Loading local models',
  encode: 'Reading practice clips',
  folds: 'Checking four practice groups',
  fit: 'Training on all 20 practice clips',
  check: 'Testing eight separate clips',
};
const percent = (n, d) => ((100 * n) / d).toFixed(1) + '%';
const available = (report, mode) =>
  Object.values(report?.views || {}).some((v) => v[mode]?.approved);

function showScores(report) {
  const box = get('scores');
  box.replaceChildren();
  box.hidden = !report;
  if (!report) return;
  const head = document.createElement('p');
  head.textContent = 'Word errors across eight separate test lines. Lower is better.';
  box.append(head);
  for (const [view, result] of Object.entries(report.views)) {
    const label = document.createElement('h3');
    label.textContent = view === 'front' ? 'Front camera' : 'Two cameras';
    box.append(label);
    for (const mode of ['quick', 'deep']) {
      const score = result[mode];
      if (!score) continue;
      const row = document.createElement('div');
      const title = document.createElement('b');
      const name = mode === 'quick' ? 'Quick' : 'Deep' + (result.motion ? ' + motion' : '');
      title.textContent = name + ' · ' + (score.approved ? 'Personal' : 'Keep general');
      if (score.approved) title.className = 'better';
      const counts = document.createElement('span');
      const count = (n) => n + '/' + score.words + ' (' + percent(n, score.words) + ')';
      counts.textContent = 'Whole · ' + count(score.before) + ' → ' + count(score.after);
      const live = document.createElement('span');
      live.textContent = 'Live · ' + count(score.live.before) + ' → ' + count(score.live.after);
      live.className = 'liveScore';
      row.append(title, counts, live);
      box.append(row);
      if (score.partial || score.live.partial) {
        const warning = document.createElement('p');
        warning.textContent =
          'Full review was unavailable on some clips, so this comparison is incomplete.';
        box.append(warning);
      }
    }
    const p = result.practice;
    const detail = document.createElement('p');
    detail.textContent =
      'Practice check · ' +
      p.before +
      ' → ' +
      p.after +
      ' errors in ' +
      p.words +
      ' words. Each group was tested while the model trained on the other three.';
    box.append(detail);
  }
  const note = document.createElement('p');
  note.textContent =
    'Whole keeps extra motion around the edges. Live uses caption timing. Personal requires an improvement in practice and two fewer errors on at least one cut, with no increase on the other. All checks must be complete and below 50% error after training.';
  box.append(note);
}

export function configureCalibration() {
  const dialog = get('lesson'),
    reader = get('reader'),
    button = get('calibrate'),
    personal = get('personal');
  const video = get('learner'),
    side = secondary(get('secondLearner'));
  const next = get('practice'),
    pair = get('learnPair'),
    deep = get('learnDeep');
  const notice = get('notice'),
    meter = get('meter'),
    title = get('lessonTitle'),
    guide = get('guide');
  let info,
    cam,
    armed,
    poll,
    busy = false,
    locked = false,
    started = false,
    action,
    lastGood = -Infinity;
  function controls() {
    const training = Boolean(info?.progress);
    button.disabled = locked || !info;
    reader.disabled = locked || !info || info.mode === 'basic' || training;
    personal.disabled = locked || training;
    get('useProfile').hidden = !available(info?.profile, reader.value);
    button.textContent = training
      ? 'Training…'
      : info?.candidate
        ? 'Results'
        : info?.index
          ? 'Resume'
          : info?.profile
            ? 'My profile'
            : 'Calibrate';
    if (!locked) get('toggle').disabled = training || !started;
  }
  function release() {
    const previous = cam;
    cam = null;
    armed = null;
    lastGood = -Infinity;
    previous?.controller.abort();
    if (previous?.tick != null) video.cancelVideoFrameCallback(previous.tick);
    stopCamera(previous?.stream);
    video.srcObject = null;
    side.close();
    get('preview').hidden = true;
    clearBuffers();
  }
  function hide() {
    release();
    if (dialog.open) dialog.close();
    if (info?.progress)
      get('message').textContent =
        'Training is running locally. Open Training to see progress or cancel.';
    else if (info?.index)
      get('message').textContent = 'Calibration paused. Resume within 30 minutes of the last clip.';
    controls();
  }
  function show() {
    controls();
    if (!dialog.open) return;
    const { mode, index, progress, profile, candidate, practice, total } = info;
    const basic = mode === 'basic',
      complete = index === total;
    const saving = Boolean(candidate);
    const stage = get('phase');
    stage.textContent = 'Personal calibration';
    get('instructions').hidden = !basic;
    get('choices').hidden = basic || Boolean(cam) || Boolean(progress) || saving;
    get('motionOption').hidden = mode !== 'deep';
    if (mode !== 'deep') deep.checked = false;
    if (info.views) pair.checked = info.views === 2;
    pair.disabled = index > 0 || busy;
    deep.disabled = busy;
    meter.hidden = basic || saving || (!cam && !index && !progress);
    meter.max = total;
    meter.value = index;
    next.hidden = Boolean(progress);
    next.disabled = busy;
    get('repeat').hidden = !index || Boolean(armed) || Boolean(progress) || busy;
    get('discard').hidden = (!index && !saving && !progress) || Boolean(armed) || busy;
    get('discard').textContent = progress ? 'Cancel training' : 'Discard session';
    get('forget').hidden =
      (!profile && !info.invalid) || Boolean(cam) || Boolean(progress) || saving || busy;
    get('retention').hidden = basic;
    showScores(candidate || (!cam && !index && !progress ? profile : null));
    notice.textContent = '';
    function main(label, fn) {
      next.textContent = label;
      action = fn;
    }
    if (basic) {
      title.textContent = 'Add personal calibration';
      guide.textContent =
        'Basic uses a general model. Quick and Deep review can learn from your lip movements.';
      main('Back to reader', hide);
    } else if (progress) {
      title.textContent = stages[progress.stage] || 'Training locally';
      stage.textContent = 'On this Mac · ' + progress.count + ' of ' + progress.total;
      meter.max = progress.total;
      meter.value = progress.count;
      guide.textContent =
        'Camera off. The last eight clips stay out of training. Keep the local server running while the models work.';
    } else if (candidate) {
      const canSave = available(candidate, 'quick') || available(candidate, 'deep');
      title.textContent = canSave ? 'Your profile is ready' : 'Keep your current reader';
      guide.textContent = canSave
        ? 'Saving enables only the improvements marked Personal. Other combinations use the general model.'
        : 'This session did not show a reliable improvement. Your saved setup is unchanged. Try brighter light or a different camera position.';
      main(
        canSave ? (profile ? 'Replace profile' : 'Save profile') : 'Done',
        canSave ? save : discard,
      );
    } else if (complete) {
      title.textContent = 'All 28 lines captured';
      stage.textContent = '20 practice · 8 held out';
      guide.textContent =
        'Train the visual model on this Mac. Comparing the same video before and after training can take several minutes.';
      main('Train and compare', () => command('train'));
      if (info.failed)
        notice.textContent =
          'Training stopped. The clips are still in memory. Close other large apps and try again, or choose Quick only.';
    } else if (cam) {
      const learning = index < practice;
      stage.textContent = learning
        ? 'Practice · ' + (index + 1) + ' of ' + practice
        : 'Silent check · ' + (index - practice + 1) + ' of ' + (total - practice);
      title.textContent = info.prompt;
      guide.textContent = armed
        ? 'Mouth the whole line now, then hold still.'
        : 'Select Record line, mouth the sentence once, then pause. Use Redo last if you miss a word.';
      main(armed ? 'Cancel line' : 'Record line', armed ? cancelLine : record);
      if (!armed && performance.now() - lastGood > 350) next.disabled = true;
    } else {
      title.textContent = index
        ? 'Resume calibration'
        : profile
          ? 'Your personal profile'
          : 'Train your reader';
      guide.textContent = index
        ? index + ' of ' + total + ' clips ready. Open the camera to pick up where you left off.'
        : 'Mouth 20 practice sentences silently, then eight different lines to check accuracy. Face the light and speak at a natural pace. Allow about five minutes to record.';
      main(index ? 'Resume with camera' : profile ? 'Start new session' : 'Open camera', open);
      if (info.invalid)
        notice.textContent =
          'The saved profile could not be loaded. You can delete it and train a new one.';
    }
  }
  function update(data) {
    const finished = info?.progress && !data.progress;
    info = data;
    clearTimeout(poll);
    if (!started) {
      for (const option of reader.options)
        option.disabled =
          option.value !== 'basic' && data.mode !== 'deep' && option.value !== data.mode;
      reader.value = data.mode;
      personal.checked = Boolean(data.profile);
      if (
        data.profile &&
        !available(data.profile, reader.value) &&
        available(data.profile, 'quick')
      )
        reader.value = 'quick';
      started = true;
    }
    if (finished && !dialog.open)
      get('message').textContent = data.failed
        ? 'Training stopped. Open Resume to retry.'
        : 'Training finished. Open Results to compare the scores.';
    if (info.progress) poll = setTimeout(refresh, 700);
    show();
  }
  async function refresh() {
    try {
      update(await session());
    } catch {
      if (!started) {
        started = true;
        reader.value = 'basic';
      }
      get('message').textContent =
        'Could not check model status. Check that the local server is running.';
      notice.textContent = 'Still waiting for the local server…';
      if (info?.progress) poll = setTimeout(refresh, 2000);
      controls();
    }
  }
  async function command(name) {
    const data = await session('/profile', {
      'X-Action': name,
      'X-Revision': String(info.revision),
      'X-Reader': deep.checked ? 'deep' : 'quick',
    });
    update(data);
  }
  async function save() {
    if (info.profile && !confirm('Replace the saved personal profile and its scores on this Mac?'))
      return;
    await command('save');
    personal.checked = true;
    reader.value = available(info.profile, 'deep') ? 'deep' : 'quick';
    get('dual').checked = Boolean(info.profile.views.pair?.[reader.value]?.approved);
    get('message').textContent =
      'Profile saved. Toggle Personal to compare against the general model.';
    hide();
  }
  async function discard() {
    release();
    await command('discard');
    hide();
    get('message').textContent = 'Session discarded. Saved settings are unchanged.';
  }
  async function run(fn) {
    if (busy) return;
    busy = true;
    next.disabled = true;
    try {
      await fn();
    } catch (e) {
      if (e.code !== 422) release();
      await refresh();
      notice.textContent =
        e.name === 'NotAllowedError'
          ? 'Allow the camera in Chrome to continue.'
          : e.name === 'CameraInUse'
            ? e.message
            : e.code === 409
              ? 'The session changed. Review the current step and try again.'
              : e.code === 422
                ? 'The camera repeated a previous clip. Record this line again when you see the feed moving.'
                : e.name === 'SideCamera'
                  ? 'Could not start the second view. Connect a second camera or start a front-only session.'
                  : 'Could not complete this step. Check the camera and local server, then retry.';
    } finally {
      busy = false;
      const note = notice.textContent;
      show();
      notice.textContent = note;
    }
  }
  function retry(message) {
    armed = null;
    show();
    notice.textContent = message;
  }
  function cancelLine() {
    retry('Line cancelled. Record it again when ready.');
  }
  async function accept(frames, range) {
    if (!armed || !cam) return;
    if (range.more || frames.length < 14 || frames.some((f, i) => i && f.t - frames[i - 1].t > 180))
      return retry(
        'The line was too long or frames dropped. Record the whole line in under seven seconds.',
      );
    const whole = wholeLine(armed.batch);
    if (!whole.length)
      return retry('Could not isolate the sentence. Try again at your normal pace.');
    const front = encode(frames);
    if (front.length / 7744 < 24)
      return retry('Very little motion was captured. Start after pressing Record line.');
    const padded = encode(whole);
    if (padded.length < 24 * 7744 || padded.length > 206 * 7744)
      return retry('Start mouthing the line just after pressing Record line.');
    const parts = [padded];
    if (pair.checked) {
      const matched = align(frames, side.pair(frames));
      const full = align(whole, side.pair(whole));
      if (!matched.length || !full.length)
        return retry(
          'The cameras did not line up. Keep both views well lit and your lips visible.',
        );
      parts.push(encode(full), front, encode(matched));
    } else parts.push(front);
    const data = new Blob(parts, { type: 'application/octet-stream' });
    armed = null;
    await run(async () => {
      const response = await session(
        '/clip',
        {
          'Content-Type': 'application/octet-stream',
          'X-Frames': String(padded.length / 7744),
          'X-Live-Frames': String(front.length / 7744),
          'X-Index': String(info.index),
          'X-Revision': String(info.revision),
        },
        data,
      );
      if (response.index === response.total) release();
      update(response);
    });
  }
  function record() {
    if (!cam || performance.now() - lastGood > 350) return;
    const phrases = new Phrases(
      (frames, range) => accept(frames, range),
      () => false,
      { ...defaults, pause: 1050 },
    );
    armed = { start: performance.now(), phrases, batch: [...cam.lead] };
    phrases.frames = cam.lead.slice();
    show();
  }
  function lost() {
    release();
    show();
    notice.textContent = 'Camera disconnected. Check the camera connection and resume.';
  }
  async function open() {
    notice.textContent = '';
    const current = (cam = { controller: new AbortController(), lead: [] });
    const signal = current.controller.signal;
    next.textContent = 'Preparing…';
    await loadTracker();
    if (signal.aborted) return;
    const stream = await cameraStream(signal);
    if (signal.aborted) return stopCamera(stream);
    current.stream = stream;
    stream.getVideoTracks()[0].onended = () => {
      if (cam === current) lost();
    };
    video.srcObject = stream;
    await video.play();
    if (signal.aborted) return;
    if (pair.checked) {
      try {
        await side.open(stream, signal);
      } catch {
        throw new DOMException('Second camera unavailable', 'SideCamera');
      }
    }
    if (signal.aborted) return;
    get('preview').hidden = false;
    const tracker = new Tracker(),
      begin = performance.now();
    side.start(begin, lost);
    function frame(now) {
      if (cam !== current) return;
      try {
        const { frame: f, hint } = tracker.read(video, now - begin);
        const paired = !pair.checked || side.ready(now - begin);
        if (f && paired) lastGood = performance.now();
        if (f) {
          current.lead.push(f);
          current.lead = current.lead.filter((prior) => f.t - prior.t < 420);
          if (armed) {
            armed.batch.push(f);
            if (!armed.phrases.active)
              armed.batch = armed.batch.filter((prior) => f.t - prior.t < 660);
          }
        }
        if (armed) {
          if (now - armed.start > 11000)
            retry('No complete sentence detected. Try again at your normal pace.');
          else if (f) armed.phrases.add(f);
          else if (performance.now() - lastGood > 350)
            retry(
              'Tracking stopped. Wait for your face to be in view, then record the line again.',
            );
        }
        get('tracking').textContent =
          hint ||
          (!paired
            ? 'Waiting for a face in the second view'
            : armed
              ? armed.phrases.active
                ? 'Reading lips'
                : 'Ready · start now'
              : 'In view');
        next.disabled = busy || (!armed && (!f || !paired));
        if (cam === current) current.tick = video.requestVideoFrameCallback(frame);
      } catch {
        lost();
      }
    }
    current.tick = video.requestVideoFrameCallback(frame);
  }
  button.onclick = async () => {
    if (locked || dialog.open) return;
    dialog.showModal();
    pair.checked = get('dual').checked;
    if (!info?.index) deep.checked = info?.mode === 'deep' && reader.value === 'deep';
    show();
    await refresh();
  };
  reader.onchange = controls;
  next.onclick = () => run(action);
  get('repeat').onclick = () => run(() => command('undo'));
  get('discard').onclick = () =>
    run(async () => {
      if (confirm('Discard this session, including unsaved clips and training results?'))
        await discard();
    });
  get('forget').onclick = () =>
    run(async () => {
      if (!confirm('Delete your personal weights and scores from this Mac?')) return;
      await command('forget');
      personal.checked = false;
      get('message').textContent = 'Saved personal profile deleted.';
    });
  get('leave').onclick = hide;
  dialog.oncancel = (e) => {
    e.preventDefault();
    hide();
  };
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && cam) hide();
  });
  window.addEventListener('pagehide', () => {
    if (cam) hide();
  });
  controls();
  refresh();
  return {
    lock(value) {
      locked = value;
      controls();
    },
  };
}

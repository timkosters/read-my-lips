# Read My Lips

Mouth a sentence in English and watch the captions take shape. The app reads video from one or two webcams. The microphone stays off. After setup, the models and personal training run locally, with no API key.

[Watch the original demo on X](https://x.com/timourxyz/status/2135122630764335395)

**To try the setup from the video**, use Deep review on an Apple Silicon Mac, connect a second camera if you have one, and run **Calibrate**. The roughly 2% word error rate in the demo came from one speaker on eight short test sentences. The general reader also did well on those sentences with live timing. Your own before-and-after scores matter more for your setup. Expect more errors in free conversation.

## Choose a reader

These models are for **noncommercial research**. Read the [model terms](#model-sources-and-terms) before downloading. Each command includes the smaller modes. Run just one.

| Mode | Setup | What runs | Model download |
| --- | --- | --- | ---: |
| Basic | `npm run setup` | General visual captions on CPU | 207 MB |
| Quick review | `npm run setup:personal` | Visual training and a small language model that ranks possible captions | 1.5 GB |
| Deep review | `npm run setup:deep` | Quick review plus a second lip reader, a visual language model and motion training | 11.3 GB |

All modes need Node.js 22 or later, npm, curl, recent Chrome and a webcam. Quick and Deep also need **Apple Silicon**, an arm64 build of Node and [uv](https://docs.astral.sh/uv/getting-started/installation/). Setup uses uv to create a Python 3.12 environment in `.venv`. Deep was tested on a Mac with 36 GB of unified memory. Allow about 20 GB of free disk space for its models, local conversion and dependencies. Smaller Macs can start with Quick.

## Run the app

```sh
git clone https://github.com/timkosters/read-my-lips.git
cd read-my-lips
npm ci --ignore-scripts
npm run setup:deep
npm start
```

Substitute your chosen setup command on line four. If you already cloned the starter, stop the server, run `git pull --ff-only` in the project folder and repeat the last three commands. Setup verifies model files against pinned checksums and reuses matching files.

1. Open [127.0.0.1:4321](http://127.0.0.1:4321) in Chrome. The menu shows the highest installed mode. Try the general reader first.
2. Click **Start camera**. Face the light and mouth a sentence at your usual pace. Try “Would you mind passing me the salt?” Pause briefly at the end. Violet words can still change.
3. In the Captions panel, expand a review to compare the original prediction with the final words. Times in the review label measure model computation. The pause and camera capture add some delay.
4. Click **Stop** and **Save SRT** for timed subtitles. Starting another take clears the previous captions. Press `Ctrl+C` in the terminal to shut down.

For two views, connect another camera before starting. Aim it at the same speaker from a slight angle and keep the mouth visible. Select **Second camera** for captions or **Use a second camera** during calibration. Chrome must expose it as a separate video input. Live drafts start with the front camera. A completed line shows **Two views** when the [motion signals line up](public/sync.js). Otherwise it uses the front view.

## Calibrate on your own speech

1. With the live camera stopped, click **Calibrate**. Choose one or two cameras. On Deep, leave **Train Deep review too** selected for both training passes.
2. Click **Open camera**. Select **Record line**, silently mouth the entire sentence once, then pause. Do this for **20 practice lines and eight test lines**. Allow about five minutes to record. You can close the dialog and resume while the server stays running.
3. Use **Redo last** if you misread a sentence. The prompt supplies the correct words, so an incorrect prediction is useful training data. The app checks the video for issues such as frozen frames and missing views.
4. Click **Train and compare**. Recording stops before training. Deep can take several minutes. Keep the terminal open.
5. Look for **Personal** beside a reader and camera combination. Choose **Save profile** to enable the improvements. You can turn **Personal** off for comparison. A combination marked **Keep general** continues using the general reader. If no combination improves, the current setup stays in place.

### Reading the scores

Each score counts words replaced, omitted or added, divided by the number of reference words. A lower score is better. The arrow goes from the general reader to the candidate personal reader. **Whole** includes subtle movement before and after the phrase. **Live** uses the same timing as live captions. These are two cuts of the same eight recordings.

The [trainer](advanced/train.py) fits a small numerical update to the visual encoder. It divides the 20 practice lines into four groups, trains on three and evaluates the fourth, repeating until each group has been held out. Deep also tests a second update that learns from changes between frames, including a check on dimmer versions of the practice videos.

The weights and choice of motion update are fixed before scoring the eight test lines. The [approval rule](advanced/scoring.py) requires a better visual practice check, at least two fewer word errors on one test cut and no regression on the other. All checks must be complete, cover at least 40 words and finish below 50% error. This is a conservative rule for choosing a profile. Try fresh sentences to see how well it generalizes.

## How captions work

- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) tracks the face. The [camera code](public/camera.js) stabilizes the mouth and samples 88 × 88 grayscale crops at 25 frames per second. The [segmenter](public/core.js) detects pauses and overlaps windows for longer speech.
- [Basic](reader.js) runs Auto-AVSR through ONNX Runtime. Its decoder compares visual predictions and estimates word timing.
- [Quick review](advanced/reader.py) runs a full visual model on Apple Silicon. Qwen2.5 0.5B scores competing readings of the same video. When it agrees with the first choice, the caption stays the same.
- [Deep review](advanced/fusion.py) compares candidates from Auto-AVSR and FLARE at a pause. It streams a quick result while FLARE-LLM with Qwen2.5 7B reviews the motion. New proposals also need support from the visual readers. Expand the caption to see the stages that actually ran.
- The [live worker](advanced/worker.py) receives pixels, settings and optional numerical weights. Only the trainer uses the [practice and test text](advanced/prompts.json). There is no list of allowed sentences in the live reader.

## Privacy

Use the camera only with the consent of everyone in view. The browser requests video only and sends mouth crops to a server bound to `127.0.0.1` on this computer. Hiding the tab stops the cameras. The app keeps live captions in the tab and writes subtitles only when you export them. Check the words with the speaker before sharing. Different words can look very similar.

Calibration clips stay in server memory. They are released after successful training, when you discard the session or shut down the server, or after 30 minutes of inactivity outside training. Training also keeps the proposed weights in memory until you click **Save profile**. Saving keeps only numerical adapters, checksums and scores in `$HOME/.read-my-lips/profile.json`. Treat that file as personal. **My profile → Delete profile** removes it. **Discard session** clears an unfinished session. The repository contains code and fresh prompts. Everyone supplies their own recordings.

## Troubleshooting and tests

- **Only Basic appears.** On a supported Mac, check `node -p process.arch` prints `arm64` and `uv --version` works. Run the desired setup command again, restart the server and reload Chrome. Check access to Hugging Face, GitHub, Google Cloud Storage and the Python package index during setup.
- **Camera busy or missing.** Allow Chrome camera access in the browser and operating system. Stop other tabs running a take. Start with one camera if the side view drops out.
- **Few words appear.** Face the camera directly, improve lighting and try a complete sentence. Short phrases, names and words with similar mouth shapes are hard to distinguish.
- **Port busy.** On macOS or Linux, run `PORT=4322 npm start` and open the address printed in the terminal.
- **Run checks.** Use `npm test` for the browser logic, server and installed CPU model. After Quick or Deep setup, run `npm run test:advanced` for the MLX, calibration, scoring and profile checks.

## Model sources and terms

Setup downloads model files separately. The original authors' terms apply. This repository does not redistribute any model weights.

- [Auto-AVSR](https://github.com/mpc001/auto_avsr) · [ONNX model card and research terms](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) · [full LRS3 visual checkpoint](https://huggingface.co/Amanvir/LRS3_V_WER19.1).
- [FLARE and FLARE-LLM](https://github.com/jxzhanggg/FLARE) · [checkpoints](https://huggingface.co/Anony94/FLARE-checkpoints) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Setup converts the visual weights and projection layers to half precision for MLX.
- [Qwen2.5 0.5B](https://huggingface.co/mlx-community/Qwen2.5-0.5B-4bit) and [Qwen2.5 7B](https://huggingface.co/mlx-community/Qwen2.5-7B-4bit) · four-bit MLX versions, Apache 2.0.

# Read My Lips

Mouth an English sentence in front of a webcam and watch the captions take shape. The microphone stays off. A second camera can give the model another view of your lips.

[Watch the original demo on X](https://x.com/timourxyz/status/2135122630764335395)

This is the starter version. The demo also used speaker-specific calibration and an extra language model to review predictions. This repo runs the general visual model. Expect different results, especially on names, short phrases and words that look alike on the lips.

## Run it locally

You'll need Node.js 22 or newer, npm, curl, a recent version of Chrome and one webcam. The starter was tested on macOS. The [pretrained model](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) is for **noncommercial research only**.

```sh
git clone https://github.com/timkosters/read-my-lips.git
cd read-my-lips
npm ci --ignore-scripts
npm run setup
npm test
npm start
```

Setup downloads about 207 MB of public model files and checks their SHA-256 hashes. Once installed, captioning runs on your computer without an API key.

1. Open [127.0.0.1:4321](http://127.0.0.1:4321) in Chrome. Click **Start camera** and allow camera access.
2. Face the light, keep your whole face in view and mouth a sentence at a natural pace. Try “We can take the train across the river.” The words in violet are still changing.
3. Pause to finish a line. Click **Stop** and then **Save SRT** to download timed subtitles. A new take clears the previous captions.

To try two views, connect a second camera before you start, aim it at the same speaker from the side and select **Second camera**. Live drafts use the front view. Look for **Two views** on a completed line to see when the second camera contributed.

Press `Ctrl+C` in the terminal to shut down the server. If the port is busy, use `PORT=4322 npm start` on macOS or Linux and open the address it prints.

## How it works

- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) tracks the face in the browser. [The camera code](public/camera.js) stabilizes the mouth, makes 88 × 88 grayscale crops and samples them at 25 frames per second.
- [The segmenter](public/core.js) watches lip motion for pauses. It keeps overlapping windows during longer sentences so the reader has context on both sides of a cut.
- [Auto-AVSR](https://github.com/mpc001/auto_avsr) runs on the CPU through ONNX Runtime. [The decoder](decode.js) compares possible token sequences and estimates word timing.
- [View matching](public/sync.js) compares the timing of lip opening across the cameras. When they agree, [the reader](reader.js) combines the two sets of model scores for the completed line. Otherwise it uses the front view alone.

## Privacy and limitations

Use the camera with the consent of everyone in view. The app requests video only. The browser sends mouth crops to a server bound to `127.0.0.1` on the same computer. The app keeps camera frames in memory during processing and writes a subtitle file only when you choose **Save SRT**. Hiding the tab stops the camera.

These captions are guesses. Check them with the speaker before sharing or relying on them. The face trace shows measured motion. The model can still misread a word even with clear tracking.

## Troubleshooting

- **Camera blocked.** Check Chrome's camera permission and the operating system's camera settings. Close any other tab already running a take.
- **Few words appear.** Start with one camera, face it straight on, improve the lighting and try a complete sentence. A steady image helps the model see subtle movements.
- **Setup failed.** Check that `curl` is available and that you can reach Hugging Face and Google Cloud Storage. Run `npm run setup` again to retry missing or unverified files.

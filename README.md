# Video to Tab

Turn a solo six-string guitar video into playable tab. Slow down a phrase, loop it, and switch between the recording and the synthesized tab to check the fingering.

![Practice view showing a four-second loop and the current fret at 0.75× speed](docs/images/practice.png)

## Quick start

On macOS or Linux, install [uv](https://docs.astral.sh/uv/), Node.js 24 or later with npm, and FFmpeg with `ffprobe` and `ffplay`. From the project root, run the bundled 12-second demo.

```sh
uv sync --locked
npm ci --prefix tui
node tui/app.ts tests/fixtures/string-crossing.mp4 --provider local
```

Press **Enter** to confirm standard tuning with no capo. In Practice, press **Space** to play, **L** to loop four seconds, and **A** to compare the tab with the recording.

For your own video, run `node tui/app.ts --provider local`. Press **Tab** to browse files or paste a public YouTube link. Local transcription needs no API key. If you omit `--provider local` and have `OPENAI_API_KEY` set, the app may send selected frames to OpenAI for capo and fingering review.

## Export

Press **E**, select one or more formats with **Space**, then press **Enter**. The app saves plain-text tab, Guitar Pro 5, and MIDI files under `video-to-tab-output/` by default.

![Export menu with plain-text tab and Guitar Pro selected and MIDI available](docs/images/export.png)

[Terminal controls](tui/README.md#practice-and-export) · [Optional models](tui/README.md#optional-local-models) · [Command line](tui/README.md#command-line) · [Development](tui/README.md#development)

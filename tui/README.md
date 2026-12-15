# Video to Tab guide

After [installation](../README.md#quick-start), run commands from the project root. Use a terminal with at least 80 columns and 24 rows. You can click the shortcuts or use the keyboard.

## Open a performance

Run `node tui/app.ts --provider local`. Paste a YouTube link, enter a file path, or press **Tab** to browse. **Ctrl+U** clears the field. In an empty library, **F2** fills in the demo path.

- In the browser, type part of a name or use the arrow keys. **Enter** opens the selection, **←** goes up a folder, and **Esc** returns to the library. **F2** toggles hidden files and **F3** opens your home folder.
- To reopen a recent tab, select it with **↓** and press **Enter**. The app loads the saved transcription without processing the video again.
- To work on one phrase, pass start and end times in seconds. For example, `node tui/app.ts take.mp4 --start 30 --end 45 --provider local` opens a 15-second excerpt. Use `--work-dir DIR` to choose a new workspace for that excerpt.

## Confirm tuning and capo

Check the open strings from low to high. Press **F2** for standard tuning, **F3** for Drop D, or **F4** for DADGAD. You can also type six notes with octaves. Use **↑** and **↓** to set the capo, then press **Enter**.

Setup checks the title and description, the audio, and any explicit capo label in the first six seconds. Reading labels requires FFmpeg's optional OCR filter and English Tesseract data. If the capo is unknown, verify it before accepting the default of zero. The same pitch can be played on several strings, and the choice of capo changes the available fingerings.

### Optional OpenAI review

The app detects notes locally. With `OPENAI_API_KEY` set, launching without `--provider local` allows the app to send selected video frames to OpenAI to check the capo and compare playable fingerings. Requests may incur charges. Use `--setup-provider local` to keep just the setup step local. Without a key, both stages use local inference.

**F5** selects up to three eligible passages for fingering review. **F6** selects all eligible passages and can cost more. During review, press **Space** to pause the preview, **←** or **→** to inspect another attack, and **W** to see possible positions for another pitch. **Esc** cancels processing.

## Practice and export

Click a fret to jump to the note or drag the timeline to seek. The orange marker follows playback. A green line marks the loop. Scroll to read ahead and press **F** to return to the playhead.

| Key | Action |
| --- | --- |
| Space | Play or pause |
| ← / → | Seek half a second |
| ↑ / ↓ | Jump to the previous or next pluck |
| Home / End | Jump to the start or end |
| Page Up / Page Down | Scroll through the tab |
| A | Switch between synthesized tab and the source recording |
| [ / ] | Slow down or speed up |
| Z | Change the number of seconds per section |
| R | Press once at each end of a phrase to loop it |
| L | Start a four-second loop or clear the current loop |
| − / + | Transpose by a semitone if the notes still fit |
| E | Open the export menu |
| T / O | Revisit setup or open another video |
| ? / Q | Show shortcuts or quit |

Choose formats with **↑** and **↓**, toggle each with **Space**, then press **Enter**. Each export gets a new folder in the workspace. Press **C** to copy its path in supported terminals. Export a transposed arrangement before leaving Practice. Reopening a tab restores the original transcription, and source audio always plays at its original pitch.

## Optional local models

Basic Pitch works after installation. To use GAPS for guitar transcription or add the [OpenCV palm detector](https://github.com/opencv/opencv_zoo/tree/47534e27c9851bb1128ccc0102f1145e27f23f98/models/palm_detection_mediapipe), run the corresponding installer.

```sh
uv run --locked python -m video_to_tab.install_audio_model
uv run --locked python -m video_to_tab.install_vision_model
```

Both installers verify SHA-256 hashes and accept `--source-dir DIR` for offline installation. Models live under `video-to-tab-output/models/` by default. Set `VIDEO_TO_TAB_GAPS_MODEL_DIR` or `VIDEO_TO_TAB_PALM_MODEL_DIR` to change their locations. The app automatically uses an installed GAPS model. The palm detector helps locate the fretting hand for frame review and motion checks.

## Technique markings

Pass `--techniques` to the app or the CLI's `transcribe` command to mark hammer-ons, pull-offs, slides and strums while preserving the notes. Check the text tab for markings. Guitar Pro supports a subset of the effects. Practice plays the underlying notes. Transposing can invalidate technique markings.

The following experimental options can change the arrangement. Check the result against the source with **A**.

| Option | Effect |
| --- | --- |
| `--technique-model strings` | Reconsiders string choices in standard tuning without a capo. |
| `--technique-model joint` | Also listens for a fresh pick attack. It can miss fast slurs. |
| `--technique-model fast` | Checks quick ornaments and ringing notes. It can move notes to the same string and shorten a release by up to 25 ms, including in MIDI. |
| `--technique-edits` | Can add quiet notes based on audio alone. It may add false notes. |
| `--technique-motion` | Requires visible fretting motion for added notes. Use the palm detector and a view of both hands with the neck pointing right. |

## Command line

Use a fresh workspace for each video or excerpt. This example transcribes the bundled demo locally.

```sh
work=$(mktemp -d)
uv run --locked video-to-tab prepare tests/fixtures/string-crossing.mp4 \
  --work-dir "$work" --setup-provider local
```

Read `suggested_setup` in the JSON response. The demo uses standard tuning without a capo.

```sh
uv run --locked video-to-tab transcribe --work-dir "$work" \
  --tuning E2,A2,D3,G3,B3,E4 --capo 0 --provider local \
  --format ascii --format midi --format gp5
```

Each command writes JSON to stdout and diagnostics to stderr. The response includes `events`, the saved `transcription` path, and an `exports` map. Times are seconds from the start of the excerpt, string 1 is the high string, and frets are relative to the capo.

Pass `--start` and `--end` to `prepare` to select an excerpt. To choose a detector, pass `--audio-detector basic-pitch` or `--audio-detector gaps` to `transcribe`. Use `export` or `transpose` with `--work-dir` and `--transcription` to reuse a saved arrangement. Run `uv run --locked video-to-tab --help` for available commands.

## Development

With mise installed, use `mise run check` for lint, type checking and tests, and `mise run smoke` for offline transcription and exports. To run the checks individually, use the following commands.

```sh
uv run --locked ruff check .
uv run --locked python -m unittest discover -s tests
npm --prefix tui run check
npm --prefix tui test
uv run --locked python tests/smoke.py
uv build
```

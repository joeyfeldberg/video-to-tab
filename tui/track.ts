import { createImage, drawImage, paint, text, truncate, widthOf, wrap, type Frame, type Image, type Key } from "tui";
import { noteName, type ClipMedia, type Progress, type ProgressStage, type ReviewPassage } from "./engine.ts";
import { masthead, palette as colors, shortcuts, time, type Color } from "./ui.ts";
import { TrackMedia } from "./track-media.ts";

const titles: Record<ProgressStage, string> = {
  starting: "Starting engine", source: "Open source", clip: "Prepare clip", metadata: "Read setup details",
  capo: "Check capo", tuning: "Estimate tuning", "prepare-save": "Save clip",
  detect: "Detect notes", recover: "Recover pull-offs", group: "Group attacks", review: "Review frames",
  arrange: "Arrange tab", save: "Save tab",
};
const prepareStages: ProgressStage[] = ["source", "clip", "tuning", "prepare-save"];
const extractionStages: ProgressStage[] = ["detect", "group", "review", "arrange", "save"];

function line(frame: Frame, x: number, y: number, value: string, fg: Color, bg: Color, width: number, bold = false) {
  text(frame, x, y, truncate(value.replace(/[\x00-\x1f\x7f-\x9f]/g, " "), width), { fg, bg, bold });
}

const pixelsPerCell = 5;
const imageColumns = 256;
function plotWaveform(peaks: Float32Array, columns: number, offset: number, trackWidth: number, height: number, attackColumns: Set<number>) {
  const width = columns * pixelsPerCell;
  const total = trackWidth * pixelsPerCell;
  const pixels = new Uint8Array(width * height * 4);
  const maximum = Math.max(...peaks, 0.01);
  for (let x = 0; x < width; x++) {
    const globalX = offset * pixelsPerCell + x;
    const low = Math.floor(globalX * peaks.length / total);
    const high = Math.max(low + 1, Math.floor((globalX + 1) * peaks.length / total));
    let peak = 0;
    for (let i = low; i < high; i++) peak = Math.max(peak, peaks[i]);
    const amplitude = 0.94 * (peak / maximum) ** 0.7;
    const attack = x % pixelsPerCell === 0 && attackColumns.has(Math.floor(globalX / pixelsPerCell));
    for (let y = 0; y < height; y++) {
      const distance = Math.abs(2 * (y + 0.5) / height - 1);
      const waveform = distance < amplitude;
      const grid = attack || y === Math.floor(height / 2);
      const index = (y * width + x) * 4;
      pixels[index] = waveform ? 131 + distance * 64 : grid ? 83 : 42;
      pixels[index + 1] = waveform ? 113 + distance * 57 : grid ? 79 : 41;
      pixels[index + 2] = waveform ? 190 + distance * 65 : grid ? 105 : 58;
      pixels[index + 3] = 255;
    }
  }
  return createImage(pixels, width, height);
}

export class TrackView {
  private media: TrackMedia;
  private clip: ClipMedia | undefined;
  private stage: ProgressStage = "starting";
  private detail = "Opening the extraction engine.";
  private downloadPercent?: number;
  private started = performance.now();
  private timer: ReturnType<typeof setInterval> | undefined;
  private kind: "prepare" | "extract" = "prepare";
  private tuning: string[] = [];
  private passage: ReviewPassage | undefined;
  private attackIndex = 0;
  private pitchIndex = 0;
  private reviewSummary = "";
  private reviewState: Progress["review_state"];
  private attacks: number[] = [];
  private notes: [number, number, number][] = [];
  private columns = 0;
  private wave: {
    peaks: Float32Array; columns: number; height: number; attacks: Set<number>;
    tiles: { image: Image; offset: number; columns: number }[];
  } | undefined;
  private attackColumns = new Set<number>();
  private fretColumns: Map<number, number>[] = [];

  constructor(redraw: () => void) {
    this.media = new TrackMedia(redraw);
    this.redraw = redraw;
  }

  private redraw: () => void;

  begin(kind: "prepare" | "extract", clip?: ClipMedia, tuning: string[] = []) {
    this.stop();
    this.kind = kind;
    this.tuning = tuning;
    this.stage = "starting";
    this.started = performance.now();
    this.detail = "Opening the extraction engine.";
    this.downloadPercent = undefined;
    this.passage = undefined;
    this.reviewSummary = "";
    this.reviewState = undefined;
    this.attacks = [];
    this.notes = [];
    this.columns = 0;
    if (clip) this.open(clip);
    this.timer = setInterval(this.redraw, 1000);
  }

  stop() {
    this.retireWave();
    clearInterval(this.timer);
    this.timer = undefined;
    this.clip = undefined;
    this.media.stop();
  }

  private retireWave() {
    for (const tile of this.wave?.tiles ?? []) this.media.retireImage(tile.image);
    this.wave = undefined;
  }

  dispose() {
    this.stop();
    this.media.dispose();
  }

  flush(frame: Frame) {
    this.media.flush(frame);
  }

  private open(clip: ClipMedia) {
    this.clip = clip;
    this.media.open(clip);
  }

  update(event: Progress) {
    this.stage = event.stage;
    this.detail = event.detail;
    this.downloadPercent = event.download_percent;
    if (event.media) this.open(event.media);
    if (event.attacks) { this.attacks = event.attacks; this.columns = 0; }
    if (event.notes) { this.notes = event.notes; this.columns = 0; }
    if (event.passage) {
      this.passage = event.passage;
      this.attackIndex = 0;
      this.pitchIndex = 0;
      this.media.show(event.passage.attacks[0].time, true);
    } else if (this.passage) {
      const at = this.passage.attacks[this.attackIndex].time;
      this.passage = undefined;
      this.media.show(at);
    }
    if (event.review_summary) this.reviewSummary = event.review_summary;
    if (event.review_state) this.reviewState = event.review_state;
  }

  keys(key: Key) {
    if (!this.passage) return false;
    if (key.base === "space") this.media.toggle();
    else if (key.name === "left" || key.name === "right") {
      const next = Math.max(0, Math.min(this.passage.attacks.length - 1, this.attackIndex + (key.name === "left" ? -1 : 1)));
      if (next !== this.attackIndex) {
        this.attackIndex = next;
        this.pitchIndex = 0;
        this.media.show(this.passage.attacks[next].time, true);
      }
    } else if (key.base === "w") {
      const notes = this.passage.attacks[this.attackIndex].notes.filter(({ positions }) => positions.length > 1);
      if (notes.length) this.pitchIndex = (this.pitchIndex + 1) % notes.length;
    } else return false;
    return true;
  }

  private populateColumns(width: number, columnAt: (seconds: number) => number) {
    if (this.columns === width) return;
    this.columns = width;
    this.attackColumns = new Set(this.attacks.map(columnAt));
    this.fretColumns = Array.from({ length: 6 }, () => new Map<number, number>());
    for (const [time, string, fret] of this.notes) {
      const column = columnAt(time);
      const stringCells = this.fretColumns[string - 1];
      if (!stringCells.has(column)) stringCells.set(column, fret);
    }
  }

  view(frame: Frame, cancelling: boolean) {
    const { columns: width, rows: height } = frame.rect;
    const passage = this.passage;
    const maxVideo = passage ? 17 : 10;
    const waveRows = height >= 29 ? 3 : 2;
    const videoRows = Math.min(maxVideo, height - 16 - waveRows - (passage ? 0 : 1));
    const videoPane = Math.min(width > 120 ? 70 : 54, Math.floor(width * (passage ? 0.47 : 0.36)));
    const videoX = width - videoPane - 3;
    const infoWidth = videoX - 6;
    const { image, at } = this.media.current();
    this.media.flush(frame);
    const duration = this.clip ? this.clip.clip.end - this.clip.clip.start : 0;
    const currentAt = passage && !image ? passage.attacks[this.attackIndex].time : at;

    const elapsed = (performance.now() - this.started) / 1000;
    masthead(frame, this.kind === "prepare" ? "Preparing" : "Transcribing", time(elapsed, 0) + " elapsed");
    line(frame, 3, 1, this.clip?.source.title ?? "Preparing the performance", colors.white, colors.background, width - 6, true);

    const axisY = Math.max(10, 5 + videoRows, Math.floor((height - waveRows - 6) / 2));
    const waveY = axisY + 1;
    const stringsY = waveY + waveRows;
    const videoY = 3;
    paint(frame, { x: videoX, y: videoY, columns: videoPane, rows: videoRows }, { bg: colors.background });
    if (image) {
      const ratio = image.width / image.height * ((frame.cellSize?.height ?? 2) / (frame.cellSize?.width ?? 1));
      const rows = Math.max(1, Math.min(videoRows, Math.floor(videoPane / ratio)));
      const columns = Math.max(1, Math.min(videoPane, Math.round(rows * ratio)));
      drawImage(frame, { x: videoX + Math.floor((videoPane - columns) / 2), y: videoY + Math.floor((videoRows - rows) / 2), columns, rows }, image);
    } else {
      const message = this.media.videoUnavailable ? "Source frame unavailable" : this.clip ? "Reading source frame…" : "Waiting for prepared clip";
      line(frame, videoX + 1, videoY + Math.floor(videoRows / 2), message, colors.muted, colors.background, videoPane - 2);
    }
    const loopLabel = !image ? "" : passage ? (this.media.moving ? " · ½× loop" : " · paused") : " · clip preview";
    line(frame, videoX, videoY + videoRows, `Source video${loopLabel}`, colors.muted, colors.background, videoPane);

    const stageLabel = cancelling ? "Cancelling…" : titles[this.stage];
    line(frame, 3, 3, stageLabel, colors.violet, colors.background, infoWidth, true);
    if (passage && !cancelling) {
      const attack = passage.attacks[this.attackIndex];
      const alternatives = attack.notes.filter(({ positions }) => positions.length > 1);
      const note = alternatives[this.pitchIndex];
      const coverage = passage.total === passage.eligible ? "" : ` · ${passage.eligible} eligible`;
      line(frame, 3, 4, `Passage ${passage.number} of ${passage.total}${coverage}`, colors.white, colors.background, infoWidth, true);
      if (note) {
        const selected = alternatives.length > 1 ? ` (${this.pitchIndex + 1}/${alternatives.length})` : "";
        line(frame, 3, 5, `${noteName(note.pitch)}${selected} at ${time(attack.time, 2)} · playable positions`, colors.muted, colors.background, infoWidth);
        const positions = note.positions.map(([string, fret]) => `${string} ${this.tuning[6 - string] ?? ""} · fret ${fret}`);
        const entryWidth = Math.max(...positions.map(widthOf)) + 3;
        const columns = Math.max(1, Math.floor((infoWidth + 3) / entryWidth));
        for (const [i, label] of positions.entries()) {
          const y = 6 + Math.floor(i / columns);
          if (y >= axisY) break;
          const x = i % columns * entryWidth;
          line(frame, 3 + x, y, label, colors.white, colors.background, Math.min(entryWidth, infoWidth - x));
        }
      }
    } else {
      const detail = cancelling ? "Stopping extraction and preview processes." : this.detail;
      const detailLines = wrap(detail, infoWidth);
      detailLines.slice(0, 2).forEach((row, i) => line(frame, 3, 4 + i, row, colors.white, colors.background, infoWidth));
      if (this.downloadPercent !== undefined && !cancelling) {
        const barWidth = Math.min(infoWidth, 40);
        const filled = Math.floor(barWidth * this.downloadPercent / 100);
        line(frame, 3, 6, "─".repeat(barWidth), colors.line, colors.background, barWidth);
        line(frame, 3, 6, "━".repeat(filled), colors.green, colors.background, barWidth);
      }
      if (this.reviewSummary && this.reviewSummary !== detail && !cancelling) {
        wrap(this.reviewSummary, infoWidth).slice(0, 2).forEach((row, i) =>
          line(frame, 3, 7 + i, row, colors.muted, colors.background, infoWidth));
      }
    }

    const trackX = 9;
    const trackWidth = width - trackX - 4;
    const columnAt = (seconds: number) => duration ? Math.max(0, Math.min(trackWidth - 1, Math.round(seconds / duration * (trackWidth - 1)))) : 0;
    const cursor = columnAt(currentAt);
    this.populateColumns(trackWidth, columnAt);
    paint(frame, { x: 2, y: axisY, columns: width - 4, rows: 1 + waveRows + 6 }, { bg: colors.raised });
    line(frame, 3, axisY, "Clip", colors.muted, colors.raised, 5);
    if (duration) {
      const durationLabel = time(duration, 2);
      line(frame, trackX, axisY, "0:00.00", colors.muted, colors.raised, 9);
      line(frame, trackX + trackWidth - widthOf(durationLabel), axisY, durationLabel, colors.muted, colors.raised, trackWidth);
      const stamp = time(currentAt, 2);
      const label = Math.max(9, Math.min(trackWidth - 2 * widthOf(stamp) - 2, cursor));
      line(frame, trackX + label, axisY, stamp, colors.amber, colors.raised, trackWidth - label, true);
    }
    const peaks = this.media.peaks;
    if (peaks) {
      const pixelHeight = Math.max(1, Math.round(waveRows * pixelsPerCell * ((frame.cellSize?.height ?? 2) / (frame.cellSize?.width ?? 1))));
      const wave = this.wave;
      if (!wave || wave.peaks !== peaks || wave.columns !== trackWidth || wave.height !== pixelHeight || wave.attacks !== this.attackColumns) {
        this.retireWave();
        this.media.flush(frame);
        const tiles = [];
        for (let offset = 0; offset < trackWidth; offset += imageColumns) {
          const columns = Math.min(imageColumns, trackWidth - offset);
          const image = plotWaveform(peaks, columns, offset, trackWidth, pixelHeight, this.attackColumns);
          tiles.push({ image, offset, columns });
        }
        this.wave = { peaks, columns: trackWidth, height: pixelHeight, attacks: this.attackColumns, tiles };
      }
      for (const tile of this.wave!.tiles) {
        drawImage(frame, { x: trackX + tile.offset, y: waveY, columns: tile.columns, rows: waveRows }, tile.image);
      }
    } else {
      const message = this.media.audioUnavailable ? "Waveform unavailable" : duration ? "Reading waveform…" : "Waveform appears after the clip is prepared";
      line(frame, trackX + 2, waveY, message, colors.muted, colors.raised, trackWidth - 2);
    }
    if (duration) for (let y = 0; y < waveRows; y++) line(frame, trackX + cursor, waveY + y, "│", colors.amber, colors.raised, 1);

    for (let string = 0; string < 6; string++) {
      const y = stringsY + string;
      line(frame, 4, y, this.tuning[5 - string] ?? String(string + 1), colors.muted, colors.raised, 4);
      line(frame, trackX, y, "─".repeat(trackWidth), colors.line, colors.raised, trackWidth);
      for (const [x, fret] of this.fretColumns[string]) {
        line(frame, trackX + Math.min(x, trackWidth - String(fret).length), y, String(fret), colors.white, colors.raised, trackWidth - x);
      }
      if (duration) line(frame, trackX + cursor, y, "│", colors.amber, colors.raised, 1);
      if (passage) {
        const attack = passage.attacks[this.attackIndex];
        const note = attack.notes.filter(({ positions }) => positions.length > 1)[this.pitchIndex];
        for (const [lane, fret] of note?.positions ?? []) if (lane === string + 1) {
          const label = String(fret);
          const x = Math.min(columnAt(attack.time), trackWidth - label.length);
          line(frame, trackX + x, y, label, colors.background, colors.amber, label.length, true);
        }
      }
    }

    const stages = this.kind === "prepare" ? prepareStages : extractionStages;
    const current = this.stage === "recover" ? "detect" : ["metadata", "capo"].includes(this.stage) ? "tuning" : this.stage;
    const currentIndex = stages.indexOf(current);
    let x = 3;
    for (const [index, stage] of stages.entries()) {
      const status = stage === "review" && this.reviewState ? {
        skipped: "–", reused: "↻", stopped: "!", complete: "✓",
      }[this.reviewState] : index === currentIndex ? "▸" : index < currentIndex ? "✓" : "";
      const name = width < 92 ? titles[stage].split(" ")[0] : titles[stage];
      const label = `${status ? status + " " : ""}${name}`;
      const color = index === currentIndex || status === "!" ? colors.amber : status === "✓" || status === "↻" ? colors.green : colors.muted;
      line(frame, x, height - 4, label, color, colors.background, Math.max(0, width - x - 2), index === currentIndex);
      x += widthOf(label) + 3;
    }
    if (cancelling) line(frame, 3, height - 2, "Stopping…", colors.muted, colors.background, width - 6);
    else if (passage) shortcuts(frame, 3, height - 2, [["Space", this.media.moving ? "Pause" : "Play"], ["← →", "Attack"], ["W", "Pitch"], ["Esc", "Cancel"]], colors.background);
    else shortcuts(frame, 3, height - 2, [["Esc", "Cancel"], ["Ctrl+C", "Quit"]], colors.background);
    if (this.media.moving) frame.animate();
  }
}

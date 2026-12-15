import { createImage, type Frame, type Image } from "tui";
import { launch, type ClipMedia } from "./engine.ts";

const sampleRate = 4_000;
const peakCount = 512;
const reviewWidth = 320;
const previewWidth = 160;
const reviewRate = 12;
const previewRate = 8;
const previewSeconds = 2;
const ffmpeg = ["-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe"];

// Reduce audio as it arrives and keep only the requested second of video.
function decode(args: string[], signal: AbortSignal, onData: (chunk: Buffer) => void): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(signal.reason); return; }
    const child = launch("ffmpeg", [...ffmpeg, ...args, "pipe:1"]);
    // The preview launches FFmpeg directly. Signal only this decoder, even
    // when it finishes between cancellation and the stream closing.
    const abort = () => { child.kill("SIGTERM"); };
    signal.addEventListener("abort", abort, { once: true });
    child.stdin?.end();
    child.stdout?.on("data", onData);
    child.stderr?.resume();
    child.once("error", reject);
    child.once("close", (code) => {
      signal.removeEventListener("abort", abort);
      if (signal.aborted) reject(signal.reason);
      else if (code === 0) resolve();
      else reject(new Error("FFmpeg could not read the prepared clip."));
    });
  });
}

async function readPeaks(media: ClipMedia, signal: AbortSignal) {
  const duration = media.clip.end - media.clip.start;
  const samples = Math.ceil(duration * sampleRate);
  const peaks = new Float32Array(peakCount);
  let index = 0;
  let trailingByte: number | undefined;
  function add(value: number) {
    const bin = Math.floor(index++ * peakCount / samples);
    if (bin < peakCount) peaks[bin] = Math.max(peaks[bin], Math.abs(value) / 32768);
  }
  await decode(["-i", media.video, "-t", String(duration), "-vn", "-ac", "1", "-ar", String(sampleRate), "-f", "s16le"], signal, (chunk) => {
    let offset = 0;
    if (trailingByte !== undefined && chunk.length) {
      add((trailingByte | chunk[0] << 8) << 16 >> 16);
      trailingByte = undefined;
      offset = 1;
    }
    for (; offset + 1 < chunk.length; offset += 2) add(chunk.readInt16LE(offset));
    if (offset < chunk.length) trailingByte = chunk[offset];
  });
  if (!index) throw new Error("The prepared clip has no readable audio samples.");
  return peaks;
}

async function readFrames(video: string, start: number, length: number, rate: number, signal: AbortSignal) {
  const width = rate === reviewRate ? reviewWidth : previewWidth;
  const height = width * 9 / 16;
  const frameBytes = width * height * 4;
  const limit = length ? Math.max(1, Math.ceil(length * rate)) : 1;
  const pictures: Image[] = [];
  let pixels = Buffer.allocUnsafe(frameBytes);
  let offset = 0;
  const scale = `scale=${width}:${height}:force_original_aspect_ratio=decrease,pad=${width}:${height}:(ow-iw)/2:(oh-ih)/2,setsar=1`;
  await decode([
    "-ss", String(start), "-threads", "2", "-i", video, "-map", "0:V:0", "-an",
    "-vf", length ? `${scale},fps=${rate}:start_time=0` : scale,
    "-frames:v", String(limit), "-threads", "1", "-pix_fmt", "rgba", "-f", "rawvideo",
  ], signal, (chunk) => {
    for (let cursor = 0; cursor < chunk.length && pictures.length < limit;) {
      const copied = chunk.copy(pixels, offset, cursor, cursor + frameBytes - offset);
      cursor += copied;
      offset += copied;
      if (offset === frameBytes) {
        pictures.push(createImage(pixels, width, height));
        pixels = Buffer.allocUnsafe(frameBytes);
        offset = 0;
      }
    }
  });
  if (!pictures.length && length) return readFrames(video, start, 0, rate, signal);
  if (!pictures.length) throw new Error("The prepared clip has no frame at this time.");
  return pictures;
}

const deleteImage = (image: Image) => `\x1b_Ga=d,d=I,i=${image.id},q=2\x1b\\`;

type Window = { start: number; end: number; pictures: Image[]; started: number };

export class TrackMedia {
  private clip: ClipMedia | undefined;
  private audio: AbortController | undefined;
  private video: AbortController | undefined;
  private window: Window | undefined;
  private next: Window | undefined;
  private retired: Image[] = [];
  private mode: "preview" | "review" = "preview";
  private target = 0;
  private pausedAt: number | undefined;
  private redraw: () => void;
  peaks: Float32Array | undefined;
  audioUnavailable = false;
  videoUnavailable = false;

  constructor(redraw: () => void) {
    this.redraw = redraw;
  }

  open(clip: ClipMedia) {
    this.stop();
    this.clip = clip;
    const audio = new AbortController();
    this.audio = audio;
    void readPeaks(clip, audio.signal).then((value) => {
      if (audio.signal.aborted) return;
      this.peaks = value;
      this.redraw();
    }).catch(() => {
      if (audio.signal.aborted) return;
      this.audioUnavailable = true;
      this.redraw();
    });
    this.show(0);
  }

  show(at: number, review = false) {
    if (!this.clip) return;
    const duration = this.clip.clip.end - this.clip.clip.start;
    this.video?.abort();
    this.retire();
    this.videoUnavailable = false;
    this.pausedAt = undefined;
    this.mode = review ? "review" : "preview";
    const length = review ? Math.min(1, duration) : Math.min(0.25, duration);
    const start = Math.max(0, Math.min(at - (review ? length / 2 : 0), duration - length));
    this.target = start;
    const video = new AbortController();
    this.video = video;
    void this.readWindow(this.clip, start, video);
  }

  private async readWindow(clip: ClipMedia, start: number, controller: AbortController, ahead = false) {
    const duration = clip.clip.end - clip.clip.start;
    const length = Math.min(this.mode === "review" ? 1 : previewSeconds, duration - start);
    const rate = this.mode === "review" ? reviewRate : previewRate;
    try {
      const pictures = await readFrames(clip.video, start, length, rate, controller.signal);
      if (controller.signal.aborted) return;
      const window = { start, end: start + length, pictures, started: performance.now() };
      if (ahead) this.next = window;
      else {
        this.window = window;
        if (this.mode === "preview" && length < duration) this.prefetch(window, clip, controller);
      }
      this.redraw();
    } catch {
      if (controller.signal.aborted) return;
      this.videoUnavailable = true;
      this.redraw();
    }
  }

  private prefetch(window: Window, clip: ClipMedia, controller: AbortController) {
    const duration = clip.clip.end - clip.clip.start;
    void this.readWindow(clip, window.end >= duration - 0.001 ? 0 : window.end, controller, true);
  }

  get moving() {
    return this.window !== undefined && this.pausedAt === undefined && !this.videoUnavailable &&
      (this.mode === "preview" || this.window.pictures.length > 1);
  }

  toggle() {
    if (!this.window || this.window.pictures.length < 2 || this.mode !== "review") return;
    if (this.pausedAt === undefined) this.pausedAt = performance.now();
    else {
      this.window.started += performance.now() - this.pausedAt;
      this.pausedAt = undefined;
    }
  }

  current() {
    let window = this.window;
    if (!window) return { at: this.target, image: undefined };

    const now = performance.now();
    const rate = this.mode === "review" ? reviewRate : previewRate;
    let elapsed = ((this.pausedAt ?? now) - window.started) / 1000 * (this.mode === "review" ? 0.5 : 1);
    if (this.mode === "preview" && elapsed >= window.end - window.start) {
      if (this.next && this.clip && this.video) {
        for (const image of window.pictures) this.retireImage(image);
        this.window = window = this.next;
        this.next = undefined;
        elapsed = 0;
        window.started = now;
        this.prefetch(window, this.clip, this.video);
      } else if (window.start === 0 && this.clip && window.end >= this.clip.clip.end - this.clip.clip.start) {
        elapsed %= window.end - window.start;
      }
    }
    const tick = Math.floor(elapsed * rate);
    const count = window.pictures.length;
    const index = this.mode === "review" ? tick % count : Math.min(tick, count - 1);
    return { at: window.start + index / rate, image: window.pictures[index] };
  }

  retireImage(image: Image) {
    if (image.sent) this.retired.push(image);
  }

  private retire() {
    for (const image of this.window?.pictures ?? []) this.retireImage(image);
    this.window = undefined;
    this.next = undefined;
    this.target = 0;
  }

  flush(frame: Frame) {
    if (this.retired.length) frame.graphicsOut.push(...this.retired.splice(0).map(deleteImage));
  }

  stop() {
    this.audio?.abort();
    this.video?.abort();
    this.clip = undefined;
    this.peaks = undefined;
    this.audioUnavailable = false;
    this.videoUnavailable = false;
    this.retire();
  }

  dispose() {
    this.stop();
    if (this.retired.length && process.stdout.isTTY) process.stdout.write(this.retired.splice(0).map(deleteImage).join(""));
  }
}

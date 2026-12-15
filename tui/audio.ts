import type { ChildProcess } from "node:child_process";
import { pipeline } from "node:stream/promises";
import { launch, stopProcess, type Attack, type Note } from "./engine.ts";

const sampleRate = 22_050;
const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));

// The tab and synthesizer share one timeline. A new pluck silences that string.
export function playbackNotes(events: Attack[]) {
  const notes = events.flatMap(event => event.notes.map(note => ({ ...note }))).sort((a, b) => a.start - b.start);
  const ringing = new Map<number, Note>();
  for (const note of notes) {
    const prior = ringing.get(note.string);
    if (prior && prior.end > note.start) prior.end = note.start;
    ringing.set(note.string, note);
  }
  return notes;
}

export function sounding(note: Note, seconds: number) {
  return note.start <= seconds && seconds < note.end;
}

export class PlaybackClock {
  private start: number;
  private end: number;
  private speed: number;
  private report?: { elapsed: number; at: number };
  private last: number;

  constructor(start: number, end: number, speed: number) {
    this.start = this.last = start;
    this.end = end;
    this.speed = speed;
  }

  get ready() {
    // The first audio timestamp can be negative while the device fills its buffer.
    return this.report !== undefined && (this.report.elapsed >= 0 || this.last > this.start);
  }

  update(elapsed: number, now = performance.now()) {
    this.report = { elapsed, at: now };
  }

  position(now = performance.now()) {
    if (!this.report) return this.start;
    // Smooth the ~30 Hz audio clock between reports, but stop if output stalls.
    const elapsed = this.report.elapsed + clamp((now - this.report.at) / 1000, 0, 0.1);
    this.last = clamp(this.start + elapsed * this.speed, this.last, this.end);
    return this.last;
  }
}

// ffplay writes carriage-return delimited status to stderr. Ignore startup
// "nan" and diagnostics, and handle lines split across reads.
export function audioStats(update: (seconds: number) => void) {
  let pending = "";
  return (chunk: string) => {
    const lines = (pending + chunk).split(/[\r\n]/);
    pending = lines.pop()!;
    for (const line of lines) {
      const match = /^\s*(-?\d+\.\d+)\s+M-A:/.exec(line);
      if (match) update(Number(match[1]));
    }
  };
}

type AudioRequest = {
  video: string; notes: Note[]; source: "Tab" | "Source";
  start: number; end: number; speed: number;
};

export function* pluckPcm({ notes, start, end, speed }: Pick<AudioRequest, "notes" | "start" | "end" | "speed">) {
  const sampleAt = (time: number) => Math.round((time - start) / speed * sampleRate);
  const sampleCount = Math.max(1, sampleAt(end));
  let first = 0;
  // Keep one output stream open. Block boundaries never reset the clock or envelope.
  for (let offset = 0; offset < sampleCount; offset += sampleRate) {
    const samples = new Float32Array(Math.min(sampleRate, sampleCount - offset));
    while (first < notes.length && sampleAt(notes[first].end) <= offset) first++;
    for (let index = first; index < notes.length; index++) {
      const note = notes[index];
      const onset = sampleAt(note.start);
      if (onset >= offset + samples.length) break;
      const release = sampleAt(note.end);
      const frequency = 440 * 2 ** ((note.pitch - 69) / 12);
      const angularStep = 2 * Math.PI * frequency / sampleRate;
      const amplitude = clamp((note.velocity ?? 82) / 127, 0.2, 1) * 0.13;
      for (let i = Math.max(offset, onset); i < Math.min(offset + samples.length, release); i++) {
        const elapsed = i - onset;
        const attack = Math.min(1, elapsed / (sampleRate * 0.006));
        const tail = Math.min(1, (release - i) / (sampleRate * 0.065), (sampleCount - i) / (sampleRate * 0.008));
        const decay = Math.exp(-2.8 * elapsed / sampleRate);
        const phase = angularStep * elapsed;
        const harmonics = Math.sin(phase) + 0.31 * Math.sin(2 * phase) + 0.16 * Math.sin(3 * phase);
        samples[i - offset] += amplitude * attack * tail * decay * harmonics;
      }
    }
    const pcm = Buffer.alloc(samples.length * 2);
    for (let i = 0; i < samples.length; i++) pcm.writeInt16LE(Math.round(clamp(samples[i], -1, 1) * 32767), i * 2);
    yield pcm;
  }
}

function completion(child: ChildProcess, message: string) {
  return new Promise<void>((resolve, reject) => {
    child.once("error", (error: NodeJS.ErrnoException) => {
      reject(error.code === "ENOENT" ? new Error(`Install ${child.spawnfile} and make it available on PATH for playback.`) : error);
    });
    child.once("close", code => code === 0 ? resolve() : reject(new Error(message)));
  });
}

export async function playAudio(request: AudioRequest, signal: AbortSignal, update: (seconds: number) => void) {
  signal.throwIfAborted();
  const { video, source, start, end, speed } = request;
  const output = launch("ffplay", ["-nodisp", "-autoexit", "-hide_banner", "-loglevel", "info", "-stats",
    "-f", "s16le", "-ar", String(sampleRate), "-i", "pipe:0"]);
  const decoder = source === "Source" ? launch("ffmpeg", ["-v", "error", "-nostdin", "-ss", String(start), "-i", video,
    "-t", String((end - start) / speed), "-vn", "-af", speed === 1 ? "anull" : `atempo=${speed}`,
    "-ac", "1", "-ar", String(sampleRate), "-f", "s16le", "pipe:1"]) : undefined;
  const stop = () => { stopProcess(output); stopProcess(decoder); };
  signal.addEventListener("abort", stop, { once: true });
  let reported = false;
  output.stderr!.setEncoding("utf8").on("data", audioStats(seconds => {
    reported = true;
    if (!signal.aborted) update(seconds);
  }));
  decoder?.stderr!.resume();
  const deviceError = "Audio output could not start. Check the default audio device.";
  try {
    await Promise.all([
      completion(output, deviceError),
      decoder && completion(decoder, "FFmpeg could not read the source audio."),
      pipeline(decoder?.stdout ?? pluckPcm(request), output.stdin!, { signal }),
    ]);
    if (!reported && (end - start) / speed > 0.15) throw new Error(deviceError);
  } finally {
    signal.removeEventListener("abort", stop);
    stop();
  }
}

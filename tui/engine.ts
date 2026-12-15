import { spawn, type ChildProcess } from "node:child_process";
import { fileURLToPath } from "node:url";

const projectRoot = fileURLToPath(new URL("../", import.meta.url));
export type Provider = "local" | "openai";
export type Format = "ascii" | "gp5" | "midi";
type Position = { string: number; fret: number };
export type Note = Position & {
  start: number; end: number; pitch: number; strength?: number; velocity?: number;
  position_candidates?: Position[];
};
export type Attack = { time: number; notes: Note[] };
export type ClipMedia = {
  source: { kind: string; uri: string; title: string; artist?: string };
  clip: { start: number; end: number };
  video: string;
};
export type ReviewPassage = {
  number: number;
  total: number;
  eligible: number;
  attacks: { time: number; notes: { pitch: number; positions: [number, number][] }[] }[];
};
export type ProgressStage = "starting" | "source" | "clip" | "metadata" | "capo" | "tuning" | "prepare-save" |
  "detect" | "recover" | "group" | "review" | "arrange" | "save";
export type Progress = {
  stage: ProgressStage;
  detail: string;
  download_percent?: number;
  media?: ClipMedia;
  attacks?: number[];
  notes?: [number, number, number][];
  passage?: ReviewPassage;
  review_summary?: string;
  review_state?: "skipped" | "reused" | "stopped" | "complete";
};
export type Prepared = ClipMedia & {
  setup_estimation?: { version: string | number; requested_provider: Provider; provider: Provider };
  suggested_setup: {
    tuning_low_to_high: number[]; note_names_low_to_high: string[]; capo: number | null;
    tuning_confidence: "declared" | "tentative" | "unknown";
    capo_confidence: "declared" | "observed" | "unknown";
    evidence: string[];
  };
};
export type Transcription = Pick<Prepared, "source" | "clip" | "video"> & {
  provider: Provider;
  review_coverage?: {
    requested_budget: number | "all"; eligible_passages: number; reviewed_passages: number; complete: boolean;
  };
  transcription: string;
  physical_frets: number;
  events: Attack[];
  exports: Partial<Record<Format, string>>;
  omitted_unplayable_detections: number;
  pull_off_recovery_enabled?: boolean;
  pull_offs_recovered?: number;
  warnings: string[];
};

export function stopProcess(child: ChildProcess | undefined) {
  if (!child?.pid || child.exitCode !== null || child.signalCode !== null) return;
  try {
    if (process.platform === "win32") child.kill();
    else process.kill(-child.pid, "SIGTERM");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ESRCH") throw error;
  }
}

export function launch(command: string, args: string[], stdio: "pipe" | "ignore" = "pipe", env = process.env) {
  return spawn(command, args, { cwd: projectRoot, detached: process.platform !== "win32", stdio, env });
}

export function command(
  executable: string,
  args: string[],
  { signal, input, progress, env }: { signal?: AbortSignal; input?: unknown; progress?: (line: string) => void; env?: NodeJS.ProcessEnv } = {},
) {
  return new Promise<string>((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }
    const child = launch(executable, args, "pipe", env);
    const abort = () => stopProcess(child);
    signal?.addEventListener("abort", abort, { once: true });
    let output = "";
    let stderr = "";
    let pending = "";
    child.stdout?.setEncoding("utf8").on("data", (chunk: string) => { output += chunk; });
    child.stderr?.setEncoding("utf8").on("data", (chunk: string) => {
      stderr = (stderr + chunk).slice(-4000);
      if (!progress) return;
      const lines = (pending + chunk).split(/\r?\n/);
      pending = lines.pop()!;
      for (const line of lines) progress(line);
    });
    child.stdin?.on("error", () => {});
    child.stdin?.end(input === undefined ? undefined : JSON.stringify(input));
    child.on("error", (error) => {
      signal?.removeEventListener("abort", abort);
      reject(error);
    });
    child.on("close", (code) => {
      signal?.removeEventListener("abort", abort);
      if (pending) progress?.(pending);
      if (signal?.aborted) reject(signal.reason);
      else if (code === 0) resolve(output);
      else {
        const messages = stderr.trim().split(/\r?\n/);
        const detail = messages.findLast((line) => line.includes("video-to-tab:")) ?? messages.at(-1);
        reject(new Error(detail || `${executable} exited with status ${code ?? "unknown"}.`));
      }
    });
  });
}

const progressPrefix = "VTAB_PROGRESS ";
export async function engine<T>(workDir: string, args: string[], signal: AbortSignal, progress?: (event: Progress) => void, input?: unknown) {
  const output = await command("uv", ["run", "--locked", "video-to-tab", ...args, "--work-dir", workDir], {
    signal, input,
    env: progress ? { ...process.env, VTAB_PROGRESS: "1" } : process.env,
    progress: progress ? (line) => {
      if (!line.startsWith(progressPrefix)) return;
      let event: Progress;
      try { event = JSON.parse(line.slice(progressPrefix.length)) as Progress; }
      catch { return; }
      progress(event);
    } : undefined,
  });
  return JSON.parse(output) as T;
}

const pitchNames = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const naturals: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

export function noteName(pitch: number) {
  return `${pitchNames[pitch % 12]}${Math.floor(pitch / 12) - 1}`;
}

function notePitch(value: string) {
  const match = /^([a-g])([#b]?)(-?\d+)$/i.exec(value);
  if (!match) return NaN;
  const [, letter, accidental, octave] = match;
  return 12 * (Number(octave) + 1) + naturals[letter.toUpperCase()] + (accidental === "#" ? 1 : accidental ? -1 : 0);
}

export function parseTuning(value: string) {
  const pitches = value.trim().replaceAll("♯", "#").replaceAll("♭", "b").split(/[,\s]+/).map(notePitch);
  if (pitches.length !== 6 || pitches.some((pitch) => !Number.isInteger(pitch) || pitch < 0 || pitch > 104)) return null;
  return pitches.map(noteName);
}

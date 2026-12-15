import { readFile, readdir, stat } from "node:fs/promises";
import { join } from "node:path";
import { noteName, type Prepared, type Transcription } from "./engine.ts";

export type RecentTab = {
  workDir: string;
  modified: number;
  prepared: Prepared;
  result: Transcription;
  tuning: string[];
  capo: number;
};

async function folders(path: string) {
  const entries = await readdir(path, { withFileTypes: true }).catch(() => []);
  return entries.filter(entry => entry.isDirectory()).map(entry => entry.name);
}

async function candidates(workDir: string) {
  const runs = join(workDir, "runs");
  return Promise.all((await folders(runs)).map(async id => {
    const file = join(runs, id, "transcription.json");
    const modified = (await stat(file).catch(() => undefined))?.mtimeMs ?? 0;
    return { workDir, file, modified };
  }));
}

function isPlayable(prepared: Prepared, result: Transcription) {
  const { clip, suggested_setup: setup, source } = prepared;
  return typeof source.title === "string" && typeof source.uri === "string"
    && Number.isFinite(clip.start) && Number.isFinite(clip.end) && clip.end > clip.start
    && Array.isArray(setup.evidence) && setup.evidence.every(line => typeof line === "string")
    && Array.isArray(setup.note_names_low_to_high) && setup.note_names_low_to_high.length === 6
    && Array.isArray(result.events) && result.events.every(event => Array.isArray(event.notes)
      && event.notes.every(note => Number.isInteger(note.string) && note.string >= 1 && note.string <= 6
        && [note.fret, note.start, note.end, note.pitch].every(Number.isFinite)));
}

// Only visit workspaces created by the TUI, or the explicit --work-dir.
export async function recentTabs(output: string, explicit?: string): Promise<RecentTab[]> {
  const workspaces = explicit ? [explicit] : (await folders(output))
    .filter(name => /^\d{4}-\d{2}-\d{2}-[a-f0-9]{8}$/.test(name)).map(name => join(output, name));
  const files = (await Promise.all(workspaces.map(candidates))).flat()
    .filter(item => item.modified).sort((a, b) => b.modified - a.modified);
  const recent: RecentTab[] = [];
  const seen = new Set<string>();
  // Bound startup I/O even when many runs are duplicates.
  for (const { workDir, file, modified } of files.slice(0, 16)) {
    try {
      const video = join(workDir, "prepared", "performance.mp4");
      if (!(await stat(video)).isFile()) continue;
      const prepared: Prepared = JSON.parse(await readFile(join(workDir, "prepared", "prepare.json"), "utf8"));
      const data = JSON.parse(await readFile(file, "utf8"));
      const { tuning_low_to_high: pitches, capo } = data.confirmed_setup;
      const result: Transcription = { ...data, video, transcription: file };
      if (!Array.isArray(pitches) || pitches.length !== 6 || !pitches.every(Number.isInteger)
        || !Number.isInteger(capo) || !isPlayable(prepared, result)) continue;
      const key = JSON.stringify([prepared.source.uri, prepared.clip, pitches, capo, result.provider]);
      if (seen.has(key)) continue;
      seen.add(key);
      recent.push({ workDir, modified, prepared: { ...prepared, video }, result, tuning: pitches.map(noteName), capo });
      if (recent.length === 3) break;
    } catch {
      // An incomplete or removed workspace should not prevent opening another tab.
    }
  }
  return recent;
}

import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { engine } from "./engine.ts";

test("the TUI exports edited events through the installed Python CLI", async (t) => {
  const work = await mkdtemp(join(tmpdir(), "video-to-tab-test-"));
  t.after(() => rm(work, { recursive: true, force: true }));
  const run = join(work, "runs", "example");
  await mkdir(run, { recursive: true });
  const transcription = join(run, "transcription.json");
  await writeFile(transcription, JSON.stringify({
    source: { title: "Sample", kind: "file" },
    confirmed_setup: { tuning_low_to_high: [40, 45, 50, 55, 59, 64], capo: 0 },
    physical_frets: 22,
    clip: { start: 0, end: 1 },
  }));

  const events = [{ time: 0, notes: [{ start: 0, end: 0.5, pitch: 64, string: 1, fret: 0 }] }];
  const result = await engine<{ exports: { ascii: string } }>(
    work, ["export", "--from-stdin", "--transcription", transcription, "--format", "ascii"],
    AbortSignal.timeout(30000), undefined, { events },
  );
  assert.match(await readFile(result.exports.ascii, "utf8"), /E4\s*\|0/);
});

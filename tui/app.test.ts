import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import { createTestApp } from "tui";
import { recentTabs } from "./library.ts";
import { palette } from "./ui.ts";

async function saveRun(work: string, id: string) {
  const prepared = join(work, "prepared");
  const run = join(work, "runs", id);
  await mkdir(prepared, { recursive: true });
  await mkdir(run, { recursive: true });
  const source = { title: "Morning étude", uri: "/take.mp4", kind: "file" };
  const clip = { start: 10, end: 29 };
  const setup = { tuning_low_to_high: [40, 45, 50, 55, 59, 64], capo: 0 };
  await writeFile(join(prepared, "performance.mp4"), "");
  await writeFile(join(prepared, "prepare.json"), JSON.stringify({
    source, clip, suggested_setup: {
      ...setup, note_names_low_to_high: ["E2", "A2", "D3", "G3", "B3", "E4"],
      tuning_confidence: "declared", capo_confidence: "unknown", evidence: ["First", "Second", "Third", "Fourth"],
    },
  }));
  await writeFile(join(run, "transcription.json"), JSON.stringify({
    source, clip, confirmed_setup: setup, provider: "local", physical_frets: 22, warnings: [],
    events: [0.25, 1.75, 8.5].map(time => ({
      time, notes: [{ start: time, end: time + 0.25, pitch: 66, string: 1, fret: 2 }],
    })),
  }));
}

test("the library ignores incomplete and unrelated runs and groups repeat extractions", async t => {
  const output = await mkdtemp(join(tmpdir(), "tab-library-"));
  t.after(() => rm(output, { recursive: true, force: true }));
  const work = join(output, "2026-12-10-abcd1234");
  await saveRun(work, "first");
  await saveRun(work, "second");
  const other = join(output, "other");
  await saveRun(other, "third");
  const broken = join(output, "2026-12-11-aaaaaaaa");
  await saveRun(broken, "broken");
  await writeFile(join(broken, "runs", "broken", "transcription.json"), "{");
  const recent = await recentTabs(output);
  assert.deepEqual(recent.map(tab => tab.workDir), [work]);
  assert.deepEqual(recent[0].tuning, ["E2", "A2", "D3", "G3", "B3", "E4"]);
  assert.equal((await recentTabs(output, other))[0].workDir, other);
});

async function screen(t: TestContext) {
  const directory = await mkdtemp(join(tmpdir(), "tab-screen-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const previous = process.env.INIT_CWD;
  process.env.INIT_CWD = directory;
  // Each app module owns one terminal session.
  const url = new URL("./app.ts", import.meta.url);
  url.searchParams.set("session", directory);
  const { terminal }: typeof import("./app.ts") = await import(url.href);
  if (previous === undefined) delete process.env.INIT_CWD;
  else process.env.INIT_CWD = previous;
  t.after(terminal.onSignal);
  const app = createTestApp({ ...terminal, columns: 80, rows: 24 });
  const has = (label: string) => assert.ok(app.find(label), `Missing ${label}\n${app.screen().join("\n")}`);
  const waitFor = async (label: string) => {
    for (let attempt = 0; attempt < 200 && !app.find(label); attempt++) {
      await delay(25);
      app.frame.redraw();
      app.settle();
    }
    has(label);
  };
  return { app, terminal, directory, has, waitFor };
}

test("open, practice, retune and export a saved tab using the keyboard", async t => {
  const { app, terminal, directory, has, waitFor } = await screen(t);
  has("Recent tabs");
  app.press("f2");
  has("string-crossing.mp4");
  app.press("ctrl+u");
  await saveRun(join(directory, "video-to-tab-output", "2026-12-10-abcdef12"), "sample");
  await terminal.refreshLibrary();
  app.frame.redraw();
  app.settle();
  has("Morning étude");
  app.input("\x1b[200~" + "曲".repeat(60) + "/take.mp4\x1b[201~");
  has("/take.mp4");
  app.press("tab");
  await waitFor("video-to-tab-output/");
  app.press("escape");
  has("/take.mp4");
  app.press("ctrl+u");
  app.press("down");
  has("Open tab");
  app.press("enter");
  has("Practice");
  has("Sections 1–2 / 3");
  has("No capo");
  app.press("down");
  has("0:00.25");
  has("F#4");
  const fret = app.find("2─")!;
  assert.equal(app.cell(fret.x, fret.y).bg, palette.amber);
  app.press("r");
  app.press("r");
  has("Move at least");
  app.press("down");
  app.press("r");
  has("Loop 0:00.25 – 0:01.75");
  app.press("l");
  app.press("l");
  has("Loop 0:00.00 – 0:04.00");
  app.press("end");
  has("Sections 2–3 / 3");
  assert.equal(app.find("0:19.00")?.x, 3);
  app.press("up");
  has("0:08.50");
  app.press("home");
  app.resize(108, 31);
  has("0:16.0");
  app.resize(79, 23);
  has("Resize");
  app.resize(80, 24);
  app.type("?");
  has("Practice shortcuts");
  has("PgUp / PgDn");
  has("Quit");
  app.press("escape");
  app.press("t");
  has("Capo unknown");
  has("PgUp/PgDn");
  app.press("pagedown");
  has("Fourth");
  app.press("f3");
  has("D2 A2 D3 G3 B3 E4");
  app.press("up");
  has("Fret 1");
  app.press("escape");
  has("No capo");
  app.press("e");
  app.press("space");
  app.press("enter");
  has("Select at least one");
  app.press("space");
  app.press("enter");
  await waitFor("Export complete");
  app.press("c");
  const [destination] = app.copied();
  assert.ok(destination.startsWith(await realpath(directory)));
  const name = app.screen().find(line => line.endsWith(".txt"))!.trim();
  assert.match(await readFile(join(destination, name), "utf8"), /E4\s*\|/);
  app.press("enter");
  has("Practice");
});

test("Practice fits complete staves and scrolls independently of the playhead", async t => {
  const { app, terminal, directory, has } = await screen(t);
  await saveRun(join(directory, "video-to-tab-output", "2026-12-10-abcdef12"), "sample");
  await terminal.refreshLibrary();
  app.press("down");
  app.press("enter");
  app.press("z");
  app.press("z");
  app.press("down");
  for (const rows of [24, 25, 26, 27, 28, 31, 32, 39, 40, 48, 88, 100]) {
    app.resize(80, rows);
    const count = Math.min(10, Math.floor((rows - 8) / 8));
    has(`Sections 1–${count} / 10`);
    for (const string of ["E4", "B3", "G3", "D3", "A2", "E2"]) {
      assert.equal(app.screen().filter(line => line.trimStart().startsWith(string + "   │")).length, count);
    }
    has("Space  Play");
    has("0:00.25");
  }
  assert.equal(app.find("PgDn"), null);
  app.resize(100, 40);
  app.press("pagedown");
  has("Sections 5–8 / 10");
  has("F Follow");
  has("0:00.25");
  assert.equal(app.find("▼"), null);
  app.press("pagedown");
  app.press("pagedown");
  has("Sections 7–10 / 10");
  app.press("pageup");
  has("Sections 3–6 / 10");
  app.wheel(12, 10, "up");
  has("Sections 2–5 / 10");
  const fret = app.find("2─")!;
  app.click(fret.x, fret.y);
  has("0:08.50");
  has("▼");
  assert.equal(app.find("F Follow"), null);
  app.resize(80, 24);
  has("Sections 4–5 / 10");
  app.wheel(12, 10, "down");
  app.wheel(12, 10, "down");
  has("Sections 6–7 / 10");
  app.press("f");
  has("Sections 5–6 / 10");
  has("0:08.50");
  app.press("end");
  has("Sections 9–10 / 10");
  app.press("home");
  app.press("pagedown");
  app.press("pagedown");
  app.press("z");
  has("Sections 2–3 / 3");
  has("0:00.00");
  const follow = app.find("F Follow")!;
  app.click(follow.x, follow.y);
  has("Sections 1–2 / 3");
  has("▼");
});

test("mouse browsing, editing, practice, setup and export", async t => {
  const { app, terminal, directory, has, waitFor } = await screen(t);
  const point = (label: string) => {
    has(label);
    return app.find(label)!;
  };
  const click = (label: string, dx = 0) => {
    const { x, y } = point(label);
    app.click(x + dx, y);
  };
  const wheel = (label: string, direction: "up" | "down") => {
    const { x, y } = point(label);
    app.wheel(x, y, direction);
  };

  const report = (code: number, x: number, y: number, end = "M") => `\x1b[<${code};${x + 1};${y + 1}${end}`;
  const browse = point("Browse files");
  app.input(report(35, browse.x, browse.y));
  assert.equal(app.cell(browse.x, browse.y).bg, palette.active);
  app.input(report(2, browse.x, browse.y));
  has("Open a video");
  click("Check tuning");
  has("Enter a local video");
  app.click(0, 0);
  has("Enter a local video");
  click("Fill in the sample");
  click("Clear");
  app.input("\x1b[200~" + "曲".repeat(60) + "/take.mp4\x1b[201~");
  click("/take.mp4", 1);
  app.type("a");
  has("/atake.mp4");
  click("Clear");

  await mkdir(join(directory, "music"));
  await saveRun(join(directory, "video-to-tab-output", "2026-12-10-abcdef12"), "sample");
  click("Browse files");
  await waitFor("music/");
  wheel("music/", "down");
  click("Enter  Open", 7);
  await waitFor("2026-12-10-abcdef12/");
  click("Parent folder");
  await waitFor("music/");
  click("music/");
  await waitFor("No visible videos");
  click("Back");
  await terminal.refreshLibrary();
  app.frame.redraw();
  app.settle();
  wheel("Morning étude", "down");
  has("Open tab");
  click("Morning étude");

  click("2─");
  has("0:00.25");
  click("Set start");
  wheel("2─", "down");
  has("Sections 2–3 / 3");
  has("From 0:00.25");
  has("0:00.25");
  click("↑ ↓", 2);
  click("Set end");
  has("Loop 0:00.25 – 0:01.75");
  click("Clear loop");
  click("↑ ↓", 2);
  click("← →");
  has("0:01.25");
  click("← →", 2);
  has("0:01.75");
  click("[ ]");
  has("0.90×");
  click("]");
  has("1.00×");
  const timelineY = point("0:01.75").y;
  click("Play");
  has("Wait…");
  wheel("2─", "down");
  has("Wait…");
  has("F Follow");
  app.input(report(0, 12, timelineY) + report(32, 45, timelineY));
  has("Play");
  assert.equal(app.find("F Follow"), null);
  app.input(report(0, 45, timelineY, "m"));
  has("Wait…");
  click("Wait…");
  wheel("2─", "down");
  click("2─");
  has("0:08.50");
  click("↑ ↓");
  has("0:01.75");
  click("Tab audio");
  has("Source audio");

  // A drag that ends below the timeline still seeks, without activating a control there.
  const bar = point("0:01.75");
  app.input(report(0, 12, bar.y) + report(32, 45, bar.y));
  assert.equal(point("▼").y, point("0:16.0").y + 1);
  app.input(report(0, 79, bar.y + 1, "m"));
  has("Sections 2–3 / 3");
  assert.equal(point("0:19.00").x, bar.x);
  app.click(12, bar.y);
  has("0:00.00");
  app.resize(108, 31);
  const staff = point("0:16.0");
  const lower = app.screen()[staff.y + 2].indexOf("2─");
  assert.ok(lower > 0);
  app.click(lower, staff.y + 2);
  has("0:08.50");
  const setup = point("Setup");
  app.resize(79, 30);
  app.click(setup.x, setup.y);
  app.resize(80, 24);
  has("Practice");
  click("Keys");
  has("Practice shortcuts");
  click("Back to practice");

  click("Setup");
  wheel("First", "down");
  has("Fourth");
  click("PgUp");
  has("First");
  click("Drop D");
  has("D2 A2 D3 G3 B3 E4");
  click("↑");
  has("Fret 1");
  wheel("Fret 1", "down");
  has("None");
  click("F6 Full");
  has("● F6 Full");
  click("Back");
  click("Export");
  click("Guitar Pro");
  has("2 of 3 selected");
  click("Edit fingering");
  has("1 of 3 selected");
  click("Enter");
  await waitFor("Export complete");
  click("Copy folder path");
  assert.equal(app.copied().length, 1);
  click("Back to tab");
  has("Practice");
});

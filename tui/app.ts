import { randomUUID } from "node:crypto";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";
import { homedir } from "node:os";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { Listbox, clusterAt, clusterEnd, clusterWidth, createTextEditing, runApp, scrollIntoView, widthOf, wrap, type Frame, type Key } from "tui";
import { card, draw, fill, masthead, palette as p, rule, shortcuts, time, type Shortcut } from "./ui.ts";
import { beginMouse, buttonKey, isOver, mouseAction, onClick, onWheel } from "./mouse.ts";
import { recentTabs, type RecentTab } from "./library.ts";
import { readFolder, type LocalEntry } from "./local-files.ts";
import { PlaybackClock, playAudio, playbackNotes, sounding } from "./audio.ts";
import { TrackView } from "./track.ts";
import { engine, noteName, parseTuning, type Attack, type Format, type Prepared, type Provider, type Transcription } from "./engine.ts";

const invocation = parseArgs({
  args: import.meta.main ? process.argv.slice(2) : [],
  options: {
    "work-dir": { type: "string" },
    "setup-provider": { type: "string" },
    provider: { type: "string", default: "openai" },
    start: { type: "string" },
    end: { type: "string" },
    "recover-pull-offs": { type: "boolean" },
    techniques: { type: "boolean" },
    "technique-edits": { type: "boolean" },
    "technique-motion": { type: "boolean" },
    "technique-model": { type: "string" },
    help: { type: "boolean" },
  },
  allowPositionals: true,
});
const requestedSetupProvider = invocation.values["setup-provider"] ?? invocation.values.provider;
const validProviders = [invocation.values.provider, requestedSetupProvider].every((value) => value === "local" || value === "openai");
const conflictingRecovery = invocation.values["recover-pull-offs"] && invocation.values["technique-motion"];
const techniqueModel = invocation.values["technique-model"];
const invalidTechniqueModel = techniqueModel !== undefined && !["strings", "joint", "fast"].includes(techniqueModel);
if (invocation.values.help || invocation.positionals.length > 1 || !validProviders || conflictingRecovery || invalidTechniqueModel) {
  if (conflictingRecovery && !invocation.values.help) console.error("Choose either --recover-pull-offs or --technique-motion.");
  if (invalidTechniqueModel && !invocation.values.help) console.error("Choose strings, joint or fast for --technique-model.");
  console.log("Usage: mise run dev -- [VIDEO_OR_YOUTUBE_URL] [--work-dir DIR] [--setup-provider local|openai] [--provider local|openai] [--start SEC] [--end SEC] [--recover-pull-offs | --technique-motion] [--techniques] [--technique-model strings|joint|fast] [--technique-edits]");
  if (invocation.values.help) {
    console.log("  --setup-provider   Defaults to --provider. OpenAI can inspect selected frames for capo evidence before confirmation.");
    console.log("                     Setup uses local evidence if OpenAI is unavailable or the API key is missing.");
    console.log("  --provider         Select the transcription provider after confirmation (default: openai).");
    console.log("  --recover-pull-offs  Enable experimental recovery of unplucked pull-off notes.");
    console.log("  --techniques         Mark hammer-ons, pull-offs, slides and strums locally in exports.");
    console.log("  --technique-model    Mark techniques and refine string positions in standard tuning without a capo (strings).");
    console.log("                       Joint also checks for fresh pick attacks and can miss fast slurs (joint).");
    console.log("                       Fast checks string changes and compares attacks in repeated runs and short ornaments (fast).");
    console.log("                       It checks whether the melody continues through a bright pluck on a higher string.");
    console.log("                       As a chord starts it can move the melody to one string, sometimes choosing the wrong fret.");
    console.log("                       It can shorten a release by up to 25 ms to join two notes on one string.");
    console.log("                       It can mark picked returns as slurs.");
    console.log("  --technique-edits    Also allow experimental fingering changes and quiet note recovery.");
    console.log("  --technique-motion   Enable technique edits and require visible fretting motion for each added note.");
  }
  process.exit(invocation.values.help ? 0 : 2);
}
const preferences = invocation.values;
const provider = preferences.provider as Provider;
const setupProvider = requestedSetupProvider as Provider;
const caller = process.env.INIT_CWD || process.cwd();
const sample = fileURLToPath(new URL("../tests/fixtures/string-crossing.mp4", import.meta.url));
type Page = "source" | "browse" | "setup" | "player" | "formats" | "saved" | "help";
type ReviewDepth = "standard" | "full";
type TabRange = { start: number; end: number };
const formats: { id: Format; name: string; ext: string; help: string }[] = [
  { id: "ascii", name: "Plain-text tab", ext: ".txt", help: "Read or share the six strings" },
  { id: "gp5", name: "Guitar Pro", ext: ".gp5", help: "Edit fingering and rhythm in a tab editor" },
  { id: "midi", name: "MIDI", ext: ".mid", help: "Use pitches and timing in a DAW" },
];
const standardReviewBudget = 3;
const speeds = [0.5, 0.65, 0.75, 0.9, 1, 1.15, 1.25];
const presets = ["E2 A2 D3 G3 B3 E4", "D2 A2 D3 G3 B3 E4", "D2 A2 D3 G3 A3 D4"];
let recent: RecentTab[] = [];
let recentIndex = -1;
let rangeStart: number | undefined;
let page: Page = "source";
let workDir = "";
let draftWorkDir = "";
let setupPrepared: Prepared | undefined;
let setupEvidenceOffset = 0;
let source = invocation.positionals[0] || "";
let browseDirectory = caller;
let showAllFiles = false;
type Folder = { path: string; entries: LocalEntry[]; highlighted: string; loading: boolean; error: string; navigate?: (key: Key) => boolean };
let folder: Folder | undefined;
let inputCursor = source.length;
let fieldScroll = 0;
let tuningDraft = "";
let capoDraft = 0;
let reviewDepth: ReviewDepth = "standard";
let reviewDepthDraft: ReviewDepth = reviewDepth;
let prepared: Prepared | undefined;
let result: Transcription | undefined;
let attacks: Attack[] = [];
let notes = playbackNotes(attacks);
let timeline: { notes: typeof notes; width: number; bars: string } | undefined;
let tuning: string[] = [];
let capo = 0;
let formatIndex = 0;
let selectedFormats = new Set<Format>(["ascii"]);
let saved: string[] = [];
let transpose = 0;
let speedIndex = 4;
let playMode: "Tab" | "Source" = "Tab";
let position = 0;
let zoom = 8;
let firstSection = 0;
let followPlayhead = true;
let playback: { clock: PlaybackClock; controller: AbortController } | undefined;
let scrub: { timeAt: (column: number) => number; resume: boolean } | undefined;
let loop: { start: number; end: number } | undefined;
let notice = "";
let failure = "";
let job: { title: string; track?: "prepare" | "extract"; controller: AbortController } | undefined;
let redraw = () => {};
let close = () => {};
const track = new TrackView(() => redraw());

const duration = () => prepared ? prepared.clip.end - prepared.clip.start : 0;
const clamp = (number: number, min: number, max: number) => Math.max(min, Math.min(max, number));
const currentTime = () => playback?.clock.position() ?? position;
async function refreshLibrary() {
  const directory = preferences["work-dir"];
  recent = await recentTabs(join(caller, "video-to-tab-output"), directory ? resolve(caller, directory) : undefined);
  recentIndex = -1;
  redraw();
}

function openPractice(value: Transcription, clip: Prepared, directory: string, setup: string[], selectedCapo: number) {
  result = value;
  prepared = clip;
  workDir = directory;
  tuning = setup;
  capo = selectedCapo;
  attacks = value.events;
  notes = playbackNotes(attacks);
  transpose = position = 0;
  firstSection = 0;
  followPlayhead = true;
  loop = rangeStart = undefined;
  playMode = "Tab";
  recentIndex = -1;
  page = "player";
}

function resetAudio() {
  position = currentTime();
  playback?.controller.abort();
  playback = undefined;
}

function startAudio(start = position) {
  if (!result) return;
  const end = loop?.end ?? duration();
  if (start >= end - 0.002 || (loop && start < loop.start)) start = loop?.start ?? 0;
  position = start;
  const speed = speeds[speedIndex];
  const clock = new PlaybackClock(start, end, speed);
  const controller = new AbortController();
  playback = { clock, controller };
  void playAudio({ video: result.video, notes, source: playMode, start, end, speed },
    controller.signal, seconds => clock.update(seconds)).then(() => {
    if (controller.signal.aborted) return;
    playback = undefined;
    position = end;
    if (loop) startAudio(loop.start);
    redraw();
  }, error => {
    if (controller.signal.aborted) return;
    resetAudio();
    failure = error.message;
    redraw();
  });
}

function seek(target: number, resume = false) {
  resetAudio();
  followPlayhead = true;
  position = clamp(target, 0, duration());
  if (loop && (position < loop.start || position >= loop.end)) loop = undefined;
  if (resume) startAudio();
}

function backend<T>(title: string, args: string[], complete: (value: T) => void, input?: unknown, directory = workDir, trackKind?: "prepare" | "extract", confirmedTuning?: string[]) {
  resetAudio();
  notice = "";
  failure = "";
  const active = { title, track: trackKind, controller: new AbortController() };
  job = active;
  if (trackKind) track.begin(trackKind, trackKind === "extract" ? setupPrepared : undefined, confirmedTuning);
  const signal = active.controller.signal;
  void engine<T>(directory, args, signal, trackKind ? (event) => {
    if (job !== active || signal.aborted) return;
    track.update(event);
    redraw();
  } : undefined, input).then((value) => {
    if (job === active && !signal.aborted) complete(value);
  }).catch((error: Error) => {
    if (job === active && !signal.aborted) failure = error.message;
  }).finally(() => {
    if (job !== active) return;
    if (signal.aborted) notice = args[0] === "transpose" ? "Cancelled." : "Cancelled. Press Enter to retry.";
    job = undefined;
    if (active.track) track.stop();
    redraw();
  });
}

function prepareSource(value = source.trim()) {
  if (!value) { failure = "Enter a local video path or a YouTube link."; return; }
  recentIndex = -1;
  const expanded = value.startsWith("~/") ? resolve(process.env.HOME || caller, value.slice(2)) : value;
  const input = /^[a-z][a-z0-9+.-]*:\/\//i.test(expanded) || isAbsolute(expanded) ? expanded : resolve(caller, expanded);
  const session = `${new Date().toISOString().slice(0, 10)}-${randomUUID().slice(0, 8)}`;
  draftWorkDir = preferences["work-dir"] ? resolve(caller, preferences["work-dir"]) : resolve(caller, "video-to-tab-output", session);
  const args = ["prepare", input, "--setup-provider", setupProvider];
  for (const key of ["start", "end"] as const) if (preferences[key] !== undefined) args.push(`--${key}`, preferences[key]);
  const title = setupProvider === "openai" ? "Estimating tuning and capo · OpenAI requested" : "Estimating tuning and capo";
  backend<Prepared>(title, args, (value) => {
    setupPrepared = value;
    setupEvidenceOffset = 0;
    tuningDraft = value.suggested_setup.note_names_low_to_high.join(" ");
    inputCursor = tuningDraft.length;
    capoDraft = value.suggested_setup.capo ?? 0;
    reviewDepthDraft = reviewDepth;
    page = "setup";
  }, undefined, draftWorkDir, "prepare");
}

function extract() {
  const setup = parseTuning(tuningDraft);
  if (!setup) { failure = "Enter six notes with octaves, e.g. E2 A2 D3 G3 B3 E4."; return; }
  const args = ["transcribe", "--tuning", setup.join(","), "--capo", String(capoDraft), "--provider", provider, "--no-export"];
  if (provider === "openai") args.push("--max-reviews", reviewDepthDraft === "full" ? "all" : String(standardReviewBudget));
  if (preferences["recover-pull-offs"]) args.push("--recover-pull-offs");
  if (preferences.techniques) args.push("--techniques");
  if (techniqueModel) args.push("--technique-model", techniqueModel);
  if (preferences["technique-edits"]) args.push("--technique-edits");
  if (preferences["technique-motion"]) args.push("--technique-motion");
  const title = provider === "openai" && reviewDepthDraft === "full" ? "Extracting guitar tab · Full review requested" : "Extracting guitar tab";
  backend<Transcription>(title, args, (value) => {
    openPractice(value, setupPrepared!, draftWorkDir, setup, capoDraft);
    source = "";
    reviewDepth = reviewDepthDraft;
    notice = value.warnings[0] || (value.omitted_unplayable_detections ? `${value.omitted_unplayable_detections} detections outside this guitar setup were omitted.` : "");
    void refreshLibrary();
  }, undefined, draftWorkDir, "extract", setup);
}

function shiftPitch(semitones: number) {
  if (!result) return;
  backend<{ events: Attack[] }>("Finding playable positions after transposition", ["transpose", "--transcription", result.transcription, "--from-stdin", "--semitones", String(semitones)], ({ events }) => {
    attacks = events;
    notes = playbackNotes(attacks);
    transpose += semitones;
    playMode = "Tab";
    notice = "Transposed the tab and synthesized audio. Export again to save it.";
  }, { events: attacks });
}

function toggleFormat() {
  const id = formats[formatIndex].id;
  if (selectedFormats.has(id)) selectedFormats.delete(id); else selectedFormats.add(id);
}

function exportTabs() {
  if (!result || !selectedFormats.size) { failure = "Select at least one format."; return; }
  const args = ["export", "--transcription", result.transcription, "--from-stdin"];
  for (const format of selectedFormats) args.push("--format", format);
  backend<{ exports: Record<string, string> }>("Writing selected formats", args, ({ exports }) => {
    saved = Object.values(exports);
    page = "saved";
  }, { events: attacks });
}

function banner(frame: Frame) {
  const pages = { source: "Library", browse: "Files", setup: "Setup", player: "Practice", formats: "Export", saved: "Export", help: "Shortcuts" };
  let status = provider === "local" ? "Local transcription" : "OpenAI review";
  if (page === "source" || page === "browse") {
    status = setupProvider === "openai" ? "OpenAI setup requested" : "Local setup";
  } else if (page === "setup") {
    const estimate = setupPrepared?.setup_estimation;
    status = estimate?.provider === "openai" ? "Local + OpenAI frames" : estimate?.requested_provider === "openai" ? "Local setup · OpenAI requested" : "Local setup";
  } else if (result) {
    const coverage = result.review_coverage;
    status = result.provider === "local" ? "Local transcription" : coverage
      ? `OpenAI ${coverage.requested_budget === "all" ? "Full " : ""}${coverage.reviewed_passages}/${coverage.eligible_passages} reviewed`
      : "OpenAI transcription";
  }
  masthead(frame, pages[page], status);
}

function field(frame: Frame, x: number, y: number, value: string, width: number, placeholder = "", focused = true) {
  const bg = p.raised;
  fill(frame, x, y, width, 1, bg);
  draw(frame, x, y, "▎", focused ? p.amber : p.line, bg);
  let start = 0;
  // Keep the visible text stationary when a click moves the cursor within it.
  const before = widthOf(value.slice(0, inputCursor));
  const visible = width - 6;
  const last = Math.max(0, widthOf(value) - visible);
  const scroll = clamp(fieldScroll, before - visible, Math.min(before, last));
  let cursor = before;
  while (before - cursor < scroll) {
    const cluster = clusterAt(value, start);
    cursor -= clusterWidth(cluster);
    start = clusterEnd(cluster);
  }
  fieldScroll = before - cursor;
  draw(frame, x + 2, y, value.slice(start) || placeholder, value ? p.white : p.muted, bg, false, width - 3);
  const padding = page === "source" ? 1 : 0;
  onClick(frame, x, y - padding, width, column => {
    recentIndex = -1;
    inputCursor = start;
    let remaining = column - x - 2;
    while (inputCursor < value.length) {
      const cluster = clusterAt(value, inputCursor);
      if (remaining < clusterWidth(cluster)) break;
      remaining -= clusterWidth(cluster);
      inputCursor = clusterEnd(cluster);
    }
  }, 1 + padding * 2);
  if (focused) {
    const under = inputCursor < value.length ? value.slice(inputCursor, clusterEnd(clusterAt(value, inputCursor))) : " ";
    draw(frame, x + 2 + cursor, y, under, p.background, p.amber, true);
  }
}

function tuningName(notes: string[]) {
  return ["Standard", "Drop D", "DADGAD"][presets.indexOf(notes.join(" "))] ?? notes.map(n => n.replace(/-?\d+$/, "")).join("");
}

function drawSource(frame: Frame) {
  const { x, y, width } = card(frame, 18);
  const focused = recentIndex < 0;
  draw(frame, x, y + 1, "Open a video", p.white, p.surface, true);
  draw(frame, x, y + 2, "Paste a YouTube link or a local video path.", p.muted, p.surface);
  const motif = "▁▃▂▅▇▃▅▂▃▆█▅▃▂▄▆▃▁";
  draw(frame, x + width - widthOf(motif), y + 1, motif, p.violet, p.surface);
  fill(frame, x, y + 4, width, 3, p.raised);
  field(frame, x, y + 5, source, width, "  https://youtu.be/…  or  ~/Music/take.mp4", focused);
  shortcuts(frame, x, y + 8, [
    ["Enter", focused ? "Check tuning" : "Open tab"], ["Tab", "Browse files"],
    ...(source ? [["Ctrl+U", "Clear"] as Shortcut] : []), ["Esc", result ? "Back" : "Quit"],
  ], p.surface, true);
  const hint = setupProvider === "openai" ? "Setup may send selected frames to OpenAI to check the capo."
    : "Tuning and capo are estimated locally.";
  draw(frame, x, y + 10, hint, p.muted, p.surface);
  rule(frame, x, y + 12, width, "Recent tabs", recent.length ? ["↑ ↓", "Select"] : "");
  if (recent.length) onWheel(frame, frame.rect, "↑", "↓");
  if (!recent.length) {
    draw(frame, x, y + 13, "Completed tabs will appear here.", p.muted, p.surface);
    if (!source) shortcuts(frame, x, y + 15, [["F2", "Fill in the sample video path"]]);
  }
  recent.forEach(({ prepared: item, tuning, capo, result, modified, workDir }, i) => {
    const row = y + 13 + i;
    onClick(frame, x, row, width, () => {
      openPractice(result, item, workDir, tuning, capo);
    });
    const selected = recentIndex === i;
    const bg = selected ? p.active : isOver(frame, x, row, width) ? p.raised : p.surface;
    const date = new Date(modified).toLocaleDateString("en-US", { month: "short", day: "2-digit" });
    const length = time(item.clip.end - item.clip.start, 0);
    const label = tuningName(tuning) + (capo ? " +" + capo : "");
    const meta = `${result.provider === "local" ? " Local" : "OpenAI"}   ${length.padStart(5)}   ${date}`;
    const right = x + width - widthOf(meta) - 1;
    if (bg !== p.surface) fill(frame, x, row, width, 1, bg);
    draw(frame, x, row, selected ? "▸" : "♪", selected ? p.amber : p.violet, bg);
    draw(frame, x + 3, row, item.source.title, p.white, bg, selected, right - x - 18);
    draw(frame, right - 13, row, label, p.muted, bg, false, 12);
    draw(frame, right, row, meta, p.muted, bg);
  });
}

function openFolder(path: string, highlight = "") {
  const next: Folder = { path, entries: [], highlighted: highlight, loading: true, error: "" };
  folder = next;
  page = "browse";
  notice = "";
  void readFolder(path).then((entries) => {
    if (folder !== next) return;
    next.entries = entries;
    browseDirectory = path;
  }).catch((error: NodeJS.ErrnoException) => {
    next.error = error.code === "EACCES" || error.code === "EPERM"
      ? "Permission denied. Choose another folder."
      : "This folder could not be opened.";
  }).finally(() => {
    if (folder !== next) return;
    next.loading = false;
    redraw();
  });
}

function browseUp() {
  if (folder && dirname(folder.path) !== folder.path) openFolder(dirname(folder.path), basename(folder.path));
}

function drawBrowser(frame: Frame) {
  const current = folder!;
  const height = Math.min(26, frame.rect.rows - 5);
  const { x, y, width } = card(frame, height);
  let path = current.path;
  if (path === homedir() || path.startsWith(homedir() + "/")) path = "~" + path.slice(homedir().length);
  if (widthOf(path) > width) path = "…/" + basename(current.path);
  draw(frame, x, y, path, p.white, p.surface, true, width);
  const entries = showAllFiles ? current.entries : current.entries.filter(e => !e.value.startsWith(".") && (e.directory || e.video));
  const items = dirname(current.path) === current.path ? entries : [
    { value: "..", label: "../   Parent folder", directory: true, video: false }, ...entries,
  ];
  const status = current.loading ? "Reading folder…" : current.error || (entries.length
    ? `${entries.length} ${entries.length === 1 ? "entry" : "entries"}   ·   ${showAllFiles ? "All files" : "Videos and folders"}`
    : showAllFiles ? "Empty folder" : "No visible videos or folders. F2 shows all files.");
  draw(frame, x, y + 1, status, current.error ? p.red : p.muted, p.surface, false, width);
  const highlighted = items.some(item => item.value === current.highlighted) ? current.highlighted : (entries[0] ?? items[0])?.value;
  Listbox.Root(frame, {
    id: "local-files", label: "Local files", items, loop: false, wheelAsArrows: true, value: "", highlighted,
    onHighlight: value => { current.highlighted = value; },
    onValueChange: value => {
      if (value === "..") { browseUp(); return; }
      const entry = entries.find(item => item.value === value);
      if (!entry) return;
      const path = join(current.path, entry.value);
      if (entry.directory) { openFolder(path); return; }
      folder = undefined;
      page = "source";
      source = path;
      inputCursor = source.length;
      prepareSource(path);
    },
  }, root => Listbox.Content(root, { x, y: y + 3, columns: width, rows: height - 9 }, content => {
    current.navigate = content.api.navigate;
    const { rows } = content.rect;
    const index = items.findIndex(item => item.value === highlighted);
    const offset = scrollIntoView(content.state.offset, index, rows, items.length);
    content.state.offset = offset;
    items.slice(offset, offset + rows).forEach((item, i) => {
      const row = y + 3 + i;
      Listbox.Item(content, { x, y: row, columns: width, rows: 1 }, () => {
        const selected = item.value === highlighted;
        const bg = selected ? p.active : isOver(frame, x, row, width) ? p.raised : p.surface;
        if (bg !== p.surface) fill(frame, x, row, width, 1, bg);
        const kind = item.directory ? "Folder" : item.video ? "Video" : "File";
        draw(frame, x, row, selected ? "▸" : " ", p.amber, bg);
        draw(frame, x + 3, row, item.label, item.video ? p.green : p.white, bg, selected, width - 12);
        draw(frame, x + width - 7, row, kind, p.muted, bg);
      }, item);
    });
  }));
  shortcuts(frame, x, y + height - 5, [["Enter", "Open"], ["↑ ↓", "Select"], ["←", "Parent"], ["Type", "Jump to name"]], p.surface, true);
  shortcuts(frame, x, y + height - 4, [["F2", showAllFiles ? "Videos only" : "All files"], ["F3", "Home folder"], ["Esc", "Back"]]);
}

function setupEvidenceLines(width: number) {
  return setupPrepared?.suggested_setup.evidence.flatMap((item) => wrap(item, width)) ?? [];
}

function drawSetup(frame: Frame) {
  const cloud = provider === "openai";
  const { x, y, width } = card(frame, cloud ? 20 : 16);
  const { suggested_setup: suggestion, source, clip } = setupPrepared!;
  const evidence = setupEvidenceLines(width);
  const offset = Math.min(setupEvidenceOffset, Math.max(0, evidence.length - 3));
  const paging = evidence.length > 3 ? `PgUp/PgDn  ${offset + 1}–${offset + 3} of ${evidence.length}` : "";
  const length = time(clip.end - clip.start);
  draw(frame, x, y, source.title, p.white, p.surface, true, width - length.length - 2);
  draw(frame, x + width - length.length, y, length, p.muted, p.surface);
  draw(frame, x, y + 1, source.uri, p.muted, p.surface, false, width);
  rule(frame, x, y + 2, width, "Setup estimate", paging);
  if (paging) {
    const left = x + width - widthOf(paging);
    for (const [i, key] of (["PgUp", "PgDn"] as const).entries()) {
      const column = left + i * 5;
      onClick(frame, column, y + 2, 4, key);
      if (isOver(frame, column, y + 2, 4)) draw(frame, column, y + 2, key, p.white, p.active);
    }
    onWheel(frame, { x, y: y + 2, columns: width, rows: 5 }, "PgUp", "PgDn");
  }
  const capoHint = suggestion.capo === null || suggestion.capo_confidence === "unknown"
    ? "Capo unknown" : `${suggestion.capo ? "Capo " + suggestion.capo : "No capo"} (${suggestion.capo_confidence})`;
  const notes = suggestion.note_names_low_to_high.join(" ");
  draw(frame, x, y + 3, `${notes} (${suggestion.tuning_confidence})   ·   ${capoHint}`, p.white, p.surface, false, width);
  for (const [i, item] of evidence.slice(offset, offset + 3).entries()) draw(frame, x, y + 4 + i, item, p.muted, p.surface, false, width);
  rule(frame, x, y + 8, width, "Tuning", "Low to high");
  field(frame, x, y + 9, tuningDraft, width - 24, "  E2 A2 D3 G3 B3 E4");
  draw(frame, x + width - 21, y + 9, "Capo", p.white, p.surface);
  draw(frame, x + width - 15, y + 9, ` ↑  ${capoDraft ? ("Fret " + capoDraft).padEnd(7) : "None   "}  ↓ `, p.amber, p.raised, true);
  for (const [column, key] of [[x + width - 15, "↑"], [x + width - 4, "↓"]] as const) {
    onClick(frame, column, y + 9, 4, key);
    if (isOver(frame, column, y + 9, 4)) draw(frame, column, y + 9, key === "↑" ? " ↑  " : "  ↓ ", p.white, p.active, true);
  }
  onWheel(frame, { x: x + width - 21, y: y + 9, columns: 21, rows: 1 }, "↑", "↓");
  shortcuts(frame, x, y + 10, [["F2", "Standard"], ["F3", "Drop D"], ["F4", "DADGAD"], ["Ctrl+U", "Clear"]]);
  if (cloud) {
    rule(frame, x, y + 12, width, "OpenAI review");
    const full = reviewDepthDraft === "full";
    const options = [
      [x, "F5", `Standard · up to ${standardReviewBudget} passages`, !full],
      [x + 35, "F6", "Full · all eligible passages", full],
    ] as const;
    for (const [column, key, label, selected] of options) {
      const value = ` ${selected ? "●" : "○"} ${key} ${label} `;
      const hover = isOver(frame, column, y + 13, widthOf(value));
      const bg = selected ? p.active : hover ? p.raised : p.surface;
      draw(frame, column, y + 13, value, selected ? p.violet : p.muted, bg, selected);
      onClick(frame, column, y + 13, widthOf(value), key);
    }
    draw(frame, x, y + 14, "Full can take longer and may use more paid requests.", p.muted, p.surface);
  }
  shortcuts(frame, x, y + (cloud ? 17 : 13), [["Enter", "Confirm and extract"], ["Esc", "Back"]], p.surface, true);
}

const staffRows = 8; // Timestamps, beat markers and six strings.
const minHeaderRows = 4;
const minControlRows = 4;
const sectionCount = () => Math.max(1, Math.ceil(duration() / zoom));

function sectionAt(seconds: number) {
  return clamp(Math.floor(seconds / zoom), 0, sectionCount() - 1);
}

function visibleSections(height: number) {
  const available = height - minHeaderRows - minControlRows;
  return clamp(Math.floor(available / staffRows), 1, sectionCount());
}

function scrollTab(delta: number, visible: number) {
  const next = clamp(firstSection + delta, 0, sectionCount() - visible);
  if (next === firstSection) return;
  firstSection = next;
  followPlayhead = false;
}

function sectionRange(index: number): TabRange {
  return { start: index * zoom, end: Math.min((index + 1) * zoom, duration()) };
}

function renderTab(frame: Frame, x: number, y: number, columns: number, range: TabRange, playhead: number, noteIndex: number) {
  const { start, end } = range;
  const accent = p.amber;
  const startX = x + 5;
  const span = columns - 8;
  const scale = Math.max(0.001, end - start);
  const right = startX + span - 1;
  const columnAt = (second: number) => startX + 1 + clamp(Math.floor((second - start) / scale * (span - 4)), 0, span - 4);
  onClick(frame, startX, y, span, column => {
    const fraction = clamp((column - startX - 1) / (span - 4), 0, 1);
    seek(start + fraction * scale, Boolean(playback));
  }, staffRows);
  const activeSection = sectionAt(playhead) === start / zoom;
  const playX = activeSection ? columnAt(playhead) : -1;
  draw(frame, startX, y, time(start), activeSection ? accent : p.muted, p.surface);
  draw(frame, right - widthOf(time(end)) + 1, y, time(end), p.muted, p.surface);
  for (let t = start + 1; t < end; t++) {
    draw(frame, columnAt(t), y + 1, "╷", p.line, p.surface);
  }
  if (loop && loop.start < end && loop.end > start) {
    const left = columnAt(loop.start);
    draw(frame, left, y + 1, "━".repeat(columnAt(loop.end) - left + 1), p.green, p.surface);
  }
  if (rangeStart !== undefined && rangeStart >= start && rangeStart < end) draw(frame, columnAt(rangeStart), y + 1, "┃", p.green, p.surface);
  if (activeSection) draw(frame, playX, y + 1, "▼", accent, p.surface, true);
  for (let string = 1; string <= 6; string++) {
    const row = y + string + 1;
    draw(frame, x, row, tuning[6 - string], p.muted, p.surface);
    draw(frame, startX, row, `│${"─".repeat(span - 2)}│`, p.line, p.surface);
    if (activeSection) draw(frame, playX, row, "│", accent, p.active);
  }
  // Reserve cells in onset order. Highlighting must never change which fret gets a cell.
  const occupied = new Set<string>();
  let packed = 0;
  for (; noteIndex < notes.length; noteIndex++) {
    const note = notes[noteIndex];
    if (note.start < start) continue;
    if (note.start >= end) break;
    const column = columnAt(note.start);
    const row = y + note.string + 1;
    const label = String(note.fret);
    const fit = [column, column + 1, column - 1, column + 2, column - 2].find((left) => {
      if (left < startX + 1 || left + label.length > right) return false;
      for (let cell = left - 1; cell <= left + label.length; cell++) if (occupied.has(`${row}:${cell}`)) return false;
      return true;
    });
    if (fit === undefined) {
      packed++;
      continue;
    }
    for (let cell = fit; cell < fit + label.length; cell++) occupied.add(`${row}:${cell}`);
    const current = (!playback || playback.clock.ready) && sounding(note, playhead);
    onClick(frame, fit, row, label.length, () => seek(note.start, Boolean(playback)));
    const bg = current ? accent : isOver(frame, fit, row, label.length) ? p.active : p.surface;
    draw(frame, fit, row, label, current ? p.background : p.white, bg, true);
  }
  if (packed) {
    const label = `${packed} packed · Z zoom`;
    draw(frame, startX + 8, y, label, p.muted, p.surface, false, span - 15);
    onClick(frame, startX + 8, y, widthOf(label), "Z");
  }
  return noteIndex;
}

// One column per time bucket. Height shows note density, including chords.
function renderTimeline(frame: Frame, seconds: number, y: number) {
  const total = duration();
  const start = time(seconds, 2);
  const end = time(total, 2);
  const x = 5 + Math.max(start.length, end.length);
  const width = frame.rect.columns - x - end.length - 5;
  const at = (t: number) => clamp(Math.round(t / total * (width - 1)), 0, width - 1);
  const timeAt = (cell: number) => clamp((cell - x) / (width - 1), 0, 1) * total;
  const preview = isOver(frame, x, y, width) ? time(timeAt(frame.pointer.x), 2) : "";
  const compact = y === minHeaderRows - 1;
  if (preview && !compact) {
    draw(frame, frame.pointer.x - Math.floor(preview.length / 2), y - 1, preview, p.violet, p.raised);
  }
  onClick(frame, x, y, width, column => {
    scrub = { timeAt, resume: Boolean(playback) };
    resetAudio();
    followPlayhead = true;
    position = timeAt(column);
  });
  onClick(frame, 3, y, start.length, () => seek(0));
  onClick(frame, x + width + 2, y, end.length, () => seek(total));
  if (timeline?.notes !== notes || timeline.width !== width) {
    const counts = new Uint32Array(width);
    let peak = 1;
    for (const note of notes) peak = Math.max(peak, ++counts[at(note.start)]);
    const bars = Array.from(counts, n => "▁▂▃▄▅▆▇█"[Math.ceil(n * 7 / peak)]).join("");
    timeline = { notes, width, bars };
  }
  const { bars } = timeline;
  const cursor = at(seconds);
  draw(frame, 3, y, start, p.amber, p.background, true);
  draw(frame, x, y, bars, p.line);
  draw(frame, x, y, bars.slice(0, cursor), p.violet);
  if (loop) {
    const left = at(loop.start);
    draw(frame, x + left, y, bars.slice(left, at(loop.end) + 1), p.green, p.active);
  }
  if (rangeStart !== undefined) draw(frame, x + at(rangeStart), y, "┃", p.green);
  draw(frame, x + cursor, y, "┃", p.amber, p.background, true);
  if (preview && compact) draw(frame, frame.rect.columns - preview.length - 3, y, preview, p.violet, p.raised);
  else draw(frame, x + width + 2, y, end, p.muted);
}

function renderControls(frame: Frame, y: number, seconds: number, scrollable: boolean) {
  const width = frame.rect.columns;
  const secondRow = y + (frame.rect.rows - y >= 5 ? 2 : 1);
  const footer = frame.rect.rows - 2;
  const play = playback ? (playback.clock.ready ? "Pause" : "Wait…") : "Play";
  fill(frame, 2, y, width - 4, secondRow - y + 1, p.surface);
  const pitch = `${transpose > 0 ? "+" : ""}${transpose} st`;
  const columns: Shortcut[][] = [
    [["Space", play], ["L", loop || rangeStart !== undefined ? "Clear loop" : "Loop 4s"]],
    [["← →", "Seek"], ["R", rangeStart !== undefined ? "Set end" : "Set start"]],
    [["↑ ↓", "Note"], ["Z", zoom + "s view"]],
    [["A", playMode + " audio"], ["− +", pitch]],
    [["[ ]", speeds[speedIndex].toFixed(2) + "×"]],
  ];
  const extra = Math.min(6, Math.floor((width - 80) / 4));
  const offsets = [4, 20, 34, 46, 62];
  columns.forEach((items, i) => items.forEach((item, row) => {
    shortcuts(frame, offsets[i] + i * extra, row ? secondRow : y, [item], p.surface, !i && !row);
  }));
  if (scrollable) shortcuts(frame, offsets[4] + 4 * extra, secondRow, [["PgUp", "↑"], ["PgDn", "↓"]]);
  shortcuts(frame, 3, footer, [["E", "Export"], ["T", "Setup"], ["O", "Open"], ["?", "Keys"], ["Q", "Quit"]], p.background);
  if (!playback || playback.clock.ready) {
    const pitches = notes.filter(n => sounding(n, seconds)).map(n => noteName(n.pitch));
    const label = pitches.join(width < 86 ? " " : "  ");
    if (label) draw(frame, width - label.length - 3, footer, label, p.amber, p.background, true);
  }
}

function renderScore(frame: Frame, top: number, rows: number, visible: number, seconds: number) {
  const width = frame.rect.columns;
  const total = sectionCount();
  const spare = rows - visible * staffRows;
  const gap = visible > 1 ? Math.min(2, Math.floor(spare / (visible - 1))) : 0;
  const padding = Math.floor((spare - (visible - 1) * gap) / 2);
  fill(frame, 2, top, width - 4, rows, p.surface);
  // The staves are consecutive, so scan the sorted notes only once per frame.
  let noteIndex = 0;
  for (let i = 0; i < visible; i++) {
    const y = top + padding + i * (staffRows + gap);
    noteIndex = renderTab(frame, 4, y, width - 6, sectionRange(firstSection + i), seconds, noteIndex);
  }
  if (visible === total) return;
  const thumb = clamp(Math.round(rows * visible / total), 1, rows - 1);
  const offset = Math.round((rows - thumb) * firstSection / (total - visible));
  for (let i = 0; i < rows; i++) {
    const active = i >= offset && i < offset + thumb;
    draw(frame, width - 3, top + i, active ? "┃" : "│", active ? p.violet : p.divider, p.surface);
    if (!active) onClick(frame, width - 3, top + i, 1, i < offset ? "PgUp" : "PgDn");
  }
}

function renderPractice(frame: Frame) {
  const { columns: width, rows: height } = frame.rect;
  const seconds = currentTime();
  const total = sectionCount();
  const visible = visibleSections(height);
  if (visible === total) followPlayhead = true;
  firstSection = followPlayhead
    ? scrollIntoView(firstSection, sectionAt(seconds), visible, total)
    : clamp(firstSection, 0, total - visible);
  onWheel(frame, frame.rect, () => scrollTab(-1, visible), () => scrollTab(1, visible));

  // Restore spacing in the header and controls only after fitting every full staff.
  const spare = height - minHeaderRows - minControlRows - visible * staffRows;
  const top = minHeaderRows + Math.min(2, Math.ceil(spare / 2));
  const bottom = height - minControlRows - Math.min(2, Math.floor(spare / 2));
  const titleY = top === 6 ? 2 : 1;
  const context = total === 1 ? "Section 1 / 1" : `Sections ${firstSection + 1}–${firstSection + visible} / ${total}`;
  const contextX = width - context.length - 3;
  draw(frame, 3, titleY, prepared!.source.title, p.white, p.background, true, contextX - 6 - (followPlayhead ? 0 : 11));
  if (!followPlayhead) shortcuts(frame, contextX - 11, titleY, [["F", "Follow"]], p.background);
  draw(frame, contextX, titleY, context, p.violet, p.background, true);
  const info = loop ? `Loop ${time(loop.start, 2)} – ${time(loop.end, 2)}`
    : rangeStart !== undefined ? `From ${time(rangeStart, 2)} · R to end` : `${notes.length} notes`;
  const setup = `${tuning.join(" ")}  ·  ${capo ? "Capo " + capo : "No capo"}`;
  draw(frame, 3, titleY + 1, setup, p.muted, p.background, false, width - info.length - 9);
  draw(frame, width - info.length - 3, titleY + 1, info, loop || rangeStart !== undefined ? p.green : p.muted);
  renderTimeline(frame, seconds, top - 1);
  renderScore(frame, top, bottom - top, visible, seconds);
  renderControls(frame, bottom, seconds, visible < total);
}

function renderHelp(frame: Frame) {
  const { x, y, width } = card(frame, 21);
  const lines = [
    ["Space", "Play or pause"], ["← →", "Seek half a second"], ["↑ ↓", "Jump to the previous or next pluck"],
    ["PgUp / PgDn", "Scroll the tab · F to follow playback again"],
    ["Home / End", "Jump to the start or end of the clip"], ["[ ]", "Slow down or speed up playback"],
    ["A", "Switch between the tab and the original recording"], ["Z", "Show 8, 4 or 2 seconds per staff"],
    ["− +", "Transpose the tab, synthesized audio and exports"],
    ["L", "Loop a four-second block or clear any loop"],
    ["R", "Mark a start, move forward, then press R to loop"],
    ["E", "Export the current tab"], ["T", "Change tuning or capo and extract again"],
    ["O", "Open a video or a recent tab"], ["Q", "Quit"],
  ];
  rule(frame, x, y, width, "Practice shortcuts");
  lines.forEach(([key, action], i) => {
    draw(frame, x, y + 2 + i, key, p.violet, p.surface, true);
    draw(frame, x + 14, y + 2 + i, action, p.white, p.surface);
  });
  draw(frame, x, y + 17, "Scroll to read ahead. Click a fret or drag the timeline to seek.", p.muted, p.surface);
  shortcuts(frame, x, y + 18, [["Esc", "Back to practice"]], p.surface, true);
}

function renderFormats(frame: Frame) {
  const { x, y, width } = card(frame, 16);
  draw(frame, x, y, prepared!.source.title, p.white, p.surface, true, width);
  rule(frame, x, y + 2, width, "Export formats", `${selectedFormats.size} of ${formats.length} selected`);
  onWheel(frame, frame.rect, "↑", "↓");
  for (const [i, format] of formats.entries()) {
    const row = y + 4 + i * 3;
    onClick(frame, x, row, width, () => {
      formatIndex = i;
      toggleFormat();
    }, 2);
    const cursor = i === formatIndex;
    const bg = cursor ? p.active : isOver(frame, x, row, width, 2) ? p.raised : p.surface;
    const checked = selectedFormats.has(format.id);
    if (bg !== p.surface) fill(frame, x, row, width, 2, bg);
    if (cursor) draw(frame, x, row, "▸", p.amber, bg, true);
    draw(frame, x + 2, row, checked ? "[✓]" : "[ ]", checked ? p.green : p.muted, bg, true);
    draw(frame, x + 7, row, format.name, p.white, bg, true);
    draw(frame, x + width - 6, row, format.ext, p.violet, bg, true);
    draw(frame, x + 7, row + 1, format.help, p.muted, bg);
  }
  shortcuts(frame, x, y + 13, [["Enter", "Export"], ["↑ ↓", "Select"], ["Space", "Toggle"], ["Esc", "Back"]], p.surface, true);
}

const exportDirectory = () => saved.length ? dirname(saved[0]) : workDir;

function renderSaved(frame: Frame) {
  const { x, y, width } = card(frame, 14);
  draw(frame, x, y, "✓ Export complete", p.green, p.surface, true);
  for (const [i, path] of saved.entries()) draw(frame, x, y + 2 + i, basename(path), p.white, p.surface, true, width);
  rule(frame, x, y + 6, width, "Saved in");
  const lines = wrap(exportDirectory(), width);
  lines.slice(-3).forEach((line, i) => draw(frame, x, y + 7 + i, line, p.muted, p.surface, false, width));
  shortcuts(frame, x, y + 11, [["Enter", "Back to tab"], ["C", "Copy folder path"], ["Q", "Quit"]], p.surface, true);
}

function view(frame: Frame) {
  beginMouse(frame);
  track.flush(frame);
  if (frame.rect.columns < 80 || frame.rect.rows < 24) {
    scrub = undefined;
    fill(frame, 0, 0, frame.rect.columns, frame.rect.rows, p.background);
    draw(frame, 2, 4, "Resize to at least 80 columns × 24 rows.", p.amber);
    return;
  }
  if (job?.track) return track.view(frame, job.controller.signal.aborted);
  banner(frame);
  if (job) {
    const { x, y, width } = card(frame, 8);
    rule(frame, x, y, width, job.title);
    draw(frame, x, y + 2, job.controller.signal.aborted ? "Stopping…" : "Working…", p.white, p.surface, false, width);
    shortcuts(frame, x, y + 5, [["Esc", "Cancel"], ["Ctrl+C", "Quit"]]);
  } else {
    ({ source: drawSource, browse: drawBrowser, setup: drawSetup, player: renderPractice, formats: renderFormats, saved: renderSaved, help: renderHelp })[page](frame);
  }
  if (failure || notice) draw(frame, 3, frame.rect.rows - (page === "player" ? 1 : 2), failure || notice, failure ? p.red : p.green, p.background, false, frame.rect.columns - 6);
  else if (page === "player" && !job && result?.pull_off_recovery_enabled && result.pull_offs_recovered) {
    const count = result.pull_offs_recovered;
    draw(frame, 3, frame.rect.rows - 1, `Recovered ${count} pull-off ${count === 1 ? "note" : "notes"}.`, p.muted);
  }
  if (playback) frame.animate();
}

const editor = createTextEditing();
function editInput(value: string, key: Key) {
  if (key.ctrl && key.base === "u") { inputCursor = 0; return ""; }
  const edit = editor.edit({ value, cursor: inputCursor }, key);
  if (!edit) return value;
  inputCursor = edit.cursor;
  return edit.value.replace(/[\x00-\x1F\x7F-\x9F]/g, " ");
}

function playerKeys(key: Key, frame: Frame) {
  if (key.base === "o") { resetAudio(); page = "source"; recentIndex = -1; inputCursor = source.length; }
  else if (key.base === "t") {
    resetAudio();
    page = "setup";
    setupPrepared = prepared;
    setupEvidenceOffset = 0;
    draftWorkDir = workDir;
    tuningDraft = tuning.join(" ");
    inputCursor = tuningDraft.length;
    capoDraft = capo;
    reviewDepthDraft = reviewDepth;
  } else if (key.base === "e") { resetAudio(); page = "formats"; }
  else if (key.base === "space") {
    if (playback) resetAudio();
    else { followPlayhead = true; startAudio(); }
  }
  else if (key.base === "f") followPlayhead = true;
  else if (key.name === "pageup" || key.name === "pagedown") {
    const visible = visibleSections(frame.rect.rows);
    scrollTab(key.name === "pageup" ? -visible : visible, visible);
  }
  else if (key.base === "left" || key.base === "right") seek(currentTime() + (key.base === "left" ? -0.5 : 0.5), Boolean(playback));
  else if (key.text === "?") { resetAudio(); page = "help"; }
  else if (key.name === "home" || key.name === "end") seek(key.name === "home" ? 0 : duration());
  else if (key.name === "up" || key.name === "down") {
    const now = currentTime();
    const target = key.name === "up" ? notes.findLast(note => note.start < now) : notes.find(note => note.start > now);
    if (target) seek(target.start, Boolean(playback));
  } else if (key.base === "r") {
    const resume = Boolean(playback);
    const at = currentTime();
    if (rangeStart === undefined) {
      if (duration() - at < 0.1) { failure = "Move back to mark the start of a loop."; return true; }
      rangeStart = at;
      if (!loop) return true;
      resetAudio();
      loop = undefined;
    } else if (at < rangeStart + 0.1) {
      failure = "Move at least 0.1 seconds past the start, then press R again.";
      return true;
    } else {
      resetAudio();
      loop = { start: rangeStart, end: at };
      position = rangeStart;
      followPlayhead = true;
      rangeStart = undefined;
    }
    if (resume) startAudio();
  } else if (key.base === "a" || key.text === "[" || key.text === "]" || key.base === "l") {
    const resume = Boolean(playback);
    resetAudio();
    if (key.base === "a") playMode = playMode === "Tab" ? "Source" : "Tab";
    else if (key.base === "l") {
      const start = Math.floor(Math.min(position, duration() - 0.001) / 4) * 4;
      loop = loop || rangeStart !== undefined ? undefined : { start, end: Math.min(start + 4, duration()) };
      rangeStart = undefined;
    } else speedIndex = clamp(speedIndex + (key.text === "[" ? -1 : 1), 0, speeds.length - 1);
    if (resume) startAudio();
  } else if (key.base === "z") {
    const start = firstSection * zoom;
    zoom = zoom === 8 ? 4 : zoom === 4 ? 2 : 8;
    firstSection = sectionAt(start);
  }
  else if (["-", "+", "="].includes(key.text)) shiftPitch(key.text === "-" ? -1 : 1);
  else return false;
  return true;
}

function stop() {
  job?.controller.abort();
  track.dispose();
  resetAudio();
}

function keys(key: Key, frame: Frame) {
  if (key.mouse) {
    const { action, button, x } = key.mouse;
    if (action === "move") return true;
    if (scrub && button === "left" && (action === "drag" || action === "release")) {
      // Keep the preview silent until release so dragging doesn't spawn a player per cell.
      position = scrub.timeAt(x);
      if (action === "release") {
        seek(position, scrub.resume && position < duration());
        scrub = undefined;
      }
      return true;
    }
    const hit = mouseAction(frame, key.mouse);
    if (!hit) return false;
    scrub = undefined;
    if (typeof hit === "function") {
      failure = notice = "";
      hit(x);
      return true;
    }
    key = buttonKey(hit);
    if (key.ctrl && key.base === "c") { stop(); close(); return true; }
  }
  scrub = undefined;
  if (key.ctrl && key.base === "c") return false;
  if (job) {
    if (job.controller.signal.aborted) return false;
    if (key.name !== "escape") return !!job.track && track.keys(key);
    job.controller.abort();
    if (job.track) track.stop();
    return true;
  }
  failure = notice = "";
  if (key.base === "q" && ["player", "saved", "formats", "help"].includes(page)) { stop(); close(); }
  else if (page === "source") {
    if (key.name === "tab") openFolder(browseDirectory);
    else if (key.name === "f2" && !recent.length && !source) { source = sample; inputCursor = sample.length; }
    else if (key.name === "down" || key.name === "up") recentIndex = clamp(recentIndex + (key.name === "down" ? 1 : -1), -1, recent.length - 1);
    else if (key.name === "enter") {
      const tab = recent[recentIndex];
      if (tab) openPractice(tab.result, tab.prepared, tab.workDir, tab.tuning, tab.capo);
      else prepareSource();
    }
    else if (key.name === "escape") { if (result) page = "player"; else close(); }
    else { recentIndex = -1; source = editInput(source, key); }
  } else if (page === "browse") {
    if (key.name === "escape") { folder = undefined; page = "source"; }
    else if (key.name === "left") browseUp();
    else if (key.name === "enter" || key.name === "up" || key.name === "down") return folder?.navigate?.(key) ?? false;
    else if (key.name === "f2") showAllFiles = !showAllFiles;
    else if (key.name === "f3") openFolder(homedir());
    else return false;
  } else if (page === "setup") {
    if (key.name === "enter") extract();
    else if (key.name === "escape") { page = result ? "player" : "source"; inputCursor = source.length; }
    else if (key.name === "up" || key.name === "down") capoDraft = clamp(capoDraft + (key.name === "up" ? 1 : -1), 0, 12);
    else if (key.name === "pageup" || key.name === "pagedown") {
      const width = Math.max(1, Math.min(88, frame.rect.columns - 6) - 6);
      const last = Math.max(0, setupEvidenceLines(width).length - 3);
      const current = Math.min(setupEvidenceOffset, last);
      setupEvidenceOffset = clamp(current + (key.name === "pageup" ? -3 : 3), 0, last);
    }
    else if (["f2", "f3", "f4"].includes(key.name)) { tuningDraft = presets[Number(key.name[1]) - 2]; inputCursor = tuningDraft.length; }
    else if (provider === "openai" && (key.name === "f5" || key.name === "f6")) reviewDepthDraft = key.name === "f6" ? "full" : "standard";
    else tuningDraft = editInput(tuningDraft, key);
  } else if (page === "formats") {
    if (key.name === "escape") page = "player";
    else if (key.name === "up" || key.name === "down") formatIndex = clamp(formatIndex + (key.name === "up" ? -1 : 1), 0, formats.length - 1);
    else if (key.base === "space") toggleFormat();
    else if (key.name === "enter") exportTabs();
  } else if (page === "help") {
    if (key.name === "escape" || key.text === "?" || key.name === "enter") page = "player";
  } else if (page === "saved") {
    if (key.base === "c") { frame.copy(exportDirectory()); notice = "Folder path sent to the terminal clipboard."; }
    if (key.name === "escape" || key.name === "enter") page = "player";
  } else return playerKeys(key, frame);
  return true;
}

export const terminal = { mouse: true, view, keys, onSignal: stop, refreshLibrary };

if (import.meta.main) {
  if (!process.stdin.isTTY || !process.stdout.isTTY) {
    console.error("Run video-to-tab in an interactive terminal.");
    process.exit(1);
  }
  const app = runApp(terminal);
  redraw = app.redraw;
  close = app.stop;
  if (source) { prepareSource(); redraw(); }
  else void refreshLibrary();
  process.exitCode = await app.done();
  stop();
}

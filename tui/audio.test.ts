import assert from "node:assert/strict";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { audioStats, playAudio, PlaybackClock, playbackNotes, pluckPcm, sounding } from "./audio.ts";

test("the playhead waits for audio and follows its clock across a seek at half speed", () => {
  const clock = new PlaybackClock(12, 16, 0.5);
  assert.equal(clock.ready, false);
  assert.equal(clock.position(3000), 12);
  clock.update(-0.02, 3000);
  assert.equal(clock.position(3010), 12);
  assert.equal(clock.ready, false);
  clock.update(0.04, 3060);
  assert.equal(clock.ready, true);
  assert.equal(clock.position(3080), 12.03);
  // A stall must not let the terminal keep playing on its own.
  assert.equal(clock.position(8000), 12.07);
  clock.update(0.05, 8000);
  assert.equal(clock.position(8000), 12.07);
  clock.update(6.5, 9500);
  assert.equal(clock.position(9500), 15.25);
  clock.update(8.1, 11000);
  assert.equal(clock.position(11000), 16);
});

test("ffplay clock reports can arrive split, batched or mixed with diagnostics", () => {
  const times: number[] = [];
  const read = audioStats(time => times.push(time));
  read("    nan    :  0.000 fd=   0\r\x1b[2K\rInput #0, s16le, from 'pipe:0':\n  -0.");
  read("02 M-A: 0.000 fd=   0\r  0.03 M-");
  read("A: -0.000 fd=  0\r  24.01 M-A: 0.000 fd= 0\n");
  assert.deepEqual(times, [-0.02, 0.03, 24.01]);
});

test("frets light up at individual plucks and stop at release or a new pluck on that string", () => {
  const first = { start: 1.11, end: 3, string: 1, fret: 2, pitch: 66 };
  const second = { start: 1.13, end: 2, string: 6, fret: 4, pitch: 44 };
  const third = { start: 1.18, end: 1.32, string: 1, fret: 4, pitch: 68 };
  const notes = playbackNotes([{ time: 1.11, notes: [second, first] }, { time: 1.18, notes: [third] }]);
  const lit = (seconds: number) => notes.filter(note => sounding(note, seconds)).map(note => note.pitch);
  assert.deepEqual(lit(1.109), []);
  assert.deepEqual(lit(1.11), [66]);
  assert.deepEqual(lit(1.13), [66, 44]);
  assert.deepEqual(lit(1.18), [44, 68]);
  assert.deepEqual(lit(1.32), [44]);
  assert.deepEqual(lit(2), []);
  assert.equal(first.end, 3, "playback should not change the saved events");
});

test("synthesis and highlighting agree at a nonzero start, across blocks and at different speeds", () => {
  const note = { start: 23.9, end: 24.6, string: 1, fret: 2, pitch: 66 };
  for (const speed of [0.5, 1, 1.25]) {
    const start = 23;
    const pcm = Buffer.concat([...pluckPcm({ notes: [note], start, end: 25, speed })]);
    const sample = (time: number) => Math.round((time - start) * 22050 / speed) * 2;
    assert.equal(pcm.length, sample(25));
    assert.ok(pcm.subarray(0, sample(note.start)).every(byte => byte === 0));
    assert.ok(pcm.subarray(sample(note.end)).every(byte => byte === 0));
    for (const time of [23.91, 23.999, 24.01, 24.25, 24.55]) {
      assert.ok(sounding(note, time));
      assert.ok(pcm.subarray(sample(time), sample(time + 0.005)).some(byte => byte !== 0));
    }
  }
});

test("both modes report audio time and stopping playback cancels further updates", { timeout: 10000 }, async t => {
  // Use SDL's silent output device, including on headless Linux CI.
  process.env.SDL_AUDIODRIVER = process.env.SDL_AUDIO_DRIVER = "dummy";
  const video = fileURLToPath(new URL("../tests/fixtures/string-crossing.mp4", import.meta.url));
  for (const source of ["Tab", "Source"] as const) {
    const times: number[] = [];
    await playAudio({ video, notes: [], source, start: 0.2, end: 0.5, speed: 0.5 }, t.signal, time => times.push(time));
    assert.ok(times.some(time => time > 0.3 && time < 0.65), `${source} reports output seconds`);
  }
  const controller = new AbortController();
  let reports = 0;
  const play = playAudio({ video, notes: [], source: "Tab", start: 0, end: 60, speed: 1 },
    AbortSignal.any([t.signal, controller.signal]), () => {
      reports++;
      controller.abort();
    });
  await assert.rejects(play);
  assert.equal(reports, 1);
});

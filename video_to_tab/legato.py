"""Recover quiet open-string pull-offs behind stronger fretted attacks."""

import math
from bisect import bisect_left, bisect_right, insort
from collections import defaultdict
from pathlib import Path
import subprocess
from tempfile import TemporaryFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


SAMPLE_RATE = 22_050
WINDOW_SAMPLES = 1536
HOP_SAMPLES = 110
FFT_SAMPLES = 8192
HOP_SECONDS = HOP_SAMPLES / SAMPLE_RATE
HANN_WINDOW = np.hanning(WINDOW_SAMPLES)
PARTIALS = np.arange(1, 7)
BEFORE_STEPS = np.arange(-13, -5)
AFTER_STEPS = np.arange(6, 14)
ENERGY_FLOOR = 1e-4
REPEAT_GUARD_SECONDS = 0.13


def partial_bins(pitch):
    frequency = 440 * 2 ** ((pitch - 69) / 12)
    return np.rint(frequency * PARTIALS * FFT_SAMPLES / SAMPLE_RATE).astype(int)


def harmonic_amplitude(spectrum, bins):
    return np.maximum.reduce(
        [spectrum[:, bins - 1], spectrum[:, bins], spectrum[:, bins + 1]]
    )


def amplitude_change(after, before):
    return 20 * np.log10((after + ENERGY_FLOOR) / (before + ENERGY_FLOOR))


def near_known_onset(onsets, start):
    near = bisect_left(onsets, start - REPEAT_GUARD_SECONDS)
    return near < len(onsets) and onsets[near] < start + REPEAT_GUARD_SECONDS


def candidate_transition(
    audio, first_frame, last_frame, predecessor_pitch, targets, onsets
):
    """Find the strongest corroborated pitch change after one known note."""
    first_sample = (first_frame + BEFORE_STEPS[0]) * HOP_SAMPLES - WINDOW_SAMPLES // 2
    last_sample = (last_frame + AFTER_STEPS[-1]) * HOP_SAMPLES + WINDOW_SAMPLES // 2
    windows = sliding_window_view(audio[first_sample:last_sample], WINDOW_SAMPLES)[
        ::HOP_SAMPLES
    ]
    spectrum = np.abs(np.fft.rfft(windows * HANN_WINDOW, n=FFT_SAMPLES)) / (
        WINDOW_SAMPLES / 4
    )
    centers = np.arange(first_frame, last_frame + 1)
    times = centers * HOP_SECONDS
    indices = centers - first_frame - BEFORE_STEPS[0]
    before = indices[:, None] + BEFORE_STEPS
    after = indices[:, None] + AFTER_STEPS
    preceding = harmonic_amplitude(spectrum, partial_bins(predecessor_pitch))
    preceding_drop = np.median(
        amplitude_change(
            np.median(preceding[before], axis=1), np.median(preceding[after], axis=1)
        ),
        axis=1,
    )
    peak = np.max(spectrum[:, 8:], axis=1)[after].max(axis=1) + ENERGY_FLOOR

    best = None
    for pitch in targets:
        partials = harmonic_amplitude(spectrum, partial_bins(pitch))
        sustained = np.median(partials[after], axis=1)
        second_rise = amplitude_change(sustained, np.median(partials[before], axis=1))[
            :, 1
        ]
        relative = sustained / peak[:, None]
        # Require an audible fundamental and a clear octave rise while the
        # fretted note falls. The second partial separates nearby pitches
        # better than the fundamental does in a short time window.
        eligible = (
            (preceding_drop >= 2.5)
            & (second_rise >= 10)
            & (relative[:, 0] >= 0.05)
            & (relative[:, 1] >= 0.037)
        )
        for index in np.flatnonzero(eligible):
            start = float(times[index])
            if near_known_onset(onsets[pitch], start):
                continue
            score = float(second_rise[index] + 0.6 * min(preceding_drop[index], 12))
            if best is None or score > best[0]:
                best = (score, start, pitch)
    return best


def recover_pull_offs(
    video: Path, detected: list[dict], tuning: list[int], playable_frets: int
) -> list[dict]:
    """Return additional note events for likely releases to an open string.

    Tuning contains sounding open-string pitches, with capo already accounted
    for. The pass looks between separated attacks and limits the search to
    nearby frets above a supported open string. It leaves longer and fretted
    legato transitions to the main detector.
    """
    opens = sorted(set(tuning))
    targets_by_pitch = {}
    for pitch in {note["pitch"] for note in detected}:
        if partial_bins(pitch)[-1] >= FFT_SAMPLES // 2 - 1:
            continue
        targets = [
            open_pitch
            for open_pitch in opens
            if 0 < pitch - open_pitch <= min(4, playable_frets)
        ]
        if targets:
            targets_by_pitch[pitch] = targets
    if not targets_by_pitch:
        return []

    ordered = sorted(detected, key=lambda note: note["start"])
    starts = [note["start"] for note in ordered]
    onsets = defaultdict(list)
    for note in ordered:
        onsets[note["pitch"]].append(note["start"])

    recovered = []
    with TemporaryFile() as decoded:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(video),
                "-vn",
                "-af",
                "aresample=async=1:first_pts=0",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
            stdout=decoded,
            check=True,
        )
        frame_count = decoded.tell() // np.dtype("<f4").itemsize
        if not frame_count:
            return []
        audio = np.memmap(decoded, dtype="<f4", mode="r", shape=(frame_count,))
        duration = frame_count / SAMPLE_RATE
        for note in ordered:
            targets = targets_by_pitch.get(note["pitch"])
            if not targets:
                continue
            first = math.ceil(max(0.10, note["start"] + 0.075) / HOP_SECONDS)
            next_index = bisect_right(starts, note["start"] + 0.037)
            next_attack = starts[next_index] if next_index < len(starts) else duration
            last = math.floor(
                min(duration - 0.11, next_attack - 0.068, note["start"] + 0.39)
                / HOP_SECONDS
            )
            if first > last:
                continue
            change = candidate_transition(
                audio, first, last, note["pitch"], targets, onsets
            )
            if change is None:
                continue
            _, start, pitch = change
            insort(onsets[pitch], start)
            recovered.append(
                {
                    "pitch": pitch,
                    "start": round(start, 5),
                    "end": round(min(duration, next_attack, start + 0.35), 5),
                    "strength": round(note["strength"] * 0.65, 3),
                    "velocity": max(1, round(note["velocity"] * 0.70)),
                }
            )
    return recovered

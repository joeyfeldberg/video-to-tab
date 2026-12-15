"""The numeric features used by the frozen microphone and phrase classifiers."""

import subprocess
from tempfile import TemporaryFile

import numpy as np
from scipy.fft import rfft

RATE = 22050
FFT = 16384
TUNING = (40, 45, 50, 55, 59, 64)


def context(time, pitch, length):
    """Local chord and melody shape, without a key, song, player or style label."""
    n = len(pitch)
    below = np.searchsorted(TUNING, pitch, side="right").clip(1, 6)
    fret = pitch - np.array(TUNING)[below - 1]
    parts = [pitch, below, fret, np.minimum(length, 2)]
    for radius in (0.050, 0.35, 1.5, 5.0):
        # Bound memory by the neighborhood rather than the whole song.
        left = np.searchsorted(time, time - radius)
        right = np.searchsorted(time, time + radius, side="right")
        rows = []
        for note, start, stop in zip(pitch, left, right):
            neighbors = pitch[start:stop]
            low, high = neighbors.min(), neighbors.max()
            rows.append(
                (
                    low,
                    high,
                    neighbors.mean(),
                    stop - start,
                    note - low,
                    high - note,
                    (neighbors < note).sum(),
                    (neighbors > note).sum(),
                )
            )
        parts.extend(np.asarray(rows).T)
    for step in (-2, -1, 1, 2):
        j = np.clip(np.arange(n) + step, 0, n - 1)
        parts += [pitch[j], pitch[j] - pitch, abs(time[j] - time).clip(max=1)]
    return np.column_stack(parts)


def overtones(audio, time, pitch, length):
    """Measure relative partial levels, tuning and dispersion in short note windows."""
    # Hann windows stay within the attack's early sustain for longer notes.
    # Floor the duration for brief notes to retain useful spectral resolution.
    width = np.rint((length - 0.015).clip(0.08, 0.18) * RATE).astype(int)
    start = np.rint((time + 0.010) * RATE).astype(int)
    offset = np.arange(width.max())
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.minimum(1, offset / width[:, None]))
    frame = audio[start[:, None] + offset]
    spectrum = np.abs(rfft((frame * window).astype("f4"), FFT, axis=1))
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    hz = f0[:, None] * np.arange(1, 21)
    indices = np.arange(len(time))[:, None]
    left = np.maximum(1, np.rint((hz * 0.979 - 2) * FFT / RATE).astype(int))
    right = np.minimum(FFT // 2 - 1, np.rint((hz * 1.031 + 2) * FFT / RATE).astype(int))
    # Gather only the local maximum in each pitch-dependent band.
    center = np.array(
        [
            [
                lower + row[lower : upper + 1].argmax() if lower < upper else 1
                for lower, upper in zip(lo, hi)
            ]
            for row, lo, hi in zip(spectrum, left, right)
        ]
    )
    bins = np.log(
        np.maximum(
            1e-9, spectrum[indices[:, :, None], center[:, :, None] + np.arange(-1, 2)]
        )
    )
    a, b, c = np.moveaxis(bins, 2, 0)
    peak = center + (0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-5)).clip(-0.5, 0.5)
    valid = (center > left) & (center < right) & (hz < 7800)
    db = np.where(valid, (20 / np.log(10)) * b, -200)
    rel = (db - db.max(axis=1, keepdims=True)).clip(-60, 0)
    cents = 1200 * np.log2(peak * RATE / FFT / hz)
    # Estimate the stretch of partials with frequency. Each isolated partial
    # pair votes once. Farther-apart pairs carry more information.
    usable = valid & (rel > -40) & (abs(cents) < 35)
    first, last = np.triu_indices(hz.shape[1], 2)
    x = (hz / 3000) ** 2
    slopes = (cents[:, last] - cents[:, first]) / (x[:, last] - x[:, first])
    support = usable[:, first] & usable[:, last]
    dispersion = np.array(
        [
            np.median(s[use]) if use.sum() >= 3 else -100.0
            for s, use in zip(slopes, support)
        ]
    )
    tuning = np.array(
        [
            np.median(d[use]) if use.any() else -100.0
            for d, use in zip(cents[:, :5], usable[:, :5])
        ]
    )
    return np.column_stack(
        [
            dispersion,
            tuning,
            usable.sum(axis=1),
            rel[:, :14],
            np.where(usable[:, :12], cents[:, :12] - tuning[:, None], -100),
        ]
    )


def extract(video, notes):
    """Keep the mono signal on disk and process up to 64 note windows per FFT batch."""
    time, pitch, length = np.array(
        [(n["start"], n["pitch"], n["end"] - n["start"]) for n in notes]
    ).T
    with TemporaryFile() as samples:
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
                str(RATE),
                "-f",
                "f32le",
                "-",
            ],
            check=True,
            stdout=samples,
        )
        samples.truncate(max(samples.tell(), round(time[-1] * RATE) * 4) + RATE * 4)
        audio = np.memmap(samples, dtype="<f4", mode="r")
        acoustic = np.vstack(
            [
                overtones(
                    audio, time[i : i + 64], pitch[i : i + 64], length[i : i + 64]
                )
                for i in range(0, len(time), 64)
            ]
        )
        del audio
    return context(time, pitch, length).astype("f4"), acoustic.astype("f4")

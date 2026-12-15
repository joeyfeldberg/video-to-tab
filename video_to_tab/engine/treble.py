"""Attribute a bright attack before reconsidering a vetoed slur."""

from bisect import bisect_left, bisect_right

import numpy as np

from . import melody
from .articulation import _hz

_MS = melody._MS
_WINDOW = np.hanning(36 * _MS)
_BINS = melody._BINS
_TREBLE = (_BINS >= 3500) & (_BINS <= 9500)


def _quiet_melody(x, pitch, upper):
    """A second, quieter pluck can hide under a bright high string."""
    # In the settled destination, measure its own high harmonics relative
    # to its own body, skipping every harmonic the upper note can mask.
    amp = abs(np.fft.rfft(x[-len(melody._WIN) :] * melody._WIN, melody._FFT))
    root = _hz(pitch)
    harmonics = root * np.arange(1, 19)
    clean = harmonics[melody._distance(harmonics, upper) > 90]
    body = clean[clean <= 6 * root]
    high = clean[(clean >= 8 * root) & (clean <= 9500)]
    if len(body) < 2 or len(high) < 3:
        return False

    def peaks(freq):
        i = np.rint(freq * melody._FFT / melody.RATE).astype(int)
        return amp[i[:, None] + np.arange(-10, 11)].max(axis=1)

    return np.median(peaks(high)) < 0.02 * np.linalg.norm(peaks(body))


def _attributed(x, pitch, upper, evidence):
    """Require a single attack and new upper-string harmonics in its tail."""
    frames = np.lib.stride_tricks.sliding_window_view(x, len(melody._ATTACK))[::_MS]
    spectra = abs(np.fft.rfft(frames * melody._ATTACK))[:, melody._HIGH]
    flux = np.linalg.norm(np.maximum(0, spectra[4:] - spectra[:-4]), axis=1)
    # Refer a four-ms flux measurement to the midpoint of its frame centres.
    offsets = np.arange(len(flux)) - len(flux) // 2
    flux[abs(offsets) > 24] = 0
    i = flux.argmax()
    second = flux[abs(offsets - offsets[i]) > 8].max() / max(flux[i], 1e-10)

    # Allow for a noisy first few ms. A broadband click alone cannot explain
    # the veto, even if a quieter accompanying note is also present.
    center = melody._RADIUS + offsets[i] * _MS

    def spectrum(ms):
        start = center + ms * _MS
        return abs(np.fft.rfft(x[start : start + len(_WINDOW)] * _WINDOW, melody._FFT))

    prior, tail = spectrum(-42), spectrum(3)
    power = np.maximum(0, tail - prior) ** 2
    fresh = power[_TREBLE]
    # Compare band energies with the FFT padding and window energies removed.
    # A trace of ringing after a much larger scrape is insufficient evidence.
    tail_level = np.sqrt(fresh.sum()) / np.sqrt(melody._FFT * (_WINDOW @ _WINDOW))
    attack_level = flux[i] / np.sqrt(
        len(melody._ATTACK) * (melody._ATTACK @ melody._ATTACK)
    )
    if tail_level < 0.25 * attack_level:
        return False
    hz = _BINS[_TREBLE]
    radius = np.maximum(45, 0.01 * hz)
    melody_bins = melody._distance(hz, _hz(pitch)) < radius
    total = max(fresh.sum(), 1e-15)
    best = 0
    for root, offset in upper:
        if abs(offset - offsets[i]) > 15:
            continue
        # Verify onset of a low harmonic near the expected pitch too.
        low = (_BINS < 4.5 * root) & (melody._distance(_BINS, root) < 35)
        if power[low].sum() < 0.05 * (tail**2).sum():
            continue
        if not _quiet_melody(x, pitch, root):
            continue
        other = melody._distance(hz, root) < radius
        # Harmonics shared with the melody cannot distinguish the two strings.
        unique = fresh[other & ~melody_bins].sum()
        best = max(best, min(fresh[other].sum(), 3 * unique) / total)

    evidence.update(
        upper_treble=round(float(best), 3), second_attack=round(float(second), 3)
    )
    return best >= 0.80 and second <= 0.4


def refine(audio, events, links, *, original_events=None, audit=None):
    """Keep every earlier call and reconsider only explicit bright-attack vetoes."""
    rows = []
    result = melody.refine(
        audio, events, links, original_events=original_events, audit=rows
    )
    # Only transitions passing all the continuity and glide checks have
    # a noise measurement. Require stronger continuity and no melody gain
    # to override the veto, using the same precision as the audit.
    candidates = [
        row
        for row in rows
        if not row["marked"]
        and "noise_db" in row
        and row["gain"] <= 0
        and row["cost"] <= 0.30
    ]
    if audit is not None:
        audit.extend(rows)
    if not candidates:
        return result

    notes = [n for e in events for n in e["notes"]]
    ordered = sorted(notes, key=lambda n: n["start"])
    starts = [n["start"] for n in ordered]
    for row in candidates:
        i, j = row["source"], row["target"]
        a, b = notes[i], notes[j]
        t = b["start"]
        upper = [
            (_hz(n["pitch"]), (n["start"] - t) * 1000)
            for n in ordered[
                bisect_left(starts, t - 0.025) : bisect_right(starts, t + 0.025)
            ]
            if n["string"] not in (None, b["string"])
            and n["pitch"] > max(a["pitch"], b["pitch"])
            and abs(n["start"] - t) <= 0.025
            and n["end"] >= t + 0.045
        ]
        if not upper:
            continue
        c = round(t * melody.RATE)
        if _attributed(
            audio[c - melody._RADIUS : c + melody._RADIUS], b["pitch"], upper, row
        ):
            row["marked"] = True
            kind = "hammer_on" if a["pitch"] < b["pitch"] else "pull_off"
            result.append(dict(source=i, target=j, kind=kind, confidence=0.8))
    return sorted(result, key=lambda m: m["source"])

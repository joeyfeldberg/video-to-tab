"""Resolve short release tails at isolated, acoustically connected pitch changes."""

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..edits import add_position_candidates
from . import pick_attack
from .acoustic import playable
from .articulation import SAMPLE_RATE as RATE, _hz
from .fingerings import shapes
from .gesture_fingering import PROFILES, _stretch

_FFT = 16384


def _peaks(signal, frequencies):
    """Complex partial amplitudes with phase referred to the first sample."""
    spec = np.fft.rfft(signal * np.hanning(len(signal)), _FFT)
    bins = np.rint(
        frequencies[:, None] * np.linspace(0.97, 1.03, 64) * _FFT / RATE
    ).astype(int)
    nearest = bins[np.arange(len(bins)), abs(spec[bins]).argmax(axis=1)]
    return nearest * (RATE / _FFT), spec[nearest] * (4 / len(signal))


def _replacement(audio, a, b):
    """Require a handoff, with no appreciable interval of two voices.

    Extrapolate each note's partials from steady audio toward the transition.
    Regress the observed waveform on both templates jointly in two-cycle
    windows. An abrupt handoff itself can produce half of each template in
    one window, but sustained simultaneous activity is evidence against it.
    """
    center = round(b["start"] * RATE)
    offsets = np.arange(-round(0.058 * RATE), round(0.058 * RATE))
    signal = audio[center + offsets]

    def template(note, side):
        use = offsets * side >= round(0.017 * RATE)
        hz = _hz(note["pitch"])
        freq, gain = _peaks(signal[use], hz * np.arange(1, min(13, int(5000 / hz))))
        phase = (offsets[:, None] - offsets[use][0]) * (2 * np.pi / RATE) * freq
        return (np.cos(phase + np.angle(gain)) * abs(gain)).sum(axis=1)

    left, right = template(a, -1), template(b, 1)
    width = round(2 * RATE / _hz(min(a["pitch"], b["pitch"])))

    def inner(x, y):
        total = np.cumsum(x * y)
        return total[width:] - total[:-width]

    ll, rr, lr = inner(left, left), inner(right, right), inner(left, right)
    ly, ry = inner(left, signal), inner(right, signal)
    norm = np.maximum(1e-14, ll * rr - lr * lr)
    old = (rr * ly - lr * ry) / norm
    new = (ll * ry - lr * ly) / norm
    joint = np.minimum(old, new)
    shoulder = round(0.012 * RATE)
    return (
        min(np.median(old[:shoulder]), np.median(new[-shoulder:])) > 0.85
        and max(abs(np.median(old[-shoulder:])), abs(np.median(new[:shoulder]))) < 0.15
        and 0.30 < joint.max() < 0.66
        and (joint > 0.45).sum() < 0.004 * RATE
    )


def _glide(audio, a, b):
    """Veto sustained intermediate pitch on two or more audible partials.

    An abrupt pitch step can look continuous within a single FFT window.
    Require motion for 30 ms, longer than our 20 ms analysis window. Use
    each partial's observed endpoints so tuning and stiffness largely cancel.
    """
    center = round(b["start"] * RATE)
    hop = round(0.002 * RATE)
    width = 10 * hop
    signal = audio[center - 35 * hop : center + 35 * hop]
    frames = sliding_window_view(signal, width)[::hop]
    fft = 8192
    spectrum = abs(np.fft.rfft(frames * np.hanning(width), fft))
    threshold = 0.02 * np.median(spectrum.max(axis=1))
    hz = _hz((a["pitch"] + b["pitch"]) / 2)
    step = b["pitch"] - a["pitch"]
    limit = (abs(step) / 2 + 0.55) * np.log(2) / 12
    votes = np.zeros(len(frames), dtype=int)
    for h in range(1, 7):
        radius = min(limit, 0.42 / h)
        middle = h * hz * fft / RATE
        lo, hi = round(middle * (1 - radius)), round(middle * (1 + radius))
        if hi >= spectrum.shape[1]:
            continue
        peaks = lo + spectrum[:, lo:hi].argmax(axis=1)
        if np.median(spectrum[np.arange(len(peaks)), peaks]) < threshold:
            continue
        pitch = 12 * np.log2(peaks / middle)
        start, end = np.median(pitch[:9]), np.median(pitch[-9:])
        if (end - start) * np.sign(step) < 0.4:
            continue
        progress = (pitch - start) / (end - start)
        votes += (progress > 0.2) & (progress < 0.8)
    return sliding_window_view(votes >= 2, 15).all(axis=1).any()


def _matches(audio, note, stretch):
    """Check the other endpoint independently, including short attacks.

    A short note may not suffice to estimate stiffness from scratch. Given
    a proposed stretch, only one parameter (overall tuning) remains free.
    Require support across a wide frequency range to constrain the slope.
    """
    start = round((note["start"] + 0.010) * RATE)
    stop = round((note["end"] - 0.003) * RATE)
    x = audio[start : min(stop, start + round(0.15 * RATE))]
    if len(x) < 0.045 * RATE:
        return False
    hz = _hz(note["pitch"])
    harmonics = hz * np.arange(1, min(25, int(5000 / hz)))
    predicted = harmonics * np.sqrt(
        1 + stretch * np.log(2) / 600 * (harmonics / 3000) ** 2
    )
    freq, gain = _peaks(x, predicted)
    strong = abs(gain) > max(1e-8, 0.004 * abs(gain).max())
    if strong.sum() < 7:
        return False
    tuning = np.median((freq / predicted)[strong])
    close = strong & (abs(freq - predicted * tuning) < max(3, 0.28 * RATE / len(x)))
    return close.sum() >= max(7, 0.65 * strong.sum()) and np.ptp(freq[close]) > 2400


def _placement(audio, a, b, tuning, frets):
    """Choose between the two assigned strings using stiffness as the anchor."""
    trimmed = dict(a, end=min(a["end"], b["start"]))
    notes = (trimmed, b)
    measured = []
    uncertain = []
    for n in notes:
        fit = _stretch(audio, n)
        if fit:
            stretch, error, count, support = fit
            if count >= 7 and support >= 0.55 and error <= 0.10 * stretch:
                measured.append(stretch)
                continue
        uncertain.append(n)
    if not measured or max(measured) > 1.25 * min(measured):
        return None
    value = np.mean(measured)
    # Even a consistent string model cannot establish an instrument's
    # gauge. Leave plausible open strings and unsupported gauges alone.
    mismatch = np.min(abs(np.log(value / PROFILES)), axis=0)
    if any(n["fret"] == 0 and mismatch[n["string"] - 1] < np.log(2) for n in notes):
        return None
    if not all(_matches(audio, n, value) for n in uncertain):
        return None
    options = [
        n["string"]
        for n in notes
        if all(1 <= m["pitch"] - tuning[n["string"] - 1] <= frets for m in notes)
    ]
    if options:
        best = min(options, key=lambda s: mismatch[s - 1])
        if mismatch[best - 1] < np.log(1.5):
            return best
    return None


def _connected(moving, neighbor, gap):
    """Protect a possible existing legato link to a neighboring event."""
    return gap <= 0.045 and any(
        n["string"] == moving["string"] and n["pitch"] != moving["pitch"]
        for n in neighbor["notes"]
    )


def refine(audio, events, tuning, frets, *, capo=0):
    """Refine Fast placements before articulation. Audio is a path or mono at RATE."""
    stats = dict(
        changed=0,
        shortened=0,
        connected=0,
        unchanged_timing=0,
        open_changed=0,
        measured=0,
        glides=0,
        rejected_unplayable=False,
    )
    if capo or tuple(tuning) != (64, 59, 55, 50, 45, 40) or len(events) < 2:
        return events, stats

    edits = {}
    ringing = 0.0
    for i, (first, second) in enumerate(zip(events, events[1:])):
        previous = ringing
        ringing = max(ringing, *(n["end"] for n in first["notes"]))
        if i - 1 in edits or len(first["notes"]) != 1 or len(second["notes"]) != 1:
            continue
        a, b = first["notes"][0], second["notes"][0]
        delay = b["start"] - a["start"]
        overlap = a["end"] - b["start"]
        if not (
            previous <= a["start"]
            and (i + 2 == len(events) or b["end"] <= events[i + 2]["time"])
            and a["string"] != b["string"]
            and 1 <= abs(a["pitch"] - b["pitch"]) <= 4
            and 0.065 <= delay <= 0.55
            and -0.025 <= overlap <= min(0.025, 0.25 * delay)
            and b["end"] - b["start"] >= 0.065
        ):
            continue
        if isinstance(audio, (str, Path)):
            audio = pick_attack.read_audio(audio)
        if not 0.10 <= b["start"] <= len(audio) / RATE - 0.10:
            continue
        stats["measured"] += 1
        decision, evidence = pick_attack._decision(audio, a, b, [])
        if (
            decision != "legato"
            or evidence["dominance"] < 0.90
            or evidence["attack"] > -30
            or evidence["rebound_db"] > 4
        ):
            continue
        string = _placement(audio, a, b, tuning, frets)
        if string is None or not _replacement(audio, a, b):
            continue
        if (
            string != a["string"]
            and i
            and _connected(a, events[i - 1], a["start"] - previous)
        ):
            continue
        if string != b["string"] and i + 2 < len(events):
            following = events[i + 2]
            if _connected(b, following, following["time"] - b["end"]):
                continue
        if _glide(audio, a, b):
            stats["glides"] += 1
            continue
        edits[i] = string
    if not edits:
        return events, stats
    result = [{**e, "notes": [dict(n) for n in e["notes"]]} for e in events]
    shortened = opened = 0
    for i, string in edits.items():
        a, b = (e["notes"][0] for e in result[i : i + 2])
        if a["end"] > b["start"]:
            a["end"] = b["start"]
            shortened += 1
        for n in (a, b):
            if n["string"] != string:
                opened += int(n["fret"] == 0)
                n.update(string=string, fret=n["pitch"] - tuning[string - 1])
    if not playable(result):
        stats["rejected_unplayable"] = True
        return events, stats
    if any("position_candidates" in n for e in events for n in e["notes"]):
        add_position_candidates(
            result, [shapes(e["notes"], tuning, frets) for e in result]
        )
    stats.update(
        changed=len(edits),
        connected=len(edits),
        shortened=shortened,
        unchanged_timing=len(edits) - shortened,
        open_changed=opened,
    )
    return result, stats

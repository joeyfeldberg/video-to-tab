"""Revisit string crossings in fast, recurring, single-voice figures."""

import numpy as np

from ..edits import add_position_candidates
from .acoustic import playable
from .fingerings import shapes
from .gesture_fingering import RATE, _evidence, _signal, _stretch


def _runs(events):
    """Keep short release tails for context but never move a sounding grip."""
    run = []
    ringing = 0.0
    for i, event in enumerate(events):
        notes = event["notes"]
        n = notes[0]
        solo = len(notes) == 1 and ringing <= n["start"] + 0.025
        if run:
            prev = run[-1][1]
            gap = n["start"] - prev["start"]
            if (
                not solo
                or not 0.04 <= gap <= 0.28
                or n["start"] - prev["end"] > 0.075
                or abs(n["pitch"] - prev["pitch"]) > 4
            ):
                yield from _registers(run)
                run = []
        if solo:
            clear = ringing <= n["start"] and (
                i + 1 == len(events) or n["end"] <= events[i + 1]["time"]
            )
            run.append((i, n, clear))
        ringing = max(ringing, *(m["end"] for m in notes))
    if run:
        yield from _registers(run)


def _registers(run):
    """Split a transposed figure where adjacent groups change register.

    Two turns a string apart can meet at a small step. Prefer to reset
    at that step if the groups have no common pitches.
    """
    pitches = [n["pitch"] for _, n, _ in run]
    start = 0
    for j in range(4, len(run) - 3):
        before, after = pitches[j - 4 : j], pitches[j : j + 4]
        if abs(sum(before) - sum(after)) >= 14 and set(before).isdisjoint(after):
            yield run[start:j]
            start = j
    yield run[start:]


def _color(audio, note):
    """Relative strengths of the first eight harmonics in the early sustain."""
    start = round((note["start"] + 0.014) * RATE)
    stop = round(min(note["end"], note["start"] + 0.105) * RATE)
    signal = audio[start:stop]
    if len(signal) < 0.04 * RATE:
        return None
    spectrum = abs(np.fft.rfft(signal * np.hanning(len(signal)), 4096))
    hz = 440 * 2 ** ((note["pitch"] - 69) / 12)
    centers = np.arange(1, 9) * hz * 4096 / RATE
    # Allow for tuning drift and short-window uncertainty.
    bins = np.rint(centers[:, None] * np.linspace(0.97, 1.03, 13)).astype(int)
    levels = spectrum[np.minimum(bins, len(spectrum) - 1)].max(axis=1)
    if levels.max() < max(1e-5, 0.2 * spectrum.max()):
        return None
    return 20 * np.log10(np.maximum(0.01, levels / levels.max()))


def _returns(notes):
    """Locate compact returns such as A-B-A or A-B-C-A, independent of phase."""
    pitches = [n["pitch"] for n in notes]
    for j, pitch in enumerate(pitches):
        for i in range(j - 2, max(-1, j - 6), -1):
            if pitches[i] == pitch and pitches[j - 1] != pitch:
                window = pitches[i : j + 1]
                if max(window) - min(window) <= 4:
                    yield i, j
                break


def _path(notes, support, tuning, frets, penalties):
    """Estimate the underlying string, ignoring short overlapping release tails.

    Holding a fret while another finger moves a couple of frets away need
    not shift the whole hand. Charge a string crossing instead, especially
    inside a figure with recurring tone. Bound the influence of the old
    positions so repeating a motif many times cannot force a switch.
    """
    pitch = np.array([n["pitch"] for n in notes])
    fret = pitch[:, None] - np.array(tuning)
    prior = np.array([n["string"] for n in notes])[:, None] - 1
    strings = np.arange(len(tuning))
    cost = (
        0.01 * fret + 0.04 * (prior != strings) + 0.04 * np.maximum(0, fret - 10)
    ) * min(1, 20 / len(notes))
    if penalties is not None:
        cost += penalties
    cost[(fret < 0) | (fret > frets)] = np.inf
    distance = abs(strings[:, None] - strings)
    trace = []
    for j in range(1, len(notes)):
        crossing = 1.2 + 1.5 * support[j]
        transition = cost[j - 1, :, None] + crossing * distance
        trace.append(transition.argmin(axis=0))
        cost[j] += transition.min(axis=0)
    path = [int(cost[-1].argmin())]
    for step in reversed(trace):
        path.append(int(step[path[-1]]))
    return [s + 1 for s in reversed(path)]


def _crossings(strings):
    return sum(a != b for a, b in zip(strings, strings[1:]))


def refine(path, events, tuning, frets, *, capo=0):
    """Refine after dispersion placement and before generating articulation."""
    stats = {"changed": 0, "measured": 0, "runs": 0, "rejected_unplayable": False}
    if capo or tuple(tuning) != (64, 59, 55, 50, 45, 40):
        return events, stats
    audio = None
    edits = {}
    for run in _runs(events):
        if len(run) < 8:
            continue
        notes = [n for _, n, _ in run]
        original = [n["string"] for n in notes]
        if _crossings(original) < 2:
            continue
        returns = list(_returns(notes))
        if len(returns) < len(notes) / 2:
            continue
        if audio is None:
            audio = _signal(path)
        colors = [_color(audio, n) for n in notes]
        stats["measured"] += sum(c is not None for c in colors)
        support = np.zeros(len(run))
        for i, j in returns:
            if colors[i] is None or colors[j] is None:
                continue
            difference = colors[i] - colors[j]
            if np.median(abs(difference - np.median(difference))) <= 5:
                support[i + 1 : j + 1] = 1
        if support.sum() < len(run) / 2:
            continue
        stats["runs"] += 1
        # Preserve reliable string-specific evidence when present. On a
        # saturated electric signal, the stretch model often abstains.
        penalties = _evidence(
            [_stretch(audio, n) for n in notes], notes, np.asarray(tuning), frets
        )
        path_strings = _path(notes, support, tuning, frets, penalties)
        # A non-recurring lead-in or tail can belong to a different string.
        near = np.convolve(support, np.ones(7), mode="same") > 0
        proposal = [
            s if free and supported else n["string"]
            for (_, n, free), s, supported in zip(run, path_strings, near)
        ]
        if _crossings(original) - _crossings(proposal) < 2:
            continue
        for (i, n, _), s in zip(run, proposal):
            if n["string"] != s:
                edits[i] = (s, n["pitch"] - tuning[s - 1])
    if not edits:
        return events, stats
    result = [{**e, "notes": [dict(n) for n in e["notes"]]} for e in events]
    for i, (s, f) in edits.items():
        result[i]["notes"][0].update(string=s, fret=f)
    if not playable(result):
        stats["rejected_unplayable"] = True
        return events, stats
    if any("position_candidates" in n for e in events for n in e["notes"]):
        add_position_candidates(
            result, [shapes(e["notes"], tuning, frets) for e in result]
        )
    stats["changed"] = len(edits)
    return result, stats

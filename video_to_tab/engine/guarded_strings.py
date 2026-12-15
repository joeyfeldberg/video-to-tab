"""Conservative review of proposed moves inside recurring guitar figures."""

import numpy as np

from . import phrase_strings as phrase
from .acoustic import playable
from .gesture_fingering import _evidence, _signal, _stretch


def _distance(a, b):
    """Robust dB change in harmonic balance, independent of level."""
    if a is None or b is None:
        return np.nan
    delta = a - b
    return np.median(abs(delta - np.median(delta)))


def _conflicts(audio, notes, original, proposed, tuning, frets):
    """Identify places where a deliberate string alternation is plausible."""
    size = len(notes)
    protected = np.zeros(size, dtype=bool)
    crossed = np.diff(original) != 0
    pitches = [n["pitch"] for n in notes]
    # The pitches and repeated tone of an isolated trill alone cannot
    # distinguish alternating strings from a single-string ornament.
    if crossed.mean() >= 0.75 or (
        max(pitches) - min(pitches) <= 4 and crossed.mean() >= 0.5
    ):
        return ~protected

    # Also preserve a stationary picking pattern embedded in a longer
    # line. With similar tone on both strings the audio cannot settle it.
    for j in range(size - 11):
        window = pitches[j : j + 12]
        if crossed[j : j + 11].all() and max(window) - min(window) <= 4:
            protected[j : j + 12] = True

    # A tiny preference between two acoustically similar strings can
    # accumulate over many repetitions. Do not introduce a new string
    # on that basis, or discard a strongly supported existing assignment.
    penalties = _evidence(
        [_stretch(audio, n) for n in notes], notes, np.asarray(tuning), frets
    )
    if penalties is not None:
        for j, (a, b) in enumerate(zip(original, proposed)):
            gain = penalties[j, a - 1] - penalties[j, b - 1]
            protected[j] |= gain < -0.75 or (b not in original and gain < 0.75)

    colors = [phrase._color(audio, n) for n in notes]
    across = np.array([_distance(a, b) for a, b in zip(colors, colors[1:])])
    within = np.array([_distance(a, b) for a, b in zip(colors, colors[2:])])
    # Inspect embedded alternations too. Large differences between
    # neighbors relative to alternate strokes suggest two tone colors.
    for j in range(size - 7):
        if crossed[j : j + 7].sum() < 6:
            continue
        adjacent = across[j : j + 7]
        repeat = within[j : j + 6]
        if np.isfinite(adjacent).sum() < 4 or np.isfinite(repeat).sum() < 3:
            continue
        if np.nanmedian(adjacent) > max(8, 2 * np.nanmedian(repeat) + 2):
            protected[j : j + 8] = True
    return protected


def refine(path, events, tuning, frets, *, capo=0):
    """Apply the recurrence search, then retain ambiguous string crossings."""
    audio = path
    if len(events) >= 8 and not capo and tuple(tuning) == (64, 59, 55, 50, 45, 40):
        audio = _signal(path)
    result, stats = phrase.refine(audio, events, tuning, frets, capo=capo)
    stats["withheld"] = 0
    if not stats["changed"]:
        return events, stats
    for run in phrase._runs(events):
        notes = [n for _, n, _ in run]
        original = [n["string"] for n in notes]
        proposed = [result[i]["notes"][0]["string"] for i, _, _ in run]
        if original == proposed:
            continue
        blocked = _conflicts(audio, notes, original, proposed, tuning, frets)
        final = [a if hold else b for a, b, hold in zip(original, proposed, blocked)]
        if phrase._crossings(original) - phrase._crossings(final) < 2:
            final = original
        for (i, n, _), before, after in zip(run, proposed, final):
            if before != after:
                result[i]["notes"][0] = dict(n)
                stats["withheld"] += 1
    stats["changed"] -= stats["withheld"]
    if not stats["changed"]:
        return events, stats
    if not playable(result):
        stats.update(changed=0, rejected_unplayable=True)
        return events, stats
    return result, stats

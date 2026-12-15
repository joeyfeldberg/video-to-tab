"""Use repeating, transposed figures to disambiguate fast slurs from returns."""

from pathlib import Path
from statistics import median

import numpy as np

from . import pick_attack, robust_slurs
from .articulation import SAMPLE_RATE, _hz


def _runs(notes):
    """Single melodic lines only. A change of assigned string can split a pair,
    but does not interrupt the sound or pulse used to assess adjacent attacks.
    """
    run = []
    for i in sorted(range(len(notes)), key=lambda i: notes[i]["start"]):
        n = notes[i]
        start = n["start"]
        if run:
            prev = notes[run[-1]]
            if (
                not 0.055 <= start - prev["start"] <= 0.30
                or start - prev["end"] > 0.065
                or abs(n["pitch"] - prev["pitch"]) > 5
            ):
                if len(run) >= 16:
                    yield run
                run = []
        run.append(i)
    if len(run) >= 16:
        yield run


def _grouping(notes):
    """Find a repeated pair that moves as a unit.

    In an oscillating figure, a hand shift may replace both pitches together.
    Count changes between *stable* repetitions in each direction. When a
    finger stays down, both groupings can explain the change. Such shifts,
    the initial note and a steady two-pitch trill give no vote.
    """
    pitch = np.array([n["pitch"] for n in notes])
    repeats = pitch[2:] == pitch[:-2]
    if repeats.mean() < 0.6:
        return None
    times = np.array([n["start"] for n in notes])
    periods = (times[2:] - times[:-2])[repeats]
    beat = np.median(periods)
    if np.median(abs(periods - beat)) > 0.12 * beat:
        return None
    shifts = []
    for i in range(4, len(notes) - 3):
        before, after = pitch[i - 2 : i], pitch[i : i + 2]
        step = before[1] - before[0]
        if (
            repeats[i - 4 : i - 2].all()
            and repeats[i : i + 2].all()
            and (before != after).all()
            and step * (after[1] - after[0]) > 0
            and step * (before[1] - after[0]) > 0
        ):
            shifts.append((i, 1 if step > 0 else -1))
    if len(shifts) < 2:
        return None
    # Stay near the shifts. Conflicting evidence in the neighborhood,
    # or a long tail of different material, should leave Fast alone.
    support = np.zeros(len(notes), dtype=int)
    for index, direction in shifts:
        left = max(0, index - 32)
        support[left : index + 33] += direction
    vote = sum(d for _, d in shifts)
    if abs(vote) < 0.6 * len(shifts):
        return None
    support[support * vote < 0] = 0
    return np.sign(support), repeats


def _excitation(audio, notes, repeats):
    """Compare the same pitch's partials after aligning fundamental phase.

    Identical excitation can recur despite a level change or a shift in
    attack time. Subtracting h times the fundamental phase cancels such a
    delay in partial h. Require multiple audible partials in early sustain.
    """
    offsets = np.arange(-384, 384)
    window = np.hanning(len(offsets))
    harmonics = np.arange(1, 7)
    spectra = []
    for n in notes:
        center = round((n["start"] + 0.05) * SAMPLE_RATE)
        if center < 384 or center + 384 > len(audio):
            spectra.append(np.zeros(len(harmonics)))
            continue
        phase = -2j * np.pi * _hz(n["pitch"]) * offsets / SAMPLE_RATE
        basis = np.exp(harmonics[:, None] * phase)
        spectra.append((basis * (window * audio[center + offsets])).sum(axis=1))
    spectra = np.asarray(spectra)
    level = abs(spectra)
    audible = level > np.maximum(1e-6, 0.02 * level.max(axis=1, keepdims=True))
    angle = np.angle(spectra)
    relative = angle - harmonics * angle[:, :1]
    usable = audible[:-2] & audible[2:] & repeats[:, None]
    usable &= usable[:, :1].copy()
    usable[:, 0] = False
    if usable.sum() < 20:
        return None
    lock = np.cos((relative[2:] - relative[:-2])[usable])
    change = 20 * np.log10(np.maximum(1e-8, level[2:]) / np.maximum(1e-8, level[:-2]))
    change -= np.median(change, axis=1, keepdims=True)
    return float(np.median(lock)), float(np.median(abs(change[usable])))


def _mute(audio, start):
    """A damped string can fall well below even its normal periodic troughs."""
    center = round(start * SAMPLE_RATE)
    segment = audio[center - 1200 : center + 1200]
    energy = np.cumsum(segment**2, dtype=float)
    # One millisecond is shorter than a period. Use the bottom percentile
    # of this same signal as the floor, so ordinary zero crossings count less.
    levels = 10 * np.log10(np.maximum(1e-12, energy[22:] - energy[:-22]))
    return float(np.percentile(levels, 1) - levels.min())


def _review(audio, notes, rows, result, old):
    grouping = _grouping(notes)
    if not grouping:
        return
    support, repeats = grouping
    if len(rows) < max(10, 0.35 * len(notes)):
        return
    excitation = _excitation(audio, notes, repeats)
    if excitation is None:
        return
    lock, variation = excitation
    rebound = median(r["rebound_db"] for _, r in rows)
    # Repeated phase reset coupled with a pronounced dip before the new
    # note suggests independent plucks, even with little high-frequency hiss.
    mute = median(_mute(audio, notes[j]["start"]) for j, _ in rows)
    fresh = (lock > 0.9 or mute > 5.5) and rebound > 5
    if not fresh and (
        variation < 2
        or lock > 0.6
        or median(r["dominance"] for _, r in rows) < 0.7
        or rebound > 9
        or median(r["burst_db"] for _, r in rows) > 7
    ):
        return
    for j, row in rows:
        direction = int(support[j])
        if not direction or not repeats[max(0, j - 4) : j + 2].any():
            continue
        a, b = notes[j - 1], notes[j]
        key = (row["source"], row["target"])
        step = b["pitch"] - a["pitch"]
        row.update(
            figure_direction=direction,
            repeat_variation_db=round(variation, 2),
            repeat_phase_lock=round(lock, 3),
            repeat_mute_db=round(mute, 2),
        )
        if fresh:
            if row["rebound_db"] > 4:
                result.pop(key, None)
                row.update(marked=False, decision="pick")
            continue
        if direction * step > 0:
            # A link requires smooth, tonal exchange at this particular
            # transition. A sharp excitation or substantial mute vetoes it.
            if (
                row["dominance"] < 0.55
                or row["rebound_db"] > 12
                or row["burst_db"] > 9
                or row["attack"] > -10
                or row["accent_db"] > 3
                or min(row["drop"], row["rise"]) < -3
                or max(row["drop"], row["rise"]) < 3
            ):
                continue
            result[key] = old.get(key) or dict(
                source=key[0],
                target=key[1],
                kind="hammer_on" if step > 0 else "pull_off",
                confidence=0.8,
            )
            row.update(marked=True, decision="legato")
        elif not (
            row["previous"]
            and row["marked"]
            and row["rebound_db"] < 4
            and row["attack"] < -20
            and min(row["drop"], row["rise"]) >= 3
        ):
            # Preserve strong independent evidence of a two-way slur.
            result.pop(key, None)
            row.update(marked=False, decision="pick")


def refine(audio, events, links, *, audit=None, original_events=None):
    """Apply the existing Fast check, then review recurring single-voice runs."""
    notes = [n for e in events for n in e["notes"]]
    if len(notes) < 2:
        return list(links)
    if isinstance(audio, (str, Path)):
        audio = pick_attack.read_audio(audio)
    evidence = []
    base = robust_slurs.refine(
        audio, events, links, audit=evidence, original_events=original_events
    )
    old = {(m["source"], m["target"]): m for m in links}
    result = {(m["source"], m["target"]): m for m in base}
    candidates = {
        (row["source"], row["target"]): row for row in evidence if row.get("isolated")
    }
    for run in _runs(notes):
        rows = [
            (j, candidates[pair])
            for j, pair in enumerate(zip(run, run[1:]), 1)
            if pair in candidates
        ]
        _review(audio, [notes[i] for i in run], rows, result, old)
    if audit is not None:
        audit.extend(evidence)
    return sorted(result.values(), key=lambda x: x["source"])

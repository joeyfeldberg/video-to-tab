"""Experimental placement from stiff-string dispersion and connected phrases."""

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
from scipy.fft import rfft

from ..edits import add_position_candidates
from ..legato import SAMPLE_RATE as RATE
from .acoustic import playable
from .fingerings import grip_is_playable, shapes, placement


def _signal(path):
    if isinstance(path, np.ndarray):
        return path
    return np.frombuffer(
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(Path(path)),
                "-vn",
                "-af",
                "aresample=async=1:first_pts=0",
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-f",
                "f32le",
                "pipe:1",
            ]
        ),
        dtype="<f4",
    )


def _stretch(audio, note):
    """Fit inharmonicity as approximate cents of stretch at 3 kHz."""
    start = round((note["start"] + 0.012) * RATE)
    stop = min(start + round(0.205 * RATE), round((note["end"] - 0.003) * RATE))
    if stop <= start:
        return None
    x = audio[start:stop]
    if len(x) < 0.072 * RATE:
        return None
    f0 = 440 * 2 ** ((note["pitch"] - 69) / 12)
    size = 16384
    spec = abs(rfft(x * np.hanning(len(x)), size))
    target = f0 * np.arange(1, min(33, round(7300 / f0)))
    db = np.log(np.maximum(spec, 1e-12))
    left = np.rint((0.963 * target - 2) * size / RATE).astype(int)
    right = np.rint((1.052 * target + 2) * size / RATE).astype(int)
    idx = np.array([a + spec[a:b].argmax() for a, b in zip(left, right)])
    valid = (idx > left) & (idx < right - 1) & (spec[idx] > spec.max() * 0.001)
    if valid.sum() < 5:
        return None
    idx = idx[valid]
    target = target[valid]
    delta = (
        0.5
        * (db[idx - 1] - db[idx + 1])
        / np.minimum(-1e-6, db[idx - 1] - 2 * db[idx] + db[idx + 1])
    )
    hz = (idx + delta) * RATE / size
    # Each pair of partials gives a line in the squared frequency ratio.
    t = (target / 3000) ** 2
    y = (hz / target) ** 2
    a, b = np.triu_indices(len(t), 2)
    slope = (y[b] - y[a]) / (t[b] - t[a])
    intercept = y[a] - slope * t[a]
    ok = (abs(intercept - 1) < 0.085) & (slope >= -0.004) & (slope <= 0.45)
    if not ok.any():
        return None
    error = abs(intercept[ok, None] + slope[ok, None] * t - y) * target / 2
    width = max(1.25, 0.21 * RATE / len(x))
    support = np.maximum(0, 1 - (error / width) ** 2)
    best = support.sum(axis=1).argmax()
    keep = error[best] < width
    if keep.sum() < 5:
        return None
    w = target[keep] ** 2
    z = t[keep]
    center = np.average(z, weights=w)
    y0 = np.average(y[keep], weights=w)
    norm = w @ (z - center) ** 2
    slope = (w * (z - center)) @ (y[keep] - y0) / norm
    line = y0 + (z - center) * slope
    intercept = y0 - center * slope
    factor = 600 / np.log(2) / intercept**2
    sigma = np.sqrt((w @ (line - y[keep]) ** 2 + 1) / (keep.sum() - 2) / norm) * factor
    return float(factor * slope), float(sigma), int(keep.sum()), len(w) / len(idx)


# Approximate cents of stretch at 3 kHz from high E to low E for a
# wound-G and a plain-G set.
PROFILES = np.array([[1.6, 8.5, 5.8, 18, 45, 140], [1.1, 5.8, 21.5, 22.5, 58, 220]])


def _evidence(measures, notes, opens, frets):
    y, sd, num, support = np.array([m or (0, 1, 0, 0) for m in measures]).T
    reach = np.array([n["pitch"] for n in notes])[:, None] - opens
    valid = (reach >= 0) & (reach <= frets)
    width = np.sqrt((PROFILES * 0.19) ** 2 + sd[:, None, None] ** 2 + 0.4**2)
    err = (y[:, None, None] - PROFILES) / width
    density = np.exp(-0.5 * err**2) * valid[:, None, :]
    quality = (
        np.clip((support - 0.35) / 0.4, 0, 1)
        * np.clip((num - 4) / 3, 0, 1)
        * np.clip(2 - sd / np.maximum(0.9, y * 0.2), 0, 1)
    )
    match = density.max(axis=2)
    # A nylon set or an unfamiliar gauge can mimic a different *string*
    # on a steel set. Require agreement across the recording before moving.
    if quality.sum() < 2 or max(quality @ match) < 0.60 * quality.sum():
        return None
    gain = quality @ np.log(0.1 + match)
    mixture = np.exp((gain - gain.max()) / 6)
    likelihood = (density * mixture[None, :, None]).sum(axis=1) / mixture.sum()
    return -np.log(0.035 + likelihood) * quality[:, None]


@dataclass
class _Step:
    cost: float
    held: tuple
    grip: tuple
    hand: float | None
    parent: int


def _decode(events, tuning, frets, costs):
    """Beam search without releasing notes early, even for staggered chords."""
    paths = [_Step(0, (), (), None, -1)]
    stages = []
    # Keep the arranger's choice wherever no nearby note supports a move.
    flat = [n for e in events for n in e["notes"]]
    anchors = sorted(
        n["start"]
        for n, row in zip(flat, costs)
        if row[n["string"] - 1] - row.min() >= 0.6
    )
    times = np.array([n["start"] for n in flat])
    free = np.searchsorted(anchors, times + 0.45, side="right") > np.searchsorted(
        anchors, times - 0.45
    )
    k = 0
    for index, event in enumerate(events):
        notes = event["notes"]
        first = min(n["start"] for n in notes)
        last = max(n["start"] for n in notes)
        candidates = {}
        before = events[index - 1] if index else None
        gap = first - before["time"] if before else 1.0
        original = tuple((n["string"], n["fret"]) for n in notes)
        old = sum(costs[k + i, s - 1] for i, (s, _) in enumerate(original))
        for grip in shapes(notes, tuning, frets):
            if any(p != original[i] and not free[k + i] for i, p in enumerate(grip)):
                continue
            gain = old - sum(costs[k + i, s - 1] for i, (s, _) in enumerate(grip))
            base = (
                sum(
                    0.35 * (s != n["string"])
                    + 0.045 * max(0, f - 9)
                    + 0.08 * max(0, f - 12) ** 2
                    for (s, f), n in zip(grip, notes)
                )
                - gain
            )
            started = tuple((*p, n["end"]) for p, n in zip(grip, notes))
            for j, path in enumerate(paths):
                held = tuple(h for h in path.held if h[2] > first)
                # Some old strings stop during the roll. Test those instants
                # separately so the first note cannot steal a ringing string.
                if (
                    held
                    and first < last
                    and any(
                        not grip_is_playable(
                            [h[:2] for h in held if h[2] > n["start"]]
                            + [
                                pos
                                for m, pos in zip(notes, grip)
                                if m["start"] <= n["start"]
                            ]
                        )
                        for n in notes
                        if n["start"] < last
                    )
                ):
                    continue
                ringing = tuple(h for h in held if h[2] > last)
                sounding = grip + tuple(h[:2] for h in ringing)
                if not grip_is_playable(sounding):
                    continue
                pos = placement(sounding)
                value = path.cost + base
                if gap < 0.5 and path.hand is not None and pos is not None:
                    change = abs(pos - path.hand)
                    value += 0.12 * change + 0.14 * max(0, change - 3) ** 2
                if gap < 0.45 and len(grip) == len(path.grip) == 1:
                    a, b = before["notes"][0], notes[0]
                    if abs(a["pitch"] - b["pitch"]) <= 4:
                        value += 0.45 * (path.grip[0][0] != grip[0][0])
                key = ringing + started
                if key not in candidates or value < candidates[key].cost:
                    candidates[key] = _Step(value, key, grip, pos, j)
        if not candidates:
            return None
        paths = sorted(candidates.values(), key=lambda step: step.cost)[:48]
        stages.append(paths)
        k += len(notes)
    j = 0
    out = []
    for stage in reversed(stages):
        step = stage[j]
        out.append(step.grip)
        j = step.parent
    return list(reversed(out))


def _phrases(events):
    """Separate phrases at rests and avoid edits remote from acoustic votes."""
    begin = 0
    end = 0
    for i, event in enumerate(events):
        if i and event["time"] - events[i - 1]["time"] > 0.50 and end <= event["time"]:
            yield begin, i
            begin = i
        end = max(end, max(n["end"] for n in event["notes"]))
    yield begin, len(events)


def refine(path, events, tuning, frets, *, capo=0):
    """Revoice steel-string passages on the original note and release clock.

    Accept either media or a mono float array at RATE. As in articulation,
    tuning is in high-to-low order with capo included.
    """
    notes = [n for e in events for n in e["notes"]]
    stats = {"changed": 0, "measured": 0, "rejected_unplayable": False}
    if not notes or capo or tuple(tuning) != (64, 59, 55, 50, 45, 40):
        return events, stats
    audio = _signal(path)
    measures = [_stretch(audio, n) for n in notes]
    penalties = _evidence(measures, notes, np.array(tuning), frets)
    if penalties is None:
        return events, stats
    stats["measured"] = int((np.ptp(penalties, axis=1) > 0).sum())
    result = [{**e, "notes": [dict(n) for n in e["notes"]]} for e in events]
    k = 0
    for start, stop in _phrases(events):
        part = events[start:stop]
        selected = [n for e in part for n in e["notes"]]
        costs = penalties[k : k + len(selected)]
        k += len(selected)
        prior = sum(cost[n["string"] - 1] for cost, n in zip(costs, selected))
        if prior - costs.min(axis=1).sum() < 1:
            continue
        proposed = _decode(part, tuning, frets, costs)
        if proposed is None:
            continue
        # Require a net acoustic improvement on each phrase.
        # Keep simultaneous edits together so no sounding grip becomes invalid.
        changed = []
        for i, (n, position) in enumerate(
            zip(selected, (p for g in proposed for p in g))
        ):
            if n["string"] != position[0]:
                changed.append((i, position))
        gain = sum(
            costs[i, selected[i]["string"] - 1] - costs[i, s - 1]
            for i, (s, _) in changed
        )
        if not changed or gain < max(1, 0.35 * len(changed)):
            continue
        for event, grip in zip(result[start:stop], proposed):
            for note, (s, f) in zip(event["notes"], grip):
                note.update(string=s, fret=f)
        stats["changed"] += len(changed)
    if stats["changed"] and not playable(result):
        stats.update(changed=0, rejected_unplayable=True)
        return events, stats
    if stats["changed"] and any("position_candidates" in n for n in notes):
        add_position_candidates(
            result, [shapes(e["notes"], tuning, frets) for e in result]
        )
    return result, stats

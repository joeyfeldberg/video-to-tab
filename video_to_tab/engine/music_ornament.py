"""Look for one sharp attack followed by quieter notes within a short ornament."""

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..techniques import previous_notes
from . import pick_attack, release
from .articulation import SAMPLE_RATE as RATE, _exchange, _hz, _neighborhood

_MS = round(RATE / 1000)
_WINDOW = np.hanning(10 * _MS)
_BINS = np.fft.rfftfreq(len(_WINDOW), 1 / RATE)


def _attack(audio, t):
    """Compare the short high-frequency peak to the sound already ringing."""
    c = round(t * RATE)
    if not 50 * _MS <= c <= len(audio) - 60 * _MS:
        return None
    frames = sliding_window_view(audio[c - 50 * _MS : c + 60 * _MS], len(_WINDOW))[
        :: 2 * _MS
    ]
    spectrum = abs(np.fft.rfft(frames * _WINDOW, axis=1))
    bright = np.linalg.norm(spectrum[:, _BINS > 3000], axis=1)
    body = np.linalg.norm(spectrum[:, _BINS <= 2500], axis=1)
    peak = max(bright[8:-8])
    prior = np.median(bright[:8])
    # A rising edge is more informative than absolute treble. A note that
    # continues to decay through the change should have little new energy.
    onset = max(0.01 * peak, peak - prior)
    db = 20 * np.log10(np.maximum(1e-8, [peak, prior, onset, np.median(body[-8:])]))
    return db[0] - db[1], db[2], db[3]


def _phrase(near, notes, i, j, k):
    """Find a short turn or grace note among the surrounding attacks."""
    a, b = notes[i], notes[j]
    line = [
        n
        for n in near
        if n["string"] == b["string"] and abs(n["start"] - b["start"]) < 1.25
    ]
    # In a succession of repeated turns, a return can be the pick that
    # starts the next figure. Leave those to the existing run detector.
    if (
        sum(
            x["pitch"] == z["pitch"] != y["pitch"]
            for x, y, z in zip(line, line[1:], line[2:])
        )
        >= 3
    ):
        return False
    if k is not None:
        c = notes[k]
        if (
            c["pitch"] == a["pitch"]
            and c["start"] - a["start"] <= 0.40
            and c["start"] - b["end"] <= 0.045
        ):
            return True
    starts = [n["start"] for n in near if abs(n["start"] - b["start"]) < 1.25]
    gaps = np.diff(starts)
    intervals = gaps[gaps >= 0.05]
    return len(intervals) >= 3 and b["start"] - a["start"] < 0.75 * np.median(intervals)


def refine(audio, events, links, *, audit=None, original_events=None):
    """Compare each change to the attack that opens its figure."""
    notes = [n for e in events for n in e["notes"]]
    result = list(links)
    if len(notes) < 2:
        return result
    if isinstance(audio, (str, Path)):
        audio = pick_attack.read_audio(audio)
    original = None
    if original_events is not None:
        original = {
            (n["start"], n["pitch"]) for e in original_events for n in e["notes"]
        }
    occupied = {m["target"]: m["kind"] for m in result}
    previous = previous_notes(notes)
    following = {i: j for j, i in previous.items()}
    local = _neighborhood(sorted(notes, key=lambda n: n["start"]))
    attacks = {}

    def attack(i):
        if i not in attacks:
            attacks[i] = _attack(audio, notes[i]["start"])
        return attacks[i]

    for j, i in previous.items():
        a, b = notes[i], notes[j]
        t = b["start"]
        step = b["pitch"] - a["pitch"]
        if not (
            j not in occupied
            and 1 <= abs(step) <= 4
            and a["fret"] is not None
            and b["fret"] is not None
            and step == b["fret"] - a["fret"]
            and 0.05 <= t - a["start"] <= 0.24
            and b["end"] - t >= 0.05
            and abs(t - a["end"]) <= 0.045
            and 0.075 <= t <= len(audio) / RATE - 0.075
        ):
            continue
        if original is not None and any(
            (n["start"], n["pitch"]) not in original for n in (a, b)
        ):
            continue
        near = local(t - 1.25, t + 1.25)
        start = i
        h = previous.get(i)
        if (
            h is not None
            and notes[h]["pitch"] == b["pitch"]
            and t - notes[h]["start"] <= 0.40
            and occupied.get(i) in ("hammer_on", "pull_off")
        ):
            start = h
        second = following[start]
        if not _phrase(near, notes, start, second, following.get(second)):
            continue
        opening = attack(start)
        target = attack(j)
        if opening is None or target is None:
            continue
        contrast = opening[1] - target[1]
        if (
            opening[0] < 6
            or contrast < 6
            or target[0] > 6
            or target[2] > opening[2] + 3
        ):
            continue
        e = _exchange(audio, a, b, near)
        _, rebound = pick_attack.continuity(audio, t, _hz(min(a["pitch"], b["pitch"])))
        # The second change in a turn can regain the first note's level.
        # Compare its level with the opening, but still demand replacement
        # of the interior pitch and reject broadband transients.
        good = (
            rebound <= 6
            and min(e["drop"], e["rise"]) >= 2
            and max(e["drop"], e["rise"]) >= 6
            and e["attack"] <= -15
            and (start != i or e["gain"] <= 4)
            and not release._glide(audio, a, b)
        )
        if audit is not None:
            audit.append(
                dict(
                    source=i,
                    target=j,
                    opening=start,
                    rebound_db=round(float(rebound), 2),
                    contrast_db=round(float(contrast), 2),
                    marked=bool(good),
                    **e,
                )
            )
        if good:
            kind = "hammer_on" if step > 0 else "pull_off"
            result.append(dict(source=i, target=j, kind=kind, confidence=0.8))
            occupied[j] = kind
    return sorted(result, key=lambda m: m["source"])

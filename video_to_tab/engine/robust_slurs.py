"""Local, phase-independent attack comparisons for fast guitar runs."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import pick_attack
from .articulation import SAMPLE_RATE, _exchange, _hz, _neighborhood

_HOP = round(0.002 * SAMPLE_RATE)
_WINDOW = np.hanning(8 * _HOP)
_BINS = np.fft.rfftfreq(len(_WINDOW), 1 / SAMPLE_RATE)


def _bands(audio, a, b):
    """Look for excess excitation relative to both sustained shoulders."""
    center = round(b["start"] * SAMPLE_RATE)
    radius = 36 * _HOP
    frames = sliding_window_view(
        audio[center - radius : center + radius], len(_WINDOW)
    )[::_HOP]
    spec = abs(np.fft.rfft(frames * _WINDOW, axis=1))
    hz = _hz(min(a["pitch"], b["pitch"]))

    def envelope(mask):
        return 20 * np.log10(np.maximum(1e-9, np.linalg.norm(spec[:, mask], axis=1)))

    def excess(level, percentile):
        shoulder = max(np.median(level[:10]), np.median(level[-10:]))
        return float(np.percentile(level[10:-10], percentile) - shoulder)

    # A fresh stroke can overshoot both sustained notes. Compare the first
    # few harmonics separately from a brief broadband pick scrape.
    body = envelope((_BINS > 0) & (_BINS <= 5 * hz))
    upper = envelope((_BINS > 5 * hz) & (_BINS <= 12 * hz))
    hiss = envelope(_BINS > 4000)
    return dict(
        overshoot_db=round(excess(body, 90), 2),
        sustain_db=round(float(np.median(upper[10:32]) - np.median(upper[:10])), 2),
        burst_db=round(excess(hiss, 100), 2),
    )


def _context(rows, step):
    """Compare the sound of nearby opposing motions in a quick run.

    A repeating figure can have the stronger attacks on either side. Use
    local robust estimates and abstain when the directions sound alike.
    """
    # When pronounced mutes are typical, contrast can simply reflect a
    # sequence of alternating hard and soft picks. Keep the per-note check.
    if median(row["rebound_db"] for _, row in rows) > 10:
        return None
    sides = ([], [])
    for change, row in rows:
        if row["dominance"] >= 0.5:
            sides[int(step * change < 0)].append(row)
    same, other = sides
    if min(len(same), len(other)) < 2:
        return None

    def delta(key):
        return median(x[key] for x in other) - median(x[key] for x in same)

    # Normalize the bright attack to this passage, limiting the influence
    # of changing amp tone or a single exceptionally weak destination.
    return round(delta("accent_db") + 0.25 * max(-8, min(8, delta("attack"))), 2)


def refine(audio, events, links, *, audit=None, original_events=None):
    """Replace the pick check only for quick transitions with local evidence."""
    notes = [n for e in events for n in e["notes"]]
    if len(notes) < 2:
        return list(links)
    if isinstance(audio, (str, Path)):
        audio = pick_attack.read_audio(audio)
    rows = []
    joint = pick_attack.refine(
        audio, events, links, audit=rows, original_events=original_events
    )
    old = {(x["source"], x["target"]): x for x in links}
    result = {(x["source"], x["target"]): x for x in joint}
    local = _neighborhood(sorted(notes, key=lambda n: n["start"]))
    voices = defaultdict(list)
    for row in rows:
        i, j = row["source"], row["target"]
        a, b = notes[i], notes[j]
        if b["start"] - a["start"] > 0.26:
            continue
        near = local(b["start"], b["start"])
        if "attack" not in row:
            row.update(_exchange(audio, a, b, near))
        row.update(_bands(audio, a, b))
        row["isolated"] = not any(
            n is not a
            and n is not b
            and n["end"] > b["start"] - 0.025
            and n["start"] < b["start"] + 0.025
            for n in near
        )
        row["accent_db"] = round(
            row["overshoot_db"] - 0.5 * np.clip(row["sustain_db"], -3, 3).item(), 2
        )
        voices[b["string"]].append((b["pitch"] - a["pitch"], row))

    # Protect a short, already annotated turn only in sparse contexts.
    # In a longer run, repeated attacks need their own acoustic support.
    turns = set()
    by_source = {i: j for (i, j), link in old.items() if link["kind"] != "slide"}
    for i, j in by_source.items():
        k = by_source.get(j)
        if (
            k is not None
            and notes[i]["pitch"] == notes[k]["pitch"]
            and notes[k]["start"] - notes[i]["start"] <= 0.32
        ):
            turns.update(((i, j), (j, k)))

    for voice in voices.values():
        starts = [notes[r["target"]]["start"] for _, r in voice]
        for start, (step, row) in zip(starts, voice):
            i, j = row["source"], row["target"]
            left = bisect_left(starts, start - 2.0)
            right = bisect_right(starts, start + 2.0)
            contrast = _context(voice[left:right], step)
            row["contrast_db"] = contrast
            hard = row["rebound_db"] > 12 or row["burst_db"] > 14 or row["attack"] > -17
            mark = None
            if row["isolated"] and row["rebound_db"] >= 5 and hard:
                mark = False
            elif (
                contrast is not None
                and contrast < -0.5
                and (row["accent_db"] > 0.5 or row["attack"] > -20)
            ):
                mark = False
            elif (
                contrast is not None
                and contrast > 0.5
                and not hard
                and row["dominance"] >= 0.5
                and row["accent_db"] < 3.0
                and min(row["drop"], row["rise"]) >= -3
                and max(row["drop"], row["rise"]) >= 3
            ):
                mark = True
            elif (
                row["previous"]
                and (not row["isolated"] or ((i, j) in turns and right - left <= 3))
                and not hard
                and start - notes[i]["start"] <= 0.16
                and row["gain"] <= 1
                and min(row["drop"], row["rise"]) >= 3
            ):
                mark = True
            if mark is None:
                continue
            if mark:
                result[i, j] = old.get((i, j)) or dict(
                    source=i,
                    target=j,
                    kind="hammer_on" if step > 0 else "pull_off",
                    confidence=0.8,
                )
            else:
                result.pop((i, j), None)
            row.update(decision="legato" if mark else "pick", marked=mark)
    if audit is not None:
        audit.extend(rows)
    return sorted(result.values(), key=lambda x: x["source"])

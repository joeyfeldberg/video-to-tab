"""Experimental phrase-aware refinement of slurs on arranged guitar notes."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import pick_attack
from .articulation import SAMPLE_RATE, _exchange, _neighborhood


def _valley(audio, start):
    """Depth below the *quieter* shoulder of a transition, in dB.

    Compare 20 ms RMS windows instead of the raw peak-to-trough range.
    A note getting louder without an intervening mute is not a re-attack.
    """
    hop = round(0.002 * SAMPLE_RATE)
    center = round(start * SAMPLE_RATE)
    frames = sliding_window_view(audio[center - 35 * hop : center + 35 * hop], 10 * hop)
    levels = 20 * np.log10(np.maximum(1e-9, np.linalg.norm(frames[::hop], axis=1)))
    floor = min(np.median(levels[:10]), np.median(levels[-10:]))
    return round(float(floor - levels[10:-10].min()), 2)


def _phrases(notes):
    """Group quick connected motion on each string, ignoring split sustains.

    Only the context ignores duplicate pitches. Actual links still have to
    pass the original consecutive-attack and recovery checks.
    """
    voices = defaultdict(list)
    for i in sorted(range(len(notes)), key=lambda i: notes[i]["start"]):
        voices[notes[i]["string"]].append(i)
    for voice in voices.values():
        run = []
        for i, j in zip(voice, voice[1:]):
            a, b = notes[i], notes[j]
            gap = b["start"] - a["start"]
            if (
                gap > 0.28
                or b["start"] - a["end"] > 0.06
                or abs(b["pitch"] - a["pitch"]) > 5
            ):
                if run:
                    yield run
                run = []
            elif gap >= 0.065 and a["pitch"] != b["pitch"]:
                run.append((i, j))
        if run:
            yield run


def _contrast(phrase, evidence, notes, index):
    """Estimate which way a recurring figure is slurred, or abstain.

    A phrase usually begins with a pluck. Treat the first movement as a
    possible grouping cue only when there are repeated returns and a
    consistent acoustic difference between outward and return attacks.
    Hammer-ons often lose level. Pull-offs can be louder, but usually
    produce less high-frequency flux relative to the destination.
    """
    if len(phrase) < 5:
        return None
    forward = notes[phrase[0][1]]["pitch"] > notes[phrase[0][0]]["pitch"]
    # Bound the influence of a distant change in sound or phrasing.
    start = max(0, min(index - 8, len(phrase) - 16))
    phrase = phrase[start : start + 16]
    returns = sum(
        notes[i]["pitch"] == notes[k]["pitch"]
        for (i, _), (_, k) in zip(phrase, phrase[1:])
    )
    if returns < len(phrase) / 3:
        return None
    groups = ([], [])
    for i, j in phrase:
        row = evidence.get((i, j))
        if not row or row["dominance"] < 0.5:
            continue
        rising = notes[j]["pitch"] > notes[i]["pitch"]
        groups[int(rising != forward)].append(row)
    outward, returning = groups
    if min(len(outward), len(returning)) < 2:
        return None
    if 2 * min(len(outward), len(returning)) < 0.65 * len(phrase):
        return None
    feature = "gain" if forward else "attack"
    accented = median(x[feature] for x in returning)
    subdued = median(x[feature] for x in outward)
    contrast = accented - subdued
    if (
        contrast < 1.5
        or median(x["valley_db"] for x in outward) > 4
        or median(x["rebound_db"] for x in outward) > 9
        or median(x["attack"] for x in outward) > -17
    ):
        return None
    return forward, feature, accented, subdued


def refine(audio, events, links, *, audit=None, original_events=None):
    """Refine original articulation links, leaving positions and edits intact."""
    notes = [n for event in events for n in event["notes"]]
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
    evidence = {}
    for row in rows:
        i, j = row["source"], row["target"]
        a, b = notes[i], notes[j]
        if b["start"] - a["start"] > 0.28:
            continue
        near = local(b["start"], b["start"])
        if "attack" not in row:
            row.update(_exchange(audio, a, b, near))
        row["valley_db"] = _valley(audio, b["start"])
        row["isolated"] = not any(
            n is not a
            and n is not b
            and n["end"] > b["start"] - 0.025
            and n["start"] < b["start"] + 0.025
            for n in near
        )
        evidence[i, j] = row

    for phrase in _phrases(notes):
        # A fast connected turn may legitimately be slurred both ways.
        turns = set()
        for first, second in zip(phrase, phrase[1:]):
            if first in old and second in old and first[1] == second[0]:
                a, c = notes[first[0]], notes[second[1]]
                if c["pitch"] == a["pitch"] and c["start"] - a["start"] <= 0.32:
                    turns.update((first, second))
        for index, (i, j) in enumerate(phrase):
            row = evidence.get((i, j))
            if not row:
                continue
            a, b = notes[i], notes[j]
            rising = b["pitch"] > a["pitch"]
            hard = row["valley_db"] > 6 or row["rebound_db"] > 12
            mark = None
            grouping = _contrast(phrase, evidence, notes, index)
            if (i, j) in turns and not hard and row["attack"] <= -12:
                mark = True
            elif grouping:
                direction, feature, accented, subdued = grouping
                row.update(
                    contrast_db=round(accented - subdued, 2),
                    outward=rising == direction,
                )
                if rising != direction:
                    # Only veto when this stroke also sounds accented.
                    if row[feature] > subdued + 1 and row["rebound_db"] > 4:
                        mark = False
                elif (
                    not hard
                    and row[feature] <= accented + 1
                    and row["dominance"] >= 0.5
                    and row["attack"] <= -15
                    and min(row["drop"], row["rise"]) >= -3
                    and max(row["drop"], row["rise"]) >= 3
                ):
                    mark = True
            # Bright isolated attacks in a run can evade the harmonic
            # dominance gate because the pick noise masks the ringing note.
            elif (
                row["isolated"]
                and row["rebound_db"] >= 5
                and (row["attack"] > -18 or hard)
            ):
                mark = False
            elif (
                row["previous"]
                and not row["isolated"]
                and not hard
                and b["start"] - a["start"] <= 0.16
                and row["attack"] <= -18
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
                    kind="hammer_on" if rising else "pull_off",
                    confidence=0.8,
                )
            else:
                result.pop((i, j), None)
            row.update(decision="legato" if mark else "pick", marked=mark)
    if audit is not None:
        audit.extend(rows)
    return sorted(result.values(), key=lambda x: x["source"])

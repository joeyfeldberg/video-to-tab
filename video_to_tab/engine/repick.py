"""Check Fast slurs for a brief mute followed by a new attack."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import legato_audio, pick_attack
from .articulation import SAMPLE_RATE, _hz


def _dip(audio, a, b, following):
    """Depth below *both* ringing notes, allowing a late pick after fretting.

    Track power over a whole cycle of the lower note to avoid mistaking
    waveform troughs for mutes. Keep both shoulders inside their notes and
    stop short of other attacks, even if the transcription overlaps them.
    """
    onset = b["start"]
    left = round(max(a["start"] + 0.015, onset - 0.100) * SAMPLE_RATE)
    right = round(min(b["end"] - 0.005, following - 0.018, onset + 0.120) * SAMPLE_RATE)
    right = min(right, len(audio))
    center = round(onset * SAMPLE_RATE)
    width = round(SAMPLE_RATE / _hz(min(a["pitch"], b["pitch"])))
    shoulder = round(0.018 * SAMPLE_RATE)
    if min(center - left, right - center) < width + shoulder:
        return None
    power = np.cumsum(audio[left:right] ** 2, dtype=float)
    levels = power[width:] - power[:-width]
    floor = min(np.median(levels[:shoulder]), np.median(levels[-shoulder:]))
    if floor < 1e-10:
        return None
    trough = levels[shoulder:-shoulder].min()
    return float(10 * np.log10(floor / max(1e-12, trough)))


def refine(audio, events, links, *, audit=None, original_events=None):
    """Veto re-attacks on existing isolated Fast links. Never add a slur."""
    notes = [n for event in events for n in event["notes"]]
    if len(notes) < 2:
        return list(links)
    if isinstance(audio, (str, Path)):
        audio = pick_attack.read_audio(audio)
    rows = []
    base = legato_audio.refine(
        audio, events, links, audit=rows, original_events=original_events
    )
    starts = sorted(n["start"] for n in notes) + [float("inf")]
    voices = defaultdict(list)
    for row in rows:
        if not row.get("isolated"):
            continue
        a, b = notes[row["source"]], notes[row["target"]]
        onset = b["start"]
        depth = _dip(audio, a, b, starts[bisect_right(starts, onset)])
        if depth is not None:
            voices[b["string"]].append((onset, depth, row))

    veto = set()
    for voice in voices.values():
        times = [t for t, _, _ in voice]
        for i, (t, depth, row) in enumerate(voice):
            if not row["marked"]:
                continue
            # The low quartile must show substantial dips: a phrase with
            # alternating plucks and smooth slurs should not be vetoed.
            lo = bisect_left(times, t - 1.5)
            hi = bisect_right(times, t + 1.5)
            nearby = [voice[j][1] for j in range(lo, hi) if j != i]
            typical = float(np.percentile(nearby, 25)) if len(nearby) >= 4 else None
            row.update(
                mute_db=round(depth, 2),
                nearby_mute_db=None if typical is None else round(typical, 2),
            )
            if depth >= 15 or (depth >= 2 and typical is not None and typical >= 6):
                veto.add((row["source"], row["target"]))
                row.update(marked=False, decision="pick")
    if audit is not None:
        audit.extend(rows)
    return [m for m in base if (m["source"], m["target"]) not in veto]

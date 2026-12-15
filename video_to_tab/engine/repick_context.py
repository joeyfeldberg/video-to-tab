"""Compare the sound after a weak mute with nearby, clearly picked notes."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import legato_audio, pick_attack
from .articulation import SAMPLE_RATE, _hz

_MS = round(SAMPLE_RATE / 1000)
_WINDOW = np.hanning(18 * _MS)


def _recovery(audio, a, b, following):
    """Find a mute near the change and both ringing shoulders.

    A left-hand shift can precede a pick. Search farther forward, but keep
    the previous attack and the next note outside the comparison.
    """
    center = round(b["start"] * SAMPLE_RATE)
    start = max(round(a["start"] * SAMPLE_RATE) + 20 * _MS, center - 55 * _MS)
    stop = min(
        round(min(b["end"], following) * SAMPLE_RATE) - 12 * _MS,
        center + 115 * _MS,
        len(audio),
    )
    period = round(SAMPLE_RATE / _hz(min(a["pitch"], b["pitch"])))
    shoulder = 18 * _MS
    if min(center - start, stop - center) < period + shoulder:
        return None
    power = np.cumsum(audio[start:stop] ** 2, dtype=float)
    levels = power[period:] - power[:-period]
    floor = min(np.median(levels[:shoulder]), np.median(levels[-shoulder:]))
    if floor < 1e-10:
        return None
    trough = shoulder + levels[shoulder:-shoulder].argmin()
    depth = float(10 * np.log10(floor / max(1e-12, levels[trough])))
    origin = start + trough + period // 2
    # The slope emphasizes upper harmonics. A common fundamental alone can
    # otherwise make two quite different excitations sound alike.
    wave = None
    if origin + 40 * _MS <= min(stop + 12 * _MS, len(audio)):
        segment = audio[origin : origin + 40 * _MS]
        wave = segment[2:] - segment[:-2]
    return depth, wave


def _match(wave, references):
    """Compare early sustain with independent picks, allowing phase offsets."""
    if wave is None or len(references) < 3:
        return None
    target = wave[10 * _MS : 10 * _MS + len(_WINDOW)] * _WINDOW
    target /= max(1e-12, np.linalg.norm(target))
    scores = []
    for ref in references:
        frames = sliding_window_view(ref, len(_WINDOW))[::3] * _WINDOW
        similarity = np.einsum("ij,j->i", frames, target)
        scores.append(
            np.max(similarity / np.maximum(1e-12, np.linalg.norm(frames, axis=1)))
        )
    return float(np.median(scores))


def refine(audio, events, links, *, audit=None, original_events=None):
    """Review only existing Fast links with isolated, measurable attacks."""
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
        sound = _recovery(audio, a, b, starts[bisect_right(starts, onset)])
        if sound is not None:
            # Freeze the reference set before changing decisions. A repeated
            # hammer-on can also yield a highly reproducible waveform.
            anchor = row["decision"] == "pick" and not row["marked"]
            voices[b["string"]].append((onset, b["pitch"], *sound, anchor, row))

    veto = set()
    for voice in voices.values():
        times = [item[0] for item in voice]
        for i, (t, pitch, depth, wave, _, row) in enumerate(voice):
            if not row["marked"]:
                continue
            lo = bisect_left(times, t - 1.5)
            hi = bisect_right(times, t + 1.5)
            nearby = [voice[j][2] for j in range(lo, hi) if j != i]
            typical = float(np.percentile(nearby, 25)) if len(nearby) >= 4 else None
            match = None
            picked = depth >= 15 or (
                depth >= 5 and typical is not None and typical >= 6
            )
            if not picked and depth >= 1.5:
                lo = bisect_left(times, t - 3)
                hi = bisect_right(times, t + 3)
                others = [
                    w
                    for _, p, d, w, anchor, _ in voice[lo:hi]
                    if anchor and p == pitch and d >= 6 and w is not None
                ]
                match = _match(wave, others)
                picked = match is not None and match >= 0.8
            row.update(
                mute_db=round(depth, 2),
                nearby_mute_db=None if typical is None else round(typical, 2),
                pick_match=None if match is None else round(match, 3),
            )
            if picked:
                veto.add((row["source"], row["target"]))
                row.update(marked=False, decision="pick")
    if audit is not None:
        audit.extend(rows)
    return [m for m in base if (m["source"], m["target"]) not in veto]

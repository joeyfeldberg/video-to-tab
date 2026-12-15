"""Conservative strum annotations on arranged notes. No edits to the tab."""

from pathlib import Path

import numpy as np

from .gaps import SAMPLE_RATE, _waveform


def _bursts(notes):
    # Ignore event boundaries. Two nearby grips can be part of the same sweep,
    # but a repeated string or long pause is evidence for another gesture.
    bursts = []
    strings = set()
    for i in sorted(range(len(notes)), key=lambda j: notes[j]["start"]):
        note = notes[i]
        if (
            not bursts
            or note["string"] in strings
            or note["start"] - notes[bursts[-1][0]]["start"] > 0.180
            or note["start"] - notes[bursts[-1][-1]]["start"] > 0.065
        ):
            bursts.append([])
            strings.clear()
        bursts[-1].append(i)
        strings.add(note["string"])
    return bursts


def _timing(strings, starts):
    # For a downstroke, lower-numbered strings sound later. Use both pair
    # agreement and the fitted delay per string, limiting outlier influence.
    delta = strings[:, None] - strings
    gaps = delta * (starts - starts[:, None])
    agreement = np.sign(gaps).sum() / (len(strings) * (len(strings) - 1))
    slope = gaps.sum() / (delta**2).sum()
    return 0.5 * agreement * min(1, np.ptp(starts) / 5) + 0.5 * np.clip(
        slope / 1.25, -1, 1
    )


def _candidates(notes):
    bursts = _bursts(notes)
    times = np.array([notes[b[0]]["start"] for b in bursts])
    sizes = np.array([len(b) for b in bursts])
    spread = np.array([notes[b[-1]]["start"] for b in bursts]) - times
    broad = sizes >= 4
    traversals = broad & (spread >= 0.003)
    for i, members in enumerate(bursts):
        if len(members) < 2:
            continue
        strings = np.array([notes[j]["string"] for j in members])
        gaps = np.ptp(strings) + 1 - len(strings)
        starts = 1000 * (np.array([notes[j]["start"] for j in members]) - times[i])
        vote = _timing(strings, starts)
        lo, hi = times.searchsorted([times[i] - 2, times[i] + 2])
        # Allow tightly timed partial chords amid repeated broad sweeps. For
        # an isolated chord insist on a clear traversal of adjacent strings.
        count = np.count_nonzero(broad[lo:hi])
        repeated = count >= 3 and count * 2 >= hi - lo and np.any(traversals[lo:hi])
        # A slow rake can span several arrangement events. Only join these
        # when order, local repetition and the number of strings agree.
        wide = starts[-1] > 50 or np.diff(starts).max() > 22
        if wide and (not repeated or len(members) < 3 or abs(vote) < 0.75):
            continue
        if repeated:
            if gaps > 1 or (len(members) == 2 and gaps):
                continue
        elif len(members) < 4 or gaps or starts[-1] < 6 or abs(vote) < 0.65:
            continue
        yield times[i], members, vote, repeated


def _attack(samples, time):
    # 18 ms windows at 5 ms steps. Within-band centering reduces dependence
    # on the microphone's frequency response and the chord voicing.
    center = round(time * SAMPLE_RATE)
    part = samples[center : center + 1888]
    frames = np.lib.stride_tricks.sliding_window_view(part, 288)[::80]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(288), n=320))[:, 1:]
    bands = np.add.reduceat(
        spectrum, [0, 3, 5, 8, 11, 15, 20, 27, 36, 48, 64, 86, 114], axis=1
    )
    # Look for renewed energy in several high bands. Ringing notes can
    # mask a fresh attack in the overall envelope.
    high = bands[:, 7:]
    rises = high[4:17] / (high[:4].mean(axis=0) + 1e-9)
    rise = np.median(rises, axis=1).max()
    profile = np.log(bands + 0.01 * bands.mean() + 1e-9)
    profile -= profile.mean(axis=0)
    return profile.ravel() / max(np.linalg.norm(profile), 1e-9), rise


def detect_strokes(video: Path, events: list[dict]) -> list[dict]:
    """Return disjoint strokes with indices into the original flattened notes.

    Confidence is a heuristic evidence score for the gesture, not a calibrated
    probability. Direction can abstain independently of stroke detection.
    """
    notes = [note for event in events for note in event["notes"]]
    candidates = list(_candidates(notes))
    if not candidates:
        return []
    # Align the first frame to 50 ms before the onset, including at the edges.
    samples = np.pad(_waveform(video, None), (800, 1088))
    kept, features, votes = [], [], []
    for time, members, vote, repeated in candidates:
        if not 0 <= round(time * SAMPLE_RATE) < len(samples) - 1888:
            continue
        profile, rise = _attack(samples, time)
        if rise < (1.1 if repeated else 2):
            continue
        kept.append(members)
        features.append(profile)
        votes.append(vote)
    if not kept:
        return []

    # Similar sounding attacks from this performance can clarify uncertain
    # timings. Exclude self, use a bounded neighborhood, never assume a meter
    # or pattern. A weak or isolated match has little influence.
    features = np.array(features)
    votes = np.array(votes)
    # Remove the recording-wide attack envelope so similar background
    # dynamics alone cannot dominate timing on less common strokes.
    features -= features.mean(axis=0)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-9)
    strokes = []
    for i, members in enumerate(kept):
        region = slice(max(0, i - 128), i + 129)
        similarity = (features[region] @ features[i]).clip(0, 1) ** 3
        similarity[i - region.start] = 0
        support = similarity @ votes[region] / max(1, similarity.sum())
        score = votes[i] + (1 - abs(votes[i])) * support
        direction = "unknown" if abs(score) < 0.05 else "down" if score > 0 else "up"
        strokes.append(
            {
                "kind": "strum",
                "members": members,
                "direction": direction,
                "confidence": round(
                    float(min(0.99, 0.50 + 0.06 * len(members) + 0.15 * abs(votes[i]))),
                    3,
                ),
            }
        )
    return strokes

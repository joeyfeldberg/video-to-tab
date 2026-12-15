"""Constrain the fingering search with repeated observations of a hand position."""

from bisect import bisect_left, bisect_right

from . import decision_review as decisions
from . import geometry_review as geometry
from .arrange import arrange

POLICY = "fret-region-phrase-v1"
PASSAGE = 2.5  # Same duration as a frame review window.
FRINGE = 0.85  # Same horizon as the arranger's neighboring hand observations.
REACH = 4  # Allow a full hand position of uncertainty for multi-string shapes.


def grounded_bands(results):
    """Keep image-backed estimates only, even when reading historical receipts."""
    bands = {}
    for row in results:
        arms = row["geometry_requests"]
        for i, picture, text in zip(
            row["attacks"],
            arms["images"]["answers"],
            arms["text"]["answers"],
            strict=True,
        ):
            image, control = (
                geometry.probabilities(picture),
                geometry.probabilities(text),
            )
            band = max(image, key=image.get)
            lead = image[band] - max(p for key, p in image.items() if key != band)
            if (
                band in geometry.BANDS
                and image[band] >= geometry.MIN_CONFIDENCE
                and lead >= geometry.MIN_MARGIN
                and image[band] - control[band] >= geometry.MIN_IMAGE_GAIN
            ):
                bands[i] = geometry.BANDS[band]
    return bands


def disagrees(grip, band, buffer):
    """Open strings carry no information about the location of the fretting hand."""
    lo, hi = band
    stopped = [f for _, f in grip if f]
    return bool(stopped) and all(not lo - buffer <= f <= hi + buffer for f in stopped)


def repeated_chord(i, times, local, choices, band):
    """All positions must recur nearby, and only one alternative may qualify."""
    if not disagrees(local[i], band, REACH):
        return None
    left = bisect_left(times, times[i] - 2 * PASSAGE)
    right = bisect_right(times, times[i] + 2 * PASSAGE)
    seen = {pos for j in range(left, right) if j != i for pos in local[j]}
    lo, hi = band
    candidates = [
        grip
        for grip in choices[i]
        if all(pos in seen for pos in grip)
        and any(f for _, f in grip)
        and all(lo - REACH <= f <= hi + REACH for _, f in grip if f)
        and sum(a != b for a, b in zip(grip, local[i], strict=True)) >= 2
    ]
    return candidates[0] if len(candidates) == 1 else None


def apply(events, choices, audio, results, position_audio):
    """Keep isolated corrections. Reconsider nearby grips only between agreeing observations."""
    times = [event["time"] for event in events]
    local = [decisions.grip(event) for event in audio]
    bands = grounded_bands(results)
    locks = {
        i: grip for i, grip in decisions.accepted_grips(results).items() if i in bands
    }
    anchors = sorted(bands)
    free = set()
    for k, (start, end) in enumerate(zip(anchors, anchors[1:])):
        band = bands[start]
        if bands[end] != band or times[end] - times[start] > PASSAGE:
            continue
        if not all(disagrees(local[i], band, 1) for i in (start, end)):
            continue
        for i in (start, end):
            if len(local[i]) > 1:
                if chord := repeated_chord(i, times, local, choices, band):
                    locks[i] = chord
        if start not in locks and end not in locks:
            continue
        # Chords need support on both sides. Let a single melody continue a
        # little farther but never across another observation.
        free.update(range(start + 1, end))
        left = bisect_left(times, times[start] - FRINGE)
        right = bisect_right(times, times[end] + FRINGE)
        if k:
            left = max(left, anchors[k - 1] + 1)
        if k + 2 < len(anchors):
            right = min(right, anchors[k + 2])
        free.update(i for i in range(left, right) if len(local[i]) == 1)
    free.difference_update(locks)
    arranged = audio
    if locks:
        options = [
            grips if i in free else [locks.get(i, local[i])]
            for i, grips in enumerate(choices)
        ]
        arranged, _ = arrange(events, options)
    if position_audio is not audio:
        # Keep the same visual questions and original reference grips for both
        # models. Only the changes justified by video supersede acoustic choices.
        overrides = {
            i: decisions.grip(event)
            for i, event in enumerate(arranged)
            if decisions.grip(event) != local[i]
        }
        if overrides:
            arranged, _ = decisions.apply_reviewed_grips(
                events, position_audio, overrides
            )
        else:
            arranged = position_audio
    changed = [
        i
        for i, event in enumerate(arranged)
        if decisions.grip(event) != decisions.grip(position_audio[i])
    ]
    return arranged, {
        "visible_contacts_used": sum(map(len, locks.values())),
        "attacks_with_video_evidence": len(locks),
        "changed_attacks": len(changed),
        "anchor_attacks": sorted(locks),
        "changed_by_context": [i for i in changed if i not in locks],
    }

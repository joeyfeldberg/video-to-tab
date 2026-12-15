"""Optional GAPS string evidence from two frozen GuitarSet classifiers."""

from io import BytesIO

import numpy as np

from ..string_models import verified_weights
from .arrange import arrange
from .fingerings import grip_is_playable
from .string_features import TUNING, extract


def predict(weights, name, features):
    """Follow flat preorder trees in bounded batches. Negative jumps index leaves."""
    roots, column, jump, threshold, leaf = (
        weights[f"{name}_{key}"]
        for key in ("root", "feature", "jump", "threshold", "leaf")
    )
    blocks = []
    for offset in range(0, len(features), 256):
        batch = features[offset : offset + 256]
        rows = np.arange(len(batch))[:, None]
        node = np.broadcast_to(roots, (len(batch), len(roots))).copy()
        while True:
            field = column[node]
            done = field < 0
            if done.all():
                break
            right = batch[rows, field] > threshold[node]
            node += np.where(done, 0, np.where(right, jump[node], 1))
        blocks.append(leaf[-1 - jump[node]].mean(axis=1))
    return np.vstack(blocks)


def note_costs(notes, supported, prior, joint):
    """Favor a position only when listening increases the model's confidence."""
    time = np.array([n["start"] for n in notes])
    strings = np.array([n["string"] for n in notes])
    counts = np.r_[0, np.cumsum([n["fret"] <= 3 for n in notes])]
    left = np.searchsorted(time, time - 2)
    right = np.searchsorted(time, time + 2, side="right")
    first = counts[right] - counts[left] >= 0.75 * (right - left)
    # Discount the learned phrase prior, already partly expressed by the
    # arranger. Require a larger acoustic update to leave first position.
    likelihood = (joint + 0.03) / np.sqrt(prior + 0.03)
    best = likelihood.argmax(axis=1)
    rise = (joint - prior)[np.arange(len(notes)), best]
    moving_up_neck = best + 1 > strings
    accepted = supported & (rise > np.where(first & moving_up_neck, 0.20, 0.05))
    return np.where(accepted[:, None], -1.5 * np.log(0.05 + likelihood), 0), int(
        accepted.sum()
    )


def playable(events):
    ringing = []
    for event in events:
        for note in event["notes"]:
            ringing = [held for held in ringing if held["end"] > note["start"]]
            ringing.append(note)
            if not grip_is_playable(tuple((n["string"], n["fret"]) for n in ringing)):
                return False
    return True


def refine(video, events, choices, local, tuning_low_to_high, capo):
    """Keep the original pitch and attack sequence, and search the same playable grips."""
    notes = [n for event in local for n in event["notes"]]
    changed = [
        (a, b) for a, b in zip(TUNING, tuning_low_to_high, strict=True) if a != b
    ]
    # A retuned bass need not disable the model for high melody notes.
    supported = np.array(
        [
            not capo
            and not any(min(a, b) <= n["pitch"] <= max(a, b) + 24 for a, b in changed)
            for n in notes
        ]
    )
    evidence = {
        "supported_notes": int(supported.sum()),
        "voting_notes": 0,
        "changed": 0,
        "rejected_unplayable": False,
    }
    if not supported.any():
        return local, evidence
    detected = [n for event in events for n in event["notes"]]
    musical, spectrum = extract(video, detected)
    with np.load(BytesIO(verified_weights()), allow_pickle=False) as weights:
        prior = predict(weights, "phrase", musical)
        joint = predict(weights, "joint", np.hstack((musical, spectrum)))
    costs, votes = note_costs(notes, supported, prior, joint)
    evidence["voting_notes"] = votes
    if not votes:
        return local, evidence
    rows = []
    start = 0
    for event, options in zip(events, choices, strict=True):
        rows.append(
            [
                sum(
                    float(costs[start + i, string - 1])
                    for i, (string, _) in enumerate(grip)
                )
                for grip in options
            ]
        )
        start += len(event["notes"])
    result, _ = arrange(events, choices, placement_costs=rows)
    if not playable(result):
        evidence["rejected_unplayable"] = True
        return local, evidence
    evidence["changed"] = sum(
        old["string"] != new["string"]
        for old, new in zip(notes, (n for e in result for n in e["notes"]), strict=True)
    )
    return result, evidence

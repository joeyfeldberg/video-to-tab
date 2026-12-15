"""Search for a playable fingering across a performance, guided by video when available."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from .fingerings import finger_frets, grip_is_playable


@dataclass
class PathStep:
    cost: float
    holds: tuple
    hand: int | None
    free_at: float
    grip: tuple
    previous: int
    releases: tuple


def hand_positions(grip):
    """Possible index-finger frets for a four-finger position, ignoring opens."""
    stopped = [fret for _, fret in grip if fret]
    if not stopped:
        return ()
    low, high = min(stopped), max(stopped)
    # Wider playable grips need an extension, already charged by stretch_cost.
    return range(max(1, min(low, high - 3)), low + 1)


def shift_cost(distance, gap, rest, anchored):
    """A pivot under a held finger costs more than moving during a rest."""
    if not distance:
        return 0
    urgency = max(0, distance - (1 + 8 * max(gap, rest)))
    effort = 1.5 if anchored else max(0, 1 - rest)
    return effort * (0.40 + 0.36 * distance + 0.22 * urgency**2)


def melody_cost(before, after, interval, gap):
    """Prefer compact runs and a consistent string for quick repetitions."""
    s, f = after
    prev_s, prev_f = before
    if gap >= 0.65:
        return 0
    if not interval:
        return 0.44 * abs(s - prev_s)
    if not f or not prev_f:
        return 0
    reach = 0.12 * abs(f - prev_f)
    crossing = 0.22 * abs(s - prev_s) if gap < 0.40 and interval <= 5 else 0
    return reach + crossing


def stretch_cost(grip):
    frets = finger_frets(dict(grip))
    if not frets or frets[0] == frets[-1]:
        return 0
    # A four-fret reach near the nut is substantially wider than the same reach up the neck.
    low, high = frets[0], frets[-1]
    width = (2 ** (-low / 12) - 2 ** (-high / 12)) / (1 - 2 ** (-1 / 12))
    # Two separated contacts at the top fret require both ring and little
    # fingers, leaving less reach to the lowest fret (and vice versa).
    crowded = frets.count(low) + frets.count(high) - 2
    return 0.85 * max(0, width - 1.9 + 0.9 * crowded) ** 2


def fret_cost(grip):
    cost = 0
    for string, fret in grip:
        # High positions can be right for a phrase. On the bass strings they need
        # a stronger reason, particularly past where the neck joins the body.
        cost += (
            0.04 * fret
            + 0.09 * max(0, fret - 9)
            + 0.16 * (string / 6) ** 2 * max(0, fret - 12) ** 2
        )
    return cost


def visual_hints(events, choices, observations):
    """Keep only observations the corresponding pitch-equivalent options can represent."""
    hints = {}
    for observation in observations:
        index = observation.get("attack")
        if type(index) is not int or not 0 <= index < len(events):
            continue
        pitches = {
            note["pitch"]: slot for slot, note in enumerate(events[index]["notes"])
        }
        contacts = {}
        for contact in observation.get("contacts", []):
            pitch, string, fret = (
                contact.get(field) for field in ("pitch", "string", "fret")
            )
            if pitch in pitches and type(string) is int and type(fret) is int:
                contacts.setdefault(pitches[pitch], set()).add((string, fret))
        region = observation.get("hand_range", [])
        if (
            len(region) == 2
            and all(type(fret) is int for fret in region)
            and 0 <= region[0] <= region[1] <= 30
            and region[1] - region[0] <= 5
            and any(
                max(1, region[0]) <= fret <= region[1]
                for grip in choices[index]
                for _, fret in grip
            )
        ):
            region = [max(1, region[0]), region[1]]
        else:
            region = []
        locations = {
            slot: next(iter(positions))
            for slot, positions in contacts.items()
            if len(positions) == 1
            and any(grip[slot] in positions for grip in choices[index])
        }
        if region:
            low, high = region
            locations = {
                slot: position
                for slot, position in locations.items()
                if position[1] == 0 or low - 1 <= position[1] <= high + 1
            }
        if not any(
            all(grip[slot] == position for slot, position in locations.items())
            for grip in choices[index]
        ):
            locations = {}
        calibrated = observation.get("source") == "fretboard"
        confidence = (
            14 if calibrated else (5 if region and region[1] - region[0] <= 2 else 1.5)
        )
        if not region:
            frets = [fret for _, fret in locations.values() if fret]
            region = [max(1, min(frets) - 1), max(frets) + 1] if frets else []
        if locations or region:
            hints[index] = (locations, region, confidence)
    return hints


def observation_costs(events, choices, hints):
    anchors = [
        (events[index]["time"], region)
        for index, (_, region, _) in sorted(hints.items())
        if region
    ]
    times = [time for time, _ in anchors]
    costs = []
    for index, (event, options) in enumerate(zip(events, choices)):
        contacts, region, confidence = hints.get(index, ({}, [], 0))
        weight = 2.2 if confidence == 14 else 0.8
        if not region and times:
            time = event["time"]
            point = bisect_left(times, time)
            at, region = min(
                anchors[max(0, point - 1) : point + 1],
                key=lambda pair: abs(pair[0] - time),
            )
            weight = 0.42 * max(0, 1 - abs(at - time) / 0.85)
        penalties = []
        for grip in options:
            penalty = confidence * sum(
                grip[slot] != observed for slot, observed in contacts.items()
            )
            if region and weight:
                low, high = region
                penalty += weight * sum(
                    max(low - fret, fret - high, 0) for _, fret in grip if fret
                )
            penalties.append(penalty)
        costs.append(penalties)
    return costs


def sustain(holds, attacks, playable):
    """Keep ringing strings until the first pluck that conflicts with them."""
    cost = 0
    releases = []
    ringing = sorted(holds, key=lambda hold: (hold[1] != 0, -hold[2]))
    # A rolled chord can require lifting a finger before its own string is
    # picked again. Check the intermediate grips, too.
    for time, partial in attacks:
        sounding = list(partial)
        kept = []
        for string, fret, end, pitch in ringing:
            if end <= time:
                continue
            if playable(tuple(sorted([*sounding, (string, fret)]))):
                sounding.append((string, fret))
                kept.append((string, fret, end, pitch))
            else:
                releases.append((string, time))
                if (string, fret) not in partial:
                    # Allow short detector tails, but protect audible sustain.
                    early = end - time
                    cost += min(5.0, 2.5 * early + 12 * max(0, early - 0.04))
        ringing = kept
        if not ringing:
            break
    return tuple(ringing), tuple(releases), cost


def arrange(events, choices, observations=(), *, placement_costs=None):
    """Beam search through playable grips while accounting for notes that still ring."""
    hints = visual_hints(events, choices, observations)
    visual_costs = observation_costs(events, choices, hints)
    if placement_costs is not None:
        for row, extra in zip(visual_costs, placement_costs, strict=True):
            row[:] = [a + b for a, b in zip(row, extra, strict=True)]
    playable = lru_cache(maxsize=16384)(grip_is_playable)
    stretch = lru_cache(maxsize=16384)(stretch_cost)
    positions = lru_cache(maxsize=16384)(hand_positions)
    paths = [PathStep(0, (), None, 0, (), -1, ())]
    history = []
    for index, (event, options) in enumerate(zip(events, choices)):
        notes, time = event["notes"], event["time"]
        gap = time - events[index - 1]["time"] if index else 0
        plucks = sorted({note["start"] for note in notes})
        pitches = {note["pitch"] for note in notes}
        # Different hand positions can sustain the same strings. Compute each
        # transition's releases and stretch only once for all such paths.
        by_holds = defaultdict(list)
        for previous, path in enumerate(paths):
            by_holds[path.holds].append((previous, path))
        next_paths = {}
        for grip, visual_cost in zip(options, visual_costs[index]):
            starts = tuple(
                (string, fret, note["end"], note["pitch"])
                for (string, fret), note in zip(grip, notes)
            )
            attacks = [
                (at, tuple(pos for pos, n in zip(grip, notes) if n["start"] <= at))
                for at in plucks
            ]
            base_cost = fret_cost(grip) + visual_cost
            if len(grip) >= 3:
                # Neutralize the low-fret bonus for opens in chords. A stopped
                # note one string over (usually fret 5) can share the grip.
                base_cost += 0.20 * sum(fret == 0 for _, fret in grip)
            for prior, alternatives in by_holds.items():
                ringing, releases, penalty = sustain(prior, attacks, playable)
                holds = tuple(sorted(starts + ringing))
                shape = tuple((s, f) for s, f, _, _ in holds)
                hands = positions(shape)
                penalty += stretch(shape)
                penalty += 0.32 * sum(pitch in pitches for _, _, _, pitch in ringing)
                anchored = any(fret for _, fret, _, _ in ringing)
                end = max((end for _, f, end, _ in holds if f), default=None)
                for previous, path in alternatives:
                    cost = path.cost + base_cost + penalty
                    if len(grip) == len(path.grip) == 1:
                        before = events[index - 1]["notes"][0]
                        interval = abs(notes[0]["pitch"] - before["pitch"])
                        cost += melody_cost(path.grip[0], grip[0], interval, gap)
                    # Open strings leave the hand free once the last stop ends.
                    free_at = end if hands else min(time, path.free_at)
                    rest = max(0, time - path.free_at)
                    for hand in hands or (path.hand,):
                        total = cost
                        if path.hand is not None:
                            total += shift_cost(
                                abs(hand - path.hand), gap, rest, anchored
                            )
                        key = (holds, hand, free_at, grip)
                        if key not in next_paths or total < next_paths[key].cost:
                            next_paths[key] = PathStep(
                                total, holds, hand, free_at, grip, previous, releases
                            )
        paths = sorted(next_paths.values(), key=lambda path: path.cost)[:40]
        history.append(paths)

    selected = []
    previous = 0
    for paths in reversed(history):
        step = paths[previous]
        selected.append(step)
        previous = step.previous

    arranged, ringing = [], {}
    applied_contacts = 0
    for index, (event, step) in enumerate(zip(events, reversed(selected))):
        for string, release_at in step.releases:
            prior = ringing[string]
            prior["end"] = min(prior["end"], max(prior["start"] + 0.001, release_at))
        notes = []
        for note, (string, fret) in zip(event["notes"], step.grip):
            placed = {**note, "string": string, "fret": fret}
            ringing[string] = placed
            notes.append(placed)
        applied_contacts += sum(
            step.grip[slot] == observed
            for slot, observed in hints.get(index, ({}, [], 0))[0].items()
        )
        arranged.append({**event, "notes": notes})
    return arranged, {
        "visible_contacts_used": applied_contacts,
        "attacks_with_video_evidence": len(hints),
    }

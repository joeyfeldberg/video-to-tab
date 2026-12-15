"""Group polyphonic plucks, then search string/fret paths across the performance."""

from itertools import product
from statistics import median


def grip_is_playable(grip):
    by_string = dict(grip)
    if len(by_string) != len(grip):
        return False
    fingers = finger_frets(by_string)
    if not fingers:
        return True
    reach = 5 if fingers[0] >= 7 else 4
    return len(fingers) <= 4 and fingers[-1] - fingers[0] <= reach


def finger_frets(by_string):
    """One fret per required finger, counting each possible barre once."""
    fingers = []
    for fret in sorted(set(by_string.values()) - {0}):
        last = None
        for string in sorted(s for s, f in by_string.items() if f == fret):
            # A barre can cross higher stopped strings, but an open or lower string breaks it.
            if last is None or any(
                by_string.get(s, fret) < fret for s in range(last + 1, string)
            ):
                fingers.append(fret)
            last = string
    return fingers


def shapes(notes, tuning, frets):
    pools = [
        [
            (i, n["pitch"] - p)
            for i, p in enumerate(tuning, 1)
            if 0 <= n["pitch"] - p <= frets
        ]
        for n in notes
    ]
    if len(pools) > 6:
        return []
    return [grip for grip in product(*pools) if grip_is_playable(grip)]


def placement(grip):
    frets = [f for _, f in grip if f]
    return median(frets) if frets else None


def group_attacks(notes, tuning, fret_count):
    groups = []
    for n in sorted(notes, key=lambda n: (n["start"], n["pitch"])):
        if (
            not groups
            or n["start"] - groups[-1][0]["start"] > 0.035
            or n["pitch"] in [p["pitch"] for p in groups[-1]]
        ):
            groups.append([])
        groups[-1].append(n)
    dropped, events, choices = [], [], []
    for group in groups:
        grip_options = shapes(group, tuning, fret_count)
        while group and not grip_options:
            loser = min(group, key=lambda n: n["strength"])
            group.remove(loser)
            dropped.append(loser)
            grip_options = shapes(group, tuning, fret_count) if group else []
        if not group:
            continue
        events.append({"time": group[0]["start"], "notes": group})
        choices.append(grip_options)
    return events, dropped, choices

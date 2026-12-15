"""Validate reviewed notes and produce alternatives that preserve the current chord."""

import math


def add_position_candidates(events, choices):
    for event, grips in zip(events, choices):
        notes = event["notes"]
        current = [(note["string"], note["fret"]) for note in notes]
        alternatives = [set() for note in notes]
        for grip in grips:
            changed = [
                index
                for index, (old, new) in enumerate(zip(current, grip))
                if old != new
            ]
            if len(changed) == 1:
                index = changed[0]
                alternatives[index].add(grip[index])
        for note, positions in zip(notes, alternatives):
            note["position_candidates"] = [
                {"string": string, "fret": fret} for string, fret in sorted(positions)
            ]


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(events, tuning, frets, seconds):
    if not isinstance(events, list) or not events:
        raise ValueError("Supply at least one event to export or transpose.")
    arrangement, sounding = [], {}
    last_time = -1
    for event in events:
        if (
            not isinstance(event, dict)
            or not number(event.get("time"))
            or not last_time <= event["time"] < seconds
        ):
            raise ValueError(
                "Edited events must be ordered by time inside the excerpt."
            )
        attack = event["time"]
        if attack < 0 or not isinstance(event.get("notes"), list) or not event["notes"]:
            raise ValueError(
                "Every edited attack must contain notes and a non-negative time."
            )
        notes = []
        used = set()
        for note in event["notes"]:
            if not isinstance(note, dict):
                raise ValueError("Every edited note must be a JSON object.")
            string, fret, pitch = (note.get(key) for key in ("string", "fret", "pitch"))
            if (
                type(string) is not int
                or not 1 <= string <= len(tuning)
                or string in used
                or type(fret) is not int
                or not 0 <= fret <= frets
                or type(pitch) is not int
                or pitch != tuning[string - 1] + fret
            ):
                raise ValueError(
                    "Edited positions must sound the written pitches and use each string once per attack."
                )
            start, end = note.get("start"), note.get("end")
            velocity = note.get("velocity", 80)
            if (
                not number(start)
                or not number(end)
                or not attack <= start < end <= seconds
                or start - attack > 0.036
                or type(velocity) is not int
                or not 1 <= velocity <= 127
            ):
                raise ValueError(
                    "Edited note timing and velocity must stay within the clip and attack."
                )
            placed = {**note, "velocity": velocity}
            prior = sounding.get(string)
            if prior and start <= prior["start"]:
                raise ValueError(
                    "Edited notes on the same string must have distinct and ordered starts."
                )
            if prior and prior["end"] > start:
                prior["end"] = start
            sounding[string] = placed
            used.add(string)
            notes.append(placed)
        arrangement.append({"time": attack, "notes": notes})
        last_time = attack
    return arrangement

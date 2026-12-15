"""User-selected exports from the arranged note events."""

from .techniques import annotations

FILENAMES = {"ascii": "tab.txt", "midi": "performance.mid", "gp5": "tab.gp5"}


def ascii_tab(destination, source, events, tuning, capo, techniques=None):
    from pretty_midi import note_number_to_name

    labels = [note_number_to_name(pitch - capo) for pitch in tuning]
    lines = [
        source["title"],
        "Tuning low to high  " + " ".join(reversed(labels)),
        f"Capo fret {capo}. Fret numbers are relative to the capo.",
        "Times are seconds from the start of the excerpt.",
        "",
    ]
    links, strokes = annotations(events, techniques or ())

    def fret(position):
        i, string = position
        return next(n["fret"] for n in events[i]["notes"] if n["string"] == string)

    prefixes = {}
    for origin, (kind, target) in links.items():
        if kind == "slide":
            prefixes[target] = "/" if fret(target) > fret(origin) else "\\"
        else:
            prefixes[target] = "h" if kind == "hammer_on" else "p"
    if prefixes:
        lines.insert(-1, r"h hammer-on   p pull-off   / slide up   \ slide down")
    if strokes:
        lines.insert(-1, "Strums   D down   U up   ? direction unknown")
    symbols = {"down": "D", "up": "U", "unknown": "?"}
    stroke_marks = {i: symbols[direction] for i, (direction, _) in strokes.items()}
    for first in range(0, len(events), 10):
        block = events[first : first + 10]
        times = [f"{event['time']:.2f}" for event in block]
        lines.append("sec  " + "  ".join(times))
        if any(first + j in stroke_marks for j in range(len(block))):
            lines.append(
                "str  "
                + "".join(
                    stroke_marks.get(i, "").ljust(len(time) + 2)
                    for i, time in enumerate(times, first)
                ).rstrip()
            )
        for string, label in enumerate(labels, start=1):
            values = [
                next(
                    (
                        prefixes.get((i, string), "") + str(note["fret"])
                        for note in event["notes"]
                        if note["string"] == string
                    ),
                    "-",
                )
                for i, event in enumerate(block, first)
            ]
            lines.append(
                f"{label:4}|"
                + "".join(
                    value.ljust(len(time) + 2, "-")
                    for time, value in zip(times, values)
                )
                + "|"
            )
        lines.append("")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def midi_export(destination, events):
    from pretty_midi import Instrument, Note, PrettyMIDI

    midi = PrettyMIDI(resolution=960)
    strings = [Instrument(25, name=f"Guitar string {number}") for number in range(1, 7)]
    for event in events:
        for note in event["notes"]:
            strings[note["string"] - 1].notes.append(
                Note(note["velocity"], note["pitch"], note["start"], note["end"])
            )
    midi.instruments.extend(instrument for instrument in strings if instrument.notes)
    midi.write(str(destination))


def write_export(kind, folder, source, events, tuning, capo, frets, techniques=None):
    destination = folder / FILENAMES[kind]
    if kind == "ascii":
        ascii_tab(destination, source, events, tuning, capo, techniques)
    elif kind == "midi":
        midi_export(destination, events)
    else:
        from .engine.export_tab import write_gp5

        source_label = source["uri"] if source["kind"] == "youtube" else "Local video"
        write_gp5(
            destination,
            source["title"],
            source["artist"],
            source_label,
            events,
            tuning,
            capo,
            frets,
            techniques,
        )
    return destination.name

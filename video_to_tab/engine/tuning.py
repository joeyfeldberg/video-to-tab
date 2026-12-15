"""Read six-string tuning declarations from source metadata."""

import re

import pretty_midi


STANDARD_TUNING = "E2,A2,D3,G3,B3,E4"
DROP_D = "D2,A2,D3,G3,B3,E4"
DROP_C = "C2,G2,C3,F3,A3,D4"
DROP_C_SHARP = "C#2,G#2,C#3,F#3,A#3,D#4"
DROP_B = "B1,F#2,B2,E3,G#3,C#4"
E_FLAT_STANDARD = "D#2,G#2,C#3,F#3,A#3,D#4"
D_STANDARD = "D2,G2,C3,F3,A3,D4"
NAMED_TUNINGS = (
    (r"double\s+drop\s*d\b", "D2,A2,D3,G3,B3,D4"),
    (r"(?<!double )\bdrop\s*d\b", DROP_D),
    (r"\bdrop\s*c#(?!\w)", DROP_C_SHARP),
    (r"\bdrop\s*c\b(?!#)", DROP_C),
    (r"\bdrop\s*b\b", DROP_B),
    (r"\bdadgad\b", "D2,A2,D3,G3,A3,D4"),
    (r"\b(?:eb standard|e-flat standard|(?:half|1/2)[ -]step down)\b", E_FLAT_STANDARD),
    (r"\b(?:d standard|(?:full|whole)[ -]step down)\b", D_STANDARD),
    (r"\bopen d\b", "D2,A2,D3,F#3,A3,D4"),
    (r"\bopen g\b", "D2,G2,D3,G3,B3,D4"),
    (r"\bopen e\b", "E2,B2,E3,G#3,B3,E4"),
    (r"\b(?:e standard|standard tuning|tuning\s*:\s*standard)\b", STANDARD_TUNING),
)
NOTE = r"[A-G][#b]?[0-8]?"
LISTED_NOTES = re.compile(rf"(?<![\w#])(?:{NOTE}[ ,/|\-]+){{5}}{NOTE}(?![\w#])", re.I)
COMPACT_NOTES = re.compile(r"(?<![\w#])(?:[A-G][#b]?){6}(?![\w#])")
CAPO = re.compile(
    r"\bcapo\s*[:=]?\s*(?:is\s+)?(?:on\s+(?:the\s+)?)?(?:fret\s*)?(\d{1,2})(?:st|nd|rd|th)?\b",
    re.I,
)


def listed_tuning(notes, high_to_low):
    if high_to_low or (
        all(note[-1].isdigit() for note in notes)
        and pretty_midi.note_name_to_number(notes[0])
        > pretty_midi.note_name_to_number(notes[-1])
    ):
        notes = notes[::-1]
    pitches = []
    for note, standard in zip(notes, (40, 45, 50, 55, 59, 64)):
        if note[-1].isdigit():
            pitches.append(pretty_midi.note_name_to_number(note))
        else:
            pitches.append(
                min(
                    (
                        pretty_midi.note_name_to_number(note + str(octave))
                        for octave in range(1, 6)
                    ),
                    key=lambda pitch: abs(pitch - standard),
                )
            )
    return ",".join(pretty_midi.note_number_to_name(pitch) for pitch in pitches)


def metadata_setup(title, description, capo_override=None):
    text = (title + "\n" + description).replace("♯", "#").replace("♭", "b")
    tunings, evidence = set(), []
    for line in text.splitlines():
        line = " ".join(line.split())
        has_tuning_label = re.search(r"\btun(?:ing|ed|e)\b", line, re.I)
        explicit = list(LISTED_NOTES.finditer(line)) or list(
            COMPACT_NOTES.finditer(line)
        )
        for match in explicit:
            if not has_tuning_label and match.group() != line:
                continue
            notes = re.findall(NOTE, match.group(), match.re.flags)
            try:
                tunings.add(
                    listed_tuning(
                        notes, bool(re.search(r"high\W+to\W+low", line, re.I))
                    )
                )
            except ValueError:
                pass
        for pattern, tuning in NAMED_TUNINGS:
            if re.search(pattern, line, re.I) and (
                has_tuning_label or not pattern.startswith(r"\bopen ")
            ):
                tunings.add(tuning)

    capos = {int(fret) for fret in CAPO.findall(text) if int(fret) <= 29}
    if re.search(r"\b(?:no capo|without (?:a )?capo|capo\s*:\s*none)\b", text, re.I):
        capos.add(0)
    if capo_override is not None:
        capo = capo_override
        evidence.append(f"Capo fret {capo} supplied on the command line.")
    elif len(capos) == 1:
        capo = capos.pop()
        evidence.append(f"YouTube metadata specifies capo fret {capo}.")
    else:
        capo = 0
        message = (
            "Capo mentions disagree."
            if capos
            else "No capo was specified in the YouTube metadata."
        )
        evidence.append(message + " Confirm whether to use capo fret 0.")

    if len(tunings) == 1:
        evidence.insert(0, "Tuning found in the YouTube title or description.")
        return tunings.pop(), capo, evidence
    evidence.insert(
        0,
        "YouTube metadata mentions different tunings."
        if tunings
        else "No tuning was found in the YouTube title or description.",
    )
    return None, capo, evidence

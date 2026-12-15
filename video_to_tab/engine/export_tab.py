"""Write and verify a Guitar Pro 5 export."""

import guitarpro
from guitarpro import models as gp

from ..techniques import annotations


def write_gp5(path, title, artist, url, events, tuning, capo, frets, techniques=None):
    # 32 slots per second: a 64th-note grid at the editorial tempo of 120.
    # Anchor the GP at first attack; keep exact source time in MIDI and ASCII.
    first = events[0]["time"]

    # GP5 stores metadata in a legacy single-byte code page. Other files retain Unicode.
    def gp5_text(name):
        return name[:100].encode("cp1252", "replace").decode("cp1252")

    song = gp.Song(title=gp5_text(title), artist=gp5_text(artist), tempo=120)
    song.notice = [
        url,
        f"First attack at {first:.3f}s. Barlines and rhythms use an approximate 120 BPM grid.",
    ]
    track = song.tracks[0]
    track.name = "Guitar"
    track.strings = [gp.GuitarString(i, p - capo) for i, p in enumerate(tuning, 1)]
    track.offset = capo
    track.fretCount = frets
    track.channel.instrument = 25
    track.measures.clear()
    song.measureHeaders.clear()
    starts, ends, slots = {}, {}, []
    last = -1
    for event in events:
        slot = max(last + 1, round((event["time"] - first) * 32))
        slots.append(slot)
        starts[slot] = {n["string"]: n for n in event["notes"]}
        for string, n in starts[slot].items():
            ends[slot, string] = max(slot + 1, round((n["end"] - first) * 32))
        last = slot
    links, strokes = annotations(events, techniques or ())
    expected_links, expected_strokes = {}, {}
    for (i, string), (kind, (j, _)) in links.items():
        # In GP a slur starts on the last segment before the destination.
        # Bridge tiny detection gaps on this grid only. MIDI retains exact times.
        ends[slots[i], string] = slots[j]
        expected_links[slots[j], string] = "slide" if kind == "slide" else "hammer"
    for i, (direction, group) in strokes.items():
        # A native stroke affects the full beat. Keep partial and multi-beat
        # member lists in JSON instead of changing the score's attack groups.
        if (
            direction != "unknown"
            and all(j == i for j, _ in group)
            and len(group) == len(events[i]["notes"])
        ):
            expected_strokes[slots[i]] = gp.BeatStrokeDirection[direction]
    stop = 64 * ((max(ends.values()) + 63) // 64)
    boundaries = sorted(set(starts) | set(ends.values()) | set(range(0, stop + 1, 64)))
    ringing = {}
    for a, b in zip(boundaries, boundaries[1:]):
        if a % 64 == 0:
            header = gp.MeasureHeader(number=1 + a // 64, start=960 + 60 * a)
            song.measureHeaders.append(header)
            measure = gp.Measure(track, header)
            track.measures.append(measure)
            voice = measure.voices[0]
        ringing = {s: v for s, v in ringing.items() if v[1] > a}
        new = starts.get(a, {})
        ringing.update({s: (n, ends[a, s]) for s, n in new.items()})
        slot = a
        while slot < b:
            units = 1 << ((b - slot).bit_length() - 1)
            beat = gp.Beat(
                voice,
                start=960 + 60 * slot,
                duration=gp.Duration(64 // units),
                status=gp.BeatStatus.normal if ringing else gp.BeatStatus.rest,
            )
            if slot in expected_strokes:
                beat.effect.stroke = gp.BeatStroke(
                    expected_strokes[slot], gp.Duration.hundredTwentyEighth
                )
            for s, (n, _) in sorted(ringing.items()):
                kind = gp.NoteType.normal if slot == a and s in new else gp.NoteType.tie
                beat.notes.append(
                    gp.Note(
                        beat,
                        string=s,
                        value=n["fret"],
                        velocity=n["velocity"],
                        type=kind,
                    )
                )
                effect = expected_links.get((slot + units, s))
                if effect == "slide":
                    beat.notes[-1].effect.slides = [gp.SlideType.legatoSlideTo]
                elif effect == "hammer":
                    beat.notes[-1].effect.hammer = True
            voice.beats.append(beat)
            slot += units
    guitarpro.write(song, str(path), version=(5, 1, 0), encoding="cp1252")
    recovered = guitarpro.parse(str(path)).tracks[0]
    actual = []
    actual_links, actual_strokes = {}, {}
    for measure in recovered.measures:
        beats = measure.voices[0].beats
        if sum(b.duration.time for b in beats) != measure.header.length:
            raise ValueError("GP5 measure length verification failed")
        for beat in beats:
            slot = (beat.start - 960) // 60
            if beat.effect.stroke.direction != gp.BeatStrokeDirection.none:
                actual_strokes[slot] = beat.effect.stroke.direction
            for note in beat.notes:
                end = slot + beat.duration.time // 60
                if note.effect.hammer:
                    actual_links[end, note.string] = "hammer"
                if note.effect.slides == [gp.SlideType.legatoSlideTo]:
                    actual_links[end, note.string] = "slide"
            actual.extend(
                sorted(
                    (n.string, n.value)
                    for n in beat.notes
                    if n.type == gp.NoteType.normal
                )
            )
    expected = [
        pair
        for e in events
        for pair in sorted((n["string"], n["fret"]) for n in e["notes"])
    ]
    if (
        actual != expected
        or recovered.offset != capo
        or [s.value + capo for s in recovered.strings] != tuning
    ):
        raise ValueError("GP5 tuning or string/fret verification failed")
    if actual_links != expected_links or actual_strokes != expected_strokes:
        raise ValueError("GP5 technique verification failed")

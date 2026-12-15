"""Suggest a tuning from repeatable bass attacks and supporting upper notes."""

from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile
from pretty_midi import note_number_to_name

STANDARD_INTERVALS = (0, 5, 10, 15, 19, 24)
DROPPED_INTERVALS = (0, 7, 12, 17, 21, 26)

# Common alternate layouts whose bass can rule out standard tuning.
BASS_LAYOUTS = {
    35: DROPPED_INTERVALS,
    36: DROPPED_INTERVALS,
    37: DROPPED_INTERVALS,
    38: DROPPED_INTERVALS,
    39: STANDARD_INTERVALS,
}
FFT_SIZE = 32_768
ATTACK_SPACING = 0.55


def spectrum(audio, rate, start, end):
    data = audio[max(0, round(start * rate)) : max(0, round(end * rate))]
    if len(data) < rate * 0.10:
        return None
    return np.abs(np.fft.rfft(data * np.hanning(len(data)), n=FFT_SIZE)) / len(data)


def frequency_band(rate, frequency, deviation):
    low = frequency * 2 ** (-deviation / 12)
    high = frequency * 2 ** (deviation / 12)
    return slice(round(low * FFT_SIZE / rate), round(high * FFT_SIZE / rate) + 1)


def confirms_attack(audio, rate, note):
    """Require a newly sounding spectral peak near the detected pitch."""
    start = note["start"]
    before = spectrum(audio, rate, start - 0.19, start - 0.015)
    after = spectrum(audio, rate, start + 0.015, start + 0.19)
    if before is None or after is None:
        return False

    frequency = 440 * 2 ** ((note["pitch"] - 69) / 12)
    target = frequency_band(rate, frequency, 0.32)
    nearby = frequency_band(rate, frequency, 0.75)
    peak_bin = nearby.start + int(np.argmax(after[nearby]))
    peak = after[peak_bin]
    loudest = np.max(after[round(45 * FFT_SIZE / rate) : round(1500 * FFT_SIZE / rate)])
    return (
        target.start <= peak_bin < target.stop
        and peak > 2 * np.max(before[target])
        and peak >= 0.08 * loudest
        and loudest > 0
    )


def independent_attacks(audio, rate, notes, relevant):
    attacks = defaultdict(list)
    for note in sorted(notes, key=lambda item: item["start"]):
        pitch = note["pitch"]
        if (
            pitch not in relevant
            or note["strength"] < 0.35
            or note["end"] - note["start"] < 0.09
        ):
            continue
        starts = attacks[pitch]
        if starts and note["start"] - starts[-1] < ATTACK_SPACING:
            continue
        if confirms_attack(audio, rate, note):
            starts.append(note["start"])
    return attacks


def has_separate_support(attacks, bass, pitches):
    # Do not count a bass attack's overtone as an upper note. Favor pitches
    # with fewer available attacks so a busy chord need not decide the layout.
    occupied = list(attacks[bass])
    for pitch in sorted(pitches, key=lambda candidate: len(attacks[candidate])):
        for start in attacks[pitch]:
            index = bisect_left(occupied, start - 0.07)
            if index == len(occupied) or occupied[index] > start + 0.07:
                occupied.insert(index, start)
                break
        else:
            return False
    return True


def suggest_tuning(
    sample: Path, notes: list[dict], capo: int | None
) -> tuple[list[int] | None, list[str]]:
    """Return a tentative capo-relative proposal, or abstain with evidence.

    The bass has to recur on distinct attacks below the known standard
    range. The remaining strings are a candidate shape, with independent
    support from the second bass and both treble pitches. Confirmation still
    matters because those notes may also be played fretted in another tuning.
    """
    possible = {
        bass if capo is None else bass + capo: [bass + interval for interval in layout]
        for bass, layout in BASS_LAYOUTS.items()
    }
    standard_floor = 40 if capo is None else 40 + capo
    low_pitches = {note["pitch"] for note in notes if note["pitch"] < standard_floor}
    if not low_pitches:
        return None, [
            "The audio sample had no detected bass below the standard range that could distinguish tuning."
        ]

    # The caller normalizes the selected audio windows to one PCM sample.
    audio, rate = soundfile.read(sample, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    relevant = low_pitches.copy()
    for proposal in possible.values():
        relevant.update(
            proposal[index] if capo is None else proposal[index] + capo
            for index in (1, 4, 5)
        )
    attacks = independent_attacks(audio, rate, notes, relevant)

    witnessed = [pitch for pitch in low_pitches if attacks[pitch]]
    if not witnessed:
        return None, ["The waveform did not corroborate the detected low bass."]
    bass = min(witnessed)
    bass_name = note_number_to_name(bass)
    count = len(attacks[bass])
    if count < 2:
        return None, [f"Only one independent {bass_name} bass attack was confirmed."]

    evidence = [
        f"The waveform confirms {count} separate sounding {bass_name} bass attacks."
    ]
    proposal = possible.get(bass)
    if proposal is None:
        return None, [
            *evidence,
            "No supported layout explains that bass together with the other observed notes.",
        ]
    supporting = [
        proposal[index] if capo is None else proposal[index] + capo
        for index in (1, 4, 5)
    ]
    if not has_separate_support(attacks, bass, supporting):
        return None, [
            *evidence,
            "The remaining notes do not give enough support for a full tuning suggestion.",
        ]
    first, second, third = map(note_number_to_name, supporting)
    heard = f"{first}, {second} and {third}"
    evidence.append(f"Separate {heard} attacks also fit the proposed layout.")
    if capo is None:
        evidence.append(
            "This suggestion assumes no capo. Confirm the capo and all six strings."
        )
    else:
        evidence.append("Other tunings may fit these notes. Confirm all six strings.")
    return proposal, evidence

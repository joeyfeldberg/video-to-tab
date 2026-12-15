"""Check for abrupt, uninterrupted changes of a ringing string in Fast mode."""

from pathlib import Path

import numpy as np

from ..techniques import previous_notes
from . import music_ornament, pick_attack, release
from .articulation import SAMPLE_RATE as RATE, _exchange, _hz, _neighborhood

_MS = round(RATE / 1000)
_RADIUS = 70 * _MS
_WINDOW = np.hanning(55 * _MS)
_FFT = 8192
_BINS = np.fft.rfftfreq(_FFT, 1 / RATE)
_SPLICES = _RADIUS + np.arange(-30, 31) * _MS


def _shoulder(signal, note, others, side):
    """Extrapolate the nearby steady sound toward the change, with phase.

    Assign each spectral peak only once. A second ringing string can explain
    part of the waveform but its energy cannot excuse a mute in the melody.
    """
    start = 0 if side < 0 else len(signal) - len(_WINDOW)
    x = signal[start : start + len(_WINDOW)]
    spectrum = np.fft.rfft(x * _WINDOW, _FFT)
    level = abs(spectrum)
    bins = (
        np.flatnonzero(
            (level[1:-1] > level[2:])
            & (level[1:-1] > level[:-2])
            & (level[1:-1] > 0.03 * level.max())
            & (_BINS[1:-1] < 3800)
        )
        + 1
    )
    hz = _BINS[bins]
    roots = np.array([_hz(n["pitch"]) for n in [note, *others]])[:, None]
    distance = abs(np.maximum(1, np.rint(hz / roots)) * roots - hz)
    keep = distance.min(axis=0) < np.maximum(6, 0.023 * hz)
    melody = distance[:, keep].argmin(axis=0) == 0
    if melody.sum() < 3:
        return None
    gain = spectrum[bins[keep]] * (4 / len(x))
    strength = np.linalg.norm(gain[melody])
    if strength < 1e-6:
        return None
    phase = (np.arange(len(signal))[:, None] - start) * (2 * np.pi / RATE) * hz[keep]
    waves = np.cos(phase + np.angle(gain)) * abs(gain)
    lead = waves[:, melody].sum(axis=1)
    residual = signal - waves.sum(axis=1)
    error = np.linalg.norm(residual[start : start + len(x)]) / max(
        np.linalg.norm(x), 1e-8
    )
    if error > 0.45:
        return None

    def energy(wave):
        # Allow a brief fret impact at the splice. A pluck after several
        # milliseconds of silence still leaves a measurable prediction error.
        power = np.cumsum(wave**2)
        return side * (power[_SPLICES + side * 16 * _MS] - power[_SPLICES + side * _MS])

    norm = np.maximum(energy(lead), 1e-14)
    return strength, energy(residual) / norm, energy(lead + residual) / norm


def _handoff(audio, a, b, near):
    t = b["start"]
    center = round(t * RATE)
    signal = audio[center - _RADIUS : center + _RADIUS]
    others = [
        n
        for n in near
        if n is not a and n is not b and n["end"] > t - 0.07 and n["start"] < t + 0.07
    ]
    # Remove the low bass fundamental when listening for a higher voice.
    if others:
        low = _hz(min(a["pitch"], b["pitch"]))
        bins = np.fft.rfftfreq(len(signal), 1 / RATE)
        signal = np.fft.irfft(
            np.fft.rfft(signal) * np.clip((bins / low - 0.6) / 0.35, 0, 1)
        )
    left = _shoulder(signal, a, [n for n in others if n["start"] < t - 0.025], -1)
    if left is None:
        return None
    right = _shoulder(signal, b, [n for n in others if n["end"] > t + 0.025], 1)
    if right is None:
        return None
    old, early, before = left
    new, late, after = right
    cost = np.maximum(early, late)
    i = cost.argmin()
    gain = 20 * np.log10(new / old)
    floor = min(before[i], after[i])
    peak = max(before[i], after[i])
    if cost[i] > 0.35 or floor < 0.65 or peak > 1.6 or not -10 <= gain <= 3:
        return None
    # An independent pluck can follow the release almost immediately.
    # Require a clear spectral exchange without a sharp broadband attack
    # or a strong increase in the destination's harmonic energy.
    exchange = _exchange(audio, a, b, others)
    # When accompaniment masks the melody, the fallback exchange estimate
    # may measure the same bass harmonics on both sides of the change.
    good = (
        not exchange["shared"]
        and min(exchange["drop"], exchange["rise"]) >= 6
        and exchange["attack"] <= -20
        and exchange["gain"] <= 3
        and not release._glide(audio, a, b)
    )
    return dict(
        marked=bool(good),
        residual=round(float(cost[i]), 3),
        gain_db=round(float(gain), 2),
        floor=round(float(floor), 3),
        peak=round(float(peak), 3),
        offset_ms=int(i) - 30,
        voices=len(others),
        **exchange,
    )


def _oscillating(near, string, t):
    """Leave repeated alternating runs to Fast's directional comparison."""
    line = [
        n["pitch"] for n in near if n["string"] == string and abs(n["start"] - t) < 1.2
    ]
    return sum(a == c and a != b for a, b, c in zip(line, line[1:], line[2:])) >= 3


def _continuous(audio, events, links, *, audit=None, original_events=None):
    """Add supported slurs only between existing adjacent same-string notes."""
    notes = [n for event in events for n in event["notes"]]
    result = list(links)
    if len(notes) < 2:
        return result
    original = None
    if original_events is not None:
        original = {
            (n["start"], n["pitch"]) for e in original_events for n in e["notes"]
        }
    occupied = {m["target"] for m in result}
    local = _neighborhood(sorted(notes, key=lambda n: n["start"]))
    for j, i in previous_notes(notes).items():
        a, b = notes[i], notes[j]
        t = b["start"]
        step = b["pitch"] - a["pitch"]
        if not (
            j not in occupied
            and 1 <= abs(step) <= 4
            and a["fret"] is not None
            and b["fret"] is not None
            and step == b["fret"] - a["fret"]
            and t - a["start"] >= 0.065
            and b["end"] - t >= 0.065
            and abs(t - a["end"]) <= 0.045
            and _RADIUS <= round(t * RATE) <= len(audio) - _RADIUS
        ):
            continue
        if original is not None and any(
            (n["start"], n["pitch"]) not in original for n in (a, b)
        ):
            continue
        near = local(t - 1.2, t + 1.2)
        if _oscillating(near, b["string"], t):
            continue
        evidence = _handoff(audio, a, b, near)
        if evidence is None:
            continue
        if evidence["marked"]:
            result.append(
                dict(
                    source=i,
                    target=j,
                    kind="hammer_on" if step > 0 else "pull_off",
                    confidence=0.8,
                )
            )
        if audit is not None:
            audit.append(dict(source=i, target=j, **evidence))
    return sorted(result, key=lambda m: m["source"])


def refine(audio, events, links, *, audit=None, original_events=None):
    """Check continuous tones, then compare attacks inside short ornaments."""
    if isinstance(audio, (str, Path)):
        audio = pick_attack.read_audio(audio)
    continuous = _continuous(
        audio, events, links, audit=audit, original_events=original_events
    )
    return music_ornament.refine(
        audio, events, continuous, audit=audit, original_events=original_events
    )

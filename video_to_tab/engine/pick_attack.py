"""Distinguish a fresh pick attack from legato between existing guitar notes."""

from pathlib import Path
import subprocess

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..techniques import previous_notes
from .articulation import SAMPLE_RATE, _exchange, _hz, _neighborhood

_HOP = round(0.002 * SAMPLE_RATE)
_RADIUS = 24 * _HOP
_OFFSET = 25 * _HOP
_HANN = np.hanning(1024)
_BINS = np.fft.rfftfreq(len(_HANN), 1 / SAMPLE_RATE)


def continuity(audio, start, lowest_hz=None):
    """Return the full level range and largest rise from an earlier low, in dB.

    Picking tends to briefly damp the vibrating string before re-exciting it.
    Use 8 ms windows at 2 ms hops, widening to at least one and a half cycles
    for low notes so the period itself does not look like a fresh attack.
    """
    center = round(start * SAMPLE_RATE)
    if center < _RADIUS or center + _RADIUS > len(audio):
        return None, None
    signal = audio[center - _RADIUS : center + _RADIUS]
    width = 4 * _HOP
    if lowest_hz:
        width = max(width, round(1.5 * SAMPLE_RATE / lowest_hz))
    frames = sliding_window_view(signal, width)[::_HOP]
    amplitude = np.linalg.norm(frames * np.hanning(width), axis=1)
    levels = 20 * np.log10(np.maximum(1e-9, amplitude))
    return float(np.ptp(levels)), float(np.max(levels - np.minimum.accumulate(levels)))


def _dominance(audio, center, pitch):
    """Fraction of power near the expected harmonic series at one endpoint."""
    half = len(_HANN) // 2
    frame = audio[center - half : center + half]
    power = abs(np.fft.rfft(frame * _HANN)) ** 2
    hz = _hz(pitch)
    nearest = np.maximum(1, np.rint(_BINS / hz)) * hz
    use = abs(_BINS - nearest) < np.minimum(0.35 * hz, 30 + 0.012 * nearest)
    return float(power[use].sum() / max(1e-12, power.sum()))


def read_audio(path):
    """Use the same time origin, mono mix and sample rate as articulation."""
    return np.frombuffer(
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-vn",
                "-af",
                "aresample=async=1:first_pts=0",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "pipe:1",
            ]
        ),
        dtype="<f4",
    )


def _decision(audio, a, b, nearby):
    center = round(b["start"] * SAMPLE_RATE)
    span, rebound = continuity(audio, b["start"], _hz(min(a["pitch"], b["pitch"])))
    dominance = min(
        _dominance(audio, center - _OFFSET, a["pitch"]),
        _dominance(audio, center + _OFFSET, b["pitch"]),
    )
    evidence = dict(
        span_db=round(span, 2),
        rebound_db=round(rebound, 2),
        dominance=round(dominance, 3),
    )
    # A pull-off can lose considerable level. Weight a subsequent rise more
    # heavily than a fall. Abstain when another voice could explain the jump.
    if span + 2 * rebound > 15:
        return ("pick" if dominance >= 0.5 else "uncertain"), evidence
    if dominance < 0.75:
        return "uncertain", evidence
    exchange = _exchange(audio, a, b, nearby)
    evidence.update(exchange)
    # A strong voice on each side must also show harmonic replacement.
    # Close pitches can mask one side of the exchange in the long FFT.
    if (
        exchange["gain"] <= 2
        and min(exchange["drop"], exchange["rise"]) >= -1
        and max(exchange["drop"], exchange["rise"]) >= 6
        and exchange["attack"] <= -20
    ):
        return "legato", evidence
    return "uncertain", evidence


def refine(audio, events, links, *, audit=None, original_events=None):
    """Return refined flat-index slurs, preserving notes and slide links.

    Accept a file path or mono audio at 22,050 Hz. Pass the pre-insertion
    events in original_events to leave all links involving added notes alone.
    """
    notes = [n for event in events for n in event["notes"]]
    if len(notes) < 2:
        return list(links)
    if isinstance(audio, (str, Path)):
        audio = read_audio(audio)
    local = _neighborhood(sorted(notes, key=lambda n: n["start"]))
    original = None
    if original_events is not None:
        original = {
            (n["start"], n["pitch"])
            for event in original_events
            for n in event["notes"]
        }
    by_pair = {(link["source"], link["target"]): link for link in links}
    margin = _OFFSET + len(_HANN) // 2
    for target, source in previous_notes(notes).items():
        a, b = notes[source], notes[target]
        old = by_pair.get((source, target))
        if old and old["kind"] == "slide":
            continue
        if original is not None and any(
            (n["start"], n["pitch"]) not in original for n in (a, b)
        ):
            continue
        change = b["pitch"] - a["pitch"]
        start = b["start"]
        if not (
            0.065 <= start - a["start"] <= 0.55
            and 1 <= abs(change) <= 5
            and start - a["end"] <= 0.045
            and margin <= round(start * SAMPLE_RATE) <= len(audio) - margin
        ):
            continue
        decision, evidence = _decision(audio, a, b, local(start, start))
        if decision == "legato" and not old:
            by_pair[source, target] = dict(
                source=source,
                target=target,
                kind="hammer_on" if change > 0 else "pull_off",
                confidence=0.82,
            )
        elif decision == "pick" and old:
            del by_pair[source, target]
        if audit is not None:
            audit.append(
                dict(
                    source=source,
                    target=target,
                    decision=decision,
                    previous=bool(old),
                    marked=(source, target) in by_pair,
                    **evidence,
                )
            )
    return sorted(by_pair.values(), key=lambda link: link["source"])

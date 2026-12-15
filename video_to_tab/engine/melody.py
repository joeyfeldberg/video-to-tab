"""Listen for uninterrupted movement on one string through accompaniment."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..techniques import previous_notes
from . import music_legato, release
from .articulation import SAMPLE_RATE as RATE, _hz, _neighborhood

_MS = round(RATE / 1000)
_RADIUS = 78 * _MS
_WIN = np.hanning(54 * _MS)
_LONG = np.hanning(2 * _RADIUS)
_FFT = 8192
_TIME = np.arange(2 * _RADIUS)
_BINS = np.fft.rfftfreq(_FFT, 1 / RATE)
_SPLICES = _RADIUS + np.arange(-20, 21) * _MS
_ATTACK = np.hanning(8 * _MS)
_HIGH = np.fft.rfftfreq(len(_ATTACK), 1 / RATE) >= 4000


def _peaks(x, window):
    """Refine FFT peak frequencies and refer phase to the first sample."""
    spectrum = np.fft.rfft(x * window, _FFT) * (2 / window.sum())
    level = abs(spectrum)
    bins = (
        np.flatnonzero(
            (level[1:-1] > level[2:])
            & (level[1:-1] > level[:-2])
            & (level[1:-1] > 0.02 * level.max())
            & (_BINS[1:-1] < 3500)
        )
        + 1
    )
    left, top, right = level[bins - 1], level[bins], level[bins + 1]
    shift = 0.5 * (right - left) / (2 * top - left - right)
    hz = (bins + shift) * RATE / _FFT
    gain = spectrum[bins] * np.exp(-1j * np.pi * shift * (len(window) - 1) / _FFT)
    return hz, gain


def _distance(hz, root):
    return abs(hz - np.maximum(1, np.rint(hz / root)) * root)


def _subtract_held(x, roots):
    """Subtract only accompaniment tones with consistent phase across the change."""
    hz, _ = _peaks(x, _LONG)
    use = np.zeros(len(hz), bool)
    for root in roots:
        use |= _distance(hz, root) < np.maximum(6, 0.015 * hz)
    basis = np.exp(2j * np.pi / RATE * hz[use, None] * _TIME)
    z = x * basis.conj()
    early = z[:, : len(_WIN)].mean(axis=1)
    late = z[:, -len(_WIN) :].mean(axis=1)
    same = abs(late - early) < 0.7 * (abs(early) + abs(late))
    return x - (2 * z[same].mean(axis=1)[:, None] * basis[same]).real.sum(axis=0)


def _trace(x, root, others, side):
    """Predict the complex amplitudes of the melody at possible handoffs."""
    start = 0 if side < 0 else len(x) - len(_WIN)
    section = slice(start, start + len(_WIN))
    hz, gain = _peaks(x[section], _WIN)
    other = np.zeros(len(hz), bool)
    for f in others:
        other |= _distance(hz, f) < np.maximum(RATE / len(_WIN), 0.018 * hz)
    lead = ~other & (_distance(hz, root) < np.maximum(6, 0.025 * hz))
    if lead.sum() < 2 or np.linalg.norm(gain[lead]) < 1e-6:
        return None
    # Newly attacked accompaniment can mask the transition. Subtract its
    # predicted components on this side only and exclude them from voting.
    use = other | lead
    hz, gain, lead, other = hz[use], gain[use], lead[use], other[use]
    gain *= np.exp(-2j * np.pi / RATE * hz * start)
    basis = np.exp(2j * np.pi / RATE * hz[:, None] * _TIME)
    rest = x - (gain[other, None] * basis[other]).real.sum(axis=0)
    basis, hz, gain = basis[lead], hz[lead], gain[lead]
    error = rest[section] - (gain[:, None] * basis[:, section]).real.sum(axis=0)
    fit = np.linalg.norm(error) / np.linalg.norm(x[section])

    # Average a short demodulated signal separately for each partial. Allow
    # 1 ms for fret contact. A mute or phase reset spoils the prediction.
    prefix = np.cumsum(rest * basis.conj(), axis=1)
    observed = (
        2
        * side
        * (prefix[:, _SPLICES + side * 17 * _MS] - prefix[:, _SPLICES + side * _MS])
        / (16 * _MS)
    )
    ratio = observed / gain[:, None]
    weight = abs(gain) ** 1.5
    match = np.average(ratio.real, weights=weight, axis=0)
    cost = np.average(np.minimum(2, abs(ratio - 1)), weights=weight, axis=0)

    # Require multiple audible components that actually change sides.
    opposite = x[-len(_WIN) :] if side < 0 else x[: len(_WIN)]
    alt = abs(np.fft.rfft(opposite * _WIN, _FFT)) * (2 / _WIN.sum())
    level = alt[np.rint(hz * _FFT / RATE).astype(int)]
    change = 20 * np.log10(abs(gain) / np.maximum(level, 1e-10))
    if ((change >= 6) & (abs(gain) > 0.1 * abs(gain).max())).sum() < 2:
        return None
    return cost, match, np.linalg.norm(gain), fit, np.median(change)


def _check(x, a, b, others):
    t = b["start"]
    held = [n for n in others if n["start"] < t - 0.07 and n["end"] > t + 0.07]
    if held:
        x = _subtract_held(x, [_hz(n["pitch"]) for n in held])
        others = [n for n in others if n not in held]
    before = [_hz(n["pitch"]) for n in others if n["start"] < t - 0.025]
    after = [_hz(n["pitch"]) for n in others if n["end"] > t + 0.025]
    left = _trace(x, _hz(a["pitch"]), before, -1)
    if left is None:
        return None
    right = _trace(x, _hz(b["pitch"]), after, 1)
    if right is None:
        return None
    cost = np.maximum(left[0], right[0])
    i = cost.argmin()
    return dict(
        cost=cost[i],
        old=left[1][i],
        new=right[1][i],
        offset=(_SPLICES[i] - _RADIUS) // _MS,
        gain=20 * np.log10(right[2] / left[2]),
        fit=max(left[3], right[3]),
        drop=left[4],
        rise=right[4],
    )


def _noise(audio, t):
    """Compare fresh treble around the attack to the surrounding body level."""
    c = round(t * RATE)
    frames = sliding_window_view(audio[c - 48 * _MS : c + 48 * _MS], len(_ATTACK))[
        ::_MS
    ]
    spectrum = abs(np.fft.rfft(frames * _ATTACK, axis=1))
    # Exclude high harmonics already ringing and measure just the new energy.
    prior = np.median(spectrum[:16, _HIGH], axis=0)
    flux = np.maximum(0, spectrum[20:-20, _HIGH] - prior)
    peak = np.linalg.norm(flux, axis=1).max()
    body = np.median(np.linalg.norm(spectrum[:, ~_HIGH], axis=1))
    return 20 * np.log10(max(peak, 1e-10) / max(body, 1e-10))


def refine(audio, events, links, *, original_events=None, audit=None):
    """Add slurs only at unoccupied adjacent changes with another voice present."""
    notes = [n for e in events for n in e["notes"]]
    result = list(links)
    occupied = {m["target"] for m in links}
    original = None
    if original_events is not None:
        original = {
            (n["start"], n["pitch"]) for e in original_events for n in e["notes"]
        }
    local = _neighborhood(sorted(notes, key=lambda n: n["start"]))
    for j, i in previous_notes(notes).items():
        a, b = notes[i], notes[j]
        t = b["start"]
        center = round(t * RATE)
        step = b["pitch"] - a["pitch"]
        if not (
            j not in occupied
            and 1 <= abs(step) <= 4
            and a["fret"] is not None
            and b["fret"] is not None
            and step == b["fret"] - a["fret"]
            and t - a["start"] >= 0.075
            and b["end"] - t >= 0.075
            and abs(a["end"] - t) <= 0.045
            and _RADIUS <= center <= len(audio) - _RADIUS
        ):
            continue
        if original is not None and any(
            (n["start"], n["pitch"]) not in original for n in (a, b)
        ):
            continue
        near = local(t - 1.2, t + 1.2)
        others = [
            n
            for n in near
            if n["string"] not in (None, b["string"])
            and n["start"] <= t + 0.025
            and n["end"] >= t + 0.045
        ]
        if not others or music_legato._oscillating(near, b["string"], t):
            continue
        evidence = _check(audio[center - _RADIUS : center + _RADIUS], a, b, others)
        if evidence is None:
            continue
        good = (
            evidence["cost"] <= 0.35
            and min(evidence["old"], evidence["new"]) >= 0.7
            and min(evidence["drop"], evidence["rise"]) >= 8
            and -12 <= evidence["gain"] <= 2
            and evidence["fit"] <= 0.55
            and not release._glide(audio, a, b)
        )
        if good:
            # A loud attack might come from either string. Leave these
            # ambiguous cases unmarked, preserving all earlier decisions.
            db = _noise(audio, t)
            evidence["noise_db"] = round(float(db), 2)
            if db > -20:
                good = False
        if audit is not None:
            audit.append(
                dict(
                    source=i,
                    target=j,
                    marked=bool(good),
                    **{k: round(float(v), 3) for k, v in evidence.items()},
                )
            )
        if good:
            result.append(
                dict(
                    source=i,
                    target=j,
                    kind="hammer_on" if step > 0 else "pull_off",
                    confidence=0.8,
                )
            )
    return sorted(result, key=lambda m: m["source"])

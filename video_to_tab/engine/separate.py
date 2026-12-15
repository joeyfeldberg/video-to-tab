"""Check if a chord arrival continues a melody on the same string.

Estimate the accompaniment in a local copy of the signal. All ordinary
Fast decisions, including the check for displaced earlier links, use the
unaltered audio. This pass requires fixed attack indices throughout.
"""

import numpy as np

from ..edits import add_position_candidates
from ..techniques import previous_notes, valid_link
from . import (
    articulation,
    gesture_fingering,
    melody,
    music_legato,
    release,
    repick_context,
    treble,
)
from .acoustic import playable
from .articulation import _can_move, _hz, _neighborhood, SAMPLE_RATE as RATE
from .fingerings import shapes

_MS = round(RATE / 1000)
_LEFT = 90 * _MS


def _links(audio, events, tuning, frets):
    """Replay ordinary Fast, restoring flat indices after the chronological scan."""
    flat = [n for e in events for n in e["notes"]]
    order = sorted(range(len(flat)), key=lambda i: flat[i]["start"])
    notes = [flat[i] for i in order]
    prev = previous_notes(flat)
    raw = articulation._pairs(audio, notes, tuning, frets, False, [])
    links = [dict(m, source=order[m["source"]], target=order[m["target"]]) for m in raw]
    links = [m for m in links if valid_link(flat, m, prev)]
    for model in (repick_context, music_legato, treble):
        links = model.refine(audio, events, links, original_events=events)
    return {
        (m["source"], m["target"], m["kind"])
        for m in links
        if valid_link(flat, m, prev)
    }


def _repeated(near, a, b):
    """Find reversals even when the arranger put the pitches on separate strings."""
    pitches = {a["pitch"], b["pitch"]}
    line = [
        n for n in near(a["start"] - 1.2, b["start"] + 1.2) if n["pitch"] in pitches
    ]
    # A chain of tightly connected returns is ambiguous. In particular,
    # repeated picking can consistently favour just one direction.
    edges = [
        (x, y)
        for x, y in zip(line, line[1:])
        if x["pitch"] != y["pitch"] and abs(y["start"] - x["end"]) <= 0.065
    ]
    return len(edges) >= 3 and any(
        y["start"] == a["start"] or x["start"] == b["start"] for x, y in edges
    )


def _continuation(audio, b, others, stretch):
    """Fit only the tuning offset. The string stiffness comes from the source."""
    start = round((b["start"] + 0.012) * RATE)
    x = audio[start : min(start + round(0.19 * RATE), round((b["end"] - 0.003) * RATE))]
    if len(x) < 0.07 * RATE:
        return (0, 0, 0)
    fundamental = _hz(b["pitch"])
    series = fundamental * np.arange(1, min(28, int(6000 / fundamental)))
    predicted = series * np.sqrt(1 + stretch * np.log(2) / 600 * (series / 3000) ** 2)
    keep = np.ones(len(predicted), bool)
    for n in others:
        keep &= melody._distance(predicted, _hz(n["pitch"])) > np.maximum(
            25, 0.017 * predicted
        )
    target = predicted[keep]
    size = 16384
    s = abs(np.fft.rfft(x * np.hanning(len(x)), size))
    peaks = (
        np.flatnonzero(
            (s[1:-1] > s[2:]) & (s[1:-1] > s[:-2]) & (s[1:-1] > 0.001 * s.max())
        )
        + 1
    )
    left, top, right = s[peaks - 1], s[peaks], s[peaks + 1]
    hz = (peaks + 0.5 * (right - left) / (2 * top - left - right)) * RATE / size
    if not len(hz) or not len(target):
        return (0, 0, 0)
    freq = hz[np.argmin(abs(hz[:, None] - target), axis=0)]
    valid = abs(freq - target) < 0.03 * target
    freq, target = freq[valid], target[valid]
    if not len(freq):
        return (0, 0, 0)
    # Robustly estimate the common tuning from agreeing partials. A peak
    # from the other voice must not pull a median halfway between voices.
    residual = abs(freq[:, None] / target[:, None] * target - freq)
    tolerance = max(2.5, 0.32 * RATE / len(x))
    support = np.maximum(0, 1 - (residual / tolerance) ** 2).sum(axis=1)
    close = residual[support.argmax()] < tolerance
    return (int(close.sum()), len(freq), float(np.ptp(freq[close])))


def _protected(n, string, near):
    # Leave possible adjacent links intact on the old string.
    return n["string"] != string and any(
        p["string"] == n["string"]
        and p["pitch"] != n["pitch"]
        and min(abs(p["end"] - n["start"]), abs(p["start"] - n["end"])) <= 0.045
        for p in near
    )


def _remove(x, a, b, others):
    """Hann overlap-add with a pitch-conditioned mask on each 52 ms frame."""
    width = 52 * _MS
    hop = width // 4
    window = np.hanning(width)
    size = 4096
    bins = np.fft.rfftfreq(size, 1 / RATE)
    lead = np.minimum(
        melody._distance(bins, _hz(a["pitch"])), melody._distance(bins, _hz(b["pitch"]))
    )
    donor = np.minimum.reduce([melody._distance(bins, _hz(n["pitch"])) for n in others])
    # Give the accompaniment most of a bin only if it is close to
    # its harmonic series and farther from both melody pitches.
    affinity = np.exp(-0.5 * (donor / np.maximum(29, 0.011 * bins)) ** 2)
    mask = affinity * np.clip(0.5 + (lead - donor) / 35, 0, 1)
    buf = np.pad(x, width)
    estimate = np.zeros_like(buf, dtype=float)
    energy = np.zeros_like(estimate)
    for start in range(0, len(buf) - width + 1, hop):
        sl = slice(start, start + width)
        z = np.fft.rfft(buf[sl] * window, size)
        # Locally resolve slight detuning within each harmonic band.
        # Follow locally prominent peaks, avoiding a broad notch across
        # low-level transients or the tails of adjacent melody partials.
        peaks = (
            np.flatnonzero(
                (abs(z[1:-1]) > abs(z[:-2]))
                & (abs(z[1:-1]) > abs(z[2:]))
                & (abs(z[1:-1]) > 0.002 * abs(z).max())
            )
            + 1
        )
        chosen = peaks[mask[peaks] > 0.5]
        energy[sl] += window**2
        if not len(chosen):
            continue
        top = bins[chosen]
        indices = np.searchsorted(top, bins)
        distance = np.minimum(
            abs(bins - top[indices - 1]),
            abs(bins - top[indices.clip(max=len(top) - 1)]),
        )
        gain = mask * np.exp(-0.5 * (distance / 40) ** 2)
        estimate[sl] += window * np.fft.irfft(gain * z, size)[:width]
    onset = _LEFT + round(min(n["start"] - b["start"] for n in others) * RATE)
    # Leave the isolated source intact.
    ramp = np.clip((np.arange(len(x)) - onset + 10 * _MS) / (12 * _MS), 0, 1)
    mid = slice(width, -width)
    return x - ramp * estimate[mid] / energy[mid]


def _template(signal, n, side):
    start = _LEFT + (-83 if side < 0 else 25) * _MS
    hz, gain = melody._peaks(signal[start : start + len(melody._WIN)], melody._WIN)
    use = melody._distance(hz, _hz(n["pitch"])) < np.maximum(7, 0.022 * hz)
    if use.sum() < 3:
        return None
    times = np.arange(_LEFT - 31 * _MS, _LEFT + 31 * _MS) - start
    basis = np.exp(2j * np.pi / RATE * hz[use, None] * times)
    return np.real(gain[use] @ basis)


def _exchange(x, a, b):
    """Fit separate stop and start times. Allow a short fret impact."""
    old = _template(x, a, -1)
    new = _template(x, b, 1)
    if old is None or new is None:
        return None
    wave = x[_LEFT - 31 * _MS : _LEFT + 31 * _MS]

    def loss(residual):
        return np.r_[0, np.cumsum(residual**2)][::_MS]

    early, late = loss(wave - old), loss(wave - new)
    both, none = loss(wave - old - new), loss(wave)
    # Row is the last source sample and column the first destination.
    i, j = np.ogrid[6:57, 6:57]
    cost = (
        early[i]
        + np.where(j < i, both[i] - both[j], none[j] - none[i])
        + late[-1]
        - late[j]
    )
    stop, start = np.unravel_index(cost.argmin(), cost.shape)
    energy = min(old @ old, new @ new)
    if energy < 1e-10:
        return None
    return (
        stop - start,
        (np.diag(cost).min() - cost.min()) / energy,
        np.sqrt(cost.min() / (wave @ wave + 1e-12)),
    )


def _inspect(audio, a, b, others):
    start = round(b["start"] * RATE) - _LEFT
    x = audio[start : start + _LEFT + 210 * _MS]
    fit = gesture_fingering._stretch(audio, dict(a, end=min(a["end"], b["start"])))
    if not fit:
        return None
    stretch, error, count, support = fit
    if count < 7 or support < 0.5 or error > 0.10 * stretch or stretch <= 0:
        return None
    x = _remove(x, a, b, others)
    local = dict(b, start=_LEFT / RATE, end=_LEFT / RATE + b["end"] - b["start"])
    # Residual donor peaks are not independent evidence of stiffness.
    # A competing dispersion curve in the destination can disprove
    # a chance match to the original string.
    n, total, span = _continuation(x, local, others, stretch)
    independent = gesture_fingering._stretch(x, local)
    if independent:
        value, sigma, num, fraction = independent
        if (
            num >= 7
            and fraction >= 0.35
            and abs(value - stretch) > max(0.25 * stretch, 3 * sigma)
        ):
            return None
    evidence = _exchange(x, a, b)
    if not evidence:
        return None
    return stretch, n, total, span, *evidence, x


def _assign(audio, a, b, others, tuning, frets):
    data = _inspect(audio, a, b, others)
    if not data:
        return None
    stretch, found, total, span, overlap, saving, fit, x = data
    # A second pick can leave a gap. Ringing across the attack makes
    # the two-wave fit preferable to an instantaneous handoff.
    if abs(overlap) > 4 or saving > 0.045 or fit > 0.68:
        return None
    if found < 6 or span < 2000 or found < 0.35 * total:
        return None
    distances = abs(np.log(stretch / gesture_fingering.PROFILES))
    if any(
        n["fret"] == 0 and distances[:, n["string"] - 1].min() < np.log(2)
        for n in (a, b)
    ):
        return None
    options = []
    for s, base in enumerate(tuning, 1):
        if distances[:, s - 1].min() > np.log(1.5):
            continue
        if not all(1 <= n["pitch"] - base <= frets for n in (a, b)):
            continue
        if any(n["string"] == s for n in others):
            continue
        score = np.exp(-0.5 * (distances[:, s - 1] / 0.20) ** 2).mean()
        options.append((score, s))
    if not options:
        return None
    r = melody._RADIUS
    ev = melody._check(x[_LEFT - r : _LEFT + r], a, b, others)
    if not ev or ev["drop"] < 14 or ev["rise"] < 8 or ev["gain"] > 0 or ev["fit"] > 0.6:
        return None
    # To mark a transition missed by ordinary Fast, require a particularly
    # clean one-wave explanation and low residual attack noise.
    strong = bool(
        abs(overlap) <= 2
        and saving < 0.02
        and fit < 0.56
        and ev["gain"] <= -1
        and ev["cost"] < 0.35
        and melody._noise(x, _LEFT / RATE) <= -20
    )
    return max(options)[1], strong


def refine(audio, events, tuning, frets, *, capo=0):
    """Return revised positions and an audit for ordinary Fast.

    Append extra_links after the usual attack and melody checks. They
    have stronger separation evidence but may be masked in the raw mix.
    """
    stats = dict(
        changed=0,
        shortened=0,
        connected=0,
        measured=0,
        open_changed=0,
        rejected_unplayable=False,
        extra_links=[],
    )
    if capo or tuple(tuning) != (64, 59, 55, 50, 45, 40) or len(events) < 2:
        return events, stats
    result = [dict(e, notes=[dict(n) for n in e["notes"]]) for e in events]
    notes = [n for e in result for n in e["notes"]]
    index = {id(n): i for i, n in enumerate(notes)}
    near = _neighborhood(sorted(notes, key=lambda n: n["start"]))
    proposals = {}
    for left, right in zip(result, result[1:]):
        if len(left["notes"]) != 1 or len(right["notes"]) < 2:
            continue
        a = left["notes"][0]
        targets = [n for n in right["notes"] if 1 <= abs(n["pitch"] - a["pitch"]) <= 4]
        if len(targets) != 1:
            continue
        b = targets[0]
        t = b["start"]
        others = [n for n in right["notes"] if n is not b]
        if not (
            a["string"]
            and b["string"]
            and a["string"] != b["string"]
            and 0.10 <= t - a["start"] <= 0.55
            and b["end"] - t >= 0.09
            and -0.025 <= a["end"] - t <= 0.025
            and 0.1 <= t <= len(audio) / RATE - 0.1
            and all(
                abs(n["start"] - t) <= 0.025 and n["end"] >= t + 0.07 for n in others
            )
        ):
            continue
        context = [p for p in near(a["start"], b["end"]) if p is not a and p is not b]
        if any(p["start"] < a["start"] and p["end"] > a["start"] for p in context):
            continue
        stats["measured"] += 1
        if _repeated(near, a, b):
            continue
        candidate = _assign(audio, a, b, others, tuning, frets)
        if not candidate:
            continue
        string, strong = candidate
        if release._glide(audio, a, b) or any(
            _protected(n, string, context) for n in (a, b)
        ):
            continue
        trial = [
            dict(n, string=string, fret=n["pitch"] - tuning[string - 1]) for n in (a, b)
        ]
        trial[0]["end"] = min(a["end"], t)
        if not _can_move(trial, string, tuning, context):
            continue
        key = (
            index[id(a)],
            index[id(b)],
            "hammer_on" if b["pitch"] > a["pitch"] else "pull_off",
        )
        proposals[key] = (dict(a), dict(b), strong)
        a.update(trial[0])
        b.update(trial[1])
    if not proposals:
        return events, stats
    if not playable(result):
        stats["rejected_unplayable"] = True
        return events, stats
    before = _links(audio, events, tuning, frets)
    after = _links(audio, result, tuning, frets)
    # Roll back unsupported placements as a batch. A second pass on
    # the survivors must still preserve all existing links.
    removed = False
    for key, (a, b, strong) in proposals.copy().items():
        if key not in after and not strong:
            removed = True
            del proposals[key]
            notes[key[0]].update(a)
            notes[key[1]].update(b)
    if not proposals or not playable(result):
        return events, stats
    if removed:
        after = _links(audio, result, tuning, frets)
    if not before <= after or not (after - before) <= proposals.keys():
        return events, stats
    if any(key not in after and not data[2] for key, data in proposals.items()):
        return events, stats
    prev = previous_notes(notes)
    if any(
        not valid_link(notes, dict(source=i, target=j, kind=kind), prev)
        for i, j, kind in proposals
    ):
        return events, stats
    occupied = {target for _, target, _ in after}
    if any(key not in after and key[1] in occupied for key in proposals):
        return events, stats
    for (i, j, kind), (a, b, _) in proposals.items():
        if (i, j, kind) not in after:
            stats["extra_links"].append(
                dict(source=i, target=j, kind=kind, confidence=0.8)
            )
        stats["connected"] += 1
        stats["shortened"] += int(a["end"] > b["start"])
        stats["open_changed"] += int(a["fret"] == 0 or b["fret"] == 0)
        stats["changed"] += int(a["string"] != notes[i]["string"]) + int(
            b["string"] != notes[j]["string"]
        )
    if any("position_candidates" in n for n in notes):
        add_position_candidates(
            result, [shapes(e["notes"], tuning, frets) for e in result]
        )
    return result, stats

"""Experimental local articulation inference on arranged guitar events.

Use a long window to compare harmonic series either side of an onset. Use a
second, short window to check for intermediate pitch motion. Confidence is a
ranking heuristic, not a calibrated probability. No reference data is used.
"""

from bisect import bisect_right, insort
from collections import defaultdict
from copy import deepcopy
from itertools import accumulate
from pathlib import Path
import subprocess

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..edits import add_position_candidates
from ..legato import (
    near_known_onset,
    HOP_SAMPLES,
    HOP_SECONDS as HOP,
    SAMPLE_RATE,
    candidate_transition,
    partial_bins,
)
from .fingerings import grip_is_playable, shapes

FFT = 4096
PARTIALS = np.arange(1, 9)


def _hz(pitch):
    return 440 * 2 ** ((pitch - 69) / 12)


def _db(x):
    return 20 * np.log10(np.maximum(x, 1e-5))


def _spectrum(audio, start, stop, width=1412):
    """Bound FFT storage to the support of one candidate, at a 5 ms hop."""
    lo = start * HOP_SAMPLES - width // 2
    hi = (stop - 1) * HOP_SAMPLES + width // 2
    x = np.pad(audio[max(lo, 0) : hi], (max(0, -lo), max(0, hi - len(audio))))
    windows = sliding_window_view(x, width)[::HOP_SAMPLES]
    return abs(np.fft.rfft(windows * np.hanning(width), n=FFT)) / (width / 4)


def _bins(pitch):
    return np.rint(_hz(pitch) * PARTIALS * FFT / SAMPLE_RATE).astype(int)


def _exchange(audio, a, b, nearby):
    """Measure a disappearing source, emerging target and local attack noise."""
    frame = round(b["start"] / HOP)
    spec = _spectrum(audio, frame - 13, frame + 14)
    pre, post = np.median(spec[:8], axis=0), np.median(spec[-8:], axis=0)
    bins = np.array([_bins(n["pitch"]) for n in (a, b)])
    clean = bins < FFT // 2
    # Discard partials shared with other voices that actually ring here.
    for n in nearby:
        if (
            n is a
            or n is b
            or n["end"] < b["start"] - 0.06
            or n["start"] > b["start"] + 0.06
        ):
            continue
        other = _hz(n["pitch"]) * FFT / SAMPLE_RATE
        clean &= abs(bins - np.maximum(1, np.rint(bins / other)) * other) > 3
    # A bass octave can overlap every partial of a treble note. In that
    # case estimate the exchange from all partials, keeping a higher bar
    # for inserting an extra onset than for linking existing endpoints.
    contaminated = clean.sum(axis=1) < 3
    clean[contaminated] = bins[contaminated] < FFT // 2
    bins = np.minimum(bins, FFT // 2 - 1)
    old, new = (
        np.maximum.reduce([s[bins + i] for i in (-1, 0, 1)]) for s in (pre, post)
    )
    change = _db(new) - _db(old)
    drop, rise = [
        float(np.median(v[m])) if m.sum() >= 2 else 0.0
        for v, m in zip((-change[0], change[1]), clean)
    ]
    # Attack noise is weak evidence. A picking hand may strike another voice.
    noise = int(4000 * FFT / SAMPLE_RATE)
    flux = np.linalg.norm(np.maximum(0, spec[8:19, noise:] - pre[noise:]), axis=1).max()
    source = np.linalg.norm(old[0, clean[0]])
    target = np.linalg.norm(new[1, clean[1]])
    return dict(
        shared=bool(contaminated.any()),
        octave=round(float(change[1, 1]), 2),
        drop=round(drop, 2),
        rise=round(rise, 2),
        gain=round(float(_db(target) - _db(source)), 2),
        attack=round(float(_db(flux) - _db(target)), 2),
        level=round(float(_db(target) - _db(post.max())), 2),
    )


def _slur(e, gap, interval):
    if gap > 0.235 or e["drop"] < 3 or e["gain"] > 4 or e["level"] < -28:
        return 0.0
    if e["rise"] < 3 and (e["gain"] > -5 or e["octave"] < 4):
        return 0.0
    if e["shared"] and e["gain"] > -4 and e["rise"] < 12:
        return 0.0
    if e["gain"] > 0.5 and e["attack"] > -15:
        return 0.0
    # Rapid replacement with no fresh energy is characteristic of left-hand
    # articulation. Penalize longer delays, big stretches and noisy attacks.
    return round(
        min(
            0.98,
            0.49
            + 0.012 * min(14, e["drop"])
            + 0.01 * min(14, max(e["rise"], e["octave"] * 0.7))
            + (0.09 if e["gain"] < 0 else 0)
            + (0.10 if gap < 0.16 else 0)
            - max(0, gap - 0.20) * 2
            - max(0, interval - 2) * 0.06
            - (0.08 if e["attack"] > -3 else 0),
        ),
        3,
    )


def _travel(audio, source, target, frame):
    """Require independently moving peaks on the same partials throughout."""
    spec = _spectrum(audio, frame - 16, frame + 17, 706)
    lower, upper = sorted((source, target))
    hits = np.zeros(len(spec), dtype=int)
    for h in range(2, 9):
        lo, hi = [
            round(_hz(p) * h * FFT / SAMPLE_RATE) for p in (lower - 0.35, upper + 0.35)
        ]
        if hi >= FFT // 2 or hi - lo < 12:
            continue
        peaks = np.argmax(spec[:, lo : hi + 1], axis=1) + lo
        level = spec[np.arange(len(spec)), peaks]
        pitch = 69 + 12 * np.log2(peaks * SAMPLE_RATE / FFT / 440 / h)
        if (
            abs(np.median(pitch[:6]) - source) > 0.35
            or abs(np.median(pitch[-6:]) - target) > 0.35
        ):
            continue
        strong = level > 0.018 * spec.max(axis=1)
        if strong[:6].sum() < 3 or strong[-6:].sum() < 3:
            continue
        hits += strong & (pitch > lower + 0.55) & (pitch < upper - 0.55)
    return bool(np.convolve(hits >= 2, np.ones(4), mode="valid").max() >= 3)


def _slide_candidate(audio, note, first, last, frets):
    """Search inside a sustain without using any known destination."""
    if first > last or not note["fret"]:
        return None
    spec = _spectrum(audio, first - 16, last + 17)
    indexes = np.arange(16, len(spec) - 16, 2)
    pre, post = spec[indexes - 11], spec[indexes + 11]
    original = note["pitch"]

    def series(p):
        bins = _bins(p)
        bins = bins[bins < FFT // 2]
        return pre[:, bins], post[:, bins]

    before, after = series(original)
    drop = np.median(_db(before) - _db(after), axis=1)
    best = None
    for change in (-5, -4, -3, -2, 2, 3, 4, 5):
        if not 1 <= note["fret"] + change <= frets:
            continue
        p = original + change
        prior, dest = series(p)
        rise = _db(dest) - _db(prior)
        audible = dest > 0.03 * post.max(axis=1)[:, None]
        passed = (
            (drop > 6)
            & ((audible & (rise > 8)).sum(axis=1) >= 3)
            & (audible[:, :2].sum(axis=1) > 0)
        )
        for k in np.flatnonzero(passed):
            score = float(drop[k] + np.median(rise[k]))
            frame = int(first + indexes[k] - 16)
            if (best is None or score > best[0]) and _travel(audio, original, p, frame):
                best = score, frame * HOP, p
    return best


def _common(notes, tuning, frets, nearby):
    """Prefer an existing, low-position grip. Never steal a ringing string."""
    options = []
    for s, open_pitch in enumerate(tuning, 1):
        fs = [n["pitch"] - open_pitch for n in notes]
        if min(fs) < 0 or max(fs) > frets:
            continue
        if any(
            m["string"] == s
            and m not in notes
            and m["start"] < notes[-1]["end"]
            and m["end"] > notes[0]["start"]
            for m in nearby
        ):
            continue
        moves = sum(n["string"] != s for n in notes)
        if moves == 0:
            return s
        options.append((max(fs) + moves, moves, s))
    return min(options)[-1] if options else None


def _can_move(chain, string, tuning, nearby):
    others = [m for m in nearby if m not in chain]
    for i, n in enumerate(chain):
        fret = n["pitch"] - tuning[string - 1]
        end = min(n["end"], chain[i + 1]["start"]) if i + 1 < len(chain) else n["end"]
        times = [
            n["start"],
            *(m["start"] for m in others if n["start"] < m["start"] < end),
        ]
        for time in times:
            grip = [
                (m["string"], m["fret"])
                for m in others
                if m["start"] <= time < m["end"]
            ]
            if not grip_is_playable([*grip, (string, fret)]):
                return False
    return True


def _neighborhood(notes):
    # Prefix maximum ends include long ringing bass notes. Edits can only
    # shorten existing notes, so the original index remains conservative.
    starts = [n["start"] for n in notes]
    ends = list(accumulate((n["end"] for n in notes), max))

    def local(start, end):
        return notes[
            bisect_right(ends, start - 0.06) : bisect_right(starts, end + 0.06)
        ]

    return local


def _pairs(audio, notes, tuning, frets, edit, audit):
    links, pairs = [], {}
    local = _neighborhood(notes)
    for i, a in enumerate(notes):
        if a["start"] > len(audio) / SAMPLE_RATE:
            break
        for j in range(i + 1, len(notes)):
            b = notes[j]
            gap = b["start"] - a["start"]
            if gap > 0.4 or b["start"] > len(audio) / SAMPLE_RATE:
                break
            change = b["pitch"] - a["pitch"]
            if (
                gap < 0.065
                or not 1 <= abs(change) <= 5
                or a["end"] < b["start"] - 0.045
            ):
                continue
            if any(m["string"] in (a["string"], b["string"]) for m in notes[i + 1 : j]):
                continue
            nearby = local(a["start"], b["end"])
            string = _common([a, b], tuning, frets, nearby)
            if not string:
                continue
            e = _exchange(audio, a, b, nearby)
            kind = "hammer_on" if change > 0 else "pull_off"
            score = _slur(e, gap, abs(change))
            if (
                abs(change) >= 2
                and min(a["pitch"], b["pitch"]) > tuning[string - 1]
                and e["drop"] >= 5
                and e["rise"] >= 6
                and _travel(audio, a["pitch"], b["pitch"], round(b["start"] / HOP))
            ):
                kind, score = "slide", 0.94
            audit.append(
                dict(
                    source=i, target=j, kind=kind, string=string, confidence=score, **e
                )
            )
            if score >= 0.69:
                pairs[i, j] = dict(kind=kind, source=i, target=j, confidence=score)
    if edit:
        # Re-finger only a corroborated rapid return figure. Preserve isolated
        # ambiguous placements and never move a bass note out of the way.
        for i, j in pairs:
            for k in range(j + 1, len(notes)):
                if notes[k]["start"] - notes[i]["start"] > 0.38:
                    break
                if (j, k) not in pairs or notes[k]["pitch"] != notes[i]["pitch"]:
                    continue
                chain = [notes[i], notes[j], notes[k]]
                if len({n["string"] for n in chain}) == 1:
                    continue
                nearby = local(chain[0]["start"], chain[-1]["end"])
                string = _common(chain, tuning, frets, nearby)
                passed = bool(string and _can_move(chain, string, tuning, nearby))
                audit.append(dict(chain=[i, j, k], string=string, accepted=passed))
                if passed:
                    for n in chain:
                        n.update(string=string, fret=n["pitch"] - tuning[string - 1])
                    for a, b in zip(chain, chain[1:]):
                        a["end"] = min(a["end"], b["start"])
    for (i, j), link in pairs.items():
        if link["kind"] == "slide" and min(notes[i]["fret"], notes[j]["fret"]) == 0:
            continue
        if notes[i]["string"] == notes[j]["string"] and not any(
            n["string"] == notes[i]["string"] for n in notes[i + 1 : j]
        ):
            links.append(link)
    return links


def _recover(audio, notes, tuning, frets, audit):
    """Search quiet gaps only, keeping the original source position."""
    starts = [n["start"] for n in notes]
    duration = min(len(audio) / SAMPLE_RATE, max(n["end"] for n in notes))
    onsets = defaultdict(list)
    for n in notes:
        onsets[n["pitch"]].append(n["start"])
    added = []
    local = _neighborhood(notes)
    for i, n in enumerate(notes):
        if n["fret"] == 0:
            continue
        next_index = bisect_right(starts, n["start"] + 0.037)
        limit = min(
            starts[next_index] if next_index < len(notes) else duration,
            n["end"] + 0.14,
            duration,
        )
        first = int(np.ceil(max(0.10, n["start"] + 0.075) / HOP))
        last = int(
            min(duration - 0.11, limit - 0.068, n["start"] + 0.55, n["end"] + 0.045)
            / HOP
        )
        if first > last:
            continue
        slide = _slide_candidate(audio, n, first, last, frets)
        release = None
        if n["fret"] <= 4 and partial_bins(n["pitch"])[-1] < 4095:
            release = candidate_transition(
                audio, first, last, n["pitch"], [n["pitch"] - n["fret"]], onsets
            )
        for kind, candidate in (("slide", slide), ("pull_off", release)):
            if not candidate:
                continue
            _, time, pitch = candidate
            b = dict(
                pitch=pitch,
                start=time,
                end=min(limit, time + 0.35),
                string=n["string"],
                fret=n["fret"] + pitch - n["pitch"],
                velocity=max(1, round(n.get("velocity", 80) * 0.70)),
                strength=round(n.get("strength", 1.0) * 0.65, 3),
            )
            nearby = local(n["start"], b["end"])
            e = _exchange(audio, n, b, nearby)
            # With little unshared energy, a brief apparent octave rise
            # can just be a bass partial. Require an independently detected
            # repeat of the fretted note around this possible release.
            repeated = any(
                m is not n
                and m["string"] == n["string"]
                and m["pitch"] == n["pitch"]
                and abs(m["start"] - n["start"]) < 0.4
                for m in local(n["start"] - 0.4, n["start"] + 0.4)
            )
            supported = (
                e["gain"] < 3
                if kind == "slide"
                else time - n["start"] < 0.24
                and e["gain"] < -3
                and (not e["shared"] or repeated)
            )
            accept = (
                supported
                and b["end"] - time >= 0.09
                and (not added or added[-1][1]["end"] <= n["start"])
                and not any(
                    m["string"] == n["string"]
                    and m is not n
                    and n["start"] <= m["start"] < b["end"]
                    for m in nearby
                )
                and e["level"] > -24
                and e["drop"] >= 2.5
                and not near_known_onset(onsets[pitch], time)
                and _can_move([n, b], n["string"], tuning, nearby)
            )
            audit.append(
                dict(
                    source=i,
                    proposed=b.copy(),
                    kind=kind,
                    accepted=accept,
                    repeated=repeated,
                    **e,
                )
            )
            if not accept:
                continue
            n["end"] = min(n["end"], time)
            added.append((n, b, kind))
            insort(onsets[pitch], time)
            break
    return added


def analyze(
    video: Path,
    events: list[dict],
    tuning: list[int],
    frets: int,
    *,
    edit_notes=False,
    audit=None,
    accept_additions=None,
) -> tuple[list[dict], list[dict]]:
    """Return copied arranged events and links indexed into their flattened order.

    Tuning is high to low including capo. Frets is the playable count above
    capo. Set edit_notes for experimental note additions and placement changes.
    An optional accept_additions callback returns a bool per (source, target,
    kind) tuple after the audio pass. Vetoes cannot promote other candidates.
    """
    result = deepcopy(events)
    notes = sorted(
        (n for event in result for n in event["notes"]), key=lambda n: n["start"]
    )
    if not notes:
        return result, []
    if audit is None:
        audit = []
    audio = np.frombuffer(
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(video),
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
    if not len(audio):
        return result, []
    links = _pairs(audio, notes, tuning, frets, edit_notes, audit)
    if edit_notes:
        # Snapshot after return-chain edits, before recovery shortens sources.
        if accept_additions is not None:
            ends = {id(n): n["end"] for n in notes}
        added = _recover(audio, notes, tuning, frets, audit)
        if accept_additions is not None and added:
            retained = []
            for item, keep in zip(added, accept_additions(added), strict=True):
                if keep:
                    retained.append(item)
                else:
                    source = item[0]
                    source["end"] = ends[id(source)]
            added = retained
        result.extend({"time": b["start"], "notes": [b]} for _, b, _ in added)
        result.sort(key=lambda event: event["time"])
        changed = result if any("position_candidates" in n for n in notes) else []
        if changed:
            add_position_candidates(
                changed, [shapes(e["notes"], tuning, frets) for e in changed]
            )
    else:
        added = []
    flat = [n for event in result for n in event["notes"]]
    index = {id(n): i for i, n in enumerate(flat)}
    split = {id(n) for n, _, _ in added}
    links = [
        {
            **link,
            "source": index[id(notes[link["source"]])],
            "target": index[id(notes[link["target"]])],
        }
        for link in links
        if id(notes[link["source"]]) not in split
    ]
    links.extend(
        dict(kind=kind, source=index[id(n)], target=index[id(b)], confidence=0.90)
        for n, b, kind in added
    )
    return result, sorted(links, key=lambda link: link["source"])

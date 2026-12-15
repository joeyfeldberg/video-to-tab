"""Local visual corroboration for proposed acoustic insertions.

For a conventional front view with the neck pointing right, register the
fretting hand to the guitar strings and look for coherent fingertip motion.
A missing view is an abstention. The image can only veto an audio insertion.
"""

from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter1d
from scipy.signal import fftconvolve

from ..vision_models import palm_model_verified, resolve_palm_model
from .geometry_review import Palms


# Rectified coordinates in units of 1/64 of the palm width.
PALM = 64
WIDTH = 960
HEIGHT = 540
FPS = 25
BEFORE = 6
AFTER = 4


def _frames(video, time):
    """Read one bounded window on the same timeline as ffmpeg audio."""
    before = min(BEFORE, int(time * FPS))
    count = before + AFTER + 1
    start = time - (before + 0.5) / FPS
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            str(max(0, start)),
            "-i",
            str(video),
            "-an",
            "-vf",
            f"fps={FPS},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2",
            "-frames:v",
            str(count),
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        timeout=30,
        stderr=subprocess.DEVNULL,
    )
    frames = np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    return frames, before


def _hand(detector, frames, anchor):
    """Require repeat detections to the right of the other hand."""
    sampled = frames[anchor - 2 : anchor + 3 : 2]
    detections = [detector.find(frame) for frame in sampled]
    left = []
    for det in detections:
        for (x, _), _, p in det:
            if x < WIDTH * 0.4 and p >= 0.5:
                left.append(x)
                break
    if len(left) < 2:
        return None
    limit = max(WIDTH * 0.4, np.median(left) + WIDTH * 0.22)

    def cluster():
        candidates = [
            (i, pt, size, score)
            for i, det in enumerate(detections)
            for pt, size, score in det
            if pt[0] > limit and 32 <= size <= WIDTH * 0.24 and score >= 0.48
        ]
        for _, center, radius, _ in sorted(candidates, key=lambda r: -r[3]):
            close = [
                r for r in candidates if np.linalg.norm(r[1] - center) < 0.6 * radius
            ]
            if len({r[0] for r in close}) >= 2:
                return (
                    np.median([r[1] for r in close], axis=0),
                    float(np.median([r[2] for r in close])),
                )
        return None

    if result := cluster():
        return result
    # A dark, foreshortened hand may only be visible in a closer view.
    for i, frame in enumerate(sampled):
        for x in (WIDTH // 4, WIDTH // 2):
            tile = frame[HEIGHT - WIDTH // 2 :, x : x + WIDTH // 2]
            lo, hi = np.percentile(tile[::4, ::4], [1, 99])
            if hi - lo < 30:
                continue
            bright = np.clip((tile.astype(np.float32) - lo) * (255 / (hi - lo)), 0, 255)
            for point, size, p in detector.find(bright.astype(np.uint8)):
                detections[i].append((point + (x, HEIGHT - WIDTH // 2), size, p))
    return cluster()


def _sample(image, center, scale, angle, x, y):
    """Map a grid in guitar coordinates back to the image."""
    c, s = np.cos(angle) * scale, np.sin(angle) * scale
    xy = (center[1] + y * c + x * s, center[0] + x * c - y * s)
    return map_coordinates(image, xy, order=1, mode="nearest", output=np.float32)


def _neck(image, center, size):
    """Find parallel bright string ridges on the body side of the hand."""
    # For each slope sum contrast perpendicular to the strings. A single
    # strong edge is insufficient. Require regularly spaced line support.
    x, y = np.meshgrid(np.arange(-160, -64, 2), np.arange(-140, 20))
    angles = np.deg2rad(np.arange(-60, 26, 1))
    patches = _sample(image, center, size / PALM, angles[:, None, None], x, y)
    lines = patches[:, 2:-2] - 0.5 * (patches[:, 4:] + patches[:, :-4])
    response = np.clip(lines, -25, 45).mean(axis=2)
    support = maximum_filter1d(response, 3, axis=1)
    offsets = np.arange(-94, -12)
    spacings = np.arange(5, 17)
    rows = np.rint(
        offsets[:, None, None] + (np.arange(6) - 2.5) * spacings[:, None]
    ).astype(int)
    valid = rows[:, :, -1] <= 14
    scores = support[:, np.minimum(rows + 138, support.shape[1] - 1)]
    scores = np.sort(scores, axis=-1)
    merit = (
        0.8 * scores[..., -4:].mean(axis=-1) + 0.2 * scores[..., :2].mean(axis=-1)
    ) * valid
    a, j, k = np.unravel_index(merit.argmax(), merit.shape)
    if scores[a, j, k, -4] < 4 or merit[a, j, k] < 8:
        return None
    return angles[a], int(offsets[j]), int(spacings[k]), float(merit[a, j, k])


def _match(reference, region):
    """Estimate displacement by zero-mean normalized cross-correlation."""
    h, w = reference.shape
    template = reference - reference.mean()
    norm = np.sqrt((template**2).sum())
    if norm < 6 * np.sqrt(reference.size):
        return None

    def sums(a):
        integral = np.pad(
            a.cumsum(axis=0, dtype=float).cumsum(axis=1), ((1, 0), (1, 0))
        )
        return (
            integral[h:, w:]
            - integral[:-h, w:]
            - integral[h:, :-w]
            + integral[:-h, :-w]
        )

    energy = sums(region**2) - sums(region) ** 2 / reference.size
    ncc = fftconvolve(region, template[::-1, ::-1], mode="valid") / (
        norm * np.sqrt(np.maximum(energy, reference.size * 9))
    )
    y0, x0 = np.array(ncc.shape) // 2
    y, x = np.unravel_index(ncc.argmax(), ncc.shape)
    return int(x - x0), int(y - y0), float(ncc[y, x]), float(ncc[y0, x0])


def _align(before, after, spacing):
    """Track exposed strings and frets for camera compensation."""
    h = 3 * spacing + 3
    ref = before[80 - h : 80 + h, 24:113]
    match = _match(ref, after[80 - h - 12 : 80 + h + 12, 12:125])
    if not match:
        return None
    dx, dy, quality, _ = match
    if max(abs(dx), abs(dy)) >= 12 or quality < 0.74:
        return None
    return dx, dy, quality


def _flow(before, after, shift, spacing, proposal):
    """Collect adjacent patches moving together near the played strings."""
    slide = proposal["kind"] == "slide"
    target = proposal["proposed"]
    delta = target["fret"] - proposal["source_fret"]
    dx, dy, _ = shift
    # Positive x is toward the nut, positive y toward the palm.
    ry, rx = (16, 64) if slide else (25, 16)
    radius = 13 if slide else 9
    target_y = 80 + round((3.5 - target["string"]) * spacing)
    votes = []
    for x in range(126, 235, 12):
        if x - radius - rx + dx < 0 or x + radius + rx + dx > after.shape[1]:
            continue
        for y in range(target_y - 10, target_y + 32, 10):
            if y - radius - ry + dy < 0 or y + radius + ry + dy > after.shape[0]:
                continue
            ref = before[y - radius : y + radius, x - radius : x + radius]
            search = after[
                y + dy - radius - ry : y + dy + radius + ry,
                x + dx - radius - rx : x + dx + radius + rx,
            ]
            match = _match(ref, search)
            if not match:
                continue
            u, v, score, original = match
            if score < 0.78 or score - original < 0.12 or abs(u) >= rx or abs(v) >= ry:
                continue
            if slide:
                if (
                    u * delta >= 0
                    or abs(u) < max(13, abs(delta) * 6)
                    or abs(u) < 2 * abs(v)
                ):
                    continue
            elif v < 5 or v < abs(u) * 0.8:
                continue
            votes.append([x, y, u, v, round(score, 3)])
    best = []
    for x, y, u, v, _ in votes:
        group = [
            vote
            for vote in votes
            if abs(vote[0] - x) <= (48 if slide else 18)
            and abs(vote[1] - y) <= 21
            and abs(vote[2] - u) <= (8 if slide else 4)
            and abs(vote[3] - v) <= 5
        ]
        if len(group) > len(best):
            best = group
    return best


def _inspect(detector, frames, anchor, proposal):
    def abstain(status, **extra):
        return dict(visible=False, accepted=False, status=status, **extra)

    if anchor < 2 or len(frames) < anchor + 3:
        return abstain("short_window")
    small = frames[:, ::10, ::10].astype(np.float32)
    if np.abs(np.diff(small, axis=0)).mean(axis=(1, 2, 3)).max() > 24:
        return abstain("cut")
    hand = _hand(detector, frames, anchor)
    if hand is None:
        return abstain("unconfirmed_hands")
    center, size = hand
    evidence = dict(palm=[*center.round(1).tolist(), round(size, 1)])
    gray = frames[..., 1]
    neck = _neck(gray[anchor], center, size)
    if not neck:
        return abstain("no_string_geometry", **evidence)
    angle, offset, spacing, strength = neck
    evidence.update(
        angle=round(float(np.rad2deg(angle))),
        offset=offset,
        spacing=spacing,
        ridges=round(strength, 2),
    )
    x, y = np.meshgrid(np.arange(-176, 164), np.arange(-80, 120) + offset)
    views = [_sample(im, center, size / PALM, angle, x, y) for im in gray]
    slide = proposal["kind"] == "slide"
    windows = []
    for i in range(len(views) - 2):
        lag = (i + 1 - anchor) / FPS
        # A slide may already be underway well before the landing pitch.
        if not (-0.2 if slide else -0.08) <= lag <= 0.08:
            continue
        a, b = views[i], views[i + 2]
        shift = _align(a, b, spacing)
        if shift is None:
            continue
        group = _flow(a, b, shift, spacing, proposal)
        windows.append(
            dict(lag=lag, camera=[*shift[:2], round(shift[2], 3)], votes=group)
        )
    if len(windows) < 2 or not any(abs(w["lag"]) <= 0.04 for w in windows):
        return abstain("unstable_neck", **evidence)
    best = max(windows, key=lambda w: len(w["votes"]))
    supported = len(best["votes"]) >= (6 if slide else 3)
    return dict(
        visible=True,
        accepted=supported,
        status="supported" if supported else "weak_motion",
        **evidence,
        windows=windows,
    )


def assess(
    video: Path, proposals: list[dict], *, model: Path | None = None
) -> list[dict]:
    """Score accepted audio audit rows, each with source_fret, in input order.

    The proposed note's start is in seconds from the start of video. An
    unreadable clip or unavailable local model never authorizes an addition.
    """
    if not proposals:
        return []
    try:
        path = resolve_palm_model() if model is None else model
        if path is None or (model is not None and not palm_model_verified(path)):
            raise ValueError("Unverified palm model")
        detector = Palms(path)
    except (ValueError, OSError):
        return [
            dict(visible=False, accepted=False, status="missing_model")
            for _ in proposals
        ]
    results = []
    for row in proposals:
        if not row["accepted"] or row["kind"] not in ("slide", "pull_off"):
            results.append(dict(visible=False, accepted=False, status="ineligible"))
            continue
        try:
            frames, anchor = _frames(video, row["proposed"]["start"])
        except (OSError, subprocess.SubprocessError, ValueError):
            results.append(dict(visible=False, accepted=False, status="decode_failed"))
            continue
        results.append(_inspect(detector, frames, anchor, row))
    return results

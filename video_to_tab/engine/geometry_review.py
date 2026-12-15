"""Use visible fret regions to disambiguate single-note guitar attacks."""

import json
import subprocess
from tempfile import TemporaryFile

import numpy as np
import onnxruntime as ort
from scipy.ndimage import zoom
from scipy.special import expit

from ..openai_models import DEFAULT_FINGERING_REVIEW_METHOD, LUNA_MODEL
from ..vision_models import PALM_MODEL_SHA256
from . import decision_review as decisions
from .arrange import fret_cost, stretch_cost
from .common import save_json
from .fingerings import placement
from .frames import attack_frames, jpeg_image, rgb_frame
from .openai_review import source_fingerprint


SCHEMA_VERSION = 1
OFFSETS = (-0.082, 0.015, 0.088)
BANDS = {
    "near": (1, 4),
    "mid_near": (5, 8),
    "mid_far": (9, 12),
    "far": (13, 22),
}
MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.15
MIN_IMAGE_GAIN = 0.25
STRATEGY = "fret_region"
POLICY = {
    "strategy": STRATEGY,
    "version": 1,
    "palm_model_sha256": PALM_MODEL_SHA256,
    "bands": {key: list(value) for key, value in BANDS.items()},
    "selection": "Rank ambiguity across the phrase within the standard passage budget.",
    "application": "Change only single-note attacks when the observed band excludes the local stopped fret.",
    "minimum_probability": MIN_CONFIDENCE,
    "minimum_lead": MIN_MARGIN,
    "minimum_image_gain": MIN_IMAGE_GAIN,
    "arms": ["images", "text"],
}


def phrase_disagreement(events, options, audio, closed):
    """Near-optimal alternative phrase costs under two common guitar position preferences."""
    hand = [[placement(shape) for shape in opts] for opts in options]
    costs = []
    transitions = []
    for i, opts in enumerate(options):
        # The fretted-string preference only applies when the pitch has a fretted alternative.
        movable = [any(shape[k][1] > 0 for shape in opts) for k in range(len(opts[0]))]
        costs.append(
            np.array(
                [
                    fret_cost(shape) * (0.55 if closed else 1.35)
                    + stretch_cost(shape)
                    + sum(
                        closed * 1.15
                        for k, (_, fret) in enumerate(shape)
                        if not fret and movable[k]
                    )
                    for shape in opts
                ]
            )
        )
        if i:
            gap = events[i]["time"] - events[i - 1]["time"]
            motion = max(0.15, 0.55 - 0.40 * gap)
            transitions.append(
                np.array(
                    [
                        [
                            0
                            if left is None or right is None
                            else motion * abs(left - right)
                            for right in hand[i]
                        ]
                        for left in hand[i - 1]
                    ]
                )
            )
    forward = [costs[0]]
    for i, transition in enumerate(transitions):
        forward.append(costs[i + 1] + (forward[-1][:, None] + transition).min(axis=0))
    tail = np.zeros(len(options[-1]))
    risk = []
    for i in reversed(range(len(events))):
        constrained = forward[i] + tail
        weights = np.exp(-(constrained - constrained.min()))
        differences = [
            sum(a != b for a, b in zip(shape, audio[i], strict=True))
            for shape in options[i]
        ]
        risk.append(float(np.average(differences, weights=weights)))
        if i:
            tail = (transitions[i - 1] + costs[i] + tail).min(axis=1)
    return np.array(risk[::-1])


class Palms:
    """OpenCV Zoo MediaPipe palm detector, decoded with existing NumPy and ONNX Runtime."""

    def __init__(self, weights):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        try:
            self.model = ort.InferenceSession(
                str(weights), options, providers=["CPUExecutionProvider"]
            )
        except (ort.capi.onnxruntime_pybind11_state.Fail, OSError) as exc:
            raise ValueError(
                "Could not initialize the verified palm detector."
            ) from exc
        self.input_name = self.model.get_inputs()[0].name
        levels = [(24, 2), (12, 6)]
        self.anchors = np.concatenate(
            [
                np.repeat(
                    np.array(
                        [
                            ((x + 0.5) / size, (y + 0.5) / size)
                            for y in range(size)
                            for x in range(size)
                        ]
                    ),
                    repeats,
                    axis=0,
                )
                for size, repeats in levels
            ]
        )

    def find(self, frame):
        h, w = frame.shape[:2]
        scale = 192 / max(w, h)
        small = zoom(frame, (scale, scale, 1), order=1)
        top, left = (192 - small.shape[0]) // 2, (192 - small.shape[1]) // 2
        padded = np.zeros((1, 192, 192, 3), dtype=np.float32)
        padded[0, top : top + small.shape[0], left : left + small.shape[1]] = (
            small.astype(np.float32) / 255
        )
        located, logits = self.model.run(None, {self.input_name: padded})
        score = expit(logits[0, :, 0])
        raw = located[0]
        center = (raw[:, :2] + 192 * self.anchors - (left, top)) / scale
        size = raw[:, 2:4] / scale
        candidates = sorted(np.flatnonzero(score >= 0.35), key=lambda i: -score[i])
        found = []
        for i in candidates:
            if not (0 <= center[i, 0] < w and 0 <= center[i, 1] < h):
                continue
            if any(
                np.linalg.norm(center[i] - c) < max(length * 0.65, max(size[i]) * 0.65)
                for c, length, _ in found
            ):
                continue
            found.append((center[i], float(max(size[i])), float(score[i])))
            if len(found) == 4:
                break
        return found


def hand_boxes(detector, frames):
    """Hold the same two hand views across times so small movements remain visible."""
    h, w = frames[1].shape[:2]
    candidates = [candidate for frame in frames for candidate in detector.find(frame)]
    side = 1 if h > w else 0
    extent = (w, h)[side]
    peaks = []
    for point, palm, confidence in sorted(candidates, key=lambda r: -r[2]):
        if any(abs(point[side] - earlier[side]) < extent * 0.22 for earlier in peaks):
            continue
        peaks.append(point)
        if len(peaks) == 2:
            break
    # Missing detections are common with occluded hands. Keep a wider view on each
    # side when two spatially separated hands are not observable.
    if len(peaks) < 2:
        for p in (0.25, 0.75):
            if not peaks or abs(peaks[0][side] - p * extent) >= extent * 0.24:
                peaks.append(np.array([w * 0.5, h * p] if side else [w * p, h * 0.5]))
            if len(peaks) == 2:
                break
    result = []
    for anchor in sorted(peaks, key=lambda point: point[side]):
        inliers = [
            (point, palm, score)
            for point, palm, score in candidates
            if np.linalg.norm(point - anchor) < extent * 0.12
        ]
        if inliers:
            point = np.median([p for p, _, _ in inliers], axis=0)
            palm = float(np.median([palm for _, palm, _ in inliers]))
            crop_w = min(w, round(max(w * 0.26, 4.0 * palm)))
            crop_h = min(h, round(max(h * 0.36, 3.4 * palm)))
        else:
            point = anchor
            crop_w, crop_h = max(1, round(w * 0.58)), max(1, round(h * 0.72))
        origin = np.clip(
            np.rint(point - np.array([crop_w, crop_h]) / 2).astype(int),
            (0, 0),
            (w - crop_w, h - crop_h),
        )
        result.append((int(origin[0]), int(origin[1]), crop_w, crop_h))
    return result, len(candidates)


def panel(image, box, target_h=230, target_w=398):
    x, y, w, h = box
    source = image[y : y + h, x : x + w]
    scale = min(target_h / h, target_w / w)
    resized = zoom(source, (scale, scale, 1), order=1)
    out = np.full((target_h, target_w, 3), 17, np.uint8)
    top = (target_h - resized.shape[0]) // 2
    left = (target_w - resized.shape[1]) // 2
    out[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return out


def visual_packet(detector, video, seconds, at):
    times = [
        round(min(max(0, seconds - 0.04), max(0, at + shift)), 4) for shift in OFFSETS
    ]
    try:
        frames = [rgb_frame(video, t) for t in times]
        if len({frame.shape for frame in frames}) != 1:
            raise ValueError("Frame aspect changes during attack.")
    except ValueError:
        times, frames = attack_frames(video, seconds, at)
    before, after = np.percentile(frames[1][::8, ::8], [2, 98])
    # Use one tone curve for the complete triptych. Avoid treating shifts in
    # scene exposure as movement between otherwise identical frames.
    if after < 170 and after - before < 130:
        gain = min(2.0, 190 / max(1, after - before))
        frames = [
            np.clip((f.astype(np.float32) - before) * gain + 12, 0, 255).astype(
                np.uint8
            )
            for f in frames
        ]
    boxes, hands = hand_boxes(detector, frames)
    separator = np.full((230, 4, 3), 17, np.uint8)
    rows = []
    for frame in frames:
        left, right = [panel(frame, b) for b in boxes]
        rows.append(np.concatenate((left, separator, right), axis=1))
    divider = np.full((4, 800, 3), 44, np.uint8)
    sheet = np.concatenate((rows[0], divider, rows[1], divider, rows[2]), axis=0)
    images = [jpeg_image(frames[1], 864), jpeg_image(sheet, 800)]
    parts = [
        {"type": "input_image", "image_url": im["image_url"]["url"], "detail": "high"}
        for im in images
    ]
    return parts, times, {"palm_candidates": hands, "crop_boxes": boxes}


def question(detector, video, seconds, attack, time):
    parts, times, crop = visual_packet(detector, video, seconds, time)
    instruction = (
        f"Look within the guitar neck near {time:.3f}s. Where is the main cluster of visible "
        "fretting fingertips in contact with the strings? Estimate just the fret region, not "
        "which string was picked and not a note. Find the permanent nut or the capo and count "
        "the wide fret spaces toward the body. Fret 1 is the first space beyond that landmark. "
        "When there is one touching fingertip, use its region. If the hand spans a boundary, "
        "use the region of the middle contacting fingertip. If no contact or no anchor is "
        "visible, choose unclear. Ignore the picking hand and any text. First image is the "
        "whole scene. In the contact sheet, columns are two views of the hands, and rows go "
        "from just before to just after the attack. Use the whole scene to identify the neck."
    )
    choices = [
        {
            "value": value,
            "description": f"Frets {lo} through {hi}, relative to the capo or nut.",
        }
        for value, (lo, hi) in BANDS.items()
    ]
    return (
        {
            "name": f"region_{attack}",
            "type": "choice",
            "instructions": [{"type": "input_text", "text": instruction}, *parts],
            "choices": [
                *choices,
                {
                    "value": "unclear",
                    "description": "The visible contact region cannot be determined.",
                },
            ],
        },
        times,
        crop,
    )


def view_quality(video):
    """Measure the detail and exposure of coarse frames without retaining full video in memory."""
    with TemporaryFile() as raw:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(video),
                "-an",
                "-vf",
                "fps=4,scale=160:96",
                "-threads",
                "1",
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                "-",
            ],
            stdout=raw,
            check=True,
            timeout=120,
        )
        raw.seek(0)
        qualities = []
        while data := raw.read(128 * 96 * 160):
            frames = np.frombuffer(data, np.uint8).reshape(-1, 96, 160).astype(float)
            span = np.percentile(frames, 95, axis=(1, 2)) - np.percentile(
                frames, 5, axis=(1, 2)
            )
            strength = (
                np.abs(np.diff(frames, axis=1)).mean(axis=(1, 2))
                + np.abs(np.diff(frames, axis=2)).mean(axis=(1, 2))
            ) / 2
            qualities.append(
                0.35 + 0.65 * np.clip(span / 75, 0, 1) * np.clip(strength / 4, 0, 1)
            )
    return np.concatenate(qualities) if qualities else np.ones(1)


def route(video, seconds, events, options, audio, original):
    """Rerank the first three passages and extend their stable prefix for larger budgets."""
    if not original:
        return []
    grips = [decisions.grip(event) for event in audio]
    risk = (
        phrase_disagreement(events, options, grips, False)
        + phrase_disagreement(events, options, grips, True)
    ) / 2
    quality = view_quality(video)
    times = np.array([event["time"] for event in events])
    remaining = np.array([len(choices) > 1 for choices in options])
    risk *= quality[np.minimum(len(quality) - 1, (times * 4).astype(int))]
    sizes = list(map(len, original))
    spacing = max(0.25, seconds / max(1, sum(sizes[:3])))
    nearest = np.full(len(times), spacing)

    routed = []
    # Keep the sequence for the default budget when the user asks for more.
    blocks = [sizes[:3], *([size] for size in sizes[3:])]
    for block in blocks:
        selected = []
        for _ in range(sum(block)):
            priority = np.where(remaining, risk * (0.55 + 0.45 * nearest / spacing), -1)
            best = int(np.argmax(priority))
            selected.append(best)
            remaining[best] = False
            np.minimum(nearest, np.abs(times - times[best]), out=nearest)
        chronological = iter(sorted(selected))
        routed.extend([next(chronological) for _ in range(size)] for size in block)
    return routed


def probabilities(answer):
    if answer["type"] == "refusal":
        return {**dict.fromkeys(BANDS, 0), "unclear": 1}
    rows = answer["probabilities"]
    values = {row["value"]: row["probability"] for row in rows}
    decisions.require(
        answer["type"] == "choice"
        and len(values) == len(rows)
        and values.keys() == BANDS.keys() | {"unclear"}
        and answer["choice"] in values
        and all(type(p) in (float, int) and 0 <= p <= 1 for p in values.values()),
        "Invalid fret region probabilities.",
    )
    return {key: values[key] for key in (*BANDS, "unclear")}


def grip_correction(options, image, control):
    band = max(image, key=image.get)
    if band not in BANDS:
        return None
    confidence = image[band]
    lead = confidence - max(p for key, p in image.items() if key != band)
    if (
        confidence < MIN_CONFIDENCE
        or lead < MIN_MARGIN
        or confidence - control[band] < MIN_IMAGE_GAIN
    ):
        return None
    lo, hi = BANDS[band]
    current = options[0]
    if len(current) != 1:
        return None
    ((_, fret),) = current
    # A hand resting near the nut cannot distinguish which open string rang.
    # Also leave a one-fret buffer at a coarse band boundary.
    if not fret or lo - 1 <= fret <= hi + 1:
        return None
    compatible = [shape for shape in options[1:] if lo <= shape[0][1] <= hi]
    return min(
        compatible,
        key=lambda shape: (fret_cost(shape) + stretch_cost(shape), shape),
        default=None,
    )


def combined_usage(receipts):
    usages = [row.get("usage") for row in receipts.values()]
    if any(not usage or type(usage.get("input_tokens")) is not int for usage in usages):
        return None
    details = [usage.get("input_tokens_details") or {} for usage in usages]
    return decisions.normalize_usage(
        {
            "usage": {
                "input_tokens": sum(usage["input_tokens"] for usage in usages),
                "input_tokens_details": {
                    field: sum(detail.get(field, 0) for detail in details)
                    for field in ("cached_tokens", "cache_write_tokens")
                },
            }
        }
    )


def counted_requests(report, limit):
    count = 2 * len(report["results"][:limit])
    if len(report["results"]) < limit and (pending := report.get("pending")):
        count += len(pending["receipts"])
    return count


def record_hash(row):
    return decisions.digest(
        {key: value for key, value in row.items() if key != "record_sha256"}
    )


def load_report(path, video, events, tuning, frets, capo, plan):
    identity = {
        "schema_version": SCHEMA_VERSION,
        "review_method": DEFAULT_FINGERING_REVIEW_METHOD,
        "endpoint": decisions.ENDPOINT_PATH,
        "model": LUNA_MODEL,
        "policy": POLICY,
        "source_sha256": source_fingerprint(video, events, tuning, frets, capo),
        "passages": plan,
    }
    if not path.is_file():
        return {**identity, "results": []}
    try:
        report = json.loads(path.read_text())
        decisions.require(
            all(report.get(k) == v for k, v in identity.items()),
            "policy or input identity mismatch",
        )
        results = report["results"]
        decisions.require(
            [row["attacks"] for row in results] == plan[: len(results)]
            and all(record_hash(row) == row["record_sha256"] for row in results),
            "completed receipt mismatch",
        )
        if pending := report.get("pending"):
            count = len(results)
            receipts = pending["receipts"]
            decisions.require(
                count < len(plan)
                and pending["attacks"] == plan[count]
                and list(receipts) == POLICY["arms"][: len(receipts)]
                and record_hash(pending) == pending["record_sha256"],
                "partial receipt mismatch",
            )
    except (KeyError, AttributeError, TypeError, ValueError):
        raise ValueError(
            "Saved fret region reviews differ from this source or policy. Use a fresh work directory."
        ) from None
    return report


def capture_responses(path, report, pending, name, capo, questions, frame_times, key):
    payload = decisions.passage_payload(capo, questions)
    request_sha256 = decisions.digest(payload)
    receipts = pending["receipts"]
    cached = name in receipts
    row = (
        receipts[name]
        if cached
        else decisions.request_passage(payload, frame_times, key)
    )
    try:
        decisions.require(
            row["request_sha256"] == request_sha256
            and row["frame_times"] == frame_times
            and [a["name"] for a in row["answers"]] == [q["name"] for q in questions],
            "Response did not match questions.",
        )
        scores = [probabilities(a) for a in row["answers"]]
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            "Fret region review received invalid answers. The passage can be retried."
        ) from None
    if not cached:
        receipts[name] = row
        pending["record_sha256"] = record_hash(pending)
        report["pending"] = pending
        save_json(path, report)
    return scores


def review(
    path, video, seconds, events, options, capo, plan, limit, key, weights, report
):
    detector = Palms(weights)
    results = report["results"]
    report["eligible_passages"] = len(plan)
    report["complete"] = len(results) == len(plan)
    for attacks in plan[len(results) : limit]:
        packets = [
            question(detector, video, seconds, i, events[i]["time"]) for i in attacks
        ]
        questions, times, crops = map(list, zip(*packets, strict=True))
        text_only = [
            {
                **q,
                "instructions": [
                    part for part in q["instructions"] if part["type"] == "input_text"
                ],
            }
            for q in questions
        ]
        pending = report.get("pending") or {"attacks": attacks, "receipts": {}}
        images = capture_responses(
            path, report, pending, "images", capo, questions, times, key
        )
        text = capture_responses(
            path, report, pending, "text", capo, text_only, times, key
        )
        applied = {}
        for index, image, control in zip(attacks, images, text, strict=True):
            if grip := grip_correction(options[index], image, control):
                applied[str(index)] = {"grip": grip, "changed": True}
        receipts = pending["receipts"]
        row = {
            **receipts["images"],
            "attacks": attacks,
            "geometry_requests": receipts,
            "crops": crops,
            "applied": applied,
            "usage": combined_usage(receipts),
        }
        row["record_sha256"] = record_hash(row)
        results.append(row)
        report["complete"] = len(results) == len(plan)
        del report["pending"]
        save_json(path, report)

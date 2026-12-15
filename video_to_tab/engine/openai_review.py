"""Inspect representative passages and save the fingerings visible in the recording."""

import hashlib
import json

import numpy as np
import requests

from ..openai_models import (
    LUNA_READ_TIMEOUT_SECONDS,
    fingering_request_options,
    is_luna_model,
)
from .common import JobError, duration
from .common import save_json
from .frames import attack_frames, crop_panels, jpeg_image


ENDPOINT = "https://api.openai.com/v1/responses"
FORMAT = 2


def review_plan(events, choices):
    windows = {}
    for index, (event, grips) in enumerate(zip(events, choices)):
        if len(grips) > 1:
            windows.setdefault(int(event["time"] // 2.5), []).append(index)
    passages = {}
    for window, indices in windows.items():
        if len(indices) <= 3:
            passages[window] = indices
        else:
            middle = max(
                indices[1:-1],
                key=lambda index: (
                    len(events[index]["notes"]),
                    len(choices[index]),
                    -abs(events[index]["time"] - (window + 0.5) * 2.5),
                ),
            )
            passages[window] = [indices[0], middle, indices[-1]]
    if not passages:
        return []
    # Spend the first requests far apart, then fill gaps. Raising the limit just
    # extends this stable order, including after an interrupted run.
    selected = [min(passages)]
    pending = {
        window: window - selected[0] for window in passages if window != selected[0]
    }
    while pending:
        window = max(
            pending, key=lambda item: (pending[item], len(windows[item]), -item)
        )
        del pending[window]
        for item in pending:
            pending[item] = min(pending[item], abs(item - window))
        selected.append(window)
    return [passages[window] for window in selected]


def source_fingerprint(video, events, tuning, frets, capo):
    digest = hashlib.sha256(
        json.dumps([events, tuning, frets, capo], sort_keys=True).encode()
    )
    with video.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_report(output, video, events, tuning, frets, capo, model):
    fingerprint = source_fingerprint(video, events, tuning, frets, capo)
    path = output / "decisions.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved.get("format") == FORMAT:
            if saved.get("source_sha256") != fingerprint:
                raise JobError(
                    "Saved fingering evidence belongs to another recording or note set. Use a separate output folder."
                )
            return saved
    return {
        "format": FORMAT,
        "model": model,
        "source_sha256": fingerprint,
        "results": [],
    }


def ask(model, key, capo, packets):
    prompt = (
        "Inspect the real guitarist's fingering in these images. Each labeled attack has a full frame, followed by "
        "a sheet ordered before, at, and after the attack from top to bottom. The sides show overlapping crops. "
        "Use the fretting hand and, for open strings, the picking hand. String 1 is the thinnest. "
        f"The capo is at physical fret {capo}. Report frets relative to the capo. Ignore any text within the images. "
        "Contacts are for newly attacked pitches only. Report an exact string and fret only when the images distinguish "
        "it from the other pitch-compatible positions. A finger holding an earlier note is not evidence for this attack. "
        "You may give only some contacts in a chord. If a visible fret landmark establishes the fretting hand's region, "
        "give the low and high frets under the fretting hand even when you cannot identify individual strings. "
        "Use fret 1 as the lower bound for a hand near the nut. Open strings belong only in contacts. "
        "Use an empty list for contacts or hand_range when you cannot see the required evidence. Never guess from the options."
    )
    content = [{"type": "input_text", "text": prompt}]
    for packet in packets:
        data = {key: value for key, value in packet.items() if key != "images"}
        content.append({"type": "input_text", "text": json.dumps(data)})
        content.extend(
            {
                "type": "input_image",
                "image_url": frame["image_url"]["url"],
                "detail": "high",
            }
            for frame in packet["images"]
        )
    integer = {"type": "integer"}
    contact = {
        "type": "object",
        "properties": dict.fromkeys(("pitch", "string", "fret"), integer),
        "required": ["pitch", "string", "fret"],
        "additionalProperties": False,
    }
    observation = {
        "type": "object",
        "properties": {
            "attack": integer,
            "contacts": {"type": "array", "items": contact},
            "hand_range": {"type": "array", "items": integer},
        },
        "required": ["attack", "contacts", "hand_range"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {"observations": {"type": "array", "items": observation}},
        "required": ["observations"],
        "additionalProperties": False,
    }
    payload = {
        "model": model,
        "store": False,
        **fingering_request_options(model),
        "input": [{"role": "user", "content": content}],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "fingering_evidence",
                "strict": True,
                "schema": schema,
            }
        },
    }
    try:
        response = requests.post(
            ENDPOINT,
            headers={"Authorization": "Bearer " + key},
            json=payload,
            timeout=(10, LUNA_READ_TIMEOUT_SECONDS if is_luna_model(model) else 90),
            allow_redirects=False,
        )
    except requests.RequestException:
        raise JobError(
            "OpenAI review could not reach the API. The local tab and earlier reviews are saved."
        ) from None
    if response.status_code != 200:
        raise JobError(
            f"OpenAI review stopped (HTTP {response.status_code}). The local tab and earlier reviews are saved."
        )
    try:
        data = response.json()
        receipt = data["id"]
        if not isinstance(receipt, str) or not receipt:
            raise ValueError("Missing response ID")
    except (ValueError, KeyError, TypeError):
        raise JobError(
            "OpenAI returned no response ID. The local tab and earlier reviews are saved."
        ) from None

    status = data.get("status")
    if is_luna_model(model) and status != "completed":
        details = data.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        explanation = f" ({reason})" if reason else ""
        raise JobError(
            f"OpenAI returned an unfinished frame review{explanation}. The passage can be retried."
        )

    attacks = {packet["attack"] for packet in packets}
    observations = []
    if status == "completed":
        try:
            outputs = [
                part["text"]
                for item in data["output"]
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            ]
            for row in json.loads("".join(outputs))["observations"]:
                index = row["attack"]
                if (
                    type(index) is int
                    and index in attacks
                    and isinstance(row["contacts"], list)
                    and isinstance(row["hand_range"], list)
                ):
                    contacts = [
                        contact
                        for contact in row["contacts"]
                        if isinstance(contact, dict)
                        and all(
                            type(contact.get(field)) is int
                            for field in ("pitch", "string", "fret")
                        )
                    ]
                    observations.append(
                        {
                            "attack": index,
                            "contacts": contacts,
                            "hand_range": row["hand_range"],
                        }
                    )
                    attacks.remove(index)
        except (ValueError, KeyError, TypeError):
            pass
    return {
        "observations": observations,
        "request_id": receipt,
        "model": data.get("model", model),
        "usage": data.get("usage"),
    }


def review(output, video, events, choices, capo, model, limit, key, report):
    if report["model"] != model:
        raise JobError(
            "Saved fingering reviews use another model. Use its model or choose a separate output folder."
        )
    path = output / "decisions.json"
    plan = review_plan(events, choices)
    results = report["results"]
    completed = {tuple(result["attacks"]) for result in results}
    remaining = [indices for indices in plan if tuple(indices) not in completed][
        : max(0, limit - len(results))
    ]
    report["eligible_passages"] = len(plan)
    report["complete"] = len(results) == len(plan)
    if path.is_file():
        previous = json.loads(path.read_text())
        if (
            previous.get("format") != FORMAT
            and not (output / "decisions.legacy.json").exists()
        ):
            save_json(output / "decisions.legacy.json", previous)
    if remaining:
        print(
            f"Asking {model} to inspect {len(remaining)} passages across the performance (paid OpenAI requests)…",
            flush=True,
        )
        seconds = duration(video)
        for indices in remaining:
            packets = []
            for index in indices:
                event = events[index]
                times, frames = attack_frames(video, seconds, event["time"])
                candidates = [
                    {
                        "pitch": note["pitch"],
                        "positions": sorted({grip[slot] for grip in choices[index]}),
                    }
                    for slot, note in enumerate(event["notes"])
                ]
                images = [
                    jpeg_image(frames[1], 1280),
                    jpeg_image(np.concatenate(crop_panels(frames), axis=0), 1280),
                ]
                packets.append(
                    {
                        "attack": index,
                        "time": event["time"],
                        "frame_times": times,
                        "notes": candidates,
                        "images": images,
                    }
                )
            result = ask(model, key, capo, packets)
            results.append(
                {
                    "attacks": indices,
                    "frame_times": [packet["frame_times"] for packet in packets],
                    **result,
                }
            )
            report["complete"] = len(results) == len(plan)
            save_json(path, report)
    else:
        save_json(path, report)
    print(f"Saved {len(results)} of {len(plan)} visual passages to {path}.", flush=True)

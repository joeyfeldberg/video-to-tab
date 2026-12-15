"""Review pitch-equivalent grips with OpenAI Decisions."""

import hashlib
import json
from time import monotonic

import numpy as np
import requests

from ..openai_models import DEFAULT_FINGERING_REVIEW_METHOD, LUNA_MODEL, is_luna_model
from .arrange import arrange, fret_cost, stretch_cost
from .common import duration, save_json
from .frames import attack_frames, crop_panels, jpeg_image
from .openai_review import source_fingerprint


ENDPOINT = "https://api.openai.com/v1/decisions"
ENDPOINT_PATH = "/v1/decisions"
SCHEMA_VERSION = 1
MAX_GRIPS = 8
MIN_PROBABILITY = 0.50
MIN_LEAD = 0.10
POLICY = {
    "shortlist": "Audio grip plus playable grips chosen for position diversity, then lower fret and stretch cost.",
    "option_order": "Stable hash of attack index and grip, without indicating the audio default.",
    "max_grips": MAX_GRIPS,
    "minimum_probability": MIN_PROBABILITY,
    "minimum_lead_including_unclear": MIN_LEAD,
    "application": "Lock audio positions except for accepted reviewed attacks. Use the production ringing logic.",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def grip(event):
    return tuple((note["string"], note["fret"]) for note in event["notes"])


def shortlist(audio, options):
    selected = [audio]
    seen = [{position} for position in audio]
    remaining = set(options) - {audio}
    while remaining and len(selected) < MAX_GRIPS:
        best = min(
            remaining,
            key=lambda candidate: (
                -sum(position not in prior for position, prior in zip(candidate, seen)),
                fret_cost(candidate) + stretch_cost(candidate),
                candidate,
            ),
        )
        selected.append(best)
        remaining.remove(best)
        for position, prior in zip(best, seen):
            prior.add(position)
    return selected


def question(index, event, options, video, seconds):
    times, frames = attack_frames(video, seconds, event["time"])
    images = [
        jpeg_image(frames[1], 1280),
        jpeg_image(np.concatenate(crop_panels(frames), axis=0), 1280),
    ]
    shuffled = sorted(options, key=lambda shape: digest([index, shape]))
    by_value = {"+".join(f"s{s}f{f}" for s, f in shape): shape for shape in shuffled}
    pitches = [note["pitch"] for note in event["notes"]]
    descriptions = [
        {
            "value": value,
            "description": ", ".join(
                f"MIDI {pitch}: string {string}, fret {fret}"
                for pitch, (string, fret) in zip(pitches, shape)
            ),
        }
        for value, shape in by_value.items()
    ]
    descriptions.append(
        {
            "value": "unclear",
            "description": "The entire attack cannot be distinguished from the images, or the played grip is not listed.",
        }
    )
    instructions = [
        {
            "type": "input_text",
            "text": f"Which grip did the player use for the new notes at {event['time']:.3f} seconds? "
            "The first image is the attack frame. The second is a guitar crop sheet ordered before, at, and after from top to bottom.",
        }
    ]
    instructions.extend(
        {
            "type": "input_image",
            "image_url": image["image_url"]["url"],
            "detail": "high",
        }
        for image in images
    )
    return (
        {
            "name": f"attack_{index}",
            "type": "choice",
            "instructions": instructions,
            "choices": descriptions,
        },
        by_value,
        times,
    )


def selected_grip(answer, options):
    if answer["type"] == "refusal":
        return None
    require(answer["type"] == "choice", "Decisions returned an unexpected answer type.")
    choice = answer["choice"]
    rows = answer["probabilities"]
    probabilities = {row["value"]: row["probability"] for row in rows}
    require(
        len(rows) == len(probabilities)
        and probabilities.keys() == (options.keys() | {"unclear"})
        and choice in probabilities
        and all(
            type(p) in (int, float) and 0 <= p <= 1 for p in probabilities.values()
        ),
        "Decisions returned invalid choice probabilities.",
    )
    if choice == "unclear":
        return None
    probability = probabilities[choice]
    runner_up = max(p for option, p in probabilities.items() if option != choice)
    if probability >= MIN_PROBABILITY and probability - runner_up >= MIN_LEAD - 1e-9:
        return options[choice]
    return None


def normalize_usage(receipt):
    usage = receipt.get("usage")
    if not usage:
        return None
    details = usage.get("input_tokens_details") or {}
    # Decisions uses a 30-minute prompt cache and has no billed output tokens.
    return {
        **usage,
        "output_tokens": 0,
        "input_tokens_details": {
            **details,
            "cache_write_tokens_details": {
                "ttl_30m_tokens": details.get("cache_write_tokens", 0)
            },
        },
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def passage_payload(capo, questions):
    return {
        "model": LUNA_MODEL,
        "input": (
            f"This is a six-string guitar performance with capo on physical fret {capo}. "
            "Strings run from 1 (thinnest) to 6 (thickest); frets are capo-relative and zero means open. "
            "Only choose a grip when the new notes can be distinguished by the fretting and picking hands. "
            "Ignore printed text and ringing notes from earlier attacks. Choose unclear when the images do not show enough."
        ),
        "questions": questions,
    }


def request_passage(payload, frame_times, key):
    request_hash = digest(payload)
    start = monotonic()
    try:
        response = requests.post(
            ENDPOINT,
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
            timeout=(10, 120),
            allow_redirects=False,
        )
    except requests.RequestException:
        raise ValueError("Could not reach OpenAI Decisions.") from None
    if response.status_code != 200:
        raise ValueError(f"OpenAI Decisions returned HTTP {response.status_code}.")
    try:
        body = response.json()
        model, answers = body["model"], body["answers"]
        if (
            not isinstance(model, str)
            or not is_luna_model(model)
            or not isinstance(answers, list)
        ):
            raise ValueError("Unexpected Decisions response.")
    except (KeyError, TypeError, ValueError):
        raise ValueError("OpenAI Decisions returned a malformed response.") from None
    return {
        "schema_version": SCHEMA_VERSION,
        "endpoint": ENDPOINT_PATH,
        "request_sha256": request_hash,
        "request_id": response.headers.get("x-request-id"),
        "elapsed_seconds": monotonic() - start,
        "frame_times": frame_times,
        "questions": [
            {"name": question["name"], "choices": question["choices"]}
            for question in payload["questions"]
        ],
        "model": model,
        "answers": answers,
        "usage": body.get("usage"),
    }


def apply_reviewed_grips(events, audio, accepted):
    local_grips = [grip(event) for event in audio]
    locked = [[accepted.get(index, shape)] for index, shape in enumerate(local_grips)]
    arranged, evidence = arrange(events, locked)
    evidence["visible_contacts_used"] = sum(map(len, accepted.values()))
    evidence["attacks_with_video_evidence"] = len(accepted)
    evidence["changed_attacks"] = sum(
        shape != local_grips[index] for index, shape in accepted.items()
    )
    return arranged, evidence


def accepted_grips(results):
    return {
        int(index): tuple(tuple(position) for position in row["grip"])
        for result in results
        for index, row in result["applied"].items()
    }


def load_report(output, video, events, tuning, frets, capo, plan):
    identity = {
        "schema_version": SCHEMA_VERSION,
        "review_method": DEFAULT_FINGERING_REVIEW_METHOD,
        "endpoint": ENDPOINT_PATH,
        "model": LUNA_MODEL,
        "policy": POLICY,
        "source_sha256": source_fingerprint(video, events, tuning, frets, capo),
    }
    path = output / "decisions.json"
    if not path.is_file():
        return {**identity, "results": []}
    try:
        report = json.loads(path.read_text())
        require(
            all(report.get(key) == value for key, value in identity.items()),
            "identity mismatch",
        )
        results = report["results"]
        require(
            plan[: len(results)] == [row["attacks"] for row in results],
            "passage mismatch",
        )
        for row in results:
            checksum = row["record_sha256"]
            require(
                checksum
                == digest(
                    {key: value for key, value in row.items() if key != "record_sha256"}
                ),
                "record mismatch",
            )
    except (KeyError, AttributeError, TypeError, ValueError):
        raise ValueError(
            "Saved Decisions reviews differ from this source or review policy. Use a fresh work directory."
        ) from None
    return report


def review(output, video, events, choices, audio, capo, plan, limit, key, report):
    path = output / "decisions.json"
    results = report["results"]
    remaining = plan[len(results) : limit]
    seconds = duration(video)
    local_grips = [grip(event) for event in audio]
    report["eligible_passages"] = len(plan)
    report["complete"] = len(results) == len(plan)
    for indices in remaining:
        packets = [
            question(
                index,
                events[index],
                shortlist(local_grips[index], choices[index]),
                video,
                seconds,
            )
            for index in indices
        ]
        questions, allowed, frame_times = map(list, zip(*packets, strict=True))
        payload = passage_payload(capo, questions)
        receipt = request_passage(payload, frame_times, key)
        answers = receipt["answers"]
        try:
            require(
                [answer["name"] for answer in answers]
                == [q["name"] for q in questions],
                "unexpected questions",
            )
            applied = {}
            for index, answer, options in zip(indices, answers, allowed, strict=True):
                choice = selected_grip(answer, options)
                if choice is not None:
                    applied[str(index)] = {
                        "grip": choice,
                        "changed": choice != local_grips[index],
                    }
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                "OpenAI Decisions returned invalid answers. The passage can be retried."
            ) from None
        row = {
            **receipt,
            "attacks": indices,
            "applied": applied,
            "usage": normalize_usage(receipt),
        }
        row["record_sha256"] = digest(row)
        results.append(row)
        report["complete"] = len(results) == len(plan)
        save_json(path, report)

"""Prepare a guitar video, confirm its setup, and extract tablature."""

import argparse
from contextlib import redirect_stdout
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from .audio_models import AUDIO_DETECTORS, gaps_model_dir, resolve_audio_detector
from .edits import add_position_candidates, validate
from .exports import FILENAMES, write_export
from .media import CONTEXT_FILE, command, stage_video
from .openai_models import (
    DEFAULT_FINGERING_REVIEW_METHOD,
    DEFAULT_OPENAI_MODEL,
    fingering_request_options,
    luna_request_options,
    setup_request_options,
)
from .progress import emit, enabled as progress_enabled
from .vision_models import PALM_MODEL_SHA256, resolve_palm_model


SETUP_ESTIMATION_VERSION = 5
SETUP_SAMPLE_SECONDS = 40


def review_budget(value):
    if value == "all":
        return value
    try:
        amount = int(value)
    except ValueError:
        amount = -1
    if amount < 0:
        raise argparse.ArgumentTypeError("use a nonnegative integer or 'all'")
    return amount


def parser():
    cli = argparse.ArgumentParser(prog="video-to-tab", description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser(
        "prepare", help="Stage the source and suggest the tuning and capo."
    )
    prepare.add_argument("source", help="Local video path or public YouTube URL.")
    prepare.add_argument(
        "--start", type=float, default=0, help="Start time in source seconds."
    )
    prepare.add_argument("--end", type=float, help="End time in source seconds.")
    prepare.add_argument(
        "--setup-provider",
        choices=("local", "openai"),
        default="openai",
        help="Check metadata, opening labels and audio locally. OpenAI can also inspect selected frames before confirmation (default).",
    )
    transcribe = sub.add_parser(
        "transcribe", help="Extract notes after confirming the setup."
    )
    export = sub.add_parser(
        "export", help="Export the saved transcription or its edited events."
    )
    transpose = sub.add_parser(
        "transpose",
        help="Transpose the notes to playable positions in the confirmed tuning.",
    )
    for subcommand in (prepare, transcribe, export, transpose):
        subcommand.add_argument(
            "--work-dir",
            type=Path,
            required=True,
            help="Workspace for the staged source and results.",
        )
    transcribe.add_argument(
        "--tuning",
        required=True,
        help="Confirmed low-to-high note names, e.g. E2,A2,D3,G3,B3,E4.",
    )
    transcribe.add_argument(
        "--capo",
        type=int,
        required=True,
        help="Confirmed physical capo fret or 0 for no capo.",
    )
    transcribe.add_argument(
        "--frets", type=int, default=22, help="Highest physical fret."
    )
    transcribe.add_argument("--provider", choices=("openai", "local"), default="openai")
    transcribe.add_argument(
        "--audio-detector",
        choices=AUDIO_DETECTORS,
        default="auto",
        help="Default: use the installed GAPS model, or Basic Pitch when it is absent.",
    )
    transcribe.add_argument(
        "--model",
        help=f"Use an explicit Responses model. Frame review defaults to OpenAI Decisions with {DEFAULT_OPENAI_MODEL}.",
    )
    transcribe.add_argument(
        "--max-reviews",
        type=review_budget,
        default=3,
        help="Maximum review passages, or 'all' for every eligible passage (default: 3).",
    )
    recovery = transcribe.add_mutually_exclusive_group()
    recovery.add_argument(
        "--recover-pull-offs",
        action="store_true",
        help="Enable experimental recovery of unplucked pull-off notes.",
    )
    recovery.add_argument(
        "--technique-motion",
        action="store_true",
        help="Require visible fretting motion for quiet note additions. Implies --technique-edits. Without the local palm model, skips all additions.",
    )
    transcribe.add_argument(
        "--techniques",
        action="store_true",
        help="Locally mark hammer-ons, pull-offs, slides and strums without changing notes.",
    )
    transcribe.add_argument(
        "--technique-model",
        choices=("strings", "joint", "fast"),
        help=(
            "Mark techniques and refine string positions in standard tuning without a capo. "
            "Joint checks for fresh pick attacks and can miss fast slurs. "
            "Fast also checks string changes and compares attacks in repeated runs and short ornaments. "
            "It checks whether the melody continues through a bright pluck on a higher string. "
            "As a chord starts it can move the melody to one string, sometimes choosing the wrong fret. "
            "It can shorten a release by up to 25 ms to join two notes on one string. "
            "It can mark picked returns as slurs. None adds notes on its own."
        ),
    )
    transcribe.add_argument(
        "--technique-edits",
        action="store_true",
        help="Also allow experimental same-string repositioning and recovery of quiet arrivals. Implies --techniques.",
    )
    formats = transcribe.add_mutually_exclusive_group()
    formats.add_argument(
        "--format",
        action="append",
        choices=FILENAMES,
        help="Choose one or more exports. Default is ASCII.",
    )
    formats.add_argument(
        "--no-export",
        action="store_true",
        help="Save editable notes without exporting a tab file.",
    )
    transcribe.add_argument(
        "--case-id",
        default="performance",
        help="Identifier included in the saved result.",
    )
    for subcommand in (export, transpose):
        subcommand.add_argument(
            "--transcription",
            type=Path,
            required=True,
            help="The transcription.json file from an earlier run.",
        )
        subcommand.add_argument(
            "--from-stdin",
            action="store_true",
            help="Read the edited events as JSON from stdin.",
        )
    export.add_argument("--format", required=True, action="append", choices=FILENAMES)
    transpose.add_argument("--semitones", type=int, required=True)
    return cli


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def previous_declared_setup(saved):
    if "declared_setup" in saved:
        return saved["declared_setup"]
    # Older workspaces kept the proposal and evidence, without the description.
    suggestion = saved["suggested_setup"]
    return {
        "tuning_low_to_high": suggestion["tuning_low_to_high"]
        if suggestion["tuning_confidence"] == "declared"
        else None,
        "capo": suggestion["capo"]
        if suggestion["capo_confidence"] == "declared"
        else None,
        "evidence": [
            line.removesuffix(" Confirm whether to use capo fret 0.")
            for line in suggestion["evidence"]
            if saved["source"]["kind"] == "youtube"
            and line.startswith(
                (
                    "Tuning found",
                    "No tuning",
                    "YouTube metadata",
                    "Capo mentions",
                    "No capo was specified",
                )
            )
        ],
    }


def estimate_setup(video, stage, cache, declared, requested_provider, api_key, engine):
    tuning, capo = declared["tuning_low_to_high"], declared["capo"]
    evidence = list(declared["evidence"])
    actual_provider, cacheable = "local", True
    model = engine.default_model if requested_provider == "openai" else None
    local_labels = []
    local_capo = None
    if capo is None:
        from .setup_vision import label_evidence, opening_labels

        emit("capo", "Checking the opening frames for a capo label.")
        local_labels = opening_labels(video)
        local_capo, label_notes = label_evidence(local_labels)
        capo = local_capo
        evidence.extend(label_notes)

    if capo is not None:
        emit("capo", "Using the capo specified by the source.")
    elif requested_provider == "openai":
        if not api_key:
            emit("capo", "Capo frame check skipped because OPENAI_API_KEY is missing.")
            evidence.append(
                "OPENAI_API_KEY is missing. Setup estimation used local evidence."
            )
            cacheable = False
        else:
            from .setup_vision import SetupVisionUnavailable, observe_capo

            emit("capo", "Inspecting selected source frames for capo evidence.")
            try:
                capo, vision_evidence = observe_capo(video, api_key, model)
            except SetupVisionUnavailable as exc:
                emit("capo", "Capo frame check unavailable. Using local evidence.")
                evidence.append(f"OpenAI capo observation is unavailable. {exc}")
                cacheable = False
            else:
                actual_provider = "openai"
                evidence.extend(vision_evidence)
                if capo is not None and any(fret != capo for fret in local_labels):
                    evidence.append("The frame review conflicts with the opening text.")
                    capo = None
    else:
        emit("capo", "Local setup leaves the capo for confirmation.")
    if capo is None:
        capo_confidence = "unknown"
        evidence.append("Capo is unknown. Confirm no capo or enter the fret.")
    else:
        capo_confidence = "declared" if declared["capo"] is not None else "observed"

    if tuning is None:
        emit("tuning", "Reading the opening audio for tuning evidence.")
        from .setup_audio import suggest_tuning

        sample = stage / "setup.wav"
        command(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(video),
                "-t",
                str(SETUP_SAMPLE_SECONDS),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "22050",
                str(sample),
            ],
            "FFmpeg could not read the audio sample for setup estimation.",
        )
        emit("tuning", "Estimating tuning from the opening audio.")
        notes = engine.detect_pitches(sample, 33, 88, cache)
        tuning, audio_evidence = suggest_tuning(sample, notes, capo)
        evidence.extend(audio_evidence)
        tuning_confidence = "tentative" if tuning is not None else "unknown"
    else:
        emit("tuning", "Using the tuning declared by the source.")
        tuning_confidence = "declared"
    if tuning is None:
        evidence.append("Standard tuning is a starting point for confirmation.")

    proposed_tuning = tuning if tuning is not None else engine.standard_tuning
    blind_tuning = (
        tuning if tuning_confidence == "declared" or capo is not None else None
    )
    options = setup_request_options(model) if actual_provider == "openai" else {}
    return {
        "suggested_setup": {
            "tuning_low_to_high": proposed_tuning,
            "note_names_low_to_high": [
                engine.pitch_to_name(pitch) for pitch in proposed_tuning
            ],
            "capo": 0 if capo is None else capo,
            "tuning_confidence": tuning_confidence,
            "capo_confidence": capo_confidence,
            "evidence": evidence,
        },
        "blind_setup": {"tuning_low_to_high": blind_tuning, "capo": capo},
        "setup_estimation": {
            "version": SETUP_ESTIMATION_VERSION,
            "local_capo_label": local_capo,
            "requested_provider": requested_provider,
            "provider": actual_provider,
            "model": model if actual_provider == "openai" else None,
            "reasoning_effort": options.get("reasoning", {}).get("effort"),
            "max_output_tokens": options.get("max_output_tokens"),
        },
    }, cacheable


def setup_cache_path(cache, video, requested_provider, engine):
    stat = video.stat()
    model = engine.default_model if requested_provider == "openai" else None
    identity = [
        SETUP_ESTIMATION_VERSION,
        requested_provider,
        model,
        stat.st_size,
        stat.st_mtime_ns,
    ]
    if model is not None:
        identity.append(setup_request_options(model))
    signature = json.dumps(identity, sort_keys=True)
    name = hashlib.sha256(signature.encode()).hexdigest()[:20]
    return cache / f"setup-{name}.json"


def prepare(args, work, cache, api_key, engine):
    bundle = work / "prepared"
    summary_path = bundle / "prepare.json"
    request = {"source": args.source, "start": args.start, "end": args.end}
    saved = load_json(summary_path) if bundle.exists() else None

    with TemporaryDirectory(dir=work) as directory:
        stage = Path(directory)
        if saved is None:
            video, source, clip, description, audio_context = stage_video(
                args.source, stage, args.start, args.end, engine
            )
            emit(
                "metadata",
                "Checking the source for declared setup details.",
                media={"video": str(video), "source": source, "clip": clip},
            )
            declared = engine.declared_setup(source, description)
        else:
            video = bundle / "performance.mp4"
            if saved["request"] != request or not video.is_file():
                raise ValueError(
                    "Choose a new work directory to prepare another video or excerpt."
                )
            source, clip = saved["source"], saved["clip"]
            audio_context = saved.get("audio_context")
            emit(
                "metadata",
                "Reusing the prepared excerpt and source details.",
                media={"video": str(video), "source": source, "clip": clip},
            )
            declared = previous_declared_setup(saved)

        estimates = setup_cache_path(cache, video, args.setup_provider, engine)
        if estimates.is_file():
            emit("tuning", "Reusing saved tuning and capo evidence.")
            estimate = load_json(estimates)
            # Earlier local estimates have no model request profile.
            estimate["setup_estimation"].setdefault("reasoning_effort", None)
            estimate["setup_estimation"].setdefault("max_output_tokens", None)
        else:
            estimate, cacheable = estimate_setup(
                video, stage, cache, declared, args.setup_provider, api_key, engine
            )
            if cacheable:
                draft = stage / "setup-estimate.json"
                write_json(draft, estimate)
                draft.replace(estimates)
        summary = {
            "schema_version": 1,
            "request": request,
            "source": source,
            "clip": clip,
            "video": str(bundle / "performance.mp4"),
            "declared_setup": declared,
            "confirmation_required": True,
            **({"audio_context": audio_context} if audio_context else {}),
            **estimate,
        }
        emit("prepare-save", "Saving the prepared clip and setup suggestion.")
        if saved is None:
            publication = stage / "prepared"
            publication.mkdir()
            video.replace(publication / video.name)
            if audio_context:
                (stage / CONTEXT_FILE).replace(publication / CONTEXT_FILE)
            write_json(publication / "prepare.json", summary)
            publication.replace(bundle)
        elif summary != saved:
            draft = stage / "prepare.json"
            write_json(draft, summary)
            draft.replace(summary_path)
    return summary


def review_attack(index, events, choices):
    event = events[index]
    grips = choices[index]
    return {
        "time": event["time"],
        "notes": [
            {
                "pitch": note["pitch"],
                "positions": sorted({grip[slot] for grip in grips}),
            }
            for slot, note in enumerate(event["notes"])
        ],
    }


class PassageProgress(list):
    """Follow the existing review loop without changing its plan or checkpoints."""

    def __init__(self, results, plan, limit, events, choices):
        super().__init__(results)
        completed = {tuple(row["attacks"]) for row in results}
        self.remaining = iter(
            indices for indices in plan if tuple(indices) not in completed
        )
        self.limit = limit
        self.eligible = len(plan)
        self.events = events
        self.choices = choices

    def announce(self):
        if len(self) >= self.limit or (indices := next(self.remaining, None)) is None:
            return
        emit(
            "review",
            "Inspecting the fretting hand around this passage.",
            passage={
                "number": len(self) + 1,
                "total": self.limit,
                "eligible": self.eligible,
                "attacks": [
                    review_attack(index, self.events, self.choices) for index in indices
                ],
            },
        )

    def append(self, result):
        super().append(result)
        # A response has arrived. The engine loop checkpoints it before
        # extracting any frames for the next announced passage.
        self.announce()


def review_frames(
    args,
    api_key,
    work,
    video,
    events,
    choices,
    tuning,
    engine,
    recovered_count,
    audio,
    audio_detector="basic-pitch",
    palm_model=None,
):
    warnings = []
    model = args.model or engine.default_model
    emit("review", "Identifying passages with more than one playable fingering.")
    plan = engine.review_plan(events, choices)
    eligible = len(plan)
    limit = eligible if args.max_reviews == "all" else min(eligible, args.max_reviews)
    coverage = {
        "requested_budget": args.max_reviews,
        "eligible_passages": eligible,
        "reviewed_passages": 0,
        "complete": eligible == 0,
    }
    if args.provider != "openai" or args.max_reviews == 0:
        reason = (
            "Local transcription selected."
            if args.provider != "openai"
            else "The frame review budget is zero."
        )
        emit("review", reason, review_summary=reason, review_state="skipped")
        return [], "local", None, warnings, coverage
    if not eligible:
        reason = "No pitch-equivalent passages needed frame review."
        emit("review", reason, review_summary=reason, review_state="skipped")
        warnings.append("No pitch-equivalent passages required OpenAI review.")
        return [], "local", None, warnings, coverage
    if not api_key:
        reason = "OPENAI_API_KEY is missing. Continuing with local inference."
        emit("review", reason, review_summary=reason, review_state="skipped")
        warnings.append(
            "OPENAI_API_KEY is missing. Used local audio and fingering inference."
        )
        return [], "local", None, warnings, coverage

    from .engine import decision_review

    geometry = None
    if palm_model is not None and audio is not None:
        from .engine import geometry_review as geometry
        from .engine.common import duration

        coverage["strategy"] = geometry.STRATEGY
        coverage["http_requests"] = 0
        geometry_options = [
            decision_review.shortlist(decision_review.grip(event), shapes)
            for event, shapes in zip(audio, choices, strict=True)
        ]
        try:
            seconds = duration(video)
            plan = geometry.route(video, seconds, events, geometry_options, audio, plan)
        except (ValueError, subprocess.SubprocessError) as exc:
            reason = (
                f"Could not prepare fret region evidence. Continuing locally. {exc}"
            )
            emit("review", reason, review_summary=reason, review_state="stopped")
            return [], "local", None, [reason], coverage

    cache_parts = [model, *tuning, args.capo, args.frets]
    if audio_detector == "gaps":
        # Reviews refer to specific attack indices. Preserve the historic Basic
        # Pitch path and keep GAPS reviews tied to their exact sequence of notes.
        cache_parts.extend([audio_detector, events])
    if audio is not None:
        cache_parts.extend(
            [
                decision_review.ENDPOINT_PATH,
                geometry.SCHEMA_VERSION if geometry else decision_review.SCHEMA_VERSION,
                geometry.POLICY if geometry else decision_review.POLICY,
            ]
        )
        coverage.setdefault("strategy", "grip")
    elif options := luna_request_options(model):
        cache_parts.append(options)
    if audio is None:
        coverage["strategy"] = "responses"
    if recovered_count and audio_detector != "gaps":
        # Existing audio-only runs keep their cache path. A new event set must
        # have its own review because the stored observations use attack indexes.
        cache_parts.append(events)
    cache_key = hashlib.sha256(
        json.dumps(cache_parts, sort_keys=True).encode()
    ).hexdigest()
    review_dir = work / "reviews" / cache_key[:20]
    review_dir.mkdir(parents=True, exist_ok=True)
    playable_frets = args.frets - args.capo
    emit("review", "Checking for saved frame observations.")
    review_path = review_dir / "decisions.json"
    if geometry:
        report = geometry.load_report(
            review_path, video, events, tuning, playable_frets, args.capo, plan
        )
    elif audio is not None:
        report = decision_review.load_report(
            review_dir, video, events, tuning, playable_frets, args.capo, plan
        )
    else:
        report = engine.load_report(
            review_dir, video, events, tuning, playable_frets, args.capo, model
        )
    results_before = len(report["results"])
    if results_before < limit:
        try:
            if progress_enabled():
                report["results"] = PassageProgress(
                    report["results"], plan, limit, events, choices
                )
                report["results"].announce()
            if geometry:
                geometry.review(
                    review_path,
                    video,
                    seconds,
                    events,
                    geometry_options,
                    args.capo,
                    plan,
                    limit,
                    api_key,
                    palm_model,
                    report,
                )
            elif audio is not None:
                decision_review.review(
                    review_dir,
                    video,
                    events,
                    choices,
                    audio,
                    args.capo,
                    plan,
                    limit,
                    api_key,
                    report,
                )
            else:
                engine.review(
                    review_dir,
                    video,
                    events,
                    choices,
                    args.capo,
                    model,
                    limit,
                    api_key,
                    report,
                )
        except (engine.job_error, ValueError, subprocess.SubprocessError) as exc:
            warnings.append(
                f"OpenAI review stopped. Local notes and any completed evidence were used. {exc}"
            )
    results = report["results"][:limit]
    if warnings:
        state = "stopped"
        detail = f"Frame review stopped after {len(results)} of {limit} requested passages. Continuing locally."
    elif results_before >= limit:
        state = "reused"
        detail = f"Reused {len(results)} of {eligible} eligible frame reviews."
    else:
        state = "complete"
        detail = f"Reviewed {len(results)} of {eligible} eligible passages."
    emit("review", detail, review_summary=detail, review_state=state)
    coverage["reviewed_passages"] = len(results)
    coverage["complete"] = len(results) == eligible
    coverage["http_requests"] = (
        geometry.counted_requests(report, limit) if geometry else len(results)
    )
    return (
        results,
        "openai" if results else "local",
        str(review_path) if review_path.is_file() else None,
        warnings,
        coverage,
    )


def transcribe(args, work, cache, api_key, engine):
    from . import string_models
    from .engine import decision_review

    prepared_path = work / "prepared/prepare.json"
    video = work / "prepared/performance.mp4"
    if not prepared_path.is_file() or not video.is_file():
        raise ValueError("Run prepare on the source before transcribing it.")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.case_id):
        raise ValueError(
            "--case-id must use lowercase letters, digits, underscores, or hyphens."
        )
    prepared = load_json(prepared_path)
    _, tuning = engine.tuning_pitches(args.tuning, args.capo, args.frets)
    base_pitches = [pitch - args.capo for pitch in reversed(tuning)]
    if min(base_pitches) < 0:
        raise ValueError(
            "Use open string pitches within the MIDI range, before applying the capo."
        )

    play_frets = args.frets - args.capo
    clip_seconds = prepared["clip"]["end"] - prepared["clip"]["start"]
    model_dir = gaps_model_dir()
    audio_detector = resolve_audio_detector(args.audio_detector, model_dir)
    method = DEFAULT_FINGERING_REVIEW_METHOD if args.model is None else "responses"
    string_model = string_models.identity(audio_detector)
    if string_model["name"] == "acoustic" and method != "decisions":
        raise ValueError(
            "Use the default review method with the acoustic string model."
        )
    detector_name = "GAPS" if audio_detector == "gaps" else "Basic Pitch"
    message = f"Detecting guitar attacks with {detector_name}."
    emit("detect", message)
    print(message, file=sys.stderr, flush=True)
    low_pitch, high_pitch = min(tuning), max(tuning) + play_frets
    audio_context = None
    if audio_detector == "gaps":
        from .engine import gaps

        detected, audio_context = gaps.detect_with_context(
            video, low_pitch, high_pitch, cache, model_dir, prepared
        )
    else:
        detected = engine.detect_pitches(video, low_pitch, high_pitch, cache)
    detected = [
        {**note, "end": min(note["end"], clip_seconds)}
        for note in detected
        if note["start"] < clip_seconds
    ]
    recovered = []
    if args.recover_pull_offs:
        emit(
            "recover", f"Checking {len(detected)} detected notes for missed pull-offs."
        )
        from .legato import recover_pull_offs

        print("Checking for missed pull-off notes…", file=sys.stderr, flush=True)
        recovered = [
            {**note, "end": min(note["end"], clip_seconds)}
            for note in recover_pull_offs(video, detected, tuning, play_frets)
            if 0 <= note["start"] < min(note["end"], clip_seconds)
        ]
        detected.extend(recovered)
    emit(
        "group",
        f"Finding playable string positions for {len(detected)} detected notes.",
    )
    events, dropped, choices = engine.group_attacks(detected, tuning, play_frets)
    if not events:
        raise ValueError(
            "No playable guitar attacks were detected with the confirmed setup."
        )
    if progress_enabled():
        emit(
            "group",
            f"Grouped {len(events)} playable attacks.",
            attacks=[event["time"] for event in events],
        )
    dropped_ids = {id(note) for note in dropped}
    recovered_count = sum(id(note) not in dropped_ids for note in recovered)
    audio, local_evidence = (
        engine.arrange(events, choices) if method == "decisions" else (None, None)
    )
    # Review questions and receipts always refer to the original local grips.
    position_audio = audio
    if string_model["name"] == "acoustic":
        from .engine import acoustic

        position_audio, details = acoustic.refine(
            video, events, choices, audio, base_pitches, args.capo
        )
        local_evidence["acoustic"] = details
    palm_model = (
        resolve_palm_model()
        if audio_detector == "gaps"
        and method == "decisions"
        and args.provider == "openai"
        and args.max_reviews != 0
        else None
    )
    results, provider, review_path, warnings, coverage = review_frames(
        args,
        api_key,
        work,
        video,
        events,
        choices,
        tuning,
        engine,
        recovered_count,
        audio,
        audio_detector,
        palm_model,
    )
    model = (args.model or engine.default_model) if provider == "openai" else None
    review_method = method if model is not None else None
    options = fingering_request_options(model) if review_method == "responses" else {}
    emit("arrange", "Choosing string and fret positions for the grouped attacks.")
    if audio is not None:
        if results and palm_model is not None:
            from .engine import phrase_review

            coverage["phrase_policy"] = phrase_review.POLICY
            arranged, evidence = phrase_review.apply(
                events, choices, audio, results, position_audio
            )
        elif results:
            arranged, evidence = decision_review.apply_reviewed_grips(
                events, position_audio, decision_review.accepted_grips(results)
            )
        else:
            arranged, evidence = position_audio, local_evidence
        if "acoustic" in local_evidence:
            evidence["acoustic"] = local_evidence["acoustic"]
    else:
        observations = [
            observation for row in results for observation in row["observations"]
        ]
        arranged, evidence = engine.arrange(events, choices, observations)
    add_position_candidates(arranged, choices)
    techniques = None
    technique_edits = args.technique_edits or args.technique_motion
    check_attacks = args.technique_model in ("joint", "fast")
    motion_decisions = []
    if args.techniques or technique_edits or args.technique_model:
        from .engine import articulation, strokes
        from .techniques import previous_notes, valid_link

        def review_additions(additions):
            from .engine.articulation_motion import assess

            emit("arrange", "Checking for fretting motion at quiet arrivals.")
            proposals = [
                dict(accepted=True, source_fret=a["fret"], proposed=b, kind=kind)
                for a, b, kind in additions
            ]
            for proposal, decision in zip(
                proposals, assess(video, proposals), strict=True
            ):
                motion_decisions.append(
                    dict(
                        start=proposal["proposed"]["start"],
                        kind=proposal["kind"],
                        status=decision["status"],
                        visible=decision["visible"],
                        accepted=decision["accepted"],
                    )
                )
            return [row["accepted"] for row in motion_decisions]

        if args.technique_model:
            from .engine import gesture_fingering, pick_attack

            emit("arrange", "Checking the string positions against the recording.")
            technique_audio = pick_attack.read_audio(video) if check_attacks else video
            arranged, string_stats = gesture_fingering.refine(
                technique_audio, arranged, tuning, play_frets, capo=args.capo
            )
            if args.technique_model == "fast":
                from .engine import guarded_strings, release

                arranged, phrase_stats = guarded_strings.refine(
                    technique_audio, arranged, tuning, play_frets, capo=args.capo
                )
                arranged, release_stats = release.refine(
                    technique_audio, arranged, tuning, play_frets, capo=args.capo
                )
                # The chord check relies on fixed attack indices through export.
                separation_stats = None
                if not technique_edits and not args.recover_pull_offs:
                    from .engine import separate

                    arranged, separation_stats = separate.refine(
                        technique_audio, arranged, tuning, play_frets, capo=args.capo
                    )
            before_recovery = arranged
        emit("arrange", "Checking the audio for legato, slides and strums.")
        arranged, links = articulation.analyze(
            video,
            arranged,
            tuning,
            play_frets,
            edit_notes=technique_edits,
            accept_additions=review_additions if args.technique_motion else None,
        )
        if technique_edits:
            arranged = validate(arranged, tuning, play_frets, clip_seconds)
        flat = [n for event in arranged for n in event["notes"]]
        previous = previous_notes(flat)
        techniques = [link for link in links if valid_link(flat, link, previous)]
        if check_attacks:
            attacks = []
            if args.technique_model == "fast":
                from .engine import repick_context as detector
            else:
                detector = pick_attack
            refined = detector.refine(
                technique_audio,
                arranged,
                techniques,
                audit=attacks,
                original_events=before_recovery,
            )
            if args.technique_model == "fast":
                from .engine import music_legato, treble

                music = []
                refined = music_legato.refine(
                    technique_audio,
                    arranged,
                    refined,
                    audit=music,
                    original_events=before_recovery,
                )
                melody_decisions = []
                refined = treble.refine(
                    technique_audio,
                    arranged,
                    refined,
                    audit=melody_decisions,
                    original_events=before_recovery,
                )
                if separation_stats and separation_stats["extra_links"]:
                    occupied = {link["target"] for link in refined}
                    extra = [
                        link
                        for link in separation_stats["extra_links"]
                        if link["target"] not in occupied
                        and valid_link(flat, link, previous)
                    ]
                    separation_stats["extra_links"] = extra
                    refined = sorted([*refined, *extra], key=lambda m: m["source"])
            del technique_audio
            techniques = [link for link in refined if valid_link(flat, link, previous)]
        techniques.extend(strokes.detect_strokes(video, arranged))
    notes = [
        {field: note[field] for field in ("start", "end", "pitch", "string", "fret")}
        for event in arranged
        for note in event["notes"]
    ]
    confirmed_setup = {"tuning_low_to_high": base_pitches, "capo": args.capo}
    result = {
        "schema_version": 1,
        "case_id": args.case_id,
        "confirmed_setup": confirmed_setup,
        "blind_setup": prepared["blind_setup"],
        "notes": notes,
    }
    if techniques is not None:
        result["techniques"] = techniques

    if progress_enabled():
        emit(
            "save",
            "Saving the arranged notes and timing.",
            notes=[[note["start"], note["string"], note["fret"]] for note in notes],
        )
    run = work / "runs" / uuid4().hex
    run.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=run.parent) as directory:
        stage = Path(directory)
        formats = [] if args.no_export else dict.fromkeys(args.format or ["ascii"])
        exports = {
            kind: write_export(
                kind,
                stage,
                prepared["source"],
                arranged,
                tuning,
                args.capo,
                args.frets,
                techniques=techniques,
            )
            for kind in formats
        }
        write_json(stage / "result.json", result)
        summary = {
            "schema_version": 1,
            "source": prepared["source"],
            "clip": prepared["clip"],
            "video": str(video),
            "audio_detector": audio_detector,
            "audio_context": audio_context,
            "palm_model_sha256": PALM_MODEL_SHA256 if palm_model else None,
            "string_model": string_model,
            "provider": provider,
            "review_method": review_method,
            "model": model,
            "reasoning_effort": options.get("reasoning", {}).get("effort"),
            "max_output_tokens": options.get("max_output_tokens"),
            "transcription": str(run / "transcription.json"),
            "confirmed_setup": confirmed_setup,
            "physical_frets": args.frets,
            "result": str(run / "result.json"),
            "events": arranged,
            "fingering_evidence": evidence,
            "exports": {kind: str(run / name) for kind, name in exports.items()},
            "openai_review": review_path,
            "review_coverage": coverage,
            "pull_off_recovery_enabled": args.recover_pull_offs,
            "pull_offs_recovered": recovered_count,
            "omitted_unplayable_detections": len(dropped),
            "warnings": warnings,
        }
        if techniques is not None:
            summary["techniques"] = techniques
            summary["technique_edits_enabled"] = technique_edits
        if args.technique_model:
            summary["technique_model"] = args.technique_model
            summary["technique_fingering"] = string_stats
            if args.technique_model == "fast":
                summary["technique_phrase"] = phrase_stats
                summary["technique_release"] = release_stats
                if separation_stats is not None:
                    summary["technique_separation"] = separation_stats
                summary["technique_music"] = {
                    "added": sum(r["marked"] for r in music),
                    "decisions": music,
                }
                summary["technique_melody"] = {
                    "added": sum(r["marked"] for r in melody_decisions),
                    "decisions": melody_decisions,
                }
            if check_attacks:
                summary["technique_attack"] = {
                    "added": sum(not r["previous"] and r["marked"] for r in attacks),
                    "removed": sum(r["previous"] and not r["marked"] for r in attacks),
                    "decisions": attacks,
                }
        if args.technique_motion:
            summary["technique_motion_enabled"] = True
            summary["technique_motion"] = {
                "proposed": len(motion_decisions),
                "kept": sum(row["accepted"] for row in motion_decisions),
                "decisions": motion_decisions,
            }
        write_json(stage / "transcription.json", summary)
        stage.replace(run)
    for warning in warnings:
        print(warning, file=sys.stderr, flush=True)
    return summary


def edit(args, work, engine):
    saved_path = args.transcription.expanduser().resolve()
    if (
        saved_path.parent.parent != work / "runs"
        or saved_path.name != "transcription.json"
    ):
        raise ValueError("Use a transcription.json from a run in this work directory.")
    saved = load_json(saved_path)
    setup = saved["confirmed_setup"]
    capo, physical_frets = setup["capo"], saved["physical_frets"]
    tuning = [pitch + capo for pitch in reversed(setup["tuning_low_to_high"])]
    seconds = saved["clip"]["end"] - saved["clip"]["start"]
    payload = json.load(sys.stdin) if args.from_stdin else saved
    if not isinstance(payload, dict):
        raise ValueError('Supply a JSON document with an "events" array.')
    events = validate(payload.get("events"), tuning, physical_frets - capo, seconds)
    if args.command == "transpose":
        if args.semitones == 0:
            return {"events": events, "semitones": 0}
        notes = [
            {
                **note,
                "pitch": note["pitch"] + args.semitones,
                "strength": note.get("strength", 0.5),
            }
            for event in events
            for note in event["notes"]
        ]
        shifted, dropped, choices = engine.group_attacks(
            notes, tuning, physical_frets - capo
        )
        if dropped:
            raise ValueError(
                "Some transposed notes cannot be played in this setup. Try a different interval."
            )
        arranged, _ = engine.arrange(shifted, choices, ())
        add_position_candidates(arranged, choices)
        return {"events": arranged, "semitones": args.semitones}

    # The TUI sends only events. Never reuse indices after an edit or transpose.
    techniques = (
        saved.get("techniques") if payload["events"] == saved.get("events") else None
    )
    folder = work / "exports" / uuid4().hex
    folder.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as directory:
        stage = Path(directory)
        exports = {
            kind: str(
                folder
                / write_export(
                    kind,
                    stage,
                    saved["source"],
                    events,
                    tuning,
                    capo,
                    physical_frets,
                    techniques=techniques,
                )
            )
            for kind in dict.fromkeys(args.format)
        }
        stage.replace(folder)
    return {"exports": exports}


def cancel(_signal, _frame):
    # Unwind TemporaryDirectory and release the workspace lock on a TUI abort.
    raise SystemExit(143)


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        work = args.work_dir.expanduser().resolve()
        if progress_enabled():
            signal.signal(signal.SIGTERM, cancel)
            emit("starting", "Opening the extraction engine.")
        api_key = os.environ.pop("OPENAI_API_KEY", "").strip()
        work.mkdir(mode=0o700, parents=True, exist_ok=True)
        cache = work / "cache"
        cache.mkdir(exist_ok=True)
        os.environ.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
        with (work / ".lock").open("a") as lock, redirect_stdout(sys.stderr):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(
                    "Another process is using this work directory."
                ) from exc
            from . import engine

            try:
                if args.command == "prepare":
                    summary = prepare(args, work, cache, api_key, engine)
                elif args.command == "transcribe":
                    summary = transcribe(args, work, cache, api_key, engine)
                else:
                    summary = edit(args, work, engine)
            except engine.job_error as exc:
                raise ValueError(str(exc)) from exc
        print(json.dumps(summary, ensure_ascii=False))
    except (OSError, ValueError, ImportError, subprocess.SubprocessError) as exc:
        print(f"video-to-tab: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

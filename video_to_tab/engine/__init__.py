"""Packaged transcription engine used by the CLI."""

import sys

from pretty_midi import (
    note_name_to_number as name_to_pitch,
    note_number_to_name as pitch_to_name,
)

from ..openai_models import DEFAULT_OPENAI_MODEL
from .arrange import arrange
from .common import JobError as job_error, YOUTUBE, tuning_pitches, video_id
from .fingerings import group_attacks
from .openai_review import load_report, review, review_plan
from .transcribe import detect_pitches
from .tuning import STANDARD_TUNING, metadata_setup

__all__ = [
    "arrange",
    "declared_setup",
    "default_model",
    "detect_pitches",
    "group_attacks",
    "job_error",
    "load_report",
    "name_to_pitch",
    "pitch_to_name",
    "review",
    "review_plan",
    "standard_tuning",
    "tuning_pitches",
    "video_id",
    "youtube_command",
]

default_model = DEFAULT_OPENAI_MODEL
standard_tuning = [name_to_pitch(name) for name in STANDARD_TUNING.split(",")]
youtube_command = [sys.executable, "-m", "yt_dlp", *YOUTUBE[1:]]


def declared_setup(source, description):
    if source["kind"] != "youtube":
        return {"tuning_low_to_high": None, "capo": None, "evidence": []}
    names, capo, evidence = metadata_setup(source["title"], description)
    has_capo = any(
        line.startswith("YouTube metadata specifies capo") for line in evidence
    )
    return {
        "tuning_low_to_high": [name_to_pitch(name) for name in names.split(",")]
        if names
        else None,
        "capo": capo if has_capo else None,
        "evidence": [
            line.removesuffix(" Confirm whether to use capo fret 0.")
            for line in evidence
        ],
    }

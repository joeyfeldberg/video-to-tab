"""Choose the transcription detector from the locally installed models."""

import os
from pathlib import Path


AUDIO_DETECTORS = ("auto", "gaps", "basic-pitch")


def gaps_model_dir():
    location = (
        os.environ.get("VIDEO_TO_TAB_GAPS_MODEL_DIR")
        or "video-to-tab-output/models/gaps"
    )
    return Path(location).expanduser().resolve()


def resolve_audio_detector(requested, model_dir):
    if requested not in AUDIO_DETECTORS:
        raise ValueError(f"Unknown audio detector: {requested}")
    if requested == "basic-pitch":
        return requested
    from .engine import gaps

    if gaps.model_available(model_dir):
        return "gaps"
    if requested == "auto" and not any(
        (model_dir / name).exists() for name in gaps.WEIGHTS
    ):
        return "basic-pitch"
    raise ValueError(
        f"GAPS requires both verified model files in {model_dir}. "
        "Run python -m video_to_tab.install_audio_model to install them, "
        "or select --audio-detector basic-pitch."
    )

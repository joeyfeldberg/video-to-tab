"""Explicit selection and verification of the optional local GAPS string model."""

import hashlib
import os
from pathlib import Path

ACOUSTIC_SHA256 = "760e1369a4b05ba8dab96ccab6a2f1fa9e4119b0e013c023b0586e52e373293c"
DEFAULT_PATH = Path("video-to-tab-output/models/strings/acoustic.npz")


def resolve(audio_detector):
    name = os.environ.get("VIDEO_TO_TAB_STRING_MODEL", "default")
    if name not in ("default", "acoustic"):
        raise ValueError(
            f"Unknown VIDEO_TO_TAB_STRING_MODEL selection {name!r}. Use default or acoustic."
        )
    if name == "acoustic" and audio_detector != "gaps":
        raise ValueError("The acoustic string model requires --audio-detector gaps.")
    return name


def verified_weights():
    """Return the exact bytes verified before reading any array metadata."""
    path = Path(
        os.environ.get("VIDEO_TO_TAB_STRING_MODEL_PATH") or DEFAULT_PATH
    ).expanduser()
    if path.is_file() and path.stat().st_size == 2528606:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == ACOUSTIC_SHA256:
            return data
    raise ValueError(
        f"Missing or invalid acoustic string model at {path}. "
        "Set VIDEO_TO_TAB_STRING_MODEL_PATH to the verified weights "
        "or unset VIDEO_TO_TAB_STRING_MODEL."
    )


def identity(audio_detector):
    name = resolve(audio_detector)
    if name == "acoustic":
        verified_weights()
        return {"name": name, "sha256": ACOUSTIC_SHA256}
    return {"name": name}

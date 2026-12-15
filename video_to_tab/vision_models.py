"""Resolve the optional pinned, locally installed palm detector."""

import hashlib
import os
from pathlib import Path


PALM_MODEL_FILENAME = "palm_detection_mediapipe_2023feb.onnx"
PALM_MODEL_SHA256 = "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"
PALM_MODEL_DIR_ENV = "VIDEO_TO_TAB_PALM_MODEL_DIR"
PALM_MODEL_POLICY_ENV = "VIDEO_TO_TAB_PALM_MODEL_POLICY"


def palm_model_path():
    location = os.environ.get(PALM_MODEL_DIR_ENV) or "video-to-tab-output/models/vision"
    return Path(location).expanduser().resolve() / PALM_MODEL_FILENAME


def palm_model_verified(path):
    if not path.is_file():
        return False
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == PALM_MODEL_SHA256
    except OSError:
        return False


def resolve_palm_model():
    """Return the verified local weights, or disable geometry if unavailable.

    Set VIDEO_TO_TAB_PALM_MODEL_POLICY to required or disabled to override detection.
    """
    policy = os.environ.get(PALM_MODEL_POLICY_ENV, "auto")
    if policy == "disabled":
        return None
    if policy not in ("auto", "required"):
        raise ValueError(f"Unknown palm model policy: {policy!r}")
    path = palm_model_path()
    if palm_model_verified(path):
        return path
    if policy == "required":
        raise ValueError(
            f"Required palm model is missing or failed SHA-256 verification at {path}. "
            "Run python -m video_to_tab.install_vision_model to install verified weights."
        )
    return None

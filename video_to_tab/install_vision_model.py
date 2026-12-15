"""Install the pinned OpenCV Zoo MediaPipe palm ONNX model (Apache 2.0)."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .vision_models import PALM_MODEL_FILENAME, palm_model_path, palm_model_verified


MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "47534e27c9851bb1128ccc0102f1145e27f23f98/models/palm_detection_mediapipe/"
    f"{PALM_MODEL_FILENAME}"
)


def install(destination, source):
    if palm_model_verified(destination):
        return
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"Move the existing file at {destination} aside before installing.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        staged = Path(staging) / PALM_MODEL_FILENAME
        if source is None:
            with urlopen(MODEL_URL, timeout=90) as response, staged.open("wb") as output:
                shutil.copyfileobj(response, output)
        else:
            shutil.copyfile(source / PALM_MODEL_FILENAME, staged)
        if not palm_model_verified(staged):
            raise ValueError("The palm model failed SHA-256 verification.")
        try:
            # Publish the complete verified file without replacing concurrent installs.
            destination.hardlink_to(staged)
        except FileExistsError:
            if not palm_model_verified(destination):
                raise ValueError(f"A different file appeared at {destination} during installation.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path,
                        help="Copy the pinned ONNX file from this directory instead of downloading it.")
    args = parser.parse_args()
    destination = palm_model_path()
    try:
        install(destination, args.source_dir.expanduser() if args.source_dir else None)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Palm model installation failed: {exc}\n")
    print(f"Verified palm model at {destination}")


if __name__ == "__main__":
    main()

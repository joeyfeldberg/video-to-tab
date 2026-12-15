"""Install the pinned GAPS ONNX model for local guitar transcription."""

import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .audio_models import gaps_model_dir
from .engine.gaps import WEIGHTS, model_available


MODEL_URL = (
    "https://huggingface.co/baroned/musicnote-ondevice-models/resolve/"
    "fb6a270d0492862389958c898d7def780ad6ccff"
)


def install(destination, source):
    if model_available(destination):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        model = Path(staging) / "gaps"
        model.mkdir()
        for name in WEIGHTS:
            if source is None:
                with urlopen(f"{MODEL_URL}/{name}", timeout=90) as response:
                    with (model / name).open("wb") as output:
                        shutil.copyfileobj(response, output)
            else:
                shutil.copyfile(source / name, model / name)
        if not model_available(model):
            raise ValueError("GAPS model files failed SHA-256 verification.")
        try:
            model.rename(destination)
        except OSError:
            # A concurrent install can win the rename. Preserve any other contents.
            if model_available(destination):
                return
            if destination.exists():
                raise ValueError(
                    f"Move the existing contents of {destination} aside before installing GAPS."
                ) from None
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Copy the two pinned model files from this directory instead of downloading them.",
    )
    args = parser.parse_args()
    destination = gaps_model_dir()
    try:
        install(destination, args.source_dir.expanduser() if args.source_dir else None)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"GAPS installation failed: {exc}\n")
    print(f"Verified GAPS model in {destination}")


if __name__ == "__main__":
    sys.exit(main())

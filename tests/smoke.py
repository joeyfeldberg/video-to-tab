"""Exercise the installed CLI, local inference, and exports on synthetic audio."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "string-crossing.mp4"


def main():
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    with TemporaryDirectory() as directory:
        work = Path(directory) / "work"

        def cli(*args):
            output = subprocess.check_output(
                ["video-to-tab", *args, "--work-dir", str(work)], cwd=directory, env=env
            )
            return json.loads(output)

        prepared = cli("prepare", str(FIXTURE), "--setup-provider", "local")
        if prepared["setup_estimation"]["provider"] != "local":
            raise ValueError("Expected local setup estimation.")

        result = cli(
            "transcribe",
            "--tuning",
            "E2,A2,D3,G3,B3,E4",
            "--capo",
            "0",
            "--provider",
            "local",
            "--audio-detector",
            "basic-pitch",
            "--format",
            "ascii",
            "--format",
            "midi",
            "--format",
            "gp5",
        )
        notes = json.loads(Path(result["result"]).read_text())["notes"]
        if result["provider"] != "local" or result["audio_detector"] != "basic-pitch":
            raise ValueError("Expected local inference with Basic Pitch.")
        if len(notes) != 30 or len(result["events"]) != 24:
            raise ValueError("Expected 30 notes across 24 attacks in the demo.")
        tuning = (64, 59, 55, 50, 45, 40)
        for note in notes:
            string, fret = note["string"], note["fret"]
            if not 1 <= string <= 6 or not 0 <= fret <= result["physical_frets"]:
                raise ValueError(f"Invalid position: {note}")
            if tuning[string - 1] + fret != note["pitch"]:
                raise ValueError(f"Fret does not match pitch: {note}")
        paths = {fmt: Path(path) for fmt, path in result["exports"].items()}
        if (
            "sec  " not in paths["ascii"].read_text()
            or paths["midi"].read_bytes()[:4] != b"MThd"
        ):
            raise ValueError("The ASCII or MIDI export is invalid.")
        if not paths["gp5"].stat().st_size:
            raise ValueError("The Guitar Pro export is empty.")
        print("Offline smoke passed with 30 notes and ASCII, MIDI, and GP5 exports.")


if __name__ == "__main__":
    main()

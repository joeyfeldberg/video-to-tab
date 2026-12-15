"""Media options, errors, and file helpers shared by the engine."""

import json
import os
import re
import subprocess
import tempfile
from urllib.parse import parse_qs, urlsplit


YOUTUBE_BASE = [
    "yt-dlp",
    "--ignore-config",
    "--no-plugin-dirs",
    "--no-cache-dir",
    "--no-playlist",
    "--no-cookies",
    "--no-cookies-from-browser",
    "--no-progress",
    "--no-warnings",
]
YOUTUBE = [
    *YOUTUBE_BASE,
    "--socket-timeout",
    "20",
    "--retries",
    "2",
    "--extractor-retries",
    "1",
    "-f",
    "bv[height<=720][vcodec^=avc1][protocol=https]+ba[protocol=https]/b[height<=720][protocol=https]/bv[height<=720]+ba/b",
]


class JobError(Exception):
    """A message suitable for the job owner."""


def duration(path):
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        text=True,
    )
    return float(result.strip())


def video_id(value):
    value = value.strip()
    url = urlsplit(value if "://" in value else "https://" + value)
    host = (url.hostname or "").removeprefix("www.")
    candidate = ""
    if url.scheme in ("https", "http") and not (
        url.username or url.password or url.port
    ):
        if host == "youtu.be":
            candidate = url.path.removeprefix("/")
        elif host in (
            "youtube.com",
            "m.youtube.com",
            "music.youtube.com",
            "youtube-nocookie.com",
        ):
            if url.path == "/watch":
                candidate = parse_qs(url.query).get("v", [""])[0]
            else:
                match = re.fullmatch(r"/(?:embed|live|shorts)/([^/]+)/?", url.path)
                candidate = match[1] if match else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        raise ValueError("Enter a YouTube video link.")
    return candidate


def tuning_pitches(value, capo, frets):
    import pretty_midi

    names = [name.strip() for name in value.split(",")]
    if len(names) != 6:
        raise ValueError("Supply six tuning notes, low to high.")
    tuning = [pretty_midi.note_name_to_number(name) + capo for name in reversed(names)]
    if not (
        0 <= capo < frets <= 30
        and 0 <= min(tuning)
        and max(tuning) + frets - capo <= 127
    ):
        raise ValueError("Check the capo, tuning and physical fret count.")
    return names, tuning


def save_json(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    os.replace(handle.name, path)

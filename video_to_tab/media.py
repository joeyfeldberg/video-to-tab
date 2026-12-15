"""Stage a local or public YouTube video with a clip-relative clock."""

import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading

from .progress import emit, enabled as progress_enabled


CLIP_CONTEXT_ENV = "VIDEO_TO_TAB_CLIP_CONTEXT"
CONTEXT_POLICY = "screened-preroll-v1"
CONTEXT_FILE = "audio-context.f32"
CONTEXT_RATE = 16_000
CONTEXT_SAMPLES = 3_200


def clip_context_enabled():
    return os.environ.get(CLIP_CONTEXT_ENV) == "1"


def _source_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _stage_audio_context(source, identity, start, video):
    """Bind the 200 ms immediately preceding a local cut to its rendered video."""
    import numpy as np
    import soundfile as sf

    seconds = CONTEXT_SAMPLES / CONTEXT_RATE
    try:
        raw = subprocess.check_output(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
                "-ss", f"{start - seconds:.9f}", "-i", str(source), "-t", f"{seconds:.9f}",
                "-map", "0:a:0", "-af", f"aresample={CONTEXT_RATE}:async=1:first_pts=0",
                "-c:a", "pcm_f32le", "-f", "wav", "-",
            ],
            timeout=30,
            stderr=subprocess.PIPE,
        )
        data, rate = sf.read(BytesIO(raw), dtype="float32", always_2d=True)
        if rate != CONTEXT_RATE or len(data) != CONTEXT_SAMPLES or identity != _source_identity(source):
            return None
        mono = data.mean(axis=1)
        if not np.isfinite(mono).all():
            return None
        samples = mono.astype("<f4", copy=False).tobytes()
        with video.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        (video.parent / CONTEXT_FILE).write_bytes(samples)
    except (OSError, subprocess.SubprocessError, sf.SoundFileError, ValueError):
        # Context is optional. An ordinary trim can still be transcribed.
        return None
    return {
        "policy": CONTEXT_POLICY,
        "start": start,
        "video_sha256": digest,
        "sha256": hashlib.sha256(samples).hexdigest(),
        "samples": CONTEXT_SAMPLES,
        "sample_rate": CONTEXT_RATE,
    }


def command(args, failure, timeout=120, stdout=subprocess.PIPE):
    try:
        result = subprocess.run(
            args,
            check=True,
            stdout=stdout,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise ValueError(
            f"Install {Path(args[0]).name} and make it available on PATH."
        ) from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError(failure) from exc
    return result.stdout


def probe(path):
    data = json.loads(
        command(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-show_entries",
                "format=duration:stream=codec_type:stream_disposition=attached_pic",
                "-of",
                "json",
                str(path),
            ],
            "FFprobe could not read this video.",
        )
    )
    streams = data.get("streams", [])
    audio = any(stream["codec_type"] == "audio" for stream in streams)
    video = any(
        stream["codec_type"] == "video" and not stream["disposition"]["attached_pic"]
        for stream in streams
    )
    seconds = float(data.get("format", {}).get("duration") or 0)
    if not audio or not video or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(
            "Choose a video file with moving-image and audio streams and a known duration."
        )
    return seconds


def interval(total, start, end):
    stop = total if end is None else end
    if not math.isfinite(total) or not 0 <= start < stop <= total:
        raise ValueError(
            f"Choose a start and end inside this {total:.3f}-second video."
        )
    return {"start": start, "end": stop}


def render(source, destination, offset, length):
    command(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-ss",
            f"{offset:.9f}",
            "-i",
            str(source),
            "-t",
            f"{length:.9f}",
            "-map",
            "0:V:0",
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-vf",
            "scale=w='min(1280,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        "FFmpeg could not prepare the selected video excerpt.",
        timeout=1200,
    )


def download_excerpt(args, duration):
    failure = (
        "YouTube could not deliver this excerpt. You can retry or use a local copy."
    )
    structured = progress_enabled()
    if not structured and not sys.stderr.isatty():
        command(args, failure, timeout=1200)
        return

    def report(percent):
        detail = f"Downloading YouTube excerpt · {percent}%"
        if structured:
            emit("source", detail, download_percent=percent)
        else:
            print(
                detail,
                end="\n" if percent == 100 else "\r",
                file=sys.stderr,
                flush=True,
            )

    # yt-dlp delegates section downloads to FFmpeg, which reports output time
    # relative to the start of the excerpt even when the source seek is nonzero.
    receiver, sender = socket.socketpair()
    with receiver, sender, receiver.makefile("rb") as progress:

        def monitor():
            last = 0
            for line in progress:
                key, _, value = line.strip().partition(b"=")
                if key == b"out_time_us" and value.isdigit():
                    seconds = int(value) / 1_000_000
                    percent = min(99, int(100 * seconds / duration))
                    if percent > last:
                        report(percent)
                        last = percent

        report(0)
        reader = threading.Thread(target=monitor)
        reader.start()
        try:
            command(
                [
                    *args,
                    "--quiet",
                    "--downloader-args",
                    "ffmpeg:-nostats -progress pipe:1",
                ],
                failure,
                timeout=1200,
                stdout=sender,
            )
        finally:
            sender.shutdown(socket.SHUT_WR)
            reader.join()
        report(100)


def youtube_source(url, staging, start, end, engine):
    video_id = engine.video_id(url)
    url = f"https://www.youtube.com/watch?v={video_id}"
    base = engine.youtube_command
    emit("source", "Reading the public YouTube video information.")
    output = command(
        [*base, "--skip-download", "--dump-single-json", "--", url],
        "YouTube could not open this public video. You can retry or use a local copy.",
    )
    info = json.loads(output)
    if info.get("id") != video_id or info.get("is_live") or not info.get("duration"):
        raise ValueError(
            "Choose a finished public YouTube video with a known duration."
        )
    clip = interval(float(info["duration"]), start, end)
    info_file = staging / "youtube.json"
    info_file.write_text(output, encoding="utf-8")
    download_excerpt(
        [
            *base,
            "--load-info-json",
            str(info_file),
            "--download-sections",
            f"*{clip['start']:.9f}-{clip['end']:.9f}",
            "--force-keyframes-at-cuts",
            "--merge-output-format",
            "mkv",
            "--max-filesize",
            "768M",
            "-o",
            str(staging / "source.%(ext)s"),
        ],
        clip["end"] - clip["start"],
    )
    sources = [
        path
        for path in staging.glob("source.*")
        if path.suffix in {".mkv", ".mp4", ".webm", ".mov"}
    ]
    if len(sources) != 1:
        raise ValueError("YouTube did not deliver a playable video with audio.")
    title = info.get("title") or video_id
    source = {
        "kind": "youtube",
        "uri": url,
        "title": title,
        "artist": info.get("artist") or info.get("uploader") or "",
    }
    return sources[0], 0.0, clip, source, info.get("description") or ""


def stage_video(value, staging, start, end, engine):
    local = Path(value).expanduser().absolute()
    context_source = None
    if local.is_file():
        emit("source", "Checking the local video and its audio stream.")
        path = local.resolve()
        clip = interval(probe(path), start, end)
        source = {"kind": "file", "uri": str(path), "title": path.stem, "artist": ""}
        offset = clip["start"]
        if clip_context_enabled() and offset >= CONTEXT_SAMPLES / CONTEXT_RATE:
            context_source = _source_identity(path)
        description = ""
    elif "://" in value or value.startswith(
        ("youtu.be/", "youtube.com/", "www.youtube.com/")
    ):
        path, offset, clip, source, description = youtube_source(
            value, staging, start, end, engine
        )
    else:
        raise ValueError(f"Local video file does not exist: {local}")

    destination = staging / "performance.mp4"
    length = clip["end"] - clip["start"]
    if (
        source["kind"] == "file"
        and start == 0
        and end is None
        and path.suffix.lower() == ".mp4"
    ):
        emit("clip", "Copying the original video into the workspace.")
        shutil.copyfile(path, destination)
    else:
        emit("clip", "Rendering the selected excerpt.")
        render(path, destination, offset, length)
    if probe(destination) < length - 0.25:
        raise ValueError("The prepared video ended before the selected excerpt.")
    context = None
    if context_source is not None:
        context = _stage_audio_context(path, context_source, offset, destination)
    return destination, source, clip, description, context

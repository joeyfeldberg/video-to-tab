"""Prepare the source frames used for visual review."""

import base64
import re
import subprocess

import numpy as np


def rgb_frame(video, at):
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            str(at),
            "-i",
            str(video),
            "-an",
            "-frames:v",
            "1",
            "-vf",
            "scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease",
            "-threads",
            "1",
            "-c:v",
            "ppm",
            "-f",
            "image2pipe",
            "-",
        ],
        timeout=40,
    )
    header = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\s", data)
    if not header:
        raise ValueError("Missing video frame")
    width, height = map(int, header.groups())
    return np.frombuffer(data, dtype=np.uint8, offset=header.end()).reshape(
        height, width, 3
    )


def crop_panels(frames):
    # Overlapping left/right (or top/bottom) views cover either handedness.
    # Center each view on local movement. Retain the original full frame as
    # a separate input in case camera motion or background movement wins.
    height, width = frames[1].shape[:2]
    portrait = height > width
    oriented = [frame.swapaxes(0, 1) if portrait else frame for frame in frames]
    short, long = oriented[1].shape[:2]
    crop_w = max(1, round(long * 0.62))
    crop_h = max(1, round(short * 0.62))
    strips = []
    for x in (0, long - crop_w):
        patches = [frame[:, x : x + crop_w] for frame in oriented]
        samples = [p[::4, ::4].astype(np.int16).mean(axis=2) for p in patches]
        motion = abs(samples[1] - samples[0]) + abs(samples[2] - samples[1])
        # Discount global exposure changes and favor the center when still.
        activity = np.maximum(0, motion - np.median(motion) - 3).mean(axis=1)
        size = min(len(activity), max(1, round(crop_h / 4)))
        energy = np.convolve(activity, np.ones(size), mode="valid")
        best = np.flatnonzero(energy >= energy.max() * 0.98)
        y = round(float(best[np.argmin(abs(best - (len(energy) - 1) / 2))]) * 4)
        y = min(y, short - crop_h)
        strips.append(
            [
                p[y : y + crop_h].swapaxes(0, 1) if portrait else p[y : y + crop_h]
                for p in patches
            ]
        )
    return [np.concatenate(pair, axis=1) for pair in zip(*strips)]


def jpeg_image(rgb, max_width):
    height, width = rgb.shape[:2]
    jpeg = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-i",
            "-",
            "-frames:v",
            "1",
            "-vf",
            f"scale='min({max_width},iw)':-2",
            "-threads",
            "1",
            "-q:v",
            "4",
            "-c:v",
            "mjpeg",
            "-f",
            "image2pipe",
            "-",
        ],
        input=rgb.tobytes(),
        stdout=subprocess.PIPE,
        timeout=30,
        check=True,
    ).stdout
    if not jpeg.startswith(b"\xff\xd8"):
        raise ValueError("Missing encoded review image")
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
        },
    }


def attack_frames(video, seconds, at):
    # For the last decoded video frame the audio duration can extend slightly
    # beyond the picture. Retry earlier timestamps only when a frame is missing.
    frames, times = [], []
    for offset in (-0.12, 0, 0.14):
        target = min(max(0, seconds - 0.04), max(0, at + offset))
        for retreat in (0, 0.1, 0.3):
            timestamp = max(0, target - retreat)
            try:
                frame = rgb_frame(video, timestamp)
                break
            except ValueError:
                if retreat == 0.3:
                    raise
        frames.append(frame)
        times.append(round(timestamp, 4))
    return times, frames

"""Basic Pitch ONNX detection and guitar attack filtering."""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pretty_midi
from .common import save_json


def detect_pitches(video, low_pitch, high_pitch, cache):
    import soundfile as sf
    import basic_pitch
    from basic_pitch.inference import predict
    from basic_pitch.note_creation import model_frames_to_time

    key = hashlib.sha256(
        repr(
            (
                video.name,
                video.stat().st_size,
                video.stat().st_mtime_ns,
                low_pitch,
                high_pitch,
            )
        ).encode()
        + Path(__file__).read_bytes()
    ).hexdigest()
    cached = cache / ("detection-" + key[:16] + ".json")
    if cached.exists():
        return json.loads(cached.read_text())
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        wav = Path(tmp) / "mono.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(video),
                "-vn",
                "-af",
                "aresample=async=1:first_pts=0",
                "-ac",
                "1",
                "-ar",
                "22050",
                str(wav),
            ],
            check=True,
        )
        audio, sr = sf.read(wav)
        model = next(Path(basic_pitch.__file__).parent.rglob("nmp.onnx"))
        matrix, _, raw = predict(
            wav,
            model,
            onset_threshold=0.46,
            frame_threshold=0.28,
            minimum_note_length=72,
            minimum_frequency=pretty_midi.note_number_to_hz(low_pitch - 0.5),
            maximum_frequency=pretty_midi.note_number_to_hz(high_pitch + 0.5),
        )
    ts = model_frames_to_time(len(matrix["note"]))
    kept, last, kernels = [], {}, {}

    def fundamental(t, pitch):
        if pitch not in kernels:
            frequency = pretty_midi.note_number_to_hz(pitch)
            length = round(sr * min(0.15, max(0.065, 18 / frequency)))
            kernels[pitch] = (
                np.hanning(length)
                * np.exp(-2j * np.pi * frequency * np.arange(length) / sr)
                * 4
                / length
            )
        kernel = kernels[pitch]
        left = round(t * sr) - len(kernel) // 2
        lo, hi = max(0, left), min(len(audio), left + len(kernel))
        if hi <= lo:
            return 0.0
        return abs(np.dot(audio[lo:hi], kernel[lo - left : hi - left]))

    rows = []
    for t, end, pitch, amplitude, _ in sorted(raw, key=lambda n: (n[0], n[2])):
        t, end, p, a = float(t), float(end), int(pitch), float(amplitude)
        i = min(len(ts) - 1, np.searchsorted(ts, t))
        col = p - 21
        if not (low_pitch <= p <= high_pitch and 0 <= col < matrix["note"].shape[1]):
            continue
        curve = matrix["note"][:, col]
        pre = curve[max(0, i - 6) : max(0, i - 2)]
        rise = float(curve[i : i + 8].max()) - (float(pre.min()) if len(pre) else 0)
        onset = float(matrix["onset"][i, col])
        before = np.median([fundamental(t + d, p) for d in (-0.077, -0.054, -0.033)])
        after = np.median([fundamental(t + d, p) for d in (0.027, 0.047, 0.068)])
        db = 20 * np.log10((after + 0.0007) / (before + 0.0007))
        rows.append((t, end, p, a, rise, onset, db))
    starts = np.array([r[0] for r in rows])
    for t, end, p, a, rise, onset, db in rows:
        lo, hi = starts.searchsorted((t - 0.037, t + 0.037))
        # A weak simultaneous octave/fifth often belongs to the bass note's spectrum.
        harmonic = any(
            p - low in (12, 19, 24, 28, 31) and amp > a + 0.14 and growth > 0.2
            for _, _, low, amp, growth, _, _ in rows[lo:hi]
        )
        plucked = (
            (rise > 0.18 and onset > 0.54)
            or (rise > 0.10 and db > 3)
            or (onset > 0.55 and db > 8)
        )
        audible = a >= 0.37 or (a >= 0.25 and rise > 0.20 and onset > 0.64 and db > 4)
        if not (plucked and audible and (not harmonic or a >= 0.46)):
            old = last.get(p)
            if old and abs(t - old["end"]) < 0.045 and rise < 0.2:
                old["end"] = max(old["end"], round(end, 5))
            continue
        n = dict(
            start=round(max(0, t), 5),
            end=round(end, 5),
            pitch=p,
            strength=round(a, 3),
            velocity=max(1, min(127, round(30 + 80 * a))),
        )
        if n["end"] > n["start"]:
            last[p] = n
            kept.append(n)
    save_json(cached, kept)
    return kept

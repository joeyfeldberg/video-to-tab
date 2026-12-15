"""Local GAPS guitar transcription with Riley's published high-resolution decoder.

The pinned ONNX conversion is from baroned/musicnote-ondevice-models revision
fb6a270d0492862389958c898d7def780ad6ccff, using Riley's
guitar-gaps-paper-version-12200_iterations.pth. Decoding follows
xavriley/piano_transcription_inference revision 7568dc7f78b625e40cf9776e2806d164006610e3.
"""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryFile
from threading import Lock

import numpy as np
import onnxruntime as ort
import soundfile as sf
import soxr

from ..media import CONTEXT_FILE, CONTEXT_POLICY, CONTEXT_RATE, CONTEXT_SAMPLES, clip_context_enabled
from .common import save_json


WEIGHTS = {
    "guitar_crnn.onnx": "8c3d54228e834e7ee72ea04c43babb106cc0bd9f1ca7315a1e6c46b67d43ae14",
    "guitar_crnn.onnx.data": "a9eb1e2b466230102b1ada67ea7b13da5644d4aec213475899ecc9deac8ce484",
}
HEADS = ["reg_onset_output", "reg_offset_output", "frame_output", "velocity_output"]
SAMPLE_RATE = 16000
SEGMENT_SAMPLES = 10 * SAMPLE_RATE
FRAMES_PER_SECOND = 100
SESSION_LOCK = Lock()


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _weights_identity(directory):
    identity = []
    for name in WEIGHTS:
        stat = (directory / name).stat()
        identity.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns))
    return tuple(identity)


@lru_cache(maxsize=4)
def _verified(directory, identity):
    # Including the file identity in this cache key forces a rehash after replacement.
    for name, expected in WEIGHTS.items():
        if _sha256(directory / name) != expected:
            raise ValueError(f"GAPS model checksum mismatch for {directory / name}.")
    if _weights_identity(directory) != identity:
        raise ValueError("The GAPS model files changed during verification.")
    return identity


def model_available(model_dir):
    """Return whether both pinned weight files are present and verified."""
    directory = Path(model_dir).resolve()
    try:
        _verified(directory, _weights_identity(directory))
    except (OSError, ValueError):
        return False
    return True


@lru_cache(maxsize=1)
def _session(directory, identity):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(directory / "guitar_crnn.onnx"), options, providers=["CPUExecutionProvider"]
    )
    if _weights_identity(directory) != identity:
        raise ValueError("The GAPS model files changed while loading the inference session.")
    return session


def _waveform(video, cache):
    # Preserve the presentation clock and source channels before applying the
    # reference mono average and high-quality 16 kHz resampling.
    with TemporaryFile(dir=cache) as decoded:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-vn", "-af",
             "aresample=async=1:first_pts=0", "-c:a", "pcm_f32le", "-f", "wav", "-"],
            check=True, stdout=decoded,
        )
        decoded.seek(0)
        data, rate = sf.read(decoded, dtype="float32", always_2d=True)
    signal = data.mean(axis=1)
    if rate != SAMPLE_RATE and len(signal):
        expected = int(np.ceil(len(signal) * SAMPLE_RATE / rate))
        signal = soxr.resample(signal, rate, SAMPLE_RATE, quality="HQ")
        signal = np.pad(signal[:expected], (0, max(0, expected - len(signal))))
    return signal


def _activations(session, signal, storage):
    segments = (len(signal) + SEGMENT_SAMPLES - 1) // SEGMENT_SAMPLES
    window_count = 2 * segments - 1
    frame_count = 1001 if window_count == 1 else segments * 1000
    # Store long performances on disk. Each pitch's time series is contiguous
    # for peak finding without a second in-memory copy of the spectrograms.
    curves = np.memmap(storage, dtype="float32", mode="w+", shape=(4, 88, frame_count))
    written = 0
    for i in range(window_count):
        left = i * SEGMENT_SAMPLES // 2
        batch = signal[left : left + SEGMENT_SAMPLES]
        if len(batch) < SEGMENT_SAMPLES:
            batch = np.pad(batch, (0, SEGMENT_SAMPLES - len(batch)))
        heads = session.run(HEADS, {"waveform": batch[None, :]})
        # Half-overlapping ten-second windows contribute their middle five
        # seconds, plus the unshared beginning and end of the clip.
        lo = 0 if i == 0 else 250
        hi = 1001 if window_count == 1 else (1000 if i == window_count - 1 else 750)
        for index, head in enumerate(heads):
            curves[index, :, written : written + hi - lo] = head[0, lo:hi].T
        written += hi - lo
    return curves


def _peaks(curve, neighbors):
    windows = np.lib.stride_tricks.sliding_window_view(curve, 2 * neighbors + 1)
    rises = (np.diff(windows[:, :neighbors + 1], axis=1) >= 0).all(axis=1)
    falls = (np.diff(windows[:, neighbors:], axis=1) <= 0).all(axis=1)
    peaks = np.flatnonzero((windows[:, neighbors] > .3) & rises & falls) + neighbors
    left, mid, right = curve[peaks - 1], curve[peaks], curve[peaks + 1]
    denominator = 2 * (mid - np.minimum(left, right))
    shifts = np.zeros_like(curve, subok=False)
    shifts[peaks] = np.divide(right - left, denominator, out=np.zeros_like(mid), where=denominator != 0)
    return peaks, shifts


def _decode_pitch(curves, pitch):
    onset, offset, frame, velocity = curves
    starts, onset_shifts = _peaks(onset, 2)
    ends, offset_shifts = _peaks(offset, 4)
    quiet = np.flatnonzero(frame <= .1)
    for index, start in enumerate(starts):
        following = starts[index + 1] if index + 1 < len(starts) else len(frame)
        last = min(start + 600, len(frame) - 1)
        quiet_index = quiet.searchsorted(start, side="right")
        disappear = quiet[quiet_index] if quiet_index < len(quiet) else len(frame)
        if following <= min(last, disappear):
            # Consecutive plucks close the preceding note one frame earlier.
            end, shift = following - 1, 0.0
        else:
            end = min(last, disappear)
            if disappear <= last:
                offset_index = ends.searchsorted(start, side="right")
                if offset_index < len(ends):
                    first = ends[offset_index]
                    if first <= disappear and first - start > disappear - first:
                        end = first
            shift = offset_shifts[end]
        yield {
            "start": float(np.float32((start + onset_shifts[start]) / FRAMES_PER_SECOND)),
            "end": float(np.float32((end + shift) / FRAMES_PER_SECOND)),
            "pitch": pitch,
            "strength": float(onset[start]),
            "velocity": max(1, min(127, int(velocity[start] * 128))),
        }


def _verified_context(video, digest, prepared):
    """Use only the staged local samples. Never reopen a path from prepare.json."""
    if not prepared or not clip_context_enabled():
        return None, None
    info = prepared.get("audio_context")
    start = prepared["clip"]["start"]
    if (
        not isinstance(info, dict)
        or info.get("policy") != CONTEXT_POLICY
        or prepared["source"]["kind"] != "file"
        or info.get("video_sha256") != digest
        or info.get("start") != start
        or start < CONTEXT_SAMPLES / SAMPLE_RATE
        or info.get("samples") != CONTEXT_SAMPLES
        or info.get("sample_rate") != SAMPLE_RATE
        or CONTEXT_RATE != SAMPLE_RATE
    ):
        return None, None
    path = video.parent / CONTEXT_FILE
    try:
        if path.is_symlink() or not path.is_file():
            return None, None
        with path.open("rb") as stream:
            data = stream.read(CONTEXT_SAMPLES * 4 + 1)
    except OSError:
        return None, None
    if len(data) != CONTEXT_SAMPLES * 4 or hashlib.sha256(data).hexdigest() != info.get("sha256"):
        return None, None
    samples = np.frombuffer(data, dtype="<f4")
    if not np.isfinite(samples).all():
        return None, None
    return samples, info


def _opening_notes(session, signal, prior, curves, notes, pitches):
    """Recover only attacks missing the decoder's left neighbors at a real trim."""
    paired = {n["pitch"] for n in notes if n["start"] <= .110}
    supported = [
        pitch for pitch in pitches
        if pitch not in paired and curves[0, pitch - 21, :6].max() > .1
        and curves[2, pitch - 21, :10].max() > .1
    ]
    if not supported:
        return []
    window = np.zeros(SEGMENT_SAMPLES, dtype="float32")
    window[:len(prior)] = prior
    first = signal[:SEGMENT_SAMPLES - len(prior)]
    window[len(prior):len(prior) + len(first)] = first
    heads = session.run(HEADS, {"waveform": window[None, :]})
    shift = len(prior) / SAMPLE_RATE
    added = []
    for pitch in supported:
        series = [head[0, :, pitch - 21] for head in heads]
        for note in _decode_pitch(series, pitch):
            start, end = note["start"] - shift, note["end"] - shift
            # A negative onset belongs to a note already ringing at the cut.
            if 0 <= start <= .050 and end > start:
                added.append({**note, "start": start, "end": end})
                break
    return added


def detect_pitches(video, low_pitch, high_pitch, cache, model_dir):
    return detect_with_context(video, low_pitch, high_pitch, cache, model_dir, None)[0]


def detect_with_context(video, low_pitch, high_pitch, cache, model_dir, prepared):
    """Return detected notes in the inclusive sounding-MIDI range.

    Reuse a verified CPU model within the process. Persist the same note-list
    format as the Basic Pitch detector, under a separate cache key.
    """
    video, cache, directory = Path(video), Path(cache), Path(model_dir).resolve()
    identity = _verified(directory, _weights_identity(directory))
    video_digest = _sha256(video)
    prior, context = _verified_context(video, video_digest, prepared)
    key = [video_digest, low_pitch, high_pitch, WEIGHTS, _sha256(Path(__file__)), context]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"detection-gaps-{digest[:24]}.json"
    if path.is_file():
        try:
            return json.loads(path.read_text()), context
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass  # Recompute an unreadable artifact using the verified weights.
    signal = _waveform(video, cache)
    notes = []
    if len(signal):
        with SESSION_LOCK:
            session = _session(directory, identity)
        with TemporaryFile(dir=cache) as storage:
            curves = _activations(session, signal, storage)
            pitches = range(max(21, low_pitch), min(108, high_pitch) + 1)
            for pitch in pitches:
                notes.extend(_decode_pitch(curves[:, pitch - 21], pitch))
            if prior is not None:
                notes.extend(_opening_notes(session, signal, prior, curves, notes, pitches))
            del curves
    notes = sorted((n for n in notes if n["end"] > n["start"]), key=lambda n: (n["start"], n["pitch"]))
    save_json(path, notes)
    return notes, context

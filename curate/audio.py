"""Decoding and measuring audio. Every stage works on 16 kHz mono float32 per channel.

ffmpeg decodes any input (WAVE_FORMAT_EXTENSIBLE, 24-bit, 44.1/48 kHz), so the pipeline never
depends on what the recorder wrote in the header. What the header says and what the audio holds
are recorded separately: most of the sample's "48 kHz" files carry telephone-band speech.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class BadAudio(ValueError):
    """A file ffmpeg cannot read as audio; ingest skips it with this message."""


@dataclass(frozen=True)
class Probe:
    codec: str
    sample_rate: int
    channels: int
    bits: int
    duration_s: float


def probe(path: Path) -> Probe:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ],
        capture_output=True,
    )
    if proc.returncode != 0:
        first = proc.stderr.decode("utf-8", "replace").strip().splitlines()[:1]
        raise BadAudio(first[0] if first else "ffprobe cannot read it")
    data = json.loads(proc.stdout.decode("utf-8", "replace"))
    stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if stream is None:
        raise BadAudio("no audio stream")
    duration = float(data.get("format", {}).get("duration") or 0)
    if duration <= 0:
        raise BadAudio("zero length")
    bits = int(stream.get("bits_per_sample") or stream.get("bits_per_raw_sample") or 0)
    return Probe(
        codec=stream["codec_name"],
        sample_rate=int(stream["sample_rate"]),
        channels=int(stream["channels"]),
        bits=bits,
        duration_s=duration,
    )


def decode(
    path: Path, rate: int | None = None, channels: int | None = None, max_s: float | None = None
) -> np.ndarray:
    """Samples as float32, shape (frames, channels); resampled to `rate` if given."""
    info = probe(path)
    ch = channels or info.channels
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", str(ch)]
    if max_s:
        cmd += ["-t", str(max_s)]
    if rate:
        cmd += ["-ar", str(rate)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        first = proc.stderr.decode("utf-8", "replace").strip().splitlines()[:1]
        raise BadAudio(first[0] if first else "ffmpeg cannot decode it")
    x = np.frombuffer(bytearray(proc.stdout), "<f4").reshape(-1, ch)
    if len(x) == 0:
        raise BadAudio("no samples")
    return x


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def effective_bandwidth_hz(x: np.ndarray, rate: int, energy: float = 0.995) -> float:
    """The frequency below which `energy` of the signal's power lies (mono, any length)."""
    n = 2048
    if len(x) < n:
        return float(rate / 2)
    frames = x[: len(x) // n * n].reshape(-1, n) * np.hanning(n)
    power = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(axis=0)
    hz = np.fft.rfftfreq(n, 1 / rate)
    power[hz < 80] = 0  # DC and hum say nothing about bandwidth
    cum = np.cumsum(power) / max(power.sum(), 1e-12)
    return float(hz[min(np.searchsorted(cum, energy), len(hz) - 1)])


def frame_db(x: np.ndarray, rate: int, hop_s: float = 0.03) -> np.ndarray:
    hop = max(1, int(rate * hop_s))
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    if not len(frames):
        return np.array([-200.0])
    return 20 * np.log10(np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)) + 1e-10)


@dataclass(frozen=True)
class Quality:
    snr_db: float  # loud speech frames (p95) over the noise floor (p10)
    clipped_share: float
    digital_silence_share: float
    rms_dbfs: float


def quality(x: np.ndarray, rate: int, digital_silence_dbfs: float = -120) -> Quality:
    db = frame_db(x, rate)
    return Quality(
        snr_db=float(np.percentile(db, 95) - max(np.percentile(db, 10), -100)),
        clipped_share=float((np.abs(x) >= 0.999).mean()) if len(x) else 0.0,
        digital_silence_share=float((db < digital_silence_dbfs).mean()),
        rms_dbfs=float(20 * np.log10(np.sqrt((x.astype(np.float64) ** 2).mean()) + 1e-10)),
    )


def write_wav(path: Path, x: np.ndarray, rate: int) -> None:
    """16-bit PCM mono WAV, written atomically."""
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), np.clip(x, -1, 1), rate, subtype="PCM_16")
    tmp.replace(path)

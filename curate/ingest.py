"""Stage 1, ingest: fingerprint every source and describe what it really contains.

For each audio file: its SHA-256 (the root of every ID downstream), what the header claims
(rate, channels, bit depth), what the audio holds (effective bandwidth, so 8 kHz telephony saved
at 48 kHz is called narrowband), per-channel quality, and its layout:

- `precut`: already one utterance (short clip); it is trimmed, not re-segmented.
- `dual_channel`: stereo with one speaker per channel (channels uncorrelated, each dominant part
  of the time). Each channel is its own speaker: no diarization needed, overlap is harmless.
- `mono_mix`: everyone on one channel. Needs diarization and overlap detection.

The decoded 16 kHz audio is cached per source, so later stages never decode twice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import audio
from .common import write_jsonl

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"}


def stereo_layout(x: np.ndarray, rate: int) -> dict[str, float]:
    """How two channels relate: correlation, and how often each is clearly the louder."""
    left, right = x[:, 0], x[:, 1]
    corr = float(np.corrcoef(left, right)[0, 1]) if left.std() and right.std() else 1.0
    el, er = audio.frame_db(left, rate), audio.frame_db(right, rate)
    active = (el > np.percentile(el, 10) + 10) | (er > np.percentile(er, 10) + 10)
    if not active.any():
        return {"lr_corr": corr, "left_dominant": 0.0, "right_dominant": 0.0}
    return {
        "lr_corr": corr,
        "left_dominant": float(((el - er) > 6)[active].mean()),
        "right_dominant": float(((er - el) > 6)[active].mean()),
    }


def classify_layout(info: audio.Probe, stereo: dict[str, float] | None, cfg: dict) -> str:
    if info.duration_s <= cfg["segment"]["precut_max_s"]:
        return "precut"
    if info.channels == 2 and stereo is not None:
        separate = abs(stereo["lr_corr"]) < 0.3
        both_talk = min(stereo["left_dominant"], stereo["right_dominant"]) > 0.15
        if separate and both_talk:
            return "dual_channel"
    return "mono_mix"


def ingest(src: Path, work: Path, cfg: dict) -> list[dict[str, Any]]:
    rate = cfg["audio"]["work_rate"]
    cache = work / "audio16k"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    if not src.is_dir():
        raise SystemExit(f"--src {src} is not a folder")
    files = sorted(
        p
        for p in src.rglob("*")
        if p.suffix.lower() in AUDIO_EXT and p.is_file() and not p.name.startswith("._")
    )
    if not files:
        raise SystemExit(f"no audio files ({', '.join(sorted(AUDIO_EXT))}) under {src}")
    seen: dict[str, str] = {}
    skipped = 0
    for path in files:
        try:
            row = ingest_one(path, cache, rate, cfg, seen)
        except audio.BadAudio as exc:
            skipped += 1
            print(f"ingest {path.name}: skipped, {exc}", flush=True)
            continue
        if row is not None:
            rows.append(row)
    if not rows:
        raise SystemExit(f"none of the {len(files)} files under {src} could be read as audio")
    if skipped:
        print(f"ingest: {skipped} unreadable file(s) skipped", flush=True)
    write_jsonl(work / "sources.jsonl", rows)
    return rows


def ingest_one(
    path: Path, cache: Path, rate: int, cfg: dict, seen: dict[str, str]
) -> dict[str, Any] | None:
    sha = audio.sha256(path)
    if sha in seen:  # byte-identical copy: same audio, would duplicate every segment
        print(f"ingest {path.name}: duplicate of {seen[sha]}, skipped", flush=True)
        return None
    seen[sha] = path.name
    info = audio.probe(path)
    x = audio.decode(path, rate=rate)  # keeps every channel
    np.save(cache / f"{sha[:16]}.npy", x)
    # Bandwidth at the file's own rate (first 120 s), mono: the 16 kHz copy would hide it.
    native = audio.decode(path, channels=1, max_s=120)[:, 0]
    edge = audio.effective_bandwidth_hz(native, info.sample_rate)
    stereo = stereo_layout(x, rate) if x.shape[1] == 2 else None
    layout = classify_layout(info, stereo, cfg)
    q = [
        audio.quality(x[:, c], rate, cfg["audio"]["digital_silence_dbfs"])
        for c in range(x.shape[1])
    ]
    row = {
        "source_id": sha[:16],
        "source_sha256": sha,
        "source_file": path.name,
        "duration_s": round(info.duration_s, 3),
        "file_sample_rate": info.sample_rate,
        "file_channels": info.channels,
        "file_bits": info.bits,
        "codec": info.codec,
        "effective_bandwidth_hz": round(edge),
        "narrowband": edge < cfg["audio"]["narrowband_edge_hz"],
        "layout": layout,
        "stereo": {k: round(v, 3) for k, v in stereo.items()} if stereo else None,
        "channel_quality": [{k: round(v, 4) for k, v in vars(cq).items()} for cq in q],
    }
    print(
        f"ingest {path.name}: {layout}, {info.duration_s / 60:.1f} min, "
        f"{info.sample_rate} Hz x{info.channels}, real band {edge:.0f} Hz",
        flush=True,
    )
    return row

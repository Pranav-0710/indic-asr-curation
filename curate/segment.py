"""Stage 2, segment: cut every source into single-speaker utterances of 1-20 s.

Everything is reduced to three per-frame (10 ms) tracks, then one pure function cuts them:
- `speech`: Silero VAD.
- `speaker`: who is talking, -1 for nobody.
   * dual_channel: the channel is the speaker; a frame where the other channel is clearly louder
     is that speaker's bleed, not speech here.
   * mono_mix: pyannote 3.1 diarization.
   * precut: the clip is one speaker by construction.
- `overlap`: two people at once (pyannote's overlap timeline). Overlapped frames are cut out of
  segments: a transcript of two voices cannot be a single-speaker training label.

The cut (`cut_segments`): runs of one speaker's speech, merged across short pauses, split at the
longest internal pause when over `max_s`, dropped when under `min_s`, padded without reaching
into another speaker's speech.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import audio
from .common import segment_id, write_jsonl

FRAME_S = 0.01


@dataclass(frozen=True)
class Cut:
    speaker: int
    start: int  # frame index, inclusive
    end: int    # frame index, exclusive
    hard_cut: bool = False


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of each run of True."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2], edges[1::2], strict=True))


def cut_segments(speaker: np.ndarray, speech: np.ndarray, overlap: np.ndarray,
                 min_s: float, max_s: float, merge_gap_s: float, pad_s: float) -> list[Cut]:
    """Single-speaker segments from per-frame tracks. Pure: no audio, no models."""
    n = len(speaker)
    active = speech & (speaker >= 0) & ~overlap
    owner = np.where(active, speaker, -1)
    cuts: list[Cut] = []
    for spk in sorted(set(owner[owner >= 0].tolist())):
        mine = owner == spk
        others = (owner >= 0) & ~mine
        runs = _runs(mine)
        merged: list[list[int]] = []
        for s, e in runs:
            if merged:
                ps, pe = merged[-1]
                gap_ok = (s - pe) * FRAME_S < merge_gap_s
                if gap_ok and not others[pe:s].any() and not overlap[pe:s].any():
                    merged[-1][1] = e
                    continue
            merged.append([s, e])
        for s, e in merged:
            for a, b, hard in _split(mine, s, e, int(max_s / FRAME_S)):
                if (b - a) * FRAME_S < min_s:
                    continue
                cuts.append(Cut(spk, a, b, hard))
    pad = int(pad_s / FRAME_S)
    padded = []
    for c in sorted(cuts, key=lambda c: (c.start, c.speaker)):
        theirs = (owner >= 0) & (owner != c.speaker)
        a = c.start
        while a > max(0, c.start - pad) and not theirs[a - 1] and not overlap[a - 1]:
            a -= 1
        b = c.end
        while b < min(n, c.end + pad) and not theirs[b] and not overlap[b]:
            b += 1
        padded.append(Cut(c.speaker, a, b, c.hard_cut))
    return padded


def _split(mine: np.ndarray, s: int, e: int, max_len: int) -> list[tuple[int, int, bool]]:
    """Split [s, e) at its longest internal pause until every piece fits max_len."""
    if e - s <= max_len:
        return [(s, e, False)]
    gaps = [(b - a, a, b) for a, b in _runs(~mine[s:e]) if a > 0 and b < e - s]
    if gaps:
        middle = (e - s) / 2
        # Longest pause; ties go to the one nearest the middle, for balanced pieces.
        _, a, b = max(gaps, key=lambda g: (g[0], -abs((g[1] + g[2]) / 2 - middle)))
        return _split(mine, s, s + a, max_len) + _split(mine, s + b, e, max_len)
    return [(s, s + max_len, True)] + _split(mine, s + max_len, e, max_len)


def to_frames(intervals: list[tuple[float, float]], n: int) -> np.ndarray:
    mask = np.zeros(n, bool)
    for a, b in intervals:
        mask[int(a / FRAME_S): int(np.ceil(b / FRAME_S))] = True
    return mask


class Vad:
    def __init__(self, threshold: float) -> None:
        from silero_vad import load_silero_vad

        self.model = load_silero_vad()
        self.threshold = threshold

    def frames(self, x: np.ndarray, rate: int) -> np.ndarray:
        import torch
        from silero_vad import get_speech_timestamps

        stamps = get_speech_timestamps(
            torch.from_numpy(x), self.model, threshold=self.threshold, sampling_rate=rate,
            min_speech_duration_ms=200, min_silence_duration_ms=150, speech_pad_ms=0,
            return_seconds=True,
        )
        return to_frames([(t["start"], t["end"]) for t in stamps], int(len(x) / rate / FRAME_S))


class Diarizer:
    def __init__(self, step_s: float | None = None) -> None:
        import torch
        from pyannote.audio import Pipeline

        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1", use_auth_token=os.environ["HF_TOKEN"]
        )
        self.pipeline.to(torch.device("cpu"))
        if step_s:
            self.pipeline._segmentation.step = step_s

    def tracks(self, x: np.ndarray, rate: int, n: int) -> tuple[np.ndarray, np.ndarray, int]:
        import torch

        started = time.perf_counter()
        seen: set[str] = set()

        def hook(step: str, _artifact, file=None, total=None, completed=None) -> None:
            if total is not None and completed == total and step not in seen:
                seen.add(step)
                print(f"  diarize {step}: {time.perf_counter() - started:.0f} s", flush=True)

        result = self.pipeline({"waveform": torch.from_numpy(x)[None], "sample_rate": rate},
                               hook=hook)
        labels = {label: i for i, label in enumerate(result.labels())}
        speaker = np.full(n, -1, int)
        count = np.zeros(n, int)
        for turn, _, label in result.itertracks(yield_label=True):
            a, b = int(turn.start / FRAME_S), int(np.ceil(turn.end / FRAME_S))
            speaker[a:b] = labels[label]
            count[a:b] += 1
        return speaker, count >= 2, len(labels)


def dual_channel_tracks(x: np.ndarray, rate: int, vad: Vad, bleed_db: float, n: int):
    """Per channel: (speaker track, speech mask, cross-talk mask) with bleed removed."""
    db = [np.repeat(audio.frame_db(x[:, c], rate, FRAME_S), 1)[:n] for c in range(2)]
    db = [np.pad(d, (0, max(0, n - len(d))), constant_values=-200) for d in db]
    speech = [vad.frames(x[:, c], rate)[:n] for c in range(2)]
    speech = [np.pad(s, (0, max(0, n - len(s)))) for s in speech]
    own = [speech[c] & ~((db[1 - c] - db[c]) > bleed_db) for c in range(2)]
    both = own[0] & own[1]
    return own, both


def segment_source(src: dict[str, Any], work: Path, cfg: dict, vad: Vad,
                   diarizer: Diarizer | None) -> list[dict[str, Any]]:
    rate = cfg["audio"]["work_rate"]
    sc = cfg["segment"]
    x = np.load(work / "audio16k" / f"{src['source_id']}.npy")
    n = int(len(x) / rate / FRAME_S)
    layout = src["layout"]
    plans: list[tuple[int, Cut, np.ndarray, np.ndarray, np.ndarray]] = []
    n_speakers = 1
    if layout == "dual_channel":
        own, both = dual_channel_tracks(x, rate, vad, sc["bleed_db"], n)
        for c in range(2):
            spk = np.where(own[c], c, -1)
            for cut in cut_segments(spk, own[c], np.zeros(n, bool), sc["min_s"], sc["max_s"],
                                    sc["merge_gap_s"], sc["pad_s"]):
                plans.append((c, cut, own[c], np.zeros(n, bool), both))
        n_speakers = 2
    elif layout == "mono_mix":
        mono = x.mean(axis=1)
        speech = vad.frames(mono, rate)[:n]
        speech = np.pad(speech, (0, n - len(speech)))
        assert diarizer is not None
        spk, overlap, n_speakers = diarizer.tracks(mono, rate, n)
        for cut in cut_segments(spk, speech, overlap, sc["min_s"], sc["max_s"],
                                sc["merge_gap_s"], sc["pad_s"]):
            plans.append((0, cut, speech, overlap, overlap))
    else:  # precut: one utterance, trimmed to its speech; validation judges it, even if tiny
        mono = x.mean(axis=1)
        speech = vad.frames(mono, rate)[:n]
        speech = np.pad(speech, (0, max(0, n - len(speech))))
        idx = np.flatnonzero(speech)
        pad = int(sc["pad_s"] / FRAME_S)
        a, b = (max(0, idx[0] - pad), min(n, idx[-1] + 1 + pad)) if len(idx) else (0, n)
        plans.append((0, Cut(0, a, max(b, a + 1)), speech, np.zeros(n, bool),
                      np.zeros(n, bool)))

    rows = []
    seg_dir = work / "segments"
    for channel, cut, speech, overlap, crosstalk in plans:
        start_s, end_s = cut.start * FRAME_S, cut.end * FRAME_S
        source_channel = channel if layout == "dual_channel" else None
        y = (x[:, channel] if layout == "dual_channel" else x.mean(axis=1))[
            int(start_s * rate): int(end_s * rate)]
        q = audio.quality(y, rate, cfg["audio"]["digital_silence_dbfs"])
        span = slice(cut.start, cut.end)
        sid = segment_id(src["source_sha256"], channel, start_s, end_s)
        audio.write_wav(seg_dir / f"{sid}.wav", y, rate)
        edge = max(1, int(0.05 / FRAME_S))
        rows.append({
            "segment_id": sid,
            "source_id": src["source_id"],
            "source_file": src["source_file"],
            "layout": layout,
            "channel": source_channel,
            "speaker_local": f"{src['source_id']}:spk{cut.speaker}",
            "start_s": round(start_s, 2),
            "end_s": round(end_s, 2),
            "duration_s": round(end_s - start_s, 2),
            "speech_ratio": round(float(speech[span].mean()), 3) if cut.end > cut.start else 0.0,
            "overlap_ratio": round(float(overlap[span].mean()), 3) if layout == "mono_mix" else 0.0,
            "crosstalk_ratio": round(float(crosstalk[span].mean()), 3)
            if layout == "dual_channel" else None,
            "snr_db": round(q.snr_db, 1),
            "clipped_share": round(q.clipped_share, 5),
            "digital_silence_share": round(q.digital_silence_share, 3),
            "rms_dbfs": round(q.rms_dbfs, 1),
            "hard_cut": cut.hard_cut,
            "speech_at_edges": bool(speech[cut.start: cut.start + edge].all()
                                    or speech[max(cut.start, cut.end - edge): cut.end].all()),
            "speakers_in_source": n_speakers,
            "narrowband": src["narrowband"],
            "effective_bandwidth_hz": src["effective_bandwidth_hz"],
            "file_sample_rate": src["file_sample_rate"],
        })
    return rows


def segment_all(sources: list[dict[str, Any]], work: Path, cfg: dict) -> list[dict[str, Any]]:
    vad = Vad(cfg["segment"]["vad_threshold"])
    needs_diarizer = any(s["layout"] == "mono_mix" for s in sources)
    diarizer = Diarizer(cfg["segment"]["diar_step_s"]) if needs_diarizer else None
    rows: list[dict[str, Any]] = []
    for src in sources:
        got = segment_source(src, work, cfg, vad, diarizer)
        print(f"segment {src['source_file']}: {src['layout']}, {len(got)} segments, "
              f"{sum(r['duration_s'] for r in got) / 60:.1f} min kept", flush=True)
        rows.extend(got)
    write_jsonl(work / "segments.jsonl", rows)
    return rows

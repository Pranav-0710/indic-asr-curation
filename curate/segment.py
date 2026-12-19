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
import shutil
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
    end: int  # frame index, exclusive
    hard_cut: bool = False


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of each run of True."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2], edges[1::2], strict=True))


def cut_segments(
    speaker: np.ndarray,
    speech: np.ndarray,
    overlap: np.ndarray,
    min_s: float,
    max_s: float,
    merge_gap_s: float,
    pad_s: float,
) -> list[Cut]:
    """Single-speaker segments from per-frame tracks. Pure: no audio, no models.

    Padding never reaches into any speech outside the cut (another speaker's, or the same
    speaker's neighbouring piece) nor into overlap, so a clip holds no words its transcript
    lacks. Pieces are split to `max_s - 2*pad` so the padded clip still fits `max_s`.
    """
    n = len(speaker)
    active = speech & (speaker >= 0) & ~overlap
    owner = np.where(active, speaker, -1)
    pad = int(pad_s / FRAME_S)
    max_len = int(max_s / FRAME_S) - 2 * pad
    cuts: list[Cut] = []
    for spk in sorted(set(owner[owner >= 0].tolist())):
        mine = owner == spk
        others = (owner >= 0) & ~mine
        merged: list[list[int]] = []
        for s, e in _runs(mine):
            if merged:
                pe = merged[-1][1]
                gap_ok = (s - pe) * FRAME_S < merge_gap_s
                if gap_ok and not others[pe:s].any() and not overlap[pe:s].any():
                    merged[-1][1] = e
                    continue
            merged.append([s, e])
        for s, e in merged:
            for a, b in _split(mine, s, e, max_len):
                if (b - a) * FRAME_S < min_s:
                    continue
                # A piece that starts or ends against this speaker's speech was cut mid-word.
                hard = bool((a > 0 and mine[a - 1]) or (b < n and mine[b]))
                cuts.append(Cut(spk, a, b, hard))
    blocked = (owner >= 0) | overlap
    ordered = sorted(cuts, key=lambda c: (c.start, c.speaker))
    padded: list[Cut] = []
    for i, c in enumerate(ordered):
        # Clips never overlap: a pause between two pieces is shared at its midpoint.
        lo = max(0, c.start - pad)
        if padded:
            lo = max(lo, padded[-1].end, (ordered[i - 1].end + c.start + 1) // 2)
        hi = min(n, c.end + pad)
        if i + 1 < len(ordered):
            hi = min(hi, (c.end + ordered[i + 1].start) // 2)
        a = c.start
        while a > lo and not blocked[a - 1]:
            a -= 1
        b = c.end
        while b < hi and not blocked[b]:
            b += 1
        padded.append(Cut(c.speaker, a, b, c.hard_cut))
    return padded


def _split(mine: np.ndarray, s: int, e: int, max_len: int) -> list[tuple[int, int]]:
    """Split [s, e) at its longest internal pause until every piece fits max_len."""
    if e - s <= max_len:
        return [(s, e)]
    gaps = [(b - a, a, b) for a, b in _runs(~mine[s:e]) if a > 0 and b < e - s]
    if gaps:
        middle = (e - s) / 2
        # Longest pause; ties go to the one nearest the middle, for balanced pieces.
        _, a, b = max(gaps, key=lambda g: (g[0], -abs((g[1] + g[2]) / 2 - middle)))
        return _split(mine, s, s + a, max_len) + _split(mine, s + b, e, max_len)
    return [(s, s + max_len)] + _split(mine, s + max_len, e, max_len)


def to_frames(intervals: list[tuple[float, float]], n: int) -> np.ndarray:
    mask = np.zeros(n, bool)
    for a, b in intervals:
        mask[int(a / FRAME_S) : int(np.ceil(b / FRAME_S))] = True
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
            torch.from_numpy(x),
            self.model,
            threshold=self.threshold,
            sampling_rate=rate,
            min_speech_duration_ms=200,
            min_silence_duration_ms=150,
            speech_pad_ms=0,
            return_seconds=False,  # seconds come back rounded to 0.1 s; samples are exact
        )
        return to_frames(
            [(t["start"] / rate, t["end"] / rate) for t in stamps], int(len(x) / rate / FRAME_S)
        )


def turns_per_min(speaker: np.ndarray, speech: np.ndarray) -> float:
    """Speaker-label changes per minute of speech: the diarizer's health check.

    A two-party phone call changes speaker several times a minute (about 3.5-15 on the calls
    here that separated). Two labels that change less than once a minute are not two people
    taking turns but one voice split by slow drift in the channel."""
    lab = speaker[speech.astype(bool)]
    if len(lab) < 2:
        return 0.0
    return float((lab[1:] != lab[:-1]).sum()) / (len(lab) * FRAME_S / 60)


# Pinned commits: the same labels on any machine, and no silently changed model files.
PIPELINE_REVISION = "84fd25912480287da0247647c3d2b4853cb3ee5d"
SPEAKER_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"


class Diarizer:
    """Who spoke when, in a mono mix of several speakers.

    The same two-step design as pyannote 3.1, with a faster second step for CPU:
    1. pyannote's segmentation model (powerset, sliding 10 s windows) gives the number of
       people speaking in every frame: this is the **overlap** track;
    2. speaker identity: ECAPA embeddings (SpeechBrain, VoxCeleb) of 1.5 s speech windows,
       clustered over the whole call (cosine, average linkage; the number of speakers chosen
       by silhouette among 1-3). Each speech frame takes the majority label of the windows
       covering it.
    pyannote's own step 2 (embedding every speaker of every window) ran at 0.5-1x real time
    here, too slow for a CPU demo; on a GPU the full pipeline is the drop-in choice.
    """

    WIN_S, HOP_S = 1.5, 0.75

    def __init__(
        self, step_s: float | None = None, savedir: Path | None = None, drift_s: float = 120.0
    ) -> None:
        self.drift_s = drift_s
        import torch
        from pyannote.audio import Pipeline
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        token = os.environ.get("HF_TOKEN", "").strip()
        if not token or token == "...":
            raise SystemExit(
                "HF_TOKEN is not set: copy .env.example to .env, add a Hugging Face token and "
                "accept the model terms listed there (`python -m curate doctor` checks it)"
            )
        self.pipeline = Pipeline.from_pretrained(
            f"pyannote/speaker-diarization-3.1@{PIPELINE_REVISION}", use_auth_token=token
        )
        self.pipeline.to(torch.device("cpu"))
        if step_s:
            self.pipeline._segmentation.step = step_s
        self.encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            revision=SPEAKER_REVISION,
            savedir=str(savedir or Path("models/spk")),
            local_strategy=LocalStrategy.COPY,  # symlinks need admin rights on Windows
            run_opts={"device": "cpu"},
        )

    def overlap(self, x: np.ndarray, rate: int, n: int) -> np.ndarray:
        import torch

        file = {"waveform": torch.from_numpy(x)[None], "sample_rate": rate}
        segs = self.pipeline.get_segmentations(file)
        count = self.pipeline.speaker_count(
            segs, self.pipeline._segmentation.model.receptive_field, warm_up=(0.0, 0.0)
        )
        sw, data = count.sliding_window, count.data[:, 0]
        t = np.arange(n) * FRAME_S + FRAME_S / 2
        idx = np.clip(
            ((t - sw.start - sw.duration / 2) / sw.step).round().astype(int), 0, len(data) - 1
        )
        return data[idx] >= 2

    def embed(self, x: np.ndarray, rate: int, starts: list[int]) -> np.ndarray:
        import torch

        win = int(self.WIN_S * rate)
        out = []
        for i in range(0, len(starts), 64):
            batch = torch.from_numpy(np.stack([x[s : s + win] for s in starts[i : i + 64]]))
            with torch.inference_mode():
                out.append(self.encoder.encode_batch(batch)[:, 0].numpy())
        emb = np.concatenate(out)
        return emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-9)

    def tracks(
        self, x: np.ndarray, rate: int, n: int, speech: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        started = time.perf_counter()
        overlap = self.overlap(x, rate, n)
        print(f"  diarize overlap: {time.perf_counter() - started:.0f} s", flush=True)
        clean = speech & ~overlap
        win, hop = int(self.WIN_S / FRAME_S), int(self.HOP_S / FRAME_S)
        frames = [f for f in range(0, n - win, hop) if clean[f : f + win].mean() >= 0.6]
        speaker = np.full(n, -1, int)
        if len(frames) < 4:
            speaker[speech] = 0
            return speaker, overlap, 1
        emb = self.embed(x, rate, [int(f * FRAME_S * rate) for f in frames])
        labels, k = cluster(remove_drift(emb, int(self.drift_s / self.HOP_S)))
        speaker = speaker_track(labels, k, frames, win, n, speech)
        print(
            f"  diarize speakers: {k} from {len(frames)} windows, "
            f"{time.perf_counter() - started:.0f} s",
            flush=True,
        )
        return speaker, overlap, k


def remove_drift(emb: np.ndarray, window: int) -> np.ndarray:
    """Subtract each embedding's running mean over `window` neighbours, then renormalise.

    On several phone calls the channel drifts slowly (level, codec, line noise), and a slow
    drift is a bigger difference between two halves of a call than two voices are. Clustering
    raw embeddings then splits the call into time blocks of one label each. Removing the
    running mean keeps what changes from turn to turn: the speaker. On calls where the raw
    clustering already worked it changes nothing (measured on 5 calls)."""
    from scipy.ndimage import uniform_filter1d

    if window < 3 or len(emb) < 2 * window:
        return emb
    z = emb - uniform_filter1d(emb, size=window, axis=0, mode="nearest")
    return z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-9)


def speaker_track(
    labels: np.ndarray, k: int, frames: list[int], win: int, n: int, speech: np.ndarray
) -> np.ndarray:
    """Per-frame speaker label from window labels: majority of the windows covering a frame;
    speech frames no window covered take the label of the nearest covered frame."""
    speaker = np.full(n, -1, int)
    votes = np.zeros((n, k))
    for f, lab in zip(frames, labels, strict=True):
        votes[f : f + win, lab] += 1
    covered = np.flatnonzero(votes.sum(axis=1) > 0)
    nearest = covered[np.clip(np.searchsorted(covered, np.arange(n)), 0, len(covered) - 1)]
    label = votes[nearest].argmax(axis=1)
    speaker[speech] = label[speech]
    return speaker


def cluster(emb: np.ndarray, max_k: int = 3, min_silhouette: float = 0.08):
    """Average-linkage cosine clustering; k in 1..max_k chosen by silhouette."""
    from scipy.cluster.hierarchy import fcluster, linkage

    tree = linkage(emb, method="average", metric="cosine")
    dist = 1 - emb @ emb.T
    best_k, best_s, best_lab = 1, min_silhouette, np.zeros(len(emb), int)
    for k in range(2, max_k + 1):
        lab = fcluster(tree, k, criterion="maxclust") - 1
        if len(set(lab)) < k or min(np.bincount(lab)) < 3:
            continue
        s = silhouette(dist, lab)
        if s > best_s + (0.05 if best_k > 1 else 0):  # an extra speaker must earn its place
            best_k, best_s, best_lab = k, s, lab
    return best_lab, best_k


def silhouette(dist: np.ndarray, lab: np.ndarray) -> float:
    ks = sorted(set(lab))
    mean_to = np.stack([dist[:, lab == k].mean(axis=1) for k in ks], axis=1)
    own = mean_to[np.arange(len(lab)), lab]
    mean_to[np.arange(len(lab)), lab] = np.inf
    other = mean_to.min(axis=1)
    return float(np.mean((other - own) / np.maximum(own, other).clip(1e-9)))


def dual_channel_tracks(x: np.ndarray, rate: int, vad: Vad, bleed_db: float, n: int):
    """Per channel: (speaker track, speech mask, cross-talk mask) with bleed removed."""
    db = [np.repeat(audio.frame_db(x[:, c], rate, FRAME_S), 1)[:n] for c in range(2)]
    db = [np.pad(d, (0, max(0, n - len(d))), constant_values=-200) for d in db]
    speech = [vad.frames(x[:, c], rate)[:n] for c in range(2)]
    speech = [np.pad(s, (0, max(0, n - len(s)))) for s in speech]
    own = [speech[c] & ~((db[1 - c] - db[c]) > bleed_db) for c in range(2)]
    both = own[0] & own[1]
    return own, both


def _fit(mask: np.ndarray, n: int) -> np.ndarray:
    return np.pad(mask[:n], (0, max(0, n - len(mask))))


def tracks_key(cfg: dict) -> str:
    """Cache key of a source's tracks: every setting that changes them."""
    sc = cfg["segment"]
    return (
        f"vad{sc['vad_threshold']}_bleed{sc['bleed_db']}_step{sc['diar_step_s']}"
        f"_drift{sc['drift_window_s']}_ecapa"
    )


def load_or_compute_tracks(
    src: dict[str, Any],
    x: np.ndarray,
    n: int,
    work: Path,
    cfg: dict,
    vad: Vad,
    diarizer: Diarizer | None,
) -> dict[str, np.ndarray]:
    """VAD and diarization tracks, cached per source: the expensive part runs once, and the cut
    rules (config `segment`) can change without re-diarizing."""
    sc, rate = cfg["segment"], cfg["audio"]["work_rate"]
    path = work / "tracks" / f"{src['source_id']}_{tracks_key(cfg)}.npz"
    if path.exists():
        return dict(np.load(path))
    layout = src["layout"]
    if layout == "dual_channel":
        own, both = dual_channel_tracks(x, rate, vad, sc["bleed_db"], n)
        tracks = {"own0": own[0], "own1": own[1], "both": both, "n_speakers": np.array(2)}
    elif layout == "mono_mix":
        mono = x.mean(axis=1)
        assert diarizer is not None
        speech = _fit(vad.frames(mono, rate), n)
        spk, overlap, n_spk = diarizer.tracks(mono, rate, n, speech)
        tracks = {
            "speech": speech,
            "speaker": spk,
            "overlap": overlap,
            "n_speakers": np.array(n_spk),
        }
    else:
        tracks = {"speech": _fit(vad.frames(x.mean(axis=1), rate), n), "n_speakers": np.array(1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **tracks)
    return tracks


def segment_source(
    src: dict[str, Any], work: Path, cfg: dict, vad: Vad, diarizer: Diarizer | None
) -> list[dict[str, Any]]:
    rate = cfg["audio"]["work_rate"]
    sc = cfg["segment"]
    x = np.load(work / "audio16k" / f"{src['source_id']}.npy")
    n = int(len(x) / rate / FRAME_S)
    layout = src["layout"]
    plans: list[tuple[int, Cut, np.ndarray, np.ndarray, np.ndarray]] = []
    tracks = load_or_compute_tracks(src, x, n, work, cfg, vad, diarizer)
    n_speakers = int(tracks["n_speakers"])
    zeros = np.zeros(n, bool)
    if layout == "dual_channel":
        own, both = [tracks["own0"], tracks["own1"]], tracks["both"]
        for c in range(2):
            spk = np.where(own[c], c, -1)
            for cut in cut_segments(
                spk, own[c], zeros, sc["min_s"], sc["max_s"], sc["merge_gap_s"], sc["pad_s"]
            ):
                plans.append((c, cut, own[c], zeros, both))
    elif layout == "mono_mix":
        speech, spk, overlap = tracks["speech"], tracks["speaker"], tracks["overlap"]
        for cut in cut_segments(
            spk, speech, overlap, sc["min_s"], sc["max_s"], sc["merge_gap_s"], sc["pad_s"]
        ):
            plans.append((0, cut, speech, overlap, overlap))
    else:  # precut: one utterance, trimmed to its speech; validation judges it, even if tiny
        speech = tracks["speech"]
        idx = np.flatnonzero(speech)
        pad = int(sc["pad_s"] / FRAME_S)
        a, b = (max(0, idx[0] - pad), min(n, idx[-1] + 1 + pad)) if len(idx) else (0, n)
        plans.append((0, Cut(0, a, max(b, a + 1)), speech, zeros, zeros))
    source_overlap = float(tracks["overlap"].mean()) if layout == "mono_mix" else 0.0

    rows = []
    seg_dir = work / "segments"
    for channel, cut, speech, overlap, crosstalk in plans:
        start_s, end_s = cut.start * FRAME_S, cut.end * FRAME_S
        source_channel = channel if layout == "dual_channel" else None
        y = (x[:, channel] if layout == "dual_channel" else x.mean(axis=1))[
            int(start_s * rate) : int(end_s * rate)
        ]
        q = audio.quality(y, rate, cfg["audio"]["digital_silence_dbfs"])
        span = slice(cut.start, cut.end)
        sid = segment_id(src["source_sha256"], channel, start_s, end_s)
        audio.write_wav(seg_dir / f"{sid}.wav", y, rate)
        edge = max(1, int(0.05 / FRAME_S))
        rows.append(
            {
                "segment_id": sid,
                "source_id": src["source_id"],
                "source_file": src["source_file"],
                "layout": layout,
                "channel": source_channel,
                "speaker_local": f"{src['source_id']}:spk{cut.speaker}",
                "start_s": round(start_s, 2),
                "end_s": round(end_s, 2),
                "duration_s": round(end_s - start_s, 2),
                "speech_ratio": round(float(speech[span].mean()), 3) if len(speech[span]) else 0.0,
                "overlap_ratio": round(float(overlap[span].mean()), 3)
                if layout == "mono_mix" and len(overlap[span])
                else 0.0,
                "crosstalk_ratio": round(float(crosstalk[span].mean()), 3)
                if layout == "dual_channel"
                else None,
                "snr_db": round(q.snr_db, 1),
                "clipped_share": round(q.clipped_share, 5),
                "digital_silence_share": round(q.digital_silence_share, 3),
                "rms_dbfs": round(q.rms_dbfs, 1),
                "hard_cut": cut.hard_cut,
                "speech_at_edges": bool(
                    speech[cut.start : cut.start + edge].all()
                    or speech[max(cut.start, cut.end - edge) : cut.end].all()
                ),
                "speakers_in_source": n_speakers,
                "source_overlap_share": round(source_overlap, 3),
                "narrowband": src["narrowband"],
                "effective_bandwidth_hz": src["effective_bandwidth_hz"],
                "file_sample_rate": src["file_sample_rate"],
            }
        )
    return rows


def segment_all(sources: list[dict[str, Any]], work: Path, cfg: dict) -> list[dict[str, Any]]:
    shutil.rmtree(work / "segments", ignore_errors=True)  # no stale clips from older cut rules
    vad = Vad(cfg["segment"]["vad_threshold"])
    needs_diarizer = any(s["layout"] == "mono_mix" for s in sources)
    diarizer = (
        Diarizer(
            cfg["segment"]["diar_step_s"],
            work.parent / "models" / "spk",
            cfg["segment"]["drift_window_s"],
        )
        if needs_diarizer
        else None
    )
    rows: list[dict[str, Any]] = []
    for src in sources:
        got = segment_source(src, work, cfg, vad, diarizer)
        print(
            f"segment {src['source_file']}: {src['layout']}, {len(got)} segments, "
            f"{sum(r['duration_s'] for r in got) / 60:.1f} min kept",
            flush=True,
        )
        rows.extend(got)
    write_jsonl(work / "segments.jsonl", rows)
    return rows

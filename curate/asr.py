"""Stage 4, transcribe: two independent systems hear every segment.

- **Prisma** (Gnani, REST `POST /stt/v3`, clips up to 30 s), told the segment's language. It
  returns text only, no confidence.
- **IndicConformer** (AI4Bharat, 600M multilingual, CTC, local CPU): an independent model,
  trained on different data, whose per-token log-probabilities give the confidence Prisma lacks.

Where language ID was unsure (`lid_conf` below the accept level), Prisma also transcribes with the
runner-up language; validation keeps whichever language the two systems agree on best.

Both writers append one JSON line per finished segment, so an interrupted run resumes where it
stopped and never pays twice for the same audio.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .common import append_jsonl, read_jsonl

PRISMA_URL = "https://api.vachana.ai/stt/v3"
CHECKER = "ai4bharat/indic-conformer-600m-multilingual"
CHECKER_REVISION = "2a77d305038dfc502fd9464e7d028b90381976cb"  # pinned: reproducible labels


class RateLimiter:
    """At most one request start per `interval` seconds, across threads (Prisma: 1 req/s)."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next - now)
            self.next = max(now, self.next) + self.interval
        if delay:
            time.sleep(delay)


def payload(path: Path, as_flac: bool) -> tuple[str, bytes, str]:
    if not as_flac:
        return path.name, path.read_bytes(), "audio/wav"
    import io

    import soundfile as sf

    x, rate = sf.read(str(path), dtype="int16")
    buf = io.BytesIO()
    sf.write(buf, x, rate, format="FLAC")
    return path.with_suffix(".flac").name, buf.getvalue(), "audio/flac"


class PrismaAuthError(RuntimeError):
    """The API refused the key itself: every further request would fail the same way."""


def prisma_key() -> str:
    key = os.environ.get("GNANI_API_KEY", "").strip()
    if not key or key == "...":
        raise SystemExit("GNANI_API_KEY is not set: copy .env.example to .env and add the key")
    return key


def prisma_transcribe(path: Path, lang: str, limiter: RateLimiter, retries: int = 5) -> str:
    import requests

    key = prisma_key()
    last = "no attempt"
    blocked = False
    for attempt in range(retries):
        limiter.wait()
        try:
            resp = requests.post(
                PRISMA_URL,
                headers={"X-API-Key-ID": key},
                files={"audio_file": payload(path, as_flac=attempt > 0 and blocked)},
                data={"language_code": lang},
                timeout=60,
            )
        except requests.RequestException as exc:  # timeout, reset: transient, retry with backoff
            last = type(exc).__name__
            time.sleep(2**attempt)
            continue
        last = f"HTTP {resp.status_code}"
        if resp.status_code == 200:
            # An empty transcript is a valid answer (Prisma heard no words); validation decides.
            # A 200 without the field is not an answer, so it is retried, never cached as silence.
            try:
                body = resp.json()
            except ValueError:
                body = {}
            if isinstance(body, dict) and "transcript" in body:
                return (body["transcript"] or "").strip()
            last = "HTTP 200 without a transcript"
            time.sleep(2**attempt)
            continue
        if resp.status_code == 403 and "html" in resp.headers.get("content-type", ""):
            # The API's web firewall blocks a few WAV uploads by their raw bytes (measured: 3 of
            # 2,858). The same audio as lossless FLAC has different bytes and passes.
            blocked = True
            continue
        if resp.status_code in (401, 403):
            raise PrismaAuthError(f"Prisma refused the API key (HTTP {resp.status_code})")
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = resp.headers.get("retry-after", "")
            time.sleep(min(float(wait), 60) if wait.replace(".", "", 1).isdigit() else 2**attempt)
            continue
        raise RuntimeError(f"Prisma HTTP {resp.status_code}")
    raise RuntimeError(f"Prisma: retries exhausted (last: {last})")


def run_prisma(work: Path, cfg: dict, only: str | None = None) -> int:
    """Transcribe every pending segment with Prisma; returns the number of failed requests."""
    segments = {s["segment_id"]: s for s in read_jsonl(work / "segments.jsonl")}
    lid = read_jsonl(work / "lid.jsonl")
    out = work / "asr_prisma.jsonl"
    done = {(r["segment_id"], r["lang"]) for r in read_jsonl(out)}
    langs = cfg["languages"]
    jobs = []
    for row in lid:
        if only and only not in (row["lid_lang"], row["lid_runner_up"]):
            continue  # --lang: one language first (e.g. the one being human-audited)
        seg = segments[row["segment_id"]]
        if seg["duration_s"] < 0.3 or seg["speech_ratio"] == 0:
            continue  # nothing to hear; validation rejects it without spending credits
        wanted = [row["lid_lang"]]
        if row["lid_conf"] < cfg["lid"]["accept_conf"] and row["lid_runner_up"]:
            wanted.append(row["lid_runner_up"])
        jobs += [
            (row["segment_id"], code) for code in wanted if (row["segment_id"], code) not in done
        ]
    print(f"prisma: {len(jobs)} requests to make ({len(done)} already done)", flush=True)
    if not jobs:
        return 0
    prisma_key()
    refused = threading.Event()
    limiter = RateLimiter(1.05)
    lock = threading.Lock()
    failures = 0

    def one(job: tuple[str, str]) -> None:
        nonlocal failures
        sid, code = job
        if refused.is_set():
            return
        try:
            text = prisma_transcribe(
                work / "segments" / f"{sid}.wav", langs[code]["prisma"], limiter
            )
            row = {"segment_id": sid, "lang": code, "text": text}
        except PrismaAuthError:
            refused.set()
            return
        except Exception as exc:  # recorded, retried on the next run
            with lock:
                failures += 1
            print(f"prisma failed {sid} {code}: {exc}", flush=True)
            return
        with lock:
            append_jsonl(out, row)

    with ThreadPoolExecutor(max_workers=cfg["asr"]["prisma_concurrency"]) as pool:
        for i, _ in enumerate(pool.map(one, jobs)):
            if i % 100 == 0:
                print(f"prisma {i}/{len(jobs)}", flush=True)
    if refused.is_set():
        raise SystemExit(
            "Prisma refused the API key: check GNANI_API_KEY in .env (nothing was transcribed "
            "after the refusal; rerun `python -m curate asr` once it is fixed)"
        )
    print(f"prisma: finished, {failures} failures (rerun to retry them)", flush=True)
    return failures


class Checker:
    """IndicConformer 600M, CTC head, run directly from its ONNX assets at a pinned revision.

    The model card loads it with `trust_remote_code=True`. That code was read: it downloads the
    snapshot, loads a TorchScript feature extractor and ONNX sessions, and greedy-decodes. This
    class does the same with the CTC path only, so no remote Python runs, and keeps what the
    remote code throws away: the per-frame probabilities, giving a confidence per transcript
    (mean probability of each emitted token, the standard CTC greedy confidence).
    """

    def __init__(self) -> None:
        import json

        import onnxruntime as ort
        import torch
        from huggingface_hub import snapshot_download

        torch.set_num_threads(min(8, os.cpu_count() or 1))
        root = (
            Path(
                snapshot_download(
                    CHECKER,
                    revision=CHECKER_REVISION,
                    token=os.environ.get("HF_TOKEN"),
                    ignore_patterns=["assets/joint_post_net_*", "assets/rnnt_decoder.onnx", "*.py"],
                )
            )
            / "assets"
        )
        self.revision = CHECKER_REVISION[:12]
        self.blank = 256
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(8, os.cpu_count() or 1)
        self.pre = torch.jit.load(str(root / "preprocessor.ts"), map_location="cpu")
        self.encoder = ort.InferenceSession(
            str(root / "encoder.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.ctc = ort.InferenceSession(
            str(root / "ctc_decoder.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
        self.masks = json.loads((root / "language_masks.json").read_text(encoding="utf-8"))

    def transcribe(self, x: np.ndarray, lang: str) -> tuple[str, float | None]:
        import torch

        wav = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None]
        with torch.inference_mode():
            feats, length = self.pre(input_signal=wav, length=torch.tensor([wav.shape[-1]]))
        enc, _ = self.encoder.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": feats.numpy(), "length": length.numpy()},
        )
        logits = self.ctc.run(["logprobs"], {"encoder_output": enc})[0][0]
        logp = torch.from_numpy(logits[:, self.masks[lang]]).log_softmax(dim=-1)
        best, idx = logp.max(dim=-1)
        tokens, probs, prev = [], [], -1
        for t, i in enumerate(idx.tolist()):
            if i != prev and i != self.blank and not self.vocab[lang][i].startswith("<"):
                tokens.append(self.vocab[lang][i])
                probs.append(float(best[t].exp()))
            prev = i
        text = "".join(tokens).replace("▁", " ").strip()
        return text, (float(np.mean(probs)) if probs else None)


def run_checker(work: Path, cfg: dict, only: str | None = None) -> None:
    import soundfile as sf

    segments = {s["segment_id"]: s for s in read_jsonl(work / "segments.jsonl")}
    lid = read_jsonl(work / "lid.jsonl")
    out = work / "asr_checker.jsonl"
    done = {(r["segment_id"], r["lang"]) for r in read_jsonl(out)}
    jobs = []
    for row in lid:
        if only and only not in (row["lid_lang"], row["lid_runner_up"]):
            continue  # --lang: one language first (e.g. the one being human-audited)
        seg = segments[row["segment_id"]]
        if seg["duration_s"] < 0.3 or seg["speech_ratio"] == 0:
            continue
        wanted = [row["lid_lang"]]
        if row["lid_conf"] < cfg["lid"]["accept_conf"] and row["lid_runner_up"]:
            wanted.append(row["lid_runner_up"])
        jobs += [(row["segment_id"], c) for c in wanted if (row["segment_id"], c) not in done]
    if not jobs:
        print("checker: nothing to transcribe", flush=True)
        return
    checker = Checker()
    unknown = sorted({c for _, c in jobs if c not in checker.masks})
    jobs = [(sid, c) for sid, c in jobs if c in checker.masks]
    print(f"checker: {len(jobs)} transcriptions to run; no checker model for {unknown}", flush=True)
    started = time.perf_counter()
    audio_s = 0.0
    for i, (sid, code) in enumerate(jobs):
        x, _ = sf.read(str(work / "segments" / f"{sid}.wav"), dtype="float32")
        text, conf = checker.transcribe(x, code)
        audio_s += len(x) / 16000
        append_jsonl(
            out,
            {
                "segment_id": sid,
                "lang": code,
                "text": text,
                "confidence": None if conf is None else round(float(conf), 4),
                "model": f"{CHECKER}@{checker.revision}",
            },
        )
        if i % 100 == 0:
            rtf = (time.perf_counter() - started) / max(audio_s, 1e-6)
            print(f"checker {i}/{len(jobs)} (RTF {rtf:.3f})", flush=True)


def transcribe_all(work: Path, cfg: dict) -> int:
    failures = run_prisma(work, cfg)
    run_checker(work, cfg)
    return failures


def latest(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """The last result per (segment, language): reruns replace earlier answers."""
    return {(r["segment_id"], r["lang"]): r for r in rows}

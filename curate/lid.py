"""Stage 3, language ID: acoustic LID per segment, constrained by a hierarchy of priors.

Short turns are where acoustic LID fails: on the sample's 1-2 s clips VoxLingua107 voted
Uzbek, Faroese, Romanian. People rarely switch language between turns of one call, so each
segment is judged against the languages its *call* actually uses (duration-weighted posteriors
of all its segments); a pre-cut clip, which has no call, against the languages of the *corpus*.

Per segment this records the constrained decision (`lid_lang`, `lid_conf`), the raw vote it
came from, the runner-up (for a second transcription when unsure), and `lid_outside_set` when a
long segment confidently votes for a language its call does not otherwise use: a real switch or
a wrong prior, which a human should see.
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .common import read_jsonl, write_jsonl

MODEL = "speechbrain/lang-id-voxlingua107-ecapa"
REVISION = "0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9"  # pinned


class LanguageId:
    def __init__(self, savedir: Path) -> None:
        import torch
        from speechbrain.inference.classifiers import EncoderClassifier

        torch.set_num_threads(min(12, os.cpu_count() or 1))
        from speechbrain.utils.fetching import LocalStrategy

        self.clf = EncoderClassifier.from_hparams(
            source=MODEL,
            revision=REVISION,
            savedir=str(savedir),
            run_opts={"device": "cpu"},
            local_strategy=LocalStrategy.COPY,  # symlinks need admin rights on Windows
        )
        enc = self.clf.hparams.label_encoder
        self.codes = [enc.decode_ndim(i).split(":")[0] for i in range(len(enc))]

    def posterior(self, x: np.ndarray, rate: int, window_s: float) -> np.ndarray:
        """Mean language posterior over up to three windows of the segment."""
        import torch

        win = int(window_s * rate)
        starts = [0] if len(x) <= win else np.linspace(0, len(x) - win, 3).astype(int)
        probs = []
        for s in starts:
            seg = torch.from_numpy(np.ascontiguousarray(x[s : s + win]))[None]
            if seg.shape[1] < rate // 2:
                seg = torch.nn.functional.pad(seg, (0, rate // 2 - seg.shape[1]))
            logp = self.clf.classify_batch(seg)[0][0]
            probs.append(logp.exp().numpy())
        p = np.mean(probs, axis=0)
        return p / p.sum()


def candidates(
    weighted: dict[str, float], min_share: float, max_langs: int, supported: set[str]
) -> list[str]:
    """Languages holding at least `min_share` of the speech, most first, at most `max_langs`."""
    total = sum(weighted.values()) or 1.0
    ranked = sorted(weighted.items(), key=lambda kv: -kv[1])
    chosen = [k for k, v in ranked if v / total >= min_share and k in supported][:max_langs]
    return chosen or [k for k, _ in ranked if k in supported][:1]


def constrain(p: dict[str, float], allowed: list[str]) -> tuple[str, float, str | None]:
    """Decision within the allowed set: (language, probability, runner-up)."""
    mass = {k: p.get(k, 0.0) for k in allowed}
    total = sum(mass.values())
    if total <= 0:
        return allowed[0], 0.0, allowed[1] if len(allowed) > 1 else None
    ranked = sorted(mass.items(), key=lambda kv: -kv[1])
    second = ranked[1][0] if len(ranked) > 1 else None
    return ranked[0][0], ranked[0][1] / total, second


def identify(work: Path, cfg: dict) -> list[dict[str, Any]]:
    import soundfile as sf

    lc = cfg["lid"]
    # Languages a segment may be *labelled* with: both transcribers must know them. English is
    # not a label here: English inside Indic calls is code-mixing, recorded as latin_share.
    supported = {k for k, x in cfg["languages"].items() if x.get("label", True)}
    segments = read_jsonl(work / "segments.jsonl")
    lid = LanguageId(work.parent / "models" / "lid")
    post: dict[str, dict[str, float]] = {}
    for i, seg in enumerate(segments):
        x, rate = sf.read(str(work / "segments" / f"{seg['segment_id']}.wav"), dtype="float32")
        p = lid.posterior(x, rate, lc["windows_s"])
        top = np.argsort(p)[::-1][:5]
        post[seg["segment_id"]] = {lid.codes[j]: float(p[j]) for j in top}
        if i % 200 == 0:
            print(f"lid {i}/{len(segments)}", flush=True)

    # Priors: the call's languages, and the corpus's for clips that have no call.
    by_call: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    corpus: dict[str, float] = defaultdict(float)
    for seg in segments:
        weight = seg["duration_s"] * max(seg["speech_ratio"], 0.05)
        for k, v in post[seg["segment_id"]].items():
            corpus[k] += v * weight
            if seg["layout"] != "precut":
                by_call[seg["source_id"]][k] += v * weight
    corpus_langs = candidates(corpus, 0.02, 8, supported)
    if not corpus_langs:
        raise SystemExit(
            "no configured language was heard in any segment; the languages are set under "
            f"`languages` in config.yaml ({', '.join(sorted(supported))})"
        )
    print("corpus languages:", corpus_langs, flush=True)

    rows = []
    for seg in segments:
        p = post[seg["segment_id"]]
        if seg["layout"] == "precut":
            allowed, prior = corpus_langs, "corpus"
        else:
            allowed = candidates(
                by_call[seg["source_id"]],
                lc["call_prior_min_share"],
                lc["call_prior_max_langs"],
                supported,
            )
            prior = "call"
            if not allowed:  # e.g. a call of hold music: nothing supported in any top-5 vote
                allowed, prior = corpus_langs, "corpus"
        lang, conf, second = constrain(p, allowed)
        raw_lang, raw_p = max(p.items(), key=lambda kv: kv[1])
        rows.append(
            {
                "segment_id": seg["segment_id"],
                "lid_lang": lang,
                "lid_conf": round(conf, 3),
                "lid_runner_up": second,
                "lid_prior": prior,
                "lid_candidates": allowed,
                "lid_raw_top": raw_lang,
                "lid_raw_p": round(raw_p, 3),
                "lid_outside_set": bool(
                    raw_lang not in allowed
                    and raw_p >= lc["outside_set_conf"]
                    and seg["duration_s"] >= 3.0
                ),
            }
        )
    write_jsonl(work / "lid.jsonl", rows)
    return rows

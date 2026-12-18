"""Stage 5, validate: decide accept / review / reject for every segment, and say why.

Signals are never averaged into one score. An average lets a strong signal hide a broken one
(two systems agreeing perfectly on a transcript of the wrong language). Instead:

- any **hard** failure rejects: the label is certainly unusable;
- any **soft** doubt sends the segment to human review, ranked so reviewers spend their time
  where one check recovers the most usable audio;
- a segment is **accepted** only when every signal is clean.

Signal families (each named in `reasons`):
- agreement: CER between Prisma and IndicConformer, two systems trained on different data.
  When both independently produce the same text, it is very unlikely both are wrong the same way.
- language: the acoustic LID, the transcript's own script, and (for unsure turns) which language
  made the two systems agree.
- hallucination: repeated words, over-compressible text, text over silence, implausible
  characters per second (too fast = invented words; too slow = dropped words).
- audio: speech ratio, clipping, digital silence, SNR, overlap, a cut through continuous speech.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from . import textnorm
from .asr import latest
from .common import read_jsonl, write_jsonl


def pick_language(sid: str, lid: dict, prisma: dict, checker: dict) -> tuple[str, str, str, float]:
    """The language whose two transcripts agree best: (lang, prisma text, checker text, cer).

    The LID decision wins ties, so the ASR vote only overturns it with real evidence."""
    options = [lid["lid_lang"]] + ([lid["lid_runner_up"]] if lid["lid_runner_up"] else [])
    best: tuple[str, str, str, float] | None = None
    for lang in options:
        p, c = prisma.get((sid, lang)), checker.get((sid, lang))
        if p is None:
            continue
        ctext = c["text"] if c else ""
        score = textnorm.cer(p["text"], ctext) if c else 1.0
        if best is None or score < best[3] - 0.05:
            best = (lang, p["text"], ctext, score)
    if best is None:
        return lid["lid_lang"], "", "", 1.0
    return best


def judge(
    seg: dict,
    lid: dict,
    lang: str,
    prisma_text: str,
    checker_text: str,
    agreement: float,
    checker_conf: float | None,
    rate_band: tuple[float, float, float] | None,
    cfg: dict,
) -> dict[str, Any]:
    v = cfg["validate"]
    hard: list[str] = []
    soft: list[str] = []
    blocks = {k: tuple(x["script"]) for k, x in cfg["languages"].items() if k != "en"}
    letters = textnorm.letter_count(prisma_text)
    shares = textnorm.script_shares(prisma_text, blocks)
    own_script = shares.get(lang, 0.0) if lang != "en" else shares.get("latin", 0.0)
    latin = shares.get("latin", 0.0)
    cps = letters / max(seg["duration_s"] * max(seg["speech_ratio"], 0.05), 0.1)
    repeat = textnorm.max_repeat_run(prisma_text)
    compress = textnorm.compression_ratio(prisma_text)

    # --- hard: the label is certainly unusable ---
    if seg["duration_s"] < cfg["segment"]["min_s"]:
        hard.append("too_short")
    if seg["speech_ratio"] == 0:
        hard.append("no_speech")
    if not letters:
        hard.append("empty_transcript")
    elif seg["speech_ratio"] < 0.15 and letters > 10:
        hard.append("text_over_silence")
    if seg["digital_silence_share"] > v["max_digital_silence_share"]:
        hard.append("digital_silence")
    if repeat >= v["max_repeat_run"] or compress > v["max_compression_ratio"]:
        hard.append("repetition_loop")
    if letters and agreement > v["reject_cer"]:
        hard.append("asr_disagree")
    if letters and own_script < 0.3 and latin < 0.6:
        hard.append("wrong_script")
    if rate_band and letters:
        med, mad, _ = rate_band
        if abs(cps - med) > v["rate_mad_k_reject"] * mad:
            hard.append("rate_implausible")

    # --- soft: a person should look ---
    if letters and v["accept_cer"] < agreement <= v["reject_cer"]:
        soft.append("asr_partial_agreement")
    if letters and 0.3 <= own_script < v["script_min_share"] and latin < 0.6:
        soft.append("script_mixed")
    if rate_band and letters:
        med, mad, _ = rate_band
        if v["rate_mad_k_review"] * mad < abs(cps - med) <= v["rate_mad_k_reject"] * mad:
            soft.append("rate_unusual")
    if lid["lid_conf"] < cfg["lid"]["accept_conf"] and lang == lid["lid_lang"]:
        soft.append("language_uncertain")
    if lang != lid["lid_lang"]:
        soft.append("language_overruled_by_asr")
    if lid["lid_outside_set"]:
        soft.append("language_switch")
    if seg["clipped_share"] > v["max_clipped_share"]:
        soft.append("clipping")
    if seg["snr_db"] < v["min_snr_db"]:
        soft.append("low_snr")
    if seg["speech_ratio"] < v["min_speech_ratio"]:
        soft.append("little_speech")
    if seg["overlap_ratio"] > v["max_overlap_ratio"]:
        soft.append("overlap")
    if seg.get("crosstalk_ratio") and seg["crosstalk_ratio"] > v["max_overlap_ratio"]:
        soft.append("crosstalk")
    if seg["hard_cut"]:
        soft.append("cut_mid_speech")
    pii = textnorm.pii_flags(prisma_text) + textnorm.pii_flags(checker_text)
    if pii:
        soft.append("pii")

    decision = "reject" if hard else "review" if soft else "accept"
    # Review order: audio a single check most likely turns into training data first. Nearly
    # agreeing, long, clean segments with one doubt outrank short ones with five.
    priority = 0.0
    if decision == "review":
        priority = round(seg["duration_s"] * (1 - min(agreement, 1.0)) / len(soft), 3)
    return {
        "segment_id": seg["segment_id"],
        "language": lang,
        "transcript": prisma_text.strip(),
        "checker_transcript": checker_text.strip(),
        "asr_cer": round(agreement, 3),
        "asr_wer": round(textnorm.wer(prisma_text, checker_text), 3),
        "checker_confidence": checker_conf,
        "script_share": round(own_script, 3),
        "latin_share": round(latin, 3),
        "code_mixed": latin >= v["code_mixed_latin_share"] and lang != "en",
        "chars_per_speech_s": round(cps, 2),
        "max_repeat_run": repeat,
        "compression_ratio": round(compress, 2),
        "pii": sorted(set(pii)),
        "decision": decision,
        "reasons": hard + soft,
        "hard_reasons": hard,
        "review_priority": priority,
    }


def rate_bands(rows: list[tuple[str, float, bool]]) -> dict[str, tuple[float, float, float]]:
    """Per language: median and MAD of characters per speech-second, from confident segments."""
    by_lang: dict[str, list[float]] = defaultdict(list)
    for lang, cps, confident in rows:
        if confident:
            by_lang[lang].append(cps)
    bands = {}
    for lang, values in by_lang.items():
        if len(values) < 8:
            continue
        med = median(values)
        mad = max(median(abs(x - med) for x in values) * 1.4826, 0.5)
        bands[lang] = (med, mad, len(values))
    return bands


def validate_all(work: Path, cfg: dict) -> list[dict[str, Any]]:
    segments = read_jsonl(work / "segments.jsonl")
    lid = {r["segment_id"]: r for r in read_jsonl(work / "lid.jsonl")}
    prisma = latest(read_jsonl(work / "asr_prisma.jsonl"))
    checker = latest(read_jsonl(work / "asr_checker.jsonl"))

    picked = {}
    for seg in segments:
        sid = seg["segment_id"]
        picked[sid] = pick_language(sid, lid[sid], prisma, checker)

    # Pass 1: the speaking-rate band of each language, from segments the two systems agree on.
    samples = []
    for seg in segments:
        lang, ptext, _, agreement = picked[seg["segment_id"]]
        letters = textnorm.letter_count(ptext)
        if letters:
            cps = letters / max(seg["duration_s"] * max(seg["speech_ratio"], 0.05), 0.1)
            samples.append((lang, cps, agreement <= cfg["validate"]["accept_cer"]))
    bands = rate_bands(samples)

    rows = []
    for seg in segments:
        sid = seg["segment_id"]
        lang, ptext, ctext, agreement = picked[sid]
        conf = checker.get((sid, lang), {}).get("confidence")
        rows.append(judge(seg, lid[sid], lang, ptext, ctext, agreement, conf, bands.get(lang), cfg))
    write_jsonl(work / "validated.jsonl", rows)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["decision"]] += 1
    print(
        f"validate: {dict(counts)}; rate bands {{lang: (median, MAD, n)}}: "
        f"{ {k: tuple(round(x, 1) for x in v) for k, v in bands.items()} }",
        flush=True,
    )
    return rows

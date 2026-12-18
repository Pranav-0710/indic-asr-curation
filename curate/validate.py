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


def pick_language(
    sid: str, lid: dict, prisma: dict, checker: dict, margin: float = 0.05
) -> tuple[str, str, str, float | None, bool]:
    """(language, Prisma text, checker text, CER or None, results missing).

    LID's language is kept unless the runner-up was transcribed by both systems and agrees
    clearly better (by more than `margin` CER): the ASR vote overturns LID only with evidence.
    CER is None when the checker has no result (or does not know the language), so a missing
    comparison is never mistaken for a disagreement."""

    def candidate(lang: str) -> tuple[str, str, str, float | None] | None:
        p = prisma.get((sid, lang))
        if p is None:
            return None
        c = checker.get((sid, lang))
        if c is None:
            return lang, p["text"], "", None
        return lang, p["text"], c["text"], textnorm.cer(p["text"], c["text"])

    first = candidate(lid["lid_lang"])
    if first is None:
        return lid["lid_lang"], "", "", None, True
    runner = candidate(lid["lid_runner_up"]) if lid["lid_runner_up"] else None
    if runner and first[3] is not None and runner[3] is not None and runner[3] < first[3] - margin:
        return (*runner, False)
    return (*first, False)


def judge(
    seg: dict,
    lid: dict,
    lang: str,
    prisma_text: str,
    checker_text: str,
    agreement: float | None,
    checker_conf: float | None,
    rate_band: tuple[float, float, float] | None,
    cfg: dict,
    missing: bool = False,
) -> dict[str, Any]:
    v = dict(cfg["validate"])
    v["accept_cer"] = v.get("accept_cer_by_lang", {}).get(lang, v["accept_cer"])
    hard: list[str] = []
    soft: list[str] = []
    block = None if lang == "en" else tuple(cfg["languages"][lang]["script"])
    letters = textnorm.letter_count(prisma_text)
    own_script, latin, alpha = textnorm.script_profile(prisma_text, block)
    compared = agreement is not None
    cer_value = agreement if compared else 1.0
    cps = letters / max(seg["duration_s"] * max(seg["speech_ratio"], 0.05), 0.1)
    repeat = textnorm.max_repeat_run(prisma_text)
    compress = textnorm.compression_ratio(prisma_text)

    # --- hard: the label is certainly unusable ---
    if seg["duration_s"] < cfg["segment"]["min_s"]:
        hard.append("too_short")
    if seg["speech_ratio"] == 0:
        hard.append("no_speech")
    if missing:
        soft.append("asr_missing")  # the run is incomplete, not the data bad: rerun asr
    elif not letters:
        hard.append("empty_transcript")
    elif seg["speech_ratio"] < v["silence_speech_ratio"] and letters > 10:
        hard.append("text_over_silence")
    if seg["digital_silence_share"] > v["max_digital_silence_share"]:
        hard.append("digital_silence")
    if repeat >= v["max_repeat_run"] or compress > v["max_compression_ratio"]:
        hard.append("repetition_loop")
    if letters and compared and cer_value > v["reject_cer"]:
        hard.append("asr_disagree")
    if alpha and own_script < v["wrong_script_share"] and latin < v["latin_ok_share"]:
        hard.append("wrong_script")
    if rate_band and letters:
        med, mad, _ = rate_band
        if abs(cps - med) > v["rate_mad_k_reject"] * mad:
            hard.append("rate_implausible")

    # --- soft: a person should look ---
    if letters and compared and v["accept_cer"] < cer_value <= v["reject_cer"]:
        soft.append("asr_partial_agreement")
    if compared and textnorm.letter_count(checker_text) >= 10:
        # Only Prisma's text ships, so a shipped transcript much shorter than the second opinion
        # is a likely truncation even when the CER is within an audited language's threshold.
        if letters < v["min_length_ratio"] * textnorm.letter_count(checker_text):
            soft.append("shipped_text_shorter")
    if letters and not compared and not missing:
        soft.append("no_second_opinion")  # checker lacks this language: a person must confirm
    if (
        alpha
        and v["wrong_script_share"] <= own_script < v["script_min_share"]
        and latin < v["latin_ok_share"]
    ):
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
    if lid.get("lid_prior") == "call" and lang != lid["lid_candidates"][0]:
        # Not the call's main language. Real switches happen, but on the sample these were
        # mostly a related language's script for the same words (Tamil heard, Telugu written,
        # and both ASRs agreeing on the transliteration), which agreement cannot catch.
        soft.append("minority_language_in_call")
    if seg["clipped_share"] > v["max_clipped_share"]:
        soft.append("clipping")
    if seg["snr_db"] < v["min_snr_db"]:
        soft.append("low_snr")
    if seg["speech_ratio"] < v["min_speech_ratio"]:
        soft.append("little_speech")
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
        priority = round(seg["duration_s"] * (1 - min(cer_value, 1.0)) / len(soft), 3)
    return {
        "segment_id": seg["segment_id"],
        "language": lang,
        "transcript": prisma_text.strip(),
        "checker_transcript": checker_text.strip(),
        "asr_cer": round(agreement, 3) if compared else None,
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


def context(work: Path, cfg: dict) -> tuple[list, dict, dict, dict, dict]:
    """Everything `judge` needs: segments, LID rows, the picked language and transcripts per
    segment, checker results, and each language's speaking-rate band."""
    segments = read_jsonl(work / "segments.jsonl")
    lid = {r["segment_id"]: r for r in read_jsonl(work / "lid.jsonl")}
    prisma = latest(read_jsonl(work / "asr_prisma.jsonl"))
    checker = latest(read_jsonl(work / "asr_checker.jsonl"))

    picked = {}
    for seg in segments:
        sid = seg["segment_id"]
        picked[sid] = pick_language(
            sid, lid[sid], prisma, checker, cfg["validate"]["overturn_margin"]
        )

    # Pass 1: the speaking-rate band of each language, from segments the two systems agree on.
    samples = []
    for seg in segments:
        lang, ptext, _, agreement, _ = picked[seg["segment_id"]]
        letters = textnorm.letter_count(ptext)
        if letters and agreement is not None:
            cps = letters / max(seg["duration_s"] * max(seg["speech_ratio"], 0.05), 0.1)
            samples.append((lang, cps, agreement <= cfg["validate"]["rate_band_max_cer"]))
    return segments, lid, picked, checker, rate_bands(samples)


def validate_all(work: Path, cfg: dict) -> list[dict[str, Any]]:
    segments, lid, picked, checker, bands = context(work, cfg)
    rows = []
    for seg in segments:
        sid = seg["segment_id"]
        lang, ptext, ctext, agreement, missing = picked[sid]
        conf = checker.get((sid, lang), {}).get("confidence")
        rows.append(
            judge(seg, lid[sid], lang, ptext, ctext, agreement, conf, bands.get(lang), cfg, missing)
        )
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

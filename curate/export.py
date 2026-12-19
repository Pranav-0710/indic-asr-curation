"""Stage 6, export: the deliverable dataset.

out/
  audio/<lang>/<segment_id>.wav   16 kHz mono 16-bit, one speaker (accepted and review segments)
  manifest.jsonl                  one row per segment, every decision included (rejects too, so
                                  the yield and the reasons are auditable), every signal kept
  train.jsonl dev.jsonl test.jsonl  accepted segments only, split by *call*: no call, and so no
                                  speaker or conversation, appears in two splits
  review_queue.csv                review segments, per language, highest priority first
  stats.json, DATASET_CARD.md     what is in it, by language, decision and reason
  report.html                    browse, filter and listen to every segment
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from .asr import CHECKER, CHECKER_REVISION
from .common import read_jsonl, write_jsonl
from .report import write_report
from .segment import tracks_key, turns_per_min

VAD_MODEL = f"silero-vad {version('silero-vad')}"
DIAR_MODEL = (
    "pyannote/speaker-diarization-3.1@84fd25912480 (segmentation-3.0, overlap) + "
    "speechbrain/spkrec-ecapa-voxceleb@0f99f2d0ebe8 (speakers)"
)
LID_MODEL = "speechbrain/lang-id-voxlingua107-ecapa@0253049ae131"
PRIMARY_ASR = "gnani prisma v2.5 (REST /stt/v3)"


def assign_splits(rows: list[dict[str, Any]], dev: float, test: float) -> dict[str, str]:
    """Call-level splits, stratified by language: every language gets dev and test audio.

    A call (or a stand-alone clip) is never divided. Each group belongs to the language with
    most of its accepted audio. Per language, groups are visited in hash order (stable across
    runs) and added to test, then dev, until each holds its share of that language's hours,
    skipping any group that would overshoot its target by half; the rest is train."""
    hours: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        if r["decision"] == "accept":
            hours[r["_group"]][r["language"]] += r["duration_s"]
    by_lang: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for group, langs in hours.items():
        lang = max(langs, key=langs.get)
        by_lang[lang].append((group, sum(langs.values())))
    split: dict[str, str] = {}
    for groups in by_lang.values():
        total = sum(h for _, h in groups)
        order = sorted(groups, key=lambda g: hashlib.sha256(g[0].encode()).hexdigest())
        for name, share in (("test", test), ("dev", dev)):
            target, got = share * total, 0.0
            for group, h in order:
                if group in split or got >= target:
                    continue
                if got + h <= 1.5 * target:
                    split[group] = name
                    got += h
            if got == 0:  # every group is too big: take the smallest one left
                rest = [g for g in order if g[0] not in split]
                if len(rest) > 1:
                    split[min(rest, key=lambda g: g[1])[0]] = name
        for group, _ in order:
            split.setdefault(group, "train")
    return split


def split_of(group: str, dev: float, test: float) -> str:
    """Deterministic split from a hash of the call: stable across runs and machines."""
    u = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if u < test else "dev" if u < test + dev else "train"


def diarizer_health(work: Path, cfg: dict) -> dict[str, float]:
    """Speaker-label changes per minute of speech, per mono call (from the cached tracks of the
    current configuration)."""
    out = {}
    for path in (work / "tracks").glob(f"*_{tracks_key(cfg)}.npz"):
        t = np.load(path)
        if "speaker" in t.files:
            out[path.name.split("_")[0]] = round(turns_per_min(t["speaker"], t["speech"]), 2)
    return out


def speakers_resolved(seg: dict, turns: dict[str, float], cfg: dict) -> bool:
    """False for a mono call whose speaker labels do not alternate like a conversation (see
    segment.turns_per_min): the diarizer could not tell its voices apart, so a segment may
    hold more than one speaker. Clips and dual-channel calls are resolved by construction."""
    rate = turns.get(seg["source_id"])
    return rate is None or rate >= cfg["segment"]["min_turns_per_min"]


def speaker_id(seg: dict, turns: dict[str, float], cfg: dict) -> str:
    """The call-scoped speaker ID, or `<source>:unresolved` where the voices were not
    separated: a made-up split into two IDs would be worse than an honest unknown."""
    if not speakers_resolved(seg, turns, cfg):
        return f"{seg['source_id']}:unresolved"
    return seg["speaker_local"]


def build_rows(work: Path, cfg: dict) -> list[dict[str, Any]]:
    segments = {s["segment_id"]: s for s in read_jsonl(work / "segments.jsonl")}
    lid = {r["segment_id"]: r for r in read_jsonl(work / "lid.jsonl")}
    sources = {s["source_id"]: s for s in read_jsonl(work / "sources.jsonl")}
    turns = diarizer_health(work, cfg)
    rows = []
    for v in read_jsonl(work / "validated.jsonl"):
        seg, li = segments[v["segment_id"]], lid[v["segment_id"]]
        src = sources[seg["source_id"]]
        # Pre-cut clips have no call; each is its own group (they share no conversation).
        group = seg["source_id"]
        rows.append(
            {
                "segment_id": v["segment_id"],
                "audio": f"audio/{v['language']}/{v['segment_id']}.wav"
                if v["decision"] != "reject"
                else None,
                "decision": v["decision"],
                "reasons": v["reasons"],
                "review_priority": v["review_priority"],
                "language": v["language"],
                "language_name": cfg["languages"][v["language"]]["name"],
                "code_mixed": v["code_mixed"],
                "latin_share": v["latin_share"],
                "transcript": v["transcript"],
                "checker_transcript": v["checker_transcript"],
                "asr_cer": v["asr_cer"],
                "asr_wer": v["asr_wer"],
                "checker_confidence": v["checker_confidence"],
                "lid": {
                    k: li[k]
                    for k in (
                        "lid_lang",
                        "lid_conf",
                        "lid_runner_up",
                        "lid_prior",
                        "lid_candidates",
                        "lid_raw_top",
                        "lid_raw_p",
                    )
                },
                "speaker_id": speaker_id(seg, turns, cfg),
                "speakers_resolved": speakers_resolved(seg, turns, cfg),
                "source_turns_per_min": turns.get(seg["source_id"]),
                "source_file": seg["source_file"],
                "source_sha256": src["source_sha256"],
                "source_layout": seg["layout"],
                "channel": seg["channel"],
                "start_s": seg["start_s"],
                "end_s": seg["end_s"],
                "duration_s": seg["duration_s"],
                "sample_rate": cfg["audio"]["work_rate"],
                "source_sample_rate": src["file_sample_rate"],
                "source_channels": src["file_channels"],
                "source_bits": src["file_bits"],
                "effective_bandwidth_hz": src["effective_bandwidth_hz"],
                "narrowband": src["narrowband"],
                "speech_ratio": seg["speech_ratio"],
                "overlap_ratio": seg["overlap_ratio"],
                "crosstalk_ratio": seg["crosstalk_ratio"],
                "snr_db": seg["snr_db"],
                "clipped_share": seg["clipped_share"],
                "chars_per_speech_s": v["chars_per_speech_s"],
                "pii": v["pii"],
                "_group": group,
                "provenance": {
                    "config_sha": cfg["_hash"],
                    "vad": VAD_MODEL,
                    "diarization": DIAR_MODEL,
                    "lid": LID_MODEL,
                    "asr_primary": PRIMARY_ASR,
                    "asr_checker": f"{CHECKER}@{CHECKER_REVISION[:12]}",
                },
            }
        )
    return rows


def hours(rows: list[dict[str, Any]]) -> float:
    return round(sum(r["duration_s"] for r in rows) / 3600, 3)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_lang: dict[str, dict[str, Any]] = {}
    for lang in sorted({r["language"] for r in rows}):
        mine = [r for r in rows if r["language"] == lang]
        entry: dict[str, Any] = {"segments": len(mine), "hours": hours(mine)}
        for d in ("accept", "review", "reject"):
            sub = [r for r in mine if r["decision"] == d]
            entry[d] = {"segments": len(sub), "hours": hours(sub)}
        entry["reasons"] = dict(Counter(x for r in mine for x in r["reasons"]).most_common())
        entry["code_mixed_share"] = round(sum(r["code_mixed"] for r in mine) / len(mine), 3)
        entry["speakers"] = len({r["speaker_id"] for r in mine if r["decision"] == "accept"})
        by_lang[lang] = entry
    accepted = [r for r in rows if r["decision"] == "accept"]
    return {
        "total": {
            "segments": len(rows),
            "hours": hours(rows),
            **{
                d: {
                    "segments": sum(r["decision"] == d for r in rows),
                    "hours": hours([r for r in rows if r["decision"] == d]),
                }
                for d in ("accept", "review", "reject")
            },
        },
        "splits": {
            s: {
                "segments": sum(r["split"] == s for r in accepted),
                "hours": hours([r for r in accepted if r["split"] == s]),
            }
            for s in ("train", "dev", "test")
        },
        "by_language": by_lang,
        "reasons": dict(Counter(x for r in rows for x in r["reasons"]).most_common()),
    }


def dataset_card(stats: dict[str, Any], cfg: dict) -> str:
    t = stats["total"]
    lines = [
        "# Dataset card",
        "",
        f"Built by `python -m curate all` with config `{cfg['_hash']}`. Every row of "
        "`manifest.jsonl` names the models and config that produced it.",
        "",
        f"**{t['hours']} h** in {t['segments']} single-speaker segments: "
        f"**{t['accept']['hours']} h accepted**, {t['review']['hours']} h for review, "
        f"{t['reject']['hours']} h rejected.",
        "",
        "| Language | Segments | Hours | Accept h | Review h | Reject h | Code-mixed | "
        "Speaker IDs (accepted; a clip counts as one) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lang, e in stats["by_language"].items():
        lines.append(
            f"| {cfg['languages'][lang]['name']} ({lang}) | {e['segments']} | {e['hours']} | "
            f"{e['accept']['hours']} | {e['review']['hours']} | {e['reject']['hours']} | "
            f"{e['code_mixed_share']:.0%} | {e['speakers']} |"
        )
    lines += [
        "",
        "## Splits (accepted only, by call)",
        "",
        "| Split | Segments | Hours |",
        "|---|---:|---:|",
    ]
    for s, e in stats["splits"].items():
        lines.append(f"| {s} | {e['segments']} | {e['hours']} |")
    lines += ["", "## Why segments were held back", "", "| Reason | Segments |", "|---|---:|"]
    for reason, n in stats["reasons"].items():
        lines.append(f"| `{reason}` | {n} |")
    lines += [
        "",
        "## Known limits",
        "",
        "- Speaker IDs are per call (`<source>:spkN`); the same person in two calls gets two IDs.",
        "- Accepted means two independent ASR systems agree and no audio or text check failed. "
        "It is not a human verification; the error rate of accepted labels is estimated on the "
        "human-audited sample (see the design doc).",
        "- Most sources are telephone-band (see `narrowband`, `effective_bandwidth_hz`) even "
        "where the file says 44.1/48 kHz.",
        "- Segments flagged `pii` may contain spoken numbers or emails and need redaction "
        "before any release.",
    ]
    return "\n".join(lines) + "\n"


def cell(text: str | None) -> str:
    """A spreadsheet cell that Excel shows as text: a transcript like "+91 98..." or "=..." must
    not run as a formula when a reviewer opens review_queue.csv."""
    text = text or ""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def export(work: Path, out: Path, cfg: dict) -> None:
    # export replaces <out>/audio, so refuse a folder that holds someone else's "audio".
    if (out / "audio").exists() and not (out / "manifest.jsonl").exists():
        raise SystemExit(
            f"{out} has an audio/ folder this pipeline did not write; pick another --out"
        )
    rows = build_rows(work, cfg)
    splits = assign_splits(rows, cfg["split"]["dev_share"], cfg["split"]["test_share"])
    for r in rows:
        group = r.pop("_group")
        r["split"] = splits.get(group) if r["decision"] == "accept" else None
    if (out / "audio").exists():
        shutil.rmtree(out / "audio")
    for r in rows:
        if r["audio"]:
            dst = out / r["audio"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / "segments" / f"{r['segment_id']}.wav", dst)
    write_jsonl(out / "manifest.jsonl", rows)
    for split in ("train", "dev", "test"):
        write_jsonl(out / f"{split}.jsonl", (r for r in rows if r["split"] == split))
    review = sorted(
        (r for r in rows if r["decision"] == "review"),
        key=lambda r: (r["language"], -r["review_priority"]),
    )
    with (out / "review_queue.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "language",
                "priority",
                "segment_id",
                "audio",
                "duration_s",
                "reasons",
                "asr_cer",
                "transcript",
                "checker_transcript",
                "verdict",
                "corrected",
            ]
        )
        for r in review:
            w.writerow(
                [
                    r["language"],
                    r["review_priority"],
                    r["segment_id"],
                    r["audio"],
                    r["duration_s"],
                    " ".join(r["reasons"]),
                    r["asr_cer"],
                    cell(r["transcript"]),
                    cell(r["checker_transcript"]),
                    "",
                    "",
                ]
            )
    stats = summarize(rows)
    (out / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "DATASET_CARD.md").write_text(dataset_card(stats, cfg), encoding="utf-8")
    write_report(out)
    by_dec: dict[str, int] = defaultdict(int)
    for r in rows:
        by_dec[r["decision"]] += 1
    print(f"export: {len(rows)} rows {dict(by_dec)} -> {out}", flush=True)

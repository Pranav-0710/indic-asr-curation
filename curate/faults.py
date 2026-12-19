"""Planted failures: how often does each check catch a transcript we broke on purpose?

    python -m curate.faults            # writes work/faults.json, prints a table

Takes every accepted segment, breaks its shipped transcript in one known way at a time, and
runs the unchanged decision logic on it. A planted failure is *caught* when the segment no
longer comes out `accept`. This measures recall per failure type, without a human, without
API calls, and without touching the thresholds. Two rows are included on purpose to show what
the design cannot catch: a single wrong word (tolerated by design) and a wrong transcript that
both systems share.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import textnorm
from .common import load_config
from .validate import context, judge

Fault = Callable[[dict[str, Any], random.Random], dict[str, Any] | None]


def words(text: str) -> list[str]:
    return text.split()


def truncate(share: float, end: bool) -> Fault:
    def fault(c: dict, rng: random.Random) -> dict | None:
        w = words(c["ptext"])
        if len(w) < 4:
            return None
        k = max(1, round(len(w) * share))
        return {"ptext": " ".join(w[:-k] if end else w[k:])}

    return fault


def swap(similar_length: bool) -> Fault:
    """Another segment's transcript in the same language: fluent, plausible, wrong."""

    def fault(c: dict, rng: random.Random) -> dict | None:
        n = textnorm.letter_count(c["ptext"])
        pool = [
            o
            for o in c["peers"]
            if o["sid"] != c["sid"]
            and (not similar_length or abs(textnorm.letter_count(o["ptext"]) - n) <= 0.2 * n)
        ]
        return {"ptext": rng.choice(pool)["ptext"]} if pool else None

    return fault


def shared_error(c: dict, rng: random.Random) -> dict | None:
    """Both systems wrong in the same way: another segment's agreeing pair, of similar length."""
    n = textnorm.letter_count(c["ptext"])
    pool = [
        o
        for o in c["peers"]
        if o["sid"] != c["sid"] and abs(textnorm.letter_count(o["ptext"]) - n) <= 0.2 * n
    ]
    if not pool:
        return None
    o = rng.choice(pool)
    return {"ptext": o["ptext"], "ctext": o["ctext"]}


def loop(n_words: int, times: int) -> Fault:
    def fault(c: dict, rng: random.Random) -> dict | None:
        w = words(c["ptext"])
        if len(w) < n_words:
            return None
        return {"ptext": " ".join(w + w[-n_words:] * times)}

    return fault


def wrong_language(c: dict, rng: random.Random) -> dict | None:
    """A transcript in another language's script (the model decoded the wrong language)."""
    pool = c["others"]
    return {"ptext": rng.choice(pool)["ptext"]} if pool else None


def over_silence(c: dict, rng: random.Random) -> dict | None:
    """The same text on audio where VAD found almost no speech: a hallucination."""
    return {"seg": c["seg"] | {"speech_ratio": 0.05}}


def one_word(c: dict, rng: random.Random) -> dict | None:
    """One word replaced: the kind of slip a 'minor' label tolerates."""
    w = words(c["ptext"])
    other = [x for o in c["peers"] for x in words(o["ptext"])]
    if len(w) < 6 or not other:
        return None
    w[rng.randrange(len(w))] = rng.choice(other)
    return {"ptext": " ".join(w)}


FAULTS: dict[str, tuple[str, Fault]] = {
    "truncated_end_30": ("last 30 % of words dropped", truncate(0.3, end=True)),
    "truncated_start_30": ("first 30 % of words dropped", truncate(0.3, end=False)),
    "truncated_end_50": ("last half of words dropped", truncate(0.5, end=True)),
    "swapped": ("another segment's transcript", swap(similar_length=False)),
    "swapped_same_length": ("another transcript of similar length", swap(similar_length=True)),
    "loop_word": ("last word repeated 5 more times", loop(1, 5)),
    "loop_phrase": ("last two words repeated 3 more times", loop(2, 3)),
    "wrong_language": ("text in another language's script", wrong_language),
    "over_silence": ("same text, audio with 5 % speech", over_silence),
    "one_word_wrong": ("one word replaced (tolerated by design)", one_word),
    "shared_error": ("both systems share the wrong text", shared_error),
}


def accepted_cases(work: Path, cfg: dict) -> tuple[list[dict[str, Any]], dict]:
    segments, lid, picked, checker, bands = context(work, cfg)
    cases = []
    for seg in segments:
        sid = seg["segment_id"]
        lang, ptext, ctext, agreement, missing = picked[sid]
        if missing or agreement is None:
            continue
        conf = checker.get((sid, lang), {}).get("confidence")
        base = judge(seg, lid[sid], lang, ptext, ctext, agreement, conf, bands.get(lang), cfg)
        if base["decision"] == "accept":
            cases.append(
                {
                    "sid": sid,
                    "seg": seg,
                    "lid": lid[sid],
                    "lang": lang,
                    "ptext": ptext,
                    "ctext": ctext,
                    "conf": conf,
                }
            )
    return cases, bands


def run(work: Path, cfg: dict, seed: int = 3) -> dict[str, Any]:
    cases, bands = accepted_cases(work, cfg)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_lang[c["lang"]].append(c)
    no_length_cfg = json.loads(json.dumps(cfg))
    no_length_cfg["validate"]["min_length_ratio"] = 0.0

    results: dict[str, Any] = {"accepted_segments": len(cases), "faults": {}}
    for name, (label, fault) in FAULTS.items():
        rng = random.Random(f"{seed}:{name}")
        tried = caught = rejected = caught_wo_length = 0
        reasons: Counter[str] = Counter()
        per_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for case in cases:
            c = case | {
                "peers": by_lang[case["lang"]],
                "others": [o for lang, cs in by_lang.items() if lang != case["lang"] for o in cs],
            }
            change = fault(c, rng)
            if change is None:
                continue
            seg = change.get("seg", c["seg"])
            p, k = change.get("ptext", c["ptext"]), change.get("ctext", c["ctext"])
            args = (seg, c["lid"], c["lang"], p, k, textnorm.cer(p, k), c["conf"])
            r = judge(*args, bands.get(c["lang"]), cfg)
            hit = r["decision"] != "accept"
            tried += 1
            caught += hit
            rejected += r["decision"] == "reject"
            no_len = judge(*args, bands.get(c["lang"]), no_length_cfg)
            caught_wo_length += no_len["decision"] != "accept"
            per_lang[c["lang"]][0] += 1
            per_lang[c["lang"]][1] += hit
            reasons.update(r["reasons"])
        results["faults"][name] = {
            "description": label,
            "planted": tried,
            "caught": round(caught / tried, 3) if tried else None,
            "rejected": round(rejected / tried, 3) if tried else None,
            "caught_without_length_check": round(caught_wo_length / tried, 3) if tried else None,
            "caught_by_language": {
                lang: round(h / n, 3) for lang, (n, h) in sorted(per_lang.items()) if n >= 10
            },
            "top_reasons": reasons.most_common(3),
        }
    return results


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def table(results: dict[str, Any]) -> str:
    lines = [
        "| Planted failure | Planted | Caught | Rejected | Main signal |",
        "|---|---:|---:|---:|---|",
    ]
    for f in results["faults"].values():
        top = ", ".join(f"`{r}`" for r, _ in f["top_reasons"][:2]) or "none"
        lines.append(
            f"| {f['description']} | {f['planted']} | {pct(f['caught'])} | {pct(f['rejected'])} "
            f"| {top} |"
        )
    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="curate.faults")
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--config", type=Path)
    args = p.parse_args()
    results = run(args.work, load_config(args.config))
    (args.work / "faults.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"{results['accepted_segments']} accepted segments, each broken one way at a time\n")
    print(table(results))


if __name__ == "__main__":
    main()

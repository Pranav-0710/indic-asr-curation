"""Human audit: sample a gold set, label it blind, calibrate the acceptance threshold on it.

    python -m curate.gold sample --lang ta --n 60      # writes work/gold/ta/index.html
    (open the page, listen, label; it downloads labels_ta.json)
    python -m curate.gold calibrate --labels labels_ta.json
    python -m curate.gold pairs --lang ta --n 30   # blind A/B: which transcript is right?
    python -m curate.gold score-pairs --labels labels.json --key work/gold/ta_pairs/pairs.json

Sampling is stratified across the agreement range, so the audit sees accepted, borderline and
rejected segments alike. The page shows only the audio and the transcript that would ship:
not the CER, not the decision, so the reviewer cannot be anchored by the machine's opinion.

Calibration answers one question with data: at which CER threshold does "two systems agree"
stop meaning "the transcript is right"? It reports, per threshold, the share of accepted
segments a human judged correct (precision) and the share of good segments kept (yield), and
picks the largest threshold whose precision clears the target.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import random
import re
import shutil
import sys
from pathlib import Path

from .common import load_config, read_jsonl

BINS = [(0.0, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 10.0)]
GOOD = {"correct", "minor"}


def script_json(value: object) -> str:
    """JSON that is safe inside <script>: no "<" can close the element or open a comment."""
    data = json.dumps(value, ensure_ascii=False)
    return data.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def safe_name(value: str) -> str:
    """Language codes and audit names go into file names, HTML and JS: letters, digits, _ and -."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", value):
        raise argparse.ArgumentTypeError(f"{value!r}: use letters, digits, _ or - only")
    return value


def sample(work: Path, lang: str, n: int, seed: int = 7) -> Path:
    rows = [
        r
        for r in read_jsonl(work / "validated.jsonl")
        if r["language"] == lang and r["transcript"] and r["asr_cer"] is not None
    ]
    segs = {s["segment_id"]: s for s in read_jsonl(work / "segments.jsonl")}
    rng = random.Random(seed)
    picked: list[dict] = []
    weights: dict[str, float] = {}
    per_bin = max(1, n // len(BINS))
    for lo, hi in BINS:
        pool = [r for r in rows if lo <= r["asr_cer"] < hi]
        rng.shuffle(pool)
        chosen = pool[:per_bin]
        # Each audited segment stands for pool/len(chosen) real ones: calibration reweights
        # by this, so equal-size strata do not distort precision on the real population.
        for r in chosen:
            weights[r["segment_id"]] = len(pool) / len(chosen)
        picked += chosen
    rng.shuffle(picked)  # strata must not be visible from the order

    out = work / "gold" / lang
    (out / "audio").mkdir(parents=True, exist_ok=True)
    items = []
    for r in picked:
        sid = r["segment_id"]
        shutil.copyfile(work / "segments" / f"{sid}.wav", out / "audio" / f"{sid}.wav")
        items.append({"id": sid, "text": r["transcript"], "dur": segs[sid]["duration_s"]})
    (out / "index.html").write_text(page(lang, items), encoding="utf-8")
    (out / "sample.json").write_text(json.dumps(weights, indent=1), encoding="utf-8")
    print(f"gold: {len(items)} {lang} segments -> {out / 'index.html'}")
    return out / "index.html"


def page(lang: str, items: list[dict]) -> str:
    data = script_json(items)
    return f"""<!DOCTYPE html>
<html lang="{lang}"><head><meta charset="utf-8"><title>Gold set: {html.escape(lang)}</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;
color:#1d1d1f}}
.item{{border:1px solid #ddd;border-radius:10px;padding:14px;margin:12px 0}}
.item.done{{border-color:#2a7;background:#f4fbf7}}
.text{{font-size:19px;margin:8px 0}}
button{{margin:4px 6px 4px 0;padding:6px 12px;border-radius:6px;border:1px solid #aaa;
background:#fff;cursor:pointer}}
button.on{{background:#1d1d1f;color:#fff}}
textarea{{width:100%;min-height:44px;font-size:16px}}
#bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #eee}}
</style></head><body>
<div id="bar"><b>Gold set ({html.escape(lang)})</b>: <span id="count"></span>
<button onclick="save()">Download labels</button></div>
<p>Listen to each clip and judge the transcript against what is said.
<b>correct</b>: every word right. <b>minor</b>: one or two small slips, still usable for
training. <b>wrong</b>: missing, extra or wrong words. <b>not this language</b> / <b>no speech</b>
as named. Optionally type the right transcript.</p>
<div id="list"></div>
<script>
const items = {data};
const KEY = "gold-{lang}";
const labels = JSON.parse(localStorage.getItem(KEY) || "{{}}");
const verdicts = ["correct", "minor", "wrong", "not this language", "no speech"];
function render() {{
  const list = document.getElementById("list");
  list.innerHTML = "";
  items.forEach((it, i) => {{
    const l = labels[it.id] || {{}};
    const div = document.createElement("div");
    div.className = "item" + (l.verdict ? " done" : "");
    div.innerHTML = `<div>${{i + 1}} / ${{items.length}} &middot; ${{it.dur}} s</div>
      <audio controls preload="none" src="audio/${{it.id}}.wav"></audio>
      <div class="text"></div><div class="btns"></div>
      <textarea placeholder="correct transcript (optional)"></textarea>`;
    div.querySelector(".text").textContent = it.text;
    const ta = div.querySelector("textarea");
    ta.value = l.corrected || "";
    ta.onchange = () => {{ labels[it.id] = {{...labels[it.id], corrected: ta.value}}; persist(); }};
    verdicts.forEach(v => {{
      const b = document.createElement("button");
      b.textContent = v;
      if (l.verdict === v) b.className = "on";
      b.onclick = () => {{
        labels[it.id] = {{...labels[it.id], verdict: v}}; persist(); render();
      }};
      div.querySelector(".btns").appendChild(b);
    }});
    list.appendChild(div);
  }});
  const done = items.filter(it => (labels[it.id] || {{}}).verdict).length;
  document.getElementById("count").textContent = `${{done}} / ${{items.length}} labelled`;
}}
function persist() {{ localStorage.setItem(KEY, JSON.stringify(labels)); }}
function save() {{
  const blob = new Blob([JSON.stringify(labels, null, 1)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "labels_{lang}.json"; a.click();
}}
render();
</script></body></html>
"""


def calibrate(work: Path, labels_path: Path, target: float) -> dict:
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    weights_path = labels_path.parent / "sample.json"
    if not weights_path.exists():
        weights_path = work / "gold" / labels_path.stem.removeprefix("labels_") / "sample.json"
    weights = json.loads(weights_path.read_text(encoding="utf-8"))
    rows = {r["segment_id"]: r for r in read_jsonl(work / "validated.jsonl")}
    pts = [
        (
            rows[sid]["asr_cer"],
            lab["verdict"] in GOOD,
            rows[sid]["decision"],
            lab["verdict"],
            weights.get(sid, 1.0),
        )
        for sid, lab in labels.items()
        if lab.get("verdict") and sid in rows and rows[sid]["asr_cer"] is not None
    ]
    if not pts:
        raise SystemExit("no labelled segments")
    total_good = sum(w for _, g, _, _, w in pts if g)
    table = []
    for t in [0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]:
        kept = [(g, w) for c, g, _, _, w in pts if c <= t]
        mass = sum(w for _, w in kept)
        good = sum(w for g, w in kept if g)
        table.append(
            {
                "cer_max": t,
                "audited": len(kept),
                "precision": round(good / mass, 3) if mass else None,
                "yield": round(good / total_good, 3) if total_good else 0.0,
            }
        )
    ok = [r for r in table if r["audited"] >= 5 and (r["precision"] or 0) >= target]
    chosen = max(ok, key=lambda r: r["cer_max"]) if ok else None
    # Never extrapolate past the evidence: the threshold may not exceed the highest CER that
    # was actually audited below it (a band with no audited segment says nothing).
    accept_cer = None
    if chosen:
        seen = max(c for c, *_ in pts if c <= chosen["cer_max"])
        accept_cer = min(chosen["cer_max"], math.floor(seen * 100) / 100)
    # The full pipeline (every rule, not just CER) against the human, unweighted counts.
    confusion: dict[str, dict[str, int]] = {}
    verdicts: dict[str, int] = {}
    for _, good, decision, verdict, _ in pts:
        cell = confusion.setdefault(decision, {"human_good": 0, "human_bad": 0})
        cell["human_good" if good else "human_bad"] += 1
        verdicts[verdict] = verdicts.get(verdict, 0) + 1
    report = {
        "labelled": len(pts),
        "verdicts": verdicts,
        "target_precision": target,
        "table": table,
        "chosen_accept_cer": accept_cer,
        "grid_choice": chosen["cer_max"] if chosen else None,
        "errors_found": sum(1 for _, g, *_ in pts if not g),
        "pipeline_vs_human": confusion,
        "note": "precision and yield weighted by inverse sampling fraction per CER stratum",
    }
    out = labels_path.with_name(labels_path.stem + "_calibration.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def pair_candidate(r: dict, lang: str, lo: float, hi: float) -> bool:
    """Would this segment ship if the accept threshold were raised to `hi`?

    True for accepted segments, and for those held back by partial agreement alone: the set a
    looser threshold would accept. Segments with any other doubt stay out, so an audit of a
    looser band measures exactly what loosening would add."""
    if r["language"] != lang or r["asr_cer"] is None:
        return False
    if not (lo < r["asr_cer"] <= hi or lo == 0 == r["asr_cer"]):
        return False
    return r["decision"] == "accept" or r["reasons"] == ["asr_partial_agreement"]


def sample_pairs(
    work: Path,
    lang: str,
    n: int,
    lo: float,
    hi: float,
    exclude: list[Path] | None = None,
    name: str = "pairs",
    seed: int = 11,
) -> Path:
    """A held-out blind audit of one CER band: fresh segments only.

    The first audit showed Prisma's text, which can prime the listener. Here the listener sees
    both transcripts as A and B in a random order and picks the right one(s); which side is
    Prisma is kept in pairs.json, not on the page."""
    seen = {sid for f in exclude or [] for sid in json.loads(f.read_text(encoding="utf-8"))}
    pool = [
        r
        for r in read_jsonl(work / "validated.jsonl")
        if pair_candidate(r, lang, lo, hi) and r["segment_id"] not in seen
    ]
    rng = random.Random(seed)
    rng.shuffle(pool)
    picked = pool[:n]
    out = work / "gold" / f"{lang}_{name}"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    items, key = [], {}
    for r in picked:
        sid = r["segment_id"]
        shutil.copyfile(work / "segments" / f"{sid}.wav", out / "audio" / f"{sid}.wav")
        prisma_first = rng.random() < 0.5
        a, b = (
            (r["transcript"], r["checker_transcript"])
            if prisma_first
            else (r["checker_transcript"], r["transcript"])
        )
        items.append({"id": sid, "a": a, "b": b})
        key[sid] = {"prisma": "A" if prisma_first else "B", "cer": r["asr_cer"]}
    (out / "index.html").write_text(pair_page(lang, items, name), encoding="utf-8")
    (out / "pairs.json").write_text(
        json.dumps({"pool": len(pool), "band": [lo, hi], "key": key}, indent=1), encoding="utf-8"
    )
    print(f"pairs: {len(items)} of {len(pool)} {lang} segments in ({lo}, {hi}] -> {out}")
    return out / "index.html"


def pair_page(lang: str, items: list[dict], name: str = "pairs") -> str:
    data = script_json(items)
    return f"""<!DOCTYPE html>
<html lang="{lang}"><head><meta charset="utf-8"><title>Pair audit: {html.escape(lang)}</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;
color:#1d1d1f}}
.item{{border:1px solid #ddd;border-radius:10px;padding:14px;margin:12px 0}}
.item.done{{border-color:#2a7;background:#f4fbf7}}
.t{{font-size:19px;margin:6px 0;padding:6px 10px;border-left:4px solid #ccc}}
.t b{{display:inline-block;width:24px}}
button{{margin:4px 6px 4px 0;padding:6px 12px;border-radius:6px;border:1px solid #aaa;
background:#fff;cursor:pointer}}
button.on{{background:#1d1d1f;color:#fff}}
#bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #eee}}
</style></head><body>
<div id="bar"><b>Pair audit ({html.escape(lang)})</b>: <span id="count"></span>
<button onclick="save()">Download labels</button></div>
<p>Listen, then read both transcripts. Pick every one that is <b>right</b>: all words present
and correct (spelling variants and spacing don't matter). The order is random, and you are not
told which system wrote which. If neither is fully right, choose <b>neither</b>.</p>
<div id="list"></div>
<script>
const items = {data};
const KEY = "{name}-{lang}";
const labels = JSON.parse(localStorage.getItem(KEY) || "{{}}");
const verdicts = ["A right", "B right", "both right", "neither right", "can't tell"];
function render() {{
  const list = document.getElementById("list");
  list.innerHTML = "";
  items.forEach((it, i) => {{
    const l = labels[it.id] || {{}};
    const div = document.createElement("div");
    div.className = "item" + (l.verdict ? " done" : "");
    div.innerHTML = `<div>${{i + 1}} / ${{items.length}}</div>
      <audio controls preload="none" src="audio/${{it.id}}.wav"></audio>
      <div class="t"><b>A</b><span class="a"></span></div>
      <div class="t"><b>B</b><span class="b"></span></div><div class="btns"></div>`;
    div.querySelector(".a").textContent = it.a;
    div.querySelector(".b").textContent = it.b;
    verdicts.forEach(v => {{
      const btn = document.createElement("button");
      btn.textContent = v;
      if (l.verdict === v) btn.className = "on";
      btn.onclick = () => {{ labels[it.id] = {{verdict: v}}; persist(); render(); }};
      div.querySelector(".btns").appendChild(btn);
    }});
    list.appendChild(div);
  }});
  const done = items.filter(it => (labels[it.id] || {{}}).verdict).length;
  document.getElementById("count").textContent = `${{done}} / ${{items.length}} labelled`;
}}
function persist() {{ localStorage.setItem(KEY, JSON.stringify(labels)); }}
function save() {{
  const blob = new Blob([JSON.stringify(labels, null, 1)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "labels_{lang}_{name}.json"; a.click();
}}
render();
</script></body></html>
"""


def score_pairs(labels_path: Path, key_path: Path) -> dict:
    """How often the shipped (Prisma) transcript was right, with a 95 % interval."""
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))["key"]
    counts = {"prisma_only": 0, "checker_only": 0, "both": 0, "neither": 0, "cant_tell": 0}
    for sid, lab in labels.items():
        v, side = lab.get("verdict"), key.get(sid, {}).get("prisma")
        if not v or not side:
            continue
        if v == "both right":
            counts["both"] += 1
        elif v == "neither right":
            counts["neither"] += 1
        elif v == "can't tell":
            counts["cant_tell"] += 1
        else:
            counts["prisma_only" if v[0] == side else "checker_only"] += 1
    judged = sum(counts.values()) - counts["cant_tell"]
    good = counts["prisma_only"] + counts["both"]
    report = {
        "judged": judged,
        "counts": counts,
        "shipped_right": good,
        "shipped_precision": round(good / judged, 3) if judged else None,
        "precision_95_lower": round(wilson_lower(good, judged), 3) if judged else None,
    }
    out = labels_path.with_name(labels_path.stem + "_score.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / (1 + z * z / n)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="curate.gold")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--lang", required=True, type=safe_name)
    s.add_argument("--n", type=int, default=60)
    c = sub.add_parser("calibrate")
    c.add_argument("--labels", type=Path, required=True)
    c.add_argument("--target", type=float, default=0.95)
    pa = sub.add_parser("pairs")
    pa.add_argument("--lang", required=True, type=safe_name)
    pa.add_argument("--n", type=int, default=30)
    pa.add_argument("--band", type=float, nargs=2, default=(0.15, 0.50))
    pa.add_argument("--exclude", type=Path, nargs="*", help="labels files of earlier audits")
    pa.add_argument(
        "--name", default="pairs", type=safe_name, help="audit name: output folder and labels file"
    )
    sc = sub.add_parser("score-pairs")
    sc.add_argument("--labels", type=Path, required=True)
    sc.add_argument("--key", type=Path, required=True)
    for sp in (s, c, pa, sc):
        sp.add_argument("--work", type=Path, default=Path("work"))
    args = p.parse_args()
    load_config()
    if args.cmd == "sample":
        sample(args.work, args.lang, args.n)
    elif args.cmd == "pairs":
        sample_pairs(args.work, args.lang, args.n, *args.band, args.exclude, args.name)
    elif args.cmd == "score-pairs":
        score_pairs(args.labels, args.key)
    else:
        calibrate(args.work, args.labels, args.target)


if __name__ == "__main__":
    main()

"""Human audit: sample a gold set, label it blind, calibrate the acceptance threshold on it.

    python -m curate.gold sample --lang ta --n 60      # writes work/gold/ta/index.html
    (open the page, listen, label; it downloads labels_ta.json)
    python -m curate.gold calibrate --labels labels_ta.json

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
import shutil
import sys
from pathlib import Path

from .common import load_config, read_jsonl

BINS = [(0.0, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 10.0)]
GOOD = {"correct", "minor"}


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
    data = json.dumps(items, ensure_ascii=False)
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


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="curate.gold")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--lang", required=True)
    s.add_argument("--n", type=int, default=60)
    c = sub.add_parser("calibrate")
    c.add_argument("--labels", type=Path, required=True)
    c.add_argument("--target", type=float, default=0.95)
    for sp in (s, c):
        sp.add_argument("--work", type=Path, default=Path("work"))
    args = p.parse_args()
    load_config()
    if args.cmd == "sample":
        sample(args.work, args.lang, args.n)
    else:
        calibrate(args.work, args.labels, args.target)


if __name__ == "__main__":
    main()

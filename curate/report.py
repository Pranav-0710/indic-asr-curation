"""A results page for the curated dataset: filter, read both transcripts, listen.

    uv run python -m curate report --serve      # opens http://127.0.0.1:8765/report.html

The export stage writes out/report.html. It is one static file next to the exported audio; all
text reaches the page as JSON and is inserted with textContent, never as HTML.
"""

from __future__ import annotations

import json
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .common import read_jsonl

FIELDS = [
    "segment_id",
    "audio",
    "decision",
    "reasons",
    "language_name",
    "transcript",
    "checker_transcript",
    "asr_cer",
    "duration_s",
    "source_file",
    "start_s",
    "review_priority",
    "speakers_resolved",
]

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Curated ASR dataset</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --ink:#191919; --ink2:#666; --line:#e3e5ea; --bg:#fff; --soft:#f6f7f9;
        --accept:#0a7d1e; --review:#9a6a00; --reject:#c02a2b; }
* { box-sizing: border-box; }
body { margin: 0; font: 14px/1.45 "Segoe UI", "Nirmala UI", "Noto Sans", sans-serif;
       color: var(--ink); background: var(--bg); }
header { padding: 18px 24px 8px; }
h1 { font-size: 20px; margin: 0 0 4px; }
.sub { color: var(--ink2); margin: 0; }
main { padding: 8px 24px 40px; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line);
         vertical-align: top; }
th { font-weight: 600; color: var(--ink2); font-size: 12px; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
.summary { max-width: 760px; margin: 8px 0 20px; }
.filters { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 8px 0 12px;
           position: sticky; top: 0; background: var(--bg); padding: 8px 0; }
select, input { font: inherit; padding: 5px 8px; border: 1px solid #c8cbd3;
                border-radius: 6px; background: #fff; }
input[type=search] { min-width: 240px; }
.count { color: var(--ink2); margin-left: auto; }
.tag { display: inline-block; font-size: 12px; font-weight: 600; padding: 1px 8px;
       border-radius: 10px; background: var(--soft); }
.accept { color: var(--accept); } .review { color: var(--review); }
.reject { color: var(--reject); }
.reasons { color: var(--ink2); font-size: 12px; }
.t { font-size: 15px; } .c { color: var(--ink2); font-size: 13px; margin-top: 2px; }
button { font: inherit; border: 1px solid #c8cbd3; background: #fff; border-radius: 6px;
         padding: 3px 10px; cursor: pointer; }
button:hover { background: var(--soft); }
.pager { display: flex; gap: 8px; align-items: center; margin-top: 12px; }
.note { color: var(--ink2); font-size: 12px; }
</style></head>
<body>
<header>
  <h1>Curated ASR dataset</h1>
  <p class="sub">Every segment the pipeline produced, including the ones it held back.
  Shipped = Prisma's transcript; checker = IndicConformer's independent transcript.</p>
</header>
<main>
  <table class="summary" id="summary"></table>
  <div class="filters">
    <select id="lang" aria-label="Language"></select>
    <select id="decision" aria-label="Decision"></select>
    <select id="reason" aria-label="Reason"></select>
    <input type="search" id="q" placeholder="Search transcripts or file names"
           aria-label="Search">
    <span class="count" id="count"></span>
  </div>
  <table>
    <thead><tr><th></th><th>Decision</th><th>Transcripts</th><th class="n">CER</th>
      <th class="n">Seconds</th><th>Source</th></tr></thead>
    <tbody id="rows"></tbody>
  </table>
  <div class="pager"><button id="prev">Previous</button><span id="page"></span>
    <button id="next">Next</button></div>
  <p class="note">Review rows are sorted by review priority, so the first rows recover the most
  audio per minute of review. If audio does not play, open the page with
  <code>uv run python -m curate report --serve</code>.</p>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
const rows = JSON.parse(document.getElementById("data").textContent);
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const DECISIONS = ["accept", "review", "reject"];
const hours = (list) => list.reduce((s, r) => s + r.duration_s, 0) / 3600;

function summary() {
  const t = $("summary");
  const head = t.insertRow();
  ["Language", "Hours", "Accepted", "Review", "Rejected"].forEach((h, i) => {
    const th = el("th", i ? "n" : "", h); head.appendChild(th);
  });
  const langs = [...new Set(rows.map((r) => r.language_name))].sort();
  for (const lang of [...langs, "All"]) {
    const sub = lang === "All" ? rows : rows.filter((r) => r.language_name === lang);
    const tr = t.insertRow();
    tr.appendChild(el(lang === "All" ? "th" : "td", "", lang));
    tr.appendChild(el("td", "n", hours(sub).toFixed(2)));
    for (const d of DECISIONS) {
      const h = hours(sub.filter((r) => r.decision === d));
      const pct = sub.length ? Math.round((100 * h) / hours(sub)) : 0;
      tr.appendChild(el("td", "n", `${h.toFixed(2)} h (${pct} %)`));
    }
  }
}

function options(id, label, values) {
  const s = $(id);
  s.appendChild(new Option(label, ""));
  values.forEach((v) => s.appendChild(new Option(v, v)));
  s.addEventListener("change", () => { page = 0; render(); });
}

let page = 0;
const PER = 50;
let player = null;

function filtered() {
  const lang = $("lang").value, dec = $("decision").value, why = $("reason").value;
  const q = $("q").value.trim().toLowerCase();
  let out = rows.filter((r) => (!lang || r.language_name === lang)
    && (!dec || r.decision === dec) && (!why || r.reasons.includes(why))
    && (!q || (r.transcript + " " + r.checker_transcript + " " + r.source_file)
      .toLowerCase().includes(q)));
  if (dec === "review") out = out.slice().sort((a, b) => b.review_priority - a.review_priority);
  return out;
}

function render() {
  const list = filtered();
  const pages = Math.max(1, Math.ceil(list.length / PER));
  page = Math.min(page, pages - 1);
  $("count").textContent = `${list.length} segments, ${hours(list).toFixed(2)} h`;
  $("page").textContent = `page ${page + 1} of ${pages}`;
  const body = $("rows");
  body.replaceChildren();
  for (const r of list.slice(page * PER, (page + 1) * PER)) {
    const tr = body.insertRow();
    const play = el("button", "", r.audio ? "Play" : "No audio");
    play.disabled = !r.audio;
    play.addEventListener("click", () => {
      if (player) player.pause();
      player = new Audio(r.audio);
      player.play().catch(() => { play.textContent = "No audio"; });
    });
    tr.insertCell().appendChild(play);
    const d = tr.insertCell();
    d.appendChild(el("span", `tag ${r.decision}`, r.decision));
    if (r.reasons.length) d.appendChild(el("div", "reasons", r.reasons.join(", ")));
    const t = tr.insertCell();
    t.appendChild(el("div", "t", r.transcript || "(empty)"));
    t.appendChild(el("div", "c", "checker: " + (r.checker_transcript || "(empty)")));
    tr.appendChild(el("td", "n", r.asr_cer === null ? "" : r.asr_cer.toFixed(2)));
    tr.appendChild(el("td", "n", r.duration_s.toFixed(1)));
    const src = `${r.source_file} @ ${r.start_s.toFixed(1)} s`
      + (r.speakers_resolved === false ? " (speakers unresolved)" : "");
    tr.appendChild(el("td", "reasons", src));
  }
}

summary();
options("lang", "All languages", [...new Set(rows.map((r) => r.language_name))].sort());
options("decision", "All decisions", DECISIONS);
options("reason", "Any reason", [...new Set(rows.flatMap((r) => r.reasons))].sort());
$("q").addEventListener("input", () => { page = 0; render(); });
$("prev").addEventListener("click", () => { page = Math.max(0, page - 1); render(); });
$("next").addEventListener("click", () => { page += 1; render(); });
render();
</script>
</body></html>
"""


def write_report(out: Path) -> Path:
    rows = [{k: r.get(k) for k in FIELDS} for r in read_jsonl(out / "manifest.jsonl")]
    for r in rows:
        r["reasons"] = r["reasons"] or []
        r["transcript"] = r["transcript"] or ""
        r["checker_transcript"] = r["checker_transcript"] or ""
    data = json.dumps(rows, ensure_ascii=False)
    # Inside <script>, only "</" and "<!--" can end or confuse the element; escape every "<".
    data = data.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    path = out / "report.html"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    tmp.replace(path)
    return path


def serve(out: Path, port: int = 8765) -> None:
    path = write_report(out)
    handler = partial(SimpleHTTPRequestHandler, directory=str(out.resolve()))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError:
        raise SystemExit(
            f"port {port} is busy: close the other page server, or open {path}"
        ) from None
    url = f"http://127.0.0.1:{port}/{path.name}"
    print(f"Serving {out} at {url} (only this computer can open it). Ctrl+C to stop.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

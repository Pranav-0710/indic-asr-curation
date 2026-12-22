# ruff: noqa: E501  (figure script: long SVG and label strings)
"""Draw the design doc's figures as SVG from the pipeline's outputs.

uv run python docs/make_figures.py      # reads out/manifest.jsonl and work/faults.json

Writes the SVG figures into docs/. Static images for print, so
every value is labelled on the figure itself.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "docs"
FONT = "Segoe UI, Noto Sans, sans-serif"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS = {"accept": "#0aac23", "review": "#fbb315", "reject": "#dc3c3d"}
LABEL = {"accept": "Accepted", "review": "Review queue", "reject": "Rejected"}
LANGS = [("kn", "Kannada"), ("hi", "Hindi"), ("bn", "Bengali"), ("gu", "Gujarati"), ("ta", "Tamil")]


def svg(w: int, h: int, body: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'height="{h}" font-family="{FONT}" role="img"><title>{escape(title)}</title>'
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>{body}</svg>\n'
    )


def text(x, y, s, size=12, color=INK, weight=400, anchor="start") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'
    )


def manifest() -> list[dict]:
    path = ROOT / "out" / "manifest.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def wrap(s: str, width: int) -> list[str]:
    lines, line = [], ""
    for word in s.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line]


def headline(rows: list[dict]) -> str:
    hours = sum(r["duration_s"] for r in rows) / 3600
    acc = sum(r["duration_s"] for r in rows if r["decision"] == "accept") / 3600
    faults = json.loads((ROOT / "work" / "faults.json").read_text(encoding="utf-8"))["faults"]
    trunc = [f["caught"] for name, f in faults.items() if name.startswith("truncated")]
    tiles = [
        (f"{acc:.2f} h", f"accepted of {hours:.2f} h of speech ({100 * acc / hours:.0f} %)"),
        ("30 / 30", "Tamil transcripts right in a fresh blind audit"),
        (f"{100 * min(trunc):.0f}–{100 * max(trunc):.0f} %", "of planted truncations caught"),
        ("₹20", "per audio hour; everything else runs locally on CPU"),
    ]
    w, h, gap = 760, 92, 12
    tw = (w - 3 * gap) / 4
    body = ""
    for i, (big, small) in enumerate(tiles):
        x = i * (tw + gap)
        body += (
            f'<rect x="{x + 0.5:.1f}" y="0.5" width="{tw - 1:.1f}" height="{h - 1}" rx="8" '
            f'fill="#f6f7f9" stroke="{GRID}"/>'
        )
        body += text(x + 14, 38, big, 26, INK, 600)
        for j, part in enumerate(wrap(small, 30)[:2]):
            body += text(x + 14, 60 + 15 * j, part, 11.5, INK2)
    return svg(w, h, body, "Headline results")


def pipeline() -> str:
    stages = [
        ("Ingest", ["hash · probe", "real bandwidth", "layout: clip,", "two-channel, mono"]),
        ("Segment", ["VAD · speakers", "overlap cut out", "1–20 s turns", "drift-safe diarizer"]),
        (
            "Language ID",
            ["3 votes: acoustic,", "call prior,", "transcript script", "code-mix kept"],
        ),
        ("Transcribe", ["Prisma (ships)", "IndicConformer", "(independent", "checker)"]),
        (
            "Validate",
            ["never averaged:", "hard fail → reject", "doubt → review", "all clean → accept"],
        ),
        ("Export", ["manifest · audio", "train/dev/test", "split by call", "review queue · card"]),
    ]
    w, h, bw, bh, top = 760, 146, 114, 104, 4
    gap = (w - 6 * bw) / 5
    body = (
        '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/>'
        "</marker></defs>"
    )
    for i, (name, lines) in enumerate(stages):
        x = i * (bw + gap)
        fill = "#eaf6ec" if name == "Validate" else "#f3f5f9"
        body += (
            f'<rect x="{x + 0.5:.1f}" y="{top}" width="{bw - 1}" height="{bh}" rx="8" '
            f'fill="{fill}" stroke="{AXIS}"/>'
        )
        body += text(x + bw / 2, top + 22, name, 13, INK, 600, "middle")
        for j, line in enumerate(lines):
            body += text(x + bw / 2, top + 44 + 15 * j, line, 10.5, INK2, 400, "middle")
        if i < 5:
            y = top + bh / 2
            body += (
                f'<line x1="{x + bw + 2:.1f}" y1="{y}" x2="{x + bw + gap - 3:.1f}" y2="{y}" '
                f'stroke="{INK2}" stroke-width="1.5" marker-end="url(#a)"/>'
            )
    note = (
        "every stage: JSONL in, JSONL out · atomic writes · resumable · "
        "thresholds in one hashed config"
    )
    body += text(w / 2, h - 12, note, 11, INK2, 400, "middle")
    return svg(w, h, body, "Pipeline stages")


def yield_chart(rows: list[dict]) -> str:
    data = []
    for code, name in LANGS:
        sub = [r for r in rows if r["language"] == code]
        hours = {k: sum(r["duration_s"] for r in sub if r["decision"] == k) / 3600 for k in STATUS}
        data.append((name, hours))
    w, left, right, row_h, bar_h, top = 760, 78, 110, 28, 16, 36
    h = top + row_h * len(data) + 30
    longest = max(sum(v.values()) for _, v in data)
    scale = (w - left - right) / longest
    body, x_lab = "", 0
    for k in STATUS:
        body += f'<rect x="{left + x_lab}" y="6" width="12" height="12" rx="2" fill="{STATUS[k]}"/>'
        body += text(left + x_lab + 18, 16, LABEL[k], 11.5, INK)
        x_lab += 18 + 7 * len(LABEL[k]) + 24
    bottom = top + row_h * len(data)
    for tick in [0, 0.5, 1.0, 1.5]:
        if tick <= longest:
            x = left + tick * scale
            body += (
                f'<line x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{bottom}" stroke="{GRID}"/>'
            )
            body += text(x, bottom + 16, f"{tick:g} h", 10.5, INK2, 400, "middle")
    for i, (name, parts) in enumerate(data):
        y = top + i * row_h + (row_h - bar_h) / 2
        body += text(left - 8, y + bar_h - 4, name, 12, INK, 400, "end")
        x = left
        for k in STATUS:
            width = parts[k] * scale
            if width > 0.5:
                body += (
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(width - 2, 1):.1f}" '
                    f'height="{bar_h}" rx="3" fill="{STATUS[k]}"/>'
                )
            x += width
        share = 100 * parts["accept"] / sum(parts.values())
        body += text(x + 6, y + bar_h - 4, f"{share:.0f} % accepted", 11, INK)
    body += f'<line x1="{left}" y1="{top - 4}" x2="{left}" y2="{bottom}" stroke="{AXIS}"/>'
    return svg(w, h, body, "Hours per language by decision")


ARROW = (
    '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
    f'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/>'
    "</marker></defs>"
)
BLUE, AMBER, SOFT = "#3b82f6", "#f59e0b", "#f3f5f9"


def box(x, y, w, h, fill=SOFT, stroke=AXIS, rx=8) -> str:
    return (
        f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{w - 1:.1f}" height="{h - 1:.1f}" '
        f'rx="{rx}" fill="{fill}" stroke="{stroke}"/>'
    )


def arrow(x1, y1, x2, y2) -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{INK2}" '
        'stroke-width="1.5" marker-end="url(#a)"/>'
    )


def lines(x, y, rows, size=11, color=INK2, anchor="start", step=15) -> str:
    return "".join(text(x, y + i * step, r, size, color, 400, anchor) for i, r in enumerate(rows))


def segment_fig() -> str:
    """Three tracks over one stretch of a call, and the segments cut from them."""
    w, left, right = 760, 92, 12
    span = w - left - right
    sx = lambda t: left + t / 30 * span  # 30 s of call  # noqa: E731
    body = ARROW
    tracks = [("speech", 24), ("speaker", 54), ("overlap", 84), ("segments", 128)]
    for name, y in tracks:
        body += text(left - 10, y + 13, name, 11.5, INK, 600 if name == "segments" else 400, "end")
        body += f'<line x1="{left}" y1="{y + 9}" x2="{w - right}" y2="{y + 9}" stroke="{GRID}"/>'
    speech = [(0.5, 7.5), (8.0, 13.0), (13.4, 17.0), (19.0, 29.5)]
    speaker = [(0.5, 7.5, BLUE), (8.0, 13.0, AMBER), (13.4, 17.0, BLUE), (19.0, 29.5, AMBER)]
    for a, b in speech:
        body += f'<rect x="{sx(a):.1f}" y="24" width="{sx(b) - sx(a):.1f}" height="18" rx="3" fill="#94a3b8"/>'
    for a, b, c in speaker:
        body += f'<rect x="{sx(a):.1f}" y="54" width="{sx(b) - sx(a):.1f}" height="18" rx="3" fill="{c}"/>'
    body += f'<rect x="{sx(12.2):.1f}" y="84" width="{sx(13.6) - sx(12.2):.1f}" height="18" rx="3" fill="{STATUS["reject"]}"/>'
    segs = [
        (0.5, 7.5, BLUE),
        (8.0, 12.2, AMBER),
        (13.6, 17.0, BLUE),
        (19.0, 24.6, AMBER),
        (24.6, 29.5, AMBER),
    ]
    for a, b, c in segs:
        body += f'<rect x="{sx(a) + 1:.1f}" y="128" width="{sx(b) - sx(a) - 2:.1f}" height="18" rx="3" fill="{c}" fill-opacity="0.85"/>'
    body += text(sx(12.9), 120, "overlap cut out", 10.5, STATUS["reject"], 600, "middle")
    body += f'<line x1="{sx(24.6):.1f}" y1="124" x2="{sx(24.6):.1f}" y2="150" stroke="{INK}" stroke-dasharray="3 2"/>'
    body += text(sx(24.6), 166, "over 20 s: split at the longest pause", 10.5, INK2, 400, "middle")
    body += text(sx(4), 166, "one speaker's turn, 1–20 s, padded 150 ms", 10.5, INK2, 400, "middle")
    body += f'<rect x="{left}" y="182" width="12" height="12" rx="2" fill="{BLUE}"/>' + text(
        left + 18, 192, "speaker A", 11
    )
    body += f'<rect x="{left + 100}" y="182" width="12" height="12" rx="2" fill="{AMBER}"/>' + text(
        left + 118, 192, "speaker B", 11
    )
    body += text(
        w - right,
        192,
        "two-channel calls: the channel is the speaker · mono: ECAPA clusters, drift removed",
        10.5,
        INK2,
        400,
        "end",
    )
    return svg(w, 202, body, "Segmentation: three tracks, one cut")


def lid_fig() -> str:
    w = 760
    body = ARROW
    steps = [
        ("1  Acoustic vote", ["VoxLingua107 scores", "every segment", "(weak on 1–2 s turns)"]),
        (
            "2  Call prior",
            ["only the call's languages", "(≥ 5 % of its speech);", "1.5 s 'Uzbek' → Kannada"],
        ),
        (
            "3  ASR tie-break",
            ["confidence < 0.70:", "decode top two languages,", "keep the one both agree on"],
        ),
        (
            "4  Script vote",
            ["transcript's script must", "match the language, or", "the segment is rejected"],
        ),
    ]
    bw, gap = 172, (w - 4 * 172) / 3
    for i, (title, rows) in enumerate(steps):
        x = i * (bw + gap)
        body += box(x, 4, bw, 92, "#eef4ff" if i == 1 else SOFT)
        body += text(x + 12, 26, title, 12.5, INK, 600)
        body += lines(x + 12, 46, rows, 10.5)
        if i < 3:
            body += arrow(x + bw + 2, 50, x + bw + gap - 3, 50)
    body += text(
        0,
        120,
        "Code-mixed speech is kept and flagged; a turn whose language differs from its call's goes to review.",
        11,
        INK2,
    )
    return svg(w, 128, body, "Language ID: four votes")


def cer_fig() -> str:
    """The CER scale and where accept, review and reject sit."""
    w, left, right = 760, 20, 20
    span = w - left - right
    sx = lambda c: left + c / 1.0 * span  # noqa: E731
    body = ""
    bands = [(0, 0.15, "accept"), (0.15, 0.60, "review"), (0.60, 1.0, "reject")]
    for a, b, k in bands:
        body += f'<rect x="{sx(a):.1f}" y="40" width="{sx(b) - sx(a) - 2:.1f}" height="26" rx="4" fill="{STATUS[k]}"/>'
    body += text(sx(0.075), 58, "accept", 12, "#ffffff", 600, "middle")
    body += text(sx(0.375), 58, "review queue", 12, INK, 600, "middle")
    body += text(
        sx(0.8), 58, "reject: the systems heard different things", 12, "#ffffff", 600, "middle"
    )
    for c in [0, 0.15, 0.60, 1.0]:
        body += text(sx(c), 84, f"{c:g}", 10.5, INK2, 400, "middle")
    body += f'<line x1="{sx(0.04):.1f}" y1="30" x2="{sx(0.04):.1f}" y2="70" stroke="{INK}" stroke-width="2"/>'
    body += text(
        sx(0.04) + 6, 26, "Tamil: 0.04, set by a blind audit (30 / 30 right)", 11, INK, 600
    )
    body += text(
        0,
        104,
        "CER between Prisma and the independent checker, characters not words (Indic words are long), after the same normalisation.",
        11,
        INK2,
    )
    body += text(
        0,
        120,
        "Accept also needs every other check clean (next figure). A language earns a different threshold only from a blind A/B audit.",
        11,
        INK2,
    )
    return svg(w, 128, body, "Accuracy decision on the CER scale")


def decide_fig() -> str:
    w = 760
    body = ARROW
    body += box(0, 30, 150, 112, "#f6f7f9")
    body += text(75, 58, "every signal", 12.5, INK, 600, "middle")
    body += lines(
        75,
        78,
        ["agreement · language", "audio · text checks", "(none is averaged)"],
        10.5,
        INK2,
        "middle",
    )
    lanes = [
        ("any hard failure", "reject", "wrong script, text over silence, loop, CER > 0.60, empty"),
        (
            "any doubt",
            "review",
            "partial agreement, unsure language, cut mid-speech, low SNR, shorter text",
        ),
        ("every check clean", "accept", "two independent systems agree, audio is clean"),
    ]
    for i, (cond, k, why) in enumerate(lanes):
        y = 10 + i * 50
        body += arrow(152, 86, 232, y + 20)
        body += text(240, y + 25, cond, 12, INK, 600)
        body += box(370, y + 4, 92, 32, STATUS[k], STATUS[k], 6)
        body += text(
            416, y + 25, LABEL[k].split()[0], 12, "#ffffff" if k != "review" else INK, 600, "middle"
        )
        body += lines(474, y + 18, wrap(why, 44), 10.5, INK2, step=13)
    body += text(
        0,
        170,
        "Review is ranked: priority = duration × (1 − CER) ÷ number of doubts, so a reviewer's first hour recovers the most audio.",
        11,
        INK2,
    )
    return svg(w, 178, body, "When signals disagree")


def metadata_fig() -> str:
    groups = [
        ("identity", "segment_id (content hash), source, channel, start, end"),
        ("audio", "duration, original format, effective bandwidth, SNR, clipping, overlap"),
        ("speaker", "speaker_id, speakers_resolved, call turn rate"),
        ("language", "language, confidence, runner-up, call set, code_mixed"),
        ("text", "shipped + checker transcripts, CER, confidence, chars/s"),
        ("decision", "accept / review / reject, every reason, review priority, PII flags"),
        ("split", "train / dev / test, by call, never by segment"),
        ("provenance", "config hash, every model's pinned version"),
    ]
    w, cw, ch = 760, 373, 44
    body = ""
    for i, (name, desc) in enumerate(groups):
        x, y = (i % 2) * (cw + 14), (i // 2) * (ch + 8)
        body += box(x, y, cw, ch)
        body += text(x + 12, y + 18, name, 12, INK, 600)
        body += text(x + 12, y + 34, desc, 10.5, INK2)
    h = 4 * (ch + 8) + 14
    body += text(
        0,
        h - 2,
        "One JSONL row per segment, rejects included, so yield and every decision can be audited.",
        11,
        INK2,
    )
    return svg(w, h + 4, body, "Metadata per segment")


def audits_fig() -> str:
    w = 760
    body = ARROW
    audits = [
        (
            "Audit 1",
            "one transcript shown",
            '"loosen to 0.50"',
            INK2,
            "primed: hearing what you read",
        ),
        ("Audit 2 · blind A/B", "band 0.15–0.50", "14 / 30", STATUS["reject"], "overturns audit 1"),
        (
            "Audit 3 · blind A/B",
            "accepted band 0–0.15",
            "26 / 30",
            "#b7791f",
            "all errors above CER 0.04",
        ),
        (
            "Audit 4 · blind A/B",
            "fresh, 0–0.04, rule fixed first",
            "30 / 30",
            STATUS["accept"],
            "Tamil now accepts ≤ 0.04",
        ),
    ]
    bw, gap = 172, (w - 4 * 172) / 3
    for i, (n, band, score, color, note) in enumerate(audits):
        x = i * (bw + gap)
        body += box(
            x, 4, bw, 116, "#eaf6ec" if i == 3 else SOFT, STATUS["accept"] if i == 3 else AXIS
        )
        body += text(x + 12, 24, n, 11, INK2, 600)
        body += text(x + 12, 42, band, 11.5, INK)
        body += text(x + 12, 78, score, 26 if "/" in score else 17, color, 700)
        body += text(x + 12, 104, note, 10.5, INK2)
        if i < 3:
            body += arrow(x + bw + 2, 62, x + bw + gap - 3, 62)
    body += text(
        0,
        140,
        "Blind A/B: both transcripts shown as A and B in random order, never which system wrote which, nor the CER.",
        11,
        INK2,
    )
    return svg(w, 148, body, "Four Tamil audits")


def faults_fig() -> str:
    faults = json.loads((ROOT / "work" / "faults.json").read_text(encoding="utf-8"))["faults"]
    rows = [
        (
            "Another transcript swapped in",
            min(faults["swapped"]["caught"], faults["swapped_same_length"]["caught"]),
        ),
        (
            "A word or phrase looped",
            min(faults["loop_word"]["caught"], faults["loop_phrase"]["caught"]),
        ),
        ("Text in the wrong script", faults["wrong_language"]["caught"]),
        ("Text over near-silent audio", faults["over_silence"]["caught"]),
        ("Last half of the words dropped", faults["truncated_end_50"]["caught"]),
        (
            "30 % of the words dropped",
            min(faults["truncated_end_30"]["caught"], faults["truncated_start_30"]["caught"]),
        ),
        ("One word replaced (tolerated)", faults["one_word_wrong"]["caught"]),
        ("Same error in both systems", faults["shared_error"]["caught"]),
    ]
    w, left, right, rh, bh = 760, 210, 60, 22, 13
    span = w - left - right
    body = ""
    for i, (name, v) in enumerate(rows):
        y = 4 + i * rh
        color = STATUS["accept"] if v >= 0.95 else ("#fbb315" if v >= 0.3 else STATUS["reject"])
        body += text(left - 10, y + bh - 2, name, 11.5, INK, 400, "end")
        body += (
            f'<rect x="{left}" y="{y:.1f}" width="{span:.1f}" height="{bh}" rx="3" fill="{GRID}"/>'
        )
        body += f'<rect x="{left}" y="{y:.1f}" width="{max(v * span, 3):.1f}" height="{bh}" rx="3" fill="{color}"/>'
        body += text(left + span + 8, y + bh - 2, f"{100 * v:.0f} %", 11.5, INK, 600)
    h = 4 + len(rows) * rh + 18
    body += text(
        0,
        h - 4,
        f"Planted one at a time in up to {json.loads((ROOT / 'work' / 'faults.json').read_text(encoding='utf-8'))['accepted_segments']:,} accepted segments (those long enough); caught = no longer accepted.",
        11,
        INK2,
    )
    return svg(w, h + 2, body, "Planted failures caught")


def scale_fig() -> str:
    w = 760
    body = ARROW
    body += box(0, 30, 130, 70)
    body += lines(65, 56, ["raw audio", "object storage", "named by SHA-256"], 11, INK2, "middle")
    body += arrow(132, 65, 168, 65)
    body += box(170, 30, 110, 70)
    body += lines(225, 56, ["job queue", "one file", "= one job"], 11, INK2, "middle")
    for i in range(3):
        y = 4 + i * 42
        body += arrow(282, 65, 318, y + 17)
        body += box(320, y, 170, 34, "#eef4ff")
        body += text(
            405, y + 22, f"worker {i + 1 if i < 2 else 'N'}: all six stages", 11, INK, 400, "middle"
        )
    body += arrow(492, 65, 528, 65)
    body += box(530, 22, 230, 86, "#eaf6ec")
    body += lines(
        645,
        46,
        [
            "3 tiny reduce steps:",
            "corpus language set,",
            "rate bands, split",
            "→ dataset + review queue",
        ],
        11,
        INK,
        "middle",
    )
    rows = [
        ("Prisma", "Batch API instead of 1 req/s REST · ₹20 per audio hour ≈ ₹20,000 per 1,000 h"),
        (
            "Compute",
            "GPUs for the speaker and checker models; measured 0.17× and 0.22× real time on one CPU",
        ),
        (
            "Bottleneck",
            "human review, ~30 % of speech hours: ranked queue, one-click pre-selected transcript, per-language A/B audit",
        ),
        (
            "Safety",
            "outputs keyed by content, so reruns are idempotent and a crashed worker's file is just picked up again",
        ),
    ]
    for i, (k, v) in enumerate(rows):
        y = 150 + i * 20
        body += text(0, y, k, 11.5, INK, 600) + text(86, y, v, 11, INK2)
    return svg(w, 150 + 4 * 20, body, "Scaling to thousands of hours")


def main() -> None:
    rows = manifest()
    for name, content in [
        ("headline.svg", headline(rows)),
        ("pipeline.svg", pipeline()),
        ("yield.svg", yield_chart(rows)),
        ("segment.svg", segment_fig()),
        ("lid.svg", lid_fig()),
        ("cer.svg", cer_fig()),
        ("decide.svg", decide_fig()),
        ("metadata.svg", metadata_fig()),
        ("audits.svg", audits_fig()),
        ("faults.svg", faults_fig()),
        ("scale.svg", scale_fig()),
    ]:
        (HERE / name).write_text(content, encoding="utf-8")
        print(f"wrote docs/{name}")


if __name__ == "__main__":
    main()

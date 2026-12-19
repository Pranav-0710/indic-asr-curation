"""Draw the design doc's figures as SVG from the pipeline's outputs.

uv run python docs/make_figures.py      # reads out/manifest.jsonl and work/faults.json

Writes docs/headline.svg, docs/pipeline.svg and docs/yield.svg. Static images for print, so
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


def main() -> None:
    rows = manifest()
    for name, content in [
        ("headline.svg", headline(rows)),
        ("pipeline.svg", pipeline()),
        ("yield.svg", yield_chart(rows)),
    ]:
        (HERE / name).write_text(content, encoding="utf-8")
        print(f"wrote docs/{name}")


if __name__ == "__main__":
    main()

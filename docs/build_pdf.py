"""Render a docs/*.md file to PDF (Markdown -> HTML -> headless Edge/Chrome print).

uv run python docs/build_pdf.py            # DESIGN.md -> DESIGN.pdf
uv run python docs/build_pdf.py WRITEUP    # WRITEUP.md -> WRITEUP.pdf
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge",
    "google-chrome",
    "chromium",
]
CSS = """
@page { size: A4; margin: 15mm 16mm 15mm 16mm;
        @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt;
                         font-family: "Segoe UI", sans-serif; color: #667; } }
body { font-family: "Segoe UI", "Nirmala UI", "Noto Sans", sans-serif; font-size: 10pt;
       line-height: 1.45; color: #1b1b1f; }
h1 { font-size: 18pt; margin: 0 0 4pt; }
h2 { font-size: 14pt; margin: 16pt 0 6pt; color: #1e3a8a; border-bottom: 1px solid #ccd;
     padding-bottom: 2pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 10pt 0 3pt; break-after: avoid; }
p { margin: 5pt 0; }
li { margin: 3pt 0; }
ul, ol { padding-left: 16pt; margin: 3pt 0; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 9pt; width: 100%; }
tr { break-inside: avoid; }
th, td { border: 1px solid #c8c8d0; padding: 2.5pt 5pt; vertical-align: top; }
th { background: #eef0f5; text-align: left; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f2f3f6;
       padding: 0 2pt; border-radius: 2pt; }
pre { background: #f6f7f9; border: 1px solid #dde; padding: 6pt; font-size: 7.4pt;
      line-height: 1.25; overflow: hidden; break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }
hr { border: none; border-top: 1px solid #ccd; margin: 12pt 0 6pt; }
a { color: #1d4ed8; text-decoration: none; }
img { width: 100%; display: block; margin: 8pt 0 10pt; break-inside: avoid; }
"""


def main(name: str = "DESIGN") -> None:
    md = MarkdownIt("commonmark").enable("table")
    body = md.render((HERE / f"{name}.md").read_text(encoding="utf-8"))
    title = body.partition("<h1>")[2].partition("</h1>")[0] or name
    html = HERE / f"{name}.html"
    html.write_text(
        f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title>'
        f"<style>{CSS}</style></head><body>{body}</body></html>",
        encoding="utf-8",
    )
    browser = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if browser is None:
        sys.exit("no Edge/Chrome found; open the HTML file in docs/ and print to PDF")
    pdf = HERE / f"{name}.pdf"
    subprocess.run(
        [
            browser,
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf}",
            html.as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    html.unlink()
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main(*sys.argv[1:2])

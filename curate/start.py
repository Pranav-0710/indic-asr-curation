"""Guided first run: keys, model access, setup check, audio, run, results page.

    uv run python -m curate start          (start.ps1 / start.sh run this for you)

Asks only what it cannot find out itself, and never prints a key.
"""

from __future__ import annotations

import getpass
import os
import subprocess
import sys
import webbrowser
import zipfile
from pathlib import Path

from .common import ROOT, load_env

MODEL_PAGES = [
    "https://huggingface.co/pyannote/speaker-diarization-3.1",
    "https://huggingface.co/pyannote/segmentation-3.0",
    "https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual",
]
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma"}


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    answer = input(f"{prompt}{suffix}: ").strip().strip('"').strip("'")
    return answer or default


def step(n: int, title: str) -> None:
    print(f"\n── Step {n} of 5: {title} " + "─" * max(0, 50 - len(title)))


def unzip(archive: Path, work: Path) -> Path:
    """Extract an audio zip into work/, refusing any entry that would land outside it."""
    target = (work / "src" / archive.stem).resolve()
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or "__MACOSX" in name or Path(name).name.startswith("._"):
                continue
            if Path(name).suffix.lower() not in AUDIO_EXT:
                continue
            dest = (target / name).resolve()
            if not dest.is_relative_to(target):
                raise SystemExit(f"{archive.name}: unsafe path inside the zip: {name}")
            if dest.exists() and dest.stat().st_size == info.file_size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, dest.open("wb") as out:
                while block := src.read(1 << 20):
                    out.write(block)
    return target


def resolve_src(src: Path, work: Path) -> Path:
    """A folder of audio, or a .zip of one (extracted once into work/src/)."""
    if src.is_file() and src.suffix.lower() == ".zip":
        print(f"unzipping {src.name} ...", flush=True)
        return unzip(src, work)
    return src


def write_env(values: dict[str, str]) -> None:
    env = ROOT / ".env"
    lines = ["# Written by `curate start`. Never commit this file."]
    lines += [f"{k}={v}" for k, v in values.items()]
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for k, v in values.items():
        os.environ[k] = v


def run(work: Path, out: Path) -> None:
    print("Multilingual ASR curation: guided first run. Press Ctrl+C at any time to stop.")
    load_env()

    step(1, "keys")
    have = {k: os.environ.get(k, "").strip() for k in ("HF_TOKEN", "GNANI_API_KEY")}
    if all(v and v != "..." for v in have.values()):
        print("Both keys are already in .env.")
    else:
        print("Two keys are needed. What you type is hidden and saved only in .env here.")
        if not have["HF_TOKEN"] or have["HF_TOKEN"] == "...":
            print("  Hugging Face token: https://huggingface.co/settings/tokens (type: Read)")
            have["HF_TOKEN"] = getpass.getpass("  Paste the Hugging Face token: ").strip()
        if not have["GNANI_API_KEY"] or have["GNANI_API_KEY"] == "...":
            have["GNANI_API_KEY"] = getpass.getpass("  Paste the Gnani Prisma API key: ").strip()
        write_env(have)
        print("Saved to .env.")

    step(2, "model access")
    print("Three models on Hugging Face ask you to accept their terms once (free, one click each).")
    if ask("Open the three pages in your browser now? (y/n)", "y").lower().startswith("y"):
        for url in MODEL_PAGES:
            webbrowser.open(url)
        input("On each page, log in and click to accept. Then press Enter here. ")

    step(3, "setup check")
    from .doctor import run as doctor

    while not doctor(work):
        if not ask("Fix the items above, then try again? (y/n)", "y").lower().startswith("y"):
            raise SystemExit(1)
        load_env()

    step(4, "audio")
    while True:
        src = Path(ask("Path to the audio folder or the .zip (you can drag it into this window)"))
        if src.exists():
            break
        print(f"  Not found: {src}")
    quick = (
        ask(
            "Quick run on 3 recordings (~10 min) or the full run (~4 hours)? (quick/full)",
            "quick",
        )
        .lower()
        .startswith("q")
    )

    step(5, "run")
    cmd = [sys.executable, "-m", "curate", "all", "--src", str(src), "--work", str(work)]
    cmd += ["--out", str(out)] + (["--limit", "3"] if quick else [])
    result = subprocess.run(cmd)
    if result.returncode != 0 and not (out / "manifest.jsonl").exists():
        raise SystemExit("The run stopped; the message above says why. Rerun to resume.")
    print("\nDone. Opening the results page (Ctrl+C here closes it).")
    from .report import serve

    serve(out)

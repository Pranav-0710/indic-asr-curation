"""Check that this machine can run the pipeline, and say how to fix whatever is missing.

    uv run python -m curate doctor

Spends nothing: the Prisma check only opens a TLS connection, it sends no audio. Never prints a
key, only whether it is set.
"""

from __future__ import annotations

import os
import shutil
import socket
import ssl
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from .common import ROOT, load_config

GATED = [
    ("pyannote/speaker-diarization-3.1", "speaker overlap"),
    ("pyannote/segmentation-3.0", "speaker overlap"),
    ("ai4bharat/indic-conformer-600m-multilingual", "the independent ASR checker"),
]
PLACEHOLDERS = {"", "...", "your-key-here", "changeme"}


def check(ok: bool, what: str, fix: str = "") -> bool:
    print(f"  [{'ok' if ok else 'FIX'}] {what}")
    if not ok and fix:
        for line in fix.splitlines():
            print(f"        {line}")
    return ok


def run(work: Path) -> bool:
    print("Checking this machine for the curation pipeline:\n")
    results = [
        check(
            sys.version_info[:2] == (3, 11),
            f"Python {sys.version.split()[0]}",
            "Use Python 3.11: `uv sync` installs it when you run through uv.",
        )
    ]
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    results.append(
        check(
            bool(ffmpeg and ffprobe),
            "ffmpeg and ffprobe on PATH" if ffmpeg and ffprobe else "ffmpeg or ffprobe not found",
            "Install ffmpeg and reopen the terminal:\n"
            "  Windows: winget install Gyan.FFmpeg\n"
            "  macOS:   brew install ffmpeg\n"
            "  Linux:   sudo apt install ffmpeg",
        )
    )
    if ffmpeg:
        probe = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, timeout=30)
        results.append(check(probe.returncode == 0, "ffmpeg runs", "Reinstall ffmpeg."))

    env = ROOT / ".env"
    results.append(
        check(
            env.exists(),
            ".env file present" if env.exists() else ".env file missing",
            "Copy .env.example to .env and fill in the two keys.",
        )
    )
    keys = {}
    for name, where in [
        ("HF_TOKEN", "https://huggingface.co/settings/tokens (a read token is enough)"),
        ("GNANI_API_KEY", "your Gnani Prisma (Vachana) API key"),
    ]:
        value = os.environ.get(name, "").strip()
        keys[name] = value
        is_set = value not in PLACEHOLDERS
        results.append(
            check(
                is_set,
                f"{name} {'set' if is_set else 'missing'}",
                f"Put {name}=... in .env: {where}.",
            )
        )

    if keys["HF_TOKEN"] not in PLACEHOLDERS:
        results += hugging_face(keys["HF_TOKEN"])
    results.append(prisma_reachable())

    try:
        load_config(None)
        results.append(check(True, "config.yaml loads"))
    except Exception as exc:  # noqa: BLE001 - report any parse error plainly
        results.append(check(False, "config.yaml loads", f"config.yaml: {exc}"))

    work.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(work).free / 1e9
    results.append(
        check(
            free_gb >= 8,
            f"{free_gb:.0f} GB free for models and work files",
            "Free at least 8 GB: the models take about 4 GB, work files about 1 GB per audio hour.",
        )
    )

    ok = all(results)
    print(
        "\nAll set. Run:  uv run python -m curate all --src <folder of audio>"
        if ok
        else "\nFix the items marked FIX, then run this check again."
    )
    return ok


def hugging_face(token: str) -> list[bool]:
    try:
        from huggingface_hub import auth_check
        from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
    except ImportError:
        return [check(False, "huggingface_hub installed", "Run `uv sync`.")]
    out = []
    for repo, used_for in GATED:
        url = f"https://huggingface.co/{repo}"
        try:
            auth_check(repo, token=token)
            out.append(check(True, f"Hugging Face access to {repo}"))
        except GatedRepoError:
            out.append(
                check(
                    False,
                    f"{repo} ({used_for}): terms not accepted",
                    f"Open {url}, log in, accept the terms, then rerun this check.",
                )
            )
        except RepositoryNotFoundError:
            out.append(check(False, f"{repo}: token rejected", "Check HF_TOKEN in .env."))
        except (HfHubHTTPError, OSError) as exc:
            out.append(
                check(False, f"{repo}: could not reach Hugging Face", f"{type(exc).__name__}")
            )
    return out


def prisma_reachable() -> bool:
    from .asr import PRISMA_URL

    host = urlparse(PRISMA_URL).hostname or ""
    try:
        with socket.create_connection((host, 443), timeout=10) as raw:
            with ssl.create_default_context().wrap_socket(raw, server_hostname=host):
                pass
        return check(True, f"Prisma endpoint reachable ({host})")
    except OSError as exc:
        return check(
            False,
            f"Prisma endpoint not reachable ({host})",
            f"{type(exc).__name__}: check the network or proxy.",
        )

"""Config, stable IDs and JSONL helpers shared by every stage."""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path | None = None) -> dict[str, Any]:
    path = path or ROOT / "config.yaml"
    text = path.read_text(encoding="utf-8-sig")
    cfg = yaml.safe_load(text)
    # Hash the text with normalised line endings: a Windows checkout gets the same hash.
    normalised = text.replace("\r\n", "\n").encode("utf-8")
    cfg["_hash"] = hashlib.sha256(normalised).hexdigest()[:12]
    return cfg


def load_env() -> None:
    """Read .env into the process environment without printing anything from it."""
    env = ROOT / ".env"
    if not env.exists():
        return
    from dotenv import dotenv_values

    raw = env.read_bytes()
    # PowerShell's `>` writes UTF-16; Notepad may add a BOM. Read whatever the editor wrote.
    encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    for key, value in dotenv_values(stream=io.StringIO(raw.decode(encoding, "replace"))).items():
        if value is not None:
            os.environ.setdefault(key, value.strip())


def segment_id(source_sha: str, channel: int, start_s: float, end_s: float) -> str:
    """The same audio span always gets the same ID, on any machine, in any run."""
    key = f"{source_sha}:{channel}:{start_s:.2f}:{end_s:.2f}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """All rows; a torn last line (process killed mid-append) is dropped, so resuming works."""
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return rows


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write atomically: a stage that dies half-way never leaves a half file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append one row. If a crash tore the last line, cut it off first, so the file stays
    valid JSONL and the torn row is simply redone."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open("rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.seek(0)
                data = f.read()
                f.seek(data.rfind(b"\n") + 1)
                f.truncate()
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

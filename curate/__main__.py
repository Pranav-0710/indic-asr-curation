"""Command line: run the pipeline, one stage or all, resumably.

    uv run python -m curate all --src <audio folder> --work work --out out
    uv run python -m curate segment --src ... --work work      # one stage

Each stage reads the previous stage's JSONL in `work/` and writes its own, so a stage can be
rerun alone after changing its thresholds in config.yaml.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .common import load_config, load_env, read_jsonl

STAGES = ["ingest", "segment", "lid", "asr", "validate", "export"]


def main() -> None:
    parser = argparse.ArgumentParser(prog="curate", description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES + ["all"])
    parser.add_argument("--src", type=Path, help="folder of source audio (ingest)")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--limit", type=int, help="process only the first N sources (smoke test)")
    parser.add_argument(
        "--engine", choices=["prisma", "checker"], help="asr: run one engine (both can run at once)"
    )
    parser.add_argument("--lang", help="asr: only segments whose language (or runner-up) is this")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    load_env()
    cfg = load_config(args.config)
    wanted = STAGES if args.stage == "all" else [args.stage]
    for stage in wanted:
        started = time.perf_counter()
        run_stage(stage, args, cfg)
        print(f"[{stage}] done in {time.perf_counter() - started:.0f} s", flush=True)


def run_stage(stage: str, args: argparse.Namespace, cfg: dict) -> None:
    work = args.work
    if stage == "ingest":
        from .ingest import ingest

        if args.src is None:
            raise SystemExit("ingest needs --src")
        ingest(args.src, work, cfg)
    elif stage == "segment":
        from .segment import segment_all

        sources = read_jsonl(work / "sources.jsonl")
        segment_all(sources[: args.limit] if args.limit else sources, work, cfg)
    elif stage == "lid":
        from .lid import identify

        identify(work, cfg)
    elif stage == "asr":
        from .asr import run_checker, run_prisma, transcribe_all

        if args.engine == "prisma":
            run_prisma(work, cfg, args.lang)
        elif args.engine == "checker":
            run_checker(work, cfg, args.lang)
        else:
            transcribe_all(work, cfg)
    elif stage == "validate":
        from .validate import validate_all

        validate_all(work, cfg)
    elif stage == "export":
        from .export import export

        export(work, args.out, cfg)


if __name__ == "__main__":
    main()

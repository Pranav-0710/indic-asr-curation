"""Command line: run the pipeline, one stage or all, resumably.

    uv run python -m curate start                              # guided first run
    uv run python -m curate doctor                             # check this machine first
    uv run python -m curate all --src <audio folder> --work work --out out
    uv run python -m curate segment --work work                # one stage
    uv run python -m curate report --serve                     # browse and listen to results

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
    parser.add_argument("stage", choices=["start", "doctor", *STAGES, "all", "report"])
    parser.add_argument("--src", type=Path, help="folder or .zip of source audio (ingest)")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--limit", type=int, help="quick run: N sources, the shortest of each layout in turn"
    )
    parser.add_argument(
        "--engine", choices=["prisma", "checker"], help="asr: run one engine (both can run at once)"
    )
    parser.add_argument("--lang", help="asr: only segments whose language (or runner-up) is this")
    parser.add_argument("--serve", action="store_true", help="report: open it in the browser")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    load_env()
    if args.stage == "start":
        from .start import run as start

        start(args.work, args.out)
        return
    if args.stage == "doctor":
        from .doctor import run

        raise SystemExit(0 if run(args.work) else 1)
    if args.stage == "report":
        from .report import serve, write_report

        if not (args.out / "manifest.jsonl").exists():
            raise SystemExit(f"no {args.out / 'manifest.jsonl'} yet: run the pipeline first")
        if args.serve:
            serve(args.out)
        else:
            print(f"wrote {write_report(args.out)}")
        return
    cfg = load_config(args.config)
    wanted = STAGES if args.stage == "all" else [args.stage]
    failures = 0
    for stage in wanted:
        started = time.perf_counter()
        failures += run_stage(stage, args, cfg) or 0
        print(f"[{stage}] done in {time.perf_counter() - started:.0f} s", flush=True)
    if failures:
        raise SystemExit(
            f"{failures} Prisma request(s) failed and those segments went to review; "
            "rerun `python -m curate asr` and then `validate` and `export` to retry them"
        )


def pick_sources(sources: list[dict], n: int) -> list[dict]:
    """A quick run that still shows every path: the shortest clip, two-channel call and mono
    call first, then the next shortest of each in turn."""
    by_layout: dict[str, list[dict]] = {}
    for s in sorted(sources, key=lambda s: (s["duration_s"], s["source_file"])):
        by_layout.setdefault(s["layout"], []).append(s)
    queues = [by_layout[k] for k in sorted(by_layout)]
    picked: list[dict] = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop(0))
    return picked


def run_stage(stage: str, args: argparse.Namespace, cfg: dict) -> int:
    """Run one stage; returns the number of failed API requests (0 for most stages)."""
    work = args.work
    if stage == "ingest":
        from .ingest import ingest
        from .start import resolve_src

        if args.src is None:
            raise SystemExit("ingest needs --src (a folder or .zip of audio)")
        ingest(resolve_src(args.src, work), work, cfg)
    elif stage == "segment":
        from .segment import segment_all

        sources = read_jsonl(work / "sources.jsonl")
        segment_all(pick_sources(sources, args.limit) if args.limit else sources, work, cfg)
    elif stage == "lid":
        from .lid import identify

        identify(work, cfg)
    elif stage == "asr":
        from .asr import run_checker, run_prisma, transcribe_all

        if args.engine == "prisma":
            return run_prisma(work, cfg, args.lang)
        if args.engine == "checker":
            run_checker(work, cfg, args.lang)
            return 0
        return transcribe_all(work, cfg)
    elif stage == "validate":
        from .validate import validate_all

        validate_all(work, cfg)
    elif stage == "export":
        from .export import export

        export(work, args.out, cfg)
    return 0


if __name__ == "__main__":
    main()

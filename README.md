# indic-asr-curation

Turns unlabelled, multi-speaker, multilingual call audio into a supervised ASR dataset:
single-speaker 16 kHz segments, a language per segment, a transcript that two independent ASR
systems agree on, the metadata to trace every label back to its source, and a ranked human-review
queue for everything the machines could not settle.

The design, the reasoning behind each threshold, the results on the sample and the plan for
thousands of hours are in **[docs/DESIGN.md](docs/DESIGN.md)** ([PDF](docs/DESIGN.pdf)).

**On the provided sample** (82 files, 5.5 h, Kannada, Hindi, Bengali, Gujarati, Tamil):

| | |
|---|---|
| Speech kept | 4.59 h in 2,791 segments of up to 20 s (calls cut to 1–20 s) |
| Accepted | **3.09 h (67 %)**: two independent ASR systems agree, every audio and text check clean |
| Review queue | 1.38 h, ranked so a reviewer's first hour recovers the most audio |
| Rejected | 0.12 h |
| Planted failures caught | 100 % of swapped, looped, wrong-language and over-silence transcripts; 99–100 % of 30 % truncations ([§4.3](docs/DESIGN.md)) |
| Human audits | four Tamil audits, three of them blind A/B: they moved Tamil to a stricter threshold, where a fresh audit found 30 of 30 accepted transcripts right (95 % lower bound 89 %) ([§4.2](docs/DESIGN.md)) |
| Cost | Prisma ₹20 per audio hour (≈ ₹106 for this run); everything else runs locally on CPU |

## Run it: one command

Download this repository (**Code → Download ZIP**, then unzip, or `git clone`), open a terminal
in its folder and run:

| Windows (PowerShell) | macOS / Linux |
|---|---|
| `powershell -ExecutionPolicy Bypass -File start.ps1` | `sh start.sh` |

It installs what is missing (uv, which brings Python, and ffmpeg), then asks five things in
plain language:

1. **Two keys**, typed hidden and saved only in a local `.env`: a
   [Hugging Face read token](https://huggingface.co/settings/tokens) and a Gnani Prisma API key.
2. **Model access:** it opens three Hugging Face pages; click "accept" on each, once.
3. **Setup check:** it tests everything and says exactly what to fix if something is missing.
4. **Audio:** drag the folder, or `combined_audio.zip` itself, into the window.
5. **Quick or full:** a quick run of 3 recordings (about 10 minutes) or all 82 (about 4 hours).

When it finishes, the results page opens in your browser: every segment with its decision and
reasons, both transcripts side by side, a play button, and filters by language, decision and
reason. Run it again any time; it resumes where it stopped and never pays Prisma twice.

<details><summary>The same, command by command</summary>

```
uv sync
uv run python -m curate doctor                       # setup check
uv run python -m curate all --src combined_audio.zip --limit 3
uv run python -m curate report --serve               # results page
```

</details>

Everything lands in `out/`: `manifest.jsonl` (one row per segment, including rejects),
`audio/<lang>/*.wav`, `train/dev/test.jsonl`, `review_queue.csv`, `DATASET_CARD.md` and
`report.html`. Reruns resume where they stopped and never pay Prisma twice for the same audio.

![The six pipeline stages](docs/pipeline.svg)

## Run stage by stage

Stage by stage, with a `.env` filled in from [`.env.example`](.env.example) (a Hugging Face
token whose account accepted the terms of the three gated models listed there, and a Prisma key):

```
uv sync
uv run python -m curate ingest   --src path/to/audio
uv run python -m curate segment
uv run python -m curate lid
uv run python -m curate asr --engine prisma &      # the two engines run side by side
uv run python -m curate asr --engine checker
uv run python -m curate validate
uv run python -m curate export --out out
```

or `uv run python -m curate all --src path/to/audio`. Every stage reads the previous stage's
JSONL from `work/` and writes its own, atomically; the ASR stage appends per segment and resumes
where it stopped, so an interrupted run never pays twice. Change a threshold in
[`config.yaml`](config.yaml), rerun `validate` and `export`: nothing upstream is recomputed.

Human audit and calibration:

```
uv run python -m curate.gold sample --lang ta --n 60     # blind labelling page
uv run python -m curate.gold calibrate --labels labels_ta.json
uv run python -m curate.gold pairs --lang ta --n 30 --band 0.15 0.5 --exclude labels_ta.json   # blind A/B audit of a band
uv run python -m curate.gold score-pairs --labels labels_ta_pairs.json --key work/gold/ta_pairs/pairs.json
```

Planted failures: how often each check catches a transcript broken on purpose (no API calls):

```
uv run python -m curate.faults      # writes work/faults.json
```

Tests: `uv run pytest` (decision logic, no audio or models needed). Lint: `uv run ruff check`.

## Layout

| Path | What |
|---|---|
| `curate/audio.py` | ffmpeg decode, effective bandwidth, quality measures |
| `curate/ingest.py` | fingerprint sources, detect layout (pre-cut / dual-channel / mono mix) |
| `curate/segment.py` | VAD, diarization, bleed removal, the 1–20 s single-speaker cut |
| `curate/lid.py` | acoustic language ID constrained by call- and corpus-level priors |
| `curate/asr.py` | Prisma (REST, rate-limited, resumable) and IndicConformer (ONNX, CTC confidence) |
| `curate/textnorm.py` | normalisation, CER, script share, repetition, PII patterns |
| `curate/validate.py` | the accept / review / reject rules and review priority |
| `curate/export.py` | dataset files, call-level splits, dataset card |
| `curate/gold.py` | gold-set sampling, blind labelling pages (single and A/B), threshold calibration |
| `curate/faults.py` | planted failures: recall of each check, without a human or an API |
| `start.ps1`, `start.sh`, `curate/start.py` | one-command guided first run |
| `curate/doctor.py` | setup check with a fix for each problem |
| `curate/report.py` | the results page: filter, compare transcripts, listen |
| `config.yaml` | every threshold, hashed into each manifest row |

No audio, transcript or speaker data is committed: `data/`, `work/` and `out/` are git-ignored.

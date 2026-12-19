<div align="center">

# 🎙️ indic-asr-curation

**Raw multilingual call audio in → a speech-recognition dataset you can trust out.**

Single-speaker segments · a language per turn · transcripts two independent ASR systems agree on ·
every decision explained · a ranked human-review queue for the rest

![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab)
![Tests](https://img.shields.io/badge/tests-47%20passing-0aac23)
![Runs on CPU](https://img.shields.io/badge/runs%20on-CPU-555555)
![Languages](https://img.shields.io/badge/languages-kn%20·%20hi%20·%20bn%20·%20gu%20·%20ta-f59e0b)

**[📄 Design document (4 pages)](docs/DESIGN.pdf)** ·
**[🔬 Technical notes](docs/TECHNICAL_NOTES.md)** ·
**[🚀 Run it](#-run-it-in-one-command)**

</div>

![Headline results](docs/headline.svg)

## 💡 The idea

> **No label enters the training set on the word of a single system.**

Every turn is transcribed by **Gnani Prisma** *and* by an independent open model
(**AI4Bharat IndicConformer**). Every signal can veto; none is averaged. And the checks
themselves are measured: with failures planted on purpose, and with blind human audits.

![The six pipeline stages](docs/pipeline.svg)

## 🚀 Run it in one command

Download the repo (**Code → Download ZIP**, or `git clone`), open a terminal in its folder:

| 🪟 Windows (PowerShell) | 🍎 macOS · 🐧 Linux |
|---|---|
| `powershell -ExecutionPolicy Bypass -File start.ps1` | `sh start.sh` |

It installs what's missing (uv, which brings Python, and ffmpeg), then walks you through five steps:

| | Step | What happens |
|---|---|---|
| 1 | 🔑 **Keys** | paste a [Hugging Face read token](https://huggingface.co/settings/tokens) and a Gnani Prisma key, hidden, saved only in a local `.env` |
| 2 | ✅ **Model access** | it opens three Hugging Face pages; click "accept" once on each |
| 3 | 🩺 **Setup check** | it tests everything and says exactly how to fix anything missing |
| 4 | 🎧 **Audio** | drag in the folder, or `combined_audio.zip` exactly as it came |
| 5 | ⚡ **Quick or full** | 3 recordings in ~10 min, or all 82 in ~4 h |

Then **the results page opens in your browser**: every segment with its decision and reasons,
both transcripts side by side, a ▶ play button, and filters by language, decision and reason.
Stop any time; a rerun resumes where it left off and never pays Prisma twice.

## 📦 What you get

| File in `out/` | What it is |
|---|---|
| `report.html` | the results page: filter, compare transcripts, listen |
| `manifest.jsonl` | one row per segment, **rejects included**, with every reason and model version |
| `audio/<lang>/*.wav` | 16 kHz single-speaker segments, 1–20 s |
| `train/dev/test.jsonl` | splits **by call**, never by segment, so no speaker leaks into test |
| `review_queue.csv` | doubtful segments, ranked so a reviewer's first hour recovers the most audio |
| `DATASET_CARD.md` | hours, yield and reasons per language, config hash, models |

## 🧭 The seven questions, answered

| Question | Answer | Details |
|---|---|---|
| Segment long multi-speaker calls? | 3 tracks (speech, speaker, overlap) → one speaker's turn, 1–20 s, overlap cut out. Channel drift removed before clustering: 5 → 11 of 14 mono calls separated, the rest flagged | [§3.1](docs/TECHNICAL_NOTES.md#31-segmenting-long-multi-speaker-recordings) |
| Language ID on short turns? | 4 votes: acoustic, the call's own languages as a prior, an ASR tie-break, the transcript's script. Code-mixing kept | [§3.2](docs/TECHNICAL_NOTES.md#32-identifying-the-language-even-for-short-turns) |
| Generate transcripts? | Prisma ships the label; IndicConformer (different team, data, architecture) checks it | [§3.3](docs/TECHNICAL_NOTES.md#33-generating-transcripts) |
| Accurate enough? | character error rate between the two: accept ≤ 0.15 (Tamil ≤ 0.04, set by blind audit), review ≤ 0.60, reject above | [§3.4](docs/TECHNICAL_NOTES.md#34-deciding-whether-a-transcript-is-accurate-enough) |
| Wrong, incomplete, hallucinated? | length vs the checker, text over silence, loops, speaking rate, script | [§3.5](docs/TECHNICAL_NOTES.md#35-detecting-incorrect-incomplete-or-hallucinated-transcripts) |
| Signals disagree? | never averaged: any hard failure rejects, any doubt goes to review, only all-clean is accepted | [§3.6](docs/TECHNICAL_NOTES.md#36-when-validation-signals-disagree) |
| Metadata? | identity, audio, speaker, language, text, decision, split and provenance per segment | [§3.7](docs/TECHNICAL_NOTES.md#37-metadata) |

![When signals disagree](docs/decide.svg)

## 📊 Results on the sample

82 files · 5.5 h · Kannada, Hindi, Bengali, Gujarati, Tamil → **4.59 h of speech, 3.09 h accepted**.

![Hours per language by decision](docs/yield.svg)

**The threshold followed the evidence.** Four Tamil audits; the blind ones overturned the first:

![Four Tamil audits](docs/audits.svg)

**The checks are measured.** Every accepted segment broken on purpose, one way at a time:

![Planted failures](docs/faults.svg)

**Cost:** Prisma ₹20 per audio hour (≈ ₹106 for this whole run); everything else runs locally on CPU.
**At scale:** one file = one job, so it shards across any number of workers; human review is the real
bottleneck ([§5](docs/TECHNICAL_NOTES.md#5-scaling-to-thousands-of-hours)).

## 🛠️ For developers

<details><summary><b>Run stage by stage</b></summary>

With a `.env` filled in from [`.env.example`](.env.example):

```
uv sync
uv run python -m curate doctor                   # setup check
uv run python -m curate ingest   --src path/to/audio   # a folder or a .zip
uv run python -m curate segment
uv run python -m curate lid
uv run python -m curate asr --engine prisma &    # the two engines run side by side
uv run python -m curate asr --engine checker
uv run python -m curate validate
uv run python -m curate export --out out
uv run python -m curate report --serve           # results page
```

or `uv run python -m curate all --src path/to/audio [--limit 3]`. Each stage reads the previous
stage's JSONL from `work/` and writes its own atomically. Change a threshold in
[`config.yaml`](config.yaml), rerun `validate` and `export`: nothing upstream is recomputed.

</details>

<details><summary><b>Human audits and planted failures</b></summary>

```
uv run python -m curate.gold sample --lang ta --n 60          # blind labelling page
uv run python -m curate.gold calibrate --labels labels_ta.json
uv run python -m curate.gold pairs --lang ta --n 30 --band 0.15 0.5 --exclude labels_ta.json   # blind A/B audit
uv run python -m curate.gold score-pairs --labels labels_ta_pairs.json --key work/gold/ta_pairs/pairs.json
uv run python -m curate.faults                                # planted failures, no API calls
```

Tests: `uv run pytest` (decision logic; no audio or models needed). Lint: `uv run ruff check`.

</details>

<details><summary><b>Code layout</b></summary>

| Path | What |
|---|---|
| `start.ps1`, `start.sh`, `curate/start.py` | one-command guided first run |
| `curate/doctor.py` | setup check with a fix for each problem |
| `curate/audio.py` | ffmpeg decode, effective bandwidth, quality measures |
| `curate/ingest.py` | fingerprint sources, detect layout (clip / two-channel / mono) |
| `curate/segment.py` | VAD, diarization with drift removal, bleed removal, the 1–20 s cut |
| `curate/lid.py` | acoustic language ID constrained by call- and corpus-level priors |
| `curate/asr.py` | Prisma (rate-limited, resumable) and IndicConformer (ONNX, CTC confidence) |
| `curate/textnorm.py` | normalisation, CER, script share, repetition, PII patterns |
| `curate/validate.py` | the accept / review / reject rules and review priority |
| `curate/export.py` | dataset files, call-level splits, dataset card |
| `curate/report.py` | the results page |
| `curate/gold.py` | blind labelling pages (single and A/B), threshold calibration |
| `curate/faults.py` | planted failures: recall of each check |
| `config.yaml` | every threshold, hashed into each manifest row |

</details>

---

<sub>🔒 No audio, transcript or speaker data is committed: `data/`, `work/` and `out/` are git-ignored.
Model versions are pinned to commits. Built with an AI coding assistant under my direction; the design
decisions and all four Tamil audits are mine. — Jey Pranav</sub>

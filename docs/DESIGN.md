# A multilingual ASR data-curation pipeline

**Jey Pranav** · Data + Solutions assignment, Gnani.ai · December 2026<br>
Code: https://github.com/Pranav-0710/indic-asr-curation · run: `start.ps1` / `start.sh` (one command) ·
full evidence and numbers: [docs/TECHNICAL_NOTES.md](TECHNICAL_NOTES.md)

![Headline results](headline.svg)

**One rule drives the design: no label enters the training set on the word of a single system.**
Two independent ASR systems transcribe every turn, every signal can veto, and the checks
themselves are measured with planted failures and blind human audits.

## 1. What the sample taught me first

| In the 82 files (5.5 h) | So the pipeline |
|---|---|
| 63 short clips; 19 calls of 5–31 min, in 5 languages with English mixed in | trims clips, segments calls |
| 5 calls are stereo with one speaker per channel; 14 are mono mixes | uses the channel as the speaker; diarizes only mono |
| 15 files claim 44–48 kHz but carry telephone audio (99.5 % of energy < 4.2 kHz) | records the *real* bandwidth |
| Acoustic language ID on 1–2 s clips voted Uzbek, Faroese, Romanian | never trusts language ID on a short turn alone |

## 2. The pipeline

![The six pipeline stages](pipeline.svg)

Each stage reads and writes JSONL, can be rerun alone, and resumes where it stopped, so an
interrupted run never pays Prisma twice. Every row carries the source hash, config hash and pinned
model versions.

## 3. The seven questions

### 3.1 Segmenting long multi-speaker recordings

![Segmentation](segment.svg)

- Three tracks at 10 ms (speech from Silero VAD, speaker, overlap from pyannote), then one
  unit-tested cut: **one speaker's turn, 1–20 s**, overlap removed, long turns split at their
  longest pause. Below 1 s a label can't be checked; above 20 s training wastes memory and one bad
  word spoils a long pair.
- **The diarizer is checked, not trusted:** a real two-party call changes speaker several times a
  minute. Slow drift on the phone line was splitting calls into blocks of minutes; subtracting a
  2-minute running mean from the speaker embeddings fixed **5 → 11 of 14** mono calls. The other 3
  are flagged `speakers_resolved: false` instead of guessed.

### 3.2 Language ID, even for short turns

![Language ID](lid.svg)

People rarely switch language between turns of one call, so the call is the prior. Code-mixing
(Kannada with English nouns) is how people speak, so it is **kept** and flagged, not filtered.

### 3.3 Generating transcripts

- **Gnani Prisma** writes the label that ships.
- **AI4Bharat IndicConformer** (different team, data and architecture; runs locally on CPU) is
  the checker. Independence is the point: two systems from different lineages rarely invent the
  *same* wrong word. I run its ONNX files directly, so no downloaded code runs, and keep its
  per-token confidence.

### 3.4 Is a transcript accurate enough?

![CER scale](cer.svg)

### 3.5 Incorrect, incomplete or hallucinated transcripts

| Failure | Caught by | Action |
|---|---|---|
| wrong words / different content | CER 0.15–0.60 / above 0.60 | review / reject |
| **incomplete** (start or end dropped) | shipped text < 85 % of the checker's letters; speaking rate | review |
| **hallucinated** over silence or noise | text where VAD found little speech | reject |
| decoding loops, invented words | repeated n-grams, compressibility; rate > 5 robust SD from the language's median | reject |
| wrong language decoded | script of the text ≠ the language | reject |

### 3.6 When signals disagree

![Decision ladder](decide.svg)

Signals are **never averaged**: two systems agreeing perfectly on the wrong language would score
well. Disagreement is information. In two Tamil calls, both systems were told "Telugu" and agreed
on Telugu-script text; only the rule "a turn in a language other than its call's goes to review"
caught it.

### 3.7 Metadata

![Metadata](metadata.svg)

## 4. Results on the sample

![Hours per language by decision](yield.svg)

All 82 files ran end to end: 4.59 h of speech in 2,791 segments, **3.09 h accepted**. Gujarati's
low yield was predictable before any transcript existed: language ID was unsure on 18 % of its
segments (Kannada: 3 %). 2.19 h of the accepted audio has a resolved speaker.

**The threshold followed the evidence.** I speak Tamil, so I audited it four times:

![Four Tamil audits](audits.svg)

Seeing one fluent transcript makes a listener hear it as right; only blind A/B audits are trusted
for thresholds now.

**The checks are measured.** Every accepted segment was broken on purpose, one way at a time:

![Planted failures](faults.svg)

A single wrong word mostly passes by design (still useful data). An error both systems share is
the known blind spot of agreement: only a human sample of accepted data can bound it.

## 5. Scaling to thousands of hours

![Scaling](scale.svg)

## 6. Limitations

- **Accepted ≠ human-verified.** Precision is measured only for Tamil (30/30, 95 % lower bound
  89 %). Other languages run at 0.15 and need a native speaker's 20-minute blind audit each.
- **Speakers:** 3 of 14 mono calls still can't be separated (two voices no model here tells apart);
  they are flagged.
- **Small sample:** 3–4 calls per language, so test sets are 1–4 minutes and per-language numbers
  are indicative.
- **Code-mixing is undercounted** (English written in Indic script), and **PII checks are shallow**
  (regexes, spoken digits): a release needs a named-entity pass.

---
*Tools: the pipeline, tests and documents were written with an AI coding assistant under my
direction, checked by AI-run code reviews and a fact-check against the data. I made the design
decisions, did all four Tamil audits myself, and checked the results.*

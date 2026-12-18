# A multilingual ASR data-curation pipeline

**Jey Pranav** · Data + Solutions assignment, Gnani.ai · December 2026
Code: ⟨repo link⟩ · runs end to end on the provided sample: `python -m curate all`

## 1. The problem, and what the sample taught me first

The job is to turn raw conversations into training pairs *(audio, text)* that a multilingual
ASR model can learn from without learning our mistakes. Every bad pair costs twice: the model
learns the error, and nobody notices because the dataset looks large. So the pipeline is built
around one rule: **no label enters the training set on the word of a single system.**

Before designing anything I measured the 82 files (5.5 h) in `combined_audio.zip`. Six facts
shaped the design:

| Finding | Consequence |
|---|---|
| 61 files are 0.4–18 s clips; 21 are 5–31 min calls | two entry paths: clips are trimmed, calls are segmented |
| 5 calls are stereo with **one speaker per channel** (L/R correlation ≈ 0, each channel dominant ~half the time) | channel = speaker: no diarization needed, no overlap problem, but bleed between channels must be removed |
| 16 calls are mono mixes of two speakers | diarization + overlap detection |
| Files say 44.1/48 kHz, but **99.5 % of the energy of most sits below 2–4.5 kHz** | they are telephone audio saved at a high rate; the manifest records the *effective* bandwidth so a training run can filter or condition on it |
| Some files have digital silence (−180 dBFS floor) or clipping (up to 0.17 % of samples) | audio checks before any transcript is trusted |
| Acoustic language ID on 1–2 s clips voted *Uzbek, Faroese, Romanian* | per-segment LID alone is unusable on short turns; it needs priors |

The calls are in Kannada (≈110 min), Hindi (≈62), Gujarati (≈58), Bengali (≈53) and Tamil
(≈48), with English mixed in.

## 2. The pipeline on one page

```
               ┌────────── per source ───────────┐  ┌──────────── per segment ────────────┐
 raw audio ──► │ ingest  → segment               │─►│ lid → asr (×2) → validate           │─► export
               │ sha256    precut: trim          │  │ call   Prisma     hard fail → reject │   wav + manifest
               │ probe     dual-channel: VAD per │  │ prior  IndicConf  soft doubt→ review │   splits by call
               │ bandwidth   channel, bleed out  │  │        (+runner-  all clean → accept │   review queue
               │ layout    mono: VAD + diarize,  │  │        up lang)                      │   dataset card
               │             overlap cut out     │  │                                      │
               └─────────────────────────────────┘  └──────────────────────────────────────┘
       every stage: JSONL in, JSONL out, atomic writes, resumable, thresholds in one hashed config
```

Six stages, each a pure step from one JSONL file to the next. A stage can be rerun alone; the
ASR stage appends one line per finished segment, so an interrupted run resumes without paying
for audio twice. Every manifest row carries the source's SHA-256, the config hash and every
model's version, so any label can be traced and reproduced.

## 3. The seven questions

### 3.1 Segmenting long multi-speaker recordings

Everything is reduced to three tracks at 10 ms resolution, then one pure, unit-tested function
cuts them:

- **speech**: Silero VAD;
- **speaker**: who is talking. *Dual-channel*: the channel itself, minus frames where the other
  channel is ≥ 6 dB louder (that is the other speaker's voice bleeding through). *Mono*: ECAPA
  speaker embeddings of 1.5 s speech windows, clustered over the whole call (cosine, average
  linkage, number of speakers chosen by silhouette); each frame takes the majority label of the
  windows covering it. *Clips*: one speaker by construction;
- **overlap**: the number of simultaneous speakers per frame, from pyannote 3.1's segmentation
  model.

This is pyannote 3.1's own two-step design with a cheaper second step. The full pipeline ran at
0.5–1× real time on this laptop's CPU; this version runs at 0.15× with the same speaker
counts on the calls I checked, and on a GPU the full pipeline is a drop-in swap. One finding
on the way: quiet telephone audio is full of denormal floats, which made every neural stage
5–10× slower on CPU until the package set the processor to flush them to zero.

The cut: take runs of one speaker's speech; merge runs separated by < 0.5 s; **cut out overlap**
(a transcript of two voices is never a valid single-speaker label); split anything over 20 s at
its *longest* internal pause; drop anything under 1 s; pad 150 ms without reaching into another
speaker's speech. A 20 s turn with no pause is hard-cut and flagged `cut_mid_speech` for review,
because a word may be sliced.

Why 1–20 s: below 1 s there is too little context for a label to be checked; above ~20 s
attention-based and CTC trainers waste memory on padding, and a long segment is likelier to
contain one bad word that spoils the whole pair.

### 3.2 Identifying the language, even for short turns

Acoustic LID (VoxLingua107 ECAPA) is reliable on 20 s and unreliable on 2 s. But people rarely
switch language *between turns of the same call*. So LID is hierarchical:

1. score every segment;
2. build each call's **language set**: languages holding ≥ 5 % of the call's speech
   (duration-weighted posteriors); clips, which have no call, use the corpus's set;
3. decide each segment **within its set**, renormalised. A 1.5 s turn that voted Uzbek but
   gave Kannada 30 % in a Kannada call becomes Kannada with an honest confidence;
4. if the confidence is still below 0.70, transcribe with the **top two languages** and keep
   whichever the two ASR systems agree on best. Right-language decoding produces agreeing
   text; wrong-language decoding produces two different kinds of nonsense. The ASR vote only
   overturns LID with a clear margin, and such segments go to review;
5. the **script** of the final transcript is a third, independent vote: a "Tamil" segment
   whose transcript is mostly Devanagari is rejected even if both systems agree.

A long segment that confidently votes for a language outside its call's set is flagged
`language_switch`: a real switch or a wrong prior, which only a person can tell apart.

Code-mixing (Kannada with English nouns, Hindi with English verbs) is normal in Indian calls and
is **kept**, labelled with the dominant language, a `code_mixed` flag and the Latin-script share.
Filtering it out would train a model that fails on exactly how people speak.

### 3.3 Generating transcripts

Two systems, chosen to be **independent**:

- **Gnani Prisma** (primary): the production system, told the segment's language. Its text is
  the label that ships.
- **AI4Bharat IndicConformer 600M** (checker): different team, different training data,
  different architecture (Conformer-CTC), runs locally on CPU. I run it straight from its ONNX
  files at a pinned revision. Its model card asks for `trust_remote_code`; I read that code and
  re-implemented the CTC path, so no downloaded Python runs, and I keep what the original throws
  away: per-token probabilities, which give a confidence that Prisma's API does not.

Independence is the point. Two systems trained on the same data make the same mistakes, and
their agreement means little. Two systems from different lineages rarely invent the *same*
wrong word.

### 3.4 Deciding whether a transcript is accurate enough

The main signal is **agreement**: character error rate between the two transcripts after the
same normalisation (Unicode NFC, punctuation and zero-width joiners removed, Indic digits
mapped to ASCII, spaces ignored because systems split Indic words differently). Characters
rather than words because Indic words are long and agglutinative: one wrong suffix makes a
whole word "wrong" while the label is still 90 % right.

- CER ≤ 0.15 and every other check clean → **accept**;
- 0.15–0.60 → **review**;
- \> 0.60 → **reject**: the systems heard different things.

The 0.15 is not a guess. It was **calibrated on a human-audited gold set** (§4): ⟨TBD⟩
Tamil segments sampled across the whole agreement range and labelled blind (the reviewer saw
the audio and the transcript, never the CER or the machine's decision). At CER ≤ 0.15,
⟨TBD⟩ % of segments were judged correct or usable-with-a-minor-slip.

The acceptance rule is language-agnostic: agreement between two systems, a script check and
audio checks mean the same thing in Gujarati as in Tamil. What changes per language is how well
each system knows it, so the pipeline reports yield per language, and the review queue gives
each non-audited language a native-speaker sample before its accepted set is released. In
production I would calibrate each language on its own ~100-segment audit; the tooling
(`curate.gold`) is the same.

### 3.5 Detecting incorrect, incomplete or hallucinated transcripts

| Failure | How it shows | Signal | Action |
|---|---|---|---|
| Wrong words | the two systems differ | CER 0.15–0.60 | review |
| Different content | the two systems differ a lot | CER > 0.60 | reject |
| **Incomplete** (dropped start or end) | one transcript is a substring of the other; too few characters per second | CER, rate below the language's band | review / reject |
| **Hallucinated** text over silence or noise | text where VAD found little speech | `text_over_silence` | reject |
| Decoding loops ("ok ok ok ok") | a word or phrase repeated ≥ 4 times; text over-compressible (zlib ratio > 2.4) | `repetition_loop` | reject |
| Invented words | too many characters per speech-second | rate outside median ± 5 MAD of the language | reject (± 3 MAD: review) |
| Wrong language decoded | script of the text ≠ the language | script share < 0.3 | reject |
| Empty output | nothing returned | `empty_transcript` | reject |

The speaking-rate band is learned per language from that language's confidently agreed
segments (robust median and MAD), because Tamil and Hindi pack different numbers of characters
into a second.

A real example from the sample: a 19 s Bengali turn where Prisma's transcript begins with
"এবার পরে যখন কাকাবাবু…" and the checker's begins mid-sentence, about six seconds later. Each
system alone looks confident; together they give CER 0.40, and the segment goes to review as a
probable incomplete transcript.

### 3.6 When validation signals disagree

Signals are **never averaged**. An average lets a strong signal hide a broken one: two systems
agreeing perfectly on a transcript of the wrong language would score well. Instead:

- any **hard** failure rejects: the pair is certainly unusable, whatever else looks good;
- any **soft** doubt sends the segment to review: low SNR, clipping, overlap, uncertain or
  ASR-overruled language, a cut through speech, a possible phone number, partial agreement;
- only a segment with **every** signal clean is accepted.

Disagreements are information, not noise. LID says Kannada while the ASR vote says Tamil:
review, with both shown. ASR systems agree but the audio is clipped: review, since the
systems may have agreed on a plausible guess. The decision record lists *every* reason, so a
reviewer sees exactly why a segment is there.

The **review queue** is ranked so a reviewer's hour recovers the most training audio:
`priority = duration × (1 − CER) / number of doubts`. A long, nearly agreeing segment with one
doubt comes first; a short one with five doubts comes last. A reviewer's verdicts become new
gold labels, which re-tune the thresholds: the queue shrinks as the pipeline learns.

### 3.7 Metadata

One JSONL row per segment, **including rejects**, so yield and reasons can be audited:

- **identity**: `segment_id` (hash of source SHA-256, channel, start, end: the same span gets
  the same ID on any machine, in any run), `source_file`, `source_sha256`, `channel`,
  `start_s`, `end_s`;
- **audio**: `duration_s`, `sample_rate` (16 kHz), the source's original rate, channels and bit
  depth, **effective bandwidth** and `narrowband`, SNR, clipped share, speech ratio, overlap and
  crosstalk ratio;
- **speaker**: `speaker_id` (call-scoped), the source layout;
- **language**: final language, LID confidence, runner-up, the candidate set, the raw vote,
  `code_mixed`, Latin share;
- **text**: the shipped transcript, the checker transcript, CER/WER between them, checker
  confidence, characters per second;
- **decision**: `accept | review | reject`, all reasons, review priority, `pii` flags;
- **split**: train/dev/test by **call**, never by segment, so no speaker or conversation
  leaks from train into test;
- **provenance**: config hash and the exact version of every model.

## 4. Results on the sample

⟨TBD: table per language: segments, hours, accept / review / reject hours, top reasons⟩

⟨TBD: gold-set calibration table and pipeline-vs-human confusion⟩

⟨TBD: two or three concrete caught failures⟩

## 5. Scaling to thousands of hours

⟨TBD: measured throughput per stage on this laptop; GPU batching plan; sharding by source hash;
cost per 1,000 h for Prisma and compute; what changes at scale (speaker linking across calls,
active-learning review)⟩

## 6. Limitations, honestly

⟨TBD⟩

---
*Tools: the pipeline, tests and this document were written with an AI coding assistant, under
my direction. I made the design decisions, audited the Tamil gold set myself, and checked the
results.*

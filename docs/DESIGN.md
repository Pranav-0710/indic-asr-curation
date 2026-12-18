# A multilingual ASR data-curation pipeline

**Jey Pranav** · Data + Solutions assignment, Gnani.ai · December 2026<br>
Code: https://github.com/Pranav-0710/indic-asr-curation · runs end to end on the provided sample: `python -m curate all`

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

- CER ≤ the language's accept threshold and every other check clean → **accept**;
- above it, up to 0.60 → **review**;
- \> 0.60 → **reject**: the systems heard different things.

The default accept threshold is a strict 0.15. A language earns a looser one only from a
**blind human audit** (`curate.gold`): segments sampled evenly across the agreement range,
labelled by a speaker of the language who sees the audio and the transcript, never the CER or
the machine's decision; precision is reweighted by how many real segments each sampled one
stands for, and a pre-committed rule picks the loosest threshold whose precision is ≥ 95 %.

I audited Tamil, the language I speak (§4.2). The result was not what I expected: Prisma's
transcript was right in all 48 audited segments up to CER 0.60. The disagreement there was the
*checker's* error (its own confidence fell from 0.94 to 0.70 across those bands). So Tamil's
threshold moved to 0.60, and Tamil's accepted share rose from 62 % to 86 %. The other four
languages keep 0.15 until they are audited: the rules are language-agnostic, but how far each
system can be trusted in a language is an empirical fact that has to be measured per language,
not assumed. The cost of that caution is visible and bounded: it is the review queue.

### 3.5 Detecting incorrect, incomplete or hallucinated transcripts

| Failure | How it shows | Signal | Action |
|---|---|---|---|
| Wrong words | the two systems differ | CER 0.15–0.60 | review |
| Different content | the two systems differ a lot | CER > 0.60 | reject |
| **Incomplete** (dropped start or end) | one transcript is a substring of the other; too few characters per second | CER, rate below the language's band | review / reject |
| **Hallucinated** text over silence or noise | text where VAD found little speech | `text_over_silence` | reject |
| Decoding loops ("ok ok ok ok") | a word or phrase repeated ≥ 4 times; text over-compressible (zlib ratio > 2.4, measured per character†) | `repetition_loop` | reject |
| Invented words | too many characters per speech-second | rate outside median ± 5 MAD of the language | reject (± 3 MAD: review) |
| Wrong language decoded | script of the text ≠ the language | script share < 0.3 | reject |
| Empty output | nothing returned | `empty_transcript` | reject |

The speaking-rate band is learned per language from that language's confidently agreed
segments (robust median and MAD), because languages pack different numbers of characters into
a second: measured medians were 15.2 characters per speech-second for Tamil against 10.6 for
Gujarati.

† Measured on raw UTF-8 bytes, as is common for English, the ratio wrongly rejects long natural
Indic sentences: each Indic letter is three bytes sharing a lead byte, so a plain 260-letter
Kannada sentence scored 2.69 and would have been rejected as a loop. Per character it
scores 1.49, in line with English (1.45); real loops score 6–9.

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
review, with both shown. A turn labelled with a language that is not its call's main one goes
to review even when everything else agrees. The sample showed why: in two Tamil calls, LID gave
Telugu to 37 short turns, both ASR systems, told "Telugu", wrote the same Tamil words in Telugu
script, and they agreed. Agreement cannot catch two systems obeying the same wrong
instruction; only the call-level view can. ASR systems agree but the audio is clipped: review, since the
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

### 4.1 What came out

The whole sample went through the pipeline: 82 files, 5.51 h. Segmentation kept 4.61 h of
single-speaker speech in 2,741 segments (median 4.3 s, maximum 20 s). Silence, overlap and
turns under 1 s were dropped.

| Language | Segments | Hours | Accepted | Review | Rejected | Main reasons held back |
|---|---:|---:|---:|---:|---:|---|
| Kannada | 757 | 1.71 | 1.14 h (67 %) | 0.57 h | 0.01 h | cut through continuous speech, partial agreement |
| Hindi | 497 | 0.94 | 0.81 h (86 %) | 0.12 h | 0.01 h | partial agreement, unsure language |
| Bengali | 501 | 0.75 | 0.61 h (82 %) | 0.13 h | 0.00 h | partial agreement |
| Gujarati | 465 | 0.68 | 0.37 h (54 %) | 0.25 h | 0.06 h | partial agreement, unsure language |
| Tamil (audited) | 459 | 0.48 | 0.43 h (89 %) | 0.04 h | 0.02 h | unsure or minority language |
| Telugu, Marathi | 62 | 0.05 | 0.00 h | 0.02 h | 0.03 h | mislabelled turns of Tamil or Gujarati calls |
| **Total** | **2,741** | **4.61** | **3.36 h (73 %)** | **1.12 h** | **0.13 h** | |

The numbers say something about the languages, not only about the pipeline:

- **Gujarati has the lowest yield.** This was already visible before any transcript existed:
  acoustic LID was least sure about the Gujarati calls (window confidence 0.25–0.9), and the
  two ASR systems agree least on Gujarati.
- **Kannada's review queue is mostly `cut_mid_speech`** (111 segments). Its three long
  recordings are 81–96 % speech, conversation with few pauses, so 20 s pieces
  often had to be cut mid-phrase. The transcripts may be fine; the audio edges are the doubt.
- **Rejects are cheap:** 0.13 h, 3 % of segmented audio. The pipeline holds back by sending to
  review, not by throwing away.

Every language has train, dev and test audio, split by call. With only four calls per
language, the test sets are small (0.14 h) and mostly stand-alone clips, because a single call
is bigger than a 10 % share. On a real corpus of thousands of calls the same rule gives
proportional splits.

### 4.2 The human audit (Tamil)

I labelled 58 Tamil segments blind, 12 from each agreement band. I judged Prisma's transcript
against the audio as correct, minor slip, wrong, wrong language, or no speech.

| CER between the two systems | Audited | Correct | Minor slip | Wrong | Checker's mean confidence |
|---|---:|---:|---:|---:|---:|
| 0.00–0.05 | 12 | 12 | 0 | 0 | 0.94 |
| 0.05–0.15 | 12 | 12 | 0 | 0 | 0.90 |
| 0.15–0.30 | 12 | 12 | 0 | 0 | 0.82 |
| 0.30–0.60 | 12 | 12 | 0 | 0 | 0.70 |
| > 0.60 (rejected) | 10 | 7 | 3 | 0 | 0.71 |

- **What the pipeline decided against what I heard:**
  - **Accepted:** 23 of 23 correct.
  - **Review:** 25 of 25 correct.
  - **Rejected:** 7 correct, and 3 with words missing, which I marked as minor slips.
- **Nothing accepted was wrong, and every defect I found was in the rejected band.** The
  incomplete-transcript detection worked as designed.
- **Most disagreement was the checker's fault.** In Tamil, Prisma was more accurate than the
  open checker, so the strict default sent correct transcripts to review. Following the
  pre-committed rule, Tamil's threshold moved to 0.60. Tamil's review queue went from 161
  segments to 48 (−70 %), and no audited error got in.
- **The limits of this evidence:**
  - With 0 errors in 48 segments, the true error rate at that threshold is below about 6 %
    (rule of three, 95 % confidence), not zero.
  - There was one rater, me.
  - The page showed Prisma's text while I listened, which can make errors easier to miss.
  - A production audit would use two raters and show both transcripts in random order.

### 4.3 Failures the pipeline caught, from the sample itself

1. **An incomplete transcript.** A 19 s Bengali turn where the checker's transcript started
   about 6 s late. CER 0.40, sent to review.
2. **Agreement on the wrong language.** In two Tamil calls, 37 short turns were labelled
   Telugu. Both systems wrote the same Tamil words in Telugu script, and they agreed. The rule
   "a turn in a language other than its call's main one needs a person" caught them, after
   agreement and the script check could not.
3. **Missing words.** The three audited transcripts with missing words were all rejected
   automatically.
4. **A bug of my own.** An independent code review of my pipeline found that the
   repetition-loop check, applied as usually done for English, would have silently rejected
   long, clean Indic segments in every language (see the note under §3.5). It was fixed and
   given a regression test before the full run.

## 5. Scaling to thousands of hours

**Measured on this laptop** (Intel Core Ultra 7 155H, CPU only, 5.51 h of audio):

| Stage | Wall time | Real-time factor | What bounds it |
|---|---:|---:|---|
| ingest (hash, probe, decode, bandwidth) | 2 min | 0.006 | disk, ffmpeg |
| segment (VAD, diarization, cut) | 55 min | 0.17 | speaker embeddings on CPU |
| language ID | 14 min | 0.04 | ECAPA on CPU |
| Prisma | 55 min for 2,858 requests | n/a | the 1 request/s limit, not compute |
| checker (IndicConformer) | 64 min for 4.73 h | 0.22 | CPU encoder |
| validate + export | < 1 min | n/a | n/a |

Prisma cost for the run: 4.73 h × ₹20/h ≈ ₹95.

**Design for 1,000+ hours:**

- **The unit of work is one source file,** named by its SHA-256. Every stage is a map over
  files. There are only two small reduce steps: the corpus language set for clips, and each
  language's speaking-rate band. So the pipeline shards across any number of workers, for
  example a job queue over object storage. Because every output is keyed by content, reruns
  are idempotent, and a crashed worker's file is simply picked up again.
- **Use GPUs for the two heavy models.** Diarization would go back to pyannote's full pipeline,
  and the checker would run as batched GPU inference. My CPU numbers scale linearly: about
  18 machine-days per 1,000 h on one laptop. These are measured, and the reason to move to GPUs
  or a CPU pool. I have not benchmarked GPU throughput here, so I don't quote a number for it.
- **Use Prisma Batch, not REST.** At 1 request/s, 1,000 h (≈ 600 k segments at this sample's
  6 s mean) takes about 7 days per API key. The batch API does not count against that limit:
  100 files per job, up to 4 h per file. Cost is ₹20/h, so ₹20,000 per 1,000 h before GST.
- **Human review is the real bottleneck.** The sample sent 24 % of hours to review. At about
  3× real time per reviewer, 1,000 h would need about 700 person-hours. Three levers bring that
  down:
  - calibrate each language on a ~100-segment blind audit, about one native-speaker hour,
    which cut Tamil's queue by 70 %;
  - rank the queue, so the first hours of review recover the most data;
  - feed every review verdict back as gold labels, so thresholds keep improving.
- **Speakers across calls:** cluster the ECAPA embeddings corpus-wide to link the same person
  in different calls. That gives speaker-disjoint test sets, and speaker counts that are real
  rather than per call.
- **Watch each run.** Every run produces a dataset card. A per-language accept rate that drifts
  between runs, or a reason that suddenly dominates, is the alarm that an upstream system or
  the audio changed.

## 6. Limitations, honestly

- **Agreement measures consistency, not truth.** Two systems can share a mistake, as the
  Telugu-script case showed. "Accepted" means machine-agreed and audio-checked, not
  human-verified. Its error rate is known only where a human audited it.
- **Only Tamil is calibrated.** It is the one language I can judge. Kannada, Hindi, Gujarati
  and Bengali run on the strict default, and their review queues need native speakers. Prisma
  being better than the checker in Tamil says nothing yet about the other four languages.
- **Code-mixing is undercounted.** Both systems write English words in the native script (in
  Tamil script, "personal life" becomes "பர்சனல் லைஃப்"), so the Latin-share flag reads ~0 %
  although code-mixing is common. Measuring it properly needs word-level detection of English
  loanwords in Indic script.
- **Diarization is unmeasured against ground truth.** The sample has no reference speaker
  labels. Clustering found two speakers in 11 of the 14 mono calls and one in the other 3,
  which need a listen: one side may be too faint to separate. Overlap came out at a median
  0.8 % of speech (15 % in one call), which is plausible for phone calls but not verified.
- **PII checks are shallow.** Regexes and spoken-digit word lists found nothing. But numbers
  spoken in words, or in a transliterated form, can slip past. A release needs a proper
  named-entity pass and human spot checks.
- **This sample is small:** four calls per language, so per-language statistics are indicative,
  not conclusive.

---
*Tools: the pipeline, tests and this document were written with an AI coding assistant, under
my direction. I made the design decisions, audited the Tamil gold set myself, and checked the
results.*

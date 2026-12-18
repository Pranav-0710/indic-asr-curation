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
| 63 files are 0.35–18 s clips; 19 are 5–31 min calls | two entry paths: clips are trimmed, calls are segmented |
| 5 calls are stereo with **one speaker per channel** (L/R correlation ≈ 0, each channel dominant ~half the time) | channel = speaker: no diarization needed, no overlap problem, but bleed between channels must be removed |
| 14 calls are mono mixes | diarization + overlap detection |
| 21 files say 44.1/48 kHz, but in 17 of them **99.5 % of the energy sits below 4.5 kHz**; 60 of all 82 are telephone-band | the manifest records the *effective* bandwidth so a training run can filter or condition on it |
| Some files hold long digital silence (49 % of one file is below −120 dBFS) or clipping (up to 0.17 % of samples) | audio checks before any transcript is trusted |
| Acoustic language ID on a few 1–2 s clips voted *Uzbek, Faroese, Romanian* | per-segment LID is unreliable on short turns; it needs priors |

The audio (calls and clips together) is in Kannada (≈110 min), Hindi (≈62), Gujarati (≈58),
Bengali (≈53) and Tamil (≈48), with English mixed in.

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
       every stage: JSONL in, JSONL out, atomic writes, resumable; decision thresholds in one hashed config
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

This is pyannote 3.1's own two-step design with a cheaper second step: on this laptop's CPU
the full pipeline measured 0.52× real time, this version 0.15–0.17×. On 5-minute excerpts of
three calls the two agreed (one voice in two, two alternating speakers in the third); on a GPU
the full pipeline is a drop-in swap. One finding on the way: quiet telephone audio is full of
denormal floats; flushing them to zero made the speaker-embedding step on one call go from
170 s to about 20 s.

**The diarizer is checked, not trusted.** A two-party call changes speaker several times a
minute. Measured per call, the labels alternated 2.5–8 times a minute in 5 of the 14 mono
calls. In the other 9 they changed less than once a minute: either one cluster, or two
clusters that split the call into time blocks, which is one voice cut in two by channel
drift, not two people. For those calls the pipeline keeps one speaker ID instead of two
false ones and records the rate (`source_turns_per_min`) on every segment. Full pyannote gave
the same picture on the two of them I ran it on. Whether those recordings are really one voice
or two voices neither diarizer could separate, only listening can settle; until then their
segment boundaries come from pauses alone (§6).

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
  re-implemented the CTC path, so no downloaded Python code runs (the audio preprocessor is a
  TorchScript graph from the same pinned revision), and I keep what the original throws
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

The rule also refuses to extrapolate: the threshold can never exceed the highest CER that was
actually audited.

I audited Tamil, the language I speak (§4.2). The result was not what I expected: Prisma's
transcript was right in all 48 audited segments below CER 0.60, the highest of which was at
0.50. Most of the disagreement was the *checker's* error (its own confidence fell from 0.94 to
0.70 across those bands). So Tamil's threshold moved to 0.50, and Tamil's accepted audio rose
from 65 % to 88 %. A looser threshold has one specific risk: a Prisma transcript that drops
part of the audio could now pass on CER alone. A separate check covers it (§3.5), and §4.3 measures how well. The other
four languages keep 0.15 until they are audited: the rules are language-agnostic, but how far
each system can be trusted in a language is an empirical fact to be measured, not assumed. The
cost of that caution is visible and bounded: it is the review queue.

### 3.5 Detecting incorrect, incomplete or hallucinated transcripts

| Failure | How it shows | Signal | Action |
|---|---|---|---|
| Wrong words | the two systems differ | CER 0.15–0.60 | review |
| Different content | the two systems differ a lot | CER > 0.60 | reject |
| **Incomplete** (dropped start or end) | the shipped text is much shorter than the second opinion; too few characters per second | `shipped_text_shorter` (< 85 % of the checker's letters), CER, rate band | review / reject |
| **Hallucinated** text over silence or noise | text where VAD found little speech | `text_over_silence` | reject |
| Decoding loops ("ok ok ok ok") | the same word or two-word phrase ≥ 4 times in a row; text over-compressible (zlib ratio > 2.4, measured per character†) | `repetition_loop` | reject |
| Invented words | too many characters per speech-second | rate more than 5 robust SD (1.4826 × MAD) from the language's median | reject (3 SD: review) |
| Wrong language decoded | script of the text ≠ the language | script share < 0.3 | reject |
| Empty output | nothing returned | `empty_transcript` | reject |

The speaking-rate band is learned per language from that language's confidently agreed
segments (robust median and MAD), because languages pack different numbers of characters into
a second: measured medians were 15.2 characters per speech-second for Tamil against 10.6 for
Gujarati.

† Measured on raw UTF-8 bytes, as is common for English, the ratio wrongly rejects long natural
Indic sentences: each Indic letter is three bytes sharing a lead byte, so a plain 260-letter
Kannada test sentence scored 2.69 and would have been rejected as a loop. Per character it
scores 1.49. No natural transcript in the sample scores above 1.9, and synthetic loops score
6–12. The two real loops in the sample were short and were caught by the repeat count.

A real example from the sample: a 19 s Bengali turn where Prisma's transcript begins with
"এবার পরে যখন কাকাবাবু…" and the checker's begins mid-sentence, about a third of the way in.
CER 0.37, so it went to review. Here the shipped label was the complete one: CER cannot say
*which* side is incomplete, so this review was a false alarm that costs a reviewer a minute.
The reverse, Prisma dropping audio, is the dangerous case. The length check catches it at any
threshold: it flags 118 segments, 7 of which would otherwise have been accepted.

### 3.6 When validation signals disagree

Signals are **never averaged**. An average lets a strong signal hide a broken one: two systems
agreeing perfectly on a transcript of the wrong language would score well. Instead:

- any **hard** failure rejects: the pair is certainly unusable, whatever else looks good;
- any **soft** doubt sends the segment to review: low SNR, clipping, crosstalk between channels,
  uncertain or ASR-overruled language, a cut through speech, a shorter shipped text, a possible
  phone number, partial agreement (overlap in mono calls is already cut out at segmentation);
- only a segment with **every** signal clean is accepted.

Disagreements are information, not noise. LID says Kannada while the ASR vote says Tamil:
review, with both shown. A turn labelled with a language that is not its call's main one goes
to review even when everything else agrees. The sample showed why: in two Tamil calls, LID gave
Telugu to 37 short turns, and both ASR systems, told "Telugu", wrote Tamil words in Telugu
script. Most of those were already caught by disagreement or empty output, but 3 had the two
systems agreeing and would have been accepted. Agreement cannot catch two systems obeying the
same wrong instruction; only the call-level view can. ASR systems agree but the audio is
clipped: review, since the systems may have agreed on a plausible guess. The decision record lists *every* reason, so a
reviewer sees exactly why a segment is there.

The **review queue** is ranked so a reviewer's hour recovers the most training audio:
`priority = duration × (1 − CER) / number of doubts`. A long, nearly agreeing segment with one
doubt comes first; a short one with five doubts comes last. In production the verdicts would
also feed calibration (not built here). They are a biased sample, since the queue is by
definition the doubtful band, so they can refine the thresholds of that band but do not
replace a stratified audit.

### 3.7 Metadata

One JSONL row per segment, **including rejects**, so yield and reasons can be audited:

- **identity**: `segment_id` (hash of source SHA-256, channel, start, end: the same span gets
  the same ID on any machine, in any run), `source_file`, `source_sha256`, `channel`,
  `start_s`, `end_s`;
- **audio**: `duration_s`, `sample_rate` (16 kHz), the source's original rate, channels and bit
  depth, **effective bandwidth** and `narrowband`, SNR, clipped share, speech ratio, overlap and
  crosstalk ratio;
- **speaker**: `speaker_id` (call-scoped), the source layout, the call's speaker-turn rate;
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
speech in 2,741 segments (median 4.4 s, maximum 20 s). Silence, overlap and turns under 1 s
were dropped.

| Language | Segments | Hours | Accepted | Review | Rejected | Main reasons held back |
|---|---:|---:|---:|---:|---:|---|
| Kannada | 757 | 1.71 | 1.14 h (67 %) | 0.57 h | 0.01 h | cut through continuous speech, partial agreement |
| Hindi | 497 | 0.94 | 0.81 h (86 %) | 0.12 h | 0.01 h | partial agreement, unusual speaking rate, shorter shipped text |
| Bengali | 501 | 0.74 | 0.61 h (82 %) | 0.13 h | 0.00 h | partial agreement, unsure language |
| Gujarati | 465 | 0.68 | 0.37 h (54 %) | 0.25 h | 0.06 h | partial agreement, unsure language, disagreement |
| Tamil (audited) | 459 | 0.48 | 0.42 h (88 %) | 0.04 h | 0.02 h | unsure or ASR-overruled language, disagreement |
| Telugu, Marathi | 62 | 0.05 | 2 clips | 0.02 h | 0.03 h | turns of Tamil or Gujarati calls with another language's label |
| **Total** | **2,741** | **4.61** | **3.35 h (73 %)** | **1.13 h** | **0.13 h** | |

Percentages are of each language's hours. What the numbers say:

- **Gujarati has the lowest yield,** and it was predictable before any transcript existed.
  Acoustic LID was unsure about 18 % of Gujarati segments, against 3 % for Kannada. The two ASR
  systems also agree least on Gujarati (median CER 0.12, against 0.04–0.06 for Hindi, Bengali
  and Kannada).
- **Kannada's review queue is mostly `cut_mid_speech`** (111 segments). All of them come from
  the three Kannada calls whose speaker labels barely alternate (§3.1): long single-label runs
  had to be cut at 20 s. The fourth Kannada call, where the diarizer found two speakers taking
  turns about 8 times a minute, produced none. The transcripts may be fine; the cut edges are
  the doubt.
- **Rejects are cheap:** 0.13 h, under 3 % of segmented audio. The pipeline holds back by
  sending to review, not by throwing away.
- **Two 1-second clips were accepted as Telugu** ("okay madam" and similar). Their language is
  genuinely ambiguous; a clip has no call to supply a prior.

Every language has train, dev and test audio, split by call or stand-alone clip and balanced
per language. But with 3–4 calls per language a single call is larger than a 10 % share, so
each language's test set is only 1–4 minutes, made almost entirely of stand-alone clips. I
checked that no clip is cut from one of the calls: the best audio match of any clip against
any call has a normalised cross-correlation of 0.44, far from a copy. On a corpus of thousands
of calls the same rule gives proportional, conversational test sets. On this sample, the
test set measures clips, not calls.

### 4.2 The human audit (Tamil)

I labelled 58 Tamil segments blind, 12 from each agreement band (the top band had only 10 in
the whole set). Each segment got one of five verdicts: correct, minor slip, wrong, wrong
language, or no speech. The 58 clips hold 4 minutes of audio, and labelling took me about
20 minutes.

| CER between the two systems | Audited | Correct | Minor slip | Wrong | Checker's mean confidence |
|---|---:|---:|---:|---:|---:|
| 0.00–0.05 | 12 | 12 | 0 | 0 | 0.94 |
| 0.05–0.15 | 12 | 12 | 0 | 0 | 0.90 |
| 0.15–0.30 | 12 | 12 | 0 | 0 | 0.82 |
| 0.30–0.60 (highest audited: 0.50) | 12 | 12 | 0 | 0 | 0.70 |
| > 0.60 (always rejected) | 10 | 7 | 3 | 0 | 0.71 |

- **All 48 segments below CER 0.60 were correct.** Under the default 0.15 threshold the
  pipeline had sent 25 of these correct transcripts to review. Under the calibrated 0.50, 42
  are accepted and 6 still go to review for other reasons, such as uncertain language or low
  SNR.
- **The only defects were in the rejected band.** All 3 had words missing. I marked them
  "minor", although the page's own guidance calls missing words "wrong". Counted strictly, the
  rejected band holds 3 errors and the bands below it none. They were caught by plain
  disagreement, not by a dedicated incomplete-transcript check. The other 7 of the 10 rejects
  were correct labels, thrown away by the strict reject rule: in Tamil, the cost of that rule
  is lost data, not bad data.
- **How strong is this evidence?** Not very, and it should be read that way:
  - The same 48 segments chose the threshold, so the precision is in-sample.
  - With no errors observed, the 95 % rule could only pick the top of the range. The cap at
    the highest audited CER is what stopped it at 0.50 instead of 0.60.
  - The band whose decisions changed (0.15–0.50) holds 24 audited segments. Zero errors there
    bounds the error rate below about 12.5 % (rule of three, 95 % confidence), not at zero.
  - There was one rater, me, and the page showed Prisma's text while I listened, which makes
    errors easier to miss.
  - A production audit would use two raters, show both transcripts in random order, and test
    on a fresh sample, not the one that set the threshold.

What the audit did establish is a direction: in Tamil, most disagreement between the two
systems is the open checker's error, not Prisma's. That changed how the Tamil queue should be
read and cut it by almost two-thirds, from 161 segments to 60.

### 4.3 Planted failures: how often each check catches a known error

A human audit is slow and small. To measure the checks themselves, every one of the 1,971
accepted segments was broken in one known way at a time (`curate.faults`), and the unchanged
decision logic was run again. "Caught" means the segment no longer comes out accepted. This
costs no API calls, uses no human labels, and was never used to tune the CER thresholds.

| Planted failure | Planted | Caught | Rejected | Main signal |
|---|---:|---:|---:|---|
| last 30 % of words dropped | 1,826 | 98 % | 7 % | `shipped_text_shorter`, partial agreement |
| first 30 % of words dropped | 1,826 | 97 % | 5 % | `shipped_text_shorter`, partial agreement |
| last half of words dropped | 1,826 | 100 % | 80 % | `shipped_text_shorter`, `asr_disagree` |
| another segment's transcript (same language) | 1,971 | 100 % | 100 % | `asr_disagree` |
| … of similar length | 1,968 | 100 % | 100 % | `asr_disagree`, `rate_unusual` |
| a word or two-word phrase looped | 1,967–1,971 | 100 % | 100 % | `repetition_loop` |
| text in another language's script | 1,971 | 100 % | 100 % | `asr_disagree`, `wrong_script` |
| same text on audio with 5 % speech | 1,971 | 100 % | 100 % | `little_speech`, `rate_implausible` |
| one word replaced | 1,551 | 30 % | 0 % | partial agreement |
| both systems share the same wrong text | 1,968 | 2 % | 0 % | `rate_unusual` |

Three things this showed:

- **The price of Tamil's looser threshold, measured.** At 0.50, CER alone no longer flags a
  Tamil transcript missing 30 % of its words. With the length check at 75 %, only 76 % of such
  truncations were caught (56 % when the start was missing). At 85 %, the catch rate is 93 %
  (85 % for a missing start), and the stricter check costs 5 accepted segments in the whole
  dataset, so I adopted 85 %. At the default 0.15 threshold the catch rate would be 98–100 %.
  The trade-off is explicit: about 0.11 h of Tamil gained, for a known 7–15 % miss rate on
  a 30 % truncation.
- **Single-word slips mostly pass, by design.** That is what "minor" means in the audit: a
  label with one wrong word in fifteen is still useful training data. In Tamil at 0.50, almost
  none are caught (2 %).
- **A shared error is invisible to agreement.** If both systems write the same wrong text, only
  speaking rate or script can object, and they rarely do. This is the limit of a two-system
  design, and the only defence is a human sample of accepted data (§6).

### 4.4 Failures the pipeline caught, from the sample itself

1. **Agreement on the wrong language.** In two Tamil calls, short turns were labelled Telugu,
   and 3 of them had both systems agreeing on Telugu-script text. The rule "a turn in a language
   other than its call's main one needs a person" caught what agreement could not.
2. **A diarizer that looked fine but wasn't.** Speaker counts looked plausible: 2 speakers in 11
   of 14 calls. Only measuring how often the labels alternate showed that 6 of those "two-speaker"
   calls were one voice split into time blocks. They now get one speaker ID, and the rate is
   recorded for review (§3.1).
3. **Missing words.** The three audited Tamil transcripts with missing words were all rejected.
4. **Bugs of my own.** A code review before the full run found that the repetition-loop
   check, measured on bytes as is usual for English, would have rejected long clean segments
   in every Indic language (§3.5). A fact-check of this document against the data found 2 more
   issues:
   - a calibrated threshold could pass a truncated Prisma transcript, which led to the length
     check;
   - the audit's threshold reached past the audited range, which led to the evidence cap.

   The planted failures then showed that the first length check was too loose for Tamil
   (above).

The whole pipeline also runs from a fresh clone: following the README exactly, a clip, a
two-channel call and a mono call went through every stage in 9 minutes, with no manual fixes.

## 5. Scaling to thousands of hours

**Measured on this laptop** (Intel Core Ultra 7 155H, CPU only, 5.51 h of audio):

| Stage | Wall time | Real-time factor | What bounds it |
|---|---:|---:|---|
| ingest (hash, probe, decode, bandwidth) | not logged; seconds per file | n/a | disk, ffmpeg |
| segment (VAD, diarization, cut) | 55 min | 0.17 | speaker embeddings on CPU |
| language ID | 14 min | 0.04 | ECAPA on CPU |
| Prisma | 55 min for 2,858 requests | n/a | the 1 request/s limit, not compute |
| checker (IndicConformer) | 64 min for 4.73 h | 0.14–0.22 | CPU encoder (0.14 steady; the first pass ran slower) |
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
  15–18 machine-days per 1,000 h on one laptop. That is the reason to move to GPUs or a CPU
  pool. I have not benchmarked GPU throughput here, so I quote no number for it.
- **Use Prisma Batch, not REST.** 1,000 raw hours keeps about 840 h of speech, roughly 500 k
  segments at this sample's 6 s mean. At 1 request/s that is about 6 days per API key. The
  batch API avoids that limit by taking whole files. Cost is ₹20/h, so ≈ ₹20,000 per 1,000 h.
- **Human review is the real bottleneck.** The sample sent 24 % of segmented hours to review:
  about 200 h per 1,000 raw hours, or about 600 person-hours if review takes 3× real time (an
  assumption, not measured). Three levers bring that down:
  - a short blind audit per language: 58 segments, about 20 minutes of one native speaker's
    time, cut Tamil's queue by two-thirds;
  - rank the queue, so the first hours of review recover the most data;
  - monitor the diarizer's turn rate per call, so that calls where it failed go to a better
    model instead of into the queue.
- **Speakers across calls:** cluster the ECAPA embeddings corpus-wide to link the same person
  in different calls. That gives speaker-disjoint test sets, and speaker counts that are real
  rather than per call.
- **Watch each run.** Every run produces a dataset card. A per-language accept rate that drifts
  between runs, or a reason that suddenly dominates, is the alarm that an upstream system or
  the audio changed.

## 6. Limitations, honestly

- **Agreement measures consistency, not truth.** Two systems can share a mistake, as the
  Telugu-script case showed. "Accepted" means machine-agreed and audio-checked, not
  human-verified. Its error rate is known only where a human audited it, and a wrong
  transcript that both systems share passes almost always (§4.3).
- **Only Tamil is calibrated, and thinly** (§4.2). It is the one language I can judge.
  Kannada, Hindi, Gujarati and Bengali run on the strict default, and their review queues need
  native speakers. Prisma beating the checker in Tamil says nothing yet about the other four.
- **Speaker separation failed or is unverifiable on 9 of 14 mono calls.** Two diarizers agree
  those calls are dominated by one voice. Nobody has listened, so if two similar voices are
  there, segments may cross a speaker change. This is the weakest part of the
  "single-speaker" claim. The pipeline records the evidence (`source_turns_per_min`), and the
  first fix is to listen to those 9 calls. There are no reference speaker labels, so no
  diarization error rate could be measured.
- **The test split measures clips, not calls,** on this sample (§4.1).
- **Code-mixing is undercounted.** Both systems write English words in the native script (in
  Tamil script, "personal life" becomes "பர்சனல் லைஃப்"), so the Latin-share flag reads ~0 %
  although code-mixing is common. Measuring it needs word-level detection of English loanwords
  written in Indic script.
- **Overlap is plausible but unverified.** The median is 0.8 % of speech. Two calls stand out
  at ~15 %: the two Tamil calls that also produced the Telugu-labelled turns, which suggests
  noisy audio rather than real crosstalk.
- **PII checks are shallow.** Regexes and spoken-digit word lists found nothing. But numbers
  spoken in words, or in a transliterated form, can slip past. A release needs a proper
  named-entity pass and human spot checks.
- **This sample is small:** 3–4 calls per language, so per-language statistics are
  indicative, not conclusive.

---
*Tools: the pipeline, tests and this document were written with an AI coding assistant under
my direction, and checked by AI-run code reviews and a fact-check against the data. I made the design decisions, audited the Tamil gold set myself, and checked the
results.*

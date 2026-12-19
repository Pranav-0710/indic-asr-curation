# A multilingual ASR data-curation pipeline

**Jey Pranav** · Data + Solutions assignment, Gnani.ai · December 2026<br>
Code: https://github.com/Pranav-0710/indic-asr-curation · runs end to end on the provided sample: `python -m curate all --src <audio folder>`

**In short.**
- **Output.** From 5.5 h of calls and clips, 4.59 h of speech: **3.09 h accepted (67 %)**,
  where two independent ASR systems agree and every audio and text check is clean. 1.38 h go
  to a ranked review queue, and 0.12 h are rejected.
- **The checks are measured, not just listed.** On every accepted segment I planted known
  failures, and the checks caught:
  - 100 % of swapped, looped, wrong-language and over-silence transcripts;
  - 99–100 % of transcripts missing 30 % of their words;
  - 1 % of an error both systems share, the known blind spot of agreement (§4.3).
- **Four human audits, and the threshold followed the evidence.** My first Tamil audit,
  which showed Prisma's text, said the threshold could loosen. A blind A/B audit found Prisma's
  transcript the better one in only 14 of 30 of those segments. A blind audit of the accepted
  band found 26 of 30 right, every error above CER 0.04. A fourth, fresh audit at 0.04, with
  the pass mark fixed before labelling, found **30 of 30**, so Tamil now accepts only up to
  0.04 (§4.2).
- **The weakest part:** speaker separation. A fix for channel drift raised the mono calls
  separated from 5 to 11 of 14. In the other 3 (I listened to two), I heard two voices that no model here could
  tell apart, and their segments are flagged `speakers_resolved: false` (§3.1, §6).
- **Cost at scale:** Prisma at ₹20 per audio hour, so ≈ ₹20,000 per 1,000 h. The real
  bottleneck is human review, about 30 % of speech hours (§5).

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
| 21 files say 44.1/48 kHz, but in 15 of them **99.5 % of the energy sits below 4.2 kHz**; 60 of all 82 are telephone-band | the manifest records the *effective* bandwidth so a training run can filter or condition on it |
| Some files hold long digital silence (up to 59 % of one channel is below −120 dBFS) or clipping (up to 0.17 % of samples) | audio checks before any transcript is trusted |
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
- **overlap**: the number of simultaneous speakers per frame, from pyannote's segmentation-3.0
  model (run with a 2.5 s step).

This is pyannote 3.1's own two-step design with a cheaper second step: on this laptop's CPU
the full pipeline measured 0.57× real time, this version 0.15–0.17×. On 5-minute excerpts of
three calls the two agreed (one voice in two, two alternating speakers in the third); on a GPU
the full pipeline is a drop-in swap. One finding on the way: quiet telephone audio is full of
denormal floats; flushing them to zero made the speaker-embedding step on one call go from
170 s to about 20 s.

**The diarizer is checked, not trusted.** A two-party call changes speaker several times a
minute, so the pipeline measures how often each call's labels alternate. The first version
clearly passed that check on only 5 of the 14 mono calls. On the other 9 the labels changed
about once a minute or less (one was borderline at 1.05): either one cluster, or two clusters
that split the call into blocks of minutes. That pattern is not two people taking turns. Slow drift in the phone channel was a
bigger difference than the two voices, and the clustering followed the drift.

The fix is to subtract each speaker embedding's 2-minute running mean before clustering. That
removes slow channel change and keeps what changes turn to turn. With it, 6 of the 9 failing
calls separate into two speakers alternating 4–14 times a minute, like the calls that worked.
The 5 calls that already worked come out essentially unchanged.

The remaining 3 (calls 001, 017 and 023, all Kannada) still show no speaker structure. I listened
to two of them: there are two voices. Neither my diarizer nor full pyannote can tell them apart
on this line; pyannote's own segmentation model hears one voice in every 10-second window, against
85 % of windows with two voices on a call it separates. For those 3 calls the pipeline says so
instead of guessing. Their segments carry `speakers_resolved: false` and the speaker ID
`<call>:unresolved`, so a segment may hold both voices. Their transcripts are still validated
like any other, since an (audio, text) pair is valid ASR data whoever speaks, but they must not
be used for anything speaker-level (§6).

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

The default accept threshold is a strict 0.15, for every language. A language may earn a looser
one only from a **blind A/B audit** (`curate.gold pairs`, which samples exactly the segments
the looser threshold would add). A speaker of the language listens to
segments from the band in question and sees both transcripts as A and B, in a random order,
never knowing which system wrote which, nor the CER or the machine's decision. They pick the
right one, both, or neither.

I learned to insist on that design the hard way, in Tamil, the language I speak (§4.2). My first
audit showed only Prisma's transcript, and I judged all 48 segments below CER 0.60 correct. That
suggested loosening Tamil to 0.50, raising its accepted audio from 68 % to 88 %. A second,
blind A/B audit of fresh segments from exactly that band found Prisma's transcript the better
one in only 14 of 30; the open checker's was better in the other 16. Seeing one plausible
transcript while listening is enough to hear it as right. Two more blind audits then moved
Tamil the other way, to a stricter 0.04 (§4.2). The rules are language-agnostic, but how far
each system can be trusted in a language has to be measured, not assumed. The cost of that caution is visible and bounded:
it is the review queue.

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

† On raw UTF-8 bytes, as usual for English, the ratio rejects long natural Indic sentences:
each Indic letter is three bytes sharing a lead byte, so a plain Kannada test sentence scored
2.69, a "loop". Per character it scores 1.49. No natural transcript in the sample exceeds 1.9,
and synthetic loops score 6–12.

CER is symmetric, so it cannot say *which* side is incomplete. In a 19 s Bengali turn the
checker's transcript started a third of the way in (CER 0.37, review): the shipped label was
the complete one, and the review was a false alarm. The dangerous case is the reverse, Prisma
dropping audio. The length check flags that independently of the CER threshold, as a safety
net for a loosened threshold (§4.3 measures it).

### 3.6 When validation signals disagree

Signals are **never averaged**. An average lets a strong signal hide a broken one: two systems
agreeing perfectly on a transcript of the wrong language would score well. Instead:

- any **hard** failure rejects: the pair is certainly unusable, whatever else looks good;
- any **soft** doubt sends the segment to review: low SNR, clipping, crosstalk between channels,
  uncertain or ASR-overruled language, a cut through speech, a shorter shipped text, a possible
  phone number, partial agreement (overlap in mono calls is already cut out at segmentation);
- only a segment with **every** signal clean is accepted.

Disagreements are information, not noise. A turn labelled with a language that is not its
call's main one goes to review even when everything else agrees. The sample showed why: in two
Tamil calls LID gave Telugu to some short turns, and both ASR systems, told "Telugu", wrote the
Tamil words in Telugu script and agreed. Agreement cannot catch two systems obeying the same
wrong instruction; only the call-level view can. The decision record lists *every* reason, so a
reviewer sees exactly why a segment is there.

The **review queue** is ranked so a reviewer's hour recovers the most training audio:
`priority = duration × (1 − CER) / number of doubts`. A long, nearly agreeing segment with one
doubt comes first; a short one with five doubts comes last. The reviewer sees both transcripts
and may ship either: in Tamil A/B audit 2, the checker's text was the right one in half of
the disagreements. The checker's own confidence was higher when it was (median 0.86 against
0.77), a lead for pre-selecting a transcript, though 30 segments are too few to make it a
rule. Review verdicts could later refine the thresholds of the doubtful band (not built here),
but they are a biased sample and do not replace a blind audit.

### 3.7 Metadata

One JSONL row per segment, **including rejects**, so yield and reasons can be audited:
**identity** (`segment_id`, a hash of source SHA-256, channel, start and end, stable across
machines and runs; source file, channel, times); **audio** (duration, 16 kHz rate, the source's
original format, *effective* bandwidth, SNR, clipping, speech ratio, overlap and crosstalk);
**speaker** (`speaker_id`, `speakers_resolved`, the call's turn rate); **language** (final
language, LID confidence, runner-up, candidate set, raw vote, `code_mixed`, Latin share);
**text** (shipped and checker transcripts, CER/WER, checker confidence, characters per second);
**decision** (accept, review or reject, every reason, review priority, PII flags); **split**
(train/dev/test by call, never by segment); and **provenance** (config hash, every model's
version).

## 4. Results on the sample

### 4.1 What came out

The whole sample went through the pipeline: 82 files, 5.51 h. Segmentation kept 4.59 h of
speech in 2,791 segments (median 4.2 s, maximum 20 s). Silence, overlap and call turns under
1 s were dropped; 4 pre-cut clips shorter than 1 s are kept and rejected as `too_short`.

| Language | Segments | Hours | Accepted | Review | Rejected | Main reasons held back |
|---|---:|---:|---:|---:|---:|---|
| Kannada | 756 | 1.71 | 1.17 h (68 %) | 0.54 h | 0.00 h | cut through continuous speech, partial agreement |
| Hindi | 517 | 0.94 | 0.81 h (87 %) | 0.11 h | 0.01 h | partial agreement, shorter shipped text, unusual rate |
| Bengali | 501 | 0.74 | 0.61 h (82 %) | 0.13 h | 0.00 h | partial agreement, unsure language |
| Gujarati | 475 | 0.68 | 0.36 h (53 %) | 0.25 h | 0.06 h | partial agreement, unsure language, disagreement |
| Tamil (audited, accept ≤ 0.04) | 474 | 0.47 | 0.13 h (28 %) | 0.33 h | 0.01 h | partial agreement, unsure language |
| Telugu, Marathi | 68 | 0.05 | 2 clips | 0.02 h | 0.03 h | turns of Tamil or Gujarati calls with another language's label |
| **Total** | **2,791** | **4.59** | **3.09 h (67 %)** | **1.38 h** | **0.12 h** | |

Percentages are of each language's hours. What the numbers say:

- **Gujarati has the lowest yield,** and it was predictable before any transcript existed.
  Acoustic LID flagged 18 % of Gujarati segments as unsure, against 3 % for Kannada. The two ASR
  systems also agree least on Gujarati (median CER 0.11, against 0.04–0.05 for Hindi, Bengali
  and Kannada).
- **Kannada's review queue is mostly `cut_mid_speech`** (111 segments). All of them come from
  the three Kannada calls whose voices could not be separated (§3.1): with one label for the
  whole call, long runs had to be cut at 20 s. The fourth Kannada call, separated into two
  speakers alternating about 9 times a minute, produced none. The transcripts may be fine;
  the cut edges are the doubt.
- **Speaker-wise data:** 0.90 h of the accepted audio comes from those three calls
  (`speakers_resolved: false`). Filtering on that field leaves 2.19 h of accepted segments
  that each hold one known speaker.
- **Two 1-second clips were accepted as Telugu** ("okay madam" and similar). Their language is
  genuinely ambiguous; a clip has no call to supply a prior.

Each of the five main languages has train, dev and test audio, split by call or stand-alone
clip, per language. With 3–4 calls per language, each test set is only 1–4 minutes: only clips
for Kannada, Hindi, Gujarati and Tamil, and mostly one short two-channel call for Bengali. No clip is cut
from a call (best cross-correlation of any clip against any call: 0.44).

### 4.2 Four human audits (Tamil), and how the threshold followed them

**Audit 1: one transcript shown** (run before the final re-segmentation). I labelled 58 Tamil segments, 12 from each agreement band
(the top band had only 10 in the whole set). The page played the audio and showed Prisma's
transcript, never the CER or the decision, and took one verdict per segment.

| CER between the two systems | Audited | Correct | Minor slip | Wrong | Checker's mean confidence |
|---|---:|---:|---:|---:|---:|
| 0.00–0.05 | 12 | 12 | 0 | 0 | 0.94 |
| 0.05–0.15 | 12 | 12 | 0 | 0 | 0.90 |
| 0.15–0.30 | 12 | 12 | 0 | 0 | 0.81 |
| 0.30–0.60 (highest audited: 0.50) | 12 | 12 | 0 | 0 | 0.70 |
| > 0.60 (always rejected) | 10 | 7 | 3 | 0 | 0.71 |

At face value, Tamil can loosen to 0.50: the only defects, 3 transcripts with missing words
(marked minor, though the page's rubric calls that wrong), were in the always-rejected band.
But one rater saw one transcript while listening, so I ran a test designed to fail it.

**Audits 2–4: blind A/B, fresh segments.** Each audit took 30 new Tamil segments, none
from an earlier audit, and showed both transcripts as A and B in random order, never saying
which system wrote which (`curate.gold pairs`; the key stays off the page). Audit 2 sampled the
band audit 1 would have loosened, audit 3 what was accepted at 0.15, audit 4 the band 0–0.04.

| Blind A/B audit | Both right | Only Prisma right | Only checker right | Neither | Shipped text right (95 % interval) |
|---|---:|---:|---:|---:|---:|
| 2: CER 0.15–0.50 | 0 | 14 | 16 | 0 | 47 % (30–64 %) |
| 3: CER 0–0.15 | 25 | 1 | 4 | 0 | 87 % (70–95 %) |
| 4: CER 0–0.04 | 29 | 1 | 0 | 0 | **100 % (89–100 %)** |

Audit 2 refutes audit 1: Prisma was better in under half of that band. Shown one fluent
transcript, a listener hears it as right. By a policy recorded in `config.yaml`, a
per-language threshold now comes only from an A/B audit.

Audit 3 measured the accepted data: 87 %. All 4 errors sat between CER 0.04 and 0.10, each
time with the checker's text the right one; the 15 segments below 0.04 had none. Choosing 0.04
from those same 30 segments would repeat audit 1's in-sample mistake, so I fixed a rule first
(apply 0.04 only if at least 28 of 30 fresh segments are right) and ran audit 4: 30 of 30.
Tamil now accepts up to 0.04: its accepted audio falls from 0.32 h to 0.13 h, and the rest goes
to review with both transcripts shown.

### 4.3 Planted failures: how often each check catches a known error

A human audit is slow and small. To measure the checks themselves, every one of the 1,737
accepted segments was broken in one known way at a time (`curate.faults`), and the unchanged
decision logic was run again. "Caught" means the segment no longer comes out accepted. This
costs no API calls, uses no human labels, and was never used to tune the CER thresholds.

| Planted failure | Planted | Caught | Rejected | Main signal |
|---|---:|---:|---:|---|
| last 30 % of words dropped | 1,624 | 100 % | 5 % | `shipped_text_shorter`, partial agreement |
| first 30 % of words dropped | 1,624 | 99 % | 4 % | `shipped_text_shorter`, partial agreement |
| last half of words dropped | 1,624 | 100 % | 80 % | `shipped_text_shorter`, `asr_disagree` |
| another segment's transcript (same language) | 1,737 | 100 % | 100 % | `asr_disagree` |
| … of similar length | 1,733 | 100 % | 100 % | `asr_disagree`, `shipped_text_shorter` |
| a word or two-word phrase looped | 1,735–1,737 | 100 % | 100 % | `repetition_loop` |
| text in another language's script | 1,737 | 100 % | 100 % | `asr_disagree`, `wrong_script` |
| same text on audio with 5 % speech | 1,737 | 100 % | 100 % | `little_speech`, `rate_implausible` |
| one word replaced | 1,426 | 36 % | 0 % | partial agreement |
| both systems share the same wrong text | 1,733 | 1 % | 0 % | `rate_unusual` |

Three things this showed:

- **What a looser threshold costs, measured.** With Tamil at 0.50, CER alone misses 30 %
  truncations. The length check at 75 % of the checker's letters catches 76 % of Tamil
  end-truncations; at 85 %, 94 % (84 % of start-truncations), for a cost of 7 accepted
  segments overall, so it stays at 85 %. At today's thresholds it adds nothing measurable: the CER
  rule catches the same truncations, and the length check is a safety net for looser thresholds.
- **Single-word slips mostly pass, by design.** That is what "minor" means: a label with one
  wrong word in fifteen is still useful training data. 36 % are caught overall.
- **A shared error is invisible to agreement.** If both systems write the same wrong text, only
  speaking rate or script can object, and they rarely do. This is the limit of a two-system
  design, and the only defence is a human sample of accepted data (§6).

### 4.4 Failures the pipeline caught, from the sample itself

1. **Agreement on the wrong language.** In two Tamil calls, 43 short turns were labelled
   Telugu, and 2 of them had both systems agreeing on Telugu-script text, with nothing else
   wrong. The rule "a turn in a language other than its call's main one needs a person"
   caught what agreement could not.
2. **A diarizer that looked fine but wasn't.** Speaker counts looked plausible: 2 speakers in 11
   of 14 calls. Only measuring how often the labels alternate showed that about half of those
   "two-speaker" calls were split into blocks of minutes, following channel drift, not voices.
   Removing the drift fixed 6 calls; the 3 it could not fix are flagged (§3.1).
3. **My own primed audit.** Audit 1 would have loosened Tamil and accepted about 0.09 h of
   transcripts that are wrong about half the time. A blind A/B audit caught it (§4.2).
4. **Bugs of my own.** A code review found that the repetition check, measured on bytes as
   usual for English, would have rejected long clean Indic segments (§3.5). A fact-check of this
   document against the data found that a loosened threshold could pass a truncated transcript,
   which led to the length check (§4.3).

The whole pipeline also runs from a fresh clone: following the README exactly, a clip, a
two-channel call and a mono call went through every stage in 9 minutes, with no manual fixes.

## 5. Scaling to thousands of hours

**Measured on this laptop** (Intel Core Ultra 7 155H, CPU only, 5.51 h of audio):

| Stage | Wall time | Real-time factor | What bounds it |
|---|---:|---:|---|
| ingest (hash, probe, decode, bandwidth) | not logged; seconds per file | n/a | disk, ffmpeg |
| segment (VAD, diarization, cut) | 55 min | 0.17 | speaker embeddings on CPU |
| language ID | 9 min | 0.03 | ECAPA on CPU |
| Prisma | 63 min for 3,257 requests | n/a | the 1 request/s limit, not compute |
| checker (IndicConformer) | 68 min for 5.28 h | 0.22 overall | CPU encoder (0.14 steady; the first pass and the runner-up-language pass ran slower) |
| validate + export | < 1 min | n/a | n/a |

Prisma cost, including a rerun of 399 re-segmented turns: 5.28 h × ₹20/h ≈ ₹106.

**Design for 1,000+ hours:**

- **The unit of work is one source file,** named by its SHA-256. Every stage is a map over
  files. There are only three small reduce steps: the corpus language set for clips, each
  language's speaking-rate band, and the per-language split assignment. So the pipeline shards across any number of workers, for
  example a job queue over object storage. Because every output is keyed by content, reruns
  are idempotent, and a crashed worker's file is simply picked up again.
- **GPUs for the two heavy models** (full pyannote, batched checker). On one CPU laptop the
  measured rates come to 15–18 machine-days per 1,000 h. I have not benchmarked GPUs, so I
  quote no number.
- **Prisma Batch, not REST.** 1,000 raw hours is roughly 500 k segments, about 6 days at
  1 request/s; the batch API takes whole files instead. ₹20/h, so ≈ ₹20,000 per 1,000 h.
- **Human review is the real bottleneck.** The sample sent 30 % of segmented hours to review:
  about 250 h per 1,000 raw hours, or about 750 person-hours if review takes 3× real time (an
  assumption, not measured). Four levers bring that down:
  - a blind A/B audit per language (30 segments, about 20 minutes of a native speaker) to
    decide with evidence whether its threshold should loosen or tighten;
  - pre-select the transcript the evidence favours (§3.6), so most verdicts are one click;
  - rank the queue, so the first hours of review recover the most data;
  - send calls that fail the diarizer's turn-rate check to a better model, not to the queue.
- **Speakers across calls:** cluster ECAPA embeddings corpus-wide to link the same person in
  different calls, for speaker-disjoint test sets.
- **Watch each run.** A per-language accept rate that drifts between runs' dataset cards is
  the alarm that an upstream system or the audio changed.

## 6. Limitations, honestly

- **Agreement measures consistency, not truth.** Two systems can share a mistake, as the
  Telugu-script case showed. "Accepted" means machine-agreed and audio-checked, not
  human-verified. Its error rate is known only where a human audited it, and a wrong
  transcript that both systems share passes almost always (§4.3).
- **Accepted precision is measured for Tamil only:** 30 of 30 at the new 0.04 threshold
  (95 % lower bound 89 %), after 87 % at 0.15 (§4.2). Other languages run on 0.15 and are
  bounded only by the planted failures; if they behave like Tamil did, about one accepted
  segment in eight may hold a wrong word. A blind audit of accepted segments per language, with
  native speakers, is the first thing to add; I can judge only Tamil.
- **Speaker separation fails on 3 of 14 mono calls,** with 0.90 h of accepted audio. I heard two
  voices in two of them; no model here separates them. Their segments may hold both voices
  and are flagged `speakers_resolved: false`. The 6 calls fixed by drift removal were checked
  by their turn rate, not by listening. There are no reference speaker labels, so no
  diarization error rate could be measured. Next steps: a speaker-change model trained on
  telephone Indic speech, or a human pass to mark turns on such calls.
- **The test split is mostly clips, not calls,** on this sample (§4.1).
- **Code-mixing is undercounted.** Both systems write English words in the native script (in
  Tamil script, "personal life" becomes "பர்சனல் லைஃப்"), so the Latin-share flag reads ~0 %
  although code-mixing is common. Measuring it needs word-level detection of English loanwords
  written in Indic script.
- **Overlap is plausible but unverified.** The median is 0.8 % of speech (from the overlap
  tracks; the manifest's `source_overlap_share` is a share of the whole call). Two calls stand out
  at ~15 %: the two Tamil calls that also produced the Telugu-labelled turns, which suggests
  noisy audio rather than real crosstalk.
- **PII checks are shallow.** Regexes and spoken-digit word lists found nothing. But numbers
  spoken in words, or in a transliterated form, can slip past. A release needs a proper
  named-entity pass and human spot checks.
- **This sample is small:** 3–4 calls per language, so per-language statistics are
  indicative, not conclusive.

---
*Tools: the pipeline, tests and this document were written with an AI coding assistant under
my direction, and checked by AI-run code reviews and a fact-check against the data. I made the
design decisions, did all four Tamil audits myself, and checked the results.*

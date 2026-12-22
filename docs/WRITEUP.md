# Building a Scalable Multilingual ASR Dataset Curation Pipeline

**Jey Pranav** · Assignment write-up, Data + Solutions role, Gnani.ai · December 2026

*This document is the complete submission: it can be evaluated without opening anything else.*

**▶ Optional:** [Watch the 3-minute explainer video](https://drive.google.com/file/d/1TYLLD4FX6llPCsPAZINBfNAsof_MQjwC/view) (captioned; no sign-in needed)

## 1. Summary

The task is to turn unlabelled, multi-speaker, multilingual call audio into *(audio, text)* pairs
that are safe to train an ASR model on. I designed the pipeline, built it, and ran it on all 82
files of the sample dataset.

![Headline results](headline.svg)

**One rule drives the design: no label enters the training set on the word of a single system.**
Two independent ASR systems transcribe every segment. Any failed check can veto a segment, and
every segment ends as *accept*, *review* or *reject* with its reasons recorded.

| Question in the assignment | Short answer | Section |
|---|---|---|
| 1. Segment long, multi-speaker recordings | Find speech, speaker and overlap; cut one speaker's turn, 1–20 s | 4.1 |
| 2. Identify language, even for short turns | Score each turn, then decide using the whole call's languages | 4.2 |
| 3. Generate transcripts | Gnani Prisma writes the label; IndicConformer writes an independent second one | 4.3 |
| 4. Accurate enough for training? | The two transcripts must agree closely (character error rate), and every other check must pass | 4.4 |
| 5. Incorrect, incomplete, hallucinated | A specific check for each failure type, tested with planted errors | 4.5 |
| 6. Signals disagree | Never average: a hard failure rejects, any doubt goes to a person | 4.6 |
| 7. Metadata | Identity, audio, speaker, language, text, decision, split and provenance per segment | 4.7 |

| Expected deliverable | What the pipeline produced from the sample |
|---|---|
| Audio segments, single channel, speaker-wise | 2,791 mono 16 kHz segments, 1–20 s apart from 4 shorter clips (rejected). Speakers are separated in every recording except 3 calls, which are flagged |
| Validated transcripts | 3.09 h accepted; both systems' transcripts kept on every row |
| Language | Kannada, Hindi, Bengali, Gujarati, Tamil, each with a confidence |
| Relevant metadata | One JSON row per segment: duration, sampling rate, speaker ID and more (4.7) |
| Confidence-based filtering, human-review flags | Accept / review / reject with reasons; 1.38 h in a ranked review queue |

<div style="break-before: page"></div>

## 2. What the sample data showed

I measured the 82 files (5.5 h) before designing anything. These findings shaped the pipeline.

| Finding | Design decision |
|---|---|
| 63 files are short clips (0.35–18 s); 19 are calls of 5–31 minutes | Clips are trimmed; calls are segmented |
| 5 calls are stereo with one speaker on each channel | The channel is the speaker; only the other side's voice leaking in is removed |
| 14 calls are mono, with all speakers mixed | Speaker separation (diarization) and overlap detection |
| 15 files claim 44–48 kHz but carry only telephone-quality audio (99.5 % of energy below 4.2 kHz) | The *real* bandwidth is recorded, so training can filter on it |
| Some files have long digital silence or clipping | Audio checks run before any transcript is trusted |
| Language ID on some 1–2 s clips answered Uzbek, Faroese or Romanian | Language is never decided from a short turn alone |

## 3. The pipeline

![The six pipeline stages](pipeline.svg)

Each stage reads and writes simple JSON-lines files, so any stage can be rerun alone. The
transcription stage resumes where it stopped, so an interrupted run never pays for the same audio
twice.

| Job | Tool | Why this one |
|---|---|---|
| Find speech | Silero VAD | Small, fast on CPU |
| Find overlap | pyannote segmentation 3.0 | Detects several speakers talking at once |
| Separate speakers | ECAPA voice embeddings + clustering | pyannote's two-step approach at about a quarter of the CPU time (0.15–0.17× real time against 0.57×) |
| Identify language | VoxLingua107 ECAPA | Covers all the sample's languages |
| Write the transcript | Gnani Prisma v2.5 | Production system for Indian languages |
| Check the transcript | AI4Bharat IndicConformer 600M | Different team, data and architecture; runs locally |

## 4. The seven questions

### 4.1 How would you segment long recordings with multiple speakers?

![Segmentation](segment.svg)

1. **Build three tracks** at 10 ms steps: is there speech, who is speaking, and are two people
   talking at once.
2. **Cut one speaker's turn at a time.** Pieces of the same turn less than 0.5 s apart are joined.
   Overlapped speech is removed, because a transcript of two voices is not a valid label for one.
3. **Keep segments between 1 and 20 s.** Under 1 s there is too little context to check a label.
   Over 20 s, training wastes memory and one bad word spoils a long pair. Longer turns are split at
   their longest pause; if there is no pause, the segment is flagged `cut_mid_speech` for review.
4. **Pad by 0.15 s** so that word edges are not clipped, without reaching into another speaker.

**The speaker labels are checked, not trusted.** In a real two-person call the speaker changes
several times a minute, so I measure that rate for every call. The first version clearly passed on
only 5 of the 14 mono calls: slow drift in the phone line looked like a change of speaker.
Subtracting a 2-minute running average from the voice embeddings raised this to **11 of 14**. The
other 3 are marked `speakers_resolved: false` rather than guessed.

### 4.2 How would you identify the language, even for short utterances?

![Language ID](lid.svg)

People rarely change language between turns of the same call, so the call helps decide its short
turns:

1. Score every segment with the acoustic model.
2. Add up the scores over the call. Languages with at least 5 % of its speech become the candidates.
3. Decide each segment among those candidates only. A 1.5 s turn that scored highest for Uzbek but
   30 % for Kannada, in a Kannada call, becomes Kannada.
4. If confidence is still below 0.70, transcribe in the top two languages. The correct language
   makes the two ASR systems agree; the wrong one produces two different kinds of nonsense.
5. Check the script of the final text. A "Tamil" segment written mostly in Devanagari is rejected.

**Mixed speech is kept.** Kannada or Hindi with English words is how people really speak, so it is
kept and labelled with the main language, not filtered out.

### 4.3 How would you generate transcripts?

Every segment is transcribed twice, by two **independent** systems:

- **Gnani Prisma** is told the segment's language and writes the label that goes into the dataset.
- **AI4Bharat IndicConformer** writes a second transcript, used only for checking. It also gives a
  confidence score, which is stored.

Independence is what makes the check useful. Two systems trained on the same data make the same
mistakes. Two systems with different origins rarely invent the *same* wrong word.

### 4.4 How would you decide a transcript is accurate enough?

The main signal is the **character error rate (CER)** between the two transcripts, after removing
differences that do not matter (punctuation, spacing, digit style). I use characters, not words,
because words in Indian languages are long: one wrong suffix would mark a whole word as wrong.

![CER scale](cer.svg)

- **Accept:** CER up to 0.15 **and** every other check clean.
- **Review:** CER from 0.15 to 0.60, or any doubt from another check.
- **Reject:** CER above 0.60, because the two systems heard different things.

**The threshold is set by evidence, per language.** I speak Tamil, so I audited Tamil by listening
to segments without knowing which system wrote which transcript. The results moved its accept
threshold to a stricter 0.04 (section 5.2). The other languages stay at 0.15 until a native speaker
does the same audit.

### 4.5 How would you find incorrect, incomplete or hallucinated transcripts?

| Problem | How it is detected | Action |
|---|---|---|
| **Incorrect:** some wrong words | The two transcripts partly differ (CER 0.15–0.60) | Review |
| **Incorrect:** different content | The two transcripts mostly differ (CER above 0.60) | Reject |
| **Incorrect:** wrong language | The script does not match the language | Reject |
| **Incomplete:** start or end missing | Prisma's text has under 85 % of the checker's letters | Review |
| **Incomplete:** nothing returned | Empty transcript | Reject |
| **Hallucinated:** text over silence or noise | There is text, but almost no speech was detected | Reject |
| **Hallucinated:** stuck in a loop | The same word or phrase 4 or more times in a row, or text that compresses too well | Reject |
| **Hallucinated:** invented words | Far too many characters per second for that language | Reject; review if borderline |

Normal speaking rate is learned per language from the data, because it differs: the typical rate
was 15.2 characters per second of speech in Tamil and 10.6 in Gujarati.

### 4.6 What happens when validation signals disagree?

![Decision ladder](decide.svg)

**Signals are never averaged.** An average lets one strong signal hide a broken one: two systems
that agree perfectly in the wrong language would still score well. Instead, a certain failure
rejects, any doubt goes to a person, and only a fully clean segment is accepted.

**A real case from the sample.** Some short turns in two Tamil calls were labelled Telugu. Both ASR
systems were told "Telugu", and on 2 of those turns they agreed on Telugu-script text. Agreement
could not catch this. The rule "a turn in a language other than its call's main one goes to review"
did.

**The review queue is ranked** so that each hour of human work recovers the most training audio:
long segments with nearly matching transcripts and a single doubt come first. The reviewer sees
both transcripts and every reason, and can choose either text.

### 4.7 What metadata would you retain?

![Metadata](metadata.svg)

Every segment gets a row, **including rejected ones**, so results can be audited. An example, with
invented text and values and some fields left out:

```
{
  "segment_id": "a41f0c27d95be360",         "decision": "review",
  "audio": "audio/hi/a41f0c27d95be360.wav", "reasons": ["asr_partial_agreement"],
  "review_priority": 2.04,

  "language": "hi",                         "lid": {"lid_conf": 0.97, "lid_runner_up": "gu"},
  "transcript":         "मुझे कल सुबह दस बजे फोन कीजिए",
  "checker_transcript": "मुझे कल शाम दस बजे फोन करिए",
  "asr_cer": 0.273,                         "checker_confidence": 0.81,

  "speaker_id": "7c02e1d4b8aa53f6:spk1",    "speakers_resolved": true,
  "source_file": "call_example.wav",        "start_s": 412.30, "end_s": 415.10,
  "duration_s": 2.8,                        "sample_rate": 16000,
  "effective_bandwidth_hz": 3400,           "snr_db": 24.6, "speech_ratio": 0.86,

  "provenance": {"config_sha": "…", "asr_primary": "gnani prisma v2.5", "…": "…"}
}
```

Here the systems disagree on *morning* or *evening* (सुबह / शाम), a mistake that changes the
meaning. A person decides.

## 5. Results on the sample

### 5.1 What came out

![Hours per language by decision](yield.svg)

| Language | Segments | Speech | Accepted | Review | Rejected | Main reason held back |
|---|---:|---:|---:|---:|---:|---|
| Kannada | 756 | 1.71 h | 1.17 h (68 %) | 0.54 h | 0.00 h | Long speech with no pause to cut at |
| Hindi | 517 | 0.94 h | 0.81 h (87 %) | 0.11 h | 0.01 h | Transcripts partly differ |
| Bengali | 501 | 0.74 h | 0.61 h (82 %) | 0.13 h | 0.00 h | Transcripts partly differ |
| Gujarati | 475 | 0.68 h | 0.36 h (53 %) | 0.25 h | 0.06 h | Transcripts differ; language unsure |
| Tamil (stricter threshold) | 474 | 0.47 h | 0.13 h (28 %) | 0.33 h | 0.01 h | Transcripts partly differ |
| Labelled Telugu or Marathi | 68 | 0.05 h | 2 clips | 0.02 h | 0.03 h | Not the call's main language |
| **Total** | **2,791** | **4.59 h** | **3.09 h (67 %)** | **1.38 h** | **0.12 h** | |

- 2.19 h of the accepted audio has a resolved speaker. The other 0.90 h comes from the 3 flagged
  calls: usable for ASR training, not for speaker-level work.
- Accepted data is split into train (2.46 h), dev (0.49 h) and test (0.14 h) **by recording**, so
  no call appears in two splits.

### 5.2 Is the accepted data really correct? Four human audits

![Four Tamil audits](audits.svg)

- **Audit 1 misled me.** It showed one transcript while the audio played, and nearly everything
  sounded right. It suggested loosening the threshold to 0.50.
- **Audit 2 was blind:** both transcripts, random order, no names. Prisma's text was the better one
  in only 14 of 30 segments from that band. The looser threshold was dropped.
- **Audit 3** checked data accepted at 0.15: 26 of 30 right, with every error above CER 0.04.
- **Audit 4** tested 0.04 on 30 new segments, with the pass mark (28 of 30) fixed beforehand:
  **30 of 30 right** (95 % confidence: at least 89 %).

The lesson: seeing one fluent transcript makes a listener hear it as correct. Only blind audits are
now allowed to change a threshold.

### 5.3 Do the checks work? Planted errors

I broke the transcript of each accepted segment on purpose, one way at a time, and reran the
decision step. "Caught" means the segment was no longer accepted.

![Planted failures](faults.svg)

- **Serious failures are caught almost every time:** swapped, looped, wrong-script and
  over-silence transcripts 100 %, and missing words 99–100 %.
- **One wrong word is caught 36 % of the time.** This is a deliberate trade-off: a long sentence
  with one wrong word is still useful for training.
- **An error both systems share is caught 1 % of the time.** This is the known limit of comparing
  two systems, and the reason human audits of accepted data stay part of the process.

## 6. Scalable, reproducible, reliable

![Scaling](scale.svg)

**Scalable.** The unit of work is one source file, so files can be spread over any number of
workers. Only three small steps need the whole dataset: the language set for clips, the normal
speaking rate per language, and the train/dev/test split.

| Measured on a CPU-only laptop, 5.5 h of audio | Time | At thousands of hours |
|---|---:|---|
| Segmentation and speakers | 55 min | GPU workers |
| Language ID | 9 min | GPU workers |
| Prisma (3,257 requests) | 63 min | Batch API instead of 1 request per second |
| IndicConformer | 68 min | GPU workers, batched |
| Validation and export | under 1 min | Same code |

- **Cost:** Prisma was about ₹106 for the sample, at ₹20 per audio hour. That is about ₹20,000 per
  1,000 hours.
- **The real bottleneck is human review,** at about 250 h of audio per 1,000 raw hours. A blind audit
  per language (30 segments, about 20 minutes) shows whether its threshold can safely loosen, and
  the ranked queue recovers the most data first.

**Reproducible.** Every row stores the source file's hash, the hash of the settings and the model
versions. Segment IDs come from the source file's content and the cut times, so the same cut always
gets the same ID. All thresholds sit in one settings file.

**Reliable.** 47 automated tests cover the pipeline's logic. The pipeline has also been run from a
fresh copy of the code by following only its own instructions.

## 7. Limitations and next steps

| Limitation today | Next step |
|---|---|
| Accepted means "two systems agree and all checks pass", not "verified by a person". Accuracy is measured only for Tamil | A 30-segment blind audit by a native speaker of each other language |
| At the 0.15 threshold, Tamil was 87 % right; other languages may be similar | Set each language's threshold from its audit |
| Speakers are not separated in 3 of 14 mono calls. The 6 repaired calls were checked by turn rate, not by listening | A speaker-change model trained on Indian telephone speech, or a person marking the turns |
| The sample is small: 3–4 calls per language, with test sets of 1–4 minutes | Rerun on a larger set before trusting per-language numbers |
| English words written in Indian scripts are not counted as mixed speech | Detect English loanwords word by word |
| Personal data checks look only for simple patterns such as spoken digits | Add named-entity detection before any release |

## 8. Conclusion

The pipeline covers every stage in the brief and runs end to end on the sample. It produced 3.09 h
of labelled speech in five languages, a ranked queue for the 1.38 h that needs a person, and a
recorded reason for everything it held back. Its main strength is that its own checks were tested:
planted errors show what it catches, blind audits set the Tamil threshold, and what it cannot catch
is stated plainly.

---
**Optional: explainer video (2:47, captioned).** [https://drive.google.com/file/d/1TYLLD4FX6llPCsPAZINBfNAsof_MQjwC/view](https://drive.google.com/file/d/1TYLLD4FX6llPCsPAZINBfNAsof_MQjwC/view)<br>
**Optional: code and how to run it.** [github.com/Pranav-0710/indic-asr-curation](https://github.com/Pranav-0710/indic-asr-curation). Run
`start.ps1` (Windows) or `start.sh` (Mac/Linux). It installs what it needs, asks for a Gnani API key
and a Hugging Face token, and opens a results page.

*Tools: the pipeline, tests and documents were written with an AI coding assistant under my
direction, and checked by AI-run code reviews and a fact-check against the data. I made the design
decisions, did all four Tamil audits myself, and checked the results.*

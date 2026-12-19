"""The decision logic, tested without audio or models."""

import json

import numpy as np
import pytest

from curate import textnorm
from curate.common import load_config, segment_id
from curate.export import assign_splits, split_of
from curate.gold import pair_candidate
from curate.lid import candidates, constrain
from curate.segment import FRAME_S, cluster, cut_segments
from curate.validate import judge, pick_language, rate_bands

CFG = load_config()
CFG["validate"]["accept_cer_by_lang"] = {}  # rules under test use the default threshold


def frames(spans, n, value=True, fill=False, dtype=bool):
    a = np.full(n, fill, dtype)
    for s, e in spans:
        a[int(s / FRAME_S) : int(e / FRAME_S)] = value
    return a


# ---------- segmentation ----------


def cut(speaker, speech, overlap=None, **kw):
    n = len(speaker)
    args = dict(min_s=1.0, max_s=20.0, merge_gap_s=0.5, pad_s=0.15) | kw
    return cut_segments(
        speaker, speech, overlap if overlap is not None else np.zeros(n, bool), **args
    )


def test_two_speakers_give_two_segments_that_never_overlap():
    n = 1000
    spk = frames([(0, 4)], n, 0, -1, int)
    spk[int(4.0 / FRAME_S) : int(8.0 / FRAME_S)] = 1
    cuts = cut(spk, spk >= 0)
    assert [c.speaker for c in cuts] == [0, 1]
    assert cuts[0].end <= cuts[1].start  # padding never reaches into the other speaker


def test_short_pause_is_merged_long_pause_splits():
    n = 2000
    spk = frames([(0, 3), (3.3, 6), (8, 11)], n, 0, -1, int)
    cuts = cut(spk, spk >= 0)
    assert len(cuts) == 2
    assert cuts[0].start == 0 and abs(cuts[0].end * FRAME_S - 6.15) < 0.02


def test_too_short_turn_dropped():
    n = 500
    spk = frames([(1, 1.6)], n, 0, -1, int)
    assert cut(spk, spk >= 0) == []


def test_long_turn_split_at_longest_pause_below_max():
    n = 4000
    spk = frames([(0, 12), (12.4, 18), (19.0, 30)], n, 0, -1, int)  # gaps 0.4 s and 1.0 s
    cuts = cut(spk, spk >= 0, merge_gap_s=1.5)
    assert all((c.end - c.start) * FRAME_S <= 20.0 + 0.31 for c in cuts)
    assert len(cuts) == 2 and not any(c.hard_cut for c in cuts)
    assert abs(cuts[0].end * FRAME_S - 18.15) < 0.02  # cut in the 1 s pause, not the 0.4 s one


def test_unbroken_speech_over_max_is_hard_cut_on_both_sides():
    n = 5000
    spk = frames([(0, 45)], n, 0, -1, int)
    cuts = cut(spk, spk >= 0)
    assert len(cuts) == 3 and all(c.hard_cut for c in cuts)  # every piece touches a cut
    assert all((c.end - c.start) * FRAME_S <= 20.0 + 1e-9 for c in cuts)


def test_padding_never_reaches_the_neighbouring_piece():
    n = 4000
    spk = frames([(0, 15), (15.1, 30)], n, 0, -1, int)  # split point is a 0.1 s pause
    cuts = cut(spk, spk >= 0, merge_gap_s=0.5)
    assert len(cuts) == 2
    assert cuts[0].end <= cuts[1].start


def test_overlap_is_cut_out():
    n = 1000
    spk = frames([(0, 8)], n, 0, -1, int)
    overlap = frames([(3, 5)], n)
    cuts = cut(spk, spk >= 0, overlap)
    for c in cuts:
        assert not overlap[c.start : c.end].any()


# ---------- text ----------


def test_normalize_unifies_punctuation_digits_and_zero_width():
    assert textnorm.normalize("ಹೌದು, ಸರ್!") == textnorm.normalize("ಹೌದು ಸರ್")
    assert textnorm.normalize("৯৮") == "98"
    assert textnorm.normalize("க‍ா") == textnorm.normalize("கா")


def test_cer_symmetric_and_bounded():
    a, b = "ನಮಸ್ಕಾರ ಸರ್", "ನಮಸ್ಕಾರ"
    assert textnorm.cer(a, b) == textnorm.cer(b, a)
    assert textnorm.cer(a, a) == 0
    assert textnorm.cer("", "") == 0


def test_repetition_detected():
    assert textnorm.max_repeat_run("ok ok ok ok ok fine") == 5
    assert textnorm.max_repeat_run("thank you thank you thank you") == 3
    assert textnorm.max_repeat_run("one two three") == 1
    assert textnorm.compression_ratio("हाँ जी " * 30) > 2.4


def test_script_profile():
    own, latin, n = textnorm.script_profile("வணக்கம் sir", tuple(CFG["languages"]["ta"]["script"]))
    assert own > 0.6 and 0 < latin < 0.4 and n > 0
    assert textnorm.script_profile("9876543210", (0x0B80, 0x0BFF))[2] == 0  # digits: no evidence


def test_marathi_and_hindi_share_devanagari():
    mr = "मी उद्या सकाळी ऑफिसला येईन ठीक आहे"
    assert decide(lid={"lid_lang": "mr"}, lang="mr", p=mr, c=mr)["decision"] == "accept"


def test_long_natural_indic_text_is_not_a_repetition_loop():
    kn = (
        "ನಾನು ನಿನ್ನೆ ಮಾರುಕಟ್ಟೆಗೆ ಹೋಗಿದ್ದೆ ಅಲ್ಲಿ ತರಕಾರಿ ಬೆಲೆ ತುಂಬಾ ಜಾಸ್ತಿ ಇತ್ತು ಆದರೂ ಸ್ವಲ್ಪ ಟೊಮೇಟೊ "
        "ಈರುಳ್ಳಿ ತಗೊಂಡು ಬಂದೆ ಮನೆಗೆ ಬಂದ ಮೇಲೆ ಅಮ್ಮ ಅಡುಗೆ ಮಾಡಿದರು ನಂತರ ನಾವು ಎಲ್ಲರೂ ಒಟ್ಟಿಗೆ ಊಟ "
        "ಮಾಡಿದೆವು ಸಂಜೆ ಪಾರ್ಕಿಗೆ ಹೋಗಿ ಸ್ವಲ್ಪ ಹೊತ್ತು ಆಟ ಆಡಿದೆವು ಆಮೇಲೆ ಮನೆಗೆ ವಾಪಸ್ ಬಂದು ಓದಲು ಕುಳಿತೆವು"
    )
    assert textnorm.compression_ratio(kn) < 2.0
    r = decide(
        seg={"duration_s": 19.0},
        lid={"lid_lang": "kn"},
        lang="kn",
        p=kn,
        c=kn,
        band=(16.0, 4.0, 50),
    )
    assert "repetition_loop" not in r["reasons"]


def test_number_only_transcript_is_not_wrong_script():
    r = decide(p="9876543210", c="9876543210")
    assert "wrong_script" not in r["reasons"] and "pii" in r["reasons"]


def test_missing_checker_is_not_disagreement():
    r = judge(SEG, LID, "ta", TA, "", None, None, (14.0, 3.0, 50), CFG)  # no checker result
    assert r["decision"] == "review" and "no_second_opinion" in r["reasons"]
    assert "asr_disagree" not in r["reasons"]


def test_missing_asr_result_is_flagged_not_rejected():
    seg, lid = SEG, LID
    r = judge(seg, lid, "ta", "", "", None, None, None, CFG, missing=True)
    assert r["decision"] == "review" and r["reasons"] == ["asr_missing"]


def test_pick_language_needs_evidence_to_overrule_lid():
    lid = {"lid_lang": "kn", "lid_runner_up": "ta"}
    prisma = {("s", "kn"): {"text": "ಹೌದು ಸರ್"}, ("s", "ta"): {"text": TA}}
    checker_both = {("s", "kn"): {"text": "ಬೇರೆ ಏನೋ"}, ("s", "ta"): {"text": TA}}
    assert pick_language("s", lid, prisma, checker_both)[0] == "ta"
    checker_lid_only = {("s", "kn"): {"text": "ಬೇರೆ ಏನೋ"}}
    assert pick_language("s", lid, prisma, checker_lid_only)[0] == "kn"
    assert pick_language("s", lid, {}, {})[4] is True  # Prisma result missing


def test_pii():
    assert "long_number" in textnorm.pii_flags("my number is 98450 12345")
    assert "spoken_number" in textnorm.pii_flags("nine eight four five zero one two")
    assert textnorm.pii_flags("ನನಗೆ ಎರಡು ಮಕ್ಕಳು") == []


# ---------- language ID ----------


def test_call_prior_drops_spurious_languages():
    weighted = {"kn": 50.0, "te": 3.0, "uz": 2.0, "hi": 0.5}
    assert candidates(weighted, 0.05, 3, set(CFG["languages"])) == ["kn", "te"]


def test_constrain_renormalises_within_candidates():
    lang, conf, second = constrain({"uz": 0.6, "kn": 0.3, "te": 0.1}, ["kn", "te"])
    assert lang == "kn" and conf == pytest.approx(0.75) and second == "te"


# ---------- validation ----------

SEG = {
    "segment_id": "x",
    "duration_s": 5.0,
    "speech_ratio": 0.8,
    "digital_silence_share": 0,
    "clipped_share": 0,
    "snr_db": 30,
    "overlap_ratio": 0,
    "crosstalk_ratio": None,
    "hard_cut": False,
}
LID = {"lid_lang": "ta", "lid_conf": 0.95, "lid_runner_up": "kn", "lid_outside_set": False}
TA = "நான் நாளைக்கு காலையில் அலுவலகத்துக்கு வருகிறேன் சரியா"


def decide(seg=None, lid=None, lang="ta", p=TA, c=TA, agreement=None, band=(14.0, 3.0, 50)):
    seg, lid = SEG | (seg or {}), LID | (lid or {})
    agreement = textnorm.cer(p, c) if agreement is None else agreement
    return judge(seg, lid, lang, p, c, agreement, 0.9, band, CFG)


def test_clean_agreeing_segment_is_accepted():
    r = decide()
    assert r["decision"] == "accept" and r["reasons"] == []


def test_disagreement_rejects_partial_agreement_reviews():
    assert decide(c="வேறு ஏதோ முற்றிலும் வித்தியாசமான வாக்கியம்")["decision"] == "reject"
    r = decide(agreement=0.3)
    assert r["decision"] == "review" and "asr_partial_agreement" in r["reasons"]


def test_hallucination_signals_reject():
    loop = "சரி " * 12
    assert "repetition_loop" in decide(p=loop, c=loop)["hard_reasons"]
    assert "text_over_silence" in decide(seg={"speech_ratio": 0.05})["hard_reasons"]
    assert "empty_transcript" in decide(p="", c="")["hard_reasons"]


def test_wrong_script_rejects_even_when_both_systems_agree():
    hi = "मैं कल सुबह ऑफिस आऊंगा ठीक है"
    r = decide(p=hi, c=hi)
    assert r["decision"] == "reject" and "wrong_script" in r["reasons"]


def test_soft_audio_doubts_review_not_reject():
    r = decide(seg={"clipped_share": 0.02, "snr_db": 8})
    assert r["decision"] == "review"
    assert {"clipping", "low_snr"} <= set(r["reasons"])


def test_language_overruled_by_asr_goes_to_review():
    r = decide(lid={"lid_lang": "kn"}, lang="ta")
    assert r["decision"] == "review" and "language_overruled_by_asr" in r["reasons"]


def test_code_mixed_is_a_label_not_a_failure():
    mixed = "நான் நாளைக்கு office வருகிறேன் meeting இருக்கு சரியா"
    r = decide(p=mixed, c=mixed)
    assert r["decision"] == "accept" and r["code_mixed"]


def test_rate_band_ignores_unconfident_and_small_languages():
    rows = [("ta", 14.0, True)] * 10 + [("ta", 99.0, False)] + [("kn", 10.0, True)] * 3
    bands = rate_bands(rows)
    assert bands["ta"][0] == 14.0 and "kn" not in bands


# ---------- ids and splits ----------


def test_segment_ids_are_stable_and_distinct():
    a = segment_id("abc", 0, 1.0, 2.0)
    assert a == segment_id("abc", 0, 1.0, 2.0)
    assert a != segment_id("abc", 1, 1.0, 2.0)


def test_split_is_deterministic_and_roughly_proportional():
    splits = [split_of(f"call{i}", 0.1, 0.1) for i in range(5000)]
    assert splits == [split_of(f"call{i}", 0.1, 0.1) for i in range(5000)]
    assert 0.07 < splits.count("test") / 5000 < 0.13


# ---------- speaker clustering ----------


def _blobs(centres, per, noise, seed=0):
    rng = np.random.default_rng(seed)
    pts = [c + noise * rng.standard_normal((per, len(c))) for c in centres]
    emb = np.concatenate(pts)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def test_cluster_finds_two_speakers():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(192), rng.standard_normal(192)
    labels, k = cluster(_blobs([a, b], 40, 0.05))
    assert k == 2
    assert len(set(labels[:40])) == 1 and len(set(labels[40:])) == 1


def test_cluster_keeps_one_speaker_as_one():
    rng = np.random.default_rng(2)
    labels, k = cluster(_blobs([rng.standard_normal(192)], 60, 0.05))
    assert k == 1 and set(labels) == {0}


def test_audited_language_uses_its_calibrated_threshold():
    cfg = load_config()
    cfg["validate"]["accept_cer_by_lang"] = {"ta": 0.6}
    r = judge(SEG, LID, "ta", TA, TA, 0.3, 0.9, (14.0, 3.0, 50), cfg)
    assert r["decision"] == "accept"
    r = judge(SEG, LID | {"lid_lang": "kn"}, "kn", TA, TA, 0.3, 0.9, None, cfg)
    assert "asr_partial_agreement" in r["reasons"]


def test_splits_give_every_language_dev_and_test_without_dividing_a_call():
    rows = []
    for lang in ("kn", "gu"):
        for call in range(4):
            rows += [
                {
                    "_group": f"{lang}-call{call}",
                    "language": lang,
                    "decision": "accept",
                    "duration_s": 600.0,
                }
            ] * 3
        for clip in range(10):
            rows.append(
                {
                    "_group": f"{lang}-clip{clip}",
                    "language": lang,
                    "decision": "accept",
                    "duration_s": 5.0,
                }
            )
    splits = assign_splits(rows, 0.1, 0.1)
    for lang in ("kn", "gu"):
        mine = {s for g, s in splits.items() if g.startswith(lang)}
        assert {"train", "dev", "test"} <= mine
    assert splits == assign_splits(rows, 0.1, 0.1)


def test_minority_language_in_a_call_goes_to_review():
    lid = LID | {"lid_lang": "te", "lid_prior": "call", "lid_candidates": ["ta", "te"]}
    te = "ఇంటీరియర్ వర్క్ లా ఎప్పుడి పోచ్చు సరే"
    r = judge(SEG, lid, "te", te, te, 0.0, 0.9, None, CFG)
    assert r["decision"] == "review" and "minority_language_in_call" in r["reasons"]


def test_shipped_transcript_much_shorter_than_second_opinion_goes_to_review():
    full = "அவங்க வீட்டுக்கு நாளைக்கு காலையில போயிட்டு வரேன்னு சொன்னாங்க"
    cut = "அவங்க வீட்டுக்கு நாளைக்கு"
    r = judge(SEG, LID | {"lid_lang": "ta"}, "ta", cut, full, 0.1, 0.9, None, CFG)
    assert "shipped_text_shorter" in r["reasons"]
    r = judge(SEG, LID | {"lid_lang": "ta"}, "ta", full, cut, 0.1, 0.9, None, CFG)
    assert "shipped_text_shorter" not in r["reasons"]


def test_labels_that_never_alternate_are_one_voice():
    from curate.export import speaker_id
    from curate.segment import turns_per_min

    speech = np.ones(6000 * 10, bool)  # 10 minutes
    drift = np.r_[np.zeros(30000, int), np.ones(30000, int)]  # one switch in 10 min
    talk = np.repeat(np.arange(80) % 2, 750)  # a change every 7.5 s
    assert turns_per_min(drift, speech) < 1 < turns_per_min(talk, speech)
    seg = {"source_id": "abc", "speaker_local": "abc:spk1"}
    assert speaker_id(seg, {"abc": 0.1}, CFG) == "abc:unresolved"
    assert speaker_id(seg, {"abc": 8.0}, CFG) == "abc:spk1"
    assert speaker_id(seg, {}, CFG) == "abc:spk1"  # clips and dual-channel calls


def test_planted_faults_change_the_text_as_described():
    import random

    from curate.faults import loop, truncate

    case = {"ptext": "one two three four five six seven eight nine ten"}
    rng = random.Random(0)
    assert truncate(0.3, end=True)(case, rng)["ptext"] == "one two three four five six seven"
    assert truncate(0.3, end=False)(case, rng)["ptext"].startswith("four")
    assert loop(1, 5)(case, rng)["ptext"].endswith("ten ten ten ten ten ten")
    assert truncate(0.3, end=True)({"ptext": "too short"}, rng) is None


def test_drift_removal_separates_speakers_hidden_by_a_slow_channel_change():
    from curate.segment import cluster, remove_drift

    rng = np.random.default_rng(0)
    n, dim = 800, 16
    voice = np.array([1.0, -1.0])[np.arange(n) // 6 % 2]  # turns of 6 windows
    drift = np.linspace(-1, 1, n) * 6  # a channel change much bigger than the voices
    emb = np.zeros((n, dim))
    emb[:, 0] = drift
    emb[:, 1] = voice
    emb += rng.normal(0, 0.3, (n, dim))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    raw, _ = cluster(emb, max_k=2, min_silhouette=-1)
    fixed, k = cluster(remove_drift(emb, 160))
    agree = lambda lab: max((lab == (voice > 0)).mean(), (lab != (voice > 0)).mean())  # noqa: E731
    assert agree(raw) < 0.7 and k == 2 and agree(fixed) > 0.9


def test_pair_audit_samples_what_a_looser_threshold_would_add():
    row = {"language": "ta", "asr_cer": 0.3, "decision": "review"}
    assert pair_candidate({**row, "reasons": ["asr_partial_agreement"]}, "ta", 0.15, 0.5)
    assert not pair_candidate(
        {**row, "reasons": ["asr_partial_agreement", "low_snr"]}, "ta", 0.15, 0.5
    )
    assert not pair_candidate({**row, "reasons": ["asr_partial_agreement"]}, "ta", 0.0, 0.15)
    ok = {"language": "ta", "asr_cer": 0.0, "decision": "accept", "reasons": []}
    assert pair_candidate(ok, "ta", 0.0, 0.04)
    assert not pair_candidate(ok, "kn", 0.0, 0.04)


def test_report_page_cannot_be_broken_by_transcript_text(tmp_path):
    from curate.report import write_report

    row = {
        "segment_id": "x",
        "audio": "audio/ta/x.wav",
        "decision": "accept",
        "reasons": [],
        "language_name": "Tamil",
        "transcript": "</script><script>alert(1)</script>",
        "checker_transcript": "<!-- \u2028",
        "asr_cer": 0.0,
        "duration_s": 1.0,
        "source_file": "a.wav",
        "start_s": 0.0,
        "review_priority": 0.0,
        "speakers_resolved": True,
    }
    (tmp_path / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    page = write_report(tmp_path).read_text(encoding="utf-8")
    data = page.split('id="data">')[1].split("</script>")[0]
    assert "<" not in data
    assert json.loads(data)[0]["transcript"] == row["transcript"]


def test_quick_run_takes_the_shortest_source_of_each_layout():
    from curate.__main__ import pick_sources

    src = [
        {"source_file": "a", "layout": "mono_mix", "duration_s": 1800},
        {"source_file": "b", "layout": "precut", "duration_s": 5},
        {"source_file": "c", "layout": "precut", "duration_s": 3},
        {"source_file": "d", "layout": "dual_channel", "duration_s": 300},
        {"source_file": "e", "layout": "mono_mix", "duration_s": 350},
    ]
    assert [s["source_file"] for s in pick_sources(src, 3)] == ["d", "e", "c"]
    assert len(pick_sources(src, 10)) == 5


def test_append_after_a_torn_line_keeps_the_file_valid(tmp_path):
    from curate.common import append_jsonl, read_jsonl

    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n{"b": "tor', encoding="utf-8")
    append_jsonl(path, {"c": 3})
    append_jsonl(path, {"d": 4})
    assert read_jsonl(path) == [{"a": 1}, {"c": 3}, {"d": 4}]


def test_review_csv_cells_never_run_as_formulas():
    from curate.export import cell

    assert cell("+91 98450") == "'+91 98450"
    assert cell("=HYPERLINK(1)") == "'=HYPERLINK(1)"
    assert cell("ನಮಸ್ಕಾರ") == "ನಮಸ್ಕಾರ"
    assert cell(None) == ""


def test_audit_pages_escape_script_breakouts():
    import argparse

    from curate.gold import safe_name, script_json

    assert "<" not in script_json([{"t": "</script><script>alert(1)</script>"}])
    assert safe_name("ta_accepted") == "ta_accepted"
    with pytest.raises(argparse.ArgumentTypeError):
        safe_name('ta"</script>')


def test_ingest_skips_unreadable_files_and_rejects_a_wrong_folder(tmp_path):
    import shutil as sh

    import soundfile as sf

    from curate.ingest import ingest

    if not (sh.which("ffmpeg") and sh.which("ffprobe")):
        pytest.skip("needs ffmpeg")
    src = tmp_path / "src"
    src.mkdir()
    (src / "empty.wav").write_bytes(b"")
    (src / "not_audio.mp3").write_text("hello", encoding="utf-8")
    t = np.linspace(0, 2, 32000, endpoint=False)
    sf.write(src / "ಕನ್ನಡ call.wav", (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32"), 16000)
    cfg = load_config()
    rows = ingest(src, tmp_path / "work", cfg)
    assert [r["source_file"] for r in rows] == ["ಕನ್ನಡ call.wav"]
    with pytest.raises(SystemExit):
        ingest(tmp_path / "missing", tmp_path / "work", cfg)


def test_audio_zip_is_extracted_safely(tmp_path):
    import zipfile

    from curate.start import unzip

    archive = tmp_path / "combined_audio.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("combined_audio/a.wav", b"RIFF")
        z.writestr("__MACOSX/combined_audio/._a.wav", b"x")
        z.writestr("notes.txt", b"x")
    folder = unzip(archive, tmp_path / "work")
    assert [p.name for p in folder.rglob("*") if p.is_file()] == ["a.wav"]
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../../evil.wav", b"x")
    with pytest.raises(SystemExit):
        unzip(bad, tmp_path / "work")

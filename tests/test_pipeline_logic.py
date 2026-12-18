"""The decision logic, tested without audio or models."""

import numpy as np
import pytest

from curate import textnorm
from curate.common import load_config, segment_id
from curate.export import split_of
from curate.lid import candidates, constrain
from curate.segment import FRAME_S, cut_segments
from curate.validate import judge, rate_bands

CFG = load_config()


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


def test_unbroken_speech_over_max_is_hard_cut():
    n = 5000
    spk = frames([(0, 45)], n, 0, -1, int)
    cuts = cut(spk, spk >= 0)
    assert any(c.hard_cut for c in cuts)
    assert all((c.end - c.start) * FRAME_S <= 20.0 + 0.31 for c in cuts)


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


def test_script_shares():
    blocks = {k: tuple(v["script"]) for k, v in CFG["languages"].items() if k != "en"}
    s = textnorm.script_shares("வணக்கம் sir", blocks)
    assert s["ta"] > 0.6 and 0 < s["latin"] < 0.4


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

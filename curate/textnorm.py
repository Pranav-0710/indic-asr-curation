"""Text normalisation and text-only signals. Pure functions: no audio, no models, fully tested.

Two transcripts are compared only after both pass through the same normaliser: Unicode NFC (so
the same Indic syllable typed two ways compares equal), punctuation and zero-width marks removed,
whitespace collapsed, Latin lower-cased. Indic digits are mapped to ASCII so "੧੨" and "12" agree.
"""

from __future__ import annotations

import re
import unicodedata
import zlib

ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿"), None)


def indic_digits_to_ascii(text: str) -> str:
    return "".join(
        str(unicodedata.digit(ch)) if ch.isdigit() and not ch.isascii() else ch for ch in text
    )


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(ZERO_WIDTH)
    text = indic_digits_to_ascii(text)
    # Keep letters, combining marks (Indic vowel signs and viramas live here), digits, spaces.
    text = "".join(
        ch if unicodedata.category(ch)[0] in "LMN" or ch.isspace() else " " for ch in text
    )
    return re.sub(r"\s+", " ", text).strip().lower()


def edit_distance(a: str | list[str], b: str | list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    """Character error rate between normalised texts, spaces ignored (Indic word boundaries
    differ between systems far more than the words themselves). Symmetric by averaging lengths,
    because neither transcript is the reference: both are hypotheses."""
    a, b = normalize(ref).replace(" ", ""), normalize(hyp).replace(" ", "")
    if not a and not b:
        return 0.0
    return edit_distance(a, b) / max((len(a) + len(b)) / 2, 1)


def wer(ref: str, hyp: str) -> float:
    a, b = normalize(ref).split(), normalize(hyp).split()
    if not a and not b:
        return 0.0
    return edit_distance(a, b) / max((len(a) + len(b)) / 2, 1)


def script_profile(text: str, block: tuple[int, int] | None) -> tuple[float, float, int]:
    """(share of letters in the language's own block, Latin share, number of letters).

    Measured against the language's *own* range, so languages sharing a script (Hindi and
    Marathi in Devanagari) each get full credit. Digits are not letters: a transcript that is
    only a number has no script evidence either way."""
    letters = [
        ch for ch in unicodedata.normalize("NFC", text) if unicodedata.category(ch)[0] in "LM"
    ]
    if not letters:
        return 0.0, 0.0, 0
    latin = sum(ch.isascii() for ch in letters)
    if block is None:  # English: its own script is Latin
        own = latin
    else:
        lo, hi = block
        own = sum(lo <= ord(ch) <= hi for ch in letters)
    return own / len(letters), latin / len(letters), len(letters)


def max_repeat_run(text: str) -> int:
    """Longest run of one word, or one 2-word phrase, repeated back to back."""
    words = normalize(text).split()
    if not words:
        return 0
    best = 1
    for n in (1, 2):
        for offset in range(n):
            grams = [tuple(words[i : i + n]) for i in range(offset, len(words) - n + 1, n)]
            run = 1
            for a, b in zip(grams, grams[1:], strict=False):
                run = run + 1 if a == b else 1
                best = max(best, run)
    return best


def compression_ratio(text: str) -> float:
    """Characters over zlib-compressed size: loops ('ok ok ok ...') compress far better than
    speech. Each distinct character is first mapped to one byte, because UTF-8 spends three
    bytes per Indic character with a shared lead byte, which alone pushes natural Kannada past
    the ratio of an English loop."""
    norm = normalize(text)
    if len(norm) < 24:
        return 1.0
    alphabet: dict[str, int] = {}
    data = bytes(alphabet.setdefault(ch, len(alphabet) % 256) for ch in norm)
    return len(data) / len(zlib.compress(data))


def letter_count(text: str) -> int:
    return len(normalize(text).replace(" ", ""))


PII_PATTERNS = {
    "long_number": re.compile(r"\d(?:[\s-]?\d){5,}"),  # phone, Aadhaar, account numbers
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
}
SPOKEN_DIGITS = {
    # Numbers said as words: a 10-digit phone number spoken aloud never matches a digit regex.
    "en": "zero one two three four five six seven eight nine double triple".split(),
    "hi": "शून्य एक दो तीन चार पांच पाँच छह छः सात आठ नौ".split(),
    "kn": "ಸೊನ್ನೆ ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು ಆರು ಏಳು ಎಂಟು ಒಂಬತ್ತು".split(),
    "ta": "பூஜ்யம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது".split(),
    "gu": "શૂન્ય એક બે ત્રણ ચાર પાંચ છ સાત આઠ નવ".split(),
    "bn": "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয়".split(),
}
DIGIT_WORDS = {normalize(w) for words in SPOKEN_DIGITS.values() for w in words}


def pii_flags(text: str) -> list[str]:
    flags = []
    plain = indic_digits_to_ascii(unicodedata.normalize("NFC", text))
    for name, pattern in PII_PATTERNS.items():
        if pattern.search(plain):
            flags.append(name)
    run = best = 0
    for w in normalize(text).split():
        run = run + 1 if w in DIGIT_WORDS or w.isdigit() else 0
        best = max(best, run)
    if best >= 6:
        flags.append("spoken_number")
    return flags

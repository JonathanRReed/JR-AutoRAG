"""Cut a text into the words that keyword search compares, in every alphabet."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_ASCII_WORDS = re.compile(r"[a-z0-9]+")
# Accents of Latin, Greek and Cyrillic letters, the short vowels of Arabic and Hebrew, and the Arabic stretch sign.
# People often leave them out when they type a question.
_LEFT_OUT = re.compile("[\u0300-\u036f\u0591-\u05c7\u0610-\u061a\u0640\u064b-\u065f\u0670]")
# These are written without spaces between words, or (Korean) with endings joined to them: every two letters are a "word".
_JOINED = "\u0e00-\u0eff\u1000-\u109f\u1100-\u11ff\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003ffff"


@lru_cache(maxsize=1)
def _patterns() -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Words, and runs of joined letters in them. Vowel signs belong to the letter before, but Python's ``\\w`` leaves them out."""
    signs = "".join(chr(code) for code in range(0x0300, 0xfe30) if unicodedata.category(chr(code)) in ("Mn", "Mc"))
    return re.compile(rf"(?:[^\W_]|[{signs}])+"), re.compile(rf"[{_JOINED}]+|[^{_JOINED}]+")


def words(text: str) -> list[str]:
    text = text.lower()
    if text.isascii():
        return _ASCII_WORDS.findall(text)
    text = unicodedata.normalize("NFC", _LEFT_OUT.sub("", unicodedata.normalize("NFKD", text.casefold())))
    found, parts = _patterns()
    return [word for run in found.findall(text) for part in parts.findall(run) for word in _pairs(part)]


def _pairs(part: str) -> list[str]:
    if len(part) < 3 or not re.match(f"[{_JOINED}]", part):
        return [part]
    return [part[at:at + 2] for at in range(len(part) - 1)]

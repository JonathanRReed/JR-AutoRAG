"""Cut a text into the words that keyword search compares, in every alphabet."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_ASCII_WORDS = re.compile(r"[a-z0-9]+")
# Accents of Latin, Greek and Cyrillic letters, the short vowels of Arabic and Hebrew, and the Arabic stretch sign.
# People often leave them out when they type a question.
_LEFT_OUT = re.compile("[\u0300-\u036f\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7\u0610-\u061a\u0640\u064b-\u065f\u0670]")
# These are written without spaces between words, or (Korean) with endings joined to them: every two letters are a "word".
_JOINED = "\u0e00-\u0eff\u1000-\u109f\u1100-\u11ff\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003ffff"


@lru_cache(maxsize=1)
def _patterns() -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    """Words, runs of joined letters in them, and words with soft hyphens.

    Vowel signs belong to the letter before, but Python's ``\\w`` leaves them out.
    """
    signs = "".join(chr(code) for code in range(0x0300, 0xfe30) if unicodedata.category(chr(code)) in ("Mn", "Mc"))
    letter = rf"(?:[^\W_]|[{signs}\u200c\u200d])"
    return (
        re.compile(rf"(?:[^\W_]|[{signs}])+"),
        re.compile(rf"[{_JOINED}]+|[^{_JOINED}]+"),
        re.compile(rf"(?<!{letter}){letter}+(?:\u00ad+{letter}+)+"),
    )


@lru_cache(maxsize=1)
def _signs() -> dict[int, str]:
    """Signs that hold letters or digits, such as ™, ¹, ª and ℃, stand apart from the word beside them. Digits become 0 to 9."""
    # Joiners and the mark that colours an emoji can't be seen. An apostrophe ends a word in each of its forms.
    table = {0x00ad: " ", 0x200c: "", 0x200d: "", **dict.fromkeys(range(0xfe00, 0xfe10), ""), 0x02bb: " ", 0x02bc: " "}
    for code in range(0x80, 0x20000):
        kind = unicodedata.category(chr(code))
        if kind == "Nd":
            table[code] = str(unicodedata.decimal(chr(code)))
        elif (plain := unicodedata.normalize("NFKD", chr(code))) != chr(code) and (
                kind in ("No", "So") or unicodedata.decomposition(chr(code)).startswith(("<super>", "<sub>"))):
            table[code] = f" {plain} "
    return table


def words(text: str) -> list[str]:
    if text.isascii():
        return _ASCII_WORDS.findall(text.lower())
    found, parts, broken = _patterns()
    if "\u00ad" in text:
        # It shows where a word may break, but many PDFs use it as a real hyphen. So the word counts whole and in parts.
        text = broken.sub(lambda word: f"{word[0].replace(chr(0xad), '')} {word[0]}", text)
    plain = unicodedata.normalize("NFKD", text.translate(_signs())).casefold()
    text = unicodedata.normalize("NFC", _LEFT_OUT.sub("", plain))
    return [word for run in found.findall(text) for part in parts.findall(run) for word in _pairs(part)]


def _pairs(part: str) -> list[str]:
    if len(part) < 3 or not re.match(f"[{_JOINED}]", part):
        return [part]
    return [part[at:at + 2] for at in range(len(part) - 1)]

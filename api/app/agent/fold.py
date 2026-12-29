"""A text in one spelling, to compare by, with the way back to the place of each sign in the original.

Files and people write the same words with other signs: ü as one letter or as u and two dots, “ or ", a ligature, a soft
hyphen, a line break. None of these changes what is said, so a quote may differ in them. Nothing folded is ever shown.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterator
from functools import cached_property

from ..core.words import _JOINED
from .contract import DIFFERENCES

# What a quote may differ in and still have the same words.
KINDS = DIFFERENCES[:7]

_SIGNS = {
    **dict.fromkeys("‘’‚‛′ʼ‹›´", ("'", "quotation_marks")),
    **dict.fromkeys("“”„‟″«»「」『』", ('"', "quotation_marks")),
    **dict.fromkeys("‐‑‒–−", ("-", "hyphens")),  # A long dash stands between two parts of a sentence and stays.
    "…": ("...", "ellipsis"),
}
_UNSEEN = "\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufe00-\ufe0f\ufeff"
_BLANK = re.compile(rf"[\s{_UNSEEN}]{{2,}}|[^\S ]|[{_UNSEEN}]")
_SPECIAL = re.compile(rf"{_BLANK.pattern}|[{''.join(_SIGNS)}]")
_UNSEEN_ONE = re.compile(f"[{_UNSEEN}]")
_NOT_LATIN = re.compile("(?s:.?)[^\x00-\u02ff]+")
# Ligatures, and the letters with a fixed form or width that PDFs hold. Raised digits, ½ and ① mean something else and stay.
_FORMS = re.compile("[\u2f00-\u2fd5\ufb00-\ufb06\ufb13-\ufb17\ufb1d-\ufdff\ufe70-\ufefc\uff01-\uffee]")
# In Chinese and Japanese a line break or a blank between two letters says nothing.
_NO_BLANKS = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0003ffff]")
_NO_WORD_ENDS = re.compile(f"[{_JOINED}]")
_NUMERALS = "0123456789〇零一二三四五六七八九十百千万億亿"

Piece = tuple[int, int, str]


class Folded:
    """``text`` in one spelling. ``span`` gives the place in the original for a place in it."""

    def __init__(self, original: str, without: str = "") -> None:
        self._maps: list[tuple[list[int], list[tuple[int, int, int, int]]]] = []
        self.text = original
        for pieces in (_letters, _signs):
            self._replace(pieces, without)

    def _replace(self, pieces: Callable[[str, str], Iterator[Piece]], without: str) -> None:
        text, parts, moved, at, length = self.text, [], [], 0, 0
        for start, end, new in pieces(text, without):
            if text[start:end] == new:
                continue
            parts += [text[at:start], new]
            length += start - at
            moved.append((length, length + len(new), start, end))
            length += len(new)
            at = end
        if moved:
            self.text = "".join([*parts, text[at:]])
            self._maps.append(([piece[0] for piece in moved], moved))

    def span(self, start: int, end: int) -> tuple[int, int]:
        for starts, moved in reversed(self._maps):
            start, end = _back(starts, moved, start)[0], _back(starts, moved, end - 1)[1]
        return start, end

    @cached_property
    def words(self) -> list[tuple[str, int, int]]:
        return [(match.group().casefold(), *match.span()) for match in WORD.finditer(self.text)]


WORD = re.compile(r"\w+|[^\w\s\0]")


def _back(starts: list[int], moved: list[tuple[int, int, int, int]], place: int) -> tuple[int, int]:
    at = bisect_right(starts, place) - 1
    if at < 0:
        return place, place + 1
    _, new_end, start, end = moved[at]
    return (start, end) if place < new_end else (end + place - new_end, end + place - new_end + 1)


def _belongs_to_the_letter_before(sign: str) -> bool:
    return unicodedata.category(sign)[0] == "M" or "\u1160" <= sign <= "\u11ff" or sign in "\uff9e\uff9f"


def _letters(text: str, without: str) -> Iterator[Piece]:
    if text.isascii():
        return
    for run in _NOT_LATIN.finditer(text):
        signs = run.group()
        if unicodedata.is_normalized("NFC", signs) and not _FORMS.search(signs):
            continue
        at = 0
        while at < len(signs):
            end = at + 1
            while end < len(signs) and _belongs_to_the_letter_before(signs[end]):
                end += 1
            new = signs[at:end]
            if without != "letter_forms":
                new = _FORMS.sub(lambda form: unicodedata.normalize("NFKC", form.group()), new)
            if without != "unicode_form":
                new = unicodedata.normalize("NFC", new)
            yield run.start() + at, run.start() + end, new
            at = end


def _signs(text: str, without: str) -> Iterator[Piece]:
    for match in _SPECIAL.finditer(text):
        sign = _SIGNS.get(match.group())
        if sign is not None:
            if sign[1] != without:
                yield *match.span(), sign[0]
        else:
            yield *match.span(), _blank(text, match, without)


def _blank(text: str, match: re.Match[str], without: str) -> str:
    signs, (start, end) = match.group(), match.span()
    before, after = text[start - 1:start], text[end:end + 1]
    if without == "invisible_signs":
        return re.sub(r"\s+", " ", signs)
    seen = _UNSEEN_ONE.sub("", signs)
    if signs[0] == "\u00ad" and before.isalpha() and after.isalpha():
        return ""  # A word that was broken at the end of a line.
    if without == "blanks" or not seen:
        return seen
    return "" if _NO_BLANKS.match(before) and _NO_BLANKS.match(after) else " "


def differences(quote: str, original: str) -> list[str]:
    """The kinds of signs in which two spellings of the same words differ."""
    return [kind for kind in KINDS if Folded(quote, kind).text != Folded(original, kind).text] or ["other"]


def cuts(text: str, at: int, *, parts: bool = True) -> bool:
    """Whether a word or a number goes on across this place of a folded text, so that a quote must not begin or end here.

    "able" is not a quote from "unable", nor "3 months" from "13 months", nor "500,000" from "1,500,000". With ``parts``,
    neither is "exclusive" from "non-exclusive" nor "can" from "can't".
    """
    if not 0 < at < len(text):
        return False
    before, after = text[at - 1], text[at]
    earlier, later = text[at - 2:at - 1] if at > 1 else "", text[at + 1:at + 2]
    if unicodedata.category(after)[0] == "M":
        return True
    if before.isalnum() and after.isalnum():
        if _NO_WORD_ENDS.match(before) or _NO_WORD_ENDS.match(after):
            return before in _NUMERALS and after in _NUMERALS
        return True
    if after.isdigit():
        if before in ".,:/'-" and (earlier.isdigit() or before in ".,-" and not earlier.strip()):
            return True  # 1,500 and 12.5 and 10-20, and also -5 and .5
        if before == " " and earlier.isdigit():
            return _in_groups(text, at)
    if before.isdigit():
        if after in "%‰" or after in ".,:/'-" and later.isdigit():
            return True
        if after == " " and later.isdigit():
            return _in_groups(text, at + 1)
    return parts and (after in "'-" and before.isalnum() and later.isalnum() or before in "'-" and earlier.isalnum() and after.isalnum())


def _in_groups(text: str, at: int) -> bool:
    """Whether the blank before this place stands inside a number, as in 1 500 000."""
    return re.match(r"\d{3}(?!\d)", text[at:at + 4]) is not None and re.search(r"(?<!\d)\d{1,3} $", text[max(0, at - 5):at]) is not None

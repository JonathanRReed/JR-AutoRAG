"""A text in one spelling, to compare by, with the way back to the place of each sign in the original.

Files and people write the same words with other signs: ü as one letter or as u and two dots, “ or ", a ligature, a soft
hyphen, a line break. None of these changes what is said, so a quote may differ in them. A line break stays a line break, since
a word can go on behind it. Nothing folded is ever shown.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterator
from functools import cached_property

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
        return [(match.group().casefold().replace("-\n", ""), *match.span()) for match in WORD.finditer(self.text)]


WORD = re.compile(r"\w+(?:(?<=[^\W\d_])-\n(?=[^\W\d_])\w+)*|[^\w\s\0]")  # A word can go on in the next line.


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
    if _NO_BLANKS.match(before) and _NO_BLANKS.match(after):
        return ""
    return "\n" if "\n" in seen else " "


def differences(quote: str, original: str) -> list[str]:
    """The kinds of signs in which two spellings of the same words differ."""
    broken = "-\n" in Folded(quote).text or "-\n" in Folded(original).text

    def plain(text: str, kind: str = "") -> str:
        text = Folded(text, kind).text
        text = re.sub(r"-[ \n]?", "", text) if broken else text
        text = re.sub(r"(?<=\d,)\n(?=\d{3})", "", text) if kind != "blanks" else text
        return text if kind == "blanks" else re.sub(r"(?<=\d) (?=[%‰])", "", text.replace("\n", " "))

    found = [kind for kind in KINDS if plain(quote, kind) != plain(original, kind)]
    if broken and "hyphens" not in found and re.findall(r"-\s?", quote) != re.findall(r"-\s?", original):
        found.append("hyphens")
    return found or ["other"]

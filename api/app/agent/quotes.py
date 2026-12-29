"""Look a quote up in a text, and say what stands there when it is not the same. By comparing letters, without a model."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from typing import NamedTuple

from .citations import PATTERN

_WORD = re.compile(r"\w+|[^\w\s\0]")
_QUOTES = re.compile("“([^“”\n]+(?:\n(?!\\s*\n)[^“”\n]*)*)”|„([^„“”]+)[“”]|«([^«»]+)»|»([^«»]+)«|\"([^\"]+)\"|^>[ \t]?([^\n]+(?:\n>[^\n]*)*)", re.MULTILINE)
_PARAGRAPH = re.compile(r"\n\s*\n")
_FEWEST_WORDS = 3  # A shorter quote without a citation is mostly a name or a term.
_LEAST_LIKE = 0.5
_MOST_CHECKS = 200


class Match(NamedTuple):
    start: int
    end: int
    exact: bool


class Near(NamedTuple):
    start: int
    end: int
    similarity: float
    differences: list[dict[str, str]]


def look_for(quote: str, text: str, start: int, end: int) -> Match | None:
    """The quote in the cited place, else the one closest to it."""
    quote = quote.strip()
    if not quote:
        return None
    for exact in (True, False):
        pattern = re.compile(re.escape(quote) if exact else r"\s+".join(re.escape(part) for part in quote.split()))
        found = [match.span() for match in pattern.finditer(text)]
        if found:
            low, high = min(found, key=lambda span: (not (start <= span[0] and span[1] <= end), abs(span[0] - start), span))
            return Match(low, high, exact)
    return None


def nearest(quote: str, text: str, around: int) -> Near | None:
    """The run of words that shares most words with the quote, and where the two differ. None when less than half fits."""
    wanted = [match.group().casefold() for match in _WORD.finditer(unicodedata.normalize("NFC", quote))]
    words = [(match.group().casefold(), *match.span()) for match in _WORD.finditer(text)]
    size = min(len(wanted), len(words))
    if not size:
        return None
    needed, window = Counter(wanted), Counter[str]()
    shared, best, at = 0, -1, 0
    for place, (word, start, _) in enumerate(words):
        window[word] += 1
        shared += window[word] <= needed[word]
        if place >= size:
            gone = words[place - size][0]
            shared -= window[gone] <= needed[gone]
            window[gone] -= 1
        first = max(0, place - size + 1)
        if shared > best or shared == best and abs(words[first][1] - around) < abs(words[at][1] - around):
            best, at = shared, first
    if best < _LEAST_LIKE * len(wanted):
        return None
    spare = max(2, size // 5)
    low, high = max(0, at - spare), min(len(words), at + size + spare)
    region = [word for word, *_ in words[low:high]]
    blocks = [block for block in SequenceMatcher(None, wanted, region, autojunk=False).get_matching_blocks() if block.size]
    if not blocks:
        return None
    first, last = low + blocks[0].b, low + blocks[-1].b + blocks[-1].size
    first, last = max(low, first - blocks[0].a), min(high, last + len(wanted) - blocks[-1].a - blocks[-1].size)
    compare = SequenceMatcher(None, wanted, [word for word, *_ in words[first:last]], autojunk=False)
    yours = [match.group() for match in _WORD.finditer(unicodedata.normalize("NFC", quote))]
    differences = [
        {"yours": " ".join(yours[a:b]), "original": text[words[first + c][1]:words[first + d - 1][2]] if d > c else ""}
        for kind, a, b, c, d in compare.get_opcodes() if kind != "equal"
    ]
    if not differences:  # The words are the same, so capitals or the form of a letter differ.
        differences = [{"yours": mine, "original": text[start:end]} for mine, (_, start, end) in zip(yours, words[first:last], strict=False)
                       if mine != text[start:end]]
    return Near(words[first][1], words[last - 1][2], round(compare.ratio(), 3), differences[:20])


def pairs_in(answer: str) -> list[tuple[str | None, list[str]]]:
    """Each quote of a text with the citation ids behind it.

    An id belongs to the quotes in front of it in the same paragraph, back to the id before. When there is none, it belongs
    to the quote right behind it, as in "[id]: ...".
    """
    pairs: list[tuple[str | None, list[str]]] = []
    at = 0
    for gap in [*(match.span() for match in _PARAGRAPH.finditer(answer)), (len(answer), len(answer))]:
        pairs += _pairs_in_paragraph(answer[at:gap[0]])
        at = gap[1]
    return pairs[:_MOST_CHECKS]


def _pairs_in_paragraph(paragraph: str) -> list[tuple[str | None, list[str]]]:
    items: list[tuple[int, str, str]] = [(match.start(), "id", match.group()) for match in PATTERN.finditer(paragraph)]
    for match in _QUOTES.finditer(paragraph):
        quote = next(group for group in match.groups() if group is not None)
        if match.group().startswith(">"):
            quote = re.sub(r"(?m)^>[ \t]?", "", quote)
        quote = PATTERN.sub("", quote).replace("[]", "").strip()
        if quote:
            items.append((match.start(), "quote", quote))
    items.sort()
    pairs: list[tuple[str | None, list[str]]] = []
    quotes: list[str] = []
    ids: list[str] = []
    for _, kind, value in [*items, (0, "end", "")]:
        if kind == "id":
            ids.append(value)
            continue
        if ids and (quotes or kind == "end"):  # The ids behind these quotes are complete.
            pairs += [(quote, ids) for quote in quotes] or [(None, [one]) for one in ids]
            quotes, ids = [], []
        if kind == "quote":
            if ids:
                pairs.append((value, ids))
                ids = []
            else:
                quotes.append(value)
    pairs += [(quote, []) for quote in quotes if len(quote.split()) >= _FEWEST_WORDS]
    return pairs

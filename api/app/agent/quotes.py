"""Look a quote up in a text, and say what stands there when it is not the same. By comparing letters, without a model."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from difflib import SequenceMatcher
from typing import NamedTuple

from .citations import PATTERN
from .fold import Folded, cuts, differences

_LEAST_LIKE = 0.5
MOST_PAIRS = 5000
_MOST_COMPARED = 50_000  # Pairs of equal words. Above it a comparison word by word takes seconds.
_GAP = re.compile(r" ?(?:\[ ?\.{3,} ?\]|\( ?\.{3,} ?\)|\.{3,}|\. \. \.(?: \.)?) ?")


class Match(NamedTuple):
    start: int
    end: int
    differences: list[str]  # Empty when the signs are the same.


class Near(NamedTuple):
    start: int
    end: int
    similarity: float
    differences: list[dict[str, str]]


def places(words: str, text: Folded, start: int, end: int, *, parts: bool = True, inside: bool = False,
           match_case: bool = True) -> Iterator[tuple[int, int]]:
    """Where these folded words stand between two places of the original, as places in the folded text."""
    pattern = re.compile(re.escape(words), 0 if match_case else re.IGNORECASE)
    at = 0
    while (match := pattern.search(text.text, at)) is not None:
        low, high = match.span()
        at = high
        if not inside and (cuts(text.text, low, parts=parts) or cuts(text.text, high, parts=parts)):
            at = low + 1
            continue
        first, last = text.span(low, high)
        if start <= first and last <= end:
            yield low, high


def look_for(quote: str, original: str, text: Folded, start: int, end: int) -> Match | None:
    """The whole quote between two places of the original. Only an ellipsis in it may stand for left out words."""
    quote = quote.strip()
    words = Folded(quote).text.strip()
    if not any(sign.isalnum() for sign in words):
        return None
    first = None
    for place in places(words, text, start, end):
        found = Match(*text.span(*place), [])
        if original[found.start:found.end] == quote:
            return found
        first = first or found
    if first is not None:
        return first._replace(differences=differences(quote, original[first.start:first.end]))
    pieces = [piece for piece in _GAP.split(words) if any(sign.isalnum() for sign in piece)]
    if len(pieces) < 2 and (not pieces or pieces[0] == words):
        return None
    spans = []
    for piece in pieces:
        place = next(places(piece, text, spans[-1][1] if spans else start, end), None)
        if place is None:
            return None
        spans.append(text.span(*place))
    return Match(spans[0][0], spans[-1][1], ["left_out_words" if len(pieces) > 1 else "ellipsis"])


def nearest(quote: str, original: str, text: Folded, around: int) -> Near | None:
    """The run of words that shares most words with the quote, and where the two differ. None when less than half fits."""
    folded = Folded(quote)
    wanted = [word for word, *_ in folded.words]
    words = text.words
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

    def original_words(first: int, last: int) -> tuple[int, int]:
        return text.span(words[first][1], words[last - 1][2])

    spare = max(2, size // 5)
    low, high = max(0, at - spare), min(len(words), at + size + spare)
    region = [word for word, *_ in words[low:high]]
    held = Counter(region)
    if sum(count * held[word] for word, count in needed.items()) > _MOST_COMPARED:
        return Near(*original_words(at, at + size), round(best / len(wanted), 3), [])
    blocks = [block for block in SequenceMatcher(None, wanted, region, autojunk=False).get_matching_blocks() if block.size]
    first, last = low + blocks[0].b, low + blocks[-1].b + blocks[-1].size
    first, last = max(low, first - blocks[0].a), min(high, last + len(wanted) - blocks[-1].a - blocks[-1].size)
    compare = SequenceMatcher(None, wanted, [word for word, *_ in words[first:last]], autojunk=False)
    yours = [quote[slice(*folded.span(start, end))] for _, start, end in folded.words]
    found = [
        {"yours": " ".join(yours[a:b]), "original": original[slice(*original_words(first + c, first + d))] if d > c else ""}
        for kind, a, b, c, d in compare.get_opcodes() if kind != "equal"
    ]
    if not found:  # The words are the same, so capitals differ.
        theirs = [original[slice(*original_words(place, place + 1))] for place in range(first, last)]
        found = [{"yours": mine, "original": other} for mine, other in zip(yours, theirs, strict=False) if mine != other]
    return Near(*original_words(first, last), round(compare.ratio(), 3), found[:20])


# Quotes and citation ids in an answer

# An id, or something that was meant to be one: letters and digits in three parts.
_ID = rf"{PATTERN.pattern}|(?<![\w-])(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[0-9A-Za-z]{{12,}}+(?:[-‐‑–][0-9A-Za-z]{{1,12}}){{2}}(?![\w-])"
_IDS = re.compile(_ID)
_BETWEEN = re.compile(r"[\[\]()\s,;]*")
_SOURCE = rf"[\[(]?(?:{_ID})(?:[\[\](),;\s]*+(?:{_ID})){{0,20}}+[\])]?"
_ID_INSIDE = re.compile(rf"[ \t]?({_SOURCE})([\"”“»«])(?=\s|$|[)\].,;:!?])")
_ID_AT_THE_END = re.compile(rf"{_SOURCE}\s*$")
_BLOCK = re.compile(r"^ {0,3}>.*(?:\n {0,3}>.*)*", re.MULTILINE)
_PARAGRAPH = re.compile(r"\n\s*\n")
_MARKS = "\"“”„«»"
_MARK = re.compile(f"[{_MARKS}]")


class Pair(NamedTuple):
    quote: str | None
    citation: str | None
    clear: bool = True  # False when it can't be told where the quote begins and ends.


def pairs_in(answer: str) -> list[Pair]:
    """Each quote of an answer with each citation id behind it.

    A quote goes from its first to its last quotation mark, and marks inside it belong to it. The ids that follow in the same
    paragraph are its sources. A quote without an id is in the list, and so is an id without a quote. Soon after
    ``MOST_PAIRS`` the list ends.
    """
    answer = _ID_INSIDE.sub(r"\2\1", answer)  # "The fee is 5 euros [id]" is a quote too.
    items: list[tuple[int, int, str, Pair]] = []

    def take(start: int, end: int, quote: str, clear: bool) -> None:
        if quote.strip():
            items.append((start, end, "quote", Pair(quote.strip() if clear else quote.rstrip(" [("), None, clear)))

    def take_block(block: re.Match[str]) -> str:
        text = re.sub(r"(?m)^ {0,3}>[ \t]?", "", block.group())
        source = _ID_AT_THE_END.search(text)
        quote = text[:source.start()] if source else text
        if _IDS.search(quote):
            return re.sub(r"(?m)^( {0,3})>", r"\1 ", block.group())  # An answer of its own.
        marked = list(_marked(quote.strip(), 0))
        if len(marked) == 1 and marked[0][2] and marked[0][:2] == (0, len(quote.strip())):
            quote = quote.strip()[1:-1]
        first_id = _IDS.search(block.group())
        end = first_id.start() if first_id else block.end() - block.start()
        take(block.start(), block.start() + end, quote, True)
        return "." * end + block.group()[end:]

    text = _BLOCK.sub(take_block, answer)
    at = 0
    for found in [*_IDS.finditer(text), None]:
        stop = found.start() if found else len(text)
        for start, end, clear in _marked(text[at:stop], at):
            take(start, end, text[start + 1:end - 1] if clear else text[start:end], clear)
        if found:
            items.append((*found.span(), "id", Pair(None, found.group())))
            at = found.end()
    return _paired(sorted(items, key=lambda item: item[0]), text)


def _paired(items: list[tuple[int, int, str, Pair]], text: str) -> list[Pair]:
    pairs: list[Pair] = []
    waiting: list[Pair] = []  # Quotes that no id has followed yet.
    sources: list[Pair] | None = None  # The quotes of the id just before.
    last = 0
    for start, end, kind, item in items:
        if len(pairs) > MOST_PAIRS:
            break
        gap = text[last:start]
        apart = _PARAGRAPH.search(gap) is not None
        if kind == "quote":
            if apart:
                pairs += waiting
                waiting = []
            waiting.append(item)
            sources = None
        else:
            if sources is None or apart or not _BETWEEN.fullmatch(gap):
                sources = [] if apart else waiting
                pairs += waiting if apart else []
                waiting = []
            pairs += [quote._replace(citation=item.citation) for quote in sources] or [item]
        last = end
    return pairs + waiting


def _marked(text: str, offset: int) -> Iterator[tuple[int, int, bool]]:
    """Each text between quotation marks with its marks, the outermost ones. False when a mark has no partner."""
    open_marks: list[str] = []
    begin = done = 0
    for match in _MARK.finditer(text):
        sign, at = match.group(), match.start()
        inner = open_marks[-1] if open_marks else ""
        if _closes(sign, inner, text, at):
            open_marks.pop()
            if not open_marks:
                yield offset + begin, offset + at + 1, True
                done = at + 1
        elif sign == "”" and inner or sign == '"' and _side(text, at) == "end":
            if not open_marks:
                yield offset + done, offset + at + 1, False
                done = at + 1
            # Inside a quote it is a sign like any other, such as the one for inches.
        else:
            if not open_marks:
                begin = at
            open_marks.append(sign)
    if open_marks:
        yield offset + begin, offset + len(text), False


def _closes(sign: str, inner: str, text: str, at: int) -> bool:
    if sign == '"':
        return inner == '"' and _side(text, at) != "begin"
    if sign in "«»":
        return inner in ("«", "»") and (inner != sign or _side(text, at) == "end")
    return sign == "“" and inner == "„" or sign == "”" and inner in ("“", "„", "”")


def _side(text: str, at: int) -> str:
    """Whether a mark stands where a quote begins or where one ends, by the signs beside it."""
    low, high = at - 1, at + 1
    while low >= 0 and text[low] in _MARKS:
        low -= 1
    while high < len(text) and text[high] in _MARKS:
        high += 1
    before, after = text[low] if low >= 0 else " ", text[high] if high < len(text) else " "
    begins = (before.isspace() or before in "([{-–—/'‘*_:>") and not after.isspace()
    ends = (after.isspace() or after in ")]}.,;:!?-–—/'’*_") and not before.isspace()
    return "" if begins == ends else "begin" if begins else "end"

"""Plain text rules for the exam: exact spans, answers, numbers and look-alikes. No model."""

from __future__ import annotations

import re
import zlib
from collections.abc import Iterable
from functools import lru_cache

from ..added_lines import STORED_AS_READ, added_lines
from ..chunking import RecursiveChunker
from ..documents import Document

Span = tuple[int, int]

_WORD = re.compile(r"\w+(?:['’]\w+)?")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_SENTENCE = re.compile(r"\S.*?(?:[.!?](?=\s)|\n|$)", re.S)
_ENDING = re.compile(r"(?:ing|ies|ed|es|ly|s)$")
_STOP = frozenset(
    "a an and are as at be been being but by can could did do does for from had has have he her his how i if in into "
    "is it its may might more most much many not of on or our shall she should so some such than that the their them "
    "then there these they this those to under was we were what when where which while who whom whose why will with "
    "would you your".split()
)
# Words that only make sense to someone who is looking at the passage.
_POINTS_AT_PASSAGE = re.compile(
    r"\b(?:th(?:e|is|ese|ose)|above|following|given|provided)\s+(?:\w+\s+)?"
    r"(?:passages?|texts?|documents?|articles?|excerpts?|authors?|papers?|study|studies|tables?|figures?|sections?|"
    r"paragraphs?|abstracts?|agreement|report|sentences?)\b"
    r"|\baccording to (?:it|this|them)\b|\b(?:mentioned|described|listed|shown|stated) (?:above|below|here)\b",
    re.I,
)
_STARTS_WITH_POINTER = re.compile(
    r"^(?:(?:and|but|so)\b|(?:what|who|when|where|why|how|which)\s+(?:is|was|were|are|did|does|do|has|had)\s+"
    r"(?:it|he|she|they|this|that|these|those)\b)",
    re.I,
)

_ASKING = re.compile(
    r"(?:who|whom|whose|what|when|where|which|why|how|is|are|was|were|do|does|did|can|could|has|have|had|will|would|should)\b",
    re.I,
)

SKETCH_SIZE = 64
_SKETCH_CHARS = 200_000


def words(text: str) -> list[str]:
    return [w.replace("’", "'").removesuffix("'s") for w in _WORD.findall(text.casefold())]


def stem(word: str) -> str:
    cut = _ENDING.sub("", word)
    return cut if len(cut) >= 4 else word


def content_words(text: str) -> set[str]:
    """The words that carry the subject, with common endings cut."""
    return {stem(w) for w in words(text) if w not in _STOP and (len(w) > 1 or w.isdigit())}


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def share(part: Iterable[str], whole: Iterable[str]) -> float:
    """How much of ``part`` also appears in ``whole``. 0 when there is nothing to find."""
    part = set(part)
    return len(part & set(whole)) / len(part) if part else 0.0


def sentences(text: str) -> list[Span]:
    spans = []
    for match in _SENTENCE.finditer(text):
        end = match.start() + len(match.group().rstrip())
        if end > match.start():
            spans.append((match.start(), end))
    return spans


def own_words(doc: Document) -> str:
    """The document's own text, with the lines that an older version put before each piece blanked out.

    Blanked, not cut, so every position still matches the stored text.
    """
    return doc.text if STORED_AS_READ in doc.metadata else _without_added_lines(doc.text, doc.title)


@lru_cache(maxsize=256)
def _without_added_lines(text: str, title: str) -> str:
    parts, at = [], 0
    for lines in added_lines(Document("", title, text, {})):
        parts += [text[at:lines.start], re.sub(r"[^\n]", " ", text[lines.start:lines.end])]
        at = lines.end
    return "".join([*parts, text[at:]])


@lru_cache(maxsize=4096)
def find_all(text: str, quote: str) -> tuple[Span, ...]:
    """Every place ``quote`` stands in ``text``, allowing only different spacing and quote marks.

    Pieces of a document overlap where they were cut, so one sentence can stand in the text twice.
    """
    # A longer gap is a blanked header. Words on both sides of one are not a sentence of the document.
    pattern = r"\s{1,12}".join(re.escape(piece) for piece in quote.strip().strip("\"“”").split())
    if not pattern:
        return ()
    pattern = re.sub(r"['’‘]", "['’‘]", pattern)
    pattern = re.sub(r"[\"“”]", "[\"“”]", pattern)
    return tuple(match.span() for match in re.finditer(pattern, text))


def forget_texts() -> None:
    """Drop the texts the two lookups above keep in memory."""
    _without_added_lines.cache_clear()
    find_all.cache_clear()


def find_quote(text: str, quote: str) -> Span | None:
    return next(iter(find_all(text, quote)), None)


_ARTICLES = frozenset({"a", "an", "the"})
_HYPHEN = "-\u2010\u2011"
_COMPOUND = re.compile(rf"\w+(?:[{_HYPHEN}]\w+)+")
# What ends a sentence, or a paragraph that has no full stop.
_BREAK = re.compile(r"[.!?][\"'”’)\]]*\s|\n[ \t]*\n")


def _pieces(text: str) -> list[tuple[str, int, int]]:
    """Each word with its place, without articles."""
    found = [(m.group().casefold().replace("’", "'").removesuffix("'s"), *m.span()) for m in _WORD.finditer(text)]
    return [piece for piece in found if piece[0] not in _ARTICLES]


def _part_of_a_word(text: str, start: int, end: int) -> bool:
    """Whether a hyphen or a decimal point ties these words to more, as "toxic" in "non-toxic" or "3" in "1.3"."""
    before, after = text[max(0, start - 2) : start], text[end : end + 2]
    return (
        len(before) == 2 and (before[1] in _HYPHEN and before[0].isalnum() or before[1] in ".," and before[0].isdigit()
                              and text[start].isdigit())
        or len(after) == 2 and (after[0] in _HYPHEN and after[1].isalnum() or after[0] in ".," and after[1].isdigit()
                                and text[end - 1].isdigit())
    )


def has_answer(text: str, answer: str) -> bool:
    """The answer stands in the text as whole words within one sentence, and all its numbers are there."""
    wanted = _pieces(answer)
    if not wanted or not numbers(answer) <= numbers(text):
        return False
    present = _pieces(text)
    size = len(wanted)
    # An answer such as "Dr. Brandt" holds a full stop of its own.
    stops = [bool(_BREAK.search(answer[a[2] : b[1]])) for a, b in zip(wanted, wanted[1:], strict=False)]
    for i in range(len(present) - size + 1):
        here = present[i : i + size]
        if [p[0] for p in here] != [w[0] for w in wanted] or _part_of_a_word(text, here[0][1], here[-1][2]):
            continue
        if all(stop or not _BREAK.search(text[a[2] : b[1]]) for a, b, stop in zip(here, here[1:], stops, strict=False)):
            return True
    return False


def _cuts_a_compound(whole: str, part: str) -> bool:
    """Whether ``part`` has only a piece of a hyphenated word in ``whole``: "toxic" is not "non-toxic"."""
    there = set(words(part))
    return any(there & pieces and not pieces <= there for pieces in (set(words(c)) for c in _COMPOUND.findall(whole)))


def same_answer(expected: str, given: str) -> bool | None:
    """Whether two short answers agree. None when words alone cannot tell."""
    if not given.strip():
        return False
    if numbers(expected) - numbers(given):
        return False
    if has_answer(given, expected) or has_answer(expected, given):
        return True
    if _cuts_a_compound(expected, given) or _cuts_a_compound(given, expected):
        return False
    left, right = content_words(expected), content_words(given)
    if not left or not right:
        return None
    overlap = 2 * len(left & right) / (len(left) + len(right))
    if overlap >= 0.6:
        return True
    return False if overlap == 0 else None


def stands_alone(question: str) -> bool:
    """A reader who has not seen the passage can tell what is being asked."""
    return (
        len(content_words(question)) >= 2
        and not _POINTS_AT_PASSAGE.search(question)
        and not _STARTS_WITH_POINTER.search(question)
    )


def asks(text: str) -> bool:
    """It is worded as a question, not as a statement or an order."""
    return text.rstrip().endswith("?") or bool(_ASKING.match(text))


def same_question(a: str, b: str) -> bool:
    left, right = content_words(a), content_words(b)
    if not left or not right:
        return words(a) == words(b)
    return len(left & right) / len(left | right) >= 0.85


def sketch(text: str) -> frozenset[int]:
    """A small fingerprint of a text: its lowest-numbered five-word runs."""
    tokens = words(text[:_SKETCH_CHARS])
    runs = {zlib.crc32(" ".join(tokens[i : i + 5]).encode()) for i in range(max(1, len(tokens) - 4))}
    return frozenset(sorted(runs)[:SKETCH_SIZE])


def alike(a: frozenset[int], b: frozenset[int]) -> bool:
    """Whether two sketches come from nearly the same text."""
    lowest = sorted(a | b)[:SKETCH_SIZE]
    return bool(lowest) and len(a & b & set(lowest)) / len(lowest) >= 0.7


class Originals:
    """Remembers the texts it has seen and turns near-copies away."""

    def __init__(self) -> None:
        self._kept: list[frozenset[int]] = []
        self._holding: dict[int, list[int]] = {}

    def add(self, text: str) -> bool:
        """Remember this text. False when it is a near-copy of an earlier one."""
        new = sketch(text)
        if any(alike(new, self._kept[i]) for i in {i for value in new for i in self._holding.get(value, ())}):
            return False
        for value in new:
            self._holding.setdefault(value, []).append(len(self._kept))
        self._kept.append(new)
        return True


def passages(text: str, size: int = 900) -> list[Span]:
    """Pieces of a document worth asking about: prose, not menus, tables or page furniture."""
    kept = []
    for chunk in RecursiveChunker(target_size=size, overlap=0).chunk(text):
        letters = sum(c.isalpha() or c.isspace() for c in chunk.text)
        if len(chunk.text) >= 120 and letters / len(chunk.text) >= 0.75 and len(content_words(chunk.text)) >= 12:
            kept.append((chunk.start_char, chunk.end_char))
    return kept

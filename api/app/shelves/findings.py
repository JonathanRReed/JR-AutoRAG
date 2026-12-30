"""Where the words stand that hold a file back, so that a person can look at each of them, and what a release holds for."""

from __future__ import annotations

import hashlib
import re
from array import array
from bisect import bisect_right
from collections.abc import Iterable
from itertools import pairwise
from typing import Any

MOST = 1000  # Sentences of one file. Nobody looks at more.
_AROUND = 300  # Letters on both sides.
_LONGEST = 300  # A sentence is followed so far to both sides of what was found.
_WORD = re.compile(r"[^\W_]+")
_BETWEEN = re.compile(r"[\W_]+")
_ENDS = re.compile(r"[.!?](?=\s)|\n")
_TAKEN_OUT = "[FILTERED]"

# Why a release has ended.
CHANGED, OTHER_TEXT, MORE = "changed", "other_text", "more"


def whole(name: str, text: str, beside: Iterable[str]) -> tuple[str, int]:
    """All that is screened of a file, and where its text begins in it."""
    return "\n\n".join([f"{name}\n{text}", *filter(None, beside)]), len(name) + 1


class _Letters:
    """A text by its letters and digits alone. The checks look at it without some of its other signs, so only these are the same."""

    def __init__(self, text: str) -> None:
        self._text, self.all = text, _BETWEEN.sub("", text)
        self._starts, self._places = array("I"), array("I")
        count = 0
        for word in _WORD.finditer(text):
            self._starts.append(count)
            self._places.append(word.start())
            count += word.end() - word.start()

    def _place(self, letter: int) -> int:
        word = bisect_right(self._starts, letter) - 1
        return self._places[word] + letter - self._starts[word]

    def find(self, wanted: str) -> list[tuple[int, int]]:
        """Every place of these words. What was taken out between them may be anything short."""
        parts = [part for one in wanted.split(_TAKEN_OUT) if (part := _BETWEEN.sub("", one))]
        if not parts:
            return []
        found: list[tuple[int, int]] = []
        inside: list[tuple[int, int]] = []  # Longer words.
        at = self.all.find(parts[0])
        while at >= 0 and len(found) <= MOST:
            end = at + len(parts[0])
            for part in parts[1:]:
                after = self.all.find(part, end, end + len(part) + _LONGEST)
                end = after + len(part) if after >= 0 else -1
                if end < 0:
                    break
            if end >= 0:
                start, stop = self._place(at), self._place(end - 1) + 1
                apart = not self._text[max(0, start - 1):start].isalnum() and not self._text[stop:stop + 1].isalnum()
                if apart or len(inside) <= MOST:
                    (found if apart else inside).append((start, stop))
            at = self.all.find(parts[0], at + 1)
        return found or inside


def _sentence(text: str, start: int, end: int) -> tuple[int, int]:
    low, high = max(0, start - _LONGEST), min(len(text), end + _LONGEST)
    for one in _ENDS.finditer(text, low, start):
        low = one.end()
    if one := _ENDS.search(text, end, high):
        high = one.start() + (one[0] != "\n")
    while low < start and text[low].isspace():
        low += 1
    while high > end and text[high - 1].isspace():
        high -= 1
    return low, high


def places(text: str, found: list[tuple[str, str]], pages: list[tuple[int, int]]) -> dict[str, Any]:
    """Every sentence with something that was found, and those ``pages`` whose picture held something.

    ``unknown``: how many findings have no place in the text. ``text`` is the name of exactly this text.
    """
    from ..core.source_screening import MODEL_DIRECTED_GUARD_CATEGORIES

    wanted = list(dict.fromkeys(words for kind, words in found if not kind or kind in MODEL_DIRECTED_GUARD_CATEGORIES))
    letters, spans, unknown = _Letters(text), [one for one in pages if one[0] < one[1]], 0
    for words in wanted[:MOST + 1]:
        here = letters.find(words)
        unknown += not here
        spans += [_sentence(text, *one) for one in here]
        if len(spans) > 10 * MOST:
            break
    joined: list[list[int]] = []
    for start, end in sorted(spans):
        if joined and start <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])
    return {"text": hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest(), "places": joined, "unknown": unknown,
            "too_many": len(wanted) > MOST or len(joined) > MOST}


def blocks(text: str, spans: list[list[int]]) -> list[list[tuple[bool, str]]]:
    """The sentences with the text around them, those that stand close together in one block. Each part says whether it was found."""
    made: list[list[list[int]]] = []
    for span in spans[:MOST]:
        if made and span[0] - made[-1][-1][1] <= 2 * _AROUND:
            made[-1].append(span)
        else:
            made.append([span])
    shown = []
    for group in made:
        first, last = group[0][0], group[-1][1]
        parts = [(False, text[max(0, first - _AROUND):first])]
        for (start, end), after in pairwise([*group, None]):
            parts += [(True, text[start:end]), (False, text[end:after[0]] if after else text[last:last + _AROUND])]
        shown.append([part for part in parts if part[1].strip()])
    return shown


def can_be_released(found: dict[str, Any] | None) -> bool:
    """Whether a person was shown all that was found."""
    return bool(found and found["places"] and not found["unknown"] and not found["too_many"])


def ended(release: dict[str, Any], sha256: str, found: dict[str, Any]) -> str:
    """Why a release doesn't hold for this file, or nothing when it does."""
    if sha256 != release["sha256"]:
        return CHANGED
    if (shown := release["texts"].get(found["text"])) is None:
        return OTHER_TEXT
    starts = [start for start, _ in shown]
    seen = all((at := bisect_right(starts, start) - 1) >= 0 and end <= shown[at][1] for start, end in found["places"])
    return "" if seen and can_be_released(found) else MORE

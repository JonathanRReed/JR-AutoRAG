"""Where the words stand that hold a file back, so that a person can look at each of them, and what a release holds for."""

from __future__ import annotations

import hashlib
import re
from array import array
from bisect import bisect_right
from functools import partial
from itertools import accumulate, pairwise
from typing import Any, NamedTuple

MOST = 1000  # Sentences of one file. Nobody looks at more.
_AROUND = 300  # Letters on both sides.
_LONGEST = 5000  # A sentence that goes on for longer to one side of what was found is not shown, and so the file can't be released.
_GAP = 300  # Letters that may have been taken out between two parts of what was found.
_A_WORD = 20  # What a sentence is made of when it has fewer letters. Such a one often stands inside of longer words by chance.
_WORD = re.compile(r"[^\W_]+")
_BETWEEN = re.compile(r"[\W_]+")
_ENDS = re.compile(r"[.!?](?=\s)|\n")
_UNSEEN = re.compile("[\u00ad\u061c\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")
_PARAGRAPH = re.compile(r"\n\s*\n")
_TAKEN_OUT = "[FILTERED]"

# Why a release has ended.
CHANGED, OTHER_TEXT, MORE, DAMAGED = "changed", "other_text", "more", "damaged"


class Parts(NamedTuple):
    """All that an answer can hold of a file."""

    name: str
    text: str
    beside: list[str]  # Its title, and the names of its sheets, pages and pictures.

    def whole(self) -> tuple[str, list[int]]:
        """One text of all of it, and where the parts begin in it."""
        parts = [f"{self.name}\n{self.text}", *self.beside]
        ends = accumulate(len(part) + 2 for part in parts[:-1])
        return "\n\n".join(parts), [0, len(self.name) + 1, *ends]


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

    def find(self, wanted: str, inside_words: bool) -> tuple[list[tuple[int, int]], bool]:
        """Every place of these words, and whether there are more than can be shown. What was taken out between them may be anything short.

        Those inside of longer words only count with ``inside_words``, or when there are no others.
        """
        parts = [part for one in wanted.split(_TAKEN_OUT) if (part := _BETWEEN.sub("", one))]
        if not parts:
            return [], False
        found: list[tuple[int, int]] = []
        inside: list[tuple[int, int]] = []  # Longer words.
        at = self.all.find(parts[0])
        while at >= 0 and len(found) <= MOST and not (inside_words and len(inside) > MOST):
            end = at + len(parts[0])
            for part in parts[1:]:
                after = self.all.find(part, end, end + len(part) + _GAP)
                end = after + len(part) if after >= 0 else -1
                if end < 0:
                    break
            if end >= 0:
                start, stop = self._place(at), self._place(end - 1) + 1
                apart = not self._text[max(0, start - 1):start].isalnum() and not self._text[stop:stop + 1].isalnum()
                if apart:
                    found.append((start, stop))
                elif inside_words or not found and len(inside) <= MOST:
                    inside.append((start, stop))
            at = self.all.find(parts[0], at + 1)
        if found and not inside_words:
            inside = []
        return found + inside, max(len(found), len(inside)) > MOST


def _sentence(text: str, start: int, end: int) -> tuple[int, int, bool]:
    """All of the sentence around a place, and whether that is really all of it."""
    low, high = max(0, start - _LONGEST), min(len(text), end + _LONGEST)
    begins, stops = low == 0, high == len(text)
    for one in _ENDS.finditer(text, low, start):
        low, begins = one.end(), True
    if one := _ENDS.search(text, end, high):
        high, stops = one.start() + (one[0] != "\n"), True
    while low < start and text[low].isspace():
        low += 1
    while high > end and text[high - 1].isspace():
        high -= 1
    return low, high, begins and stops


def places(text: str, found: list[tuple[str, str]], pages: list[tuple[int, int]]) -> dict[str, Any]:
    """Every sentence with something that was found, and those ``pages`` whose picture held something.

    ``unknown``: how many findings have no place in the text. ``text`` is the name of exactly this text.
    """
    from ..core.source_screening import MODEL_DIRECTED_GUARD_CATEGORIES

    wanted = list(dict.fromkeys(words for kind, words in found if not kind or kind in MODEL_DIRECTED_GUARD_CATEGORIES))
    letters, spans, unknown = _Letters(text), [one for one in pages if one[0] < one[1]], 0
    phrases = {words for kind, words in found if kind}
    too_many = len(wanted) > MOST
    for words in wanted[:MOST]:
        here, more = letters.find(words, words in phrases or len(words) >= _A_WORD)
        unknown += not here
        for one in here:
            start, end, all_of_it = _sentence(text, *one)
            spans.append((start, end))
            too_many |= not all_of_it
        if too_many := too_many or more or len(spans) > 10 * MOST:
            break
    joined: list[list[int]] = []
    for start, end in sorted(spans):
        if joined and start <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])
    return {"text": hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest(), "places": joined, "unknown": unknown,
            "too_many": too_many or len(joined) > MOST}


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


def check_all(parts: Parts, markdown: bool) -> bool:
    """Every check on every part, beside the others as for any file and by itself, before and after phrases are taken out.

    None is left out because another has found something already. Gives whether any of them did.
    """
    from ..core.source_screening import screen_submitted_text

    held = []

    def check(text: str, title: str, markdown: bool = False) -> None:
        for one in dict.fromkeys((text, _UNSEEN.sub("", text))):  # As it is, and as a person reads it.
            first = screen_submitted_text(one, title, markdown)
            held.append(first.held)
            if first.text != one:
                held.append(screen_submitted_text(first.text, title, markdown).held)

    beside = list(dict.fromkeys(filter(None, parts.beside)))
    check(parts.text, parts.name, markdown)
    check("\n\n".join(_PARAGRAPH.split(parts.text, 3)[:3]), "", markdown)  # Only its beginning can be another one without the name.
    check("\n\n".join(beside), parts.name)
    for one in dict.fromkeys((parts.name, *beside)):
        check(one, "")
    return any(held)


def without_phrases(text: str, name: str, markdown: bool) -> tuple[str, int]:
    """The text without the phrases that are taken out of every file, and how many those were."""
    from ..core.source_screening import screen_submitted_text

    found = screen_submitted_text(text, name, markdown)
    return found.text, len(found.guard_runs[0])


def something_left(parts: Parts, places: list[list[int]], markdown: bool, redact: bool) -> bool:
    """Whether the checks still find something in a file when all that a person was shown is taken out of it.

    This doesn't rely on the list of what was found. In the place of each sentence stands a plain one that speaks to the same reader.
    So what stood on both sides never becomes one sentence, and an order that leans on what was taken out is still found.
    """
    from ..core.directive_detector import is_transcript, without_orders
    from ..core.pii_detector import mask_texts
    from ..core.source_screening import versions_of

    versions = partial(versions_of, markdown_upload=markdown)
    whole, starts = parts.whole()
    transcript, ends = is_transcript(whole), [end for _, end in places]

    def without_places(part: str, at: int) -> str:
        pieces, last = [], 0
        for start, end in places[bisect_right(ends, at):]:
            if start >= at + len(part):
                break
            low, high = max(0, start - at), min(len(part), end - at)
            while low < high and part[low].isspace():
                low += 1
            while high > low and part[high - 1].isspace():
                high -= 1
            pieces += [_on_lines(part[last:low], after=last > 0, before=True), without_orders(part[low:high], transcript, versions)]
            last = high
        return "".join([*pieces, _on_lines(part[last:], after=last > 0, before=False)])

    def rest_of(name: str, text: str, beside: list[str]) -> Parts:
        name, text, *beside = map(without_places, (name, text, *beside), starts)
        return Parts(name, text, beside)

    if check_all(rest_of(*parts), markdown):
        return True
    if not redact:
        return False
    # In the order in which a released file gets its masks. All of it is masked first, because a value is masked in every place when it's found
    # in one, and that one can be in a sentence that was shown. Each mask is as long as what it hides, so the places are the same.
    text, name, *beside = mask_texts(parts.text, parts.name, *parts.beside)
    rest = rest_of(name, text, beside)
    text, name, *beside = mask_texts(without_phrases(rest.text, rest.name, markdown)[0], rest.name, *rest.beside)
    return check_all(rest, markdown) or check_all(Parts(name, text, beside), markdown)


def _on_lines(text: str, *, after: bool, before: bool) -> str:
    """What stands between sentences that were taken out, on lines of its own. It never gets a second line break, which would begin a new paragraph."""
    if after and text and "\n" not in text[:len(text) - len(text.lstrip())]:
        text = "\n" + text
    return text + "\n" if before and text and "\n" not in text[len(text.rstrip()):] else text


def can_be_released(found: dict[str, Any] | None) -> bool:
    """Whether a person was shown all that was found, and nothing else is found without that."""
    return bool(found and found["places"] and not found["unknown"] and not found["too_many"] and not found.get("left"))


def decisions(current: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What people have decided about files, by their ids. A decision that isn't whole counts as ended."""
    kept = current.get("released")
    return {str(one_id): one if _is_whole(one) else {"ended": DAMAGED} for one_id, one in kept.items()} if isinstance(kept, dict) else {}


def _is_whole(one: Any) -> bool:
    if not isinstance(one, dict):
        return False
    if "ended" in one:
        return "mark" not in one and isinstance(one["ended"], str)
    texts = one.get("texts")
    return all(isinstance(one.get(name), str) and one[name] for name in ("mark", "sha256", "rules", "account", "at")) and isinstance(texts, dict) \
        and all(isinstance(places, list) and all(isinstance(place, list) and len(place) == 2 and all(type(at) is int for at in place)
                                                 for place in places) for places in texts.values())


def ended(release: dict[str, Any], sha256: str, found: dict[str, Any]) -> str:
    """Why a release doesn't hold for this file, or nothing when it does."""
    if sha256 != release["sha256"]:
        return CHANGED
    if (shown := release["texts"].get(found["text"])) is None:
        return OTHER_TEXT
    starts = [start for start, _ in shown]
    seen = all((at := bisect_right(starts, start) - 1) >= 0 and end <= shown[at][1] for start, end in found["places"])
    return "" if seen and can_be_released(found) else MORE

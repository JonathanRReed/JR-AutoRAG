"""What an answer is made of: the text, its place, its citation id and the check of a quote. The same for every kind of source."""

from __future__ import annotations

import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

from ..core.chunking import _sentence_spans
from ..core.words import words
from .citations import Citation, Seal, looks_like_one, version_name
from .contract import (
    BAD_INPUT,
    FOUND,
    FROM_PICTURE,
    NO_ACCESS,
    NOTHING,
    QUOTE_NOTE,
    UNTRUSTED,
    AgentError,
    serialize,
)
from .quotes import MOST_PAIRS, Pair, look_closely, look_for, nearest, pairs_in
from .show import place_in_words
from .view import View

STRONG, WEAK = 0.7, 0.25
_LABELS = ("none", "weak", "strong")
_SENTENCE_REACH = 1500
_MOST_CHECKS = 200
_MOST_SHOWN = 600  # Characters of what an ellipsis left out.
_MOST_QUOTED = 240
_UNCHECKED = {"no_citation", "no_quote", "unclear_quote", "not_checked"}


def tokens_in(value: Any) -> int:
    """About as many as a model counts. The same for everyone, so that a limit always cuts at the same place."""
    return math.ceil(len((value if isinstance(value, str) else serialize(value)).encode()) / 4)


class Answers(ABC):
    """The commands that need no more than a gate. Where the documents are kept is up to the class below."""

    index: str  # The letters that name it in a citation id.

    @abstractmethod
    def _seal_of(self, view: View) -> Seal:
        """The seal of the index that the document is in."""

    @abstractmethod
    def _version(self, gate: Any) -> str:
        """Names all that a result depends on: the texts, how they were cut, and what is held back."""

    def _index_name(self, gate: Any) -> dict[str, Any]:
        return {"id": self.index, "version": self._version(gate)}

    @abstractmethod
    def _called(self, gate: Any, name: str) -> list[str]:
        """The ids of the documents that an agent means. More than one only when one name fits several."""

    @abstractmethod
    def _resolve(self, gate: Any, text: str) -> tuple[str, View | None, Citation | None]:
        """What is wrong with a citation, or nothing, and its document. An id never leads to any other document."""

    def _same_text(self, gate: Any, citation: Citation) -> dict[str, Any]:
        """Other documents with the text that was cited, as a hint."""
        return {}

    def _page_from_pdf(self, view: View, start: int, end: int) -> int | None:
        """The page, when the text itself doesn't say it."""
        return None

    @abstractmethod
    def _link(self, view: View, start: int, end: int) -> str:
        """Where a person can open the document, or nothing."""

    def _text_version(self, view: View) -> str:
        return self._seal_of(view).version(self._seal_of(view).document(view.id), view.version)

    def _source(self, view: View, *, full: bool = False) -> dict[str, Any]:
        """Which document, and which version of its text and its file. A plain hash would let someone test guesses for masked text."""
        long = 64 if full else 12
        return {
            "document_id": view.id, "title": view.title, "path": view.path, "type": view.type, "date": view.date,
            "text_version": self._text_version(view)[:long],
            "file_version": self._seal_of(view).of("file", view.id, view.file_sha256)[:long] if view.file_sha256 else None,
        }

    def _at(self, view: View, start: int, end: int) -> dict[str, Any]:
        """The place of these characters, in every form that is known."""
        place = {**view.place(start, end), "section": view.section(start, end) or None, "start": start, "end": end}
        return {**place, "citation": self._citation(view, start, end)}

    def _citation(self, view: View, start: int, end: int) -> str:
        seal = self._seal_of(view)
        return str(Citation(seal.index, seal.document(view.id), version_name(self._text_version(view)), start, end))

    def _marks(self, view: View) -> dict[str, Any]:
        return {**({"redacted": True} if view.redacted and "\u2588" in view.text else {}),
                **({"phrases_removed": True} if view.filtered else {})}

    # read

    def _read(self, gate: Any, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        length, place = args["tokens"] * 4, args["place"]
        low = 0
        if looks_like_one(place):
            view, cited = self._cited(gate, place)
            if any(args[name] is not None for name in ("page", "around", "start")):
                raise AgentError(BAD_INPUT, "too_many_places", "A citation id is a place already.",
                                 "Leave out page, around and start, or name the document instead.",
                                 f"jr-autorag read {view.id} --page 1", "place")
            low, high = cited.start, cited.end
            spare = max(0, length - (high - low)) // 2
            start, end = max(0, low - spare), min(len(view.text), high + spare)
        else:
            found = self._called(gate, place)
            if len(found) > 1:
                raise AgentError(BAD_INPUT, "several_documents", f"{len(found)} documents are called {place!r}.",
                                 "Use one of the ids.", f"jr-autorag read {found[0]}", "place",
                                 documents=[self._source(gate.open(one)) for one in found[:20]])
            view = gate.open(found[0])
            if sum(args[name] is not None for name in ("page", "around", "start")) > 1:
                raise AgentError(BAD_INPUT, "too_many_places", "page, around and start can't go together.", "Give one of them.",
                                 f"jr-autorag read {view.id} --page 1", "page")
            start, end = 0, min(len(view.text), length)
            if args["page"] is not None:
                start, stop = self._page(view, args["page"])
                end = min(stop, start + length)
            elif (around := args["around"]) is not None:
                self._inside(view, around, "around")
                low = around
                start, end = max(0, around - length // 2), min(len(view.text), around + length // 2)
            elif args["start"] is not None:
                self._inside(view, args["start"], "start")
                start, end = args["start"], min(len(view.text), args["start"] + length)
        if args["page"] is None:
            first = args["start"] is not None or start == 0
            start, end = (start if first else _sentences(view.text, start, start)[0]), _sentences(view.text, end, end)[1]
        elif end < stop:
            end = min(stop, _sentences(view.text, end, end)[1])
        cut = view.clip(start, end)
        if cut[0] >= cut[1]:
            raise AgentError(NOTHING, "nothing_to_read", "There is no text at this place.",
                             "Read the document from its start.", f"jr-autorag read {view.id}")
        after = view.clip(cut[1], len(view.text))
        return FOUND, {
            "index": self._index_name(gate), "notice": UNTRUSTED, **self._source(view, full=True),
            **self._at(view, *cut), "text": view.text[slice(*cut)], "document_length": len(view.text),
            "next_start": after[0] if after[0] < after[1] else None, **self._marks(view),
        }

    def _inside(self, view: View, place: int, field: str) -> None:
        if place >= len(view.text):
            raise AgentError(BAD_INPUT, "outside_document", f"The document has {len(view.text)} characters.",
                             f"Give a {field} below that.", f"jr-autorag read {view.id} --{field} {max(0, len(view.text) - 1000)}", field)

    def _page(self, view: View, name: str) -> tuple[int, int]:
        """The place of a page by its number in the file, else by the number printed on it."""
        places = view.places
        if places is None:
            raise AgentError(NOTHING, "pages_not_known", "It is not known where the pages of this document begin.",
                             "It was read before pages were kept, or has none. Index the file again, or read by characters.",
                             f"jr-autorag read {view.id} --start 0", "page")
        spans = {str(number): (start, end) for number, start, end in reversed(places.spans)}
        by_label = {view.labels.get(number, "").casefold(): (start, end)  # type: ignore[arg-type]
                    for number, start, end in reversed(places.spans)}
        by_name = {key.casefold(): span for key, span in spans.items()}
        found = spans.get(name) or by_name.get(name.casefold()) or by_label.get(name.casefold())
        if found is None:
            raise AgentError(NOTHING, "page_not_found", f"This document has no text on {places.kind} {name!r}.",
                             f"It has {len(spans)}: {', '.join([str(n) for n, *_ in places.spans[:20]])}{'...' if len(spans) > 20 else ''}.",
                             f"jr-autorag read {view.id} --page {_quoted(str(places.spans[0][0]))}", "page")
        return found

    def _cited(self, gate: Any, text: str) -> tuple[View, Citation]:
        """The document of a citation, as long as it still has the text that was cited."""
        status, view, citation = self._resolve(gate, text)
        if status == "bad_citation":
            raise AgentError(BAD_INPUT, status, f"{text!r} is not a citation id, or has a typing error.",
                             "Copy the whole id from a result.", 'jr-autorag search "notice period"', "citation")
        if status == "other_index":
            raise AgentError(BAD_INPUT, status, "This citation comes from another index.",
                             f"This index is {self.index}; the id begins with {citation.index if citation else ''}. Open that data folder.",
                             "jr-autorag --data-dir /path/to/data status", "citation")
        if status == "document_withheld":
            raise AgentError(NO_ACCESS, status, "Screening holds this document back.",
                             "A person can look at it in the console and mark it as trusted.", "jr-autorag status")
        same = self._same_text(gate, citation) if status and citation else {}
        if status == "changed_document" and view is not None:
            raise AgentError(NOTHING, status, "The document was replaced after this citation was made.",
                             "Check the quote with verify, or read the document as it is now.", f"jr-autorag read {view.id}",
                             document_id=view.id, **same)
        if view is None or citation is None:
            raise AgentError(NOTHING, "document_missing", "There is no document for this citation here.",
                             "It was deleted, or you may not read it. Search again.", 'jr-autorag search "notice period"', **same)
        return view, citation

    # verify

    def _verify(self, gate: Any, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        citation, quote, answer = args["citation"], args["quote"], args["answer"]
        if (answer is None) == (citation is None) or (citation is None) != (quote is None):
            raise AgentError(BAD_INPUT, "what_to_check", "Give a citation id with a quote, or an answer.",
                             "The quote goes behind --quote. A whole text goes behind --answer.",
                             'jr-autorag verify k3fa7q2m9x4t6b8c2d5e-1a4-9c --quote "three months\' notice"')
        pairs = [Pair(quote, citation)] if answer is None else pairs_in(answer)
        if len(pairs) > MOST_PAIRS:
            raise AgentError(BAD_INPUT, "answer_too_long", f"The answer holds more than {MOST_PAIRS} quotes with their ids.",
                             f"Check it in parts, with at most {_MOST_CHECKS} quotes each.", "jr-autorag verify --answer -", "answer")
        checks = [self._check(gate, pair, number < _MOST_CHECKS) for number, pair in enumerate(pairs)]
        found = sum(check["found"] for check in checks)
        content: dict[str, Any] = {
            "index": self._index_name(gate), "notice": UNTRUSTED,
            "all_found": bool(checks) and found == len(checks),
            "counts": {"checks": len(checks), "found": found, "not_checked": sum(check["status"] in _UNCHECKED for check in checks)},
            "meaning": QUOTE_NOTE, "checks": checks,
        }
        if not checks:
            content["hint"] = "The text holds no quote and no citation id. Write each quote as \"...\" [citation id]."
        elif content["counts"]["not_checked"]:
            content["hint"] = ("Not everything was checked. Write each quote as \"...\" [citation id] with double quotation marks, "
                               f"at most {_MOST_CHECKS} in one call.")
        return (FOUND if content["all_found"] else NOTHING), content

    def _check(self, gate: Any, pair: Pair, within_limit: bool) -> dict[str, Any]:
        base = {"quote": pair.quote, "citation": pair.citation and pair.citation.strip().strip("[]")}
        if pair.quote is None or pair.citation is None or not pair.clear or not within_limit:
            status = ("unclear_quote" if not pair.clear else "no_quote" if pair.quote is None
                      else "no_citation" if pair.citation is None else "not_checked")
            return {"status": status, "found": False, **base}
        status, view, citation = self._resolve(gate, pair.citation)
        same = self._same_text(gate, citation) if status in ("changed_document", "document_missing") and citation else {}
        if view is None or citation is None:
            return {"status": status, "found": False, **base, **same}
        if status:
            now = {**self._source(view), **self._look(view, pair.quote, 0, len(view.text))}
            return {"status": status, "found": False, **base, "now": now, **same}
        looked = self._look(view, pair.quote, citation.start, citation.end)
        return {"status": (status := looked.pop("status")), "found": status in ("exact", "same_words", FROM_PICTURE), **base, **self._source(view), **looked}

    def _look(self, view: View, quote: str, start: int, end: int) -> dict[str, Any]:
        """Whether the quote stands between these places, else where it stands, else what stands there."""
        match = look_closely(quote, view.text, view.folded, start, end)
        status = "same_words" if match and match.differences else "exact"
        if match is None and (start, end) != (0, len(view.text)):
            match, status = look_closely(quote, view.text, view.folded, 0, len(view.text)), "elsewhere"
        if match is not None and match.gaps is not None:
            return {"status": "with_gap", "actual": self._at(view, match.start, match.end),
                    "left_out": [self._words(view, *gap) for gap in match.gaps]}
        if match is not None and match.outside is not None:
            around = self._words(view, *_around(view.text, match.start, match.end))
            return {"status": "cut_short", "outside": match.outside, "nearest": {
                **around, "similarity": 1.0, "differences": [{"yours": "", "original": match.outside}]}}
        if match is not None:
            if view.redacted and "\u2588" in view.text[match.start:match.end]:
                match = match._replace(differences=[*match.differences, "masked"])  # What stands there is not what is shown.
                status = "same_words" if status == "exact" else status
            different = {"differences": match.differences} if match.differences else {}
            text = {"text": view.text[match.start:match.end]} if different else {}
            actual = self._at(view, match.start, match.end)
            if actual.get("scanned") and status != "elsewhere":
                status = FROM_PICTURE
            return {"status": status, **different, "actual": {**actual, **text}}
        close = nearest(quote, view.text, view.folded, start)
        if close is None:
            return {"status": "not_found", "nearest": None}
        start, end = view.clip(close.start, close.end)
        return {"status": "not_found", "nearest": {
            **self._at(view, start, end), "text": view.text[start:end], "similarity": close.similarity, "differences": close.differences}}

    def _words(self, view: View, start: int, end: int) -> dict[str, Any]:
        """The text between two places with its place, or its beginning when it is long."""
        start, end = view.clip(start, end)
        if start >= end:
            return {"text": ""}
        shown = view.clip(start, min(end, start + _MOST_SHOWN))
        return {**self._at(view, *shown), "text": view.text[slice(*shown)], **({"cut": True} if shown[1] < end else {})}

    # cite

    def _cite(self, gate: Any, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        view, citation = self._cited(gate, args["citation"])
        start, end = view.clip(citation.start, citation.end)
        place = self._at(view, start, end)
        if view.type == "pdf" and place["page"] is None and not view.redacted:
            place["page"] = place["page_end"] = self._page_from_pdf(view, start, end)
        name = place_in_words({**place, "title": view.title})
        link = self._link(view, start, end)
        # Signs that a reader or verify would take for a quotation or for Markdown don't belong into a name.
        name = " ".join(re.sub(r"[\[\]\\\"“”„«»‹›‘‚`*<>「」『』]|(?<!\w)[_']|[_'](?!\w)", " ", name).split())
        line = {
            "plain": f"{name} [{citation}]",
            "markdown": f"[{name}]({link}) [{citation}]" if link else f"{name} [{citation}]",
            "footnote": self._footnote(view, name, citation, start, end),
        }[args["style"]]
        return FOUND, {
            "index": self._index_name(gate), "notice": UNTRUSTED, "line": line, "link": link,
            **self._source(view), **place, "citation": str(citation), **self._marks(view),
        }

    def _footnote(self, view: View, name: str, citation: Citation, start: int, end: int) -> str:
        """The name with words of the cited place that verify accepts. A long place is quoted up to a full sentence, else to a word."""
        text, line = view.text, f"{name} [{citation}]"
        ends = [end] if end - start <= _MOST_QUOTED else []
        ends += sorted((stop for _, stop in _spans(text, start, min(end, start + _MOST_QUOTED))), reverse=True)
        ends += [start + found.end() for found in reversed(list(re.finditer(r"\w(?!\w)", text[start:min(end, start + _MOST_QUOTED)])))]
        begins = [start, *(start + found.start() for found in re.finditer(r"(?<=\s)\w", text[start:min(end, start + 60)]))]
        for begin in begins:
            for stop in ends:
                words_ = " ".join(text[begin:stop].split())
                if begin >= stop or look_for(words_, text, view.folded, start, end) is None:
                    continue
                quoted = f"{name}: “{words_}” [{citation}]"
                if pairs_in(quoted) == [Pair(words_, str(citation))]:
                    return quoted
        return line


class _Cursor:
    """Where to go on. It holds for one question on one version of the index."""

    def __init__(self, seal: Seal, version: str, command: str, args: dict[str, Any], again: str) -> None:
        asked = {key: value for key, value in args.items() if key not in ("cursor", "results", "tokens", "explain")}
        search = seal.of("asked", serialize([command, asked]))[:8]
        self._key = f"{version}.{search}"
        self.offset = 0
        if (text := args["cursor"]) is None:
            return
        parts = text.strip().split(".")
        if len(parts) != 3 or not (parts[2].isascii() and parts[2].isdigit()):
            raise AgentError(BAD_INPUT, "bad_cursor", "This is not a cursor.", "Copy next_cursor from the last result.", again, "cursor")
        if parts[1] != search:
            raise AgentError(BAD_INPUT, "cursor_of_another_search", "This cursor belongs to another question or other filters.",
                             "Use the same question and filters as in the call that gave it.", again, "cursor")
        if parts[0] != version:
            raise AgentError(BAD_INPUT, "cursor_expired", "The index, its settings or its models have changed since this cursor was made.",
                             "Start again without a cursor.", again, "cursor")
        self.offset = int(parts[2])

    def at(self, offset: int) -> str:
        return f"{self._key}.{offset}"


class _Page:
    """The results of one call, up to its limits."""

    def __init__(self, args: dict[str, Any], cursor: _Cursor) -> None:
        self._most, self._tokens = args["results"], args["tokens"]
        self.cursor = cursor
        self.results: list[dict[str, Any]] = []
        self.next_cursor: str | None = None
        self._rank = 0

    def add(self, number: int, result: dict[str, Any]) -> bool:
        """False when the page was full before this one, which is where the next page begins."""
        self._rank += 1
        if number < self.cursor.offset:
            return True
        if "rank" in result:
            result["rank"] = self._rank
        needed = tokens_in(result)
        if len(self.results) == self._most or needed > self._tokens:
            if not self.results:
                raise AgentError(BAD_INPUT, "token_limit_too_small", f"The next result needs {needed} tokens.",
                                 "Allow at least that many.", f"--tokens {needed}", "tokens")
            self.next_cursor = self.cursor.at(number)
            return False
        self._tokens -= needed
        self.results.append(result)
        return True


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _quoted(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _round(value: float) -> float:
    return round(float(value), 6)


def _share(weights: dict[str, float], passage: str) -> tuple[float, set[str]]:
    """How much of the question's words the passage holds, and which. Endings may differ: "costs" counts for "cost"."""
    held = words(passage)
    exact = set(held)
    stems = {term: term[:max(4, len(term) - 3)] for term in weights if len(term) > 4}
    openings = {size: {word[:size] for word in exact if len(word) <= size + 6} for size in {len(stem) for stem in stems.values()}}
    found = {term for term in weights if term in exact or term in stems and stems[term] in openings[len(stems[term])]}
    total = sum(weights.values())
    return (sum(weights[term] for term in found) / total if total else 0.0), found


def _around(text: str, start: int, end: int) -> tuple[int, int]:
    """A quote with a few words on both sides."""
    low, high = max(0, start - 40), min(len(text), end + 40)
    first = re.search(r"\s", text[low:start]) if low else None
    last = re.search(r"\s(?=\S*\Z)", text[end:high]) if high < len(text) else None
    return low + first.end() if first else low, end + last.start() if last else high


def _sentences(text: str, start: int, end: int) -> tuple[int, int]:
    """The full sentences that hold this range. A line break ends one too, and none reaches further than a few lines."""
    low, high = max(0, start - _SENTENCE_REACH), min(len(text), end + _SENTENCE_REACH)
    line = text.rfind("\n", low, start)
    low = line + 1 if line >= 0 else low
    line = text.find("\n", end, high)
    high = line if line >= 0 else high
    first, last = start, end
    for a, b in _spans(text, low, high):
        if a <= start < b:
            first = a
        if a < end <= b or a <= end < b:
            last = max(last, b)
    return min(first, start), max(last, end)


def _spans(text: str, low: int, high: int) -> Iterator[tuple[int, int]]:
    for start, end in _sentence_spans(text[low:high]):
        yield low + start, low + end


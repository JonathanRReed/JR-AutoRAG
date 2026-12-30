"""A document as a caller may see it, wherever its text is kept."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from ..core.contextual_enrichment import ContextualEnricher
from ..core.places import Places, place_of
from .fold import Folded

MISSING, WITHHELD = "missing", "withheld"
# Stands for each letter that is not from the document itself. No quote and no search can match it.
_NOT_ORIGINAL = "\0"


class Closed(Exception):
    """This caller doesn't get the document. ``reason`` is all that may be said about it."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class View:
    """A document as a caller may see it. Every place in ``text`` is the same as in the stored text."""

    id: str
    title: str
    path: str
    text: str
    version: str  # SHA-256 of the stored text
    file_sha256: str
    type: str
    date: str
    trust: str
    places: Places | None
    labels: dict[int, str]
    scanned: frozenset[int]
    redacted: bool
    filtered: bool
    hash_headings: bool = field(repr=False, default=True)

    @cached_property
    def folded(self) -> Folded:
        return Folded(self.text)

    @cached_property
    def headings(self) -> tuple[list[int], list[str]]:
        return ContextualEnricher()._index_headings(self.text, hash_headings=self.hash_headings)

    def section(self, start: int, end: int) -> str:
        return " ".join(ContextualEnricher.extract_section_header(start, end, self.headings).split())

    def place(self, start: int, end: int) -> dict[str, Any]:
        """The first and last page with the numbers printed on them, the slides or the sheets, as far as they are known."""
        first, last = place_of(self.places, start), place_of(self.places, end - 1)
        if self.type != "pdf":
            return {self.places.kind: first, f"{self.places.kind}_end": last} if self.places else {}
        found: dict[str, Any] = {"page": first, "page_end": last, "page_label": self.labels.get(first),  # type: ignore[arg-type]
                                 "page_label_end": self.labels.get(last)}  # type: ignore[arg-type]
        if any(name in self.scanned for name, a, b in (self.places.spans if self.places else ()) if a < end and b > start):
            found["scanned"] = True
        return found

    def clip(self, start: int, end: int) -> tuple[int, int]:
        """The first run of the document's own text in this range, without blanks at its ends. Empty when there is none."""
        text = self.text
        while start < end and (text[start].isspace() or text[start] == _NOT_ORIGINAL):
            start += 1
        stop = text.find(_NOT_ORIGINAL, start, end)
        end = stop if stop >= 0 else end
        while end > start and text[end - 1].isspace():
            end -= 1
        return start, end

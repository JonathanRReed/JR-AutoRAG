"""Where the pages, slides or sheets of a file stand in its stored text.

Kept in the document's metadata as ``places``: ``{"kind": "page", "spans": [[1, 0, 812], [2, 813, 1960]]}``, with offsets
in characters and the end not included. Whatever is not certain is left out, so a place is right or missing.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

PLACES_KEY = "places"
PAGE_LABELS_KEY = "page_labels"
# A shorter text may stand anywhere in the file by chance.
_SURE_LETTERS = 12

Span = tuple[int | str, int, int]


class Places(NamedTuple):
    kind: str
    spans: list[Span]


def spans_in_order(text: str, parts: Iterable[tuple[int | str, str]]) -> list[Span]:
    """The place of each part in a text that was made by joining them with line breaks."""
    spans: list[Span] = []
    at = 0
    for name, part in parts:
        if not part.strip():
            continue
        start = text.find(part, at)
        if start < 0 or text[at:start].strip():
            return []  # The text was not made from these parts.
        at = start + len(part)
        spans.append((name, start, at))
    return spans


def spans_of_items(text: str, pages: Iterable[tuple[int, str]]) -> list[Span]:
    """The place of each page in a text that another reader wrote, found by the page's paragraphs.

    Only what lies between two paragraphs of one page counts. The rest, such as a heading written in another way at
    the top of a page, belongs to no page.
    """
    spans: list[Span] = []
    at = 0
    for number, page in pages:
        begin = end = -1
        for item in page.split("\n\n"):
            if len(item) < _SURE_LETTERS or text.count(item) != 1:
                continue
            start = text.index(item)
            if start < at:
                return []  # The reader changed the order, so what lies between is not sure either.
            begin = start if begin < 0 else begin
            at = end = start + len(item)
        if begin >= 0:
            spans.append((number, begin, end))
    return spans


def moved_spans(spans: Iterable[Span], tables: Iterable[tuple[int, int, int]]) -> list[Span]:
    """The same places after ``repeat_table_heads``. ``tables`` holds (start, end, letters added up to its end) for each table that was cut.

    A page that ends inside such a table ends before it here, and the next one begins behind it.
    """
    tables = list(tables)

    def move(offset: int, *, forward: bool) -> int:
        shift = 0
        for start, end, added in tables:
            if offset <= start:
                break
            if offset < end:
                return end + added if forward else start + shift
            shift = added
        return offset + shift

    found = [(name, move(start, forward=True), move(end, forward=False)) for name, start, end in spans]
    return [span for span in found if span[1] < span[2]]


def to_metadata(places: Places | None, labels: Mapping[int, str] | None = None) -> dict[str, str]:
    if places is None or not places.spans:
        return {}
    metadata = {PLACES_KEY: json.dumps({"kind": places.kind, "spans": places.spans}, separators=(",", ":"))}
    if labels:
        metadata[PAGE_LABELS_KEY] = json.dumps({str(number): label for number, label in labels.items()}, separators=(",", ":"))
    return metadata


def from_metadata(metadata: Mapping[str, Any]) -> tuple[Places | None, dict[int, str]]:
    try:
        saved = json.loads(metadata.get(PLACES_KEY) or "null")
        labels = json.loads(metadata.get(PAGE_LABELS_KEY) or "{}")
        if saved is None:
            return None, {}
        spans = [(name, int(start), int(end)) for name, start, end in saved["spans"]]
        return Places(str(saved["kind"]), spans), {int(number): str(label) for number, label in labels.items()}
    except (ValueError, TypeError, KeyError, AttributeError):
        return None, {}


def place_of(places: Places | None, offset: int) -> int | str | None:
    """The page, slide or sheet that holds this character. None when that is not known."""
    for name, start, end in places.spans if places else ():
        if start <= offset < end:
            return name
    return None

"""Read table units at answer time. Keep them outside the text used for quotes and citations."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from itertools import chain
from typing import TYPE_CHECKING

from .document_parser import _is_table_header_pair
from .documents import content_sha256
from .evidence_framing import render_evidence_block

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk
    from .source_screening import SourceScreener

_CURRENCY = (
    r"(?:[$€£¥₹]|\b(?:"
    r"(?:(?:U\.?S\.?|United States|American|Canadian|Australian|New Zealand|Singapore|Hong Kong)\s+)?dollars?"
    r"|euros?|(?:British\s+)?pounds?(?:\s+sterling)?|(?:Swiss\s+)?francs?"
    r"|(?:Japanese\s+)?yen|(?:Chinese\s+)?yuan|(?:Indian\s+)?rupees?"
    r")\b|\b(?:USD|EUR|GBP|CAD|AUD|JPY|CNY|INR|CHF))"
)
_SCALE = r"(?:thousands?|millions?|billions?|trillions?)\b"
_UNIT = re.compile(
    rf"{_CURRENCY}(?:\s*(?:(?:in\s+)?{_SCALE}|(?:bn|[mk])\b))?|\b(?:in\s+)?{_SCALE}(?:\s+of\s+{_CURRENCY})?|%|\bpercent(?:age)?\b",
    re.I,
)
_ROW = re.compile(r"^[^\n]*[|\t][^\n]*", re.M)
_NUMBER = re.compile(r"^[(+\-−$€£¥₹ ]*\d")
_YEAR_LABEL = re.compile(r"\s*\d{4}\s*[(\[]")
_PER = re.compile(r"(?:\b(?:per|each|every)|/)\s*(?:an?\b|one\b|[\d.,]+)?$", re.I)
_DECLARATION = re.compile(r"(?:(?:all|tabular)\s+)?(?:amounts|figures|values|units)(?:\s+are)?(?:\s+in)?\s*:?", re.I)


# How far above a passage the heading of its table is looked for, and how much text one question may read for that.
_REACH = 50_000
_BUDGET = 1_000_000
_MAX_ROW = 10_000


def _starts_table(row: str, rule: str) -> bool:
    """A heading and its rule inside running rows. A row of single dashes only holds missing values."""
    return _is_table_header_pair(row, rule) and all(cell.count("-") >= 3 for cell in _cells(rule))


def _unit(label: str, *, header: bool) -> tuple[str, bool]:
    """Return a complete declaration and whether it applies to the whole table."""
    label = label.strip(" *\r")
    if label.endswith(("...", "…")):
        return "", False
    sentence_end = label.endswith((".", "?", "!"))
    label = label.removesuffix(":").removesuffix(".").strip()
    match = _UNIT.search(label)
    if not match or len(label) > 512 or "@" in label or "_REDACTED]" in label:
        return "", False
    before = label[:match.start()].rstrip()
    if _PER.search(before):
        return "", False  # "Cost per thousand" is a rate
    after = label[match.end():].rstrip()
    if before.endswith(("(", "[")):
        closer = ")" if before.endswith("(") else "]"
        if not after.endswith(closer):
            return "", False
        before, after = before[:-1].rstrip(), after[:-1].rstrip()
        if not header and before and sentence_end:
            return "", False
    elif not header and before and not _DECLARATION.fullmatch(before):
        return "", False

    # Retain every word of an exception. An incomplete or ambiguous tail invalidates the scale.
    if after:
        exception = after.lstrip(" ,")
        if exception.startswith("(") and exception.endswith(")"):
            exception = exception[1:-1].strip()
        if (not re.fullmatch(r"except\s+.+", exception, re.I)
                or re.search(r"(?:[,;:]|\.\.\.|…|\b(?:and|or|for))$", exception, re.I)
                or exception.count("(") != exception.count(")")):
            return "", False
    unit = match.group() + after
    return unit, not before or bool(_DECLARATION.fullmatch(before))


def _cells(row: str) -> list[str]:
    row = row.strip(" \r")
    if "|" in row:
        # Only the outer border is optional. Empty cells still occupy a column.
        return row.removeprefix("|").removesuffix("|").split("|")
    return row.split("\t")


def _header_units(rows: list[str]) -> list[str]:
    notes = []
    for index, row in enumerate(rows):
        if index and _is_table_header_pair(rows[index - 1], row) and (index == 1 or _starts_table(rows[index - 1], row)):
            break
        cells = _cells(row)
        if index and cells[0].strip() and not _unit(cells[0], header=False)[0]:
            break
        if index and any(re.search(r"\d", cell) and not _YEAR_LABEL.match(cell) for cell in cells):
            break
        for col, cell in enumerate(cells, 1):
            if _NUMBER.match(cell) and not _YEAR_LABEL.match(cell):
                continue
            value, general = _unit(cell, header=True)
            if value:
                notes.append(value if col == 1 and general else f"column {col} only: {value}")
    return notes


def _blocks(text: str, start: int, end: int) -> Iterator[tuple[int, int, list[str]]]:
    """Read contiguous rows, keeping only the first few for header detection."""
    lines = iter(_ROW.finditer(text, start, end))
    line = next(lines, None)
    following = next(lines, None)
    while line:
        start = line.start()
        rows = []
        while line:
            if len(rows) < 3:
                rows.append(line.group())
            end = line.end()
            line, following = following, next(lines, None)
            if not line or line.start() != end + 1:
                break
            if following and following.start() == line.end() + 1 and _starts_table(line.group(), following.group()):
                break
        yield start, end, rows


def contains_table(text: str) -> bool:
    """Two aligned rows, or a Markdown header and its rule."""
    if "|" not in text and "\t" not in text:
        return False
    for _, _, rows in _blocks(text, 0, len(text)):
        if len(rows) < 2:
            continue
        if _is_table_header_pair(*rows[:2]):
            return True
        head, data = map(_cells, rows[:2])
        if len(head) < 2 or len(head) != len(data):
            continue
        if all(row.strip().startswith("|") and row.strip().endswith("|") for row in rows[:2]):
            return True
        if any(_NUMBER.match(cell.strip()) for cell in data):
            return True
    return False


def _note(text: str, start: int, rows: list[str], redact: Callable[[str], str]) -> str:
    if len(rows) < 2 or max(map(len, rows)) > _MAX_ROW:
        return ""
    above = text[max(0, start - 1024):start].rstrip().split("\n")[-1]
    caption = ""
    if "|" not in above and "\t" not in above and len(above) <= 512:
        caption, _ = _unit(redact(above), header=False)
    headers = _header_units([redact(row) for row in rows])
    return ", ".join(dict.fromkeys(filter(None, [caption, *headers])))


def table_units(
    text: str, continuations: set[int] | None = None, *, redact: Callable[[str], str] = str,
    around: tuple[int, int] | None = None,
) -> list[tuple[int, int, str]]:
    """Ranges in the original text, with units read only from redacted headings.

    ``around`` keeps to the tables that touch one passage and reads no more than ``_REACH`` above it.
    """
    first, last = around or (0, len(text))
    low = max(0, first - _REACH)
    if low:
        low = text.find("\n", low, first) + 1 or first
    high = last
    for _ in range(3):  # a heading row at the end of the passage needs the rows below it
        line_end = text.find("\n", high, last + _REACH)
        high = line_end + 1 if line_end >= 0 else min(len(text), last + _REACH)
    tables = []
    head: tuple[int, list[str]] | None = None
    note: str | None = None
    for start, end, rows in _blocks(text, low, high):
        if not continuations or start not in continuations:
            # A table that is already running where the reading begins has its heading further up.
            head, note = (None if low and start == low else (start, rows)), None
        if head is None or start >= last or end <= first:
            continue
        if note is None:
            note = _note(text, *head, redact)
        if note:
            tables.append((start, end, note))
    return tables


def table_document(screener: SourceScreener, doc_id: str) -> tuple[str, set[int], str] | None:
    """Read only a screened, current copy, with the caller's masking."""
    doc = screener.stored_document(doc_id)
    assessment = screener.assess(doc_id)
    if not doc or assessment.withheld or assessment.content_sha256 != content_sha256(doc.text):
        return None
    doc = screener.as_read(doc)
    positions = str(doc.metadata.get("table_continuations", ""))
    continuations = {int(s) for s in positions.split(",") if s.isdecimal() and len(s) <= 12}
    return doc.text, continuations, assessment.content_sha256


def add_table_units(
    passages: Iterable[dict], chunks: list[EvidenceChunk], screener: SourceScreener, *, redact: Callable[[str], str] = str,
) -> None:
    """Annotate only the prompt copies of screened passages, including isolated row hits."""
    by_id = {chunk.id: chunk for chunk in chunks}
    documents: dict[str, tuple[str, set[int], str] | None] = {}
    found: dict[tuple[str, int, int], list[tuple[int, int, str]]] = {}
    budget = _BUDGET
    for passage in passages:
        chunk = by_id.get(passage["chunk_id"])
        if not chunk or not chunk.doc_id or chunk.source_document_ids:
            continue
        start, end = chunk.start_char, chunk.end_char
        original = chunk.novelty_text or chunk.snippet
        if start is None or end is None or not ("|" in original or "\t" in original):
            continue
        if chunk.doc_id not in documents:
            documents[chunk.doc_id] = table_document(screener, chunk.doc_id)
        if not (document := documents[chunk.doc_id]):
            continue
        text, continuations, _ = document
        if start < 0 or end > len(text) or text[start:end] != original:
            continue
        # A preview and its longer copy share one reading.
        place = (chunk.doc_id, start, end)
        if place not in found:
            cost = min(start, _REACH) + end - start
            if cost > budget:
                continue
            budget -= cost
            found[place] = table_units(text, continuations, redact=redact, around=(start, end))
        tables = found[place]
        if not tables:
            continue
        body = passage["body"]
        safe = redact(original)
        whole = safe.startswith(body.removesuffix("..."))
        for left, right, note in reversed(tables):
            if start >= right or end <= left:
                continue
            # A longer text may give a new note only to a drawn table.
            if (base := passage.get("base")) is not None and f"context only: {note}]" not in base:
                if not _DRAWN_ROW.match(text, max(left, start)):
                    continue
            # A merged passage may include two different tables. Put each note at its own rows.
            at = max(0, left - start)
            if not whole or safe[:at] != original[:at]:
                # Compression can drop a table. Only a row found nowhere else shows that this one is still here.
                rows = (redact(row) for row in text[max(left, start):min(right, end)].split("\n") if row.strip())
                at = next((body.find(row) for row in rows if safe.count(row) == 1 and body.count(row) == 1), -1)
                if at < 0:
                    continue
            if at >= len(body):
                continue
            body = f"{body[:at]}[Table units, context only: {note}]\n{body[at:]}"
        passage["body"] = body


_NOTE = re.compile(r"\[Table units, context only: [^\n]*\]\n")
# A row with a bar at both ends. Bars alone may be mathematics, such as $|x|=1$.
_DRAWN_ROW = re.compile(r"[ \t]*\|.*\|[ \t]*(?:\n|$)")


def _keeps(shown: str, source: str, excerpt: str) -> bool:
    """Whether ``shown``, the start of ``source``, holds each part of the excerpt wherever the source has it.

    A part may also occur inside another number or word. Counting every place means none of them can be the one lost.
    """
    shown, source = "".join(shown.split()), "".join(source.split())
    parts = ("".join(part.split()) for part in excerpt.removesuffix("...").split(" … "))
    return all(0 < source.count(part) == shown.count(part) for part in parts if part)


def _expand_passages(chosen: list[dict], candidates: dict[int, dict], room: int, render: Callable[[list[dict]], str]) -> None:
    """Keep every excerpt and unit already shown, even when a match is beyond the cut."""
    for index, candidate in candidates.items():
        current = chosen[index]
        if candidate == current:
            continue
        cost = len(render([candidate])) - len(render([current]))
        if cost > room:
            continue
        before, after = current["body"], candidate["body"]
        if not all(note in after for note in _NOTE.findall(before)):
            continue
        if _keeps(_NOTE.sub("", after).removesuffix("..."), candidate["source"], _NOTE.sub("", before)):
            chosen[index] = candidate
            room -= cost


def render_table_passages(
    passages: list[dict], longer: dict[int, dict], chunks: list[EvidenceChunk], screener: SourceScreener | None,
    boundary: str, *, datamark_unverified: bool, redact: Callable[[str], str],
    candidates: dict[int, dict] | None = None, previews_out: list[dict] | None = None,
) -> str:
    """Reserve every preview and its label, then add units and expand tables in rank order."""
    def render(block: list[dict]) -> str:
        return render_evidence_block(block, boundary, datamark_unverified=datamark_unverified)

    def prompt(passage: dict) -> dict:
        return {**passage, "body": redact(passage["body"]), "title": redact(passage.get("title", "")),
                "chunk_id": redact(passage.get("chunk_id", ""))}

    chosen = [prompt(p) for p in passages]
    base = render(chosen)
    room = 12_000 - len(base)
    if room <= 0:
        return base

    if screener is not None:
        previews = [p.copy() for p in passages]

        def texts() -> Iterator[dict]:
            """Longer texts come last. The budget goes to the previews first, and their notes are known by then."""
            yield from chain(previews, longer.values())
            for index, candidate in (candidates or {}).items():
                candidate["base"] = previews[index]["body"] + longer.get(index, previews[index])["body"]
                yield candidate

        add_table_units(texts(), chunks, screener, redact=redact)
        for index, preview in enumerate(previews):
            if preview == passages[index]:
                continue
            preview = prompt(preview)
            cost = len(render([preview])) - len(render([chosen[index]]))
            if cost <= room:
                chosen[index] = preview
                room -= cost

    # Keep the redacted previews with their own unit notes, before either expansion pass.
    if previews_out is not None:
        previews_out.extend(chosen)
    for index, full in longer.items():
        full = prompt(full)
        cost = len(render([full])) - len(render([chosen[index]]))
        if cost > room:
            break
        chosen[index] = full
        room -= cost
    if candidates and room > 0:
        _expand_passages(chosen, {i: prompt(p) for i, p in candidates.items()}, room, render)
    return render(chosen) if chosen != passages else base

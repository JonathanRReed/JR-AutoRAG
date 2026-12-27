"""Read table units at answer time. Keep them outside the text used for quotes and citations."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .document_parser import _is_table_header_pair
from .documents import content_sha256

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk
    from .source_screening import SourceScreener

_CURRENCY = r"(?:[$€£¥₹]|\b(?:USD|EUR|GBP|CAD|AUD|JPY|CNY|INR|CHF|dollars?|euros?|pounds?))"
_SCALE = r"(?:thousands?|millions?|billions?|trillions?)\b"
_UNIT = re.compile(
    rf"(?:{_CURRENCY}\s*(?:(?:in\s+)?{_SCALE}|(?:bn|[mk])\b)?|\b(?:in\s+)?{_SCALE}(?:\s+of\s+{_CURRENCY})?|%|\bpercent(?:age)?\b)"
    r"(?:,?\s+except\s+(?:for\s+)?(?:shares? and )?per[ -]share(?:\s+(?:data|amounts|information))?)?",
    re.I,
)
_ROW = re.compile(r"^[^\n]*[|\t][^\n]*", re.M)
_NUMBER = re.compile(r"^[(+\-−$€£¥₹ ]*\d")


def _caption(line: str) -> str:
    """Require a declaration. A prose amount such as '$7 million' is not a unit."""
    for match in _UNIT.finditer(line):
        before, after = line[:match.start()].rstrip(), line[match.end():].lstrip()
        if before[-1:].isdigit() or (after and after[0] not in ")]*.,:"):
            continue
        if (not before or before.endswith(("(", "[", ":")) or match.group().lower().startswith("in ")
                or re.search(r"\b(?:in|units?|amounts?)$", before, re.I)):
            return match.group().strip()
    return ""


def _header_units(rows: list[str]) -> list[str]:
    notes = []
    for index, row in enumerate(rows):
        if index and _is_table_header_pair(rows[index - 1], row):
            break
        cells = row.strip(" \r|").split("|" if "|" in row else "\t")
        if index and any(re.search(r"\d", cell) and not re.match(r"\s*\d{4}\s*[(\[]", cell) for cell in cells):
            break
        for col, cell in enumerate(cells, 1):
            cell = cell.strip()
            if _NUMBER.match(cell) and not re.match(r"\d{4}\s*[(\[]", cell):
                continue
            unit = _UNIT.search(cell)
            if not unit:
                continue
            value = unit.group().strip()
            if col == 1 and (cell.strip("() ") == value or re.match(r"(?:all )?(?:amounts|figures) ", cell, re.I)):
                notes.append(value)
            else:
                notes.append(f"column {col} only: {value}")
    return notes


def table_units(text: str, continuations: set[int] | None = None) -> list[tuple[int, int, str]]:
    """Ranges of pipe or tab tables and the units declared for each."""
    tables = []
    previous_head = ""
    caption = ""
    notes = []
    parts: list[tuple[int, int]] = []

    def finish_table() -> None:
        note = ", ".join(dict.fromkeys(filter(None, [caption, *notes])))
        if note:
            tables.extend((a, b, note) for a, b in parts)
        parts.clear()

    lines = iter(_ROW.finditer(text))
    line = next(lines, None)
    while line:
        start = line.start()
        rows = []
        count = 0
        while line:
            if count < 3:
                rows.append(line.group())
            count += 1
            end = line.end()
            line = next(lines, None)
            if not line or line.start() != end + 1:
                break
        continued = continuations is not None and start in continuations
        if count < 2 and not continued:
            previous_head = ""
            continue

        above = text[max(0, start - 512):start].rstrip().split("\n")[-1]
        head = rows[0] if count >= 2 and _is_table_header_pair(*rows[:2]) else ""
        # Older uploads did not record split positions. Only follow an identical repeated Markdown head.
        if continuations is None:
            continued = bool(head and head == previous_head and "|" in above)
        if not continued:
            finish_table()
            notes = _header_units(rows)
            caption = _caption(above) if "|" not in above and "\t" not in above else ""
        previous_head = head
        if not caption and not line:
            # Some readers emit the table before its caption.
            for below in text[end:end + 1800].strip().splitlines()[:5]:
                if (declared := _caption(below)) and "in " in declared.lower():
                    caption = declared
                    break
        parts.append((start, end))
    finish_table()
    return tables


def add_table_units(passages: list[dict], chunks: list[EvidenceChunk], screener: SourceScreener) -> None:
    """Annotate only the prompt copies of screened passages, including isolated row hits."""
    by_id = {chunk.id: chunk for chunk in chunks}
    documents: dict[str, tuple[str, list[tuple[int, int, str]]]] = {}
    for passage in passages:
        chunk = by_id.get(passage["chunk_id"])
        if not chunk or not chunk.doc_id or chunk.source_document_ids:
            continue
        start, end = chunk.start_char, chunk.end_char
        original = chunk.novelty_text or chunk.snippet
        if start is None or end is None or not ("|" in original or "\t" in original):
            continue
        if chunk.doc_id not in documents:
            doc = screener.stored_document(chunk.doc_id)
            assessment = screener.assess(chunk.doc_id)
            if not doc or assessment.withheld or assessment.content_sha256 != content_sha256(doc.text):
                continue
            positions = doc.metadata.get("table_continuations")
            if positions is not None:
                continuations = {int(s) for s in str(positions).split(",") if s.isdecimal() and len(s) <= 12}
            elif doc.metadata.get("content_hash") == assessment.content_sha256:
                continuations = set()  # The stored text is identical to the input.
            else:
                continuations = None
            documents[chunk.doc_id] = (doc.text, table_units(doc.text, continuations))
        text, tables = documents[chunk.doc_id]
        if start < 0 or end > len(text) or text[start:end] != original:
            continue
        body = passage["body"]
        for left, right, note in reversed(tables):
            if start >= right or end <= left:
                continue
            # A merged passage may include two different tables. Put each note at its own rows.
            at = max(0, left - start)
            if at and not body.startswith(original[:at]):
                anchor = text[left:min(right, end)].split("\n")[0]
                at = body.find(anchor)
                if at < 0 or body.count(anchor) != 1:
                    continue
            if at >= len(body):
                continue
            body = f"{body[:at]}[Table units, context only: {note}]\n{body[at:]}"
        passage["body"] = body

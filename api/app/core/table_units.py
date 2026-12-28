"""Read table units at answer time. Keep them outside the text used for quotes and citations."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable, Iterator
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
_HAS_SCALE = re.compile(rf"{_SCALE}|(?<![a-z])(?:bn|[mk])\b", re.I)
_HAS_CURRENCY = re.compile(_CURRENCY, re.I)
_COLUMN = re.compile(r"\b(?:cols?|columns?|only)\b", re.I)
# A numbered caption can introduce a picture, with no rows to mark the new table.
_CAPTION = re.compile(
    r"""[>#"‘“'«「]|(?:table|exhibit|figure)\b|"""
    r"(?!column\b)[^\W\d_]+(?:[\s.:#№-]*\d|\s+(?:[a-z]|[ivxlc]+)\b)", re.I,
)
_SECTION = re.compile(r"\d+(?:\.\d+)*[.):]\s+(.+)")
_ROW = re.compile(r"^[^\n]*[|\t][^\n]*", re.M)
_NUMBER = re.compile(r"^[(+\-−$€£¥₹ ]*\d")
_YEAR_LABEL = re.compile(r"\s*\d{4}\s*[(\[]")
_AMOUNTS_IN = re.compile(r"([(\[])\s*(?:all\s+)?(?:amounts|figures|values)(?:\s+are)?(?:\s+in)?$", re.I)
_PER = re.compile(r"(?:\b(?:per|each|every)|/)\s*(?:an?\b|one\b|[\d.,]+)?$", re.I)
_DECLARATION = re.compile(r"(?:(?:all|tabular)\s+)?(?:amounts|figures|values|units)(?:\s+are)?(?:\s+in)?\s*:?", re.I)


# How far above and below a passage the unit of its table is looked for, and how much text one question may read for that.
_REACH = 50_000
_BUDGET = 1_000_000
_MAX_ROW = 10_000
_EVIDENCE_LIMIT = 12_000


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
    before = _AMOUNTS_IN.sub(r"\1", before)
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


def _cells(row: str, width: int = 1) -> list[str]:
    if "|" not in row:
        return row.split("\t")
    # Remove borders only when there are more cells than the table has columns.
    cells = row.strip(" \r").split("|")
    if not cells[-1] and len(cells) > width:
        cells.pop()
    if not cells[0] and len(cells) > width:
        cells.pop(0)
    return cells


def _spans_columns(cells: list[str]) -> bool:
    """A lone label between blank cells may be centred across several columns."""
    return not cells[0].strip() and not cells[-1].strip() and sum(bool(c.strip()) for c in cells) == 1


def _header_units(rows: list[str], first: list[str]) -> list[str]:
    notes = []
    for index, row in enumerate(rows):
        if index and _is_table_header_pair(rows[index - 1], row) and (index == 1 or _starts_table(rows[index - 1], row)):
            break
        cells = _cells(row, len(first)) if index else first
        if index and cells[0].strip() and not _unit(cells[0], header=False)[0]:
            break
        if index and any(re.search(r"\d", cell) and not _YEAR_LABEL.match(cell) for cell in cells):
            break
        if _spans_columns(cells):
            continue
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


def _caption_unit(line: str, headings: list[str] | None) -> str:
    """A unit outside the grid must not lose a restriction to one column."""
    unit, general = _unit(line, header=False)
    if not unit or general:
        return unit
    if headings is None:
        return ""
    subject = re.split(r"[([]", line, maxsplit=1)[0].strip(" *:").casefold()
    if match := re.fullmatch(r"column\s+(\d+)(?:\s+only)?", subject):
        column = int(match[1])
        return f"column {column} only: {unit}" if 1 <= column <= len(headings) else ""
    if subject and subject in headings:
        return f"column {headings.index(subject) + 1} only: {unit}" if headings.count(subject) == 1 else ""
    if _COLUMN.search(line):
        return ""
    return unit


def _unit_below(text: str, start: int, end: int, headings: list[str] | None, *, last: bool, redact: Callable[[str], str]) -> str:
    """A unit declared under a table. Right before another table it may belong to that one, so nothing is taken."""
    if not last and end <= start + 1024:
        return ""
    lines = text[start:min(end, start + 1024)].split("\n")
    if start + 1024 < end:
        lines = lines[:-1]  # cut in the middle
    units = set()
    lines = [line.strip() for line in lines if line.strip()]
    for index, line in enumerate(lines):
        label = line.lstrip("*_")
        if _CAPTION.match(label):
            break
        if section := _SECTION.match(label):
            # A numbered list item may introduce its own explicit declaration.
            following = lines[index + 1].casefold() if index + 1 < len(lines) else ""
            if following.startswith(section[1].casefold() + " ") and following.endswith(":"):
                if unit := _caption_unit(redact(lines[index + 1]), headings):
                    units.add(unit)
            break
        if len(line) <= 512 and (unit := _caption_unit(redact(line), headings)):
            units.add(unit)
        elif _COLUMN.match(line):
            break
    return units.pop() if len(units) == 1 else ""


def _note(text: str, start: int, rows: list[str], redact: Callable[[str], str]) -> tuple[str, list[str] | None]:
    rows = [redact(row) for row in rows]
    pipes = rows[0].count("|")
    if pipes and all(row.count("|") == pipes for row in rows):
        left = all(row.lstrip().startswith("|") for row in rows)
        right = all(row.rstrip().endswith("|") for row in rows)
        width = max(1, pipes + 1 - left - right)
    else:
        width = max(len(_cells(row)) for row in rows)
    first = _cells(rows[0], width)
    headings = None
    headers = []
    if len(first) == width:
        headings = [_UNIT.sub("", cell).strip(" *:()[]").casefold() for cell in first]
        headers = _header_units(rows, first)
    above = text[max(0, start - 1024):start].rstrip().split("\n")[-1]
    caption = ""
    if "|" not in above and "\t" not in above and len(above) <= 512:
        caption = _caption_unit(redact(above), headings)
    return ", ".join(dict.fromkeys(filter(None, [caption, *headers]))), headings


def table_units(
    text: str, continuations: set[int] | None = None, *, redact: Callable[[str], str] = str,
    around: tuple[int, int] | None = None,
) -> list[tuple[int, int, str]]:
    """Ranges in the original text, with units read only from redacted headings.

    ``around`` keeps to the tables that touch one passage and reads no more than ``_REACH`` above and below it.
    """
    first, last = around or (0, len(text))
    low = max(0, first - _REACH)
    if low:
        low = text.find("\n", low, first) + 1 or first
    high = min(len(text), last + _REACH)
    tables = []
    head: tuple[int, list[str]] | None = None
    note: str | None = None
    blocks = list(_blocks(text, low, high))
    for index, (start, end, rows) in enumerate(blocks):
        if not continuations or start not in continuations:
            # A table that is already running where the reading begins has its heading further up.
            head, note = (None if low and start == low else (start, rows)), None
        if head is None or start >= last or end <= first:
            continue
        if note is None:
            note = ""
            if len(head[1]) > 1 and max(map(len, head[1])) <= _MAX_ROW:
                note, headings = _note(text, *head, redact)
                if not _HAS_SCALE.search(note):
                    # Later parts of the same long table stand between it and the text below.
                    after = index + 1
                    while after < len(blocks) and continuations and blocks[after][0] in continuations:
                        after += 1
                    final = after == len(blocks)
                    below = _unit_below(text, blocks[after - 1][1], high if final else blocks[after][0], headings,
                                        last=final and high == len(text), redact=redact)
                    currency = _HAS_CURRENCY.search(note)
                    other = _HAS_CURRENCY.search(below)
                    conflict = currency and other and currency[0].casefold() != other[0].casefold()
                    if not note or (_HAS_SCALE.search(below) and not conflict):
                        note = ", ".join(filter(None, [below, note]))
        if note:
            tables.append((start, end, note))
    return tables


def add_table_units(
    passages: list[dict], chunks: list[EvidenceChunk], screener: SourceScreener, *, redact: Callable[[str], str] = str,
) -> None:
    """Annotate only the prompt copies of screened passages, including isolated row hits."""
    by_id = {chunk.id: chunk for chunk in chunks}
    documents: dict[str, tuple[str, set[int]]] = {}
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
            doc = screener.stored_document(chunk.doc_id)
            assessment = screener.assess(chunk.doc_id)
            if not doc or assessment.withheld or assessment.content_sha256 != content_sha256(doc.text):
                continue
            positions = str(doc.metadata.get("table_continuations", ""))
            continuations = {int(s) for s in positions.split(",") if s.isdecimal() and len(s) <= 12}
            documents[chunk.doc_id] = (doc.text, continuations)
        text, continuations = documents[chunk.doc_id]
        if start < 0 or end > len(text) or text[start:end] != original:
            continue
        # A preview and its longer copy share one reading.
        place = (chunk.doc_id, start, end)
        if place not in found:
            cost = min(start, _REACH) + min(len(text), end + _REACH) - start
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


def _fit_previews(passages: list[dict], render: Callable[[list[dict]], str]) -> str:
    """Shorten labels before evidence. Give every long preview the same allowance."""
    def capped(block: list[dict], field: str, limit: int) -> list[dict]:
        def shorten(text: str) -> str:
            return text if len(text) <= limit else text[:limit] + "…"

        return [{**p, field: shorten(p.get(field, ""))} for p in block]

    def largest(stop: int, candidate: Callable[[int], list[dict]]) -> int:
        # Escaping and datamarking change the cost. Measure the framed text.
        return bisect_right(range(stop + 1), _EVIDENCE_LIMIT, key=lambda n: len(render(candidate(n)))) - 1

    block = passages
    for field in ("chunk_id", "title"):
        shortest = capped(block, field, 0)
        if len(render(shortest)) <= _EVIDENCE_LIMIT:
            limit = largest(_EVIDENCE_LIMIT, lambda n: capped(block, field, n))
            return render(capped(block, field, limit))
        block = shortest

    # Keep short identifiers if the previews need trimming either way.
    compact = [{**short, "chunk_id": p["chunk_id"]} if 0 < len(p.get("chunk_id", "")) <= 8 else short
               for short, p in zip(block, passages, strict=True)]
    if len(render(capped(compact, "body", 1))) <= _EVIDENCE_LIMIT:
        block = compact
    else:
        minimum = capped(block, "body", 1)
        count = largest(len(block), lambda n: minimum[:n])
        del passages[count:]
        block = block[:count]
    limit = largest(_EVIDENCE_LIMIT, lambda n: capped(block, "body", n))
    return render(capped(block, "body", limit))


def render_table_passages(
    passages: list[dict], longer: dict[int, dict], chunks: list[EvidenceChunk], screener: SourceScreener | None,
    boundary: str, *, datamark_unverified: bool, redact: Callable[[str], str],
) -> str:
    """Reserve previews and labels, then add units and expand passages in rank order.

    If even the shortest labels and previews cannot fit, remove the unshown
    tail from passages so the caller can keep citations in sync.
    """
    def render(block: list[dict]) -> str:
        return render_evidence_block(block, boundary, datamark_unverified=datamark_unverified)

    def prompt(passage: dict) -> dict:
        return {**passage, "body": redact(passage["body"]), "title": redact(passage.get("title", "")),
                "chunk_id": redact(passage.get("chunk_id", ""))}

    chosen = [prompt(p) for p in passages]
    base = render(chosen)
    room = _EVIDENCE_LIMIT - len(base)
    if room < 0:
        result = _fit_previews(chosen, render)
        del passages[len(chosen):]
        return result
    if room == 0:
        return base

    if screener is not None:
        previews = [p.copy() for p in passages]
        add_table_units([*previews, *longer.values()], chunks, screener, redact=redact)
        for index, preview in enumerate(previews):
            if preview == passages[index]:
                continue
            preview = prompt(preview)
            cost = len(render([preview])) - len(render([chosen[index]]))
            if cost <= room:
                chosen[index] = preview
                room -= cost

    for index, full in longer.items():
        full = prompt(full)
        cost = len(render([full])) - len(render([chosen[index]]))
        if cost > room:
            continue
        chosen[index] = full
        room -= cost
    return render(chosen) if chosen != passages else base

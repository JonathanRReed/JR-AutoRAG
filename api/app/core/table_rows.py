"""Read table headings and repeat them beside selected rows in the answer prompt."""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .evidence_framing import datamark_text, escape_evidence_text, undatamark_text
from .ollama_context import estimate, sources
from .source_screening import screen_submitted_text
from .table_units import _BUDGET, _NUMBER, _REACH, _cells, _starts_table, table_document
from .words import words

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk
    from .source_screening import SourceScreener


_YEAR = re.compile(r"(?:19|20)\d\d(?:\s?[-–/]\s?\d{2,4})?\W?")


@dataclass
class Heading:
    start: int
    end: int
    columns: int
    separator: str
    lines: list[list[str]]
    title: str


@dataclass
class Row:
    start: int
    end: int
    cells: list[str]
    heading: Heading
    section: str


@dataclass
class TableRows:
    text: str
    end: int
    labels: dict[int, tuple[int, str]] = field(default_factory=dict)
    selected: dict[int, Row] = field(default_factory=dict)


def _columns(line: str, comma: bool) -> list[str]:
    if comma:
        try:
            return [cell.strip() for cell in next(csv.reader([line], strict=True))]
        except (csv.Error, StopIteration):
            return []
    # Office exports separate cells with " | ". A leading empty cell is not a Markdown border.
    if line.startswith(" | ") and not line.endswith("|"):
        return [cell.strip() for cell in line.split("|")]
    return [cell.strip() for cell in _cells(line)]


def _prose(cell: str) -> bool:
    return len(cell) > 128 or ("." in cell and len(cell.split()) > 12)


def _years(cells: list[str]) -> bool:
    """Columns can be named by years in order. Then the heading looks like a row of figures."""
    names = [cell for cell in cells[1:] if cell]
    found = [int(cell[:4]) for cell in names if _YEAR.fullmatch(cell)]
    return (len(found) == len(names) > 1 and not cells[0][:1].isdigit()
            and found in (sorted(set(found)), sorted(set(found), reverse=True)))


def _groups_columns(cells: list[str]) -> bool:
    return any(not cell or cell == cells[i - 1] for i, cell in enumerate(cells[1:], 1))


def read_rows(table: TableRows, continuations: set[int], start: int = 0, *, comma: bool = False) -> Iterator[Row]:
    """Keep a heading until a new heading or a break. Confirm repeated sections as we go."""
    text, end = table.text, table.end
    head = None
    titles: list[tuple[int, str]] = []
    previous: list[tuple[int, str]] = []
    rows: list[tuple[int, str]] = []
    section = prior = ""
    skip = 0
    figures = False
    if start and text[start - 1] != "\n":
        start = text.find("\n", start, end) + 1 or end
    for match in re.compile(r"^.*$", re.M).finditer(text, start, end):
        at, line = match.start(), match.group()
        if at < skip or (not line and match.end() + 1 in continuations):
            continue
        if at in continuations:
            rule_end = text.find("\n", match.end() + 1, end)
            if rule_end >= 0 and _starts_table(line, text[match.end() + 1:rule_end]):
                skip = rule_end + 1
                continue
        cells = _columns(line, comma) if len(line) <= 1600 else []
        separator = "," if comma else "|" if "|" in line else "\t"
        if head and len(cells) > 1 and separator != head.separator:
            head = None
            titles = []
        if cells and all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue
        filled = set(filter(None, cells))
        label = next(iter(filled)) if len(filled) == 1 else ""
        # A merged heading repeats its words or its year. Other equal numbers are a row of figures.
        if cells.count(label) > 1 and re.fullmatch(r"\W*\d[\d.,\s]*\W*", label) and not _YEAR.fullmatch(label):
            label = ""
        if (head and label and not _prose(label) and re.fullmatch(r"[\w ()/.,&'%-]+:?", label)
                and any(ch.isalnum() for ch in label)):
            if rows:
                previous, prior, rows = rows, section, []
            section = label
            titles = [(at, line)]
            continue
        if len(cells) < 2 or len(cells) > 128 or not filled or (label and not cells[0] and cells.count(label) == 1):
            head = None
            section, prior, previous, rows = "", "", [], []
            if label and len(line) <= 256 and not line.endswith((".", "!", "?")):
                titles = [*titles[-1:], (at, line)]
            else:
                titles = []
            continue
        key = cells[0]
        # Once the headings are complete even an entirely textual row is data.
        heading = not key or not any(_NUMBER.match(c) for c in cells[1:])
        another = head and not rows and not section and _groups_columns(head.lines[-1])
        years = _years(cells)
        names = heading or years
        # Adjacent tables can restart the stub column, sometimes below a new group heading.
        restart = False
        if head and names and (rows or section):
            stub = head.lines[-1][0]
            restart = key == stub or (bool(section) and len(cells) != len(head.lines[-1]))
            if not restart and _groups_columns(cells):
                following = match.end() + 1
                stop = text.find("\n", following, min(end, following + 1601))
                if stop >= 0:
                    below = _columns(text[following:stop], comma)
                    restart = bool(below and below[0] == stub)
            if not restart and figures and section and not rows and (years or all(sum(map(str.isalpha, c)) > 2 for c in cells[1:] if c)):
                restart = not key
                if key:
                    # The heading of a next table, or a row with words among figures. A wrong heading is worse than none.
                    head = None
                    titles = []
                    continue
        if not head or names and (another or restart):
            if (not names or "█" in line or "_REDACTED]" in line or any(map(_prose, cells))
                    or (key and not years and not any(ch.isalpha() for c in cells[1:] for ch in c))):
                head = None
                titles = []
                continue
            if another:
                if match.end() - head.start > 1600:
                    head = None
                else:
                    head.lines.append(cells)
                    head.end = match.end()
            else:
                if len(titles) == 2 and not (titles[0][1].endswith((":", ",")) or titles[1][1][:1].islower()
                                             or titles[1][1].startswith(("(", " | "))):
                    titles = titles[-1:]
                title = " ".join(" ".join(line for _, line in titles).split()).rstrip(":")
                head = Heading(titles[0][0] if titles else at, match.end(), at, separator, [cells], title if len(title) <= 200 else "")
            section, prior, previous, rows = "", "", [], []
            titles = []
            figures = False
            continue
        titles = []
        if not key or _prose(key) or (heading and len(cells) != len(head.lines[-1])):
            continue
        figures = figures or not heading
        yield Row(at, match.end(), cells, head, section)
        rows.append((at, key))
        i = len(rows) - 1
        if (not section or not prior or prior == section or i >= len(previous)
                or previous[i][1] != key or len(cells) != len(head.lines[-1])):
            previous = []
        elif i >= 1 and rows[0][1] != key:
            # A shared first row alone could be a coincidence.
            table.labels[previous[0][0]] = table.labels[previous[i][0]] = (head.start, prior)
            table.labels[rows[0][0]] = table.labels[at] = (head.start, section)


def row_labels(text: str, continuations: set[int], start: int = 0, end: int | None = None) -> dict[int, tuple[int, str]]:
    """Map a row start to its table start and confirmed section."""
    end = len(text) if end is None else end
    if end < len(text) and text[end] != "\n":
        end = max(start, text.rfind("\n", start, end))
    table = TableRows(text, end)
    for _ in read_rows(table, continuations, start):
        pass
    return table.labels


def _column_note(row: Row) -> str:
    """Never guess a column offset or carry a heading sideways into a blank."""
    if any(len(line) != len(row.cells) for line in row.heading.lines):
        return ""
    parts = []
    for column, cell in enumerate(row.cells[1:], 1):
        if not cell:
            continue
        names = dict.fromkeys(line[column] for line in row.heading.lines if line[column])
        if not names and _NUMBER.match(cell):
            return ""
        parts.append(" ".join([*names, cell]))
    key = ", ".join(filter(None, (row.section, row.cells[0])))
    if row.heading.title:
        key = f"{row.heading.title}: {key}"
    return f"[Table row, context only: {key}: {'; '.join(parts)}]"


def _beside_rows(body: str, original: str, start: int, labels: dict[int, tuple[int, str]], boundary: str,
                 marked: bool, redact: Callable[[str], str], terms: set[str], complete_end: bool,
                 selected: dict[int, Row], added: set[int]) -> str:
    """Only a complete row at a known position may take a label."""
    def shown(value: str) -> str:
        value = escape_evidence_text(value, boundary)
        return datamark_text(value) if marked else value

    safe = shown(redact(original)).split("\n")
    lines = body.split("\n")
    indices = [i for i, line in enumerate(lines) if not line.startswith(("[Table units, context only:", "[Table^units,^context^only:"))]
    rows = original.split("\n")
    clipped = body.endswith("...")
    if indices and clipped:
        indices.pop()
    if len(rows) != len(safe) or not indices:
        return body
    # A preview can omit the start. If the same excerpt occurs twice, leave it alone.
    excerpt = "\n" + "\n".join(lines[i] for i in indices) + "\n"
    source = "\n" + "\n".join(safe) + "\n"
    pos = source.find(excerpt)
    if pos < 0 or pos != source.rfind(excerpt):
        return body
    first = source.count("\n", 0, pos)
    at = start + sum(len(row) + 1 for row in rows[:first])
    visible_end = at + sum(len(row) + 1 for row in rows[first:first + len(indices)])
    last = None
    extra = 0
    for index in range(first, len(rows)):
        row = rows[index]
        if not complete_end and index == len(rows) - 1:
            break
        head, label = labels.get(at, (0, ""))
        hit = selected.get(at)
        at += len(row) + 1
        visible = index - first < len(indices)
        if not visible and not clipped:
            break
        if label:
            named = terms.issuperset(words(_cells(row)[0]))
            if visible and (label != last or named):
                i = indices[index - first]
                lines[i] = shown(label + ", ") + lines[i]
            elif not selected and not visible and named and head < visible_end:
                # Without a separate row hit, a clipped citation may be the only source for this row.
                name = words(label)
                numbers = [word for word in name if word.isdecimal()]
                if terms.issuperset(numbers or name):
                    addition = shown(label + ", ") + safe[index]
                    extra += len(addition) + 1
                    if extra > 400:
                        break
                    lines.append(addition)
        if visible and hit and hit.end == at - 1 and hit.start not in added and (note := _column_note(hit)):
            lines[indices[index - first]] += "\n" + shown(note)
            added.add(hit.start)
        last = label
    return "\n".join(lines)


def label_table_rows(
    block: str, boundary: str, chunks: dict[int, EvidenceChunk], screener: SourceScreener,
    room: int | None, *, query: str, datamark_unverified: bool, redact: Callable[[str], str],
    tables: dict[str, TableRows] | None = None,
) -> str:
    """Work after window fitting so labels never replace evidence or change the cited spans."""
    if not block:
        return block
    terms = set(words(query))
    documents = {}
    found = {}
    used: dict[str, set[int]] = {}
    budget = _BUDGET
    pieces = []
    cursor = 0
    spare = room - estimate(block) if room is not None else None
    for match in sources(block, boundary):
        chunk = chunks.get(int(match[1]))
        body = match[2]
        if not chunk or not chunk.doc_id or chunk.source_document_ids:
            continue
        table = tables.get(chunk.doc_id) if tables else None
        if not table and "|" not in body and "\t" not in body:
            continue
        start, end = chunk.start_char, chunk.end_char
        if start is None or end is None or start < 0 or end <= start:
            continue
        if chunk.doc_id not in documents:
            documents[chunk.doc_id] = table_document(screener, chunk.doc_id)
        document = documents[chunk.doc_id]
        if not document:
            continue
        text, continuations, digest = document
        original = chunk.novelty_text or chunk.snippet
        if (chunk.source_digest and chunk.source_digest != digest) or end > len(text) or text[start:end] != original:
            continue
        selected = {}
        if table and end <= table.end and text == table.text:
            labels, selected = table.labels, table.selected
        else:
            low, high = max(0, start - _REACH), min(len(text), end + _REACH)
            place = (chunk.doc_id, low, high)
            if place not in found:
                if high - low > budget:
                    continue
                budget -= high - low
                found[place] = row_labels(text, continuations, low, high)
            labels = found[place]
        if not labels and not selected:
            continue
        added = used.get(chunk.doc_id, set()).copy()
        marked = datamark_unverified and chunk.trust_level != "verified"
        changed = _beside_rows(body, original, start, labels, boundary, marked, redact, terms,
                               end == len(text) or text[end] == "\n", selected, added)
        if changed == body:
            continue
        plain = undatamark_text(changed) if marked else changed
        if redact(plain) != plain or screen_submitted_text(plain, chunk.title, markdown_upload=False).held:
            continue
        if spare is not None:
            cost = estimate(changed) - estimate(body) + 1
            if cost > spare:
                continue
            spare -= cost
        used[chunk.doc_id] = added
        pieces.extend((block[cursor:match.start(2)], changed))
        cursor = match.end(2)
    return "".join([*pieces, block[cursor:]])

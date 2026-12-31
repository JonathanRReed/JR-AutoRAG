"""Rank rows of the candidate documents, keeping the source coordinates of each span."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import islice

from .documents import Document
from .gatherer import EvidenceChunk
from .table_rows import Row, TableRows, read_rows
from .table_units import _BUDGET, _NUMBER, _unit, table_document
from .words import words

_STOP = {"the", "in", "on", "is", "of", "and", "how", "what", "which", "was", "for", "a", "to", "at", "by"}
_ROWS = 6
_NUMERIC = re.compile(r"(?<!\w)[+−-]?\d+(?:[.,]\d+)*(?!\w)")


def _count(text: str) -> Counter[str]:
    # Keep a decimal intact. A partial match on either side of the point is misleading.
    return Counter(t for t in (*words(_NUMERIC.sub(" ", text)), *_NUMERIC.findall(text)) if t not in _STOP)


def _terms(text: str) -> set[str]:
    return set(_count(text))


@dataclass
class _Match:
    doc: Document
    digest: str
    row: Row
    name: set[str]
    columns: set[str]
    section: set[str]
    title: set[str]
    attributes: set[str]
    names: list[set[str]]


def _best(matches: list[_Match], counts: Counter, total: int, question: Counter[str]) -> list[_Match]:
    """Prefer a specific row and column to the same words in a title or section."""
    terms = set(question)
    weights = {t: 1 + math.log((total + 1) / (count + 1)) for t, count in counts.items()}

    def score(m: _Match) -> tuple[float, bool, int, int]:
        direct = (m.name & terms) | m.columns
        matched = direct | m.title | m.attributes | m.section
        value = math.fsum(weights[t] for t in matched) + math.fsum(weights[t] for t in direct)
        # A section identifies a group of rows. Count its words even if they also occur in the title.
        value += math.fsum(weights[t] for t in m.section - direct)
        return value, bool(m.name & terms), len(m.title), m.row.heading.start - m.row.heading.columns

    def named(m: _Match) -> frozenset[str]:
        """The words of the names that the question gives in full."""
        return frozenset().union(*(n for n in m.names if n <= terms))

    def in_section(m: _Match) -> bool:
        """The question can name several sections, as in "May 2024 and 2025". A number is enough for "Year 2025"."""
        group = _terms(m.row.section)
        group = {t for t in group if _NUMERIC.fullmatch(t)} or group
        return bool(group) and group <= terms

    if not matches:
        return []
    matches.sort(key=score, reverse=True)
    first = matches[0]
    best = score(first)
    tied = [m for m in matches[:_ROWS + 1] if score(m)[0] == best[0]]
    # Many equal rows are a guess, unless the question names each of them.
    if len(tied) > 3 and (len(tied) > _ROWS or len({(named(m), m.row.section) for m in tied}) < len(tied)
                          or not all(named(m) and (in_section(m) or not m.row.section) for m in tied)):
        return []
    # A common numeric key needs something that identifies its table or section.
    if not first.section and first.row.cells[0].isdecimal():
        others = [m for m in matches[1:] if m.name == first.name and m.row.heading is not first.row.heading]
        if len(others) >= 3 and not first.title.difference(*(m.title for m in others)):
            return []
    chosen = [first]
    used = Counter((first.name & terms) | first.attributes | first.section | first.columns)

    def asked(m: _Match) -> bool:
        """Whether the question names this row too, or the same row in another section."""
        name = named(m)
        # Both rows must take their name from the first column, or both from a later one.
        if not name or bool(m.name & terms) != bool(first.name & terms):
            return False
        sections = [c.row.section for c in chosen if named(c) == name]
        if sections:
            return in_section(m) and m.row.section not in sections
        # "New York and York" says York twice, so it names both.
        new = any(not used[t] for t in name) or all(question[t] > used[t] for t in name)
        return new and (in_section(m) or m.section == first.section)

    for here in (True, False):
        for m in matches[1:]:
            if len(chosen) == _ROWS:
                break
            if here != (m.row.heading is first.row.heading):
                continue
            # Another table only adds a row that this one doesn't have.
            other = here or m.columns == first.columns and first.title <= m.title and named(m) not in map(named, chosen)
            if here and score(m) == best or other and asked(m):
                if named(m) not in map(named, chosen):
                    used.update(named(m))
                chosen.append(m)

    # Sales and revenue tables can hold the same row and column. Unless the question names a word in the
    # title of the first one only, the model has to see them all to choose.
    def place(m: _Match) -> tuple:
        return m.row.cells[0], m.row.section, m.columns

    tables = [first.row.heading]
    for m in matches:
        if len(tables) < 3 and first.title <= m.title and place(m) == place(first) and all(m.row.heading is not h for h in tables):
            tables.append(m.row.heading)
    twins = [m for h in tables[1:] for one in chosen for m in matches if m.row.heading is h and place(m) == place(one)]
    return [*chosen, *twins[:3]]


def table_evidence(query, chunks, store, screener, scope, tables=None):
    if store is None or not chunks:
        return []
    question = _count(query)
    terms = set(question)
    if len(terms) < 2:
        return []
    numbers = {t for t in terms if _NUMERIC.fullmatch(t)}
    if tables is None:
        tables = {}
    matches = []
    counts = Counter()
    total = 0
    ids = dict.fromkeys(c.doc_id for c in chunks if c.doc_id and not c.source_document_ids
                        and (not scope or c.doc_id in scope))
    for doc_id in ids:
        if len(tables) == 5:
            break
        doc = store.get(doc_id)
        if not doc:
            continue
        comma = doc.title.lower().endswith(".csv")
        text = doc.text
        limit = min(len(text), _BUDGET // 5)
        if limit < len(text):
            limit = max(0, text.rfind("\n", 0, limit))
        if not comma and "|" not in text[:limit] and "\t" not in text[:limit]:
            continue
        current = table_document(screener, doc_id)
        if not current or text != current[0]:
            continue
        tables[doc_id] = table = TableRows(text, limit)
        head = None
        for row in islice(read_rows(table, current[1], comma=comma), 10_000):
            if head is not row.heading:
                head = row.heading
                title = _terms(text[head.start:head.columns]) & terms
                columns = _terms(text[head.columns:head.end]) & terms
            key = _terms(row.cells[0])
            section = _terms(row.section)
            name = key.copy()
            names = [key]
            # A short code can precede a place name. Numbers in value columns never supply a missing key.
            for cell in row.cells[1:]:
                if len(cell) > 64 or (_NUMBER.match(cell) and not any(c.isalpha() for c in cell)):
                    break
                names.append(_terms(cell))
                name.update(names[-1])
            overlap = ((name | section) & terms) | columns | title
            total += 1
            counts.update(overlap)
            if not name & terms or len(overlap) < 2:
                continue
            if numbers and not numbers & overlap:
                continue
            # A date can be the answer when the question names a different cell in the row.
            identifiers = section | key if key & terms else section
            if numbers and any(_NUMERIC.fullmatch(t) and t not in numbers for t in identifiers):
                continue
            matches.append(_Match(doc, current[2], row, key, columns, section & terms, title, name & terms,
                                  names[:1] if key & terms else names[1:]))

    results = []
    for match in _best(matches, counts, total, question):
        doc, row = match.doc, match.row
        tables[doc.id].selected[row.start] = row
        head = row.heading
        # A standalone unit declaration already travels with the table. Leaving a second
        # copy in front lets a tight window keep just that line without any of the table.
        caption = doc.text[head.start:head.columns].strip()
        heading_start = head.columns if head.separator != "," and _unit(caption, header=False)[1] else head.start
        for start, end in ((heading_start, head.end), (row.start, row.end)):
            if end - start > 1600 or any(c.doc_id == doc.id and c.start_char == start for c in results):
                continue
            results.append(EvidenceChunk(id=f"{doc.id}-table-{start}", doc_id=doc.id, title=doc.title,
                                         snippet=doc.text[start:end], start_char=start, end_char=end,
                                         score=0.0, source_digest=match.digest))
    return screener.screen_chunks(results)

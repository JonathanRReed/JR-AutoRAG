"""Cut a stored text into passages, once.

A passage is an exact piece of the stored text. The title and the section it stands in are kept beside it: the search
models and the keyword index read them with the passage, the answer and its quotes don't.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .chunking import Chunk, _trim_span
from .contextual_enrichment import ContextualEnricher
from .document_parser import _is_table_header_pair
from .markdown_text import uses_hash_headings

if TYPE_CHECKING:
    from .binary_vector_store import MilvusSearchResult
    from .documents import Document

# Set on every text stored since uploads are no longer cut before they are stored.
STORED_AS_READ = "stored_as_read"
# Before that, each piece of the stored text began with these lines, and the piece was cut again for the index.
_ADDED_LINES = re.compile(
    r"(?:\A|(?<=\n\n))(?:Document: (?P<title>[^\n]*)\n(?:Section: (?P<section>[^\n]*)\n)?(?:Context: [^\n]*\n(?:(?!Document: |---\n)[^\n]*\n)*?)?---\n"
    r"|\[Document: (?P<plain_title>[^\n\]]*)\][^\n]*\n)")
_ROW_END = re.compile(r"[^\s|](?=[\s|])\|?")


def searched_text(chunk: Chunk | MilvusSearchResult) -> str:
    """What the search models and the keyword index read for a passage."""
    lead = (chunk.metadata or {}).get("lead")
    return f"{lead}\n{chunk.text}" if lead else chunk.text


def holds_added_lines(doc: Document, first: Chunk) -> bool:
    """True when the index still has the lines that an older version put in front of each piece of this text."""
    return first.start_char == 0 and STORED_AS_READ not in doc.metadata and _ADDED_LINES.match(doc.text) is not None


def cut_passages(doc: Document, chunker: Any, target: int) -> list[Chunk]:
    """The passages of a document, in order. Tables are cut between their rows, everything else by ``chunker``."""
    passages: list[Chunk] = []
    for start, end, title, headings in _parts(doc):
        for piece in _cut(doc.text, start, end, chunker, target):
            section = headings if isinstance(headings, str) else ContextualEnricher.extract_section_header(
                piece.start_char, piece.end_char, headings)
            lead = "\n".join(line for line in dict.fromkeys((title, section)) if line and not piece.text.startswith(line))
            passages.append(Chunk(piece.text, len(passages), piece.start_char, piece.end_char,
                                  {**(piece.metadata or {}), "lead": lead} if lead else piece.metadata))
    return passages


def _parts(doc: Document) -> list[tuple[int, int, str, Any]]:
    """(start, end, title, headings) of the whole text, or of each piece of a text stored by an older version."""
    added = [] if STORED_AS_READ in doc.metadata else list(_ADDED_LINES.finditer(doc.text))
    if added and not doc.text[:added[0].start()].strip():
        ends = [match.start() for match in added[1:]] + [len(doc.text)]
        return [(match.end(), end, match["title"] or match["plain_title"] or "", match["section"] or "")
                for match, end in zip(added, ends, strict=True)]
    enricher, hash_headings = ContextualEnricher(), uses_hash_headings(doc.metadata)
    title = enricher.extract_document_title(doc.text, doc.metadata.get("filename") or doc.title, hash_headings=hash_headings)
    return [(0, len(doc.text), title, enricher._index_headings(doc.text, hash_headings=hash_headings))]


def _cut(text: str, start: int, end: int, chunker: Any, target: int) -> list[Chunk]:
    passages: list[Chunk] = []
    at = start
    for table_start, table_end in [*_tables(text, start, end), (end, end)]:
        if text[at:table_start].strip():
            passages += [Chunk(piece.text, 0, at + piece.start_char, at + piece.end_char, piece.metadata)
                         for piece in chunker.chunk(text[at:table_start])]
        passages += [Chunk(text[a:b], 0, a, b) for a, b in _rows_together(text, table_start, table_end, target)]
        at = table_end
    return passages


def _tables(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Where the tables with a head and a line below it stand."""
    found: list[tuple[int, int]] = []
    if "|" not in text[start:end]:
        return found
    lines = [(match.start(), match.end()) for match in re.compile(r"[^\n]+|(?<=\n)(?=\n)").finditer(text, start, end)]
    i = 0
    while i + 1 < len(lines):
        if not _is_table_header_pair(text[slice(*lines[i])], text[slice(*lines[i + 1])]):
            i += 1
            continue
        last = i + 1
        # The first row may be a piece of a very long cell, without a border.
        if last + 1 < len(lines) and text[slice(*lines[last + 1])].strip():
            last += 1
        while last + 1 < len(lines) and "|" in text[slice(*lines[last + 1])]:
            last += 1
        found.append((lines[i][0], lines[last][1]))
        i = last + 1
    return found


def _rows_together(text: str, start: int, end: int, target: int) -> list[tuple[int, int]]:
    """Spans of whole rows, each at most ``target`` long. A longer row is cut between its words or cells."""
    spans: list[tuple[int, int]] = []
    begin = start
    while begin < end:
        begin, stop = _trim_span(text, begin, end)
        if stop - begin > target:
            stop = text.rfind("\n", begin, begin + target + 1)
            if stop <= begin:
                line_end = text.find("\n", begin, end)
                stop = min(line_end if line_end >= 0 else end, end)
                if stop - begin > target:
                    ends = [match.end() for match in _ROW_END.finditer(text, begin, begin + target + 1) if match.end() <= begin + target]
                    stop = ends[-1] if ends else begin + target
        if begin < stop:
            spans.append((begin, stop))
        begin = max(stop, begin + 1)
    return spans


def repeat_table_heads(text: str, target: int) -> str:
    """The text, with every long table as several, each with the head: a passage from the middle still names its columns."""
    pieces, at = [], 0
    for start, end in _tables(text, 0, len(text)):
        parts = _split_markdown_table(text[start:end], target)
        if len(parts) > 1:
            pieces += [text[at:start], "\n\n".join(parts)]
            at = end
    return "".join([*pieces, text[at:]])


def _split_markdown_table(table: str, target: int) -> list[str]:
    """Split a table between its rows, each part with the header. A row longer than a part is cut between words or cells.

    A header stays only on the first part when the parts would hold little else.
    """
    if len(table) <= target:
        return [table]
    header, body = "\n".join(table.split("\n")[:2]) + "\n", table.split("\n")[2:]
    if len(header) <= target // 2:
        parts = _pack_rows(body, target - len(header))
        if len(parts) * len(header) <= len(table):
            return [header + part for part in parts]
    return _pack_rows(table.split("\n"), target)


def _pack_rows(rows: list[str], room: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for row in rows:
        while len(row) > room:
            ends = [match.end() for match in re.finditer(r"[^\s|](?=[\s|])\|?", row[:room + 1]) if match.end() <= room]
            cut = ends[-1] if ends else room
            if current:
                parts.append(current)
                current = ""
            parts.append(row[:cut])
            row = row[cut:].lstrip()
        if current and len(current) + 1 + len(row) > room:
            parts.append(current)
            current = ""
        current = f"{current}\n{row}" if current else row
    if current:
        parts.append(current)
    return parts

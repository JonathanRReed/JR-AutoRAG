"""Cut a stored text into passages, once.

A passage is an exact piece of the stored text. The title and the section it stands in are kept beside it: the search
models and the keyword index read them with the passage, the answer and its quotes don't.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .added_lines import added_lines
from .chunking import Chunk, RecursiveChunker, _trim_span
from .contextual_enrichment import ContextualEnricher
from .document_parser import _is_table_header_pair
from .markdown_text import uses_hash_headings
from .page_edges import list_of_edges

if TYPE_CHECKING:
    from .binary_vector_store import MilvusSearchResult
    from .documents import Document

_HASH_HEADING = re.compile(r"^#{1,6}[ \t]+\S", re.MULTILINE)
_ROW_END = re.compile(r"[^\s|](?=[\s|])\|?")


def table_length(target: int) -> int:
    """How long a part of a table may be: twice a passage, because the rows of a table explain each other."""
    return 2 * max(target, 200)


def searched_text(chunk: Chunk | MilvusSearchResult) -> str:
    """What the search models and the keyword index read for a passage."""
    lead = (chunk.metadata or {}).get("lead")
    return f"{lead}\n{chunk.text}" if lead else chunk.text


def cut_passages(doc: Document, chunker: Any, target: int, fits: Callable[[str], bool] | None = None) -> list[Chunk]:
    """The passages of a document, in order. Tables are cut between their rows, everything else by ``chunker``.

    ``fits`` says whether the search model can read a text whole. A passage that doesn't fit is cut smaller.
    """
    passages: list[Chunk] = []
    for start, end, title, headings in _parts(doc):
        for piece in _cut(doc.text, start, end, chunker, target):
            section = headings if isinstance(headings, str) else ContextualEnricher.extract_section_header(
                piece.start_char, piece.end_char, headings)
            lead = "\n".join(line for line in dict.fromkeys((*title.split("\n"), section)) if line and not piece.text.startswith(line))
            passage = Chunk(piece.text, 0, piece.start_char, piece.end_char,
                            {**(piece.metadata or {}), "lead": lead} if lead else piece.metadata)
            passages += _smaller(passage, fits) if fits else [passage]
    for index, passage in enumerate(passages):
        passage.index = index
    return passages


def _smaller(passage: Chunk, fits: Callable[[str], bool]) -> list[Chunk]:
    """The passage in halves, quarters and so on, until the search model can read each. First a lead longer than its text goes."""
    if fits(searched_text(passage)):
        return [passage]
    if len((passage.metadata or {}).get("lead", "")) > len(passage.text):
        return _smaller(Chunk(passage.text, 0, passage.start_char, passage.end_char,
                              {key: value for key, value in passage.metadata.items() if key != "lead"}), fits)
    if len(passage.text) < 2:
        return [passage]
    halves = RecursiveChunker((len(passage.text) + 1) // 2, 0).chunk(passage.text)
    return [part for half in halves for part in _smaller(
        Chunk(half.text, 0, passage.start_char + half.start_char, passage.start_char + half.end_char, passage.metadata), fits)]


def _parts(doc: Document) -> list[tuple[int, int, str, Any]]:
    """(start, end, title, headings) of the whole text, or of each piece of a text stored by an older version."""
    if added := added_lines(doc):
        ends = [lines.start for lines in added[1:]] + [len(doc.text)]
        return [(lines.end, end, lines.title, lines.section) for lines, end in zip(added, ends, strict=True)]
    enricher, hash_headings = ContextualEnricher(), uses_hash_headings(doc.metadata)
    title = enricher.extract_document_title(doc.text, doc.metadata.get("filename") or doc.title, hash_headings=hash_headings)
    pages = str(doc.metadata.get("pages_total") or "")
    edges, head = list_of_edges(doc.text, int(pages) if pages.isdigit() else 0)
    about = title
    if head:
        # The first heading may be that of a section. The line at the top of the pages is often the only one that says
        # what the document is, but it may also be "Internal use only". Without a heading the title is only the first
        # line, which may be any sentence. That one goes along too: a title can end in "?" or go on below.
        opens_with_text = _opens_with_text(doc.text) and not (hash_headings and _HASH_HEADING.search(doc.text, 0, edges))
        if opens_with_text:
            about = ""  # The list holds the head itself.
        if opens_with_text or pages != "1":
            title = "\n".join(dict.fromkeys((head, title)))
    parts = [(0, edges, title, enricher._index_headings(doc.text[:edges], hash_headings=hash_headings))]
    return [*parts, (edges, len(doc.text), about, "")] if edges < len(doc.text) else parts


def _opens_with_text(text: str) -> bool:
    """Whether the first line is a sentence, or a piece of one that goes on below, and so no name."""
    first, _, below = text.partition("\n")
    first = first.strip()
    return (re.search(r"[\u3002\uff01\uff1f]$", first) is not None
            or (len(first.split()) > 3 and first[-1] in ".!?;,:\u061f\u06d4\u0964")
            or (first != "" and below[:1].islower()))


def _cut(text: str, start: int, end: int, chunker: Any, target: int) -> list[Chunk]:
    passages: list[Chunk] = []
    at = start
    for table_start, table_end in [*table_spans(text, start, end), (end, end)]:
        if text[at:table_start].strip():
            passages += [Chunk(piece.text, 0, at + piece.start_char, at + piece.end_char, piece.metadata)
                         for piece in chunker.chunk(text[at:table_start])]
        passages += [Chunk(text[a:b], 0, a, b) for a, b in _rows_together(text, table_start, table_end, table_length(target))]
        at = table_end
    return passages


def table_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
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


def repeat_table_heads(
    text: str, target: int, *, continuations: list[int] | None = None, cut_tables: list[tuple[int, int, int]] | None = None,
) -> str:
    """The text, with every long table as several, each with the head: a passage from the middle still names its columns.

    ``cut_tables`` gets the start and end of each such table in ``text``, and how many letters were added up to its end.
    """
    pieces, at, added = [], 0, 0
    for start, end in table_spans(text, 0, len(text)):
        parts = _split_markdown_table(text[start:end], target)
        if len(parts) > 1:
            if continuations is not None:
                offset = start + added
                for part in parts[:-1]:
                    offset += len(part) + 2
                    continuations.append(offset)
            joined = "\n\n".join(parts)
            pieces += [text[at:start], joined]
            added += len(joined) - (end - start)
            if cut_tables is not None:
                cut_tables.append((start, end, added))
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

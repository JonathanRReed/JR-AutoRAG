"""Contextual Chunk Enrichment: Add document context to chunks during ingestion.

Implements the Anthropic Contextual Retrieval approach:
- Prepends document-level context (title, section) to each chunk
- Generates short chunk summaries using LLM
- Adds semantic headers and metadata

This improves retrieval by ensuring chunks contain enough context
to be understood and matched independently.
"""

from __future__ import annotations

import asyncio
from bisect import bisect_right
from collections import OrderedDict
import hashlib
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .chunking import Chunk
    from .providers import LLMProvider

# A numbered heading on a line of its own, as in "FEDERALIST No. 51",
# "Chapter 3", "Article IV. Definitions" or "Appendix A: Terms".
# ``kind`` is the part before the number; ``general`` is the X in "X No. 5".
_LETTER_KINDS = frozenset({"appendix", "annex", "part", "exhibit", "schedule"})
_NUMBERED_HEADING = re.compile(
    r"^[ \t]*(?P<mark>#{1,6}[ \t]+)?(?P<title>"
    r"(?P<kind>(?i:chapter|part|section|article|book|title|appendix|annex|schedule|exhibit|act|scene|lesson|module"
    r"|unit|letter|essay|paper|clause)|(?P<general>[A-Z][\w.&'’-]*(?:[ \t]+[\w.&'’-]+){0,4}?)[ \t]+N[oO]\.)"
    r"[ \t]+(?P<num>\d+(?:\.\d+)*|(?:[IVXLCDM]{2,}|[IVX])(?=\b)|(?P<letter>[A-Z])(?=[ \t]*(?:[.:–—-]|$|\r)))"
    r"(?:[ \t]*[.:–—-][ \t]*(?P<sep_title>[^\s.\r\n][^\r\n]{0,159})"
    r"|[ \t]+(?P<space_title>[A-Z][^\r\n]{0,159})"
    r"|[.:]?))[ \t\r]*$",
    re.MULTILINE,
)
_SENTENCE_END = (".", "!", "?", ":", ";", '"', "”", ")")
_PAGE_MARK = "[PAGE_BREAK]"  # The chunker writes this where a page ends. The document does not hold it.
_MAX_SEARCH_AHEAD = 200_000
_ROMAN_PAGE = re.compile(
    r"^(?=[ivxlcdm]+$)m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})$",
    re.IGNORECASE,
)
# "Intro ...... 3" and "Intro    3": the end of a line in a table of contents.
_LEADER_TO_PAGE = re.compile(r"(?:(?:[.…·•][ \t]?){3,}[ \t]*|[ \t]{2,}|\t)(?:\d{1,4}|[ivxlcdm]+)$", re.IGNORECASE)


def _is_valid_heading_match(match: re.Match[str]) -> bool:
    """Check heading rules that depend on groups (single-letter kinds and sentence titles)."""
    if match["letter"] and match["letter"] not in "LCDM" and match["kind"].lower() not in _LETTER_KINDS:
        return False
    if len(match["num"]) > 1 and match["num"].isalpha() and not _ROMAN_PAGE.fullmatch(match["num"]):
        return False  # "Section LLC", "Paper LLM"
    subtitle = (match["sep_title"] or match["space_title"] or "").strip()
    if _LEADER_TO_PAGE.search(subtitle) or (subtitle.isdigit() and len(subtitle) < 4):
        return False  # "Chapter 1. Intro ...... 3" is a line of the contents, "Chapter 1 - 2" a page header.
    return not (subtitle.endswith(".") and len(subtitle.split()) > 4)


def _is_only_page_numbers(text: str) -> bool:
    """True for space, dot leaders and page numbers, as between the lines of a table of contents."""
    if len(text) > 2000:
        return False
    words = (word.strip(".…·•") for word in text.split())
    return all(not word or word.isdigit() or _ROMAN_PAGE.fullmatch(word) for word in words)


def _part_key(match: re.Match[str]) -> tuple[str, str]:
    return _same(match["kind"]), match["num"].upper()


def _contents_lines(headings: list[re.Match[str]], document_text: str) -> set[int]:
    """Where the entries of a table of contents start.

    They follow each other with no text between them, at least two are of the
    first one's kind ("Chapter 1", "Chapter 2"), and the first one comes again
    further on, where the document itself begins.
    """
    last_at = {_part_key(match): index for index, match in enumerate(headings)}
    found: set[int] = set()
    first = 0
    while first < len(headings):
        key = _part_key(headings[first])
        end = first + 1
        while (
            end < len(headings)
            and _part_key(headings[end]) != key
            and _is_only_page_numbers(document_text[headings[end - 1].end() : headings[end].start()])
        ):
            end += 1
        entries = headings[first:end]
        if last_at[key] >= end and sum(_part_key(entry)[0] == key[0] for entry in entries) > 1:
            found.update(entry.start() for entry in entries if not entry["mark"])
        first = end
    return found


def _ends_in_a_page_number(headings: list[re.Match[str]]) -> set[int]:
    """Where the lines start that are a heading with a page number behind it, as in a page header or a contents list.

    "Chapter 2. Methods 13" is one when "Chapter 2. Methods" or a bare "Chapter 2" is there too.
    With only the bare one, four digits are more likely a year: "Chapter 5. The Crisis of 1929".
    """
    subtitles: dict[tuple[str, str], set[str]] = {}
    for match in headings:
        subtitles.setdefault(_part_key(match), set()).add(_same(match["sep_title"] or match["space_title"] or ""))
    found: set[int] = set()
    for match in headings:
        name = re.fullmatch(r"(.+?)\s+(\d{1,4})", _same(match["sep_title"] or match["space_title"] or ""))
        known = subtitles[_part_key(match)]
        if name and not match["mark"] and (name[1] in known or ("" in known and len(name[2]) < 4)):
            found.add(match.start())
    return found


def _with_repeated_kind(matches: list[re.Match[str]]) -> list[re.Match[str]]:
    """Drop "X No. 5" lines unless there are at least two different numbers with the same X."""
    numbers: dict[str, set[str]] = {}
    for match in matches:
        if match["general"]:
            numbers.setdefault(_same(match["general"]), set()).add(match["num"].upper())
    return [match for match in matches if not match["general"] or len(numbers[_same(match["general"])]) >= 2]


def _same(name: str) -> str:
    """A name as compared with another: neither spacing nor capitals count."""
    return " ".join(name.split()).casefold()


def _numbered_headings(document_text: str, hash_headings: bool) -> tuple[list[re.Match[str]], set[int]]:
    """Numbered headings, and where the lines start that only look like one.

    Those are wrapped sentences, tables of contents and one-off 'X No. N' lines.
    """
    document_text = document_text.replace("\f", "\n")  # A page may start with a heading.
    candidates: list[re.Match[str]] = []
    rejected: set[int] = set()
    prev_end = -2
    for match in _NUMBERED_HEADING.finditer(document_text):
        if match["mark"] and not hash_headings:
            continue
        if not match["mark"]:
            rejected.add(match.start())  # Until it passes every check below.
        if not _is_valid_heading_match(match):
            continue
        next_start = match.end() + 1
        if next_start < len(document_text):
            next_end = document_text.find("\n", next_start)
            next_line = document_text[next_start : None if next_end < 0 else next_end].strip()
            if next_line and next_line[0].islower() and not _is_only_page_numbers(next_line):
                continue
        line_end = match.start() - 1
        before = document_text[document_text.rfind("\n", 0, max(0, line_end)) + 1 : max(0, line_end)].strip()
        if (
            not before
            or len(before) < 40
            or before.endswith(_SENTENCE_END)
            or prev_end == line_end
            or _is_only_page_numbers(before)
        ):
            candidates.append(match)
            rejected.discard(match.start())
            prev_end = match.end()

    headings = _with_repeated_kind(candidates)
    contents = _contents_lines(headings, document_text) | _ends_in_a_page_number(headings)
    return _with_repeated_kind([match for match in headings if match.start() not in contents]), rejected | contents


_TABLE_SEP_LINE_RE = re.compile(r"^\|(?:\s*:?-{1,}:?\s*\|)+$|^\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)+$")


def _table_continuation_body(text: str) -> str | None:
    lines = text.splitlines()
    if len(lines) >= 3 and "|" in lines[0] and _TABLE_SEP_LINE_RE.match(lines[1].strip()):
        return "\n".join(lines[2:])
    return None


def locate_chunks(document_text: str, chunk_texts: list[str]) -> list[tuple[int, int] | None]:
    """Where each chunk really sits in the document, as character offsets.

    Chunks come in reading order and may overlap. A chunker may change the
    white space between words, so only the other characters are compared. None
    means the chunk's text is not in the document as written.
    """
    starts: list[int] = []  # Of each word: in the document, and with the white space left out.
    packed_starts: list[int] = []
    words: list[str] = []
    length = 0
    for match in re.finditer(r"\S+", document_text):
        word = match.group()
        if word == _PAGE_MARK:
            continue
        starts.append(match.start())
        packed_starts.append(length)
        words.append(word)
        length += len(word)
    packed = "".join(words)

    def original(offset: int) -> int:
        word = bisect_right(packed_starts, offset) - 1
        return starts[word] + offset - packed_starts[word]

    spans: list[tuple[int, int] | None] = []
    after = 0
    prev_end = 0
    missed = 0
    for text in chunk_texts:
        needle = "".join(word for word in text.split() if word != _PAGE_MARK)
        if not needle:
            spans.append(None)
            continue
        limit = prev_end + min(_MAX_SEARCH_AHEAD + 2 * missed, 3 * _MAX_SEARCH_AHEAD) + len(needle)
        # A chunk may start where the one before it did, when that one was short enough to be repeated whole.
        found = packed.find(needle, after, limit)
        if found >= 0 and found + len(needle) <= prev_end:
            later = packed.find(needle, prev_end - len(needle) + 1, limit)
            if later >= 0:
                found = later
        if found < 0:
            body = _table_continuation_body(text)
            if body:
                body_needle = "".join(word for word in body.split() if word != _PAGE_MARK)
                if body_needle:
                    body_limit = prev_end + min(_MAX_SEARCH_AHEAD + 2 * missed, 3 * _MAX_SEARCH_AHEAD) + len(body_needle)
                    found = packed.find(body_needle, after, body_limit)
                    if found >= 0:
                        needle = body_needle
        if found < 0:
            spans.append(None)
            missed += len(needle)
            continue
        spans.append((original(found), original(found + len(needle) - 1) + 1))
        after = found
        prev_end = max(prev_end, found + len(needle))
        missed = 0
    return spans


@dataclass
class EnrichmentContext:
    """Context added to each chunk."""
    document_title: str = ""
    document_summary: str = ""
    section_header: str = ""
    chunk_summary: str = ""
    preceding_context: str = ""
    following_context: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EnrichedChunk:
    """A chunk with contextual enrichment."""
    original_text: str
    enriched_text: str
    context: EnrichmentContext
    index: int
    start_char: int
    end_char: int
    content_hash: str

    @property
    def text(self) -> str:
        """Alias for enriched_text for compatibility."""
        return self.enriched_text


@dataclass
class EnrichmentConfig:
    """Configuration for contextual enrichment."""
    add_document_title: bool = True
    add_section_header: bool = True
    add_chunk_summary: bool = True
    add_context_window: bool = True

    preceding_chars: int = 100
    following_chars: int = 100

    summary_max_tokens: int = 50
    use_llm_for_summary: bool = True

    fallback_to_heuristic: bool = True

    max_concurrent_enrichments: int = 8
    max_cache_size: int = 2048


class ContextualEnricher:
    """Enrich chunks with document context for better retrieval.

    Implements the contextual retrieval pattern where each chunk
    is prepended with relevant document context:

    ```
    Document: <title>
    Section: <section_header>
    Context: <chunk_summary>
    ---
    <original_chunk_text>
    ```

    This allows chunks to be understood in isolation.
    """

    SUMMARY_PROMPT = """Summarize the following text chunk in 1-2 sentences.
Focus on the key information that would help identify what this chunk is about.

Text:
{chunk_text}

Summary:"""

    def __init__(self, config: EnrichmentConfig | None = None) -> None:
        """Initialize enricher with configuration."""
        self.config = config or EnrichmentConfig()
        self._max_cache_size = max(1, int(self.config.max_cache_size))
        self._cache: OrderedDict[str, str] = OrderedDict()  # Content hash -> summary (LRU)

    def extract_document_title(
        self,
        document_text: str,
        filename: str = "",
        hash_headings: bool = True,
    ) -> str:
        """Extract document title from text or filename.

        Tries to find a title from:
        1. First heading in markdown/text
        2. Filename without extension

        A file with many numbered parts ("FEDERALIST No. 1" to "No. 85") is
        named after the file, because its first line names only the first part.

        ``hash_headings`` is False for the text of a Markdown upload. Its
        heading markers were removed when it was extracted, so a line that
        still starts with "# " is a comment inside a code block.
        """
        title = ""
        heading_match = re.search(r'^#[ \t]+(\S[^\r\n]*)\r?$', document_text, re.MULTILINE) if hash_headings else None
        if heading_match:
            title = heading_match.group(1).strip()
        else:
            first_line = document_text.split('\n', 1)[0].strip()
            if len(first_line) < 100 and (hash_headings or not re.match(r'^#{1,6}[ \t]+', first_line)):
                title = first_line

        if filename and (not title or self._names_one_part(title, document_text, hash_headings)):
            return re.sub(r'\.[^.]+$', '', filename).replace('_', ' ').replace('-', ' ')
        return title or "Untitled Document"

    @staticmethod
    def _names_one_part(title: str, document_text: str, hash_headings: bool) -> bool:
        """True when the title is one numbered part and the document has others like it."""
        part = _NUMBERED_HEADING.fullmatch(title)
        return (
            part is not None
            and _is_valid_heading_match(part)
            and any(
                _same(other["kind"]) == _same(part["kind"]) and _same(other["title"]) != _same(part["title"])
                for other in _numbered_headings(document_text, hash_headings)[0]
            )
        )

    def _index_headings(
        self,
        document_text: str,
        hash_headings: bool = True,
    ) -> tuple[list[int], list[str]]:
        """Where each section starts, and its name. Read once per document.

        ``hash_headings`` is False for the text of a Markdown upload, as in
        ``extract_document_title``. A line of capitals under a numbered
        heading is named after both: "FEDERALIST No. 51 > MADISON".
        """
        document_text = document_text.replace("\f", "\n")
        pattern = (
            r'^#+[ \t]+(\S[^\r\n]*)\r?$|^([A-Z][A-Z \t]{4,58}[A-Z])[ \t]*\r?$'
            if hash_headings
            else r'^()([A-Z][A-Z \t]{4,58}[A-Z])[ \t]*\r?$'
        )
        found, rejected = _numbered_headings(document_text, hash_headings)
        numbered = {match.start(): match for match in found}
        plain = {
            match.start(): match
            for match in re.finditer(pattern, document_text, re.MULTILINE)
            if match.start() not in rejected
        }
        starts: list[int] = []
        titles: list[str] = []
        # The numbered parts open here, the widest first: "Article I", then "Section 2".
        parts: list[re.Match[str]] = []
        for start in sorted({*numbered, *plain}):
            if start in numbered:
                heading = numbered[start]
                level = next((i for i, part in enumerate(parts) if _same(part["kind"]) == _same(heading["kind"])), None)
                if level is not None:
                    is_bare = not (heading["sep_title"] or heading["space_title"])
                    if _part_key(parts[level]) == _part_key(heading) and (
                        is_bare or _same(parts[level]["title"]) == _same(heading["title"])
                    ):
                        continue  # The part we are in, named again at the top of a page.
                    del parts[level:]
                parts.append(heading)
                title = heading["title"].strip()
            elif plain[start].group(1):
                title = plain[start].group(1).strip()
                parts = []
            else:
                capitals = " ".join(plain[start].group(2).split())
                title = f"{parts[-1]['title'].strip()} > {capitals}" if parts else capitals
            starts.append(start)
            titles.append(title)
        return starts, titles

    @staticmethod
    def extract_section_header(start: int, end: int, headings: tuple[list[int], list[str]]) -> str:
        """Name of the section that holds most of the characters from ``start`` to ``end``.

        Empty when the place is not known (``start`` below 0) or when most of
        it comes before the first heading.
        """
        if start < 0:
            return ""
        starts, titles = headings
        best, best_length = "", 0
        index = bisect_right(starts, start) - 1
        while index < len(starts) and (index < 0 or starts[index] < end):
            section_start = max(start, starts[index]) if index >= 0 else start
            section_end = min(end, starts[index + 1]) if index + 1 < len(starts) else end
            if section_end - section_start > best_length:
                best, best_length = titles[index] if index >= 0 else "", section_end - section_start
            index += 1
        return best

    async def generate_chunk_summary(
        self,
        chunk_text: str,
        provider: LLMProvider | None = None,
    ) -> str:
        """Generate a brief summary of the chunk content.

        Uses LLM if available, otherwise falls back to heuristics.
        """
        content_hash = hashlib.sha256(chunk_text.encode()).hexdigest()
        if content_hash in self._cache:
            self._cache.move_to_end(content_hash)
            return self._cache[content_hash]

        summary = ""

        if provider is not None and self.config.use_llm_for_summary:
            try:
                prompt = self.SUMMARY_PROMPT.format(chunk_text=chunk_text[:1000])
                response = await provider.chat([
                    {"role": "user", "content": prompt},
                ])
                summary = response.strip()[:200]
            except Exception:
                if self.config.fallback_to_heuristic:
                    summary = self._heuristic_summary(chunk_text)
        else:
            summary = self._heuristic_summary(chunk_text)

        self._cache[content_hash] = summary
        self._cache.move_to_end(content_hash)
        while len(self._cache) > self._max_cache_size:
            self._cache.popitem(last=False)
        return summary

    def _heuristic_summary(self, chunk_text: str) -> str:
        """Generate a simple heuristic summary.

        Takes the first complete sentence and key terms.
        """
        sentences = re.split(r'[.!?]+', chunk_text.strip())
        first_sentence = sentences[0].strip() if sentences else ""

        if len(first_sentence) > 100:
            first_sentence = first_sentence[:97] + "..."

        key_terms = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', chunk_text)
        unique_terms = list(dict.fromkeys(key_terms))[:3]

        if unique_terms and first_sentence:
            return f"{first_sentence}. Key topics: {', '.join(unique_terms)}"
        elif first_sentence:
            return first_sentence

        return chunk_text[:100] + "..." if len(chunk_text) > 100 else chunk_text

    def get_context_window(
        self,
        chunk_index: int,
        all_chunks: list[Chunk],
        document_text: str,
    ) -> tuple[str, str]:
        """Get preceding and following context for a chunk."""
        preceding = ""
        following = ""

        if self.config.add_context_window:
            if chunk_index > 0:
                prev_chunk = all_chunks[chunk_index - 1]
                preceding = prev_chunk.text[-self.config.preceding_chars:]

            if chunk_index < len(all_chunks) - 1:
                next_chunk = all_chunks[chunk_index + 1]
                following = next_chunk.text[:self.config.following_chars]

        return preceding, following

    def format_enriched_text(
        self,
        original_text: str,
        context: EnrichmentContext,
    ) -> str:
        """Format the enriched chunk text with context prepended."""
        parts = []

        if context.document_title and self.config.add_document_title:
            parts.append(f"Document: {context.document_title}")

        if context.section_header and self.config.add_section_header:
            parts.append(f"Section: {context.section_header}")

        if context.chunk_summary and self.config.add_chunk_summary:
            parts.append(f"Context: {context.chunk_summary}")

        if parts:
            header = "\n".join(parts)
            return f"{header}\n---\n{original_text}"

        return original_text

    async def enrich_chunk(
        self,
        chunk: Chunk,
        chunk_index: int,
        all_chunks: list[Chunk],
        document_text: str,
        document_title: str = "",
        document_summary: str = "",
        provider: LLMProvider | None = None,
        headings: tuple[list[int], list[str]] | None = None,
    ) -> EnrichedChunk:
        """Enrich a single chunk with contextual information.

        Args:
            chunk: The chunk to enrich
            chunk_index: Index in the chunk list
            all_chunks: All chunks from the document
            document_text: Full document text
            document_title: Pre-extracted document title
            document_summary: Pre-extracted document summary
            provider: Optional LLM provider for summaries
            headings: Result of ``_index_headings`` for the document

        Returns:
            EnrichedChunk with context added
        """
        if headings is None:
            headings = self._index_headings(document_text)
        section_header = self.extract_section_header(chunk.start_char, chunk.end_char, headings)

        chunk_summary = ""
        if self.config.add_chunk_summary:
            chunk_summary = await self.generate_chunk_summary(chunk.text, provider)

        preceding, following = self.get_context_window(
            chunk_index, all_chunks, document_text
        )

        context = EnrichmentContext(
            document_title=document_title,
            document_summary=document_summary,
            section_header=section_header,
            chunk_summary=chunk_summary,
            preceding_context=preceding,
            following_context=following,
            metadata=chunk.metadata.copy() if chunk.metadata else {},
        )

        context.metadata["enriched"] = True
        context.metadata["section"] = section_header

        enriched_text = self.format_enriched_text(chunk.text, context)

        content_hash = hashlib.sha256(chunk.text.encode()).hexdigest()

        return EnrichedChunk(
            original_text=chunk.text,
            enriched_text=enriched_text,
            context=context,
            index=chunk_index,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            content_hash=content_hash,
        )

    async def enrich_chunks(
        self,
        chunks: list[Chunk],
        document_text: str,
        filename: str = "",
        document_summary: str = "",
        provider: LLMProvider | None = None,
        hash_headings: bool = True,
    ) -> list[EnrichedChunk]:
        """Enrich all chunks with contextual information.

        Args:
            chunks: List of chunks to enrich
            document_text: Full document text
            filename: Document filename for title extraction
            document_summary: Optional pre-generated document summary
            provider: Optional LLM provider

        Returns:
            List of EnrichedChunks
        """
        document_title = self.extract_document_title(document_text, filename, hash_headings=hash_headings)
        headings = self._index_headings(document_text, hash_headings=hash_headings)

        max_concurrent = max(1, self.config.max_concurrent_enrichments)
        enriched: list[EnrichedChunk] = []

        for start in range(0, len(chunks), max_concurrent):
            batch = chunks[start:start + max_concurrent]
            tasks = [
                self.enrich_chunk(
                    chunk=chunk,
                    chunk_index=start + i,
                    all_chunks=chunks,
                    document_text=document_text,
                    document_title=document_title,
                    document_summary=document_summary,
                    provider=provider,
                    headings=headings,
                )
                for i, chunk in enumerate(batch)
            ]
            enriched.extend(await asyncio.gather(*tasks))

        return enriched

    def clear_cache(self) -> None:
        """Clear the summary cache."""
        self._cache.clear()

    def enrich_chunks_sync(
        self,
        chunks: list[Chunk],
        document_text: str,
        filename: str = "",
        document_summary: str = "",
        hash_headings: bool = True,
    ) -> list[EnrichedChunk]:
        """Synchronous enrichment using heuristic summaries (no LLM).

        This is the default enrichment path for the ingest pipeline. It adds
        document title, section header, context window, and a heuristic
        chunk summary to each chunk. When an LLM provider is available,
        enrich_chunks() can be called separately for LLM-quality summaries.
        """
        document_title = self.extract_document_title(document_text, filename, hash_headings=hash_headings)
        headings = self._index_headings(document_text, hash_headings=hash_headings)
        enriched: list[EnrichedChunk] = []

        for i, chunk in enumerate(chunks):
            section_header = self.extract_section_header(chunk.start_char, chunk.end_char, headings)
            chunk_summary = ""
            if self.config.add_chunk_summary:
                chunk_summary = self._heuristic_summary(chunk.text)

            preceding, following = self.get_context_window(
                i, chunks, document_text
            )

            context = EnrichmentContext(
                document_title=document_title,
                document_summary=document_summary,
                section_header=section_header,
                chunk_summary=chunk_summary,
                preceding_context=preceding,
                following_context=following,
                metadata=chunk.metadata.copy() if chunk.metadata else {},
            )
            context.metadata["enriched"] = True
            context.metadata["section"] = section_header

            enriched_text = self.format_enriched_text(chunk.text, context)
            content_hash = hashlib.sha256(chunk.text.encode()).hexdigest()

            enriched.append(EnrichedChunk(
                original_text=chunk.text,
                enriched_text=enriched_text,
                context=context,
                index=i,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                content_hash=content_hash,
            ))

        return enriched


_enricher: ContextualEnricher | None = None


def get_contextual_enricher(config: EnrichmentConfig | None = None) -> ContextualEnricher:
    """Get or create the contextual enricher instance."""
    global _enricher
    if _enricher is None or config is not None:
        _enricher = ContextualEnricher(config)
    return _enricher


__all__ = [
    "EnrichmentContext",
    "EnrichedChunk",
    "EnrichmentConfig",
    "ContextualEnricher",
    "get_contextual_enricher",
]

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
        self._last_heading_doc: tuple[str, bool, list[int], list[str]] | None = None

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

        ``hash_headings`` is False for the text of a Markdown upload. Its
        heading markers were removed when it was extracted, so a line that
        still starts with "# " is a comment inside a code block.
        """
        heading_match = re.search(r'^#\s+(.+?)$', document_text, re.MULTILINE) if hash_headings else None
        if heading_match:
            return heading_match.group(1).strip()

        lines = document_text.split('\n')
        if lines:
            first_line = lines[0].strip()
            if len(first_line) < 100 and first_line:
                return first_line

        if filename:
            return re.sub(r'\.[^.]+$', '', filename).replace('_', ' ').replace('-', ' ')

        return "Untitled Document"

    def _index_headings(
        self,
        document_text: str,
        hash_headings: bool = True,
    ) -> tuple[list[int], list[str]]:
        """Pre-index all heading end offsets and titles once per document."""
        pattern = (
            r'^#+\s+(.+?)$|^([A-Z][A-Z\s]{5,})$'
            if hash_headings
            else r'^()([A-Z][A-Z\s]{5,})$'
        )
        ends: list[int] = []
        titles: list[str] = []
        for match in re.finditer(pattern, document_text, re.MULTILINE):
            ends.append(match.end())
            titles.append((match.group(1) or match.group(2)).strip())
        return ends, titles

    def extract_section_header(
        self,
        chunk_text: str,
        document_text: str,
        chunk_start: int,
        hash_headings: bool = True,
        heading_index: tuple[list[int], list[str]] | None = None,
    ) -> str:
        """Find the section header for a chunk via binary search over pre-indexed headings.

        Looks backwards from chunk position to find the nearest heading.
        ``hash_headings`` is False for the text of a Markdown upload, as in
        ``extract_document_title``.
        """
        if chunk_start <= 0 or not document_text:
            return ""
        if heading_index is None:
            cached = self._last_heading_doc
            if cached is not None and cached[0] == document_text and cached[1] == hash_headings:
                ends, titles = cached[2], cached[3]
            else:
                ends, titles = self._index_headings(
                    document_text, hash_headings=hash_headings
                )
                self._last_heading_doc = (document_text, hash_headings, ends, titles)
        else:
            ends, titles = heading_index

        pos = bisect_right(ends, chunk_start) - 1
        if pos >= 0:
            return titles[pos]
        return ""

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
        hash_headings: bool = True,
        heading_index: tuple[list[int], list[str]] | None = None,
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

        Returns:
            EnrichedChunk with context added
        """
        section_header = self.extract_section_header(
            chunk.text,
            document_text,
            chunk.start_char,
            hash_headings=hash_headings,
            heading_index=heading_index,
        )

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
        heading_index = self._index_headings(document_text, hash_headings=hash_headings)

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
                    hash_headings=hash_headings,
                    heading_index=heading_index,
                )
                for i, chunk in enumerate(batch)
            ]
            enriched.extend(await asyncio.gather(*tasks))

        return enriched

    def clear_cache(self) -> None:
        """Clear the summary cache."""
        self._cache.clear()
        self._last_heading_doc = None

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
        heading_index = self._index_headings(document_text, hash_headings=hash_headings)
        enriched: list[EnrichedChunk] = []

        for i, chunk in enumerate(chunks):
            section_header = self.extract_section_header(
                chunk.text,
                document_text,
                chunk.start_char,
                hash_headings=hash_headings,
                heading_index=heading_index,
            )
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

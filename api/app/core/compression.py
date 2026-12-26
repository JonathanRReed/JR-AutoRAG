"""Context compression for efficient LLM usage.

This module provides intelligent context trimming to:
- Fit retrieved content within LLM token limits
- Preserve the most relevant information
- Maintain coherence and readability
- Support citation tracking
"""

from __future__ import annotations

from bisect import bisect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .words import join_selected_sentences, split_sentences, words

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk


@dataclass
class CompressedContext:
    """Result of context compression."""
    text: str
    chunks_used: int
    chunks_total: int
    estimated_tokens: int
    citations: list[dict]  # [{id, title, snippet_preview}]
    # Passage bodies as numbered in citations: [{number, chunk_id, title, trust_level, body}]
    passages: list[dict] = field(default_factory=list)


def _passage(number: int, chunk: EvidenceChunk | None, chunk_id: str, title: str, body: str) -> dict:
    return {
        "number": number,
        "chunk_id": chunk_id,
        "title": title,
        "trust_level": getattr(chunk, "trust_level", "unverified") if chunk is not None else "unverified",
        "body": body,
    }


@dataclass
class CitedPassage:
    """A passage with its citation information."""
    text: str
    chunk_id: str
    chunk_title: str
    relevance_score: float
    verified: bool = False
    sentence_index: int = 0


_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was",
        "were", "have", "has", "had", "not", "but", "what", "when", "where",
        "which", "who", "how", "why", "into", "about", "than", "then", "them",
        "they", "their", "there", "these", "those", "will", "would", "could",
        "should", "can", "may", "might", "is", "it", "in", "on", "at", "to",
        "of", "by", "as", "an", "be", "or", "if", "do", "no", "so", "up",
        "we", "he", "she", "my", "our", "your", "its", "been", "being", "also",
    }
)


Redact = Callable[[str], str]


def _unchanged(text: str) -> str:
    return text


class ContextCompressor:
    """Compress retrieved context to fit LLM token limits.

    Strategies:
    1. Sentence-level extraction: Keep most relevant sentences
    2. Truncation: Simply cut at token limit
    3. Summarization: Use LLM to summarize (when available)

    ``redact`` (optional on each method) is applied to any text before it is
    shortened: previews, key quotes and truncated bodies. A cut made first
    can split an email address or phone number so that redaction no longer
    recognises it. Text passed through whole is left as it is.
    """

    # Rough estimate: 1 token ≈ 4 characters for English
    CHARS_PER_TOKEN = 4

    def __init__(
        self,
        max_tokens: int = 4096,
        preserve_first_n: int = 2,  # Always keep first N chunks
        min_chunk_tokens: int = 50,  # Minimum tokens per chunk
    ) -> None:
        self.max_tokens = max_tokens
        self.preserve_first_n = preserve_first_n
        self.min_chunk_tokens = min_chunk_tokens

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count from text."""
        return len(text) // self.CHARS_PER_TOKEN

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        return [s.strip() for s in split_sentences(text) if s.strip()]

    def _extract_terms(self, text: str) -> set[str]:
        """Extract alphanumeric content terms (preserving versions, dates, IDs)."""
        raw_terms = {word for word in words(text) if len(word) > 1}
        filtered = raw_terms - _STOPWORDS
        return filtered if filtered else raw_terms

    def _score_sentence(self, sentence: str, query_terms: set[str]) -> float:
        """Score a sentence by relevance to query terms."""
        terms = self._extract_terms(sentence)
        if not terms:
            return 0.0

        overlap = len(terms & query_terms)
        return overlap / len(query_terms) if query_terms else 0.0

    def compress_simple(
        self,
        chunks: list[EvidenceChunk],
        max_tokens: int | None = None,
        redact: Redact | None = None,
    ) -> CompressedContext:
        """Simple truncation-based compression."""
        redact = redact or _unchanged
        max_tokens = max_tokens or self.max_tokens
        max_chars = max_tokens * self.CHARS_PER_TOKEN

        texts = []
        citations = []
        passages = []
        current_chars = 0

        for i, chunk in enumerate(chunks):
            chunk_chars = len(chunk.snippet)

            if current_chars + chunk_chars > max_chars:
                remaining = max_chars - current_chars
                if remaining > 100:  # Only add if meaningful
                    truncated = redact(chunk.snippet)[:remaining] + "..."
                    texts.append(f"[{i+1}] {truncated}")
                    passages.append(_passage(i + 1, chunk, chunk.id, chunk.title, truncated))
                    citations.append({
                        "id": chunk.id,
                        "title": chunk.title,
                        "snippet_preview": redact(chunk.snippet)[:100],
                        "citation_number": i + 1,
                    })
                break

            texts.append(f"[{i+1}] {chunk.snippet}")
            passages.append(_passage(i + 1, chunk, chunk.id, chunk.title, chunk.snippet))
            citations.append({
                "id": chunk.id,
                "title": chunk.title,
                "snippet_preview": redact(chunk.snippet)[:100],
                "citation_number": i + 1,
            })
            current_chars += chunk_chars

        return CompressedContext(
            text="\n\n".join(texts),
            chunks_used=len(texts),
            chunks_total=len(chunks),
            estimated_tokens=self._estimate_tokens("\n\n".join(texts)),
            citations=citations,
            passages=passages,
        )

    def compress_extractive(
        self,
        chunks: list[EvidenceChunk],
        query: str,
        max_tokens: int | None = None,
        redact: Redact | None = None,
    ) -> CompressedContext:
        """Extractive compression: keep most relevant sentences."""
        redact = redact or _unchanged
        max_tokens = max_tokens or self.max_tokens

        query_terms = self._extract_terms(query)

        scored_passages: list[CitedPassage] = []

        for chunk in chunks:
            sentences = self._split_sentences(chunk.snippet)
            for sent_idx, sentence in enumerate(sentences):
                score = self._score_sentence(sentence, query_terms)
                scored_passages.append(CitedPassage(
                    text=sentence,
                    chunk_id=chunk.id,
                    chunk_title=chunk.title,
                    relevance_score=score,
                    verified=getattr(chunk, "trust_level", "unverified") == "verified",
                    sentence_index=sent_idx,
                ))

        # The token budget is filled from verified sources first, then
        # unverified ones, so an unverified passage cannot displace a verified
        # one. Within each group sentences go by relevance; stable ties
        # preserve the aggregated evidence order. Raw scores from different
        # retrieval calls must not override sentence relevance.
        scored_passages.sort(key=lambda p: (not p.verified, -p.relevance_score))

        max_chars = max_tokens * self.CHARS_PER_TOKEN
        by_source: dict[str, list[tuple[int, str]]] = {}
        current_chars = 0
        for passage in scored_passages:
            chosen = by_source.get(passage.chunk_id, [])
            sentence = (passage.sentence_index, passage.text)
            at = bisect(chosen, sentence)
            # Only the two neighbours decide what stands between the sentences.
            around = chosen[max(0, at - 1):at], chosen[at:at + 1]
            passage_chars = len(join_selected_sentences([*around[0], sentence, *around[1]])) - len(
                join_selected_sentences([*around[0], *around[1]]))
            if current_chars + passage_chars > max_chars:
                continue
            chosen.insert(at, sentence)
            by_source[passage.chunk_id] = chosen
            current_chars += passage_chars

        texts = []
        citations = []
        passages = []
        chunk_by_id = {chunk.id: chunk for chunk in chunks}

        # Number sources in the caller's chunk order, so [n] means the same
        # chunk here as in the caller's list.
        ordered_sources = list(dict.fromkeys(
            [chunk.id for chunk in chunks if chunk.id in by_source] + list(by_source)
        ))
        for i, chunk_id in enumerate(ordered_sources, 1):
            chunk_obj = chunk_by_id.get(chunk_id)
            chunk_title = chunk_obj.title if chunk_obj is not None else "Unknown"

            combined = join_selected_sentences(by_source[chunk_id])
            texts.append(f"[{i}] {combined}")
            passages.append(_passage(i, chunk_obj, chunk_id, chunk_title, combined))
            citations.append({
                "id": chunk_id,
                "title": chunk_title,
                "snippet_preview": redact(combined)[:100],
                "citation_number": i,
            })

        return CompressedContext(
            text="\n\n".join(texts),
            chunks_used=len(by_source),
            chunks_total=len(chunks),
            estimated_tokens=self._estimate_tokens("\n\n".join(texts)),
            citations=citations,
            passages=passages,
        )

    def compress(
        self,
        chunks: list[EvidenceChunk],
        query: str = "",
        max_tokens: int | None = None,
        strategy: str = "extractive",
        redact: Redact | None = None,
    ) -> CompressedContext:
        """Compress context using specified strategy.

        Args:
            chunks: Retrieved evidence chunks
            query: Original query (for relevance scoring)
            max_tokens: Maximum tokens in output
            strategy: "simple" (truncation) or "extractive" (sentence-level)
        """
        if not chunks:
            return CompressedContext(
                text="",
                chunks_used=0,
                chunks_total=0,
                estimated_tokens=0,
                citations=[],
            )

        if strategy == "simple" or not query:
            return self.compress_simple(chunks, max_tokens, redact=redact)
        else:
            return self.compress_extractive(chunks, query, max_tokens, redact=redact)

    def format_with_citations(
        self,
        chunks: list[EvidenceChunk],
        include_numbers: bool = True,
        rich_format: bool = True,
        redact: Redact | None = None,
    ) -> tuple[str, list[dict]]:
        """Format chunks with inline citation numbers and rich metadata.

        Args:
            chunks: List of evidence chunks
            include_numbers: Include [1], [2] markers
            rich_format: Include document title and chunk ID headers

        Returns:
            Tuple of (formatted_text, citations_list)
        """
        passages, citations = self.format_passages(chunks, redact=redact)
        texts = []
        for passage, chunk in zip(passages, chunks, strict=True):
            i = passage["number"]
            if rich_format:
                # Rich format with document title and chunk ID for precise locators
                header = f"[{i}] Source: {chunk.title} | ChunkID: {chunk.id}"
                texts.append(f'{header}\n"{passage["body"]}"')
            elif include_numbers:
                texts.append(f"[{i}] {chunk.snippet}")
            else:
                texts.append(chunk.snippet)
        return "\n\n".join(texts), citations

    def format_passages(
        self,
        chunks: list[EvidenceChunk],
        redact: Redact | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """Number chunks without compression and return (passages, citations)."""
        redact = redact or _unchanged
        passages = []
        citations = []

        for i, chunk in enumerate(chunks, 1):
            # Everything shortened below is cut from this redacted copy.
            safe_snippet = redact(chunk.snippet)
            body = f"{safe_snippet[:200]}..." if len(chunk.snippet) > 200 else chunk.snippet
            passages.append(_passage(i, chunk, chunk.id, chunk.title, body))

            key_quote = safe_snippet.split('.')[0][:100] if '.' in safe_snippet else safe_snippet[:100]

            citations.append({
                "id": chunk.id,
                "title": chunk.title,
                "snippet_preview": safe_snippet[:150] + "..." if len(safe_snippet) > 150 else safe_snippet,
                "key_quote": key_quote,
                "citation_number": i,
                "score": chunk.score,
                "document_title": chunk.title,
                "chunk_id": chunk.id,
            })

        return passages, citations


__all__ = [
    "CompressedContext",
    "CitedPassage",
    "ContextCompressor",
]

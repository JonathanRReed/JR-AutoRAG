"""Gatherer executes retrieval plan steps and returns evidence bundles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .retrieval import RetrievalEngine, RetrievalResult
from .source_screening import result_source_document_id

if TYPE_CHECKING:
    from .source_screening import SourceScreener

# Upper bound on the one refill call: top_k times this.
_MAX_REFILL_FACTOR = 4


@dataclass
class EvidenceChunk:
    id: str
    title: str
    snippet: str
    score: float
    # Id of the stored document the text came from (never a chunk id).
    doc_id: str | None = None
    # One-based position in one engine response, after reranking and MMR.
    # score remains the query-local diagnostic supplied by that engine.
    retrieval_rank: int | None = None
    # Original retrieved body, before query-specific trimming.
    # Only novelty checks read this metadata; generated context uses snippet.
    novelty_text: str | None = None
    # Trust level of the source document, set by source screening.
    trust_level: str = "unverified"
    # Text derived from several documents (a graph community summary) lists
    # every one of them here; screening then requires all of them to pass.
    source_document_ids: tuple[str, ...] = ()


def aggregate_evidence(chunks: list[EvidenceChunk]) -> list[EvidenceChunk]:
    """Keep each ID's best returned rank; ties retain first-seen evidence.

    Rank is an ordinal selection policy across retrieval calls, not calibrated
    relevance. Unranked supplemental context follows ranked evidence in arrival
    order. Repeated queries do not earn votes or inflate a chunk's priority.
    """
    def rank(chunk: EvidenceChunk) -> float:
        return chunk.retrieval_rank if chunk.retrieval_rank is not None else float("inf")

    seen: dict[str, EvidenceChunk] = {}
    for chunk in chunks:
        if not chunk.snippet.strip():
            continue
        if chunk.id not in seen or rank(chunk) < rank(seen[chunk.id]):
            seen[chunk.id] = chunk
    return sorted(seen.values(), key=rank)


@dataclass
class EvidenceBundle:
    chunks: list[EvidenceChunk]
    coverage: float
    token_estimate: int
    cache_info: dict[str, str]


class Gatherer:
    def __init__(self, retrieval: RetrievalEngine, source_screener: SourceScreener | None = None) -> None:
        self._retrieval = retrieval
        self._source_screener = source_screener

    def set_source_screener(self, source_screener: SourceScreener | None) -> None:
        """Screen every bundle so withheld documents never leave the gatherer."""
        self._source_screener = source_screener

    async def gather(
        self,
        query: str,
        top_k: int,
        document_ids: list[str] | None = None,
        routing_params: dict | None = None,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> EvidenceBundle:
        results, cache_info = await self._retrieve(query, top_k, document_ids, routing_params, on_progress)
        chunks = self._to_chunks(results)
        if self._source_screener is not None:
            screened = self._source_screener.screen_chunks(chunks)
            dropped = len(chunks) - len(screened)
            if dropped and top_k and len(results) >= top_k:
                # Withheld text must not use up retrieval slots. One wider
                # call, bounded, then keep the first top_k usable chunks.
                refill_k = min(top_k * _MAX_REFILL_FACTOR, top_k + max(top_k, 2 * dropped))
                results, cache_info = await self._retrieve(query, refill_k, document_ids, routing_params, on_progress)
                screened = self._source_screener.screen_chunks(self._to_chunks(results))[:top_k]
            chunks = screened
        coverage = min(1.0, len(chunks) / top_k) if top_k else 0.0
        token_estimate = sum(len(chunk.snippet.split()) for chunk in chunks)
        return EvidenceBundle(chunks=chunks, coverage=coverage, token_estimate=token_estimate, cache_info=cache_info)

    async def _retrieve(
        self,
        query: str,
        top_k: int,
        document_ids: list[str] | None,
        routing_params: dict | None,
        on_progress: Callable[[str, float], None] | None,
    ) -> tuple[list[RetrievalResult], dict[str, str]]:
        results: list[RetrievalResult] = await self._retrieval.query(
            query,
            top_k=top_k,
            document_ids=document_ids,
            routing_params=routing_params,
            on_progress=on_progress,
        )
        cache_info = {}
        if hasattr(self._retrieval, "get_last_cache_info"):
            cache_info = self._retrieval.get_last_cache_info()
        return list(results or []), cache_info

    @staticmethod
    def _to_chunks(results: list[RetrievalResult]) -> list[EvidenceChunk]:
        chunks = []
        for rank, result in enumerate(results, 1):
            chunk_identifier = getattr(result, "chunk_id", None)
            if not chunk_identifier:
                start_marker = getattr(result, "start_char", 0)
                chunk_identifier = f"{result.document.id}-{start_marker}"
            snippet = getattr(result, "chunk_text", None) or result.document.text
            if not snippet.strip():
                continue
            chunks.append(
                EvidenceChunk(
                    id=chunk_identifier,
                    title=result.document.title,
                    snippet=snippet,
                    score=result.score,
                    doc_id=result_source_document_id(result),
                    retrieval_rank=rank,
                    novelty_text=snippet,
                )
            )
        return chunks

"""Gatherer executes retrieval plan steps and returns evidence bundles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .answer_budget import optional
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
    # The snippet holds only sentences chosen for the question.
    trimmed: bool = False
    # The question whose matching sentences make up the short preview. Hits of a later retry have none.
    preview_query: str = ""
    # Trust level of the source document, set by source screening.
    trust_level: str = "unverified"
    # Text derived from several documents (a graph community summary) lists
    # every one of them here; screening then requires all of them to pass.
    source_document_ids: tuple[str, ...] = ()
    # Exact character offsets within the source document and explicit chunk id.
    start_char: int | None = None
    end_char: int | None = None
    chunk_id: str | None = None
    source_digest: str = ""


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


def merge_adjacent_evidence_chunks(
    chunks: list[EvidenceChunk],
    document_store: Any,
    *,
    max_merged_chars: int = 1800,
    max_gap_chars: int = 80,
) -> tuple[list[EvidenceChunk], int]:
    """Merge contiguous or overlapping same-document evidence spans (HiChunk small-to-big).

    Pure and fail-closed:
    - Only merges chunks with a truthy ``doc_id``, empty ``source_document_ids``,
      valid ``0 <= start_char < end_char <= len(doc.text)``, and a verified verbatim
      match ``doc.text[start_char:end_char] == (chunk.novelty_text or chunk.snippet)``.
    - Groups strictly by ``(doc_id, trust_level)`` so spans are never merged across
      documents or across verified/unverified trust boundaries.
    - Leaves ineligible chunks untouched at their original list positions and restores
      merged runs to the minimum ``original_pos`` of their constituents.
    """
    if not chunks or document_store is None or max_merged_chars <= 0:
        return list(chunks), 0

    gap_limit = max(0, int(max_gap_chars))
    char_limit = int(max_merged_chars)

    doc_cache: dict[str, Any] = {}
    fallback_docs: dict[str, Any] | None = None
    get_fn = getattr(document_store, "get", None)
    list_fn = getattr(document_store, "list", None)

    def _fetch_doc(doc_id: str) -> Any:
        nonlocal fallback_docs
        if doc_id in doc_cache:
            return doc_cache[doc_id]
        doc = None
        if callable(get_fn):
            try:
                doc = get_fn(doc_id)
            except Exception:
                doc = None
        elif callable(list_fn):
            if fallback_docs is None:
                try:
                    fallback_docs = {
                        d.id: d for d in list_fn() if getattr(d, "id", None)
                    }
                except Exception:
                    fallback_docs = {}
            doc = fallback_docs.get(doc_id)
        doc_cache[doc_id] = doc
        return doc

    output_items: list[tuple[int, EvidenceChunk]] = []
    groups: dict[tuple[str, str], list[tuple[int, EvidenceChunk]]] = {}

    for original_pos, chunk in enumerate(chunks):
        doc_id = chunk.doc_id
        start = chunk.start_char
        end = chunk.end_char
        if (
            not doc_id
            or chunk.source_document_ids
            or start is None
            or end is None
            or isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
        ):
            output_items.append((original_pos, chunk))
            continue

        doc = _fetch_doc(doc_id)
        doc_text = getattr(doc, "text", None) if doc is not None else None
        if not isinstance(doc_text, str) or not (0 <= start < end <= len(doc_text)):
            output_items.append((original_pos, chunk))
            continue

        expected_text = chunk.novelty_text or chunk.snippet
        if doc_text[start:end] != expected_text:
            output_items.append((original_pos, chunk))
            continue

        groups.setdefault((doc_id, chunk.trust_level), []).append((original_pos, chunk))

    merged_count = 0

    def _emit_run(
        run_items: list[tuple[int, EvidenceChunk]],
        run_start: int,
        run_end: int,
        doc_text: str,
    ) -> None:
        nonlocal merged_count
        if len(run_items) == 1:
            output_items.append(run_items[0])
            return
        merged_count += len(run_items) - 1
        _, anchor = min(
            run_items,
            key=lambda item: (
                item[1].retrieval_rank
                if item[1].retrieval_rank is not None
                else float("inf"),
                -float(item[1].score),
                item[0],
            ),
        )
        merged_text = doc_text[run_start:run_end]
        best_score = max(float(item[1].score) for item in run_items)
        min_pos = min(item[0] for item in run_items)
        output_items.append(
            (
                min_pos,
                EvidenceChunk(
                    id=anchor.id,
                    title=anchor.title,
                    snippet=merged_text,
                    score=best_score,
                    doc_id=anchor.doc_id,
                    retrieval_rank=anchor.retrieval_rank,
                    novelty_text=merged_text,
                    trust_level=anchor.trust_level,
                    source_document_ids=(),
                    start_char=run_start,
                    end_char=run_end,
                    chunk_id=anchor.chunk_id,
                    source_digest=getattr(anchor, "source_digest", ""),
                ),
            )
        )

    for (doc_id, _trust_level), items in groups.items():
        if len(items) == 1:
            output_items.append(items[0])
            continue
        doc = _fetch_doc(doc_id)
        doc_text = doc.text
        ordered = sorted(
            items,
            key=lambda item: (
                int(item[1].start_char),  # type: ignore[arg-type]
                int(item[1].end_char),  # type: ignore[arg-type]
                item[0],
            ),
        )
        run_items: list[tuple[int, EvidenceChunk]] = [ordered[0]]
        run_start = int(ordered[0][1].start_char)  # type: ignore[arg-type]
        run_end = int(ordered[0][1].end_char)  # type: ignore[arg-type]

        for pos, chunk in ordered[1:]:
            next_start = int(chunk.start_char)  # type: ignore[arg-type]
            next_end = int(chunk.end_char)  # type: ignore[arg-type]
            candidate_end = max(run_end, next_end)
            if (
                next_start <= run_end + gap_limit
                and (candidate_end - run_start) <= char_limit
            ):
                run_items.append((pos, chunk))
                run_end = candidate_end
            else:
                _emit_run(run_items, run_start, run_end, doc_text)
                run_items = [(pos, chunk)]
                run_start = next_start
                run_end = next_end

        _emit_run(run_items, run_start, run_end, doc_text)

    output_items.sort(key=lambda item: item[0])
    return [chunk for _, chunk in output_items], merged_count


@dataclass
class EvidenceBundle:
    chunks: list[EvidenceChunk]
    coverage: float
    token_estimate: int
    cache_info: dict[str, str]
    candidate_ranks: dict[str, int] = field(default_factory=dict)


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
        # Only this call owns the output, even when plan steps share routing settings.
        ranks: dict[str, int] = {}
        routing_params = {**(routing_params or {}), "_candidate_ranks": ranks}
        results, cache_info = await self._retrieve(query, top_k, document_ids, routing_params, on_progress)
        chunks = self._to_chunks(results)
        if self._source_screener is not None:
            screened = self._source_screener.screen_chunks(chunks)
            dropped = len(chunks) - len(screened)
            if dropped and top_k and len(results) >= top_k and optional("screening_refill"):
                # Withheld text must not use up retrieval slots. One wider
                # call, bounded, then keep the first top_k usable chunks.
                refill_k = min(top_k * _MAX_REFILL_FACTOR, top_k + max(top_k, 2 * dropped))
                ranks.clear()
                routing_params["_first_search"] = False
                results, cache_info = await self._retrieve(query, refill_k, document_ids, routing_params, on_progress)
                screened = self._source_screener.screen_chunks(self._to_chunks(results))[:top_k]
            chunks = screened
        coverage = min(1.0, len(chunks) / top_k) if top_k else 0.0
        token_estimate = sum(len(chunk.snippet.split()) for chunk in chunks)
        return EvidenceBundle(
            chunks=chunks, coverage=coverage, token_estimate=token_estimate,
            cache_info=cache_info, candidate_ranks=ranks if chunks else {},
        )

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
            raw_chunk_id = getattr(result, "chunk_id", None)
            start_char = getattr(result, "start_char", None)
            end_char = getattr(result, "end_char", None)
            chunk_identifier = raw_chunk_id
            if not chunk_identifier:
                start_marker = start_char if start_char is not None else 0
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
                    start_char=start_char,
                    end_char=end_char,
                    chunk_id=raw_chunk_id or chunk_identifier,
                    source_digest=getattr(result, "source_digest", ""),
                )
            )
        return chunks

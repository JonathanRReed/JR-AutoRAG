"""Corpus health dashboard API.

This module implements P2.15: Ingestion & Corpus Health Dashboard
- Corpus stats: doc count, chunk count, avg chunk size, embedding status
- Dedupe detection
- Health indicators
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .retrieval import HybridRetrievalEngine

logger = logging.getLogger("autorag.corpus_health")


@dataclass
class CorpusStats:
    """Statistics about the corpus."""

    document_count: int = 0
    chunk_count: int = 0
    avg_chunk_size: int = 0
    total_tokens: int = 0
    embedding_status: str = "unknown"  # ready, building, missing
    index_status: str = "unknown"  # ready, stale, missing

    duplicate_chunks: int = 0
    failed_documents: list[str] = field(default_factory=list)
    last_updated: str | None = None

    def to_dict(self) -> dict:
        return {
            "document_count": self.document_count,
            "chunk_count": self.chunk_count,
            "avg_chunk_size": self.avg_chunk_size,
            "total_tokens": self.total_tokens,
            "embedding_status": self.embedding_status,
            "index_status": self.index_status,
            "duplicate_chunks": self.duplicate_chunks,
            "failed_documents": self.failed_documents[:10],  # Limit for API
            "failed_count": len(self.failed_documents),
            "last_updated": self.last_updated,
        }


@dataclass
class HealthCheck:
    """Result of a health check."""

    name: str
    status: str  # healthy, warning, critical
    message: str
    metric: float | int | None = None
    recommendation: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "metric": self.metric,
            "recommendation": self.recommendation,
        }


@dataclass
class CorpusHealthReport:
    """Complete corpus health report."""

    overall_status: str  # healthy, warning, critical
    stats: CorpusStats
    checks: list[HealthCheck]
    recommendations: list[str]

    @property
    def healthy_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "healthy")

    @property
    def warning_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "warning")

    @property
    def critical_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "critical")

    def to_dict(self) -> dict:
        return {
            "overall_status": self.overall_status,
            "summary": f"{self.healthy_count} healthy, {self.warning_count} warnings, {self.critical_count} critical",
            "stats": self.stats.to_dict(),
            "checks": [c.to_dict() for c in self.checks],
            "recommendations": self.recommendations[:5],
        }


class CorpusHealthChecker:
    """Check corpus health and generate recommendations."""

    def __init__(self, retrieval: HybridRetrievalEngine | None = None) -> None:
        self._retrieval = retrieval

    def get_stats(self) -> CorpusStats:
        """Get current corpus statistics."""
        stats = CorpusStats()

        if not self._retrieval:
            return stats

        # Prefer the public readiness snapshot when available: it is the
        # supported contract and avoids poking private attrs that have shifted
        # across retrieval-engine implementations.
        snapshot: dict | None = None
        if hasattr(self._retrieval, "get_readiness_snapshot"):
            try:
                snapshot = self._retrieval.get_readiness_snapshot()
            except Exception:
                snapshot = None

        if snapshot is not None:
            stats.document_count = int(snapshot.get("document_count", 0))
            stats.chunk_count = int(snapshot.get("chunk_count", 0))
            dense_ready = bool(snapshot.get("dense_ready"))
            sparse_ready = bool(snapshot.get("sparse_ready"))
            index_ready = bool(snapshot.get("index_ready"))
            if stats.chunk_count == 0:
                # An empty corpus has nothing indexed, even though the engine
                # may report index_ready=True vacuously when there are no docs.
                stats.index_status = "missing"
            elif index_ready and (dense_ready or sparse_ready):
                stats.index_status = "ready"
            else:
                stats.index_status = "stale"
            model_status = snapshot.get("model_status") or {}
            embedding_model = model_status.get("embedding_model") or {}
            stats.embedding_status = embedding_model.get("status", "unknown")
        else:
            # Fallback for engines without a readiness snapshot. The retrieval
            # engine stores chunks as list[(doc_id, Chunk)] tuples.
            chunks = getattr(self._retrieval, "_chunks", None)
            if chunks is not None:
                stats.chunk_count = len(chunks)
                sizes = [
                    len(chunk.text.split())
                    for _doc_id, chunk in chunks
                    if hasattr(chunk, "text") and chunk.text
                ]
                if sizes:
                    stats.avg_chunk_size = sum(sizes) // len(sizes)
                    stats.total_tokens = int(sum(sizes) * 1.3)  # Rough token estimate
            docs = getattr(self._retrieval, "_docs", None)
            if docs is not None and hasattr(docs, "list"):
                try:
                    stats.document_count = len(docs.list())
                except Exception:
                    pass
            embeddings = getattr(self._retrieval, "_embeddings", None)
            if embeddings is not None and len(embeddings) > 0:
                stats.index_status = "ready"
            elif stats.chunk_count > 0:
                stats.index_status = "stale"
            else:
                stats.index_status = "missing"
            if hasattr(self._retrieval, "get_model_status"):
                try:
                    model_status = self._retrieval.get_model_status()
                    stats.embedding_status = (
                        model_status.get("embedding_model", {}).get("status", "unknown")
                    )
                except Exception:
                    pass

        chunks = getattr(self._retrieval, "_chunks", None)
        if chunks:
            if stats.avg_chunk_size == 0:
                sizes = [
                    len(chunk.text.split())
                    for _doc_id, chunk in chunks
                    if hasattr(chunk, "text") and chunk.text
                ]
                if sizes:
                    stats.avg_chunk_size = sum(sizes) // len(sizes)
                    stats.total_tokens = int(sum(sizes) * 1.3)  # Rough token estimate

            seen_hashes: set[str] = set()
            duplicates = 0
            for _doc_id, chunk in chunks:
                text = getattr(chunk, "text", None)
                if not isinstance(text, str) or not text.strip():
                    continue
                normalized = " ".join(text.split()).lower()
                digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    duplicates += 1
                else:
                    seen_hashes.add(digest)
            stats.duplicate_chunks = duplicates

        docs = getattr(self._retrieval, "_docs", None)
        if docs is not None and hasattr(docs, "list"):
            try:
                doc_list = docs.list()
                failed_docs: list[str] = []
                latest_ts: str | None = None
                for doc in doc_list:
                    meta = getattr(doc, "metadata", None)
                    if not isinstance(meta, dict):
                        continue
                    if meta.get("processing_status") == "error" or meta.get("processing_error"):
                        label = getattr(doc, "title", None) or getattr(doc, "id", "unknown")
                        failed_docs.append(str(label))
                    for ts_key in ("processed_at", "updated_at", "created_at"):
                        ts_val = meta.get(ts_key)
                        if isinstance(ts_val, str) and ts_val:
                            if latest_ts is None or ts_val > latest_ts:
                                latest_ts = ts_val
                stats.failed_documents = failed_docs
                if latest_ts is not None:
                    stats.last_updated = latest_ts
                elif hasattr(docs, "_get_last_mutation"):
                    last_mut = docs._get_last_mutation()
                    if isinstance(last_mut, (int, float)) and last_mut > 0:
                        stats.last_updated = datetime.fromtimestamp(last_mut, UTC).isoformat()
            except Exception:
                pass

        return stats

    def run_checks(self) -> list[HealthCheck]:
        """Run all health checks."""
        checks = []
        stats = self.get_stats()

        if stats.document_count == 0:
            checks.append(HealthCheck(
                name="Document Count",
                status="critical",
                message="No documents loaded",
                metric=0,
                recommendation="Ingest some documents to get started",
            ))
        elif stats.document_count < 5:
            checks.append(HealthCheck(
                name="Document Count",
                status="warning",
                message=f"Only {stats.document_count} documents - small corpus",
                metric=stats.document_count,
                recommendation="Consider adding more documents for better coverage",
            ))
        else:
            checks.append(HealthCheck(
                name="Document Count",
                status="healthy",
                message=f"{stats.document_count} documents loaded",
                metric=stats.document_count,
            ))

        if stats.avg_chunk_size > 0:
            if stats.avg_chunk_size < 50:
                checks.append(HealthCheck(
                    name="Chunk Size",
                    status="warning",
                    message=f"Chunks are very small ({stats.avg_chunk_size} words avg)",
                    metric=stats.avg_chunk_size,
                    recommendation="Consider larger chunk sizes for better context",
                ))
            elif stats.avg_chunk_size > 500:
                checks.append(HealthCheck(
                    name="Chunk Size",
                    status="warning",
                    message=f"Chunks are large ({stats.avg_chunk_size} words avg)",
                    metric=stats.avg_chunk_size,
                    recommendation="Consider smaller chunks for more precise retrieval",
                ))
            else:
                checks.append(HealthCheck(
                    name="Chunk Size",
                    status="healthy",
                    message=f"Good chunk size ({stats.avg_chunk_size} words avg)",
                    metric=stats.avg_chunk_size,
                ))

        if stats.index_status == "ready":
            checks.append(HealthCheck(
                name="Vector Index",
                status="healthy",
                message="Index is ready",
            ))
        else:
            checks.append(HealthCheck(
                name="Vector Index",
                status="critical",
                message="Index not built",
                recommendation="Ingest documents to build index",
            ))

        if stats.embedding_status == "ready":
            checks.append(HealthCheck(
                name="Embedding Model",
                status="healthy",
                message="Model loaded and ready",
            ))
        elif stats.embedding_status == "missing":
            checks.append(HealthCheck(
                name="Embedding Model",
                status="critical",
                message="Embedding model not loaded",
                recommendation="Download embedding model in settings",
            ))
        else:
            checks.append(HealthCheck(
                name="Embedding Model",
                status="warning",
                message=f"Status: {stats.embedding_status}",
            ))

        if stats.failed_documents:
            checks.append(HealthCheck(
                name="Failed Documents",
                status="warning",
                message=f"{len(stats.failed_documents)} document(s) failed processing",
                metric=len(stats.failed_documents),
                recommendation="Inspect or re-ingest failed documents",
            ))

        if stats.duplicate_chunks > 0 and stats.chunk_count > 0:
            dup_ratio = stats.duplicate_chunks / stats.chunk_count
            if dup_ratio > 0.2:
                checks.append(HealthCheck(
                    name="Duplicate Chunks",
                    status="warning",
                    message=f"{stats.duplicate_chunks} duplicate chunks ({dup_ratio:.0%})",
                    metric=stats.duplicate_chunks,
                    recommendation="Remove duplicate documents to improve retrieval diversity",
                ))

        return checks

    def generate_report(self) -> CorpusHealthReport:
        """Generate complete health report."""
        stats = self.get_stats()
        checks = self.run_checks()

        if any(c.status == "critical" for c in checks):
            overall_status = "critical"
        elif any(c.status == "warning" for c in checks):
            overall_status = "warning"
        else:
            overall_status = "healthy"

        recommendations = [
            c.recommendation for c in checks
            if c.recommendation is not None
        ]

        return CorpusHealthReport(
            overall_status=overall_status,
            stats=stats,
            checks=checks,
            recommendations=recommendations,
        )


_health_checker: CorpusHealthChecker | None = None


def get_corpus_health_checker(
    retrieval: HybridRetrievalEngine | None = None,
) -> CorpusHealthChecker:
    """Get or create global health checker."""
    global _health_checker
    if _health_checker is None or retrieval is not None:
        _health_checker = CorpusHealthChecker(retrieval)
    return _health_checker


def forget_corpus_health_checker() -> None:
    """Drop the shared checker, which holds on to an engine."""
    global _health_checker
    _health_checker = None


__all__ = [
    "CorpusStats",
    "HealthCheck",
    "CorpusHealthReport",
    "CorpusHealthChecker",
    "forget_corpus_health_checker",
    "get_corpus_health_checker",
]

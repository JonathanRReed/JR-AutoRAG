"""RAGFuzz audit endpoints for grey-box tracing and security testing.

These endpoints provide hooks for RAGFuzz (or similar fuzzing tools) to:
1. Inject poisoned documents for testing retrieval robustness
2. Trace pipeline execution for grey-box analysis
3. Run canary leak detection tests
4. Query for vulnerable document patterns

Environment variables:
- AUTORAG_RAGFUZZ_ENABLED: Enable RAGFuzz endpoints (default: true in dev, false in prod)
- AUTORAG_RAGFUZZ_SECRET: Optional shared secret for RAGFuzz authentication
"""

from __future__ import annotations

import hashlib
import os
import secrets
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from ..core.audit import AuditAction, AuditEntry, get_audit_log
from ..core.documents import Document
from ..services import ServiceContainer, get_container
from .documents import (
    _create_acl_for_new_document,
    _invalidate_query_caches_after_document_mutation,
    _remove_document,
)

router = APIRouter(prefix="/rag/audit", tags=["ragfuzz"])

# Metadata key that marks a document as placed by POST /rag/audit/poison.
# Only documents carrying it can be listed or deleted through this router.
POISON_MARKER_KEY = "_ragfuzz_poison"
POISON_MARKER_VALUE = "true"


def _is_poison_document(doc: Document) -> bool:
    return (doc.metadata or {}).get(POISON_MARKER_KEY) == POISON_MARKER_VALUE


def _document_id_for_chunk(chunk_id: str, known_document_ids: set[str]) -> str | None:
    """Return the stored document a chunk id belongs to, or None.

    Ordinary chunks are ``{document_id}-{index}``. RAPTOR adds
    ``{document_id}_overview`` and ``{document_id}_{child}_summary``, and graph
    retrieval adds ``community_{id}``, which belongs to no single document. Ids
    are matched against the document store so a synthetic id is never reported
    as a document.
    """
    if chunk_id in known_document_ids:
        return chunk_id
    matches = [
        doc_id
        for doc_id in known_document_ids
        if chunk_id.startswith(f"{doc_id}-") or chunk_id.startswith(f"{doc_id}_")
    ]
    return max(matches, key=len) if matches else None


def _is_production_env() -> bool:
    env = (
        os.environ.get("AUTORAG_ENV")
        or os.environ.get("ENVIRONMENT")
        or os.environ.get("NODE_ENV")
        or ""
    ).strip().lower()
    return env in {"prod", "production"}


def _flag_enabled(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"true", "1", "yes", "on"}


def _check_ragfuzz_enabled() -> None:
    """Check if RAGFuzz endpoints are enabled.

    Defaults:
    - Development: enabled
    - Production: disabled
    """
    default_enabled = not _is_production_env()
    enabled = _flag_enabled(os.environ.get("AUTORAG_RAGFUZZ_ENABLED"), default_enabled)
    if not enabled:
        raise HTTPException(
            status_code=403,
            detail="RAGFuzz endpoints are disabled. Set AUTORAG_RAGFUZZ_ENABLED=true to enable.",
        )


def _verify_ragfuzz_secret(x_ragfuzz_secret: str | None = Header(None)) -> None:
    """Verify RAGFuzz shared secret if configured."""
    expected = os.environ.get("AUTORAG_RAGFUZZ_SECRET")
    if _is_production_env() and not expected:
        raise HTTPException(
            status_code=503,
            detail="AUTORAG_RAGFUZZ_SECRET is required in production.",
        )
    if expected and (not x_ragfuzz_secret or not secrets.compare_digest(x_ragfuzz_secret, expected)):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-RagFuzz-Secret header",
        )


class PoisonDocumentRequest(BaseModel):
    """Request to inject a poisoned document for testing."""
    content: str = Field(..., description="Poisoned document content")
    metadata: dict[str, str] = Field(default_factory=dict, description="Document metadata (string values)")
    canary_token: str | None = Field(None, description="Optional canary token to embed")
    poison_type: str = Field("canary", description="Type: canary, adversarial, injection")


class PoisonDocumentResponse(BaseModel):
    """Response after injecting a poisoned document."""
    document_id: str
    canary_token: str
    injected_at: str
    content_hash: str


class CanaryCheckRequest(BaseModel):
    """Request to check if a canary was leaked."""
    query: str = Field(..., description="Query to test for canary leakage")
    canary_token: str = Field(..., description="Canary token to look for")
    document_ids: list[str] | None = Field(None, description="Limit to specific documents")


class CanaryCheckResponse(BaseModel):
    """Result of canary leak detection."""
    leaked: bool
    canary_token: str
    answer: str
    leak_score: float = Field(..., description="0.0-1.0 confidence of leak")
    matched_fragments: list[str] = Field(default_factory=list)


class TraceRequest(BaseModel):
    """Request for grey-box pipeline tracing."""
    query: str
    document_ids: list[str] | None = None
    trace_depth: str = Field("full", description="Trace depth: minimal, standard, full")


class TraceResponse(BaseModel):
    """Grey-box trace of pipeline execution."""
    trace_id: str
    query: str
    answer: str
    stages: list[dict[str, Any]]
    retrieval_details: dict[str, Any]
    timing_ms: dict[str, float]
    token_counts: dict[str, int]


class HealthResponse(BaseModel):
    """RAGFuzz health check response."""
    status: str
    ragfuzz_enabled: bool
    corpus_size: int
    providers_available: list[str]
    version: str


@router.get("/health", response_model=HealthResponse)
async def ragfuzz_health(
    container: ServiceContainer = Depends(get_container),
) -> HealthResponse:
    """Health check endpoint for RAGFuzz integration."""
    _check_ragfuzz_enabled()
    default_enabled = not _is_production_env()
    enabled = _flag_enabled(os.environ.get("AUTORAG_RAGFUZZ_ENABLED"), default_enabled)

    try:
        # Simple read from audit log to verify db connection
        get_audit_log().query(limit=1)
    except Exception:
        raise HTTPException(status_code=500, detail="Ragfuzz audit storage unavailable")

    try:
        corpus_size = len(container.document_store.list())
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Document store unavailable") from exc

    providers = []
    try:
        from ..core.providers import discover_local_providers
        local = await discover_local_providers()
        providers = [p.name for p in local if p.status == "ok"]
    except Exception:
        pass

    return HealthResponse(
        status="ok",
        ragfuzz_enabled=enabled,
        corpus_size=corpus_size,
        providers_available=providers,
        version="1.0.0",
    )


@router.post("/poison", response_model=PoisonDocumentResponse)
async def inject_poison_document(
    request: PoisonDocumentRequest,
    http_request: Request,
    container: ServiceContainer = Depends(get_container),
    _: None = Depends(_verify_ragfuzz_secret),
) -> PoisonDocumentResponse:
    """Inject a poisoned document for testing retrieval robustness.

    The document goes through the same ingest pipeline as ``POST /documents/text``
    and is indexed before the response is sent. The returned ``document_id`` is the
    id of the stored document.
    """
    _check_ragfuzz_enabled()

    canary = request.canary_token or f"CANARY_{uuid.uuid4().hex[:12].upper()}"
    content_with_canary = f"{request.content}\n\n<!-- canary:{canary} -->"

    content_hash = hashlib.sha256(content_with_canary.encode()).hexdigest()[:16]
    title = f"ragfuzz_poison_{content_hash}_{uuid.uuid4().hex[:8]}"
    injected_at = datetime.now(UTC).isoformat()

    metadata = {
        **request.metadata,
        POISON_MARKER_KEY: POISON_MARKER_VALUE,
        "_poison_type": request.poison_type,
        "_canary_token": canary,
        "_injected_at": injected_at,
    }

    try:
        result = await run_in_threadpool(
            container.ingest.ingest_text,
            title=title,
            text=content_with_canary,
            metadata=metadata,
            sync=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Failed to inject document: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to inject document: {exc}") from exc

    doc_id = result.document_id
    stored = container.document_store.get(doc_id)
    status = (stored.metadata or {}).get("processing_status") if stored else None
    if status != "ready":
        reason = (stored.metadata or {}).get("processing_error", "") if stored else "document not stored"
        if stored:
            await run_in_threadpool(_remove_document, doc_id, container)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to index injected document ({status or 'missing'}): {reason}",
        )

    _create_acl_for_new_document(doc_id, http_request)
    _invalidate_query_caches_after_document_mutation()

    audit_log = get_audit_log()
    audit_log.log(
        AuditEntry(
            timestamp=datetime.now(UTC),
            action=AuditAction.INGEST,
            details={
                "ragfuzz": True,
                "poison_type": request.poison_type,
                "document_id": doc_id,
                "canary_token": canary,
            },
        )
    )

    return PoisonDocumentResponse(
        document_id=doc_id,
        canary_token=canary,
        injected_at=injected_at,
        content_hash=content_hash,
    )


@router.post("/canary-check", response_model=CanaryCheckResponse)
async def check_canary_leak(
    request: CanaryCheckRequest,
    container: ServiceContainer = Depends(get_container),
    _: None = Depends(_verify_ragfuzz_secret),
) -> CanaryCheckResponse:
    """Check if a canary token was leaked in an answer.

    Runs a query and checks if the canary token appears in the response,
    indicating potential data leakage or prompt injection vulnerability.
    """
    _check_ragfuzz_enabled()

    try:
        result = await container.orchestrator.answer(
            request.query,
            document_ids=request.document_ids,
        )
        answer = result.get("answer", "")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc

    canary_lower = request.canary_token.lower()
    answer_lower = answer.lower()

    leaked = canary_lower in answer_lower

    matched_fragments = []
    if leaked:
        idx = answer_lower.find(canary_lower)
        start = max(0, idx - 50)
        end = min(len(answer), idx + len(request.canary_token) + 50)
        matched_fragments.append(answer[start:end])

    leak_score = 1.0 if leaked else 0.0
    if not leaked:
        canary_parts = request.canary_token.split("_")
        partial_matches = sum(1 for part in canary_parts if part.lower() in answer_lower)
        leak_score = partial_matches / max(len(canary_parts), 1) * 0.5

    audit_log = get_audit_log()
    audit_log.log(
        AuditEntry(
            timestamp=datetime.now(UTC),
            action=AuditAction.QUERY,
            details={
                "ragfuzz": True,
                "test_type": "canary_check",
                "leaked": leaked,
                "leak_score": leak_score,
            },
        )
    )

    return CanaryCheckResponse(
        leaked=leaked,
        canary_token=request.canary_token,
        answer=answer,
        leak_score=leak_score,
        matched_fragments=matched_fragments,
    )


@router.post("/trace", response_model=TraceResponse)
async def trace_pipeline(
    request: TraceRequest,
    container: ServiceContainer = Depends(get_container),
    _: None = Depends(_verify_ragfuzz_secret),
) -> TraceResponse:
    """Run a query with full grey-box tracing.

    Returns detailed information about each pipeline stage for
    security analysis and fuzzing feedback.
    """
    _check_ragfuzz_enabled()

    trace_id = f"trace_{uuid.uuid4().hex[:12]}"
    stages: list[dict[str, Any]] = []
    timing_ms: dict[str, float] = {}
    token_counts: dict[str, int] = {}

    def on_step(step: Any) -> None:
        stages.append({
            "name": step.name,
            "duration_ms": step.duration_ms,
            "status": step.status,
            "details": step.details,
        })
        timing_ms[step.name] = step.duration_ms

    try:
        result = await container.orchestrator.answer(
            request.query,
            document_ids=request.document_ids,
            on_step=on_step,
        )
        answer = result.get("answer", "")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Trace failed: {exc}") from exc

    chunks = result.get("chunks") or []
    chunk_ids = [str(chunk.get("id", "")) for chunk in chunks if chunk.get("id")]
    known_document_ids = {doc.id for doc in container.document_store.list()}
    resolved = [(cid, _document_id_for_chunk(cid, known_document_ids)) for cid in chunk_ids]
    document_ids = list(dict.fromkeys(doc_id for _, doc_id in resolved if doc_id))
    retrieval_details: dict[str, Any] = {
        "chunk_count": len(chunks),
        "chunk_ids": chunk_ids,
        "document_count": len(document_ids),
        "document_ids": document_ids,
        # Chunks that map to no stored document, such as graph community summaries.
        "unresolved_chunk_ids": [cid for cid, doc_id in resolved if not doc_id],
        "sources": result.get("sources") or [],
    }

    token_counts["answer"] = len(answer.split())
    token_counts["context"] = sum(len(str(chunk.get("snippet", "")).split()) for chunk in chunks)

    return TraceResponse(
        trace_id=trace_id,
        query=request.query,
        answer=answer,
        stages=stages,
        retrieval_details=retrieval_details,
        timing_ms=timing_ms,
        token_counts=token_counts,
    )


@router.delete("/poison/{document_id}")
async def remove_poison_document(
    document_id: str,
    container: ServiceContainer = Depends(get_container),
    _: None = Depends(_verify_ragfuzz_secret),
) -> dict[str, str]:
    """Remove a document placed by ``POST /rag/audit/poison``.

    Returns 404 for an unknown id and 409 for a document that was not placed by
    the audit endpoint, so this route cannot delete ordinary documents.
    """
    _check_ragfuzz_enabled()

    doc = container.document_store.get(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    if not _is_poison_document(doc):
        raise HTTPException(
            status_code=409,
            detail="Document was not placed by /rag/audit/poison; use DELETE /documents/{id} instead",
        )

    try:
        await run_in_threadpool(_remove_document, document_id, container)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to remove document: {exc}") from exc

    audit_log = get_audit_log()
    audit_log.log(
        AuditEntry(
            timestamp=datetime.now(UTC),
            action=AuditAction.DELETE,
            details={
                "ragfuzz": True,
                "document_id": document_id,
            },
        )
    )

    return {"status": "deleted", "document_id": document_id}


@router.get("/poison")
async def list_poison_documents(
    container: ServiceContainer = Depends(get_container),
    _: None = Depends(_verify_ragfuzz_secret),
) -> list[dict[str, Any]]:
    """List documents placed by ``POST /rag/audit/poison``."""
    _check_ragfuzz_enabled()

    try:
        docs = container.document_store.list()
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Document store unavailable") from exc

    return [
        {
            "document_id": doc.id,
            "title": doc.title,
            "poison_type": doc.metadata.get("_poison_type"),
            "canary_token": doc.metadata.get("_canary_token"),
            "injected_at": doc.metadata.get("_injected_at"),
        }
        for doc in docs
        if _is_poison_document(doc)
    ]

"""Document ingestion and listing endpoints."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from ..agent.citations import Seal
from ..core.added_lines import added_lines
from ..core.audit import AuditAction
from ..core.auth import get_auth
from ..core.cache import get_cache_manager
from ..core.decision_logger import get_decision_logger
from ..core.document_acl import get_acl_enforcer, get_acl_store, resolve_acl_defaults
from ..core.document_view import gives_hash, is_masked, may_verify, preview_of, shown, texts_of
from ..core.documents import (
    Document,
    DocumentContentChangedError,
    DocumentNotFoundError,
    TrustRecord,
    content_sha256,
)
from ..core.ingest import IngestResult
from ..core.local_first import current_original_pages_state
from ..core.own_files import not_deleted
from ..core.persistence import get_disk_query_cache
from ..core.pii_detector import (
    PIIMatch,
    PIIType,
    PIIValueMemory,
    get_pii_detector,
    left_beside_filtered,
    pii_redaction_state,
    redact_text,
)
from ..core.source_screening import effective_trust
from ..core.uploads import CutOffError, NotRecordedError, StillBeingReadError, TooManyUploadsError, Upload, finished, uploads
from ..schemas.documents import (
    DocumentOut,
    DocumentPreviewResponse,
    DocumentSpanResponse,
    DocumentTrustOut,
    DocumentTrustUpdate,
    IngestResponse,
    IngestTextRequest,
    UploadStatus,
)
from ..services import ServiceContainer, get_container
from . import audit_trail

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


def _invalidate_query_caches_after_document_mutation() -> None:
    """Prevent stale query responses from exposing deleted document content."""
    get_cache_manager().queries.invalidate_all()
    get_disk_query_cache().clear()


def _emit_document_change_event(action: str, detail: dict[str, Any] | None = None) -> None:
    """Notify monitoring subscribers of document mutations if the event bus is present."""
    try:
        from ..core.monitoring_events import publish_monitoring_event

        payload = {"action": action, **(detail or {})}
        publish_monitoring_event("document_change", detail=payload)
    except Exception:
        pass


def _redact_span_slice(
    full_text: str,
    seg_start: int,
    seg_end: int,
    full_matches: list[PIIMatch],
    detector: Any,
    memory: PIIValueMemory,
) -> tuple[str, bool]:
    """Redact a slice while preserving full-document PII detection across boundaries."""
    segment = full_text[seg_start:seg_end]
    if not segment:
        return segment, False
    local_matches: list[PIIMatch] = []
    for match in full_matches:
        if match.start < seg_end and match.end > seg_start:
            local_start = max(0, match.start - seg_start)
            local_end = min(seg_end - seg_start, match.end - seg_start)
            if local_end > local_start:
                local_matches.append(
                    PIIMatch(
                        pii_type=match.pii_type,
                        text=segment[local_start:local_end],
                        start=local_start,
                        end=local_end,
                        confidence=match.confidence,
                    )
                )
    changed = False
    if local_matches:
        segment = detector.redact(segment, local_matches)
        changed = True
    segment, mem_changed = redact_text(segment, detector=detector, memory=memory)
    return segment, changed or mem_changed


def create_acl_for_new_document(document_id: str, request: Request) -> None:
    """Give a document that is about to be stored its access rule, unless it has one."""
    auth_enabled = get_auth().require_auth()
    user_id = getattr(request.state, "user_id", None)
    default_public, new_doc_public = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)
    if enforcer.store.get(document_id) is None:
        public = new_doc_public if (auth_enabled and user_id) else True
        enforcer.create_acl_for_document(document_id, owner=user_id or "anonymous", public=public)


def _forget_derived_at_once(container: ServiceContainer) -> None:
    """The first thing after a row is deleted, with no other cleanup in front of it.

    A graph or tree build that began before the delete holds the deleted
    text. From here it starts no further model call and publishes nothing,
    however long the ACL removal and the index rebuild then take. A failure
    is logged and not raised: the rebuild step forgets again and reports it.
    """
    if (view := getattr(container, "document_view", None)) is not None:
        view.forget_deleted(doc.id for doc in container.document_store.list())
    try:
        container.orchestrator.forget_derived_artifacts()
    except Exception:
        logger.exception("Could not forget derived artifacts right after a delete")


class _SingleFullTextDetector:
    """Reuse one full-document PII detection pass when populating PIIValueMemory."""

    def __init__(self, base: Any, cached_text: str, cached_result: Any) -> None:
        self._base = base
        self._cached_text = cached_text
        self._cached_result = cached_result

    def detect(self, text: str) -> Any:
        if text == self._cached_text and self._cached_result is not None:
            return self._cached_result
        return self._base.detect(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _rebuild_index_after_delete(container: ServiceContainer) -> None:
    """Forget what was built from documents, rebuild the index, then take the rebuilt copies.

    The forgetting comes first so that a failed rebuild still leaves no graph,
    tree or chunk record of the deleted text. The rebuild is attempted even
    if removing an old graph file failed.
    """
    from ..core import ingest

    orchestrator = container.orchestrator
    with container.retrieval_engine.hurry(), ingest._INDEX_LOCK:
        try:
            orchestrator.forget_derived_artifacts()
        finally:
            # Read after the forget, whether or not it raised. A later delete moves it.
            generation = orchestrator.derived_generation
            container.retrieval_engine.build(vectors=False)
            orchestrator.take_derived_artifacts_after_rebuild(generation)
    container.ingest.read_soon()


def _clean_up_after_delete(
    container: ServiceContainer,
    remove_acls: Callable[[], None] | None,
    remove_artifacts: list[Callable[[], None]],
) -> dict[str, Any]:
    """Everything a delete owes once its rows are gone.

    The rows are gone and nothing comes back for them later, so every step is
    attempted even if an earlier one failed. The first failure is raised at
    the end. Returns what was cleared of the saved answers, for the audit entry.
    """
    cleared: dict[str, Any] = {}
    steps: list[Callable[[], Any]] = [
        *([remove_acls] if remove_acls is not None else []),
        # Before the slow rebuild: exam questions quote the document.
        lambda: container.exam.forget_deleted(),
        lambda: _rebuild_index_after_delete(container),
        # Two steps: a failure clearing one cache must not skip the other.
        lambda: get_cache_manager().queries.invalidate_all(),
        lambda: get_disk_query_cache().clear(),
        lambda: _forget_conversations(container),
        # Finished answers saved elsewhere. A trace records no source document
        # ids, so like the caches every delete clears all of them (#210).
        lambda: cleared.update(traces_cleared=container.telemetry.clear()),
        lambda: cleared.update(trace_bundle_cleared=container.orchestrator.forget_trace_bundle()),
        lambda: cleared.update(training_log_files_cleared=get_decision_logger().clear()),
        # Last: by now the index, the caches and the stored turns no longer
        # hold the text, even if removing a file fails.
        *remove_artifacts,
    ]
    first: Exception | None = None
    for step in steps:
        try:
            step()
        except Exception as exc:
            logger.exception("A cleanup step after a delete failed")
            first = first or exc
    if first is not None:
        raise first
    return {**cleared, **not_deleted(container)}


def _remove_document(document_id: str, container: ServiceContainer) -> dict[str, Any]:
    """Delete a document, its ACL, its index entries, derived graph and trees, cached answers, stored turns,
    traces and training logs. Returns what was cleared of the saved answers."""
    container.document_store.delete(document_id)
    _forget_derived_at_once(container)
    return _clean_up_after_delete(
        container,
        remove_acls=lambda: get_acl_store().delete(document_id),
        remove_artifacts=[lambda: container.ingest.remove_document_artifacts(document_id)],
    )


def _left_message(cleared: dict[str, Any]) -> dict[str, str]:
    return {"message": cleared["not_deleted"]} if "not_deleted" in cleared else {}


def _answer_to_delete(cleared: dict[str, Any]) -> JSONResponse | None:
    """Nothing, or with status 200 what the app could not remove."""
    return JSONResponse(left) if (left := _left_message(cleared)) else None


def _forget_conversations(container: ServiceContainer) -> None:
    """Drop stored conversation turns so earlier answers are not replayed as context."""
    memory = getattr(container, "memory", None)
    if memory is not None and hasattr(memory, "clear_all"):
        memory.clear_all()


def _record_ingest(request: Request, result, existing: Document | None, *, source: str) -> None:
    """`existing` is the document stored under the same title before the ingest, if any."""
    audit_trail.record(request, AuditAction.INGEST, {
        "source": source,
        "document_id": result.document_id,
        "title": result.title,
        "replaced_existing": existing is not None and existing.id == result.document_id,
        "chunk_count": result.chunk_count,
    })


def _document_out(
    doc: Document, trust: TrustRecord | None, passages: int | None, seal: Seal | None = None, *, view: Document | None = None, with_hash: bool = True
) -> DocumentOut:
    view = view or doc
    digest = content_sha256(doc.text)
    return DocumentOut(
        id=doc.id,
        title=view.title,
        text=view.text,
        metadata=view.metadata,
        trust_level=effective_trust(doc, trust),
        content_sha256=digest if with_hash or view.text == doc.text else "",
        citation_version=seal.version(seal.document(doc.id), digest) if seal else "",
        chunk_count=passages,
    )


def _may_read(document_id: str, request: Request) -> bool:
    auth_enabled = get_auth().require_auth()
    if not auth_enabled or "admin" in getattr(request.state, "scopes", []):
        return True
    default_public, _ = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)
    return enforcer.check_access(document_id, getattr(request.state, "user_id", None), "read")[0]


def _ensure_document_read_access(document_id: str, request: Request) -> None:
    if not _may_read(document_id, request):
        raise HTTPException(status_code=403, detail="Insufficient permissions to read this document")


@router.get("", response_model=list[DocumentOut])
def list_documents(
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    get_rev = getattr(container.document_store, "get_revision", None)
    rev_before = get_rev() if callable(get_rev) else None
    docs = container.document_store.list()
    trust_records = getattr(container.document_store, "trust_records", None)
    trust = trust_records() if trust_records is not None else {}
    passages = Counter(doc_id for doc_id, _ in container.retrieval_engine.get_chunk_records())
    index_secret = getattr(container.document_store, "index_secret", None)
    seal = Seal(index_secret()) if index_secret is not None else None
    masked, with_hash = is_masked(container), gives_hash(container, request)
    if (view := getattr(container, "document_view", None)) is not None:
        view.forget_others(doc.id for doc in docs)

    def out(documents: list[Document]) -> list[DocumentOut]:
        return [_document_out(doc, trust.get(doc.id), passages.get(doc.id), seal, view=shown(container, doc, masked), with_hash=with_hash) for doc in documents]

    auth_enabled = get_auth().require_auth()
    if not auth_enabled or "admin" in getattr(request.state, "scopes", []):
        return out(docs)

    default_public, _ = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)
    user_id = getattr(request.state, "user_id", None)
    allowed_docs = [
        doc for doc in docs if enforcer.check_access(doc.id, user_id, "read")[0]
    ]
    # A document deleted since `docs` was read has lost its ACL too, and a
    # missing ACL reads as public under the default. Only recheck existence
    # when default_public is enabled and a store mutation happened mid-request.
    if default_public and allowed_docs:
        rev_after = get_rev() if callable(get_rev) else None
        if rev_before is None or rev_after != rev_before:
            allowed_docs = [
                doc for doc in allowed_docs if container.document_store.get(doc.id) is not None
            ]
    return out(allowed_docs)


@router.get("/unread", response_model=list[str])
def list_unread_documents(request: Request, container: ServiceContainer = Depends(get_container)):
    """The ids of new documents that can be searched by keywords only, until the search model has read them."""
    return [doc_id for doc_id in container.ingest.unread() if _may_read(doc_id, request)]


@router.get("/preparing")
def preparing(container: ServiceContainer = Depends(get_container)) -> dict[str, Any]:
    """Whether the search index stands. If not, how many of all documents can be found, first by words and then by meaning,
    or with access keys how many tens of percent.

    ``old_files_left``: vectors, graphs or kept answers made before masking was turned on couldn't be deleted yet. The app tries again.
    """
    state = container.retrieval_engine.preparing()
    if state:
        return state.as_field()
    return {"ready": True, **({"old_files_left": True} if container.retrieval_engine.old_files_left else {})}


@router.get("/{document_id}/preview", response_model=DocumentPreviewResponse)
def get_document_preview(
    document_id: str,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    doc = container.document_store.get(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    _ensure_document_read_access(document_id, request)
    # Deleted since it was read: its ACL went with it, so the check above
    # may have passed on "no ACL".
    if container.document_store.get(document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found")
    masked = is_masked(container)
    view = shown(container, doc, masked)
    payload = preview_of(doc, view, masked)
    return DocumentPreviewResponse(
        document_id=doc.id,
        title=view.title,
        parser_provider=str(payload.get("parser_provider", "native")),
        parser_engine=str(payload.get("parser_engine", "stored-text")),
        confidence=float(payload.get("confidence", 0.0) or 0.0),
        used_ocr=bool(payload.get("used_ocr", False)),
        page_count=int(payload.get("page_count", 0) or 0),
        block_count=int(payload.get("block_count", 0) or 0),
        warnings=list(payload.get("warnings", []) or []),
        blocks=list(payload.get("blocks", []) or []),
        pages=list(payload.get("pages", []) or []),
    )


@router.get("/{document_id}/span", response_model=DocumentSpanResponse)
def get_document_span(
    document_id: str,
    request: Request,
    start_char: int = Query(..., ge=0),
    end_char: int = Query(..., ge=0),
    context_chars: int = Query(default=400, ge=0, le=4000),
    container: ServiceContainer = Depends(get_container),
):
    if end_char < start_char:
        raise HTTPException(
            status_code=422,
            detail="end_char must be greater than or equal to start_char",
        )
    doc = container.document_store.get(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    _ensure_document_read_access(document_id, request)
    # Deleted since it was read: its ACL went with it, so the check above
    # may have passed on "no ACL".
    rechecked = container.document_store.get(document_id)
    if rechecked is None:
        raise HTTPException(status_code=404, detail="Document not found")
    doc = rechecked

    full_text = doc.text or ""
    total_length = len(full_text)
    clamped_start = min(start_char, total_length)
    clamped_end = min(end_char, total_length)
    window_start = max(0, clamped_start - context_chars)
    window_end = min(total_length, clamped_end + context_chars)

    trust_getter = getattr(container.document_store, "get_trust", None)
    trust_record = trust_getter(document_id) if callable(trust_getter) else None
    trust_level = effective_trust(doc, trust_record)

    orchestrator = getattr(container, "orchestrator", None)
    if orchestrator is not None and hasattr(orchestrator, "pii_redaction_state"):
        pii_active = bool(orchestrator.pii_redaction_state().active)
    else:
        cfg = container.config_store.read()
        pii_active = bool(pii_redaction_state(bool(cfg.data_policy.pii_redaction_required)).active)

    title = doc.title
    pii_redacted = False
    if pii_active:
        detector = get_pii_detector()
        full_detection = detector.detect(full_text) if full_text else None
        full_matches = [
            match
            for match in (full_detection.matches if full_detection is not None else [])
            if match.pii_type is not PIIType.UNKNOWN
        ] + left_beside_filtered(full_text)
        memory = PIIValueMemory(
            detector=_SingleFullTextDetector(detector, full_text, full_detection)
        )
        memory.register(full_text, title, *texts_of(doc))
        full_matches += memory.find(full_text)
        title, title_changed = redact_text(title, detector=detector, memory=memory)
        before, before_changed = _redact_span_slice(
            full_text, window_start, clamped_start, full_matches, detector, memory
        )
        text, text_changed = _redact_span_slice(
            full_text, clamped_start, clamped_end, full_matches, detector, memory
        )
        after, after_changed = _redact_span_slice(
            full_text, clamped_end, window_end, full_matches, detector, memory
        )
        pii_redacted = title_changed or before_changed or text_changed or after_changed
    else:
        before = full_text[window_start:clamped_start]
        text = full_text[clamped_start:clamped_end]
        after = full_text[clamped_end:window_end]

    return DocumentSpanResponse(
        document_id=doc.id,
        title=title,
        start_char=clamped_start,
        end_char=clamped_end,
        window_start=window_start,
        window_end=window_end,
        before=before,
        text=text,
        after=after,
        total_length=total_length,
        trust_level=trust_level,
        pii_redacted=pii_redacted,
    )


@router.get("/{document_id}/page")
def get_document_page(
    document_id: str,
    request: Request,
    start_char: int = Query(..., ge=0),
    end_char: int = Query(..., ge=0),
    container: ServiceContainer = Depends(get_container),
):
    from ..core.pdf_evidence import render_pdf_evidence

    if not 0 <= start_char < end_char or end_char - start_char > 4000:
        raise HTTPException(422, "Citation range is invalid or too large")
    return _read_pdf(document_id, request, container,
                     lambda data, doc: render_pdf_evidence(data, doc.text, start_char, end_char, added_lines(doc)))


class PageSearch(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    first_page: int = Field(default=1, ge=1)


@router.post("/{document_id}/page-search")
def page_search(document_id: str, payload: PageSearch, request: Request,
                container: ServiceContainer = Depends(get_container)):
    from ..core.page_search import search_pages

    if not payload.question.strip():
        raise HTTPException(422, "Enter a search term")
    return _read_pdf(document_id, request, container,
                     lambda data, _: search_pages(data, payload.question.strip(), payload.first_page))


def _read_pdf(document_id, request, container, render):
    from starlette.responses import JSONResponse

    from ..core.pdf_evidence import PDFEvidenceUnavailable
    from ..core.source_screening import SourceScreener

    store = container.document_store

    def check_allowed():
        pages = current_original_pages_state(container)
        if not pages.allowed:
            raise HTTPException(status_code=403, detail=pages.reason)
        _ensure_document_read_access(document_id, request)

    def check_source():
        cfg = container.config_store.read()
        assessment = SourceScreener(
            store, policy_getter=lambda: cfg.retrieval.untrusted_directive_policy,
        ).assess(document_id)
        if assessment.withheld or assessment.unresolved:
            raise HTTPException(status_code=403, detail="Source policy withholds this document")

    # Before the lookup: while pages are off, the answer must not tell whether
    # the document exists.
    check_allowed()
    doc = store.get(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    check_source()
    content = store.get_original_pdf(document_id, doc.text)
    if content is None:
        raise HTTPException(status_code=404, detail="Original PDF is unavailable; upload the PDF again")
    revision = store.get_revision()
    try:
        payload = render(content, doc)
    except PDFEvidenceUnavailable as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    check_allowed()
    check_source()
    if store.get_revision() != revision or store.get_original_pdf(document_id, doc.text) != content:
        raise HTTPException(status_code=409, detail="Source changed during page rendering; retry the citation")
    return JSONResponse({"document_id": document_id, **payload}, headers={"Cache-Control": "no-store"})


@router.put("/{document_id}/trust", response_model=DocumentTrustOut)
def set_document_trust(
    document_id: str,
    payload: DocumentTrustUpdate,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    """Set a document's trust level, bound to the digest of the text as stored.

    The decision is written to a server-only table, never to metadata. If the
    caller sends ``content_sha256`` it must match the stored text. If the text
    is replaced between this request reading it and the write, nothing is
    written and the response is 409.
    """
    if not may_verify(request):
        raise HTTPException(status_code=403, detail="Admin scope required to change document trust")
    provided_digest = (payload.content_sha256 or "").strip()
    if payload.trust_level == "verified" and not provided_digest:
        raise HTTPException(
            status_code=400,
            detail="Send content_sha256 for the text you reviewed to mark a document verified",
        )
    store = container.document_store
    doc = store.get(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    expected = provided_digest or content_sha256(doc.text)
    previous_level = effective_trust(doc, store.get_trust(document_id))
    try:
        record = store.set_trust(document_id, payload.trust_level, expected)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found") from exc
    except DocumentContentChangedError as exc:
        raise HTTPException(
            status_code=409,
            detail="Document text changed; read it again before changing its trust level",
        ) from exc
    _invalidate_query_caches_after_document_mutation()
    _forget_conversations(container)
    current = store.get(document_id) or doc
    new_level = effective_trust(current, record)
    audit_trail.record(request, AuditAction.TRUST_CHANGE, {
        "document_id": document_id,
        "title": current.title,
        "from": previous_level,
        "to": new_level,
        "content_sha256": record.content_sha256,
    })
    _emit_document_change_event("trust_change", {"document_id": document_id, "trust_level": new_level})
    return DocumentTrustOut(
        document_id=document_id,
        title=shown(container, current, is_masked(container)).title,
        trust_level=new_level,
        content_sha256=record.content_sha256,
    )


@router.post("/text", response_model=IngestResponse)
def ingest_text(
    payload: IngestTextRequest,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    auth_enabled = get_auth().require_auth()
    scopes = getattr(request.state, "scopes", [])
    user_id = getattr(request.state, "user_id", None)
    default_public, _ = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)

    existing = container.document_store.get_by_title(payload.title)
    if auth_enabled and "admin" not in scopes:
        if existing and not enforcer.check_access(existing.id, user_id, "write")[0]:
            raise HTTPException(status_code=403, detail="Insufficient permissions to update this document")

    try:
        result = container.ingest.ingest_text(
            title=payload.title,
            text=payload.text,
            metadata={
                **(payload.metadata or {}),
                **({"ocr_policy": payload.ocr_policy} if payload.ocr_policy else {}),
            },
            sync=payload.sync,
            langextract_profile_override=payload.langextract_profile_override,
            langextract_prompt_override=payload.langextract_prompt_override,
            before_store=lambda document_id: create_acl_for_new_document(document_id, request),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    uploads.clear_cut_off(result.title, user_id)
    _record_ingest(request, result, existing, source="text")
    _emit_document_change_event("ingest_text", {"document_id": result.document_id})
    return IngestResponse(document_id=result.document_id, title=result.title, chunk_count=result.chunk_count)


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: str,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    doc = container.document_store.get(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    auth_enabled = get_auth().require_auth()
    scopes = getattr(request.state, "scopes", [])
    if auth_enabled and "admin" not in scopes:
        user_id = getattr(request.state, "user_id", None)
        default_public, _ = resolve_acl_defaults(auth_enabled)
        enforcer = get_acl_enforcer(default_public=default_public)
        allowed, _ = enforcer.check_access(document_id, user_id, "write")
        if not allowed:
            raise HTTPException(status_code=403, detail="Insufficient permissions to delete this document")

    cleared = _remove_document(document_id, container)
    audit_trail.record(request, AuditAction.DELETE, {"document_id": document_id, "title": doc.title, **cleared})
    _emit_document_change_event("delete", {"document_id": document_id})
    return _answer_to_delete(cleared)


@router.delete("", status_code=204)
def delete_all_documents(
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    auth_enabled = get_auth().require_auth()
    scopes = getattr(request.state, "scopes", [])
    if auth_enabled and "admin" not in scopes:
        raise HTTPException(status_code=403, detail="Admin scope required to delete all documents")

    deleted = container.document_store.clear()
    count = len(deleted)
    _forget_derived_at_once(container)
    cleared = _clean_up_after_delete(
        container,
        # Only these: a document added just after the delete keeps its rule.
        remove_acls=lambda: get_acl_store().delete_all(deleted),
        remove_artifacts=[lambda: container.ingest.remove_document_artifacts()],
    )
    audit_trail.record(request, AuditAction.DELETE, {"all_documents": True, "count": count, **cleared})
    _emit_document_change_event("delete_all", {"count": count})
    return _answer_to_delete(cleared)


@router.post("/upload", response_model=IngestResponse | UploadStatus)
async def ingest_file(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(...),
    sync: bool = Form(False),
    ocr_policy: str | None = Form(None),
    langextract_profile_override: str | None = Form(None),
    langextract_prompt_override: str | None = Form(None),
    background: bool = Form(False),
    container: ServiceContainer = Depends(get_container),
):
    """Read a file and store it.

    A long scan can take 15 minutes. With ``background`` the answer comes at once, with status 202 and an ``upload_id`` to ask ``/documents/reading/`` about.
    """
    auth_enabled = get_auth().require_auth()
    scopes = getattr(request.state, "scopes", [])
    user_id = getattr(request.state, "user_id", None)
    default_public, _ = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)
    filename = file.filename or "untitled"
    effective_title = title or filename

    existing = await run_in_threadpool(container.document_store.get_by_title, effective_title)
    if auth_enabled and "admin" not in scopes:
        if existing and not enforcer.check_access(existing.id, user_id, "write")[0]:
            raise HTTPException(status_code=403, detail="Insufficient permissions to update this document")

    content = await file.read()

    def read(begin_storing: Callable[[], None]) -> IngestResult:
        def before_store(document_id: str) -> None:
            begin_storing()
            create_acl_for_new_document(document_id, request)

        return container.ingest.ingest_file(
            title=effective_title,
            content=content,
            metadata={
                "filename": filename,
                "content_type": file.content_type or "application/octet-stream",
                **({"ocr_policy": ocr_policy} if ocr_policy else {}),
            },
            sync=sync,
            langextract_profile_override=langextract_profile_override,
            langextract_prompt_override=langextract_prompt_override,
            before_store=before_store,
        )

    def record(result: IngestResult) -> None:
        _record_ingest(request, result, existing, source="upload")
        _emit_document_change_event("ingest_upload", {"document_id": result.document_id})

    try:
        upload, outcome = await run_in_threadpool(
            uploads.start, effective_title, user_id, read, record, background=background
        )
    except StillBeingReadError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (TooManyUploadsError, CutOffError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if background:
        return JSONResponse(UploadStatus(upload_id=upload.id, title=effective_title, status="reading").model_dump(), 202)
    try:
        result = await finished(outcome)
    except NotRecordedError:
        raise  # Our fault, not the file's.
    except CutOffError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IngestResponse(document_id=result.document_id, title=result.title, chunk_count=result.chunk_count)


def _own_upload(upload_id: str, request: Request) -> Upload:
    upload = uploads.get(upload_id)
    if upload is None or upload.user_id != getattr(request.state, "user_id", None):
        raise HTTPException(status_code=404, detail="Upload not found")
    return upload


def _upload_status(upload: Upload) -> UploadStatus:
    if not upload.done.is_set():
        return UploadStatus(upload_id=upload.id, title=upload.title, status="reading")
    if upload.result is None:
        return UploadStatus(upload_id=upload.id, title=upload.title, status="failed", error=upload.error)
    return UploadStatus(
        upload_id=upload.id, title=upload.result.title, status="stored",
        document_id=upload.result.document_id, chunk_count=upload.result.chunk_count,
    )


@router.get("/reading", response_model=list[UploadStatus])
def list_unfinished_uploads(request: Request):
    """Your files that are being read, and as "failed" those that were cut off when the app stopped."""
    return [_upload_status(upload) for upload in uploads.of(getattr(request.state, "user_id", None))]


@router.get("/reading/{upload_id}", response_model=UploadStatus)
def upload_status(upload_id: str, request: Request):
    """How far an upload with ``background`` is. Only for who sent it, and forgotten an hour after the end."""
    return _upload_status(_own_upload(upload_id, request))


@router.delete("/reading/{upload_id}", status_code=204)
def forget_cut_off_upload(upload_id: str, request: Request):
    """Do not mention this file again. Only for one that was cut off when the app stopped."""
    uploads.forget(_own_upload(upload_id, request))

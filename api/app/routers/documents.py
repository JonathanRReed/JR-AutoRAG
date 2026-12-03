"""Document ingestion and listing endpoints."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from ..core.audit import AuditAction
from ..core.auth import get_auth
from ..core.cache import get_cache_manager
from ..core.decision_logger import get_decision_logger
from ..core.document_acl import get_acl_enforcer, get_acl_store, resolve_acl_defaults
from ..core.document_parser import build_preview_from_document_metadata
from ..core.documents import (
    Document,
    DocumentContentChangedError,
    DocumentNotFoundError,
    TrustRecord,
    content_sha256,
)
from ..core.persistence import get_disk_query_cache
from ..core.source_screening import effective_trust
from ..schemas.documents import (
    DocumentOut,
    DocumentPreviewResponse,
    DocumentTrustOut,
    DocumentTrustUpdate,
    IngestResponse,
    IngestTextRequest,
)
from ..services import ServiceContainer, get_container
from . import audit_trail

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


def _invalidate_query_caches_after_document_mutation() -> None:
    """Prevent stale query responses from exposing deleted document content."""
    get_cache_manager().queries.invalidate_all()
    get_disk_query_cache().clear()


def _create_acl_for_new_document(
    document_id: str, request: Request, container: ServiceContainer, existing: Document | None
) -> None:
    """Give a newly ingested document its default ACL unless it already has one."""
    auth_enabled = get_auth().require_auth()
    user_id = getattr(request.state, "user_id", None)
    default_public, new_doc_public = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)
    if enforcer.store.get(document_id) is None:
        owner_id = user_id or "anonymous"
        public = new_doc_public if (auth_enabled and user_id) else True
        try:
            enforcer.create_acl_for_document(document_id, owner=owner_id, public=public)
        except Exception:
            # A row with no ACL reads as public under the default. Take back a
            # document this request added; one it replaced stays as it was.
            if existing is None or existing.id != document_id:
                _remove_document(document_id, container)
            raise


def _forget_derived_at_once(container: ServiceContainer) -> None:
    """The first thing after a row is deleted, with no other cleanup in front of it.

    A graph or tree build that began before the delete holds the deleted
    text. From here it starts no further model call and publishes nothing,
    however long the ACL removal and the index rebuild then take. A failure
    is logged and not raised: the rebuild step forgets again and reports it.
    """
    try:
        container.orchestrator.forget_derived_artifacts()
    except Exception:
        logger.exception("Could not forget derived artifacts right after a delete")


def _rebuild_index_after_delete(container: ServiceContainer) -> None:
    """Forget what was built from documents, rebuild the index, then take the rebuilt copies.

    The forgetting comes first so that a failed rebuild still leaves no graph,
    tree or chunk record of the deleted text. The rebuild is attempted even
    if removing an old graph file failed.
    """
    orchestrator = container.orchestrator
    try:
        orchestrator.forget_derived_artifacts()
    finally:
        # Read after the forget, whether or not it raised. A later delete moves it.
        generation = orchestrator.derived_generation
        container.retrieval_engine.build()
        orchestrator.take_derived_artifacts_after_rebuild(generation)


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
    return cleared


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


def _document_out(doc: Document, trust: TrustRecord | None) -> DocumentOut:
    return DocumentOut(
        id=doc.id,
        title=doc.title,
        text=doc.text,
        metadata=doc.metadata,
        trust_level=effective_trust(doc, trust),
    )


def _ensure_document_read_access(document_id: str, request: Request) -> None:
    auth_enabled = get_auth().require_auth()
    if not auth_enabled:
        return
    scopes = getattr(request.state, "scopes", [])
    if "admin" in scopes:
        return
    default_public, _ = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)
    user_id = getattr(request.state, "user_id", None)
    allowed, _ = enforcer.check_access(document_id, user_id, "read")
    if not allowed:
        raise HTTPException(status_code=403, detail="Insufficient permissions to read this document")


@router.get("", response_model=list[DocumentOut])
def list_documents(
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    docs = container.document_store.list()
    trust_records = getattr(container.document_store, "trust_records", None)
    trust = trust_records() if trust_records is not None else {}
    auth_enabled = get_auth().require_auth()
    if not auth_enabled:
        return [_document_out(doc, trust.get(doc.id)) for doc in docs]

    scopes = getattr(request.state, "scopes", [])
    if "admin" in scopes:
        return [_document_out(doc, trust.get(doc.id)) for doc in docs]

    default_public, _ = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)
    user_id = getattr(request.state, "user_id", None)
    allowed_docs = [
        doc for doc in docs if enforcer.check_access(doc.id, user_id, "read")[0]
    ]
    # A document deleted since `docs` was read has lost its ACL too, and a
    # missing ACL reads as public under the default. Only return what is
    # still stored.
    still_stored = {doc.id for doc in container.document_store.list()}
    return [_document_out(doc, trust.get(doc.id)) for doc in allowed_docs if doc.id in still_stored]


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
    payload = build_preview_from_document_metadata(doc.metadata, doc.text)
    return DocumentPreviewResponse(
        document_id=doc.id,
        title=doc.title,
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
    if get_auth().require_auth() and "admin" not in getattr(request.state, "scopes", []):
        raise HTTPException(status_code=403, detail="Admin scope required to change document trust")
    store = container.document_store
    doc = store.get(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    expected = payload.content_sha256 or content_sha256(doc.text)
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
    return DocumentTrustOut(
        document_id=document_id,
        title=current.title,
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
        )
        _create_acl_for_new_document(result.document_id, request, container, existing)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _record_ingest(request, result, existing, source="text")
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


@router.delete("", status_code=204)
def delete_all_documents(
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    auth_enabled = get_auth().require_auth()
    scopes = getattr(request.state, "scopes", [])
    if auth_enabled and "admin" not in scopes:
        raise HTTPException(status_code=403, detail="Admin scope required to delete all documents")

    count = len(container.document_store.list())
    container.document_store.clear()
    _forget_derived_at_once(container)
    cleared = _clean_up_after_delete(
        container,
        remove_acls=lambda: get_acl_store().clear(),
        remove_artifacts=[lambda: container.ingest.remove_document_artifacts()],
    )
    audit_trail.record(request, AuditAction.DELETE, {"all_documents": True, "count": count, **cleared})


@router.post("/upload", response_model=IngestResponse)
async def ingest_file(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(...),
    sync: bool = Form(False),
    ocr_policy: str | None = Form(None),
    langextract_profile_override: str | None = Form(None),
    langextract_prompt_override: str | None = Form(None),
    container: ServiceContainer = Depends(get_container),
):
    auth_enabled = get_auth().require_auth()
    scopes = getattr(request.state, "scopes", [])
    user_id = getattr(request.state, "user_id", None)
    default_public, _ = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)
    filename = file.filename or "untitled"
    effective_title = title or filename

    existing = container.document_store.get_by_title(effective_title)
    if auth_enabled and "admin" not in scopes:
        if existing and not enforcer.check_access(existing.id, user_id, "write")[0]:
            raise HTTPException(status_code=403, detail="Insufficient permissions to update this document")

    try:
        content = await file.read()
        result = container.ingest.ingest_file(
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
        )
        _create_acl_for_new_document(result.document_id, request, container, existing)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _record_ingest(request, result, existing, source="upload")
    return IngestResponse(document_id=result.document_id, title=result.title, chunk_count=result.chunk_count)

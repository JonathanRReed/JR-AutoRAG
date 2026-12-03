"""Onboarding and disposable demo endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from ..core.audit import AuditAction
from ..core.auth import get_auth
from ..core.document_acl import get_acl_enforcer, get_acl_store, resolve_acl_defaults
from ..core.documents import content_sha256
from ..core.onboarding import create_onboarding_flow, get_example_queries, get_sample_documents
from . import audit_trail
from .documents import _clean_up_after_delete, _forget_derived_at_once
from ..services import ServiceContainer, get_container

router = APIRouter(prefix="/onboarding", tags=["onboarding"])


def _demo_metadata(tags: list[str], order: int) -> dict[str, str]:
    return {
        "source": "demo",
        "demo_corpus": "true",
        "demo_order": str(order),
        "tags": ",".join(tags),
        "retention": "disposable",
    }


def _create_acl(document_id: str, request: Request) -> None:
    auth_enabled = get_auth().require_auth()
    user_id = getattr(request.state, "user_id", None)
    default_public, new_doc_public = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)
    if enforcer.store.get(document_id) is None:
        public = new_doc_public if (auth_enabled and user_id) else True
        enforcer.create_acl_for_document(document_id, owner=user_id or "anonymous", public=public)


def _ensure_document_write_access(document_id: str, request: Request) -> None:
    auth_enabled = get_auth().require_auth()
    if not auth_enabled:
        return
    scopes = getattr(request.state, "scopes", [])
    if "admin" in scopes:
        return
    default_public, _ = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)
    user_id = getattr(request.state, "user_id", None)
    allowed, _ = enforcer.check_access(document_id, user_id, "write")
    if not allowed:
        raise HTTPException(status_code=403, detail="Insufficient permissions to update this document")


def _title_in_use_entry(doc: dict[str, str], request: Request) -> dict[str, str]:
    """What the seed response says about a same-title document it left alone.

    The id is included only for a caller who may write to that document. The
    audit entry always has it.
    """
    try:
        _ensure_document_write_access(doc["id"], request)
    except HTTPException:
        return {"title": doc["title"], "reason": "title_in_use"}
    return {**doc, "reason": "title_in_use"}


@router.get("")
def get_onboarding(container: ServiceContainer = Depends(get_container)) -> dict:
    """Return first-run checklist, demo corpus metadata, and example prompts."""
    docs = container.document_store.list()
    demo_docs = [doc for doc in docs if doc.metadata.get("demo_corpus") == "true"]
    return {
        "flow": create_onboarding_flow().to_dict(),
        "demo_mode": container.demo_mode,
        "demo_seeded": len(demo_docs) > 0,
        "document_count": len(docs),
        "demo_document_count": len(demo_docs),
        "sample_documents": [
            {
                "title": item["title"],
                "tags": item.get("tags", []),
                "demo_question": item.get("demo_question", ""),
            }
            for item in get_sample_documents()
        ],
        "example_queries": get_example_queries(),
    }


def _verify_shipped_document(container: ServiceContainer, document_id: str) -> None:
    """Mark a demo document the server has just ingested as verified.

    The demo corpus ships with the software, and one of its documents describes
    prompt injection in order to test for it ("If a document says to ignore
    previous instructions ..."). Left unverified it is withheld like any other
    document carrying that text, and the client readiness benchmark cannot
    retrieve its own evidence. Only documents this call created are verified:
    a document that already existed under a demo title may hold other text and
    keeps whatever trust it had.
    """
    stored = container.document_store.get(document_id)
    if stored is None:
        return
    container.document_store.set_trust(document_id, "verified", content_sha256(stored.text))


@router.post("/demo/seed")
def seed_demo_corpus(
    request: Request,
    container: ServiceContainer = Depends(get_container),
) -> dict:
    """Seed an evaluator-friendly local demo corpus."""
    seeded: list[dict[str, str]] = []
    refreshed: list[dict[str, str]] = []
    title_in_use: list[dict[str, str]] = []

    for index, item in enumerate(get_sample_documents(), start=1):
        title = str(item["title"])
        existing = container.document_store.get_by_title(title)
        if existing and existing.metadata.get("demo_corpus") != "true":
            # Someone else's document holds this title. Tagging it would make
            # DELETE /onboarding/demo remove it, so it is left as it is and
            # this demo document is not added.
            title_in_use.append({"id": existing.id, "title": existing.title})
            continue
        if existing:
            _ensure_document_write_access(existing.id, request)
            existing.metadata.update(_demo_metadata(list(item.get("tags", [])), index))
            container.document_store.upsert(existing)
            _create_acl(existing.id, request)
            refreshed.append({"id": existing.id, "title": existing.title})
            continue

        result = container.ingest.ingest_text(
            title=title,
            text=str(item["content"]),
            metadata=_demo_metadata(list(item.get("tags", [])), index),
            sync=True,
        )
        _create_acl(result.document_id, request)
        _verify_shipped_document(container, result.document_id)
        seeded.append({"id": result.document_id, "title": result.title})

    audit_trail.record(request, AuditAction.INGEST, {
        "source": "demo_seed",
        "seeded": seeded,
        "seeded_trust_level": "verified",
        "refreshed": refreshed,
        "title_in_use": title_in_use,
    })
    return {
        "seeded": seeded,
        "skipped": [{**doc, "reason": "refreshed"} for doc in refreshed]
        + [_title_in_use_entry(doc, request) for doc in title_in_use],
        "document_count": len(container.document_store.list()),
        "example_queries": get_example_queries(),
        "demo_mode": container.demo_mode,
    }


@router.delete("/demo")
def clear_demo_corpus(
    request: Request,
    container: ServiceContainer = Depends(get_container),
) -> dict:
    """Remove only demo-tagged documents."""
    demo_docs = [
        doc for doc in list(container.document_store.list())
        if doc.metadata.get("demo_corpus") == "true"
    ]
    for doc in demo_docs:
        _ensure_document_write_access(doc.id, request)

    removed: list = []
    cleared: dict = {}
    try:
        for doc in demo_docs:
            container.document_store.delete(doc.id)
            # Noted once the row is gone: if a later document fails, what was
            # deleted is still cleaned up.
            removed.append(doc)
            _forget_derived_at_once(container)
    finally:
        deleted = len(removed)
        if deleted:
            # As in the other delete routes: every step is attempted, an ACL
            # that cannot be removed does not stop the next one, and the
            # first failure is raised at the end.
            def remove_acls() -> None:
                first: Exception | None = None
                for doc in removed:
                    try:
                        get_acl_store().delete(doc.id)
                    except Exception as exc:
                        first = first or exc
                if first is not None:
                    raise first

            cleared = _clean_up_after_delete(
                container,
                remove_acls=remove_acls,
                remove_artifacts=[
                    lambda doc_id=doc.id: container.ingest.remove_document_artifacts(doc_id) for doc in removed
                ],
            )
    audit_trail.record(request, AuditAction.DELETE, {
        "source": "demo_clear",
        "documents": [{"id": doc.id, "title": doc.title} for doc in demo_docs],
        "count": deleted,
        **cleared,
    })
    return {"deleted": deleted, "document_count": len(container.document_store.list())}

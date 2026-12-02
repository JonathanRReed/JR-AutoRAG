"""Audit entries for routes that change state, run queries or export reports.

Routes call ``record`` after the change and before they report success. A
failed write raises, so a route never reports success for something the audit
log does not hold. Queries are the exception: ``record_query`` logs a failed
write and lets the caller have the answer.

Entries hold ids, titles, levels and section names. They never hold question
or answer text, document text, or secret values.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import Request

from ..core.audit import AuditAction, AuditEntry, get_audit_log
from ..schemas.config import AppConfig

logger = logging.getLogger(__name__)


def record(
    request: Request | None,
    action: AuditAction,
    details: dict[str, Any],
    *,
    success: bool = True,
    duration_ms: float | None = None,
) -> None:
    """Write one entry with the caller's user id and IP address. Raises on failure."""
    state = getattr(request, "state", None)
    client = getattr(request, "client", None)
    get_audit_log().log(AuditEntry(
        timestamp=datetime.now(UTC),
        action=action,
        details=details,
        user_id=getattr(state, "user_id", None),
        ip_address=client.host if client else None,
        success=success,
        duration_ms=duration_ms,
    ))


def document_id_for_chunk(chunk_id: str, known_document_ids: set[str]) -> str | None:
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


def _entry_document_ids(entry: dict[str, Any], known_document_ids: set[str]) -> list[str]:
    """Documents one ``chunks`` or ``sources`` entry came from. Empty means unknown.

    Entries carry ``source_document_ids``. A result cached before they did has
    only the chunk id, so that is matched against the document store instead;
    a graph community summary's id names no document and stays unknown.
    """
    if "source_document_ids" in entry:
        return [str(doc_id) for doc_id in entry.get("source_document_ids") or [] if doc_id]
    doc_id = document_id_for_chunk(str(entry.get("id", "")), known_document_ids)
    return [doc_id] if doc_id else []


def query_details(result: dict[str, Any], known_document_ids: set[str]) -> dict[str, Any]:
    """Trace id, cache use and document ids of a query result. No question or answer text."""
    metrics = result.get("metrics") or {}
    by_entry: dict[str, list[str]] = {}
    for key in ("chunks", "sources"):
        for entry in result.get(key) or []:
            if isinstance(entry, dict) and entry.get("id") and not by_entry.get(str(entry["id"])):
                by_entry[str(entry["id"])] = _entry_document_ids(entry, known_document_ids)
    return {
        "trace_id": result.get("trace_id"),
        "from_cache": bool(result.get("from_cache") or metrics.get("cache_hit")),
        "documents_used": sorted({doc_id for doc_ids in by_entry.values() for doc_id in doc_ids}),
        # Entries whose documents are not known, such as a graph community
        # summary in a result cached before entries named their documents.
        # The entry says how many there were instead of reading as a complete
        # list.
        "unattributed_chunks": sum(1 for doc_ids in by_entry.values() if not doc_ids),
        "documents_withheld": sorted({
            str(source.get("document_id"))
            for source in result.get("withheld_sources") or []
            if isinstance(source, dict) and source.get("document_id")
        }),
    }


def record_query(request: Request | None, result: dict[str, Any], document_store: Any) -> None:
    """Record a finished query. A failed write is logged, never raised: the answer still goes out."""
    try:
        known_document_ids = {doc.id for doc in document_store.list()}
        duration = (result.get("metrics") or {}).get("duration_ms")
        record(
            request,
            AuditAction.QUERY,
            query_details(result, known_document_ids),
            duration_ms=float(duration) if isinstance(duration, (int, float)) else None,
        )
    except Exception:
        logger.exception("Audit write failed for query trace %s", result.get("trace_id"))


def _changed(before: dict[str, Any], after: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        key: {"from": before.get(key), "to": after.get(key)}
        for key in sorted(set(before) | set(after))
        if before.get(key) != after.get(key)
    }


def config_change_details(before: AppConfig, after: AppConfig, source: str) -> dict[str, Any]:
    """Names of the top-level sections that changed, and the values of the policy settings.

    Only section names are recorded for everything else, so provider keys and
    other secrets never reach the log. The policy settings recorded by value
    are booleans, enums and day counts.
    """
    old = before.model_dump(mode="json")
    new = after.model_dump(mode="json")
    details: dict[str, Any] = {
        "source": source,
        "changed_sections": sorted(key for key in set(old) | set(new) if old.get(key) != new.get(key)),
    }
    if old.get("deployment_profile") != new.get("deployment_profile"):
        details["deployment_profile"] = {"from": old.get("deployment_profile"), "to": new.get("deployment_profile")}
    data_policy = _changed(old.get("data_policy") or {}, new.get("data_policy") or {})
    if data_policy:
        details["data_policy"] = data_policy
    old_directive = (old.get("retrieval") or {}).get("untrusted_directive_policy")
    new_directive = (new.get("retrieval") or {}).get("untrusted_directive_policy")
    if old_directive != new_directive:
        details["untrusted_directive_policy"] = {"from": old_directive, "to": new_directive}
    return details


def record_config_failure(request: Request | None, source: str, exc: BaseException) -> None:
    """A config update that did not apply: no values, only where and the error type."""
    record(
        request,
        AuditAction.CONFIG_CHANGE,
        {"source": source, "error": type(exc).__name__},
        success=False,
    )


__all__ = [
    "config_change_details",
    "document_id_for_chunk",
    "query_details",
    "record",
    "record_config_failure",
    "record_query",
]

"""Trace export and artifact build status router.

Implements E1: Trace bundle export endpoints for offline reproducibility.
Also provides artifact build status (G4).
"""

import json

from fastapi import APIRouter, HTTPException, Request, Response

from ..core.audit import AuditAction
from ..state import get_orchestrator
from . import audit_trail

router = APIRouter(tags=["traces"])


def _redacted_bundle_payload(orchestrator, bundle) -> dict:
    """Apply the active PII redaction policy to a trace bundle while preserving created_at."""
    payload = bundle.to_dict()
    created_at = payload.get("created_at", bundle.created_at)
    redacted = orchestrator.redact_for_policy(payload)
    if isinstance(redacted, dict):
        redacted = dict(redacted)
        redacted["created_at"] = created_at
    return redacted


def _record_bundle_export(request: Request, route: str, created_at: str) -> None:
    """The bundle holds the question and answer, so handing it out is an export."""
    audit_trail.record(request, AuditAction.EXPORT, {
        "kind": "trace_bundle",
        "route": route,
        "bundle_created_at": created_at,
    })


@router.get("/traces/download")
async def download_trace(request: Request) -> Response:
    """Download the last query's trace bundle as JSON (E1).

    Returns:
        JSON file download with trace bundle
    """
    orchestrator = get_orchestrator()
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")

    # One read: the bundle that is audited is the bundle that is served.
    bundle = orchestrator.get_trace_bundle()
    if bundle is None:
        raise HTTPException(
            status_code=404,
            detail="No trace bundle available. Run a query first."
        )
    payload = _redacted_bundle_payload(orchestrator, bundle)
    trace_json = json.dumps(payload, indent=2, default=str)
    _record_bundle_export(request, "download", bundle.created_at)

    return Response(
        content=trace_json,
        media_type="application/json",
        headers={
            "Content-Disposition": "attachment; filename=trace_bundle.json",
        },
    )


@router.get("/traces/last")
async def get_last_trace(request: Request) -> dict:
    """Get the last query's trace bundle as JSON object (E1).

    Returns:
        Trace bundle dict
    """
    orchestrator = get_orchestrator()
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")

    bundle = orchestrator.get_trace_bundle()
    if bundle is None:
        raise HTTPException(
            status_code=404,
            detail="No trace bundle available. Run a query first."
        )
    payload = _redacted_bundle_payload(orchestrator, bundle)
    _record_bundle_export(request, "last", bundle.created_at)
    return payload


@router.get("/artifacts/status")
async def get_artifact_status() -> dict:
    """Get current status of background artifact builds (G4).

    Returns:
        Dict with graph_rag and raptor build status
    """
    orchestrator = get_orchestrator()
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")

    return orchestrator.get_artifact_build_status()

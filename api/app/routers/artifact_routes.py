"""Router for detailed artifact data (G4)."""

from fastapi import APIRouter, HTTPException, Request

from ..core.audit import AuditAction
from ..state import get_orchestrator
from . import audit_trail

router = APIRouter(prefix="/api/artifacts", tags=["artifacts"])


@router.get("/graph")
async def get_graph_data() -> dict:
    """Get detailed GraphRAG entity and community data."""
    orchestrator = get_orchestrator()
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")

    # Entity descriptions and community summaries are written from document
    # text, so the redaction policy applies to them.
    return orchestrator.redact_for_policy(orchestrator.get_graph_data())


@router.get("/raptor")
async def get_raptor_data() -> dict:
    """Get detailed RAPTOR tree data."""
    orchestrator = get_orchestrator()
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")

    # Node summaries are written from document text.
    return orchestrator.redact_for_policy(orchestrator.get_raptor_data())


@router.post("/build")
async def trigger_build(request: Request, force: bool = False, hierarchy_only: bool = False) -> dict:
    """Manually trigger background artifact build (G4)."""
    orchestrator = get_orchestrator()
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")

    result = orchestrator.trigger_artifact_build(force=force, hierarchy_only=hierarchy_only)
    audit_trail.record(request, AuditAction.SYSTEM, {
        "action": "artifact_build",
        "force": force,
    })
    return result


@router.post("/stop")
async def stop_build(request: Request) -> dict:
    orchestrator = get_orchestrator()
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")
    orchestrator.stop_graph()
    audit_trail.record(request, AuditAction.SYSTEM, {"action": "artifact_stop"})
    return {"status": "stopped"}

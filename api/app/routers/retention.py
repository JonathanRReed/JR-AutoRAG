"""Retention purge endpoint (#173)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from ..core import retention
from ..services import ServiceContainer, get_container

router = APIRouter(prefix="/retention", tags=["retention"])


@router.post("/purge")
def purge_retention(
    request: Request,
    dry_run: bool = True,
    container: ServiceContainer = Depends(get_container),
) -> dict:
    """Show what is past the retention periods, or delete it with ``dry_run=false``.

    Deletes in either enforcement mode: this is the operator asking. Each
    deleted document and each trace purge gets an audit entry. Admin scope.
    """
    if dry_run:
        return {"dry_run": True, "plan": retention.plan(container).to_dict()}
    try:
        result = retention.purge(
            container,
            user_id=getattr(request.state, "user_id", None),
            ip_address=request.client.host if request.client else None,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Retention purge stopped: {type(exc).__name__}. See /config/policy for what ran.",
        ) from exc
    if result is None:
        raise HTTPException(status_code=503, detail="The service is shutting down. Nothing was deleted.")
    # The plan the purge acted on, read after it took its turn.
    return {"dry_run": False, "plan": result.pop("plan"), "result": result}

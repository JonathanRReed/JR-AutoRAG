"""Security posture endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..core.security_posture import build_security_posture
from ..schemas.security import SecurityPostureResponse
from ..services import ServiceContainer, get_container

router = APIRouter(prefix="/security", tags=["security"])


@router.get("/posture", response_model=SecurityPostureResponse)
async def get_security_posture(
    container: ServiceContainer = Depends(get_container),
) -> SecurityPostureResponse:
    """Return redacted install security posture for operators."""
    return build_security_posture(pii_redaction=container.orchestrator.pii_redaction_state())

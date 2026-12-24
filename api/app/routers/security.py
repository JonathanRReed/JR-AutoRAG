"""Security posture endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..core import retention
from ..core.local_first import current_original_pages_state
from ..core.security_posture import build_security_posture
from ..schemas.security import SecurityPostureResponse
from ..services import ServiceContainer, get_container

router = APIRouter(prefix="/security", tags=["security"])


@router.get("/posture", response_model=SecurityPostureResponse)
async def get_security_posture(
    container: ServiceContainer = Depends(get_container),
) -> SecurityPostureResponse:
    """Return redacted install security posture for operators."""
    pii_redaction = container.orchestrator.pii_redaction_state()
    return build_security_posture(
        pii_redaction=pii_redaction,
        original_pages=current_original_pages_state(container),
        retention=retention.status(container),
        deployment_profile=container.config_store.read().deployment_profile.value,
    )

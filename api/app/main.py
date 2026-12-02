"""JR AutoRAG API - Production-ready FastAPI application.

Security features:
- Safe CORS defaults (localhost only, configurable via AUTORAG_ALLOWED_ORIGINS)
- API key authentication (optional, enable via AUTORAG_AUTH_ENABLED=true)
- Rate limiting (optional, enable via AUTORAG_RATE_LIMIT_ENABLED=true)
- Request size limits, timeouts, and security headers

Environment variables:
- AUTORAG_ALLOWED_ORIGINS: Comma-separated list of allowed origins
- AUTORAG_AUTH_ENABLED: Enable API key authentication (true/false)
- AUTORAG_API_KEYS: Comma-separated API keys for authentication
- AUTORAG_EXPOSE: Allow binding to non-localhost (true/false)
- AUTORAG_MAX_REQUEST_SIZE: Maximum request body size in bytes
"""

import asyncio
import contextlib
import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .core import retention
from .core.audit import AuditAction, AuditEntry, get_audit_log
from .core.paths import warn_about_legacy_leftovers
from .core.providers import close_shared_client
from .core.security_middleware import (
    configure_security,
    get_allowed_origins,
    is_exposed_mode,
    verify_api_key,
)
from .routers import (
    artifact_routes,
    cache_routes,
    config,
    documents,
    evaluation,
    experiments,
    health,
    install,
    metrics_routes,
    monitoring,
    onboarding,
    providers,
    query,
    ragfuzz_audit,
    security,
    traces,
)
from .rescreen import report_legacy_documents
from .routers import retention as retention_routes
from .services import get_container

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown."""
    # Initialize services on startup
    logger.info("=" * 60)
    logger.info("JR AutoRAG API - Starting...")
    logger.info("=" * 60)

    # Initialize service container first: it decides the data directory that
    # the audit log and every other store write to.
    logger.info("Initializing Application Services...")
    container = get_container()
    logger.info("Application Services Initialized.")

    # Log startup in audit log
    get_audit_log().log(AuditEntry(
        timestamp=datetime.now(UTC),
        action=AuditAction.SYSTEM,
        details={"event": "startup", "version": app.version},
    ))
    warn_about_legacy_leftovers()

    # Documents stored by 0.1.0 whose filtered phrases screening holds (#191).
    # Screening enforces the rule either way; this only tells the operator.
    try:
        report_legacy_documents(container.document_store, get_audit_log())
    except Exception:
        logger.warning("Could not list documents stored by 0.1.0", exc_info=True)

    # Log security configuration
    logger.info("Security Configuration:")
    logger.info(f"  Allowed Origins: {get_allowed_origins()}")
    logger.info(f"  Exposed Mode: {is_exposed_mode()}")
    logger.info(f"  Auth Enabled: {os.environ.get('AUTORAG_AUTH_ENABLED', 'false')}")
    logger.info("")

    # Retention runs now and hourly. Each run reads the stored config and
    # deletes only when data_policy.retention_enforcement is "enforce".
    retention.resume()
    retention_task = asyncio.create_task(retention.run_periodically(container))

    yield

    retention_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await retention_task
    # Cancelling stops the schedule. A purge already in its thread keeps
    # going, so stop new ones and give that one time to finish before the
    # stores it writes to are closed.
    await asyncio.to_thread(retention.stop_and_wait)

    # Cleanup on shutdown
    logger.info("Shutting down Orchestrator...")
    if container.orchestrator:
        await container.orchestrator.stop()

    # Close shared HTTP client
    logger.info("Closing HTTP connection pool...")
    await close_shared_client()

    # Log shutdown in audit log
    get_audit_log().log(AuditEntry(
        timestamp=datetime.now(UTC),
        action=AuditAction.SYSTEM,
        details={"event": "shutdown"},
    ))

    logger.info("JR AutoRAG API - Shutdown complete.")


# Create FastAPI app
app = FastAPI(
    title="JR AutoRAG API",
    version=__version__,
    description="Production-ready RAG workbench with security, evaluation gates, and reproducibility",
    lifespan=lifespan,
)

# =============================================================================
# CORS Configuration - Safe Defaults
# =============================================================================

# Use safe defaults instead of wildcard origins
allowed_origins = get_allowed_origins()

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-RateLimit-Remaining", "X-RateLimit-Limit", "X-Response-Time"],
)

# =============================================================================
# Security Middleware
# =============================================================================

# Configure security middleware (rate limiting, request guards, security headers)
configure_security(app)

# =============================================================================
# Routers
# =============================================================================

# Health endpoints (public, no auth required)
app.include_router(health.router)

# Protected endpoints (auth optional based on configuration)
app.include_router(
    config.router,
    prefix="/config",
    tags=["config"],
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    documents.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    query.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    evaluation.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    experiments.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    monitoring.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    providers.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    security.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    install.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    onboarding.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    traces.router,
    prefix="/api",
    tags=["traces"],
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    artifact_routes.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    cache_routes.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    metrics_routes.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    ragfuzz_audit.router,
    dependencies=[Depends(verify_api_key)],
)
app.include_router(
    retention_routes.router,
    dependencies=[Depends(verify_api_key)],
)


# =============================================================================
# Root Endpoint
# =============================================================================

@app.get("/")
def root():
    """Root endpoint with API information."""
    return {
        "name": "JR AutoRAG API",
        "status": "ok",
        "version": app.version,
        "security": {
            "auth_enabled": os.environ.get("AUTORAG_AUTH_ENABLED", "false").lower() == "true",
            "cors_origins": len(allowed_origins),
        },
    }

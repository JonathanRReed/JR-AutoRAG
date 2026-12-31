"""JR AutoRAG API - Production-ready FastAPI application.

Security features:
- Safe CORS defaults (localhost only, configurable via AUTORAG_ALLOWED_ORIGINS)
- API key authentication (optional, enable via AUTORAG_AUTH_ENABLED=true)
- Rate limiting (optional, enable via AUTORAG_RATE_LIMIT_ENABLED=true)
- Request size limits, timeouts, and security headers

Environment variables:
- AUTORAG_ALLOWED_ORIGINS: Comma-separated list of allowed origins
- AUTORAG_AUTH_ENABLED: Enable API key authentication (true/false)
- AUTORAG_API_KEYS: Comma-separated API keys with all rights
- AUTORAG_WRITE_KEYS: Comma-separated API keys that can ask questions and add documents
- AUTORAG_READ_KEYS: Comma-separated API keys that can only read and ask questions
- AUTORAG_EXPOSE: Allow binding to non-localhost (true/false)
- AUTORAG_MAX_REQUEST_SIZE: Maximum request body size in bytes
"""

import asyncio
import contextlib
import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import __version__
from .agent import is_small_service
from .agent.door import Door
from .core import ingest as ingest_module
from .core import retention
from .core.artifact_builder import get_artifact_builder
from .core.async_ingest import get_ingest_manager
from .core.audit import AuditAction, AuditEntry, get_audit_log
from .core.decision_logger import get_decision_logger
from .core.folder_watcher import FolderWatcher, FolderWatcherConfig, set_folder_watcher
from .core.hybrid_retrieval import IndexNotReady
from .core.paths import bind_to_data_dir, configured_data_dir, warn_about_legacy_leftovers
from .core.persistence import SavedFileUnreachableError, close_disk_caches
from .core.providers import close_shared_client
from .core.uploads import uploads
from .core.security_middleware import (
    SecurityHeadersMiddleware,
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
    exam,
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
from .services import ServiceContainer, get_container

logger = logging.getLogger(__name__)


def forget_deleted_in_exam(container: ServiceContainer) -> None:
    """A version without the exam may have deleted documents. Their quotes go at startup, not at the next look at the exam."""
    try:
        container.exam.forget_deleted()
    except Exception:
        logger.warning("Could not remove deleted documents from the exam", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """The app's services, and the door through which the command line for agents reaches them."""
    door = await Door.reserve(configured_data_dir())
    try:
        async with running_services(app):
            if door is not None and getattr(get_container(), "data_dir", None) == configured_data_dir():
                await door.open(get_container())
            yield
            if door is not None:
                await door.close()
    finally:
        if door is not None:
            door.release()


@asynccontextmanager
async def running_services(app: FastAPI):
    """Startup and shutdown."""
    logger.info("=" * 60)
    logger.info("JR AutoRAG API - Starting...")
    logger.info("=" * 60)

    # Initialize service container first: it decides the data directory that
    # the audit log and every other store write to.
    logger.info("Initializing Application Services...")
    container = get_container()
    logger.info("Application Services Initialized.")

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

    forget_deleted_in_exam(container)

    logger.info("Security Configuration:")
    logger.info(f"  Allowed Origins: {get_allowed_origins()}")
    logger.info(f"  Exposed Mode: {is_exposed_mode()}")
    logger.info(f"  Auth Enabled: {os.environ.get('AUTORAG_AUTH_ENABLED', 'false')}")
    logger.info("")

    # Retention runs now and hourly. Each run reads the stored config and
    # deletes only when data_policy.retention_enforcement is "enforce".
    retention.resume()
    uploads.resume()
    retention_task = asyncio.create_task(retention.run_periodically(container))

    # Opt-in local folder watcher (loads watcher_config.json overlaid on env defaults).
    watcher = FolderWatcher(
        container,
        FolderWatcherConfig.load(data_dir=getattr(container, "data_dir", None)),
    )
    bind_to_data_dir(watcher, getattr(container, "data_dir", None))
    set_folder_watcher(watcher)
    if not is_small_service():  # It only answers agents. Watched folders are read when the app runs.
        await watcher.start()

    yield

    retention_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await retention_task
    # Cancelling stops the schedule. A purge already in its thread keeps
    # going, so stop new ones and give that one time to finish before the
    # stores it writes to are closed.
    await asyncio.to_thread(retention.stop_and_wait)
    await asyncio.to_thread(uploads.stop_and_wait)

    logger.info("Stopping FolderWatcher...")
    with contextlib.suppress(Exception):
        await watcher.stop()
    set_folder_watcher(None)

    ingest_manager = get_ingest_manager()
    if ingest_manager is not None:
        with contextlib.suppress(Exception):
            await ingest_manager.stop()

    logger.info("Stopping ArtifactBuilder...")
    with contextlib.suppress(Exception):
        await get_artifact_builder().stop()
    if container.orchestrator and getattr(container.orchestrator, "_artifact_builder", None) is not None:
        with contextlib.suppress(Exception):
            await container.orchestrator._artifact_builder.stop()

    logger.info("Shutting down Orchestrator...")
    if container.orchestrator:
        await container.orchestrator.stop()

    logger.info("Draining index executor...")
    try:
        barrier = ingest_module._INDEX_EXECUTOR.submit(lambda: None)
        await asyncio.to_thread(barrier.result, 10.0)
    except Exception:
        logger.warning("Could not drain index executor cleanly", exc_info=True)

    logger.info("Flushing decision logger...")
    with contextlib.suppress(Exception):
        get_decision_logger().flush()

    logger.info("Closing disk caches...")
    with contextlib.suppress(Exception):
        close_disk_caches()

    logger.info("Closing HTTP connection pool...")
    await close_shared_client()

    get_audit_log().log(AuditEntry(
        timestamp=datetime.now(UTC),
        action=AuditAction.SYSTEM,
        details={"event": "shutdown"},
    ))

    logger.info("Stopping the exam...")
    with contextlib.suppress(Exception):
        await asyncio.to_thread(container.exam.close)

    logger.info("Stopping model loading and dropping the engine...")
    try:
        await asyncio.to_thread(container.close)
    except Exception:
        logger.warning("Could not close the service container cleanly", exc_info=True)

    logger.info("Closing document store...")
    if hasattr(container.document_store, "close"):
        with contextlib.suppress(Exception):
            container.document_store.close()

    demo_tmpdir = getattr(container, "_demo_tmpdir", None)
    if demo_tmpdir is not None:
        logger.info("Cleaning up demo temporary directory...")
        with contextlib.suppress(Exception):
            demo_tmpdir.cleanup()

    logger.info("JR AutoRAG API - Shutdown complete.")


app = FastAPI(
    title="JR AutoRAG API",
    version=__version__,
    description="Production-ready RAG workbench with security, evaluation gates, and reproducibility",
    lifespan=lifespan,
)


@app.exception_handler(SavedFileUnreachableError)
async def saved_file_unreachable(request: Request, exc: SavedFileUnreachableError) -> JSONResponse:
    logger.warning("%s", exc, exc_info=exc)
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(IndexNotReady)
async def index_not_ready(request: Request, exc: IndexNotReady) -> JSONResponse:
    return JSONResponse(status_code=409, content={
        "detail": str(exc), "not_ready": exc.preparing.as_field() if exc.preparing else {"ready": False}})


# Use safe defaults instead of wildcard origins
allowed_origins = get_allowed_origins()

# Middleware order (Starlette executes LIFO: last added runs first / outermost):
# SecurityHeaders (outermost) -> CORS -> UnsafeOriginGuard -> ExposedDocsBlocker
# -> RateLimit -> RequestSizeLimit -> Timeout (innermost) -> Routes.
configure_security(app, include_security_headers=False)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-RateLimit-Remaining", "X-RateLimit-Limit", "X-Response-Time"],
)

app.add_middleware(SecurityHeadersMiddleware)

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
    exam.router,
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

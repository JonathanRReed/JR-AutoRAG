"""Monitoring and telemetry APIs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

import anyio
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from ..core import retention
from ..core.audit import AuditAction
from ..core.cache import get_cache_manager
from ..core.corpus_health import get_corpus_health_checker
from ..core.document_view import names_shown
from ..core.folder_watcher import (
    FolderWatcherConfig,
    WatchDirConflictError,
    WatchDirError,
    WatchDirNotFoundError,
    get_folder_watcher,
    get_or_create_folder_watcher,
)
from ..core.monitoring_events import get_monitoring_event_hub
from ..core.persistence import get_disk_embedding_cache, get_disk_query_cache
from ..core.telemetry import trace_to_public_dict
from ..schemas.query import TraceOut
from ..services import ServiceContainer, get_container
from . import audit_trail

router = APIRouter(prefix="/monitoring", tags=["monitoring"])

DEFAULT_MAX_SSE_CLIENTS = 16
MONITORING_KEEPALIVE_SECONDS = 15.0
_SSE_CLIENTS_LOCK = threading.Lock()
_active_sse_clients = 0


def _max_sse_clients() -> int:
    raw = os.environ.get("AUTORAG_MONITORING_MAX_SSE_CLIENTS")
    if raw is None or not raw.strip():
        return DEFAULT_MAX_SSE_CLIENTS
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return DEFAULT_MAX_SSE_CLIENTS


def _acquire_sse_slot() -> bool:
    global _active_sse_clients
    limit = _max_sse_clients()
    with _SSE_CLIENTS_LOCK:
        if _active_sse_clients >= limit:
            return False
        _active_sse_clients += 1
        return True


def _release_sse_slot() -> None:
    global _active_sse_clients
    with _SSE_CLIENTS_LOCK:
        if _active_sse_clients > 0:
            _active_sse_clients -= 1


def _active_sse_client_count() -> int:
    with _SSE_CLIENTS_LOCK:
        return _active_sse_clients


class WatchDirRequest(BaseModel):
    path: str


class WatcherConfigUpdateRequest(BaseModel):
    interval_seconds: float | None = None
    stability_seconds: float | None = None
    recursive: bool | None = None
    max_file_bytes: int | None = None


class _MonitoringEventStreamResponse(StreamingResponse):
    """SSE response that always releases its client slot and hub subscription."""

    def __init__(
        self,
        content: AsyncIterator[str],
        *,
        on_release: Callable[[], None],
        headers: dict[str, str],
    ) -> None:
        self._on_release = on_release
        super().__init__(content, media_type="text/event-stream", headers=headers)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                aclose = getattr(self.body_iterator, "aclose", None)
                if aclose is not None:
                    with contextlib.suppress(Exception):
                        await aclose()
                self._on_release()


@router.get("/traces", response_model=list[TraceOut])
def traces(container: ServiceContainer = Depends(get_container)):
    redact_pii = container.orchestrator.pii_redaction_state().active
    return [
        TraceOut(**trace_to_public_dict(trace, redact_pii=redact_pii))
        for trace in container.telemetry.list()
    ]


@router.get("/cache")
def cache_stats():
    cache = get_cache_manager()
    return cache.stats()


@router.post("/cache/clear")
def cache_clear(request: Request):
    cache = get_cache_manager()
    cache.clear_all()
    get_disk_query_cache().clear()
    get_disk_embedding_cache().clear()
    audit_trail.record(request, AuditAction.SYSTEM, {"action": "monitoring_cache_clear"})
    return cache.stats()


@router.get("/metrics")
def get_metrics(container: ServiceContainer = Depends(get_container)):
    """Get comprehensive metrics for dashboard display.

    Returns aggregated metrics including:
    - Query counts and latencies (avg, p50, p95)
    - Cache hit rates
    - Quality distribution
    - Stage latency breakdown
    - FLARE trigger rate
    - Hallucination pass rate
    """
    return container.telemetry.get_full_metrics_export()


@router.get("/metrics/stages")
def get_stage_metrics(container: ServiceContainer = Depends(get_container)):
    """Get per-stage latency breakdown.

    Useful for identifying bottlenecks in the RAG pipeline.
    Returns average duration (ms) per stage.
    """
    return {
        "stages": container.telemetry.get_stage_latency_breakdown(),
        "percentiles": container.telemetry.get_stage_latency_percentiles(),
    }


@router.get("/metrics/retrieval")
def get_retrieval_metrics(container: ServiceContainer = Depends(get_container)):
    """Get retrieval-specific metrics.

    Includes mode distribution (standard, RAPTOR, GraphRAG),
    rerank usage rate, and FLARE trigger rate.
    """
    return {
        "mode_distribution": container.telemetry.get_retrieval_mode_distribution(),
        "rerank_usage_rate": container.telemetry.get_rerank_usage(),
        "flare_trigger_rate": container.telemetry.get_flare_trigger_rate(),
    }


@router.get("/metrics/quality")
def get_quality_metrics(container: ServiceContainer = Depends(get_container)):
    """Get answer quality metrics.

    Includes quality distribution and hallucination firewall pass rate.
    """
    return {
        "quality_distribution": container.telemetry.get_quality_distribution(),
        "hallucination_pass_rate": container.telemetry.get_hallucination_pass_rate(),
    }


def _watcher_shown(container: ServiceContainer, status: dict[str, Any]) -> dict[str, Any]:
    """The status without personal data in the names of files. The paths of the folders are settings, and are needed to remove one."""
    names = {key: status[key] for key in ("dead_letter_files", "warnings", "last_scan_summary") if key in status}
    roots = status.get("roots") or []
    shown, warnings = names_shown(container, [names, [root.get("last_warning") for root in roots]])
    return {**status, **shown, **({"roots": [{**root, "last_warning": warning} for root, warning in zip(roots, warnings, strict=True)]} if roots else {})}


def _watcher_status_payload(container: ServiceContainer | None = None) -> dict[str, Any]:
    if container is not None:
        return _watcher_shown(container, get_or_create_folder_watcher(container).get_status())
    watcher = get_folder_watcher()
    if watcher is not None:
        return watcher.get_status()
    cfg = FolderWatcherConfig.load()
    return {
        "enabled": cfg.enabled,
        "running": False,
        "healthy": not cfg.enabled,
        "watch_dirs": [str(p) for p in cfg.watch_dirs],
        "interval_seconds": cfg.interval_seconds,
        "stability_seconds": cfg.stability_seconds,
        "recursive": cfg.recursive,
        "max_file_bytes": cfg.max_file_bytes,
        "tracked_files": 0,
        "pending_stable_files": 0,
        "dead_letter_count": 0,
        "dead_letter_files": [],
        "last_scan_at": None,
        "last_scan_summary": None,
        "warnings": [],
        "roots": [],
    }


def _build_detailed_health(container: ServiceContainer) -> dict[str, Any]:
    cache = get_cache_manager()
    cache_stats = cache.stats()

    readiness = container.orchestrator.get_readiness_status()
    retention_status = retention.status(container)
    artifact_status = container.orchestrator.get_artifact_build_status()
    corpus_report = get_corpus_health_checker(container.retrieval_engine).generate_report()
    watcher_status = _watcher_status_payload(container)

    artifact_failed = any(
        isinstance(state, dict) and state.get("status") == "failed"
        for state in artifact_status.values()
    )
    retention_error = retention_status.get("last_error")
    watcher_degraded = bool(watcher_status.get("enabled")) and not bool(watcher_status.get("healthy", True))

    if not readiness.get("ready", False) or readiness.get("level") == "not_ready":
        overall_status = "unhealthy"
    elif (
        readiness.get("level") == "degraded"
        or bool(retention_error)
        or artifact_failed
        or corpus_report.overall_status in {"warning", "critical"}
        or watcher_degraded
    ):
        overall_status = "degraded"
    else:
        overall_status = "healthy"

    return {
        "status": overall_status,
        "readiness": readiness,
        "components": {
            "telemetry": {
                "status": "ok",
                "trace_count": len(container.telemetry.list()),
            },
            "embedding_cache": {
                "status": "ok",
                "size": cache_stats["embeddings"]["size"],
                "hit_rate": cache_stats["embeddings"]["hit_rate"],
            },
            "query_cache": {
                "status": "ok",
                "size": cache_stats["queries"]["size"],
                "hit_rate": cache_stats["queries"]["hit_rate"],
            },
            "models": container.orchestrator.get_model_status(),
            "retention": {
                "status": "error" if retention_error else "ok",
                "enforcement": retention_status.get("enforcement"),
                "last_error": retention_error,
                "overdue": retention_status.get("overdue"),
            },
            "artifacts": artifact_status,
            "corpus_health": {
                "status": corpus_report.overall_status,
                "summary": (
                    f"{corpus_report.healthy_count} healthy, "
                    f"{corpus_report.warning_count} warnings, "
                    f"{corpus_report.critical_count} critical"
                ),
                "stats": names_shown(container, corpus_report.stats.to_dict()),
            },
            "folder_watcher": watcher_status,
        },
    }


@router.get("/health/detailed")
def detailed_health(container: ServiceContainer = Depends(get_container)):
    """Get detailed, truthful system health status across all components."""
    return _build_detailed_health(container)


@router.get("/watchers")
def get_watchers_status(container: ServiceContainer = Depends(get_container)):
    """Return status of configured local folder watchers."""
    return _watcher_status_payload(container)


@router.post("/watchers/dirs")
async def add_watcher_dir(
    payload: WatchDirRequest,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    """Validate, persist, and begin watching a new local directory."""
    watcher = get_or_create_folder_watcher(container)
    try:
        status = await watcher.add_watch_dir(payload.path)
    except WatchDirConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except WatchDirError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    audit_trail.record(request, AuditAction.CONFIG_CHANGE, {
        "action": "folder_watcher_add_dir",
        "path": payload.path,
        "watch_dir_count": len(status["watch_dirs"]),
    })
    return _watcher_shown(container, status)


@router.delete("/watchers/dirs")
async def remove_watcher_dir(
    request: Request,
    path: str | None = Query(default=None),
    payload: WatchDirRequest | None = Body(default=None),
    container: ServiceContainer = Depends(get_container),
):
    """Stop watching a configured local directory and persist the change."""
    target_path = path if path is not None else (payload.path if payload is not None else None)
    if target_path is None or not target_path.strip():
        raise HTTPException(
            status_code=400,
            detail="Missing required 'path' query parameter or JSON body field.",
        )

    watcher = get_or_create_folder_watcher(container)
    try:
        status = await watcher.remove_watch_dir(target_path)
    except WatchDirNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WatchDirError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    audit_trail.record(request, AuditAction.CONFIG_CHANGE, {
        "action": "folder_watcher_remove_dir",
        "path": target_path,
        "watch_dir_count": len(status["watch_dirs"]),
    })
    return _watcher_shown(container, status)


@router.patch("/watchers/config")
async def update_watcher_config(
    payload: WatcherConfigUpdateRequest,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    """Update and persist runtime folder watcher settings."""
    watcher = get_or_create_folder_watcher(container)
    try:
        status = await watcher.update_config(
            interval_seconds=payload.interval_seconds,
            stability_seconds=payload.stability_seconds,
            recursive=payload.recursive,
            max_file_bytes=payload.max_file_bytes,
        )
    except WatchDirError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    audit_trail.record(request, AuditAction.CONFIG_CHANGE, {
        "action": "folder_watcher_update_config",
        "fields": sorted(payload.model_fields_set),
    })
    return _watcher_shown(container, status)


@router.post("/watchers/scan")
async def trigger_watcher_scan(
    request: Request,
    force: bool = False,
    retry_failed: bool = False,
    container: ServiceContainer = Depends(get_container),
):
    """Trigger an immediate folder watcher scan."""
    watcher = get_or_create_folder_watcher(container)
    if not watcher.enabled:
        result: dict[str, Any] = {
            "enabled": False,
            "message": "Folder watcher is not enabled. Set AUTORAG_WATCH_DIRS or add a watched directory.",
        }
    else:
        result = names_shown(container, await watcher.scan_once(force=force, retry_failed=retry_failed))

    audit_trail.record(request, AuditAction.SYSTEM, {
        "action": "folder_watcher_scan",
        "force": force,
        "retry_failed": retry_failed,
        "enabled": bool(result.get("enabled", False)),
    })
    return result


@router.get("/stream")
async def stream_monitoring_telemetry(
    request: Request,
    interval_seconds: float = Query(default=2.0, ge=0.05, le=30.0),
    max_events: int = Query(default=300, ge=1, le=3600),
    container: ServiceContainer = Depends(get_container),
):
    """Bounded, event-driven SSE stream of live readiness, corpus, watcher, and artifact snapshots."""
    if not _acquire_sse_slot():
        raise HTTPException(
            status_code=429,
            detail="Too many concurrent monitoring stream clients.",
            headers={"Retry-After": "5"},
        )

    hub = get_monitoring_event_hub()
    try:
        queue = hub.subscribe(asyncio.get_running_loop())
    except Exception:
        _release_sse_slot()
        raise

    release_lock = threading.Lock()
    released = False

    def _release() -> None:
        nonlocal released
        with release_lock:
            if released:
                return
            released = True
        hub.unsubscribe(queue)
        _release_sse_slot()

    async def event_generator() -> AsyncIterator[str]:
        sent = 0
        trigger = "initial"
        last_wire_activity = time.monotonic()
        try:
            while sent < max_events:
                if await request.is_disconnected():
                    break
                health = await run_in_threadpool(_build_detailed_health, container)
                snapshot = {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "trigger": trigger,
                    "status": health["status"],
                    "readiness": health["readiness"],
                    "corpus_health": health["components"]["corpus_health"],
                    "watchers": health["components"]["folder_watcher"],
                    "artifacts": health["components"]["artifacts"],
                }
                yield f"event: snapshot\ndata: {json.dumps(snapshot, default=str)}\n\n"
                sent += 1
                last_wire_activity = time.monotonic()
                if sent >= max_events:
                    break

                next_poll_at = last_wire_activity + interval_seconds
                trigger = "poll"
                while True:
                    if await request.is_disconnected():
                        return
                    now = time.monotonic()
                    remaining = next_poll_at - now
                    if remaining <= 0:
                        trigger = "poll"
                        break

                    wait_slice = min(0.25, remaining)
                    try:
                        ev = await asyncio.wait_for(queue.get(), timeout=wait_slice)
                    except TimeoutError:
                        idle_now = time.monotonic()
                        if (
                            (idle_now - last_wire_activity) >= MONITORING_KEEPALIVE_SECONDS
                            and (next_poll_at - idle_now) > 0.25
                        ):
                            if await request.is_disconnected():
                                return
                            yield ": keepalive\n\n"
                            last_wire_activity = idle_now
                        continue
                    else:
                        latest = ev
                        while True:
                            try:
                                latest = queue.get_nowait()
                            except asyncio.QueueEmpty:
                                break
                        event_type = str(latest.get("type") or "").strip()
                        if event_type:
                            trigger = event_type
                            break
        except asyncio.CancelledError:
            return
        finally:
            _release()

    return _MonitoringEventStreamResponse(
        event_generator(),
        on_release=_release,
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

"""Delete documents and traces older than the data policy's retention periods (#173).

``plan`` says what is past the periods. ``purge`` deletes it, whatever the
enforcement mode: the scheduled run calls it only when
``data_policy.retention_enforcement`` is ``enforce``, and ``POST
/retention/purge`` calls it when an operator asks. A period of zero days
means no automatic deletion for that store.

What is covered:
- documents, by the time their text was stored (``text_stored_at``, server
  owned), with their ACL, trust and scan rows, LangExtract artifact and index
  entries; the query caches, conversation memory, every trace, the last trace
  bundle and the training logs are cleared once per batch, as ``DELETE
  /documents/{id}`` does;
- traces, by completion time, with the last trace bundle held in memory,
  disk query cache rows and training-log files of the same age.

Not covered by age: conversation memory (it lives in memory and is cleared
whenever a document is deleted), the audit log, evaluation reports, config
snapshots and backups.

Traces are kept in memory by each process and written whole, so with more
than one worker process a purge in one is undone by the next write in another.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from . import audit as _audit
from .audit import AuditAction, AuditEntry
from .cache import get_cache_manager
from .decision_logger import get_decision_logger
from .own_files import not_deleted
from .document_acl import get_acl_store
from .ingest import _INDEX_LOCK
from .persistence import get_disk_query_cache

logger = logging.getLogger(__name__)

DAY_SECONDS = 86400.0
SCHEDULE_SECONDS = 3600

COVERED = [
    "documents: text, ACL, trust and scan rows, LangExtract artifact, index entries, exam questions and quotes",
    "query caches, conversation memory, traces, the last trace bundle and training logs: "
    "cleared when any document is deleted",
    "traces, the last trace bundle, disk query cache rows and training logs older than the trace period",
]
NOT_COVERED = ["conversation memory by age", "audit log", "evaluation reports", "config snapshots", "backups"]

_purge_lock = threading.Lock()
# Set at shutdown. A purge that takes the lock after that returns without deleting.
_stopping = threading.Event()
_state_lock = threading.Lock()
_last_runs: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class OverdueDocument:
    id: str
    title: str
    age_days: float


@dataclass(frozen=True)
class RetentionPlan:
    enforcement: str
    document_retention_days: int
    trace_retention_days: int
    documents: list[OverdueDocument]
    trace_count: int
    oldest_trace: datetime | None
    # What else the trace period removes.
    trace_bundle: bool
    query_cache_rows: int
    training_log_files: int
    # None when the period is zero: nothing in that store is deleted.
    document_cutoff: float | None
    trace_cutoff: datetime | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "enforcement": self.enforcement,
            "document_retention_days": self.document_retention_days,
            "trace_retention_days": self.trace_retention_days,
            "documents": [asdict(doc) for doc in self.documents],
            "trace_count": self.trace_count,
            "oldest_trace": self.oldest_trace.isoformat() if self.oldest_trace else None,
            "trace_bundle": self.trace_bundle,
            "query_cache_rows": self.query_cache_rows,
            "training_log_files": self.training_log_files,
            # Deleting any document clears every cached answer, whatever its age.
            "clears_query_cache": bool(self.documents),
        }


def plan(container: Any, now: float | None = None, *, for_status: bool = False,
         policy: Any = None) -> RetentionPlan:
    """What is past the retention periods in the config as stored now.

    ``for_status`` leaves out the trace bundle, query cache and training log
    counts. Status is read on every policy, posture and install report
    request, and must not depend on those stores opening. ``policy`` is the
    data policy to plan by, when the caller has already read it.
    """
    now = time.time() if now is None else now
    policy = policy or container.config_store.read().data_policy
    doc_days, trace_days = policy.document_retention_days, policy.trace_retention_days
    doc_cutoff = None
    if doc_days > 0:
        try:
            doc_cutoff = now - doc_days * DAY_SECONDS
        except OverflowError:
            # A period too long for a float: nothing is that old.
            doc_cutoff = None
    trace_cutoff = None
    if trace_days > 0:
        try:
            trace_cutoff = datetime.fromtimestamp(now - trace_days * DAY_SECONDS, UTC)
        except (OverflowError, OSError, ValueError):
            # A period that reaches back before any date: nothing is that old.
            trace_cutoff = None
    documents = [] if doc_cutoff is None else [
        OverdueDocument(id=doc_id, title=title, age_days=round((now - stored_at) / DAY_SECONDS, 2))
        for doc_id, title, stored_at in container.document_store.stored_before(doc_cutoff)
    ]
    trace_count, oldest = (0, None) if trace_cutoff is None else container.telemetry.completed_before(trace_cutoff)
    bundle, rows, files = False, 0, 0
    if trace_cutoff is not None and not for_status:
        bundle = container.orchestrator.forget_trace_bundle_before(trace_cutoff, dry_run=True)
        rows = get_disk_query_cache().count_created_before(trace_cutoff.timestamp())
        files = len(get_decision_logger().files_before(trace_cutoff))
    return RetentionPlan(
        enforcement=policy.retention_enforcement,
        document_retention_days=doc_days,
        trace_retention_days=trace_days,
        documents=documents,
        trace_count=trace_count,
        oldest_trace=oldest,
        trace_bundle=bundle,
        query_cache_rows=rows,
        training_log_files=files,
        document_cutoff=doc_cutoff,
        trace_cutoff=trace_cutoff,
    )


def _audit_delete(details: dict[str, Any], user_id: str | None, ip_address: str | None,
                  success: bool = True) -> None:
    """Raises if the entry cannot be written, which stops the purge."""
    _audit.get_audit_log().log(AuditEntry(
        timestamp=datetime.now(UTC),
        action=AuditAction.DELETE,
        details={"source": "retention", **details},
        user_id=user_id,
        ip_address=ip_address,
        success=success,
    ))


def _attempt_all(steps: list[Callable[[], Any]]) -> None:
    """Run every step even if one fails, then raise the first failure."""
    first: Exception | None = None
    for step in steps:
        try:
            step()
        except Exception as exc:
            logger.exception("A retention cleanup step failed")
            first = first or exc
    if first is not None:
        raise first


def _purge_documents(container: Any, planned: RetentionPlan, result: dict[str, Any],
                     user_id: str | None, ip_address: str | None) -> None:
    """Runs under the index lock, which ``purge`` holds from before the plan was made."""
    if not planned.documents or planned.document_cutoff is None:
        return
    store = container.document_store
    deleted: list[str] = []
    try:
        for doc in planned.documents:
            details = {
                "document_id": doc.id,
                "title": doc.title,
                "age_days": doc.age_days,
                "document_retention_days": planned.document_retention_days,
            }
            # The DELETE checks the age again, so text written since the
            # plan is kept. The audit entry is written inside the same
            # transaction: if it cannot be written the row is not deleted.
            if store.delete_if_stored_before(
                doc.id,
                planned.document_cutoff,
                before_commit=lambda details=details: _audit_delete(details, user_id, ip_address),
            ):
                deleted.append(doc.id)
                # At once, before the next row and the cleanup below: a graph
                # or tree build that began before this delete starts no
                # further model call and publishes nothing. A failure is
                # raised by the forget step below.
                try:
                    container.orchestrator.forget_derived_artifacts()
                except Exception:
                    logger.exception("Could not forget derived artifacts right after a retention delete")
    finally:
        result["documents_deleted"] = len(deleted)
        if deleted:
            # What DELETE /documents/{id} does after the row is gone, once per
            # batch. The rows are gone and no later run will find them, so
            # every step is attempted. The ACLs go last: until the rebuild the
            # index still holds the text, and a missing ACL reads as public
            # under the default.
            def rebuild() -> None:
                # One step: after a failed rebuild there is nothing to take,
                # and the forgotten graph and trees stay forgotten.
                generation = container.orchestrator.derived_generation
                container.retrieval_engine.build(vectors=False)
                container.orchestrator.take_derived_artifacts_after_rebuild(generation)
                container.ingest.read_soon()

            cleared: dict[str, Any] = {}
            try:
                _attempt_all([
                    lambda: get_cache_manager().queries.invalidate_all(),
                    lambda: get_disk_query_cache().clear(),
                    lambda: container.memory.clear_all(),
                    # Before the rebuild, so a failed rebuild leaves no graph or
                    # tree text from the deleted documents.
                    lambda: container.orchestrator.forget_derived_artifacts(),
                    lambda: container.exam.forget_deleted(),
                    # Finished answers saved elsewhere. A trace records no
                    # source document ids, so every one is cleared (#210).
                    lambda: cleared.update(traces_cleared=container.telemetry.clear()),
                    lambda: cleared.update(trace_bundle_cleared=container.orchestrator.forget_trace_bundle()),
                    lambda: cleared.update(training_log_files_cleared=get_decision_logger().clear()),
                    rebuild,
                    *[lambda doc_id=doc_id: container.ingest.remove_document_artifacts(doc_id) for doc_id in deleted],
                    *[lambda doc_id=doc_id: get_acl_store().delete(doc_id) for doc_id in deleted],
                ])
            except Exception as exc:
                result.update(cleared)
                try:
                    _audit_delete({"kind": "saved_answers", "stage": "failed", "error": type(exc).__name__,
                                   **cleared}, user_id, ip_address, success=False)
                except Exception:
                    logger.exception("Could not audit a failed retention cleanup")
                raise
            cleared.update(not_deleted(container))
            result.update(cleared)
            _audit_delete({"kind": "saved_answers", "documents_deleted": len(deleted), **cleared},
                          user_id, ip_address)


def _purge_traces(container: Any, planned: RetentionPlan, result: dict[str, Any],
                  user_id: str | None, ip_address: str | None) -> None:
    cutoff = planned.trace_cutoff
    if cutoff is None:
        return
    if not (planned.trace_count or planned.query_cache_rows or planned.training_log_files or planned.trace_bundle):
        return
    # Written before anything is removed: if it cannot be written, nothing
    # is. It records what was about to be removed, and says so.
    _audit_delete({
        "kind": "traces",
        "stage": "before_delete",
        "count": planned.trace_count,
        "oldest": planned.oldest_trace.isoformat() if planned.oldest_trace else None,
        "trace_bundle": planned.trace_bundle,
        "query_cache_rows": planned.query_cache_rows,
        "training_log_files": planned.training_log_files,
        "trace_retention_days": planned.trace_retention_days,
    }, user_id, ip_address)
    try:
        result["traces_deleted"], _ = container.telemetry.remove_completed_before(cutoff)
        container.orchestrator.forget_trace_bundle_before(cutoff)
        result["query_cache_rows_deleted"] = get_disk_query_cache().delete_created_before(cutoff.timestamp())
        for path in get_decision_logger().files_before(cutoff):
            path.unlink(missing_ok=True)
            result["training_log_files_deleted"] += 1
    except Exception as exc:
        # A second entry, so the first is not read as a completed deletion.
        try:
            _audit_delete({
                "kind": "traces",
                "stage": "failed",
                "error": type(exc).__name__,
                "traces_deleted": result["traces_deleted"],
                "query_cache_rows_deleted": result["query_cache_rows_deleted"],
                "training_log_files_deleted": result["training_log_files_deleted"],
            }, user_id, ip_address, success=False)
        except Exception:
            logger.exception("Could not audit a failed trace purge")
        raise


def purge(container: Any, now: float | None = None, *, only_if_enforced: bool = False,
          user_id: str | None = None, ip_address: str | None = None) -> dict[str, Any] | None:
    """Delete what is past the retention periods. Raises, after recording the error, if a step fails.

    The policy is read after both locks are held, so a run that waited for
    another purge or for an index build acts on the config as it is now, not
    as it was when it was asked. With ``only_if_enforced`` it returns None
    unless the mode is ``enforce``. Returns None once shutdown has begun.
    """
    with _purge_lock:
        if _stopping.is_set():
            return None
        result: dict[str, Any] = {
            "documents_deleted": 0,
            "traces_deleted": 0,
            "query_cache_rows_deleted": 0,
            "training_log_files_deleted": 0,
            # Cleared because a document was deleted, whatever their age.
            "traces_cleared": 0,
            "trace_bundle_cleared": False,
            "training_log_files_cleared": 0,
        }
        try:
            # Held from before the plan so an ingest build queued earlier
            # cannot index a document after it is deleted here: the build
            # checks the document still exists under the same lock.
            with container.retrieval_engine.hurry(), _INDEX_LOCK:
                # Again after the wait for the index lock: shutdown may have begun.
                if _stopping.is_set():
                    return None
                # The mode first, and nothing else unless it says enforce: a
                # scheduled run in report mode opens no store.
                # One read: the mode and the periods come from the same policy.
                policy = container.config_store.read().data_policy
                if only_if_enforced and policy.retention_enforcement != "enforce":
                    return None
                planned = plan(container, now, policy=policy)
                _purge_documents(container, planned, result, user_id, ip_address)
            _purge_traces(container, planned, result, user_id, ip_address)
            if left := not_deleted(container):
                result.update(left)
                logger.warning("Retention: %s", left["not_deleted"])
        except Exception as exc:
            _record_run(container, result, f"{type(exc).__name__}: {exc}")
            raise
        _record_run(container, result, None)
        return {**result, "plan": planned.to_dict()}


def run_if_enforced(container: Any, now: float | None = None) -> dict[str, Any] | None:
    """The scheduled run: purge only when the stored config says ``enforce``."""
    return purge(container, now, only_if_enforced=True)


def stop_and_wait(timeout: float = 30.0) -> None:
    """Shutdown: no purge starts after this, and one that is running gets ``timeout`` seconds to finish.

    A run already handed to its thread but not yet started sees the flag and
    deletes nothing. The wait is bounded so a stalled index build cannot hold
    shutdown open.
    """
    _stopping.set()
    if _purge_lock.acquire(timeout=timeout):
        _purge_lock.release()


def resume() -> None:
    """Startup: allow purges again in a process that was stopped before."""
    _stopping.clear()


async def run_periodically(container: Any, interval_seconds: float = SCHEDULE_SECONDS) -> None:
    """Run at start and then every interval, off the event loop, reading the config each time."""
    while True:
        try:
            await asyncio.to_thread(run_if_enforced, container)
        except Exception:
            logger.exception("Retention run failed")
        await asyncio.sleep(interval_seconds)


def _record_run(container: Any, result: dict[str, Any], error: str | None) -> None:
    with _state_lock:
        _last_runs[container] = {**result, "completed_at": datetime.now(UTC).isoformat(), "error": error}


def last_run(container: Any) -> dict[str, Any] | None:
    with _state_lock:
        run = _last_runs.get(container)
        return dict(run) if run else None


def status(container: Any, now: float | None = None) -> dict[str, Any]:
    """The retention block of ``/config/policy`` and the input to the posture check."""
    planned = plan(container, now, for_status=True)
    run = last_run(container)
    return {
        "enforcement": planned.enforcement,
        "document_retention_days": planned.document_retention_days,
        "trace_retention_days": planned.trace_retention_days,
        "schedule": "At startup and hourly, when enforcement is 'enforce'. Zero days means no automatic deletion.",
        "overdue": {
            "documents": len(planned.documents),
            "traces": planned.trace_count,
            "oldest_document_age_days": max((doc.age_days for doc in planned.documents), default=None),
            "oldest_trace": planned.oldest_trace.isoformat() if planned.oldest_trace else None,
        },
        "last_run": run,
        "last_error": run["error"] if run else None,
        "covers": COVERED,
        "not_covered": NOT_COVERED,
    }


__all__ = ["OverdueDocument", "RetentionPlan", "last_run", "plan", "purge", "run_if_enforced",
           "resume", "run_periodically", "status", "stop_and_wait"]

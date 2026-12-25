"""One question on its way to an answer: its inputs, its callbacks and the steps recorded so far."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .telemetry import PipelineStep

logger = logging.getLogger("autorag.pipeline")

STAGE_MESSAGES = {
    "cache": "Checking for a saved answer...",
    "planning": "Planning the search...",
    "graph_build": "Building the knowledge graph...",
    "gatherer": "Searching your documents...",
    "graph_retrieval": "Reading the knowledge graph...",
    "retrieval": "Reading what was found...",
    "second_step": "Looking for the words that are still missing...",
    "evidence": "Choosing the passages to read...",
    "conflict_detection": "Checking whether the sources disagree...",
    "generation": "Writing the answer...",
    "verification": "Checking the answer against its sources...",
    "extracting_graph": "Building the knowledge graph...",
    "summarizing_communities": "Grouping related topics...",
    "building_hierarchy": "Building document overviews...",
}


def _pipeline_step_log_record(trace_id: str, step: PipelineStep) -> dict[str, Any]:
    """Build a safe pipeline-step log record without step details.

    Pipeline step details can contain user prompts, retrieved document text or
    other sensitive data. Those details remain available through the in-process
    callback and telemetry trace store, but application logs should only
    receive non-sensitive execution metadata.
    """
    return {
        "event": "pipeline_step",
        "trace_id": trace_id,
        "name": step.name,
        "duration_ms": step.duration_ms,
        "status": step.status,
    }


@dataclass
class OpenStep:
    """A step that is still running. Its details and status are recorded when it ends."""

    details: dict[str, Any] = field(default_factory=dict)
    status: str = "completed"


@dataclass
class AnswerRequest:
    query: str
    redactor: Any
    trace_id: str = ""
    document_ids: list[str] | None = None
    history: list[dict[str, str]] | None = None
    conversation_id: str | None = None
    memory_context: str = ""
    runtime_profile: dict[str, Any] = field(default_factory=dict)
    on_step: Callable[[PipelineStep], None] | None = None
    on_token: Callable[[str], None] | None = None
    on_stage: Callable[[str], None] | None = None
    on_progress: Callable[[dict], None] | None = None
    # What the search uses. A follow-up question carries the question it follows.
    search_query: str = ""
    # The searches of this question had no embeddings to compare, so they only found shared words.
    keywords_only: bool = False
    # A search was stopped because the index or stored documents were being updated.
    search_aborted: bool = False
    steps: list[PipelineStep] = field(default_factory=list)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    _started: float = field(default_factory=time.perf_counter)
    _stage: tuple[str, float] = ("", 0.0)

    @property
    def is_follow_up(self) -> bool:
        return self.search_query != self.query

    @property
    def duration_ms(self) -> float:
        return round((time.perf_counter() - self._started) * 1000, 2)

    def progress(
        self,
        stage: str,
        detail: str | None = None,
        progress: float | None = None,
        items_done: int | None = None,
        items_total: int | None = None,
    ) -> None:
        """Tell the client which stage is running and how far it is."""
        if self.on_progress is None:
            return
        now = time.perf_counter()
        if stage != self._stage[0]:
            self._stage = (stage, now)
        stage_elapsed_ms = round((now - self._stage[1]) * 1000, 1)
        event: dict[str, Any] = {
            "stage": stage,
            "message": STAGE_MESSAGES.get(stage, f"Processing {stage}..."),
            "trace_id": self.trace_id,
            "elapsed_ms": round((now - self._started) * 1000, 1),
            "stage_elapsed_ms": stage_elapsed_ms,
        }
        if detail:
            event["detail"] = detail
        if progress is not None:
            event["progress"] = round(progress, 2)
        elif items_done is not None and items_total:
            event["progress"] = round(items_done / items_total, 2)
            event.setdefault("detail", f"Processing {items_done} of {items_total}")
            if items_done > 0:
                event["estimated_remaining_ms"] = round(
                    stage_elapsed_ms / items_done * (items_total - items_done), 1
                )
        self.on_progress(event)

    def record(self, step: PipelineStep) -> None:
        # Step details can carry document or model text.
        step = self.redactor.step(step)
        self.steps.append(step)
        if self.on_step:
            self.on_step(step)
        logger.info(json.dumps(_pipeline_step_log_record(self.trace_id, step)))

    def note(self, name: str, details: dict[str, Any], status: str = "completed") -> None:
        """Record something that took no time of its own."""
        now = datetime.now(UTC)
        self.record(PipelineStep(
            name=name, started_at=now, completed_at=now, duration_ms=0.0, details=details, status=status,
        ))

    @contextmanager
    def step(self, name: str, detail: str | None = None) -> Iterator[OpenStep]:
        """Announce a stage, time it, and record it when it ends, also when it raises."""
        if self.on_stage:
            self.on_stage(name)
        self.progress(name, detail)
        started_at, start = datetime.now(UTC), time.perf_counter()
        step = OpenStep()
        try:
            yield step
        except BaseException as exc:
            step.status = "failed"
            step.details["error"] = self.redactor.error(exc)
            raise
        finally:
            self.record(PipelineStep(
                name=name,
                started_at=started_at,
                completed_at=datetime.now(UTC),
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                details=step.details,
                status=step.status,
            ))

"""RAG decision logging for future fine-tuning.

Logs all RAG pipeline decisions for training data collection:
- Gate decisions (retrieve/no-retrieve/clarify)
- Route decisions (single/iterative/graph/raptor)
- Retrieval evaluator verdicts
- Answer quality assessments

This data can be used to fine-tune:
- Gating models (when to retrieve)
- Routing models (how to retrieve)
- Rerankers (with hard negatives)
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .own_files import OwnList, is_away, is_linked, plain_file, say_what_stays
from .paths import bind_to_data_dir, data_path, is_stale
from .persistence import _atomic_write_text

logger = logging.getLogger(__name__)


@dataclass
class GateDecisionLog:
    """Log of a gating decision."""
    query: str
    decision: str  # no_retrieval, single, iterative, clarify
    confidence: float
    reasoning: str
    outcome_quality: float | None = None  # Filled after answer evaluation
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    # Server-generated id of the request that made this decision. Outcomes are
    # matched on it, because two questions can be the same text once redacted.
    request_id: str = ""


@dataclass
class RouteDecisionLog:
    """Log of a routing decision."""
    query: str
    decision: str  # single, iterative, graph, raptor, hybrid_heavy
    features: dict[str, Any]
    suggested_k: int
    use_rerank: bool
    max_iterations: int
    outcome_quality: float | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    # Server-generated id of the request that made this decision. Outcomes are
    # matched on it, because two questions can be the same text once redacted.
    request_id: str = ""


@dataclass
class RetrievalVerdictLog:
    """Log of retrieval quality verdict."""
    query: str
    verdict: str  # correct, ambiguous, incorrect, low_coverage
    confidence: float
    chunks_count: int
    iteration: int
    corrective_action: str | None = None
    coverage_ratio: float | None = None
    missing_aspects: list[str] = field(default_factory=list)
    outcome_helped: bool | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass
class AnswerQualityLog:
    """Log of answer quality assessment."""
    query: str
    answer_length: int
    chunks_used: int
    faithfulness: float
    answer_relevance: float
    context_precision: float
    context_recall: float
    overall_score: float
    reflection_quality: str
    should_retry: bool
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass
class HardNegativeExample:
    """Example for hard-negative training of reranker."""
    query: str
    positive_chunk: str  # Chunk that led to good answer
    positive_score: float
    hard_negative_chunk: str  # Chunk that was retrieved but not helpful
    hard_negative_score: float
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


# The file names _flush_logs writes, without the timestamp.
_LOG_NAMES = frozenset({"gate_decisions", "route_decisions", "retrieval_verdicts", "answer_quality", "hard_negatives"})


def _flushed_at(path: Path, strict: bool = False) -> datetime | None:
    """When this logger flushed ``path``, or None if it is not a file this logger writes.

    Only the files this logger writes: another .jsonl kept beside them is not
    ours to delete, whatever its name ends with.
    """
    if path.stem[:-16] not in _LOG_NAMES or path.stem[-16:-15] != "_" or not plain_file(path, strict):
        return None
    try:
        return datetime.strptime(path.stem[-15:], "%Y%m%d_%H%M%S").replace(tzinfo=UTC)
    except ValueError:
        return None


class RAGDecisionLogger:
    """Logger for RAG pipeline decisions for training data collection.

    Collects:
    - Gate decisions for teaching when to retrieve
    - Route decisions for teaching how to retrieve
    - Retrieval verdicts for teaching quality assessment
    - Answer quality for reward signals
    - Hard negatives for reranker training
    """

    def __init__(self, log_dir: str | Path | None = None):
        """Initialize logger with output directory.

        Args:
            log_dir: Directory to store log files. Defaults to
                <data dir>/rag_training_logs.
        """
        self.log_dir = Path(log_dir) if log_dir is not None else data_path("rag_training_logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._own = OwnList(self.log_dir)

        self._gate_logs: list[GateDecisionLog] = []
        self._route_logs: list[RouteDecisionLog] = []
        self._verdict_logs: list[RetrievalVerdictLog] = []
        self._quality_logs: list[AnswerQualityLog] = []
        self._hard_negatives: list[HardNegativeExample] = []

        self._flush_threshold = 100
        # Held by ``clear`` and by a request's writer around each entry, so an
        # entry is either cleared by a delete or written after it under the
        # request's own check.
        self._lock = threading.RLock()

    def log_gate_decision(
        self,
        query: str,
        decision: str,
        confidence: float,
        reasoning: str,
        request_id: str = "",
    ) -> None:
        """Log a gating decision."""
        log = GateDecisionLog(
            query=query,
            decision=decision,
            confidence=confidence,
            reasoning=reasoning,
            request_id=request_id,
        )
        with self._lock:
            self._gate_logs.append(log)
            self._maybe_flush()

    def log_route_decision(
        self,
        query: str,
        decision: str,
        features: dict[str, Any],
        suggested_k: int,
        use_rerank: bool,
        max_iterations: int,
        request_id: str = "",
    ) -> None:
        """Log a routing decision."""
        log = RouteDecisionLog(
            query=query,
            decision=decision,
            features=features,
            suggested_k=suggested_k,
            use_rerank=use_rerank,
            max_iterations=max_iterations,
            request_id=request_id,
        )
        with self._lock:
            self._route_logs.append(log)
            self._maybe_flush()

    def log_retrieval_verdict(
        self,
        query: str,
        verdict: str,
        confidence: float,
        chunks_count: int,
        iteration: int,
        corrective_action: str | None = None,
        coverage_ratio: float | None = None,
        missing_aspects: list[str] | None = None,
    ) -> None:
        """Log a retrieval quality verdict."""
        log = RetrievalVerdictLog(
            query=query,
            verdict=verdict,
            confidence=confidence,
            chunks_count=chunks_count,
            iteration=iteration,
            corrective_action=corrective_action,
            coverage_ratio=coverage_ratio,
            missing_aspects=missing_aspects or [],
        )
        with self._lock:
            self._verdict_logs.append(log)
            self._maybe_flush()

    def log_answer_quality(
        self,
        query: str,
        answer_length: int,
        chunks_used: int,
        faithfulness: float,
        answer_relevance: float,
        context_precision: float,
        context_recall: float,
        overall_score: float,
        reflection_quality: str,
        should_retry: bool,
    ) -> None:
        """Log answer quality assessment."""
        log = AnswerQualityLog(
            query=query,
            answer_length=answer_length,
            chunks_used=chunks_used,
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_precision=context_precision,
            context_recall=context_recall,
            overall_score=overall_score,
            reflection_quality=reflection_quality,
            should_retry=should_retry,
        )
        with self._lock:
            self._quality_logs.append(log)
            self._maybe_flush()

    def log_hard_negative(
        self,
        query: str,
        positive_chunk: str,
        positive_score: float,
        hard_negative_chunk: str,
        hard_negative_score: float,
    ) -> None:
        """Log a hard negative example for reranker training."""
        example = HardNegativeExample(
            query=query,
            positive_chunk=positive_chunk,
            positive_score=positive_score,
            hard_negative_chunk=hard_negative_chunk,
            hard_negative_score=hard_negative_score,
        )
        with self._lock:
            self._hard_negatives.append(example)
            self._maybe_flush()

    def update_outcome(
        self,
        query: str,
        outcome_quality: float,
        request_id: str = "",
    ) -> None:
        """Update logs with final outcome quality.

        Links quality back to decisions for reward signals. When the caller
        gives a request id, the decision is matched on it. Matching on the
        question text alone hands one request's score to another whenever two
        questions read the same, which is common once personal data in them
        has been redacted ("Find records for [EMAIL_REDACTED]").
        """
        def owns(log: GateDecisionLog | RouteDecisionLog) -> bool:
            if log.outcome_quality is not None:
                return False
            if request_id:
                return log.request_id == request_id
            return log.query == query

        with self._lock:
            for log in self._gate_logs[-10:]:  # Check recent logs
                if owns(log):
                    log.outcome_quality = outcome_quality
                    break

            for log in self._route_logs[-10:]:
                if owns(log):
                    log.outcome_quality = outcome_quality
                    break

    def _maybe_flush(self) -> None:
        """Flush to disk if threshold reached."""
        with self._lock:
            total = (
                len(self._gate_logs) +
                len(self._route_logs) +
                len(self._verdict_logs) +
                len(self._quality_logs) +
                len(self._hard_negatives)
            )
            if total >= self._flush_threshold:
                try:
                    self.flush()
                except TimeoutError:  # Another process is saving. What isn't written stays here, and the next entry tries again.
                    logger.warning("The training logs were not written yet: another process is saving")

    def flush(self) -> None:
        """Flush all logs to disk."""
        with self._lock:
            timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

            if self._gate_logs:
                self._write_logs(f"gate_decisions_{timestamp}.jsonl", self._gate_logs)
                self._gate_logs = []

            if self._route_logs:
                self._write_logs(f"route_decisions_{timestamp}.jsonl", self._route_logs)
                self._route_logs = []

            if self._verdict_logs:
                self._write_logs(f"retrieval_verdicts_{timestamp}.jsonl", self._verdict_logs)
                self._verdict_logs = []

            if self._quality_logs:
                self._write_logs(f"answer_quality_{timestamp}.jsonl", self._quality_logs)
                self._quality_logs = []

            if self._hard_negatives:
                self._write_logs(f"hard_negatives_{timestamp}.jsonl", self._hard_negatives)
                self._hard_negatives = []

    def _write_logs(self, filename: str, logs: list) -> None:
        """Write logs to JSONL file."""
        with self._lock, self._own.alone():
            filepath = self._free_place(self.log_dir / filename)
            text = "".join(json.dumps(asdict(log)) + "\n" for log in logs)
            before = filepath.read_text(encoding="utf-8") if filepath.exists() else ""
            if not before or self._own.holds(filepath):
                self._own.note(filepath.name, (before + text).replace("\n", os.linesep).encode())
            if is_linked(self.log_dir):  # Whole or not at all, because half a log would be in no list.
                with self._own.saving() as begin:
                    _atomic_write_text(filepath, before + text, begin)
                return
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(text)

    def _free_place(self, path: Path) -> Path:
        """In a linked folder another installation can have a log of the same second. Then the next free second is taken."""
        while is_linked(self.log_dir):
            try:
                path.open("xb").close()
                break
            except FileExistsError:
                if self._own.holds(path):
                    break
                then = datetime.strptime(path.stem[-15:], "%Y%m%d_%H%M%S") + timedelta(seconds=1)
                path = path.with_name(f"{path.stem[:-15]}{then:%Y%m%d_%H%M%S}.jsonl")
        return path

    def files_before(self, cutoff: datetime) -> list[Path]:
        """Log files flushed before ``cutoff``.

        A file is named for the time it was flushed, and holds entries from
        that time or earlier. Files whose names carry no timestamp are left out.
        """
        with self._lock:
            old = [path for path in self.log_dir.glob("*.jsonl") if (flushed := _flushed_at(path)) is not None and flushed < cutoff]
            stays = self._not_ours(old)
            say_what_stays(self.log_dir, (path.name for path in stays))
            return [path for path in old if path not in stays]

    def _not_ours(self, logs: Iterable[Path]) -> list[Path]:
        """In a linked folder, another installation can have files with such names."""
        if not is_linked(self.log_dir):
            return []
        noted = self._own.prints()
        return [path for path in logs if not self._own.holds(path, noted=noted)]

    def what_stays(self) -> str | None:
        """One sentence for whoever deleted documents, about logs in a linked folder that are in no list."""
        with self._lock:
            count = len(self._not_ours(path for path in self.log_dir.glob("*.jsonl") if _flushed_at(path) is not None))
        if not count:
            return None
        return (f"{count} log file{'s' if count > 1 else ''} with questions stayed in {self.log_dir.name}. That folder is a link, "
                "and the app can't tell whether this installation wrote them. Delete them there if they're yours.")

    def clear(self) -> int:
        """Drop the unflushed entries and delete every log file this logger wrote.

        Every file is attempted; the first failure is raised at the end.
        Returns how many files were deleted.
        """
        with self._lock:
            self._gate_logs = []
            self._route_logs = []
            self._verdict_logs = []
            self._quality_logs = []
            self._hard_negatives = []
            if is_away(self.log_dir):
                self._own.mark()
                return 0
            removed, stays = 0, []
            first: OSError | None = None
            self._own.remove_half_written()
            noted = self._own.prints()
            for path in self.log_dir.glob("*.jsonl"):
                try:
                    if _flushed_at(path, strict=True) is None:
                        continue
                    if is_linked(self.log_dir) and not self._own.holds(path, strict=True, noted=noted):
                        stays.append(path.name)
                        continue
                    path.unlink()
                    removed += 1
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    first = first or exc
            self._own.drop_gone()
            say_what_stays(self.log_dir, stays)
            if first is not None:
                raise first
            return removed

    def get_stats(self) -> dict[str, int]:
        """Get logging statistics."""
        with self._lock:
            return {
                "gate_logs": len(self._gate_logs),
                "route_logs": len(self._route_logs),
                "verdict_logs": len(self._verdict_logs),
                "quality_logs": len(self._quality_logs),
                "hard_negatives": len(self._hard_negatives),
            }


_decision_logger: RAGDecisionLogger | None = None


def get_decision_logger(log_dir: str | None = None) -> RAGDecisionLogger:
    """Get or create the global decision logger."""
    global _decision_logger
    if _decision_logger is None or (log_dir is None and is_stale(_decision_logger)):
        _decision_logger = RAGDecisionLogger(log_dir)
        if log_dir is None:
            bind_to_data_dir(_decision_logger)
    return _decision_logger


__all__ = [
    "GateDecisionLog",
    "RouteDecisionLog",
    "RetrievalVerdictLog",
    "AnswerQualityLog",
    "HardNegativeExample",
    "RAGDecisionLogger",
    "get_decision_logger",
]

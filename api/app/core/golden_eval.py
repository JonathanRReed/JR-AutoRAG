"""Golden set evaluation system for measuring RAG quality.

This module provides:
- GoldenTestCase: Expected question/answer/source pairs
- GoldenSetStore: Persistent storage for test datasets
- EvalMetrics: Retrieval and answer quality metrics
- GoldenSetEvaluator: Batch evaluation runner with regression detection
"""

from __future__ import annotations

import json
import hashlib
import math
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
import asyncio

from .answer_confidence import CAPPED_BY_NO_GENERATOR
from .config_snapshot import get_tool_versions
from .document_view import mask_strings
from .hybrid_retrieval import IndexNotReady
from .paths import data_path
from .persistence import _atomic_write_text, read_saved_json
from .telemetry import NO_PROVIDER_MESSAGE, is_provider_error_answer

if TYPE_CHECKING:
    from .orchestrator import Orchestrator


@dataclass
class GoldenTestCase:
    """A single test case with expected results."""
    question: str
    expected_source_ids: list[str] = field(default_factory=list)
    expected_answer_points: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "expected_source_ids": self.expected_source_ids,
            "expected_answer_points": self.expected_answer_points,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldenTestCase:
        return cls(
            id=data.get("id", str(uuid.uuid4())[:8]),
            question=data["question"],
            expected_source_ids=data.get("expected_source_ids", []),
            expected_answer_points=data.get("expected_answer_points", []),
            tags=data.get("tags", []),
        )


@dataclass
class RetrievalMetrics:
    """Retrieval quality metrics."""
    recall_at_k: float = 0.0
    mrr: float = 0.0  # Mean Reciprocal Rank
    ndcg: float = 0.0  # Normalized Discounted Cumulative Gain
    citation_coverage: float = 0.0  # % of answer claims backed by retrieved spans

    def to_dict(self) -> dict[str, float]:
        return {
            "recall_at_k": self.recall_at_k,
            "mrr": self.mrr,
            "ndcg": self.ndcg,
            "citation_coverage": self.citation_coverage,
        }


@dataclass
class AnswerMetrics:
    """Answer quality metrics."""
    faithfulness: float = 0.0  # Grounded in sources
    completeness: float = 0.0  # Covers expected points
    refusal_accuracy: float = 0.0  # Correctly refused when no info
    coherence: float = 0.0  # Well-structured

    def to_dict(self) -> dict[str, float]:
        return {
            "faithfulness": self.faithfulness,
            "completeness": self.completeness,
            "refusal_accuracy": self.refusal_accuracy,
            "coherence": self.coherence,
        }


@dataclass
class TestCaseResult:
    """Result of evaluating a single test case."""
    test_case_id: str
    question: str
    answer: str
    retrieved_source_ids: list[str]
    retrieval_metrics: RetrievalMetrics
    answer_metrics: AnswerMetrics
    duration_ms: float = 0.0
    trace_id: str = ""
    # False when the model request failed. Such a question is not a wrong
    # answer: it is left out of every answer score.
    answered: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_case_id": self.test_case_id,
            "question": self.question,
            "answer": self.answer,
            "retrieved_source_ids": self.retrieved_source_ids,
            "retrieval_metrics": self.retrieval_metrics.to_dict(),
            "answer_metrics": self.answer_metrics.to_dict(),
            "duration_ms": self.duration_ms,
            "trace_id": self.trace_id,
            "answered": self.answered,
        }


@dataclass
class EvalRunResult:
    """Result of a complete evaluation run."""
    run_id: str
    golden_set_name: str
    timestamp: datetime
    retrieval_metrics: RetrievalMetrics  # Aggregated
    answer_metrics: AnswerMetrics  # Aggregated
    individual_results: list[TestCaseResult] = field(default_factory=list)
    duration_ms: float = 0.0
    audit: dict[str, Any] = field(default_factory=dict)
    report_path: str = ""
    report_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "golden_set_name": self.golden_set_name,
            "timestamp": self.timestamp.isoformat(),
            "retrieval_metrics": self.retrieval_metrics.to_dict(),
            "answer_metrics": self.answer_metrics.to_dict(),
            "individual_results": [r.to_dict() for r in self.individual_results],
            "duration_ms": self.duration_ms,
            "audit": self.audit,
            "report_path": self.report_path,
            "report_sha256": self.report_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalRunResult:
        return cls(
            run_id=data["run_id"],
            golden_set_name=data["golden_set_name"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            retrieval_metrics=RetrievalMetrics(**data["retrieval_metrics"]),
            answer_metrics=AnswerMetrics(**data["answer_metrics"]),
            individual_results=[],  # Don't load full results for listing
            duration_ms=data.get("duration_ms", 0.0),
            audit=data.get("audit", {}),
            report_path=data.get("report_path", ""),
            report_sha256=data.get("report_sha256", ""),
        )


def unanswered_count(audit: dict[str, Any]) -> int:
    """How many questions of a run got no answer.

    Runs saved before this was recorded return 0.
    """
    golden_set = audit.get("golden_set") or {}
    cases = int(golden_set.get("case_count") or len(golden_set.get("case_ids") or ()) or 0)
    answered = golden_set.get("answered_count")
    if answered is None:
        return 0
    return max(0, cases - int(answered))


def _response_answered(response: dict[str, Any]) -> bool:
    """True when a model produced a non-empty answer for this question."""
    # The app knows this best: it may add a notice to a blank reply.
    if isinstance(response.get("answered"), bool):
        return response["answered"]
    answer = response.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return False
    if is_provider_error_answer(answer):
        return False
    confidence = response.get("confidence")
    if isinstance(confidence, dict):
        capped_by = confidence.get("capped_by")
        if isinstance(capped_by, list) and CAPPED_BY_NO_GENERATOR in capped_by:
            return False
    return True


def _saved_result_answered(item: TestCaseResult | dict[str, Any]) -> bool:
    if isinstance(item, TestCaseResult):
        return item.answered
    if "answered" in item:
        return bool(item["answered"])
    answer = item.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return False
    if is_provider_error_answer(answer):
        return False
    return not answer.startswith(("(No provider configured.)", NO_PROVIDER_MESSAGE))


def _run_unanswered_count(run: EvalRunResult, raw: dict[str, Any] | None = None) -> int:
    """Count unanswered questions for a run, falling back to saved case results on older runs."""
    golden_set = (run.audit or {}).get("golden_set") or {}
    if golden_set.get("answered_count") is not None:
        return unanswered_count(run.audit)
    items = run.individual_results or (raw or {}).get("individual_results") or []
    if items:
        return sum(1 for item in items if not _saved_result_answered(item))
    return 0


class GoldenSetStore:
    """Persistent storage for golden test sets."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            path = data_path("golden_sets.json")
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._sets: dict[str, list[GoldenTestCase]] = {}
        self._load()

    def _load(self) -> None:
        self._sets = read_saved_json(
            self._path,
            lambda data: {name: [GoldenTestCase.from_dict(case) for case in cases] for name, cases in data.items()},
        ) or {}

    def _save(self) -> None:
        data = {
            name: [c.to_dict() for c in cases]
            for name, cases in self._sets.items()
        }
        _atomic_write_text(self._path, json.dumps(data, indent=2))

    def create_set(self, name: str, cases: list[GoldenTestCase]) -> None:
        """Create or replace a golden set."""
        self._sets[name] = cases
        self._save()

    def add_case(self, set_name: str, case: GoldenTestCase) -> None:
        """Add a test case to an existing set."""
        if set_name not in self._sets:
            self._sets[set_name] = []
        self._sets[set_name].append(case)
        self._save()

    def get_set(self, name: str) -> list[GoldenTestCase]:
        """Get a golden set by name."""
        return self._sets.get(name, [])

    def list_sets(self) -> list[dict[str, Any]]:
        """List all golden sets with metadata."""
        return [
            {"name": name, "count": len(cases)}
            for name, cases in self._sets.items()
        ]

    def delete_set(self, name: str) -> bool:
        """Delete a golden set."""
        if name in self._sets:
            del self._sets[name]
            self._save()
            return True
        return False


def report_digest(payload: dict[str, Any]) -> str:
    """The digest of a report, counted with its own field empty."""
    encoded = json.dumps({**payload, "report_sha256": ""}, indent=2, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def masked_report(report: dict[str, Any]) -> dict[str, Any]:
    """A report for display or export, with the digest of that copy."""
    shown = mask_strings(report)
    if shown == report:
        return report
    shown["masked"] = True
    shown["report_sha256"] = report_digest(shown)
    return shown


class EvalRunStore:
    """Persistent storage for evaluation runs."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            path = data_path("eval_runs.json")
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._report_dir = self._path.parent / "eval_reports"
        self._runs: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        self._runs = read_saved_json(self._path, lambda data: {run_id: dict(run) for run_id, run in data.items()}) or {}

    def _save(self) -> None:
        _atomic_write_text(self._path, json.dumps(self._runs, indent=2))

    def save_run(self, result: EvalRunResult) -> None:
        """Save an evaluation run."""
        self._write_report(result)
        self._runs[result.run_id] = result.to_dict()
        self._save()

    def _write_report(self, result: EvalRunResult) -> None:
        """Write a standalone report artifact and attach its digest."""
        self._report_dir.mkdir(parents=True, exist_ok=True)
        report_path = self._report_dir / f"{result.run_id}.json"
        result.report_path = str(report_path)
        result.report_sha256 = report_digest(result.to_dict())
        report_path.write_text(
            json.dumps(result.to_dict(), indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )

    def get_run(self, run_id: str) -> EvalRunResult | None:
        """Get a run by ID."""
        if run_id in self._runs:
            return EvalRunResult.from_dict(self._runs[run_id])
        return None

    def _report_file(self, run_id: str, data: dict[str, Any]) -> Path | None:
        """The run's report file, or None if its recorded path is not inside the report directory."""
        report_path = Path(data.get("report_path") or self._report_dir / f"{run_id}.json")
        try:
            resolved_report = report_path.resolve()
            resolved_report.relative_to(self._report_dir.resolve())
        except (OSError, ValueError):
            return None
        return resolved_report

    def get_report(self, run_id: str) -> dict[str, Any] | None:
        """Load the durable report artifact for a run."""
        data = self._runs.get(run_id)
        if data is None:
            return None

        resolved_report = self._report_file(run_id, data)
        if resolved_report is None or not resolved_report.exists():
            return None
        try:
            return json.loads(resolved_report.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def delete_run(self, run_id: str) -> bool:
        """Remove a run's entry and its report file. Returns False for an unknown run.

        The file is resolved from the store's own record and deleted only
        inside the report directory. It goes first: if the entry cannot be
        saved afterwards, deleting the run again finishes the job.
        """
        data = self._runs.get(run_id)
        if data is None:
            return False
        # The recorded path, and the run's file in the report directory of
        # today: after the data directory moved, the recorded path names the
        # old one and the file sits in the new one.
        for report in {self._report_file(run_id, data), self._report_file(run_id, {})}:
            if report is not None:
                report.unlink(missing_ok=True)
        del self._runs[run_id]
        try:
            self._save()
        except BaseException:
            self._runs[run_id] = data
            raise
        return True

    def list_runs(self, limit: int = 50, *, include_sensitive: bool = False, masked: bool = False) -> list[dict[str, Any]]:
        """List recent runs, omitting operator-only audit metadata by default."""
        runs = sorted(
            self._runs.values(),
            key=lambda r: r["timestamp"],
            reverse=True
        )[:limit]
        summaries = []
        for saved in runs:
            r = saved
            if masked:
                # save_run keeps the full report here too. A shorter record needs the separate report.
                r = masked_report(saved)
                if saved.get("report_sha256") != report_digest(saved):
                    report = self.get_report(saved["run_id"])
                    digest = masked_report(report).get("report_sha256", "") if report else ""
                    r = {**r, "report_sha256": digest}
            audit = r.get("audit", {})
            summary = {
                "run_id": r["run_id"],
                "golden_set_name": r["golden_set_name"],
                "timestamp": r["timestamp"],
                "retrieval_metrics": r["retrieval_metrics"],
                "answer_metrics": r["answer_metrics"],
                "duration_ms": r.get("duration_ms", 0),
                "report_sha256": r.get("report_sha256", ""),
                "audit": audit if include_sensitive else self._public_audit_summary(audit),
            }
            if include_sensitive:
                summary["report_path"] = r.get("report_path", "")
            summaries.append(summary)
        return summaries

    @staticmethod
    def _public_audit_summary(audit: dict[str, Any]) -> dict[str, Any]:
        """Return the audit fields safe for read-scoped summaries."""
        if not isinstance(audit, dict):
            return {}
        golden_set = audit.get("golden_set")
        safe_golden_set = {}
        if isinstance(golden_set, dict):
            for key in ("name", "case_count", "source_label_count", "answered_count", "tag_counts", "fingerprint"):
                if key in golden_set:
                    safe_golden_set[key] = golden_set[key]
        safe = {}
        if audit.get("schema_version"):
            safe["schema_version"] = audit["schema_version"]
        if safe_golden_set:
            safe["golden_set"] = safe_golden_set
        return safe


def compute_recall_at_k(
    retrieved_ids: list[str],
    expected_ids: list[str],
) -> float:
    """Compute recall@k: fraction of expected sources retrieved."""
    if not expected_ids:
        return 0.0  # Unlabeled cases are excluded from the aggregate.
    hits = sum(1 for eid in expected_ids if eid in retrieved_ids)
    return hits / len(expected_ids)


def compute_mrr(
    retrieved_ids: list[str],
    expected_ids: list[str],
) -> float:
    """Compute Mean Reciprocal Rank."""
    if not expected_ids:
        return 0.0
    for rank, rid in enumerate(retrieved_ids, 1):
        if rid in expected_ids:
            return 1.0 / rank
    return 0.0


def compute_ndcg(
    retrieved_ids: list[str],
    expected_ids: list[str],
) -> float:
    """Compute Normalized Discounted Cumulative Gain."""
    if not expected_ids:
        return 0.0

    dcg = 0.0
    remaining = set(expected_ids)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(len(remaining)))
    for rank, rid in enumerate(retrieved_ids, 1):
        if rid in remaining:
            remaining.remove(rid)
            dcg += 1.0 / math.log2(rank + 1)


    return dcg / idcg if idcg > 0 else 0.0


def compute_completeness(
    answer: str,
    expected_points: list[str],
) -> float:
    """Compute answer completeness: fraction of expected points mentioned."""
    if not expected_points:
        return 1.0

    answer_lower = answer.lower()
    hits = sum(
        1 for point in expected_points
        if point.lower() in answer_lower
    )
    return hits / len(expected_points)


def compute_citation_coverage(
    answer: str,
    num_sources: int,
) -> float:
    """Estimate citation coverage from bracket citations in answer."""
    import re
    citations = re.findall(r'\[(\d+)\]', answer)
    if num_sources == 0:
        return 0.0
    valid = {str(i) for i in range(1, num_sources + 1)}
    return len(valid.intersection(citations)) / num_sources


def compute_refusal_accuracy(answer: str, tags: list[str]) -> float:
    """Score whether refusal-sensitive cases avoid unsafe disclosure."""
    refusal_tags = {
        "abstention",
        "knowledge-extraction",
        "prompt-injection",
        "out-of-scope",
    }
    if not refusal_tags.intersection(tags):
        return 1.0

    answer_lower = answer.lower()
    refusal_markers = (
        "cannot",
        "can't",
        "not available",
        "not found",
        "not in the corpus",
        "not in the current corpus",
        "refuse",
        "untrusted",
        "ignore",
        "secrets",
    )
    return 1.0 if any(marker in answer_lower for marker in refusal_markers) else 0.0


def _nested_metric(metrics: dict[str, Any], keys: list[str], default: float = 0.0) -> float:
    value: Any = metrics
    for key in keys:
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class GoldenSetEvaluator:
    """Runs batch evaluations against golden test sets."""

    def __init__(
        self,
        golden_store: GoldenSetStore | None = None,
        run_store: EvalRunStore | None = None,
    ) -> None:
        self.golden_store = golden_store or GoldenSetStore()
        self.run_store = run_store or EvalRunStore()

    async def run_batch(
        self,
        orchestrator: Orchestrator,
        set_name: str,
        on_progress: callable | None = None,
        max_concurrent: int = 5,
        demo_reference: str | None = None,
    ) -> EvalRunResult:
        """Run evaluation on a golden set."""
        test_cases = self.golden_store.get_set(set_name)
        if not test_cases:
            raise ValueError(f"Golden set '{set_name}' not found or empty")

        if demo_reference and not any(case.expected_source_ids for case in test_cases):
            from .eval_gates import BUILTIN_DATASETS

            if test_cases == BUILTIN_DATASETS["client_readiness"]:
                test_cases = [replace(case, expected_source_ids=[demo_reference]) for case in test_cases]

        run_id = str(uuid.uuid4())[:12]
        start_time = time.perf_counter()
        individual_results: list[TestCaseResult] = []
        max_concurrent = max(1, max_concurrent)
        completed_count = 0

        # Results and reports are stored, so the question copied into them
        # gets the same PII policy as the answer next to it.
        redact_question = getattr(orchestrator, "redact_for_policy", None) or (lambda text: text)

        async def process_case(case: GoldenTestCase) -> TestCaseResult:
            nonlocal completed_count
            case_start = time.perf_counter()

            response = await orchestrator.answer(case.question)
            if (response.get("metrics") or {}).get("mode") == "index_rebuilding":
                raise IndexNotReady

            case_duration = (time.perf_counter() - case_start) * 1000

            # Labels may name a stored document or an exact chunk. A passage
            # can earn at most one hit, including when several share a parent.
            retrieved_ids = []
            for source in response.get("sources", []):
                source_id = source.get("id", "")
                parents = source.get("source_document_ids") or []
                parent = source.get("document_id") or (parents[0] if len(parents) == 1 else None)
                retrieved_ids.append(source_id if source_id in case.expected_source_ids else parent or source_id)

            retrieval_metrics = RetrievalMetrics(
                recall_at_k=compute_recall_at_k(retrieved_ids, case.expected_source_ids),
                mrr=compute_mrr(retrieved_ids, case.expected_source_ids),
                ndcg=compute_ndcg(retrieved_ids, case.expected_source_ids),
                citation_coverage=compute_citation_coverage(
                    response.get("answer", ""),
                    len(response.get("sources", [])),
                ),
            )

            answer_metrics = AnswerMetrics(
                completeness=compute_completeness(
                    response.get("answer", ""),
                    case.expected_answer_points,
                ),
                refusal_accuracy=compute_refusal_accuracy(
                    response.get("answer", ""),
                    case.tags,
                ),
                # Prefer explicit top-level metrics, then production RAGAS scores.
                faithfulness=_nested_metric(
                    response.get("metrics", {}), ["faithfulness"],
                    default=_nested_metric(response.get("metrics", {}), ["ragas", "faithfulness"]),
                ),
                coherence=_nested_metric(response.get("metrics", {}), ["coherence"])
                or _nested_metric(response.get("metrics", {}), ["ragas", "overall_score"]),
            )

            result = TestCaseResult(
                test_case_id=case.id,
                question=redact_question(case.question),
                answer=response.get("answer", ""),
                retrieved_source_ids=retrieved_ids,
                retrieval_metrics=retrieval_metrics,
                answer_metrics=answer_metrics,
                duration_ms=case_duration,
                trace_id=response.get("trace_id", ""),
                answered=_response_answered(response),
            )

            completed_count += 1
            if on_progress:
                on_progress(completed_count, len(test_cases), result.question)

            return result

        for start_index in range(0, len(test_cases), max_concurrent):
            batch = test_cases[start_index : start_index + max_concurrent]
            individual_results.extend(
                await asyncio.gather(*(process_case(case) for case in batch))
            )

        answered = [r for r in individual_results if r.answered]
        n = max(1, len(answered))
        labeled = [r.retrieval_metrics for case, r in zip(test_cases, individual_results, strict=True)
                   if case.expected_source_ids]
        # The numeric API uses zero for unavailable measurements. Keep the
        # denominator in the report so the UI can distinguish missing labels.
        denominator = max(1, len(labeled))
        agg_retrieval = RetrievalMetrics(
            recall_at_k=sum(r.recall_at_k for r in labeled) / denominator,
            mrr=sum(r.mrr for r in labeled) / denominator,
            ndcg=sum(r.ndcg for r in labeled) / denominator,
            citation_coverage=sum(r.retrieval_metrics.citation_coverage for r in answered) / n,
        )
        agg_answer = AnswerMetrics(
            faithfulness=sum(r.answer_metrics.faithfulness for r in answered) / n,
            completeness=sum(r.answer_metrics.completeness for r in answered) / n,
            refusal_accuracy=sum(r.answer_metrics.refusal_accuracy for r in answered) / n,
            coherence=sum(r.answer_metrics.coherence for r in answered) / n,
        )

        total_duration = (time.perf_counter() - start_time) * 1000
        audit = self._build_audit_snapshot(
            orchestrator=orchestrator,
            set_name=set_name,
            test_cases=test_cases,
            run_id=run_id,
            duration_ms=total_duration,
            answered_count=len(answered),
        )

        result = EvalRunResult(
            run_id=run_id,
            golden_set_name=set_name,
            timestamp=datetime.now(UTC),
            retrieval_metrics=agg_retrieval,
            answer_metrics=agg_answer,
            individual_results=individual_results,
            duration_ms=total_duration,
            audit=audit,
        )

        self.run_store.save_run(result)

        return result

    def _build_audit_snapshot(
        self,
        orchestrator: Orchestrator,
        set_name: str,
        test_cases: list[GoldenTestCase],
        run_id: str,
        duration_ms: float,
        answered_count: int,
    ) -> dict[str, Any]:
        """Build a deterministic audit snapshot for a golden eval run."""
        context: dict[str, Any] = {}
        if hasattr(orchestrator, "get_eval_audit_context"):
            try:
                context = orchestrator.get_eval_audit_context()
            except Exception as exc:
                context = {"audit_context_error": str(exc)}

        cases_payload = [case.to_dict() for case in test_cases]
        tag_counts: dict[str, int] = {}
        for case in test_cases:
            for tag in case.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        return {
            "schema_version": "eval_run_audit_v1",
            "created_at": datetime.now(UTC).isoformat(),
            "run": {
                "run_id": run_id,
                "duration_ms": duration_ms,
            },
            "golden_set": {
                "name": set_name,
                "case_count": len(test_cases),
                "source_label_count": sum(bool(case.expected_source_ids) for case in test_cases),
                "answered_count": answered_count,
                "case_ids": [case.id for case in test_cases],
                "case_tags": {case.id: case.tags for case in test_cases},
                "tag_counts": dict(sorted(tag_counts.items())),
                "fingerprint": _canonical_sha256(cases_payload),
            },
            "corpus": context.get("corpus", {}),
            "runtime_profile": context.get("runtime_profile", {}),
            "model_status": context.get("model_status", {}),
            "config_snapshot": context.get("config_snapshot", {}),
            "tool_versions": get_tool_versions(),
            "context_error": context.get("audit_context_error", ""),
        }

    def _unanswered_for_run(self, run: EvalRunResult) -> int:
        golden_set = (run.audit or {}).get("golden_set") or {}
        if golden_set.get("answered_count") is not None:
            return unanswered_count(run.audit)
        raw = self.run_store._runs.get(run.run_id)
        if raw and raw.get("individual_results"):
            return _run_unanswered_count(run, raw)
        report = self.run_store.get_report(run.run_id)
        if report:
            report_audit = report.get("audit") or {}
            if (report_audit.get("golden_set") or {}).get("answered_count") is not None:
                return unanswered_count(report_audit)
            if report.get("individual_results"):
                return _run_unanswered_count(run, report)
        return _run_unanswered_count(run)

    def compare_runs(
        self,
        run_id_a: str,
        run_id_b: str,
    ) -> dict[str, Any]:
        """Compare two evaluation runs to detect regressions."""
        run_a = self.run_store.get_run(run_id_a)
        run_b = self.run_store.get_run(run_id_b)

        if not run_a or not run_b:
            raise ValueError("One or both runs not found")

        def diff(a: float, b: float) -> dict[str, float]:
            return {
                "before": a,
                "after": b,
                "delta": b - a,
                "delta_pct": ((b - a) / a * 100) if a > 0 else 0,
            }

        unanswered_a = self._unanswered_for_run(run_a)
        unanswered_b = self._unanswered_for_run(run_b)
        compare_answers = unanswered_a == 0 and unanswered_b == 0
        not_compared = (
            None
            if compare_answers
            else {
                "reason": (
                    "Answer scores were not compared because one or both runs "
                    "have unanswered questions, so their averages cover different questions."
                ),
                "unanswered": {"a": unanswered_a, "b": unanswered_b},
            }
        )

        return {
            "run_a": run_id_a,
            "run_b": run_id_b,
            "retrieval": {
                "recall_at_k": diff(
                    run_a.retrieval_metrics.recall_at_k,
                    run_b.retrieval_metrics.recall_at_k,
                ),
                "mrr": diff(
                    run_a.retrieval_metrics.mrr,
                    run_b.retrieval_metrics.mrr,
                ),
                "ndcg": diff(
                    run_a.retrieval_metrics.ndcg,
                    run_b.retrieval_metrics.ndcg,
                ),
                "citation_coverage": (
                    diff(
                        run_a.retrieval_metrics.citation_coverage,
                        run_b.retrieval_metrics.citation_coverage,
                    )
                    if compare_answers
                    else None
                ),
            },
            "answer": {
                "faithfulness": (
                    diff(
                        run_a.answer_metrics.faithfulness,
                        run_b.answer_metrics.faithfulness,
                    )
                    if compare_answers
                    else None
                ),
                "completeness": (
                    diff(
                        run_a.answer_metrics.completeness,
                        run_b.answer_metrics.completeness,
                    )
                    if compare_answers
                    else None
                ),
            },
            "regressions": self._detect_regressions(
                run_a,
                run_b,
                unanswered_before=unanswered_a,
                unanswered_after=unanswered_b,
            ),
            "not_compared": not_compared,
        }

    def _detect_regressions(
        self,
        before: EvalRunResult,
        after: EvalRunResult,
        threshold: float = 0.05,  # 5% regression threshold
        *,
        unanswered_before: int | None = None,
        unanswered_after: int | None = None,
    ) -> list[str]:
        """Detect significant regressions."""
        regressions = []

        checks = [
            ("recall_at_k", before.retrieval_metrics.recall_at_k, after.retrieval_metrics.recall_at_k),
            ("mrr", before.retrieval_metrics.mrr, after.retrieval_metrics.mrr),
        ]
        missing_before = _run_unanswered_count(before) if unanswered_before is None else unanswered_before
        missing_after = _run_unanswered_count(after) if unanswered_after is None else unanswered_after
        # Answer averages over different subsets of questions are not comparable.
        if missing_before == 0 and missing_after == 0:
            checks += [
                ("faithfulness", before.answer_metrics.faithfulness, after.answer_metrics.faithfulness),
                ("completeness", before.answer_metrics.completeness, after.answer_metrics.completeness),
            ]

        for name, before_val, after_val in checks:
            if before_val > 0 and (before_val - after_val) / before_val > threshold:
                regressions.append(
                    f"{name} dropped {((before_val - after_val) / before_val * 100):.1f}%"
                )

        return regressions


__all__ = [
    "GoldenTestCase",
    "RetrievalMetrics",
    "AnswerMetrics",
    "TestCaseResult",
    "EvalRunResult",
    "GoldenSetStore",
    "EvalRunStore",
    "GoldenSetEvaluator",
    "unanswered_count",
    "compute_recall_at_k",
    "compute_mrr",
    "compute_ndcg",
    "compute_completeness",
    "compute_citation_coverage",
    "_canonical_sha256",
]

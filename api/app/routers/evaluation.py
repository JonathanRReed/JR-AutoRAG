"""Evaluation endpoints with golden set evaluation system."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from ..core.audit import AuditAction
from ..core.auth import get_auth
from ..core.document_view import gives_hash, names_shown
from ..core.documents import content_sha256
from ..core.onboarding import get_sample_documents
from ..core.prompt_guard import sanitize_at_ingest
from ..core.source_screening import text_to_store
from ..core.hybrid_retrieval import need_whole_index
from ..core.golden_eval import (
    EvalRunStore,
    GoldenSetEvaluator,
    GoldenSetStore,
    GoldenTestCase,
    report_digest,
)
from ..core.eval_gates import EvalThresholds, GatedEvaluator, install_builtin_datasets
from ..schemas.evaluation import (
    AnswerMetricsSchema,
    EvalRunResultSchema,
    EvalRunSummary,
    EvaluationRequest,
    EvaluationRun,
    GoldenSetCreateRequest,
    GoldenSetInfo,
    GoldenTestCaseSchema,
    RetrievalMetricsSchema,
    RunComparisonResult,
    TestCaseResultSchema,
)
from ..services import ServiceContainer, get_container
from . import audit_trail
from .query import without_hashes

router = APIRouter(prefix="/evaluation", tags=["evaluation"])

_golden_store: GoldenSetStore | None = None
_eval_run_store: EvalRunStore | None = None
_evaluator: GoldenSetEvaluator | None = None


def get_golden_store() -> GoldenSetStore:
    global _golden_store
    if _golden_store is None:
        _golden_store = GoldenSetStore()
    return _golden_store


def get_eval_run_store() -> EvalRunStore:
    global _eval_run_store
    if _eval_run_store is None:
        _eval_run_store = EvalRunStore()
    return _eval_run_store


def get_evaluator() -> GoldenSetEvaluator:
    global _evaluator
    if _evaluator is None:
        _evaluator = GoldenSetEvaluator(
            golden_store=get_golden_store(),
            run_store=get_eval_run_store(),
        )
    return _evaluator


@router.post("", response_model=EvaluationRun)
async def run_evaluation(
    payload: EvaluationRequest,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    """Run ad-hoc evaluation on a list of questions."""
    if not payload.questions:
        raise HTTPException(status_code=400, detail="Must supply at least one question")

    import asyncio

    if not container.document_store.list():
        responses = []
        for _question in payload.questions:
            responses.append({
                "answer": "Demo mode: No documents ingested yet. Upload files to enable retrieval.",
                "chunks": [],
                "sources": [],
                "trace_id": "demo",
                "metrics": {
                    "chunks": 0,
                    "coverage": 0.0,
                    "tokens": 0,
                    "duration_ms": 0.0,
                    "query_type": "demo",
                },
                "steps": [],
            })
        audit_trail.record(request, AuditAction.EVAL_RUN, {
            "kind": "adhoc", "question_count": len(responses), "trace_ids": [], "corpus_empty": True,
        })
        return EvaluationRun(
            name=payload.name,
            responses=responses,
            average_coverage=0.0,
            average_tokens=0.0,
        )

    tasks = [container.orchestrator.answer(q) for q in payload.questions]
    responses = [without_hashes(answer, container, request) for answer in await asyncio.gather(*tasks)]

    avg_coverage = sum(r["metrics"].get("coverage", 0.0) for r in responses) / len(responses)
    avg_tokens = sum(r["metrics"].get("tokens", 0.0) for r in responses) / len(responses)

    audit_trail.record(request, AuditAction.EVAL_RUN, {
        "kind": "adhoc",
        "question_count": len(responses),
        "trace_ids": [r.get("trace_id") for r in responses],
    })
    return EvaluationRun(
        name=payload.name,
        responses=responses,
        average_coverage=avg_coverage,
        average_tokens=avg_tokens,
    )


@router.post("/golden-sets", response_model=GoldenSetInfo)
async def create_golden_set(payload: GoldenSetCreateRequest):
    """Create or replace a golden test set."""
    store = get_golden_store()

    cases = [
        GoldenTestCase(
            question=c.question,
            expected_source_ids=c.expected_source_ids,
            expected_answer_points=c.expected_answer_points,
            tags=c.tags,
            id=c.id or "",
        )
        for c in payload.cases
    ]

    store.create_set(payload.name, cases)

    return GoldenSetInfo(name=payload.name, count=len(cases))


@router.get("/golden-sets", response_model=list[GoldenSetInfo])
async def list_golden_sets():
    """List all golden test sets."""
    store = get_golden_store()
    return [GoldenSetInfo(**info) for info in store.list_sets()]


@router.post("/golden-sets/builtins", response_model=dict[str, Any])
async def install_builtin_golden_sets():
    """Install built-in benchmark packs, including the client-readiness suite."""
    store = get_golden_store()
    installed = install_builtin_datasets(store)
    return {
        "installed": installed,
        "sets": store.list_sets(),
    }


@router.get("/golden-sets/{set_name}", response_model=list[GoldenTestCaseSchema])
async def get_golden_set(set_name: str):
    """Get a specific golden set."""
    store = get_golden_store()
    cases = store.get_set(set_name)
    if not cases:
        raise HTTPException(status_code=404, detail=f"Golden set '{set_name}' not found")

    return [
        GoldenTestCaseSchema(
            id=c.id,
            question=c.question,
            expected_source_ids=c.expected_source_ids,
            expected_answer_points=c.expected_answer_points,
            tags=c.tags,
        )
        for c in cases
    ]


@router.delete("/golden-sets/{set_name}")
async def delete_golden_set(set_name: str):
    """Delete a golden set."""
    store = get_golden_store()
    if not store.delete_set(set_name):
        raise HTTPException(status_code=404, detail=f"Golden set '{set_name}' not found")
    return {"deleted": set_name}


def _demo_reference(container: ServiceContainer) -> str | None:
    """Bind the shipped fixture at run time so reseeding cannot leave stale IDs."""
    documents = container.document_store.list()
    if not documents or any(doc.metadata.get("demo_corpus") != "true" for doc in documents):
        return None
    reference = next(item for item in get_sample_documents() if "client-readiness" in item["tags"])
    # Ingestion hashes the sanitized input before adding contextual headers.
    text, _ = sanitize_at_ingest(reference["content"], source=f"document:{reference['title']}", wrap_delimiters=False)
    text = text_to_store(reference["content"], text)
    for doc in documents:
        if doc.title != reference["title"] or doc.metadata.get("content_hash") != content_sha256(text):
            continue
        trust = container.document_store.get_trust(doc.id)
        if trust and trust.trust_level == "verified" and trust.content_sha256 == content_sha256(doc.text):
            return doc.id
    return None


def _audit_shown(audit: dict[str, Any], container: ServiceContainer, request: Request) -> dict[str, Any]:
    """What the run was made on, without the hashes of the documents for a caller who doesn't get them."""
    corpus = audit.get("corpus")
    if not corpus or gives_hash(container, request):
        return audit
    kept = {key: value for key, value in corpus.items() if key != "fingerprint"}
    kept["documents"] = [{key: value for key, value in row.items() if key != "sha256"} for row in corpus.get("documents", [])]
    return {**audit, "corpus": kept}


@router.post("/batch/{set_name}", response_model=EvalRunResultSchema)
async def run_batch_evaluation(
    set_name: str,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    """Run batch evaluation on a golden set."""
    need_whole_index(container.retrieval_engine)
    evaluator = get_evaluator()

    try:
        result = await evaluator.run_batch(
            orchestrator=container.orchestrator,
            set_name=set_name,
            demo_reference=_demo_reference(container) if set_name == "client_readiness" else None,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    audit_trail.record(request, AuditAction.EVAL_RUN, {
        "kind": "batch", "golden_set": set_name, "run_id": result.run_id,
    }, duration_ms=result.duration_ms)
    return EvalRunResultSchema(
        run_id=result.run_id,
        golden_set_name=result.golden_set_name,
        timestamp=result.timestamp,
        retrieval_metrics=RetrievalMetricsSchema(**result.retrieval_metrics.to_dict()),
        answer_metrics=AnswerMetricsSchema(**result.answer_metrics.to_dict()),
        individual_results=[
            TestCaseResultSchema(
                test_case_id=r.test_case_id,
                question=r.question,
                answer=r.answer,
                retrieved_source_ids=r.retrieved_source_ids,
                retrieval_metrics=RetrievalMetricsSchema(**r.retrieval_metrics.to_dict()),
                answer_metrics=AnswerMetricsSchema(**r.answer_metrics.to_dict()),
                duration_ms=r.duration_ms,
                trace_id=r.trace_id,
                answered=r.answered,
            )
            for r in result.individual_results
        ],
        duration_ms=result.duration_ms,
        audit=_audit_shown(result.audit, container, request),
        report_path=result.report_path,
        report_sha256=result.report_sha256,
    )


@router.get("/runs", response_model=list[EvalRunSummary])
async def list_eval_runs(limit: int = 50):
    """List recent evaluation runs."""
    store = get_eval_run_store()
    runs = store.list_runs(limit=limit)
    return [EvalRunSummary(**run) for run in runs]


@router.get("/runs/{run_id}/report", response_model=dict[str, Any])
async def get_eval_run_report(run_id: str, request: Request, container: ServiceContainer = Depends(get_container)):
    """Get the durable JSON report artifact for an evaluation run."""
    store = get_eval_run_store()
    report = store.get_report(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Evaluation report '{run_id}' not found")
    audit_trail.record(request, AuditAction.EXPORT, {"kind": "evaluation_report", "run_id": run_id})
    shown = names_shown(container, report)
    if shown == report:
        return report
    # Its own digest, because that of the stored report doesn't fit the masked one.
    shown = {**shown, "masked": True}
    return {**shown, "report_sha256": report_digest(shown)}


@router.delete("/runs/{run_id}", status_code=204)
async def delete_eval_run(run_id: str, request: Request) -> None:
    """Delete an evaluation run's entry and its report file. Admin scope.

    Reports are never removed or rewritten by a document delete: one may have
    been handed to a client as evidence, with its ``report_sha256``. This is
    the operator's control for removing one.
    """
    if get_auth().require_auth() and "admin" not in getattr(request.state, "scopes", []):
        raise HTTPException(status_code=403, detail="Admin scope required to delete an evaluation run")
    if not get_eval_run_store().delete_run(run_id):
        raise HTTPException(status_code=404, detail=f"Evaluation run '{run_id}' not found")
    audit_trail.record(request, AuditAction.DELETE, {"kind": "evaluation_run", "run_id": run_id})


@router.get("/runs/{run_id}/compare/{other_run_id}", response_model=RunComparisonResult)
async def compare_eval_runs(run_id: str, other_run_id: str):
    """Compare two evaluation runs to detect regressions."""
    evaluator = get_evaluator()

    try:
        comparison = evaluator.compare_runs(run_id, other_run_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return RunComparisonResult(**comparison)


@router.post("/gates/{set_name}", response_model=dict[str, Any])
async def run_eval_gates(
    set_name: str,
    request: Request,
    strict: bool = False,
    container: ServiceContainer = Depends(get_container),
):
    """Run evaluation with quality gates (CI/CD integration).

    Returns pass/fail status for each gate (citation coverage, recall@k,
    faithfulness, latency p95). Use strict=true for production handoff
    gates, strict=false for dev/lenient gates.
    """
    orchestrator = container.orchestrator
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")
    need_whole_index(container.retrieval_engine)

    thresholds = EvalThresholds.strict() if strict else EvalThresholds.lenient()
    gated = GatedEvaluator(
        thresholds=thresholds,
        golden_store=get_golden_store(),
        run_store=get_eval_run_store(),
    )

    try:
        result = await gated.evaluate_with_gates(
            orchestrator=orchestrator,
            golden_set=set_name,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    audit_trail.record(request, AuditAction.EVAL_RUN, {
        "kind": "gates", "golden_set": set_name, "run_id": result.run_id,
        "strict": strict, "all_passed": result.all_passed,
    })
    return result.to_dict()

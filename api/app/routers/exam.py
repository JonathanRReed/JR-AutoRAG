"""The living exam: build it, read and edit it, take it, tune against it, apply or undo the result.

Everything here needs admin scope: questions and quotes come from every
document, whoever may read it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from ..core.audit import AuditAction
from ..core.autotune.exam import Exam, ExamError
from ..core.autotune.job import Job
from ..core.autotune.scoring import clusters
from ..core.autotune.stats import LUCK, SEALED_USES, too_small
from ..core.autotune.store import Question
from ..core.hybrid_retrieval import need_whole_index
from ..schemas.exam import (
    BuildRequest,
    ChangedQuestion,
    Counts,
    ExamOverview,
    JobView,
    NewQuestion,
    Place,
    QuestionEdit,
    QuestionPage,
    QuestionView,
    RunRequest,
    RunSummary,
    RunView,
    SealedState,
)
from ..services import ServiceContainer, get_container
from .settings_write import settings_write
from . import audit_trail

router = APIRouter(prefix="/exam", tags=["exam"])


def _note(basis: dict[str, int]) -> str:
    """What the numbers are good for. Never leaves a machine-written score to be read as accuracy."""
    written = basis["machine"] + basis["approved"]
    if not written:
        return "These scores are on questions you wrote yourself."
    who = "questions a model wrote from your files"
    if basis["user"]:
        who = f"{written} {who} and {basis['user']} of your own"
    return f"These scores are on {who}. Use them to compare setups, not as your accuracy."


@contextmanager
def _told_plainly() -> Iterator[None]:
    try:
        yield
    except ExamError as exc:
        raise HTTPException(409, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, "Not found in the exam.") from exc


def get_exam(container: ServiceContainer = Depends(get_container)) -> Exam:
    """The exam as the documents are now. Every route gets it here, so none can answer from withdrawn text."""
    try:
        return container.exam.keep_in_step()
    except ExamError as exc:
        raise HTTPException(503, str(exc)) from exc


def _job(job: Job) -> JobView:
    return JobView(
        id=job.id, kind=job.kind, status="running" if job.running else job.status, stage=job.stage, done=job.done,
        total=job.total, message=job.message, started_at=job.started_at, finished_at=job.finished_at,
        seconds=job.seconds, model_calls=job.model_calls, model_seconds=round(job.model_seconds, 1), run_id=job.run_id,
    )


def _question(q: Question, container: ServiceContainer) -> QuestionView:
    hide = container.orchestrator.redact_for_policy
    titles = {d: doc.title for d in q.documents if (doc := container.retrieval_engine.searched_documents.get(d)) is not None}
    places = [
        Place(document_id=g.document_id, title=hide(titles.get(g.document_id, "")), quote=hide(g.quote), part=g.part,
              found_by=g.found_by, found=bool(g.spans), start=g.spans[0][0] if g.spans else None,
              end=g.spans[0][1] if g.spans else None)
        for g in q.gold
    ]
    text, answer = hide(q.text), hide(q.answer)
    return QuestionView(
        id=q.id, fact_id=q.fact_id, text=text, style=q.style, answer=answer, answerable=q.answerable, source=q.source,
        split=q.split, status=q.status, reason=q.reason, held_out=q.held_out, document_id=q.origin_document_id or None,
        places=places, created_at=q.created_at,
        redacted=(text, answer) != (q.text, q.answer) or any(p.quote != g.quote for p, g in zip(places, q.gold, strict=True))
        or container.retrieval_engine.masks and ("█" in text + answer or any("█" in p.quote for p in places)),
    )


def _summary(run: dict[str, Any]) -> dict[str, Any]:
    return {
        **run,
        "note": _note(run["basis"]),
        "can_apply": run.get("verdict") in ("better", "cheaper_and_not_worse")
        and (not run.get("applied_at") or bool(run.get("undone_at"))),
    }


def _run(run: dict[str, Any], exam: Exam, container: ServiceContainer) -> RunView:
    """A run with its questions' text put back in. Text is never stored with a run, so a deleted question stays deleted."""
    changed = run.get("changed_questions") or []
    wanted = {c["question_id"] for c in changed}
    known = {q.id: q for q in exam.questions(ids=wanted)}
    hide = container.orchestrator.redact_for_policy

    def text(question_id: str) -> str:
        return hide(known[question_id].text) if question_id in known else ""

    return RunView.model_validate({
        **_summary(run),
        "changed_questions": [
            ChangedQuestion(**c, text=text(c["question_id"]),
                            split=known[c["question_id"]].split if c["question_id"] in known else None)
            for c in changed
        ],
    })


@router.get("", response_model=ExamOverview)
def overview(exam: Exam = Depends(get_exam)) -> ExamOverview:
    everything = exam.store.questions(status=None)
    active = [q for q in everything if q.status == "active"]
    sealed = [q for q in active if q.split == "sealed" and q.answerable]
    sealed_documents = len(set(clusters(sealed)))
    short_of = exam.unfinished() or too_small(len(sealed), sealed_documents) or ""
    calls = exam.store.get("model_calls", 0)
    written = sum(q.source != "user" for q in everything)
    basis = Counter(q.source for q in active)
    name, model_note = exam.model_name()

    last = next((r for r in exam.store.runs() if r["status"] == "finished"), None)
    return ExamOverview(
        masking_note=exam.masking_note(),
        counts=Counts(
            active=len(active), answerable=sum(q.answerable for q in active),
            unanswerable=sum(not q.answerable for q in active), practice=sum(q.split == "practice" for q in active),
            sealed=sum(q.split == "sealed" for q in active), documents=len({d for q in active for d in q.written_from}),
            by_style=Counter(q.style for q in active), by_source=basis,
            not_in_use=Counter(q.status for q in everything if q.status != "active"),
        ),
        sealed=SealedState(
            answerable=len(sealed), documents=sealed_documents,
            uses_left=max(0, SEALED_USES - len(exam.store.get("sealed_uses", []))),
            ready=not short_of,
            short_of=short_of, luck=LUCK,
        ),
        unfinished=exam.unfinished(), model=name, model_note=model_note, model_calls=calls,
        model_seconds=round(exam.store.get("model_seconds", 0), 1),
        model_calls_per_question=round(calls / written, 2) if written and calls else None,
        passages_skipped=exam.store.skipped_passages(),
        job=_job(exam.job) if exam.job else None, last_tuning=RunSummary.model_validate(_summary(last)) if last else None,
        note=_note({"machine": basis["machine"], "approved": basis["approved"], "user": basis["user"]}) if active else "",
    )


# --- jobs ---


@router.post("/build", response_model=JobView, status_code=202)
def build(payload: BuildRequest, request: Request, exam: Exam = Depends(get_exam),
          container: ServiceContainer = Depends(get_container)) -> JobView:
    need_whole_index(container.retrieval_engine)
    with _told_plainly():
        job = exam.build(payload.target, payload.minutes)
    audit_trail.record(request, AuditAction.EVAL_RUN, {"kind": "exam_build", "job_id": job.id, "target": payload.target})
    return _job(job)


@router.post("/run", response_model=JobView, status_code=202)
def run_exam(payload: RunRequest, request: Request, exam: Exam = Depends(get_exam),
             container: ServiceContainer = Depends(get_container)) -> JobView:
    need_whole_index(container.retrieval_engine)
    with _told_plainly():
        job = exam.tune(payload.minutes)
    audit_trail.record(request, AuditAction.EVAL_RUN, {"kind": "exam_tune", "job_id": job.id})
    return _job(job)


@router.get("/job", response_model=JobView | None)
def current_job(exam: Exam = Depends(get_exam)) -> JobView | None:
    """The job that is running, or the last one that did."""
    return _job(exam.job) if exam.job else None


@router.post("/job/cancel", response_model=JobView | None)
def cancel_job(container: ServiceContainer = Depends(get_container)) -> JobView | None:
    exam = container.exam  # Not followed first: a stop has to work while the documents can't be read.
    if exam.job is not None and exam.job.running:
        exam.job.cancel()
    return _job(exam.job) if exam.job else None


# --- questions ---


@router.get("/questions", response_model=QuestionPage)
def list_questions(
    status: Literal["active", "needs_checking", "dropped", "retired", "any"] = "active",
    split: Literal["practice", "sealed"] | None = None,
    style: str | None = None,
    source: Literal["machine", "approved", "user"] | None = None,
    document_id: str | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    exam: Exam = Depends(get_exam),
    container: ServiceContainer = Depends(get_container),
) -> QuestionPage:
    chosen = [
        q for q in exam.questions(status=None if status == "any" else status)
        if (split is None or q.split == split) and (style is None or q.style == style)
        and (source is None or q.source == source) and (document_id is None or document_id in q.documents)
    ]
    return QuestionPage(total=len(chosen), questions=[_question(q, container) for q in chosen[offset : offset + limit]])


@router.post("/questions", response_model=QuestionView, status_code=201)
def add_question(payload: NewQuestion, request: Request, exam: Exam = Depends(get_exam),
                 container: ServiceContainer = Depends(get_container)) -> QuestionView:
    with _told_plainly():
        question = exam.add_question(payload.text, payload.answer, payload.document_id, payload.quote, payload.answerable)
    audit_trail.record(request, AuditAction.CONFIG_CHANGE, {"source": "exam_question_added", "question_id": question.id})
    return _question(question, container)


@router.patch("/questions/{question_id}", response_model=QuestionView)
def edit_question(question_id: str, payload: QuestionEdit, request: Request, exam: Exam = Depends(get_exam),
                  container: ServiceContainer = Depends(get_container)) -> QuestionView:
    with _told_plainly():
        question = exam.edit_question(question_id, **payload.model_dump())
    audit_trail.record(request, AuditAction.CONFIG_CHANGE, {
        "source": "exam_question_edited", "question_id": question_id, "fields": sorted(payload.model_fields_set)})
    return _question(question, container)


@router.delete("/questions/{question_id}", status_code=204)
def delete_question(question_id: str, request: Request, exam: Exam = Depends(get_exam)) -> Response:
    if not exam.store.delete_question(question_id):
        raise HTTPException(404, "Not found in the exam.")
    audit_trail.record(request, AuditAction.DELETE, {"kind": "exam_question", "question_id": question_id})
    return Response(status_code=204)


# --- results ---


@router.get("/runs", response_model=list[RunSummary])
def history(limit: int = Query(default=50, ge=1, le=200), exam: Exam = Depends(get_exam)) -> list[RunSummary]:
    return [RunSummary.model_validate(_summary(run)) for run in exam.store.runs(limit)]


@router.get("/runs/{run_id}", response_model=RunView)
def one_run(run_id: str, exam: Exam = Depends(get_exam), container: ServiceContainer = Depends(get_container)) -> RunView:
    run = exam.store.run(run_id)
    if run is None:
        raise HTTPException(404, "Not found in the exam.")
    return _run(run, exam, container)


@router.post("/runs/{run_id}/apply", response_model=RunView)
def apply(run_id: str, request: Request, exam: Exam = Depends(get_exam),
          container: ServiceContainer = Depends(get_container)) -> RunView:
    return _change(run_id, request, exam, container, "apply")


@router.post("/runs/{run_id}/undo", response_model=RunView)
def undo(run_id: str, request: Request, exam: Exam = Depends(get_exam),
         container: ServiceContainer = Depends(get_container)) -> RunView:
    return _change(run_id, request, exam, container, "undo")


def _change(run_id: str, request: Request, exam: Exam, container: ServiceContainer, what: Literal["apply", "undo"]) -> RunView:
    with settings_write(container):
        before = container.config_store.read()
        with _told_plainly():
            run = exam.apply(run_id) if what == "apply" else exam.undo(run_id)
        audit_trail.record(request, AuditAction.CONFIG_CHANGE, audit_trail.config_change_details(
            before, container.config_store.read(), f"exam_{what}:{run_id}"))
    return _run(run, exam, container)

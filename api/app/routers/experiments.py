"""Local AutoRAG experiment endpoints."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request

from ..core.audit import AuditAction
from ..core.auth import get_auth
from ..core.experiments import (
    ExperimentRunStore,
    compare_rankings,
    fingerprint,
    improves,
    with_ranking,
)
from ..core.hybrid_retrieval import EmbeddingModelPreset, need_whole_index
from ..core.model_inputs import MaskingChanged
from ..core.question_drafts import draft_questions
from ..schemas.experiments import (
    ExperimentPromoteResponse,
    PipelineExperiment, PipelineResult,
    ExperimentRun,
    SearchExperiment,
)
from ..services import ServiceContainer, get_container
from .settings_write import settings_write
from . import audit_trail

router = APIRouter(prefix="/experiments", tags=["experiments"])


def get_experiment_store(
    container: ServiceContainer = Depends(get_container),
) -> ExperimentRunStore:
    data_dir = Path(container.config_store.path).parent
    return ExperimentRunStore(data_dir / "experiments.json")


def _experiment_owner_filter(request: Request) -> str | None:
    if not get_auth().require_auth():
        return None
    scopes = getattr(request.state, "scopes", [])
    if "admin" in scopes:
        return None
    return str(getattr(request.state, "user_id", "") or "anonymous")


def _experiment_owner_for_create(request: Request) -> str:
    if not get_auth().require_auth():
        return "anonymous"
    return str(getattr(request.state, "user_id", "") or "anonymous")


@router.get("", response_model=list[ExperimentRun])
def list_experiments(
    request: Request,
    limit: int = 50,
    store: ExperimentRunStore = Depends(get_experiment_store),
):
    return store.list(
        limit=max(1, min(limit, 200)), owner_id=_experiment_owner_filter(request)
    )


@router.post("", response_model=ExperimentRun)
async def run_experiment(
    payload: SearchExperiment,
    request: Request,
    container: ServiceContainer = Depends(get_container),
    store: ExperimentRunStore = Depends(get_experiment_store),
):
    need_whole_index(container.retrieval_engine)
    config = container.config_store.read()
    retrieval = config.retrieval
    if (
        not retrieval.hybrid
        or retrieval.retrieval_mode != "float32"
        or retrieval.bq_hybrid_shortlist
    ):
        raise HTTPException(409, "Select standard hybrid retrieval before optimizing.")
    if EmbeddingModelPreset.get_info(retrieval.embedding_model).get("requires_api"):
        raise HTTPException(409, "Select a local embedding model before optimizing.")
    revision = container.document_store.get_revision()
    ready = {
        doc.id
        for doc in container.document_store.list()
        if doc.metadata.get("processing_status", "ready") == "ready"
    }
    if len(ready) < 2 or any(
        case.document_id not in ready for case in payload.examples
    ):
        raise HTTPException(
            422,
            "Use at least two indexed files and choose an indexed source for each question.",
        )
    models = container.retrieval_engine.model_status()
    try:
        run = await asyncio.wait_for(
            compare_rankings(
                payload,
                config,
                revision,
                container.gatherer,
                _experiment_owner_for_create(request),
                dense_enabled=models["dense_enabled"],
            ),
            timeout=120,
        )
    except MaskingChanged as exc:
        raise HTTPException(409, str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(
            504, "Search comparison timed out. Try fewer questions."
        ) from exc
    need_whole_index(container.retrieval_engine)
    if (
        revision != container.document_store.get_revision()
        or config != container.config_store.read()
        or models != container.retrieval_engine.model_status()
    ):
        raise HTTPException(
            409, "Documents, models or settings changed. Run the comparison again."
        )
    run.config_snapshot["models"] = models
    return store.save(run)


@router.post("/drafts")
def generate_drafts(container: ServiceContainer = Depends(get_container)):
    store = container.document_store
    revision = store.get_revision()
    drafts = draft_questions(store, container.orchestrator.redact_for_policy)
    if revision != store.get_revision():
        raise HTTPException(409, "Documents changed. Generate questions again.")
    return drafts


@router.get("/{experiment_id}", response_model=ExperimentRun)
def get_experiment(
    experiment_id: str,
    request: Request,
    store: ExperimentRunStore = Depends(get_experiment_store),
):
    run = store.get(experiment_id, owner_id=_experiment_owner_filter(request))
    if run is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return run


@router.post("/{experiment_id}/promote", response_model=ExperimentPromoteResponse)
def promote_experiment(
    experiment_id: str,
    request: Request,
    container: ServiceContainer = Depends(get_container),
    store: ExperimentRunStore = Depends(get_experiment_store),
):
    with settings_write(container):
        run = store.get(experiment_id, owner_id=_experiment_owner_filter(request))
        if run is None:
            raise HTTPException(status_code=404, detail="Experiment not found")
        return _apply_ranking(
            request, container, store, ExperimentRun.model_validate(run), rollback=False
        )


@router.post("/{experiment_id}/rollback", response_model=ExperimentPromoteResponse)
def rollback_experiment(
    experiment_id: str,
    request: Request,
    container: ServiceContainer = Depends(get_container),
    store: ExperimentRunStore = Depends(get_experiment_store),
):
    with settings_write(container):
        run = store.get(experiment_id, owner_id=_experiment_owner_filter(request))
        if run is None:
            raise HTTPException(404, "Experiment not found")
        return _apply_ranking(
            request, container, store, ExperimentRun.model_validate(run), rollback=True
        )


def _apply_ranking(
    request: Request,
    container: ServiceContainer,
    store: ExperimentRunStore,
    run: ExperimentRun,
    *,
    rollback: bool,
):
    if (
        not run.eligible
        or not run.finalist
        or not 0 < run.finalist < len(run.trials)
        or run.rolled_back_at
        or bool(run.promoted_at) != rollback
    ):
        raise HTTPException(409, "This run has no applicable ranking change.")
    baseline, candidate = run.trials[0], run.trials[run.finalist]
    if not (
        improves(baseline.tuning_ranks, candidate.tuning_ranks)
        and improves(baseline.validation_ranks, candidate.validation_ranks)
    ):
        raise HTTPException(409, "The candidate did not improve both question sets.")
    before = container.config_store.read()
    if rollback:
        if with_ranking(before, candidate.ranking) != before:
            raise HTTPException(409, "Ranking has changed since this run was applied.")
        target = baseline.ranking
    else:
        if fingerprint(
            before, container.document_store.get_revision()
        ) != run.config_snapshot.get(
            "fingerprint"
        ) or container.retrieval_engine.model_status() != run.config_snapshot.get(
            "models"
        ):
            raise HTTPException(
                409, "Documents, models or settings changed. Run the comparison again."
            )
        target = candidate.ranking
    cfg = with_ranking(before, target)

    def persist():
        if container.config_store.read() != before:
            raise HTTPException(409, "Settings changed while applying the ranking.")
        if (
            not rollback
            and fingerprint(before, container.document_store.get_revision())
            != run.config_snapshot["fingerprint"]
        ):
            raise HTTPException(
                409, "The collection changed while applying the ranking."
            )
        stored = container.config_store.write(cfg)
        try:
            if store.mark_applied(run.id, rollback) is None:
                raise HTTPException(409, "The experiment no longer exists.")
        except BaseException:
            container.config_store.write(before)
            raise
        return stored

    stored = container.apply_config(cfg, persist=persist)
    updated = store.get(run.id)
    action = "rollback" if rollback else "promote"
    audit_trail.record(
        request,
        AuditAction.CONFIG_CHANGE,
        audit_trail.config_change_details(
            before, stored, f"experiment_{action}:{run.id}"
        ),
    )
    return ExperimentPromoteResponse(run=updated, promoted_preset=target.fusion_mode)


# Pipeline trials are disposable and have no promote operation.



@router.post("/pipeline", response_model=PipelineResult)
async def run_pipeline_experiment(
    payload: PipelineExperiment,
    container: ServiceContainer = Depends(get_container),
):
    import httpx

    from ..core.pipeline_trials import PipelineTrialError, compare_pipelines

    need_whole_index(container.retrieval_engine)
    try:
        return await compare_pipelines(payload, container)
    except PipelineTrialError as exc:
        raise HTTPException(409, str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(504, "Pipeline comparison exceeded its time budget.") from exc
    except (httpx.HTTPError, KeyError) as exc:
        raise HTTPException(503, "The installed local generator failed. No recommendation was made.") from exc

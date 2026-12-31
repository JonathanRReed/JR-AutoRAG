"""Compare retrieval settings on labeled questions without mutating the live index."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from threading import RLock

from ..schemas.config import AppConfig
from ..schemas.experiments import (
    EvalMetricResult,
    ExperimentConfig,
    ExperimentRun,
    Ranking,
    SearchExperiment,
    Trial,
)
from .document_view import mask_strings, search_masking
from .gatherer import Gatherer
from .hybrid_retrieval import AutoHybridWeights
from .model_inputs import MaskingChanged, check_view, using_view
from .paths import data_path


def timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ExperimentRunStore:
    _lock = RLock()

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path or data_path("experiments.json"))
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _read(self) -> list[dict[str, object]]:
        if not self._path.exists():
            return []
        data = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("Invalid experiment history")
        return data

    def _write(self, runs: list[dict[str, object]]) -> None:
        temp = self._path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            temp.write_text(
                json.dumps(runs, indent=2, sort_keys=True), encoding="utf-8"
            )
            temp.replace(self._path)
        finally:
            temp.unlink(missing_ok=True)

    def list(
        self, limit: int = 50, owner_id: str | None = None
    ) -> list[dict[str, object]]:
        with self._lock:
            runs = self._read()
            if owner_id is not None:
                runs = [
                    run for run in runs if run.get("owner_id", "anonymous") == owner_id
                ]
            return list(reversed(runs))[:limit]

    def get(self, run_id: str, owner_id: str | None = None) -> dict[str, object] | None:
        with self._lock:
            for run in self._read():
                if run.get("id") == run_id:
                    if (
                        owner_id is not None
                        and run.get("owner_id", "anonymous") != owner_id
                    ):
                        return None
                    return run
        return None

    def save(self, run: ExperimentRun) -> dict[str, object]:
        payload = run.model_dump(mode="json")
        with self._lock:
            runs = [item for item in self._read() if item.get("id") != run.id]
            runs.append(payload)
            self._write(runs)
        return payload

    def mark_applied(self, run_id: str, rollback: bool) -> dict[str, object] | None:
        with self._lock:
            runs = self._read()
            target: dict[str, object] | None = None
            for run in runs:
                if run.get("id") == run_id:
                    run["rolled_back_at" if rollback else "promoted_at"] = timestamp()
                    target = run
                    break
            if target is not None:
                self._write(runs)
            return target


def fingerprint(config: AppConfig, revision: str) -> str:
    payload = ["ranking-v1", config.model_dump(mode="json"), revision]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def with_ranking(config: AppConfig, ranking: Ranking) -> AppConfig:
    result = config.model_copy(deep=True)
    result.retrieval.fusion_mode = ranking.fusion_mode
    result.retrieval.dense_weight = ranking.dense_weight
    result.retrieval.sparse_weight = ranking.sparse_weight
    return result


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / rank for rank in ranks if rank) / len(ranks)


def improves(before: list[int | None], after: list[int | None]) -> bool:
    # A higher average must not hide a regression on another question.
    return (
        bool(before)
        and len(before) == len(after)
        and before != after
        and all(
            (new or 6) <= (old or 6) for old, new in zip(before, after, strict=True)
        )
    )


async def compare_rankings(
    experiment: SearchExperiment,
    config: AppConfig,
    revision: str,
    gatherer: Gatherer,
    owner: str,
    *,
    dense_enabled: bool,
) -> ExperimentRun:
    engine = getattr(gatherer, "_retrieval", None)
    with using_view(engine):
        rules = search_masking(config)
        if isinstance(getattr(engine, "searched_as", None), str) and rules != engine.searched_as:
            raise MaskingChanged()
        return await _rank(experiment, config, revision, gatherer, owner, dense_enabled, bool(rules))


async def _rank(
    experiment: SearchExperiment, config: AppConfig, revision: str, gatherer: Gatherer, owner: str,
    dense_enabled: bool, masked: bool,
) -> ExperimentRun:
    started = timestamp()
    active = Ranking.model_validate(config.retrieval.model_dump())
    candidates = [active]
    weights = [(active.dense_weight, active.sparse_weight)]
    if dense_enabled:
        weights.extend([(0.25, 0.75), (0.75, 0.25)])
    for fusion in ("rrf", "cc_dbsf"):
        for dense, sparse in weights:
            candidate = Ranking(
                fusion_mode=fusion, dense_weight=dense, sparse_weight=sparse
            )
            if candidate not in candidates:
                candidates.append(candidate)

    async def measure(trial: Trial, validation: bool) -> None:
        start = time.perf_counter()
        ranks = trial.validation_ranks if validation else trial.tuning_ranks
        for case in experiment.examples:
            if case.validation != validation:
                continue
            check_view()
            question = mask_strings(case.question) if masked else case.question
            # Apply the same query-dependent adjustment used after promotion.
            dense, sparse = AutoHybridWeights.compute_weights(
                question,
                trial.ranking.dense_weight,
                trial.ranking.sparse_weight,
            )
            bundle = await gatherer.gather(
                question,
                top_k=5,
                routing_params={
                    "fusion_mode": trial.ranking.fusion_mode,
                    "dense_weight": dense,
                    "sparse_weight": sparse,
                },
            )
            ranks.append(
                next(
                    (
                        i
                        for i, chunk in enumerate(bundle.chunks[:5], 1)
                        if chunk.doc_id == case.document_id
                    ),
                    None,
                )
            )
        trial.duration_ms += round((time.perf_counter() - start) * 1000, 2)

    trials = [
        Trial(ranking=candidate, tuning_ranks=[], duration_ms=0)
        for candidate in candidates
    ]
    for trial in trials:
        await measure(trial, False)

    baseline = trials[0]
    contenders = [
        i
        for i, t in enumerate(trials)
        if improves(baseline.tuning_ranks, t.tuning_ranks)
    ]
    # Freeze a single challenger before either validation run.
    finalist = max(contenders, key=lambda i: mrr(trials[i].tuning_ranks), default=None)
    await measure(baseline, True)
    eligible = False
    if finalist is not None:
        await measure(trials[finalist], True)
        eligible = improves(
            baseline.validation_ranks, trials[finalist].validation_ranks
        )

    metrics = [
        EvalMetricResult(
            name=f"{name}_validation_mrr_at_5",
            value=mrr(trial.validation_ranks),
            provider="screened_retrieval",
        )
        for name, trial in (
            ("current", baseline),
            ("candidate", trials[finalist] if finalist else None),
        )
        if trial is not None
    ]
    return ExperimentRun(
        id=str(uuid.uuid4()),
        owner_id=owner,
        status="completed",
        created_at=started,
        completed_at=timestamp(),
        config=ExperimentConfig(
            name="Search ranking",
            parser=[],
            chunker=[],
            dense_weight=[],
            sparse_weight=[],
            reranker=[],
            graph=[],
            raptor=[],
            ocr_policy=[],
        ),
        config_snapshot={
            "fingerprint": fingerprint(config, revision),
            "dense_enabled": dense_enabled,
        },
        metrics=metrics,
        trials=trials,
        finalist=finalist,
        eligible=eligible,
    )

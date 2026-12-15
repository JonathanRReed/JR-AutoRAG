"""Experiment schemas for local AutoRAG runs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvalMetricResult(BaseModel):
    name: str
    value: float
    provider: str = "local_heuristic"
    direction: str = "higher_is_better"
    details: dict[str, object] = Field(default_factory=dict)


class ExperimentConfig(BaseModel):
    name: str = Field(default="Local quality matrix", min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    parser: list[str] = Field(
        default_factory=lambda: ["native", "docling"], max_length=8
    )
    chunker: list[str] = Field(default_factory=lambda: ["recursive"], max_length=8)
    embedding: list[str] = Field(default_factory=list, max_length=8)
    dense_weight: list[float] = Field(
        default_factory=lambda: [0.55, 0.65, 0.75], max_length=8
    )
    sparse_weight: list[float] = Field(
        default_factory=lambda: [0.45, 0.35, 0.25], max_length=8
    )
    reranker: list[bool] = Field(default_factory=lambda: [True, False], max_length=4)
    graph: list[bool] = Field(default_factory=lambda: [False, True], max_length=4)
    raptor: list[bool] = Field(default_factory=lambda: [False, True], max_length=4)
    ocr_policy: list[str] = Field(default_factory=lambda: ["auto"], max_length=8)
    questions: list[str] = Field(default_factory=list, max_length=50)


class SearchExample(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=1000)
    document_id: str = Field(min_length=1, max_length=256)
    validation: bool = False


class SearchExperiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    examples: list[SearchExample] = Field(min_length=4, max_length=50)

    @model_validator(mode="after")
    def distinct_examples(self):
        questions = {
            " ".join(e.question.casefold().split()).rstrip("?.!") for e in self.examples
        }
        if len(questions) != len(self.examples) or "" in questions:
            raise ValueError("Use distinct questions for tuning and validation.")
        validation = sum(e.validation for e in self.examples)
        if min(validation, len(self.examples) - validation) < 2:
            raise ValueError(
                "Provide at least two tuning and two validation questions."
            )
        return self


class Ranking(BaseModel):
    fusion_mode: Literal["rrf", "cc_dbsf"]
    dense_weight: float
    sparse_weight: float


class Trial(BaseModel):
    ranking: Ranking
    tuning_ranks: list[int | None]
    validation_ranks: list[int | None] = Field(default_factory=list)
    duration_ms: float


class ExperimentRun(BaseModel):
    id: str
    config: ExperimentConfig
    status: str
    created_at: str
    owner_id: str = "anonymous"
    completed_at: str | None = None
    metrics: list[EvalMetricResult] = Field(default_factory=list)
    winning_preset: str | None = None
    config_snapshot: dict[str, object] = Field(default_factory=dict)
    traces: list[str] = Field(default_factory=list)
    promoted_at: str | None = None
    rolled_back_at: str | None = None
    trials: list[Trial] = Field(default_factory=list)
    finalist: int | None = None
    eligible: bool = False


class ExperimentPromoteResponse(BaseModel):
    run: ExperimentRun
    promoted_preset: str


class PipelineExample(SearchExample):
    expected_answer_points: list[str] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def bounded_points(self):
        if any(not point.strip() or len(point) > 500 for point in self.expected_answer_points):
            raise ValueError("Answer points must contain 1 to 500 characters.")
        return self


class PipelineExperiment(SearchExperiment):
    examples: list[PipelineExample] = Field(min_length=4, max_length=20)
    budget: Literal["fast", "balanced", "accurate"] = "fast"
    embedding_models: list[str] = Field(default_factory=list, max_length=2)
    generator_models: list[str] = Field(default_factory=list, max_length=2)

    @model_validator(mode="after")
    def bounded_models(self):
        for model in self.embedding_models + self.generator_models:
            if not model.strip() or len(model) > 200 or "://" in model or model.startswith(("/", ".")):
                raise ValueError("Use local model IDs, not URLs or filesystem paths.")
        return self


class PipelineCandidate(BaseModel):
    name: str
    settings: dict[str, object]
    tuning_mrr: float
    validation_mrr: float | None = None
    duration_ms: float
    answer_score: float | None = None
    validation_answer_score: float | None = None


class PipelineResult(BaseModel):
    mode: str
    candidates: list[PipelineCandidate]
    recommendation: str | None = None
    reason: str

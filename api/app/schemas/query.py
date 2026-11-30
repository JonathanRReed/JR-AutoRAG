"""Schemas for query and telemetry endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

MAX_QUESTION_LENGTH = 10000
MAX_DOCUMENT_IDS = 100


class QueryRequest(BaseModel):
    question: str = Field(..., max_length=MAX_QUESTION_LENGTH, description="The question to answer")
    document_ids: list[str] | None = Field(
        default=None,
        max_length=MAX_DOCUMENT_IDS,
        description="Optional document scope for retrieval.",
    )
    history: list[dict[str, str]] | None = None
    conversation_id: str | None = None
    query_mode: Literal["grounded", "open_domain"] | None = None


class ChunkOut(BaseModel):
    id: str
    title: str
    snippet: str
    score: float
    trust_level: Literal["verified", "unverified"] = Field(
        default="unverified",
        description="Trust level of the chunk's document. Derived summaries are unverified.",
    )


class ScreenedSourceOut(BaseModel):
    """A retrieved document that source screening withheld or flagged."""

    document_id: str
    title: str
    trust_level: Literal["verified", "unverified"]
    reason: str = Field(
        description=(
            "Stable machine reason: 'assistant_directed_text', or 'unresolved_source' when the stored "
            "document behind retrieved text could not be read."
        ),
    )
    detector: str = Field(
        description="Comma-separated detectors that fired: 'assistant_directive' and/or 'prompt_guard:<category>'.",
    )
    matched_spans: list[str] = Field(
        default_factory=list,
        description="Matched sentences, truncated. This is the only place matched text appears in a response.",
    )


class PipelineStepOut(BaseModel):
    """A single step in the RAG pipeline with timing and details."""
    name: str
    duration_ms: float
    details: dict[str, Any] = Field(default_factory=dict)
    status: str = "completed"
    started_at: str | datetime | None = None
    completed_at: str | datetime | None = None


class QueryResponse(BaseModel):
    answer: str
    chunks: list[ChunkOut]
    sources: list[dict[str, Any]] = Field(default_factory=list)  # Phase 2: Citation info
    trace_id: str
    metrics: dict[str, Any]  # Allow strings like query_type
    confidence: dict[str, Any] | None = None
    steps: list[PipelineStepOut] = Field(default_factory=list)
    trace_bundle_available: bool | None = None
    needs_clarification: bool | None = None
    withheld_sources: list[ScreenedSourceOut] = Field(
        default_factory=list,
        description=(
            "Unverified documents withheld from every model input because they contain text "
            "addressed to the assistant (policy 'withhold'), and documents withheld under any policy "
            "because they could not be resolved (reason 'unresolved_source')."
        ),
    )
    flagged_sources: list[ScreenedSourceOut] = Field(
        default_factory=list,
        description=(
            "Documents with text addressed to the assistant that were kept in context: verified "
            "documents, or any document under policy 'flag'."
        ),
    )


class TraceStepOut(BaseModel):
    """Step info for trace display."""
    name: str
    duration_ms: float
    details: dict[str, Any] = Field(default_factory=dict)
    status: str = "completed"
    started_at: str | datetime | None = None
    completed_at: str | datetime | None = None


class TraceOut(BaseModel):
    id: str
    prompt: str
    answer: str
    metrics: dict[str, Any]  # Allow strings like query_type
    steps: list[TraceStepOut] = Field(default_factory=list)

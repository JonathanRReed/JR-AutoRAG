"""Schemas for query and telemetry endpoints."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..core.pii_detector import PIIType, get_pii_detector

MAX_QUESTION_LENGTH = 10000
MAX_DOCUMENT_IDS = 100
# A conversation id names a session (the console sends a UUID). It is echoed
# back in metrics.conversation_id, which PII redaction treats as an
# identifier, so it is held to the shape of one: letters, digits and . _ : -
# and no value the PII detector recognises. The query routes check it with
# conversation_id_error() and answer 422 with a fixed message: FastAPI's own
# validation error would quote the rejected value back.
MAX_CONVERSATION_ID_LENGTH = 128
_CONVERSATION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")


def conversation_id_error(value: str | None) -> str | None:
    """Why ``value`` is not an acceptable conversation id, or None if it is."""
    if not value:
        return None
    if len(value) > MAX_CONVERSATION_ID_LENGTH or not _CONVERSATION_ID.fullmatch(value):
        return (
            f"conversation_id must be 1 to {MAX_CONVERSATION_ID_LENGTH} characters: "
            "letters, digits and . _ : - only"
        )
    if any(m.pii_type is not PIIType.UNKNOWN for m in get_pii_detector().detect(value).matches):
        return "conversation_id must be an id, not personal data"
    return None


class HistoryTurn(BaseModel):
    """One earlier chat turn. Fields other than these are ignored."""

    role: str
    content: str
    # The screening_proof the server returned with this answer. An assistant
    # turn is sent to a model only when it verifies (issue #200).
    screening_proof: str | None = None


class QueryRequest(BaseModel):
    question: str = Field(..., max_length=MAX_QUESTION_LENGTH, description="The question to answer")
    document_ids: list[str] | None = Field(
        default=None,
        max_length=MAX_DOCUMENT_IDS,
        description="Optional document scope for retrieval.",
    )
    history: list[HistoryTurn] | None = None
    # Checked by the query routes with conversation_id_error().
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
    source_document_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Ids of the stored documents the chunk's text came from: one for an ordinary chunk, "
            "several for a graph community summary. Empty when unknown."
        ),
    )
    start_char: int | None = None
    end_char: int | None = None
    chunk_id: str | None = None


class ScreenedSourceOut(BaseModel):
    """A retrieved document that source screening withheld or flagged."""

    document_id: str
    title: str
    trust_level: Literal["verified", "unverified"]
    reason: str = Field(
        description=(
            "Stable machine reason: 'assistant_directed_text'; 'legacy_filtered_text' when version 0.1.0 "
            "replaced phrases in the stored text with [FILTERED] and the markers left cannot be explained "
            "as technical text; or 'unresolved_source' when the stored document behind retrieved text "
            "could not be read."
        ),
    )
    detector: str = Field(
        description=(
            "Comma-separated detectors that fired: 'assistant_directive', 'prompt_guard:<category>' "
            "and/or 'legacy_phrase_filter'."
        ),
    )
    matched_spans: list[str] = Field(
        default_factory=list,
        description=(
            "Matched sentences, or for 'legacy_phrase_filter' the stored text around unexplained "
            "[FILTERED] markers, truncated. This is the only place matched text appears in a response."
        ),
    )
    content_sha256: str | None = Field(
        default=None,
        description=(
            "SHA-256 of the stored document text that was screened. Absent when the source "
            "could not be resolved, or when the document view is masked and the key may not verify documents."
        ),
    )


class ConflictOut(BaseModel):
    """Structured contradiction detected between two retrieved evidence chunks."""

    claim_a: str
    claim_b: str
    chunk_id_a: str
    chunk_id_b: str
    doc_id_a: str = ""
    doc_id_b: str = ""
    title_a: str = ""
    title_b: str = ""
    trust_level_a: Literal["verified", "unverified"] = "unverified"
    trust_level_b: Literal["verified", "unverified"] = "unverified"
    conflict_type: str


class ClaimVerificationOut(BaseModel):
    """Per-claim verification outcome from the hallucination firewall."""

    claim: str
    status: Literal["supported", "unsupported", "invalid_citation"]
    semantic_verdict: Literal["supported", "insufficient", "contradicted", "conflicting"] | None = None
    cited_source_ids: list[str] = Field(default_factory=list)
    cited_doc_ids: list[str] = Field(default_factory=list)
    term_overlap: float
    numeric_consistent: bool
    polarity_consistent: bool
    has_citation: bool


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
    not_ready: dict[str, Any] | None = Field(
        default=None,
        exclude_if=lambda state: state is None,
        description=(
            "Only there when nothing was searched because the documents are still being prepared: 'ready' is false, "
            "and 'done' of 'total' documents can be found. Ask again later."
        ),
    )
    conflicts: list[ConflictOut] = Field(default_factory=list)
    claim_verifications: list[ClaimVerificationOut] = Field(default_factory=list)
    withheld_sources: list[ScreenedSourceOut] = Field(
        default_factory=list,
        description=(
            "Unverified documents withheld from every model input because they contain text "
            "addressed to the assistant or are held by the rule for documents filtered by version 0.1.0 "
            "(policy 'withhold'), and documents withheld under any policy because they could not be "
            "resolved (reason 'unresolved_source')."
        ),
    )
    flagged_sources: list[ScreenedSourceOut] = Field(
        default_factory=list,
        description=(
            "Documents with text addressed to the assistant, or held by the rule for documents filtered "
            "by version 0.1.0, that were kept in context: verified documents, or any document under "
            "policy 'flag'."
        ),
    )
    screening_proof: str | None = Field(
        default=None,
        description=(
            "Proof that this server returned this exact answer under the current screening settings. "
            "Send it back with the answer in history; an answer without a valid proof is not sent to a "
            "model. Null when screening changed while the request ran."
        ),
    )
    history_turns_withheld: list[int] = Field(
        default_factory=list,
        description=(
            "Indexes into the request's history of the assistant turns not sent to a model, because "
            "their proof was missing or was made under earlier screening settings. The user turns "
            "that led to each were not sent either."
        ),
    )
    history_sent: bool | None = Field(
        default=None,
        description=(
            "True when the server put the request's earlier turns in a model call for this answer, "
            "including a call that then failed. "
            "False when the request carried history and no model call received it. Null when the "
            "request carried no history."
        ),
    )
    history_not_sent_reason: Literal["flare_generation", "screening", "no_generation_call"] | None = Field(
        default=None,
        description=(
            "Why the earlier turns were not sent, when history_sent is false: 'flare_generation' (FLARE "
            "generation takes each question on its own), 'screening' (no earlier answer passed its proof, "
            "or screening changed while the request ran), 'no_generation_call' (the answer came from the "
            "cache, or from a path that sends no history to a model). Null otherwise."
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

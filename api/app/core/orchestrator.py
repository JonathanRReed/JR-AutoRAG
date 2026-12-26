"""Answer a question from the user's documents.

The path of an ordinary question: look for a saved answer, search once, read
what those passages point to, choose the ones that fit, ask the model once,
and compare its statements with the passages. Only a question that needs
several searches is planned by the model first.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import inspect
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from ..schemas.config import RETRIEVAL_PRESETS, AppConfig, ClientDataPolicy
from . import semantic_evidence
from .abstention import AbstentionResult, get_abstention_rules
from .adaptive_gate import AdaptiveGate, GateDecision
from .answer_confidence import build_confidence_block
from .answer_prompt import DIRECT_PROMPT, system_prompt, user_prompt
from .answer_request import AnswerRequest, _pipeline_step_log_record  # noqa: F401 - the log record is read from here
from .artifact_builder import ArtifactStatus, get_artifact_builder
from .cache import RetrievalMode, get_cache_manager
from .citation_verifier import CitationVerifier
from .compression import ContextCompressor
from .conflict_detector import ConflictDetector
from .decision_logger import get_decision_logger
from .directive_detector import DETECTOR_VERSION
from .documents import content_sha256
from .evidence_framing import new_boundary, order_by_trust, plain_evidence_text, render_evidence_block
from .evidence_packing import CHARS_PER_TOKEN, pack_evidence, question_coverage
from .gatherer import EvidenceChunk, Gatherer, aggregate_evidence, merge_adjacent_evidence_chunks
from .graph_rag import GraphRAG
from .hallucination_firewall import FirewallResult, HallucinationFirewall
from .hierarchy import DocumentTree, HierarchyBuilder
from .hybrid_retrieval import MODEL_MESSAGES, EmbeddingModelPreset
from .hyde import get_hyde_generator
from .legacy_filter import LEGACY_FILTER_VERSION
from .local_first import LocalFirstRegistry
from .memory import ConversationMemory
from .persistence import get_disk_query_cache
from .pii_detector import (
    PIIRedactionState,
    PIIValueMemory,
    StreamingRedactor,
    clip_text,
    pii_redaction_state,
    redact_payload,
    redact_text,
)
from .planner import Planner, PlanStep
from .providers import LLMProvider, OllamaProvider, ProviderError, ProviderFactory
from .query_mode import INDEX_UPDATING_MESSAGE, KEYWORDS_ONLY, KEYWORDS_ONLY_MESSAGE, QueryMode, build_no_evidence_answer
from .ragas_eval import RAGASEvaluator
from .research import follow_references, follow_up_query
from .retrieval import HybridRetrievalEngine, RetrievalEngine
from .smart_planner import QueryType, is_comparison
from .source_screening import (
    POLICY_WITHHOLD,
    ScreeningReport,
    SourceScreener,
    apply_cohort_guard,
    begin_screening_report,
    chunk_source_document_ids,
    current_screening_report,
    end_screening_report,
    history_proof,
    outside_request_report,
    screen_history,
)
from .span_bridge import find_bridge_spans
from .table_evidence import table_evidence
from .telemetry import (
    PUBLIC_PROVIDER_ERROR_MESSAGE,
    PipelineStep,
    TelemetryStore,
    NO_PROVIDER_MESSAGE,
    is_provider_error_answer,
    Trace,
    pipeline_step_to_public_dict,
)
from .trace_export import TraceBundle, create_trace_bundle

logger = logging.getLogger("autorag.pipeline")

_MAX_CANCELLED_TRACES = 1000
_TRUNCATED_ANSWER_NOTICE = "This answer was cut off at the length limit."
_EXACT_IDENTIFIER_RE = re.compile(
    r"\b[A-Z]{2,}[-_]\d+\b|\b[A-Za-z]+\d+[-_A-Za-z0-9]*\b|\b\d+(?:\.\d+)+\b|\b\d{3,}\b"
)
_QUOTED_PHRASE_RE = re.compile(r'"[^"]+"|\'[^\']+\'')


def _has_missing_identifiers(query: str, chunks: list[EvidenceChunk]) -> bool:
    """Return True if the query names an exact identifier or quoted phrase absent from chunks."""
    probes: list[str] = []
    for match in _QUOTED_PHRASE_RE.findall(query or ""):
        inner = match[1:-1].strip()
        if len(inner) >= 2:
            probes.append(inner)
    probes.extend(_EXACT_IDENTIFIER_RE.findall(query or ""))
    if not probes:
        return False
    combined = "\n".join(
        (getattr(chunk, "novelty_text", None) or getattr(chunk, "snippet", "") or "")
        for chunk in chunks
    ).lower()
    return any(probe.lower() not in combined for probe in probes)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )

# The delete generation (``Orchestrator.derived_generation``) a request started
# under. When a delete moves it, what the request saves afterwards keeps no answer.
_REQUEST_DELETE_GENERATION: ContextVar[int | None] = ContextVar("request_delete_generation", default=None)


def _no_generator_reason(gen_details: dict[str, Any]) -> str | None:
    """Say why the answer text did not come from a model, or None if it did."""
    if gen_details.get("fallback"):
        return "No provider configured; the answer is a context summary, not a generated answer."
    if gen_details.get("status") == "error":
        return "The provider request failed; the answer is a fallback message."
    return None


@dataclasses.dataclass(frozen=True)
class _SavedAnswerKey:
    corpus_version: str
    engine_flags: int
    retrieval_mode: int
    preset_id: str
    model_ids: dict[str, str]
    scope_key: str
    config_hash: str
    use_rerank: bool
    use_colbert: bool

    def lookup(self) -> dict[str, Any]:
        """What the store files the answer under, beside the question."""
        names = ("corpus_version", "retrieval_mode", "preset_id", "model_ids", "scope_key")
        return {name: getattr(self, name) for name in names}


_PLANNER_STATE_ATTRS = ("_config", "_provider")


def planner_config_state(planner: Any) -> dict[str, Any]:
    """The attributes a config update sets on a planner (rebuild, set_provider)."""
    return {name: getattr(planner, name) for name in _PLANNER_STATE_ATTRS if hasattr(planner, name)}


def restore_planner_config_state(planner: Any, state: dict[str, Any]) -> None:
    for name, value in state.items():
        setattr(planner, name, value)


class _RequestRedactor:
    """PII redaction for one answer() call.

    Inactive redactors return their input unchanged. ``redacted`` records
    whether anything was replaced, for ``metrics.pii_redacted``.
    """

    def __init__(self, active: bool) -> None:
        self.active = active
        self.redacted = False
        self._token_stream: StreamingRedactor | None = None
        # Values seen in the request's text, redacted wherever they turn up
        # later, even once trimming or reordering has made them unrecognisable
        # to the patterns (see PIIValueMemory).
        self.memory = PIIValueMemory()

    def register(self, *texts: str | None) -> None:
        """Remember the values in text entering the request, in its full context."""
        if not self.active:
            return
        self.memory.register(*texts)

    def register_chunks(self, chunks: Any) -> None:
        """Register retrieved chunks by their original text, before any trimming."""
        if not self.active:
            return
        texts: list[str | None] = []
        for chunk in chunks or []:
            original = getattr(chunk, "novelty_text", None)
            texts.append(original if original is not None else getattr(chunk, "snippet", None))
            texts.append(getattr(chunk, "title", None))
        self.memory.register(*texts)

    def words(self, details: dict[str, Any], key: str, values: Any) -> None:
        """Record a list of words cut out of the question, chunks or answer.

        Pieces of a value ("867-5309" from a phone number, "dana" from an
        address) no longer look like values, so redaction cannot find them.
        When redaction is active only the count is recorded, under
        ``<key>_count``.
        """
        if self.active:
            details[f"{key}_count"] = len(values or [])
        else:
            details[key] = values

    def error(self, exc: BaseException) -> str:
        """Exception text for a log line: only its type when redaction is active."""
        return type(exc).__name__ if self.active else str(exc)

    def exception(self, exc: BaseException) -> None:
        """Redact the message of an exception about to leave answer()."""
        if not self.active:
            return
        try:
            exc.args = tuple(self.text(arg) if isinstance(arg, str) else arg for arg in exc.args)
        except Exception:  # pragma: no cover - read-only args
            pass

    def token_sink(
        self, on_token: Callable[[str], None] | None
    ) -> Callable[[str], None] | None:
        """Wrap ``on_token`` so streamed text is redacted as it is generated."""
        if not self.active or on_token is None:
            return on_token
        self._token_stream = StreamingRedactor(on_token, memory=self.memory)
        return self._token_stream.feed

    def end_token_stream(self, *, discard: bool = False) -> None:
        """End one generation's token stream.

        Normally the held-back tail is redacted and emitted. When generation
        failed (``discard``), the tail is dropped: it can hold the first half
        of a value that no pattern matches on its own.
        """
        if self._token_stream is None:
            return
        if discard:
            self._token_stream.discard()
        else:
            self._token_stream.flush()
        self.redacted = self.redacted or self._token_stream.redacted

    def progress_sink(
        self, on_progress: Callable[[dict], None] | None
    ) -> Callable[[dict], None] | None:
        """Wrap ``on_progress``: details can quote the question or a sub-query."""
        if not self.active or on_progress is None:
            return on_progress
        return lambda event: on_progress(self.payload(event))

    def stage_sink(
        self, on_stage: Callable[[str], None] | None
    ) -> Callable[[str], None] | None:
        if not self.active or on_stage is None:
            return on_stage
        return lambda stage: on_stage(self.text(stage))

    def writer(self, target: Any) -> Any:
        """Proxy for a durable writer (training logs): every argument is redacted."""
        if not self.active:
            return target
        return _RedactingWriter(target, self)

    def text(self, value: str) -> str:
        if not self.active or not isinstance(value, str):
            return value
        out, changed = redact_text(value, memory=self.memory)
        self.redacted = self.redacted or changed
        return out

    def clip(self, value: str, limit: int, suffix: str = "") -> str:
        """Redact, then shorten to ``limit`` characters (plus ``suffix`` if cut).

        Use this for every preview. Cutting first can split an email address
        or phone number so that redaction no longer recognises it.
        """
        if not value:
            return value
        safe = self.text(value)
        return safe[:limit] + suffix if len(safe) > limit else safe

    def payload(self, value: Any) -> Any:
        if not self.active:
            return value
        out, changed = redact_payload(value, memory=self.memory)
        self.redacted = self.redacted or changed
        return out

    def step(self, step: PipelineStep) -> PipelineStep:
        if not self.active:
            return step
        return dataclasses.replace(step, details=self.payload(step.details))

    def result(self, result: dict) -> dict:
        """Redact every text field of a response; ids, scores and timings pass through."""
        if not self.active:
            return result
        out = self.payload(result)
        metrics = out.get("metrics")
        if isinstance(metrics, dict):
            metrics["pii_redacted"] = bool(metrics.get("pii_redacted")) or self.redacted
            # The value memory stopped growing at its cap: values seen after
            # that are redacted by the pattern pass only.
            metrics["value_memory_full"] = bool(metrics.get("value_memory_full")) or self.memory.full
        return out


class _RedactingWriter:
    """Calls the wrapped object's methods with every argument redacted."""

    def __init__(self, target: Any, redactor: _RequestRedactor) -> None:
        self._target = target
        self._redactor = redactor

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        if not callable(attr):
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            return attr(*self._redactor.payload(list(args)), **self._redactor.payload(kwargs))

        return call


class _UnlessDeletedWriter:
    """Passes a training-log entry through only while no delete has landed since the request began.

    The check and the write hold the logger's lock, which a delete's clear also
    takes after it moves the generation. An entry is either written before the
    clear, which removes it, or dropped.
    """

    def __init__(self, target: Any, deleted: Callable[[], bool]) -> None:
        self._target = target
        self._deleted = deleted

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        if not callable(attr):
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            with getattr(self._target, "_lock", None) or contextlib.nullcontext():
                if self._deleted():
                    return None
                return attr(*args, **kwargs)

        return call


_OVERVIEWS_WHEN_NOTHING_FOUND = 5


class Orchestrator:
    """Runs one question from search to checked answer, and owns the state that takes."""

    def __init__(
        self,
        planner: Planner,
        retrieval: RetrievalEngine,
        gatherer: Gatherer,
        provider_factory: ProviderFactory,
        telemetry: TelemetryStore,
        memory_store: ConversationMemory | None = None,
        policy_registry: LocalFirstRegistry | None = None,
        document_store: Any | None = None,
    ) -> None:
        self._planner = planner
        self._retrieval = retrieval
        self._gatherer = gatherer
        self._providers = provider_factory
        self._telemetry = telemetry
        self._memory = memory_store
        self._policy_registry = policy_registry
        self._provider: LLMProvider | None = None
        self._compressor = ContextCompressor()
        self._config: AppConfig | None = None
        self._adaptive_gate = AdaptiveGate()
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._cancelled_traces: OrderedDict[str, None] = OrderedDict()
        self._hierarchy_builder = HierarchyBuilder()
        self._document_trees: dict[str, DocumentTree] = {}
        self._graph_rag: GraphRAG | None = None
        self._graph_ready = False
        self._graph_scope_document_ids: tuple[str, ...] | None = None
        self._hierarchy_ready = False
        self._conflict_detector = ConflictDetector()
        self._decision_logger = get_decision_logger()
        self._ragas_evaluator = RAGASEvaluator()
        self._chunk_records: list[tuple[str, Any]] = []
        self._citation_verifier = CitationVerifier()
        self._artifact_builder = get_artifact_builder()
        self._hallucination_firewall = HallucinationFirewall(min_overlap=0.5)
        self._last_trace_bundle: TraceBundle | None = None
        self._hyde_generator = get_hyde_generator()
        self._abstention_rules = get_abstention_rules()
        self._document_store = (
            document_store if document_store is not None else getattr(retrieval, "_docs", None)
        )
        # Source screening: per-document trust and assistant-directed text.
        self._source_screener = SourceScreener(
            self._document_store,
            policy_getter=self._untrusted_directive_policy,
        )
        if hasattr(gatherer, "set_source_screener"):
            gatherer.set_source_screener(self._source_screener)
        if hasattr(retrieval, "set_source_screener"):
            # Index-time graph builds screen with the same rules.
            retrieval.set_source_screener(self._source_screener)
        if hasattr(retrieval, "set_pii_redaction_getter"):
            retrieval.set_pii_redaction_getter(lambda: self.pii_redaction_state().active)
        if hasattr(self._artifact_builder, "set_source_screener"):
            self._artifact_builder.set_source_screener(self._source_screener)
        # Content digest of each source document when the chunk records,
        # trees and graph were taken from the retriever. Derived artifacts
        # for a document whose text has changed since are not used.
        self._artifact_source_digests: dict[str, str] = {}
        # A delete (in a worker thread) clears the state above and moves the
        # generation. A graph or tree build started inside a request keeps
        # its result only if the generation has not moved since it read the
        # chunk records.
        self._derived_lock = threading.Lock()
        self._derived_generation = 0

    def _untrusted_directive_policy(self) -> str:
        retrieval_config = getattr(self._config, "retrieval", None)
        return getattr(retrieval_config, "untrusted_directive_policy", POLICY_WITHHOLD)

    def rebuild(
        self,
        config: AppConfig,
        policy_registry: LocalFirstRegistry | None = None,
        provider: Any = None,
        *,
        update_screening: bool = True,
    ) -> None:
        """Apply ``config``, all or nothing.

        ``policy_registry`` checks the provider against the new config's own
        policy when the shared registry has not been moved to it yet.
        ``provider`` is the provider already built for ``config`` (see
        ``build_provider``); without it, it is built here before anything
        changes. If any step fails, every attribute this method assigns is
        put back and the error is raised.

        Clearing conversation memory and advancing the screening revision on
        a policy change cannot be undone, so they run only once the update
        has succeeded. A caller with later steps that can still fail passes
        ``update_screening=False`` and calls ``apply_screening_inputs``
        itself once they have succeeded.
        """
        registry = policy_registry or self._policy_registry
        if config.provider and registry is not None:
            registry.ensure_runtime_allowed("llm")
        if provider is None:
            # Built before anything is assigned, so a provider that cannot be
            # built leaves the running config in place.
            provider = self.build_provider(config)
        previous_policy = self.screening_policy()
        state = self.config_state()
        try:
            self._apply_rebuild(config, provider)
        except BaseException:
            self.restore_config_state(state)
            raise
        if update_screening:
            self.apply_screening_inputs(previous_policy)

    def screening_policy(self) -> str | None:
        """The running config's untrusted-directive policy, or None with no config."""
        return self._untrusted_directive_policy() if getattr(self, "_config", None) else None

    def apply_screening_inputs(self, previous_policy: str | None) -> None:
        """Screening side effects of a config update that has succeeded.

        A policy change drops cached answers and conversation memory, and the
        durable screening revision advances when the policy or the detector
        version differs from the one recorded, including across restarts.
        """
        if previous_policy is not None and previous_policy != self._untrusted_directive_policy():
            self._forget_after_screening_change()
        self._source_screener.note_screening_inputs()

    # Attributes rebuild() assigns. config_state()/restore_config_state()
    # let a failed config update put all of them back.
    _CONFIG_STATE_ATTRS = (
        "_config",
        "_planner",
        "_provider",
        "_document_trees",
        "_hierarchy_ready",
        "_chunk_records",
        "_graph_rag",
        "_graph_ready",
        "_graph_scope_document_ids",
        "_compressor",
        "_artifact_source_digests",
    )

    def build_provider(self, config: AppConfig) -> Any:
        """The provider ``config`` asks for, or None when it names none."""
        return self._providers.build(config.provider) if config.provider else None

    def config_state(self) -> dict[str, Any]:
        """Snapshot of everything rebuild() changes, for restore_config_state().

        That includes the planner's own config and provider, which rebuild()
        sets on it.
        """
        state = {
            name: getattr(self, name)
            for name in self._CONFIG_STATE_ATTRS
            if hasattr(self, name)
        }
        planner = getattr(self, "_planner", None)
        state["__planner__"] = (planner, planner_config_state(planner))
        state["__derived_generation__"] = getattr(self, "_derived_generation", None)
        return state

    # What a delete forgets. A snapshot of these from before a delete is not put back.
    _DERIVED_STATE_ATTRS = frozenset({
        "_document_trees",
        "_hierarchy_ready",
        "_chunk_records",
        "_graph_rag",
        "_graph_ready",
        "_graph_scope_document_ids",
        "_artifact_source_digests",
    })

    def restore_config_state(self, state: dict[str, Any]) -> None:
        state = dict(state)
        planner, planner_state = state.pop("__planner__", (None, {}))
        generation = state.pop("__derived_generation__", None)
        with self._derived_lock:
            # A delete since the snapshot forgot the graph, trees and chunk
            # records in it. They stay forgotten.
            deleted_since = generation != getattr(self, "_derived_generation", None)
            for name, value in state.items():
                if deleted_since and name in self._DERIVED_STATE_ATTRS:
                    continue
                setattr(self, name, value)
        restore_planner_config_state(planner, planner_state)

    def _apply_rebuild(self, config: AppConfig, provider: Any) -> None:
        self._config = config
        self._planner.rebuild(config)
        if provider is not None:
            self._provider = provider
        if type(self._provider) is OllamaProvider:
            self._provider.context_window = config.retrieval.max_context_tokens
        if hasattr(self._planner, "set_provider"):
            self._planner.set_provider(self._provider)

        # Only build if not already loaded (prevents double-build on startup)
        if hasattr(self._retrieval, "_chunks") and not self._retrieval._chunks or not hasattr(self._retrieval, "_chunks"):
            self._retrieval.build()

        self._take_derived_from_retriever(replace_graph=False)

        self._compressor = ContextCompressor(
            max_tokens=config.retrieval.target_tokens,
        )
        if not getattr(config.retrieval, "graph", False):
            self._graph_rag = None
            self._graph_ready = False
            self._graph_scope_document_ids = None

        self._sync_artifact_status()

    def _sync_artifact_status(self) -> None:
        """Tell the artifact builder what the retriever's trees and graph are, for the UI (G4)."""
        if self._hierarchy_ready:
            self._artifact_builder.set_status("raptor", ArtifactStatus.READY)
            self._artifact_builder.set_items("raptor", sum(len(t.nodes) for t in self._document_trees.values()))

        if self._graph_ready:
            self._artifact_builder.set_status("graph_rag", ArtifactStatus.READY)
            if self._graph_rag:
                self._artifact_builder.set_items("graph_rag", len(self._graph_rag.entities))
        elif getattr(self._retrieval, "_graph_failed", False):
            self._artifact_builder.set_status("graph_rag", ArtifactStatus.FAILED)

    def _take_derived_from_retriever(self, *, replace_graph: bool) -> None:
        """Take the trees, chunk records, digests and graph the retriever holds now.

        With ``replace_graph`` the graph is whatever the retriever holds, or
        None; without it an existing graph is kept when the retriever has none,
        provided every document behind it still has the text it was built from.
        """
        retriever_graph = getattr(self._retrieval, "_graph_rag", None)
        kept_graph = None if (retriever_graph or replace_graph) else getattr(self, "_graph_rag", None)
        # Checked now, against the digests the kept graph was built under. Once
        # they are replaced below, a document whose text changed since would
        # look current.
        kept_graph_is_current = kept_graph is None or self._graph_documents_are_current(kept_graph)
        recorded = dict(getattr(self, "_artifact_source_digests", None) or {})
        if hasattr(self._retrieval, "get_document_trees"):
            try:
                self._document_trees = self._retrieval.get_document_trees()
                self._hierarchy_ready = bool(self._document_trees)
            except Exception:
                self._document_trees = {}
                self._hierarchy_ready = False
        if hasattr(self._retrieval, "get_chunk_records"):
            try:
                self._chunk_records = self._retrieval.get_chunk_records()
            except Exception:
                self._chunk_records = []
        self._artifact_source_digests = dict(getattr(self._retrieval, "_indexed_source_hashes", None) or {})
        if any(self._artifact_source_digests.get(doc_id) != digest for doc_id, digest in recorded.items()):
            # A document recorded before is gone or has other text now. What
            # the builder holds, or is building, came from the earlier text
            # and would look current under the new digests.
            try:
                self._artifact_builder.reset()
            except OSError:
                logger.exception("Could not remove a saved graph or tree file built from replaced text")

        if retriever_graph or replace_graph:
            self._graph_rag = retriever_graph or None
            self._graph_ready = bool(retriever_graph) and bool(getattr(self._retrieval, "_graph_ready", False))
            self._graph_scope_document_ids = None
        elif not kept_graph_is_current:
            self._graph_rag = None
            self._graph_ready = False
            self._graph_scope_document_ids = None

    @property
    def derived_generation(self) -> int:
        """Moves every time a delete forgets. Read it after the forget and pass it to the take."""
        return self._derived_generation

    def forget_derived_artifacts(self) -> None:
        """Drop every graph, tree and chunk record built from documents.

        Every delete route calls this once the rows are gone and before the
        index is rebuilt, so a failed rebuild still leaves nothing behind. A
        build already running finds the generation moved and keeps nothing.
        """
        with self._derived_lock:
            self._derived_generation += 1
            # New objects, not clear(): a request may be iterating the old ones.
            self._graph_rag = None
            self._graph_ready = False
            self._graph_scope_document_ids = None
            self._document_trees = {}
            self._hierarchy_ready = False
            self._chunk_records = []
            self._artifact_source_digests = {}
            self._artifact_builder.reset()

    def take_derived_artifacts_after_rebuild(self, generation: int | None = None) -> None:
        """After a delete's index rebuild succeeded, take what the retriever rebuilt.

        The graph is replaced unconditionally: one the retriever no longer
        holds was built from the corpus before the delete. ``generation`` is
        the value read after this delete's forget. If another delete has
        forgotten since, nothing is taken: this rebuild may hold that
        delete's document, and that delete's own rebuild takes next.
        """
        with self._derived_lock:
            if generation is not None and generation != self._derived_generation:
                return
            self._take_derived_from_retriever(replace_graph=True)
            # The forget set both statuses to not_built; what the rebuild
            # brought back is ready again.
            self._sync_artifact_status()

    def sync_derived_from_retriever(self) -> None:
        """Refresh chunk records, trees, and digests after index updates (e.g. new uploads)."""
        with self._derived_lock:
            recorded = dict(getattr(self, "_artifact_source_digests", None) or {})
            self._take_derived_from_retriever(replace_graph=False)
            if (
                self._artifact_source_digests != recorded
                and getattr(self._retrieval, "_graph_rag", None) is None
            ):
                self._graph_ready = False
                self._graph_scope_document_ids = None
            self._sync_artifact_status()

    def release_artifact_builder(self) -> None:
        """Cut the link from the process-wide artifact builder back to this orchestrator.

        The builder keeps a screener with the strictest policy: without one, a build would screen nothing.
        """
        if getattr(self._artifact_builder, "_source_screener", None) is self._source_screener:
            self._artifact_builder.set_source_screener(SourceScreener(self._document_store))

    def set_planner(self, planner: Planner) -> None:
        self._planner = planner

    def _forget_after_screening_change(self) -> None:
        """A source's standing changed: drop cached answers and stored turns.

        An answer produced while a document was allowed must not be replayed
        from cache or from conversation memory after it is withheld.
        """
        get_cache_manager().queries.invalidate_all()
        get_disk_query_cache().clear()
        memory = getattr(self, "_memory", None)
        if memory is not None and hasattr(memory, "clear_all"):
            memory.clear_all()

    def _request_screening_revision(self) -> int | None:
        """The screening revision this request started under."""
        report = current_screening_report()
        if report is not None:
            return report.screening_revision
        return self._source_screener.screening_revision()

    def _screening_changed_during_request(self) -> bool:
        """True when the screening revision or the policy moved since this request started.

        The policy is compared as well as the revision: a config change whose
        screening-state write failed changes the policy and not the revision.
        """
        report = current_screening_report()
        start = report.screening_revision if report is not None else None
        if self._source_screener.revision_moved(start):
            return True
        return report is not None and self._source_screener.policy() != report.policy

    def _deleted_during_request(self) -> bool:
        """True when a document delete has landed since this request started."""
        start = _REQUEST_DELETE_GENERATION.get()
        return start is not None and start != self._derived_generation

    def _record_trace(self, *, steps: list[PipelineStep], **fields: Any) -> Trace:
        """Record this request's trace, without its answer if a delete landed during the request.

        A trace records no source document ids, so an answer finished after a
        delete may quote the deleted text. The store asks under the lock its
        ``clear`` takes, and a delete moves the generation before it clears.
        So the trace is either written before the clear, which removes it, or
        written after the move without its answer. The client's own response
        is not changed.
        """
        return self._telemetry.record(steps=steps, drop_answer=self._deleted_during_request, **fields)

    def _artifact_is_current(self, doc_id: str) -> bool:
        """True only when a derived artifact provably came from the text now stored.

        Missing provenance means drop: with no digest recorded for the source
        document at build time, the artifact is not used.
        """
        recorded = (getattr(self, "_artifact_source_digests", None) or {}).get(doc_id)
        if not recorded:
            return False
        hasher = getattr(getattr(self, "_retrieval", None), "compute_content_hash", None) or content_sha256
        document = self._source_screener.stored_document(doc_id)
        return document is not None and hasher(document.text) == recorded

    def _current_chunk_records(self) -> list[tuple[str, Any]]:
        """Chunk records whose source text is still the text stored now.

        ``_chunk_records`` is a snapshot from the last rebuild; ingest can
        replace a document after it. A record whose document has no recorded
        digest, or whose digest no longer matches, is dropped.
        """
        current: dict[str, bool] = {}
        kept = []
        for doc_id, chunk in getattr(self, "_chunk_records", None) or ():
            if doc_id not in current:
                current[doc_id] = self._artifact_is_current(doc_id)
            if current[doc_id]:
                kept.append((doc_id, chunk))
        return kept

    def _screen_derived(self, chunks: list) -> list:
        """Screen derived context and drop what was built from changed text."""
        current = [
            chunk for chunk in chunks
            if all(self._artifact_is_current(doc_id) for doc_id in chunk_source_document_ids(chunk))
        ]
        return self._source_screener.screen_chunks(current)

    async def _retrieve_with_raptor(
        self,
        query: str,
        document_ids: list[str] | None,
        base_chunks: list,
    ) -> list:
        """Overviews of the documents that ``base_chunks`` come from, never of the whole library.

        "What is this about?" shares no word with any document. When nothing was found, the newest few speak for the library.
        """
        allowed = {doc_id: tree for doc_id, tree in self._document_trees.items() if not document_ids or doc_id in document_ids}
        # Summaries derive from one document and share its standing.
        if found := dict.fromkeys(chunk.doc_id for chunk in base_chunks):
            return self._screen_derived([part for doc_id in found if doc_id in allowed for part in self._overviews(doc_id, allowed[doc_id])])
        newest: list[list] = []
        for doc_id in reversed(allowed):
            if passed := self._screen_derived(self._overviews(doc_id, allowed[doc_id])):
                newest.append(passed)
            if len(newest) == _OVERVIEWS_WHEN_NOTHING_FOUND:
                break
        return [part for parts in reversed(newest) for part in parts]

    def _overviews(self, doc_id: str, tree: Any) -> list:
        from .gatherer import EvidenceChunk

        root = tree.get_node(tree.root_id)
        if root is None:
            return []
        # clip_text, because a cut inside an e-mail address would hide the rest of it from redaction.
        nodes = [(root, "overview", "Overview", 0.85)]
        nodes += [(tree.get_node(child_id), f"{child_id}_summary", "Summary", 0.75) for child_id in root.children[:2]]
        return [
            EvidenceChunk(id=f"{doc_id}_{part}", title=f"{clip_text(node.title, 200)} ({kind})", snippet=node.summary, score=score, doc_id=doc_id)
            for node, part, kind, score in nodes if node and node.summary
        ]

    def _normalize_graph_scope(self, document_ids: list[str] | None) -> tuple[str, ...] | None:
        """Return a stable GraphRAG document scope, or None for all documents.

        A list that names every indexed document is the same scope as no list,
        so a key that may read everything shares the owner's graph. Naming a
        document less, such as one added since the list was made, is not.
        """
        if not document_ids:
            return None
        named = set(document_ids)
        indexed = {doc_id for doc_id, _ in getattr(self, "_chunk_records", None) or ()}
        return None if indexed and indexed <= named else tuple(sorted(named))

    def _graph_scope_matches(self, document_ids: list[str] | None) -> bool:
        """Check that the loaded GraphRAG context was built for this request scope."""
        return self._graph_scope_document_ids == self._normalize_graph_scope(document_ids)

    def _graph_entity_in_scope(
        self, entity: Any, allowed_document_ids: set[str], graph: GraphRAG | None = None,
    ) -> bool:
        """Return whether an entity has at least one mention in an allowed document."""
        graph = graph if graph is not None else self._graph_rag
        if graph is None:
            return False
        chunk_documents = getattr(graph, "chunk_documents", {})
        return any(chunk_documents.get(chunk_id) in allowed_document_ids for chunk_id in getattr(entity, "mentions", []))

    async def _retrieve_with_graph(
        self,
        query: str,
        document_ids: list[str] | None,
    ) -> list:
        """GraphRAG-style retrieval using screening-safe PPR and community summaries.

        Uses Personalized PageRank over allowed non-withheld documents resolved
        strictly against live chunk records, plus community summaries whose
        contributing documents all pass screening.
        """
        from .gatherer import EvidenceChunk

        # One reference for the whole call: a delete may clear the attribute
        # from another thread while this runs.
        graph = self._graph_rag
        if not graph or (not graph.graph and not getattr(graph, "entities", None)):
            return []
        if not self._graph_scope_matches(document_ids):
            return []

        allowed_document_ids = set(document_ids) if document_ids else None

        # 1. Screening-safe Personalized PageRank (HippoRAG 2-style multi-hop)
        live_records = self._current_chunk_records()
        live_chunk_map: dict[str, tuple[str, Any]] = {}
        candidate_doc_ids: set[str] = set()
        for doc_id, chunk_obj in live_records:
            if allowed_document_ids is not None and doc_id not in allowed_document_ids:
                continue
            cid = f"{doc_id}-{chunk_obj.index}"
            live_chunk_map[cid] = (doc_id, chunk_obj)
            candidate_doc_ids.add(doc_id)

        ppr_chunks: list[EvidenceChunk] = []
        if hasattr(graph, "ppr_retrieve") and candidate_doc_ids:
            with outside_request_report():
                usable_doc_ids = {
                    doc_id
                    for doc_id in candidate_doc_ids
                    if not self._source_screener.is_withheld(doc_id)
                }
            if usable_doc_ids:
                ppr_kwargs: dict[str, Any] = {"top_k": 5}
                if _accepts_kwarg(graph.ppr_retrieve, "allowed_doc_ids"):
                    ppr_kwargs["allowed_doc_ids"] = usable_doc_ids
                if _accepts_kwarg(graph.ppr_retrieve, "strict_provenance"):
                    ppr_kwargs["strict_provenance"] = True
                try:
                    ppr_hits = graph.ppr_retrieve(query, **ppr_kwargs)
                except Exception:
                    ppr_hits = []
                title_cache: dict[str, str] = {}
                for cid, ppr_score in ppr_hits or []:
                    # Resolve strictly against live chunk records; never guess doc_id from chunk_id.
                    record = live_chunk_map.get(str(cid))
                    if record is None:
                        continue
                    doc_id, chunk_obj = record
                    if allowed_document_ids is not None and doc_id not in allowed_document_ids:
                        continue
                    if doc_id not in title_cache:
                        stored_doc = self._source_screener.stored_document(doc_id)
                        title_cache[doc_id] = (
                            stored_doc.title if stored_doc is not None else f"Document {doc_id}"
                        )
                    chunk_text = getattr(chunk_obj, "text", "") or ""
                    if not chunk_text.strip():
                        continue
                    ppr_chunks.append(
                        EvidenceChunk(
                            id=str(cid),
                            title=title_cache[doc_id],
                            snippet=chunk_text,
                            score=float(ppr_score),
                            doc_id=doc_id,
                            novelty_text=chunk_text,
                            start_char=getattr(chunk_obj, "start_char", None),
                            end_char=getattr(chunk_obj, "end_char", None),
                            chunk_id=str(cid),
                        )
                    )

        # 2. Community summaries matched to relevant entities
        community_chunks: list[EvidenceChunk] = []
        if graph.graph and getattr(graph, "communities", None):
            relevant_entities = graph.query_entities(query, top_k=5)
            relevant_entity_names: set[str] = set()
            for entity in relevant_entities:
                if allowed_document_ids and not self._graph_entity_in_scope(entity, allowed_document_ids, graph):
                    continue
                relevant_entity_names.add(graph._normalize_name(entity.name))

            if relevant_entity_names:
                # Match communities to the query first, then screen only their sources.
                for community in graph.communities:
                    community_entity_names = set(community.entities)
                    if not (relevant_entity_names & community_entity_names and community.summary):
                        continue
                    sources = self._community_source_documents(community, graph)
                    if not sources:
                        # Missing provenance: the summary cannot be screened, so it is not used.
                        continue
                    if allowed_document_ids is not None and not allowed_document_ids.issuperset(sources):
                        continue
                    community_chunks.append(EvidenceChunk(
                        id=f"community_{community.id}",
                        title=f"Topic: {', '.join(community.entities[:3])}",
                        snippet=community.summary,
                        score=0.8,
                        source_document_ids=sources,
                    ))

        screened_ppr = self._screen_derived(ppr_chunks)[:5]
        # A summary is used only when every contributing document passes.
        screened_communities = self._screen_derived(community_chunks)[:5]
        seen_ids: set[str] = set()
        combined: list[EvidenceChunk] = []
        for chunk in screened_ppr + screened_communities:
            if chunk.id not in seen_ids:
                seen_ids.add(chunk.id)
                combined.append(chunk)
        return combined

    def _community_source_documents(self, community: Any, graph: GraphRAG | None = None) -> tuple[str, ...]:
        """Every document that contributed to a community, or () if any is unknown.

        Contributors are the chunks that mention the community's entities and
        the chunks behind relationships between them. Chunk ids are mapped
        through the graph's recorded chunk-to-document table only.
        """
        graph = graph if graph is not None else self._graph_rag
        if graph is None:
            return ()
        chunk_documents = getattr(graph, "chunk_documents", {}) or {}
        entities = getattr(graph, "entities", {}) or {}
        members = set(getattr(community, "entities", []) or [])
        chunk_ids: list[str] = []
        for name in members:
            entity = entities.get(name)
            if entity is None:
                return ()
            chunk_ids.extend(getattr(entity, "mentions", []) or [])
        normalize = getattr(graph, "_normalize_name", lambda value: value)
        for relationship in getattr(graph, "relationships", []) or []:
            if normalize(relationship.source) in members and normalize(relationship.target) in members:
                chunk_ids.extend(relationship.chunk_ids or [])
        if not chunk_ids:
            return ()
        sources: set[str] = set()
        for chunk_id in chunk_ids:
            doc_id = chunk_documents.get(chunk_id)
            if not doc_id:
                return ()
            sources.add(str(doc_id))
        return tuple(sorted(sources))

    async def _ensure_graph_context(
        self,
        force: bool = False,
        document_ids: list[str] | None = None,
        on_progress: Callable[[str, int, int, str | None], None] | None = None,
    ) -> None:
        """Build GraphRAG context on demand for the current document scope."""
        target_scope = self._normalize_graph_scope(document_ids)
        if (
            not self._config
            or (not force and not getattr(self._config.retrieval, "graph", False))
            or (self._graph_ready and self._graph_scope_document_ids == target_scope)
        ):
            return
        if self._provider is None or not self._chunk_records:
            return
        # Read before the chunk records: a delete or a screening change after
        # this point discards the result and stops the build before its next
        # model call.
        generation = self._derived_generation
        screening_revision = self._source_screener.screening_revision()
        screening_policy = self._source_screener.policy()

        def should_continue() -> bool:
            return self._derived_generation == generation and not self._source_screener.screening_moved(
                screening_revision, screening_policy
            )

        try:
            graph_builder = GraphRAG()
            evidence_chunks: list[EvidenceChunk] = []
            scoped_document_ids = set(target_scope) if target_scope is not None else None
            # Build-time screening: documents assessed for the build are not
            # sources of the request that triggered it.
            with outside_request_report():
                scoped_records = [
                    (doc_id, chunk)
                    for doc_id, chunk in self._current_chunk_records()
                    if (scoped_document_ids is None or doc_id in scoped_document_ids)
                    and not self._source_screener.is_withheld(doc_id)
                ]
            # Tighten limit to 100 for faster builds as requested by user
            max_chunks = min(len(scoped_records), 100)
            graph_redactor = _RequestRedactor(self.pii_redaction_state().active)
            if graph_redactor.active:
                seen_docs: set[str] = set()
                for doc_id, _ in scoped_records[:max_chunks]:
                    if doc_id in seen_docs:
                        continue
                    seen_docs.add(doc_id)
                    stored = self._source_screener.stored_document(doc_id)
                    if stored is not None:
                        graph_redactor.register(getattr(stored, "title", None), getattr(stored, "text", None))
            for doc_id, chunk in scoped_records[:max_chunks]:
                tree = self._document_trees.get(doc_id)
                title = ""
                if tree:
                    root = tree.get_node(tree.root_id)
                    title = root.title if root else ""
                if not title:
                    title = f"Document {doc_id}"
                evidence_chunks.append(EvidenceChunk(
                    id=f"{doc_id}-{chunk.index}",
                    title=graph_redactor.text(title),
                    snippet=graph_redactor.text(chunk.text),
                    score=0.8,
                    doc_id=doc_id,
                ))
            if not evidence_chunks:
                with self._derived_lock:
                    if should_continue():
                        self._graph_rag = None
                        self._graph_ready = False
                        self._graph_scope_document_ids = target_scope
                return

            await graph_builder.build_from_chunks(
                evidence_chunks,
                self._provider,
                on_progress=on_progress,
                should_continue=should_continue,
            )
            if not should_continue():
                return
            graph_builder.detect_communities()
            await graph_builder.summarize_communities(
                self._provider,
                on_progress=on_progress,
                should_continue=should_continue,
            )
            with self._derived_lock:
                if should_continue():
                    self._graph_rag = graph_builder
                    self._graph_ready = True
                    self._graph_scope_document_ids = target_scope
        except Exception:
            with self._derived_lock:
                if should_continue():
                    self._graph_ready = False

    async def _ensure_hierarchy_context(
        self,
        force: bool = False,
        on_progress: Callable[[str, int, int, str | None], None] | None = None,
    ) -> None:
        """Build hierarchical document trees if not provided by retriever."""
        if self._hierarchy_ready and not force:
            return
        if not self._chunk_records:
            return
        # Read before the chunk records; a delete after this discards the trees.
        generation = self._derived_generation
        doc_texts: dict[str, list[str]] = {}
        # Records from text replaced since the snapshot are left out.
        for doc_id, chunk in self._current_chunk_records():
            text = getattr(chunk, "text", None) or getattr(chunk, "snippet", "")
            if not text:
                continue
            doc_texts.setdefault(doc_id, []).append(text)
        if not doc_texts:
            return
        try:
            trees: dict[str, DocumentTree] = {}
            total_docs = len(doc_texts)
            if on_progress:
                on_progress("building_hierarchy", 0, total_docs)

            for idx, (doc_id, parts) in enumerate(doc_texts.items()):
                combined = "\n\n".join(parts)
                if not combined.strip():
                    continue
                tree = self._hierarchy_builder.build(
                    combined,
                    document_id=doc_id,
                    title=f"Document {doc_id}",
                )
                trees[doc_id] = tree
                if on_progress:
                    on_progress("building_hierarchy", idx + 1, total_docs)

            if trees:
                with self._derived_lock:
                    if self._derived_generation == generation:
                        self._document_trees = trees
                        self._hierarchy_ready = True
        except Exception:
            with self._derived_lock:
                if self._derived_generation == generation:
                    self._hierarchy_ready = False

    def _query_cache_scope(
        self,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
        conversation_id: str | None = None,
        cache_scope: str | None = None,
        query_mode: QueryMode | None = None,
        memory_context: str = "",
    ) -> str | None:
        """Create a request-scope fingerprint for full-answer cache entries.

        Full query results include generated text and source snippets, so the cache
        must vary on request-local inputs that can change authorization or model
        context.  Routers may pass an already-hashed user/ACL scope in
        ``cache_scope``; direct callers are still protected by folding document
        filters, chat history, memory conversation IDs, conversation memory text,
        and query mode into this fingerprint.
        """
        scope_payload = {
            "cache_scope": cache_scope or "",
            "document_ids": sorted(document_ids or []),
            "history": history or [],
            "conversation_id": conversation_id or "",
            "memory_context": memory_context or "",
            "query_mode": query_mode.value if query_mode else "",
        }
        if not any(scope_payload.values()):
            return None
        encoded = json.dumps(scope_payload, sort_keys=True, default=str)
        return hashlib.sha256(encoded.encode()).hexdigest()[:16]

    def _semantic_search_available(self) -> bool:
        """True when the retriever has both an embedding model and vectors to compare."""
        retrieval = self._retrieval
        embedder = getattr(retrieval, "_embedder", None)
        if embedder is None:
            return False
        embeddings = getattr(retrieval, "_embeddings", None)
        try:
            if embeddings is not None and len(embeddings) > 0:
                return True
        except TypeError:
            pass
        return bool(getattr(retrieval, "_bq_ready", False))

    def _cache_config_hash(
        self,
        document_ids: list[str] | None,
        cache_scope: str | None = None,
    ) -> str:
        config = self._config
        provider = config.provider if config else None
        report = current_screening_report()
        payload = {
            "answer_path_version": 4,
            "nli": semantic_evidence.model_revision(),
            "document_ids": document_ids or [],
            "cache_scope": cache_scope or "",
            # Keep keyword-only answers separate from answers found with embeddings.
            "semantic_search_available": self._semantic_search_available(),
            # Answers depend on what screening allowed: an entry written under
            # an earlier trust decision, policy or detector is not served.
            "screening": {
                "revision": report.screening_revision if report is not None else None,
                "detector_version": DETECTOR_VERSION,
                "legacy_filter_version": LEGACY_FILTER_VERSION,
            },
            "retrieval": config.retrieval.model_dump() if config else {},
            # An answer cached while redaction was off was built without the
            # request's value memory. Serving it after redaction is turned on
            # could return a value whose context was trimmed away, so the two
            # states never share an entry.
            "pii_redaction_active": self.pii_redaction_state().active,
            "provider": {
                "name": provider.name if provider else "",
                "base_url": str(provider.base_url) if provider else "",
                "planner_model": provider.planner_model if provider else "",
                "gatherer_model": provider.gatherer_model if provider else "",
                "generator_model": provider.generator_model if provider else "",
            },
        }
        encoded = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(encoded.encode()).hexdigest()[:16]

    def pii_redaction_state(self) -> PIIRedactionState:
        """Effective PII redaction state: the data policy decides, the env var can only add.

        With no config loaded, the default data policy applies, which requires redaction.
        """
        data_policy = getattr(getattr(self, "_config", None), "data_policy", None) or ClientDataPolicy()
        return pii_redaction_state(bool(data_policy.pii_redaction_required))

    def redact_for_policy(self, value: Any) -> Any:
        """Apply the effective PII policy to a string or JSON-like value.

        For callers that return or store text outside ``answer()``: the
        question echoed by /rag/audit/trace, golden-eval results and reports,
        and the built GraphRAG and RAPTOR artifacts. Identifier keys and
        numbers pass through, as in ``redact_payload``.
        """
        if not value or not self.pii_redaction_state().active:
            return value
        return redact_payload(value)[0]

    def cancel_trace(self, trace_id: str) -> None:
        """Mark a trace as cancelled and cancel its active task if running."""
        if trace_id in self._cancelled_traces:
            self._cancelled_traces.move_to_end(trace_id)
        else:
            self._cancelled_traces[trace_id] = None
            while len(self._cancelled_traces) > _MAX_CANCELLED_TRACES:
                self._cancelled_traces.popitem(last=False)
        task = self._active_tasks.get(trace_id)
        if task is not None and not task.done():
            task.cancel()

    @staticmethod
    def _should_use_hyde(query: str, query_type: Any) -> tuple[bool, str | None]:
        """Gate HyDE off for exact-lookup queries where hypotheticals hurt recall."""
        qtype = (query_type.value if hasattr(query_type, "value") else str(query_type)).lower()
        if qtype == QueryType.LOCATOR.value:
            return False, "locator_query"
        if _QUOTED_PHRASE_RE.search(query):
            return False, "quoted_exact_match"
        words = query.split()
        if len(words) <= 6 and _EXACT_IDENTIFIER_RE.search(query):
            return False, "short_exact_identifier"
        return True, None

    async def answer(
        self,
        query: str,
        document_ids: list[str] | None = None,
        on_step: Callable[[PipelineStep], None] | None = None,
        on_token: Callable[[str], None] | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_progress: Callable[[dict], None] | None = None,
        history: list[dict[str, Any]] | None = None,
        conversation_id: str | None = None,
        trace_id: str | None = None,
        query_mode: QueryMode | None = None,  # P0.1: Grounded vs Open Domain
        cache_scope: str | None = None,
    ) -> dict:
        """Answer a query, applying the PII redaction policy to every return path.

        Source screening runs inside the request and decides what a model may
        see. Redaction wraps the outside and decides what leaves the service or
        is stored, so screening fields are redacted like any other text.

        When redaction is active, tokens still stream: each generation's
        text is redacted as it arrives and only the last few dozen characters
        are held back until it is safe to emit them (see StreamingRedactor).
        As without redaction, the final ``result`` is the source of truth for
        the answer, since later steps can still change it.
        """
        redactor = _RequestRedactor(self.pii_redaction_state().active)
        # The question and history are registered in full, before anything
        # trims or splits them.
        redactor.register(query, *[turn.get("content") for turn in history or [] if isinstance(turn, dict)])
        # Read once, together: the revision this request runs under and the key
        # that proves which earlier answers were written under it. Only the
        # exchanges whose answer verifies go any further.
        screening_revision, history_key = self._source_screener.screening_state()
        # The policy is read once. The request screens under this value and
        # its answer is signed with it, so the two cannot disagree.
        screening_policy = self._source_screener.policy()
        # Signed with the answer: a proof made under another policy or
        # detector does not verify here, whatever the key.
        proof_settings = f"{screening_revision}|{screening_policy}|{DETECTOR_VERSION}|{LEGACY_FILTER_VERSION}"
        answer_indexes = [
            index for index, turn in enumerate(history or [])
            if isinstance(turn, dict) and turn.get("role") == "assistant"
        ]
        history_carried = bool(history)
        history, history_withheld = screen_history(history, history_key, proof_settings)
        history_note: dict[str, bool] = {}
        delete_generation = _REQUEST_DELETE_GENERATION.set(self._derived_generation)
        try:
            result = await self._answer_screened(
                query,
                document_ids=document_ids,
                on_step=on_step,
                on_token=None if semantic_evidence.model_path() else redactor.token_sink(on_token),
                on_stage=redactor.stage_sink(on_stage),
                on_progress=redactor.progress_sink(on_progress),
                history=history,
                conversation_id=conversation_id,
                trace_id=trace_id,
                query_mode=query_mode,
                cache_scope=cache_scope,
                redactor=redactor,
                screening_revision=screening_revision,
                screening_policy=screening_policy,
                history_turns_withheld=len(history_withheld),
                history_note=history_note,
            )
        except Exception as exc:
            # The message can quote the question or a document, and callers
            # send it to the client (the stream's error event) or log it.
            redactor.end_token_stream(discard=True)
            redactor.exception(exc)
            raise
        finally:
            _REQUEST_DELETE_GENERATION.reset(delete_generation)
        redactor.end_token_stream()
        result = redactor.result(result)
        if on_token and semantic_evidence.model_path():
            on_token(result["answer"])
        if history_note.get("left_out"):
            # Screening changed after the history was accepted, and the
            # generation call sent none of it.
            history_withheld = answer_indexes
        history_sent: bool | None = None
        history_not_sent_reason: str | None = None
        if history_carried:
            history_sent = bool(history_note.get("sent"))
            if not history_sent:
                if not history or history_note.get("left_out"):
                    history_not_sent_reason = "screening"
                elif history_note.get("too_long"):
                    history_not_sent_reason = "too_long"
                else:
                    # A cache hit, or a path that sends no history to a model.
                    history_not_sent_reason = "no_generation_call"
        return self._stamp_history_screening(
            result, screening_revision, history_key, history_withheld, proof_settings, screening_policy,
            history_sent=history_sent, history_not_sent_reason=history_not_sent_reason,
        )

    def _stamp_history_screening(
        self,
        result: dict,
        screening_revision: int | None,
        history_key: str | None,
        history_withheld: list[int],
        proof_settings: str = "",
        screening_policy: str | None = None,
        *,
        history_sent: bool | None = None,
        history_not_sent_reason: str | None = None,
    ) -> dict:
        """Add the history fields on the way out, so a cache hit carries them too.

        The proof covers the answer exactly as returned, after redaction. There
        is none when the screening revision or the policy moved during the
        request, or the state could not be read: that answer is not sent back
        as history.
        """
        if not isinstance(result, dict):
            return result
        result["history_turns_withheld"] = list(history_withheld)
        result["history_sent"] = history_sent
        result["history_not_sent_reason"] = history_not_sent_reason
        answer_text = result.get("answer")
        proven = (
            history_key is not None
            and isinstance(answer_text, str)
            and not self._source_screener.revision_moved(screening_revision)
            and (screening_policy is None or self._source_screener.policy() == screening_policy)
        )
        result["screening_proof"] = history_proof(history_key, answer_text, proof_settings) if proven else None
        return result

    async def _answer_screened(
        self,
        query: str,
        document_ids: list[str] | None = None,
        on_step: Callable[[PipelineStep], None] | None = None,
        on_token: Callable[[str], None] | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_progress: Callable[[dict], None] | None = None,
        history: list[dict[str, str]] | None = None,
        conversation_id: str | None = None,
        trace_id: str | None = None,
        query_mode: QueryMode | None = None,  # P0.1: Grounded vs Open Domain
        cache_scope: str | None = None,
        *,
        redactor: _RequestRedactor,
        screening_revision: int | None,
        screening_policy: str | None = None,
        history_turns_withheld: int = 0,
        history_note: dict[str, bool] | None = None,
    ) -> dict:
        """Run one request with source screening active for the whole request.

        Screening filters every chunk whether or not a report is active. The
        report collects what was withheld and flagged for the response.
        """
        report, token = begin_screening_report(
            screening_policy or self._source_screener.policy(), screening_revision, history_turns_withheld
        )
        try:
            result = await self._answer(
                query,
                document_ids=document_ids,
                on_step=on_step,
                on_token=on_token,
                on_stage=on_stage,
                on_progress=on_progress,
                history=history,
                conversation_id=conversation_id,
                trace_id=trace_id,
                query_mode=query_mode,
                cache_scope=cache_scope,
                redactor=redactor,
            )
        finally:
            end_screening_report(token)
        if history_note is not None:
            if report.history_left_out:
                history_note["left_out"] = True
            history_note["sent"] = report.history_sent
            history_note["too_long"] = report.history_too_long
        self._register_screened_sources(redactor, report)
        return self._attach_screening(result, report)

    def _source_screening_step(self, report: ScreeningReport) -> PipelineStep:
        now = datetime.now(UTC)
        return PipelineStep(
            name="source_screening",
            started_at=now,
            completed_at=now,
            duration_ms=0.0,
            details=report.step_details(),
            status="completed" if report.assessments else "skipped",
        )

    def _attach_screening(self, result: dict, report: ScreeningReport) -> dict:
        """Add screening fields to any response that does not carry them yet."""
        if not isinstance(result, dict) or "withheld_sources" in result:
            return result
        result["withheld_sources"] = [a.to_public() for a in report.withheld]
        result["flagged_sources"] = [a.to_public() for a in report.flagged]
        steps = result.get("steps")
        if isinstance(steps, list) and not any(
            isinstance(step, dict) and step.get("name") == "source_screening" for step in steps
        ):
            steps.append(pipeline_step_to_public_dict(self._source_screening_step(report)))
        if report.anything_withheld:
            notice = report.notice()
            answer_text = str(result.get("answer", ""))
            if notice not in answer_text:
                result["answer"] = f"{answer_text}\n\n{notice}" if answer_text else notice
        for key in ("chunks", "sources"):
            for entry in result.get(key) or []:
                if isinstance(entry, dict) and "trust_level" not in entry:
                    entry["trust_level"] = self._trust_for_entry(entry, report)
        return result

    def _register_screened_sources(self, redactor: _RequestRedactor, report: ScreeningReport | None) -> None:
        """Register withheld and flagged documents' text with the value memory.

        A withheld document never reaches a model, but its title and matched
        spans are returned to the operator. A span can cut a value off from the
        context that makes it recognisable, so the stored text is registered in
        full as well.
        """
        if not redactor.active or report is None:
            return
        for assessment in [*report.withheld, *report.flagged]:
            document = self._source_screener.stored_document(assessment.document_id)
            redactor.register(
                getattr(document, "text", None),
                getattr(document, "title", None),
                assessment.title,
                *assessment.matched_spans,
            )

    def _trust_for_entry(self, entry: dict, report: ScreeningReport) -> str:
        """Trust for a response entry, from its recorded source documents only."""
        sources = [str(doc_id) for doc_id in (entry.get("source_document_ids") or []) if doc_id]
        if not sources and entry.get("doc_id"):
            sources = [str(entry["doc_id"])]
        if not sources:
            return "unverified"
        assessments = [report.assessments.get(doc_id) for doc_id in sources]
        if all(a is not None and a.trust_level == "verified" and not a.withheld for a in assessments):
            return "verified"
        return "unverified"

    def _build_withheld_only_response(self, req: AnswerRequest, report: ScreeningReport) -> dict:
        """No usable evidence remained after withholding: say so, call no model."""
        req.record(self._source_screening_step(report))
        answer = (
            "No usable evidence remained for this question after source screening. "
            f"{report.notice()}"
        )
        if req.on_token is not None:
            req.on_token(answer)
        # Memory keeps only the redacted question and the public refusal. A
        # trust change can leave no admissible passages for a follow-up.
        result = self._finish(
            req, answer,
            metrics={"mode": "sources_withheld"},
            remember={"chunks_used": [], "sources_count": 0, "query_type": "sources_withheld"},
        )
        return self._attach_screening(result, report)

    def _resolve_active_preset_id(self) -> str:
        """Resolve the active retrieval preset name from config or best preset match."""
        retrieval = getattr(self._config, "retrieval", None)
        if retrieval is None:
            return "balanced"
        explicit = getattr(retrieval, "preset_id", None) or getattr(retrieval, "_preset_level", None)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip().lower()

        best_match = "balanced"
        best_score = -1
        for name, preset in RETRIEVAL_PRESETS.items():
            score = 0
            if getattr(retrieval, "dense_k", None) == preset.dense_k:
                score += 2
            elif abs(int(getattr(retrieval, "dense_k", 0) or 0) - preset.dense_k) <= 2:
                score += 1
            if bool(getattr(retrieval, "use_reranking", False)) == preset.use_reranking:
                score += 1
            if bool(getattr(retrieval, "raptor", False)) == preset.raptor:
                score += 1
            if bool(getattr(retrieval, "graph", False)) == preset.graph:
                score += 1
            if score > best_score:
                best_score = score
                best_match = name
        return best_match

    def _resolve_score_scale(
        self,
        *,
        rerank_enabled: bool,
        colbert_enabled: bool,
        precision_stats: dict[str, Any],
        routing_params: dict[str, Any],
    ) -> str:
        """Determine explicit score scale for abstention checks."""
        if rerank_enabled and getattr(self._retrieval, "_reranker", None) is not None:
            return "logit"
        if colbert_enabled and precision_stats.get("applied"):
            return "normalized"
        cfg_retrieval = getattr(self._config, "retrieval", None)
        retrieval_cfg = getattr(self._retrieval, "_config", None)
        fusion_mode = str(
            routing_params.get("fusion_mode")
            or getattr(retrieval_cfg, "fusion_mode", None)
            or getattr(cfg_retrieval, "fusion_mode", "rrf")
            or "rrf"
        ).lower()
        if fusion_mode in ("cc_dbsf", "dbsf"):
            return "normalized"
        dense_weight = getattr(retrieval_cfg, "dense_weight", getattr(cfg_retrieval, "dense_weight", 0.6))
        sparse_weight = getattr(retrieval_cfg, "sparse_weight", getattr(cfg_retrieval, "sparse_weight", 0.4))
        if dense_weight and not sparse_weight:
            return "normalized"
        return "rrf"

    def _cohort_embeddings_for_chunks(self, chunks: list[EvidenceChunk]) -> dict[str, Any] | None:
        """Look up dense embeddings for the current chunk cohort when available."""
        wanted = {str(c.chunk_id or c.id) for c in chunks} | {str(c.id) for c in chunks}
        if not wanted:
            return None
        lock = getattr(self._retrieval, "_index_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            raw_embeddings = getattr(self._retrieval, "_embeddings", None)
            raw_chunks = getattr(self._retrieval, "_chunks", None)
            if raw_embeddings is None or not raw_chunks:
                return None
            try:
                if len(raw_embeddings) != len(raw_chunks):
                    return None
            except TypeError:
                return None
            found: dict[str, Any] = {}
            for idx, (doc_id, chunk_obj) in enumerate(raw_chunks):
                cid = f"{doc_id}-{getattr(chunk_obj, 'index', idx)}"
                if cid in wanted:
                    found[cid] = raw_embeddings[idx]
                    if len(found) >= len(wanted):
                        break
        return found or None

    async def _answer(
        self,
        query: str,
        document_ids: list[str] | None = None,
        on_step: Callable[[PipelineStep], None] | None = None,
        on_token: Callable[[str], None] | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_progress: Callable[[dict], None] | None = None,
        history: list[dict[str, str]] | None = None,
        conversation_id: str | None = None,
        trace_id: str | None = None,
        query_mode: QueryMode | None = None,
        cache_scope: str | None = None,
        *,
        redactor: _RequestRedactor,
    ) -> dict:
        if trace_id is None:
            trace_id = uuid.uuid4().hex[:16]
        if trace_id in self._cancelled_traces:
            self._cancelled_traces.pop(trace_id, None)  # Reset for next use
            raise asyncio.CancelledError(f"Trace {trace_id} was cancelled before starting")

        current_task = asyncio.current_task()
        if current_task is not None:
            self._active_tasks[trace_id] = current_task
        try:
            result = await self._answer_body(
                query,
                document_ids=document_ids,
                on_step=on_step,
                on_token=on_token,
                on_stage=on_stage,
                on_progress=on_progress,
                history=history,
                conversation_id=conversation_id,
                trace_id=trace_id,
                query_mode=query_mode,
                cache_scope=cache_scope,
                redactor=redactor,
            )
            try:
                from .preset_metrics import get_preset_metrics_tracker

                preset_id = self._resolve_active_preset_id()
                tracker = get_preset_metrics_tracker()
                await asyncio.to_thread(tracker.record_from_result, preset_id, result)
            except Exception:
                pass
            return result
        finally:
            self._active_tasks.pop(trace_id, None)

    async def _answer_body(
        self,
        query: str,
        document_ids: list[str] | None = None,
        on_step: Callable[[PipelineStep], None] | None = None,
        on_token: Callable[[str], None] | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_progress: Callable[[dict], None] | None = None,
        history: list[dict[str, str]] | None = None,
        conversation_id: str | None = None,
        trace_id: str = "",
        query_mode: QueryMode | None = None,
        cache_scope: str | None = None,
        *,
        redactor: _RequestRedactor,
    ) -> dict:
        """One search, one model call, then one check of the answer that asks no model."""
        profile = getattr(self._retrieval, "get_runtime_profile", dict)()
        # A chat saved in the browser can hold "Provider request failed" as a past answer.
        history = [turn for turn in history or [] if not is_provider_error_answer(turn.get("content"))] or None
        req = AnswerRequest(
            query=query, search_query=query, redactor=redactor, trace_id=trace_id, document_ids=document_ids,
            history=history, conversation_id=conversation_id, runtime_profile=profile,
            on_step=on_step, on_token=on_token, on_stage=on_stage, on_progress=on_progress,
        )
        if conversation_id and self._memory is not None:
            # Another worker may have changed screening since memory was written.
            self._memory.forget_if_screening_moved(self._request_screening_revision())
            req.memory_context = self._memory.build_context_prompt(conversation_id, query)
            # Turns remembered from before redaction was turned on are raw.
            # The generator is about to see them, so register their values:
            # "My date of birth is 03/14/1985" in a stored turn must still be
            # redacted when the follow-up answer repeats the date alone.
            redactor.register(req.memory_context)
        if query_mode is None:
            configured = getattr(self._config, "query_mode", "grounded")
            query_mode = QueryMode(configured) if configured in ("grounded", "open_domain") else QueryMode.GROUNDED

        cache = self._saved_answer_key(req, query_mode, cache_scope)
        saved = self._saved_answer(req, cache)
        if saved is not None:
            return saved
        req.note("policy", {
            "conversation_id": conversation_id or "",
            "deployment_profile": profile.get("deployment_profile", ""),
            "runtime_backends": profile.get("backends", {}),
            "memory_context_loaded": bool(req.memory_context),
        })

        # Training logs are flushed to disk; every value they get is redacted.
        decision_log = redactor.writer(_UnlessDeletedWriter(self._decision_logger, self._deleted_during_request))
        gate = await self._adaptive_gate.should_retrieve(query)
        req.note("gating", {"decision": gate.decision.value, "reasoning": gate.reasoning})
        decision_log.log_gate_decision(
            query=query, request_id=trace_id, decision=gate.decision.value,
            confidence=gate.confidence, reasoning=gate.reasoning,
        )
        if gate.decision == GateDecision.NO_RETRIEVAL:
            return await self._generate_direct_answer(req)

        cfg = self._config.retrieval
        plan = await self._plan(req)
        query_type = getattr(plan, "query_type", QueryType.FACTUAL)
        # Only small comparison scopes can afford a search per missing document.
        comparison_ids = list(dict.fromkeys(document_ids or []))
        if not (2 <= len(comparison_ids) <= 4 and (query_type == QueryType.COMPARATIVE or is_comparison(query))):
            comparison_ids = []
        routing = dict(getattr(plan, "routing_params", None) or {})
        if isinstance(self._retrieval, HybridRetrievalEngine):
            # Passed with the query, so concurrent questions never share them.
            routing["use_reranking"] = cache.use_rerank
            routing["use_colbert"] = cache.use_colbert
        req.note("routing", {
            "use_raptor": cfg.raptor, "use_graph": cfg.graph,
            "rerank_enabled": cache.use_rerank, "use_colbert": cache.use_colbert,
        })
        decision_log.log_route_decision(
            query=query, request_id=trace_id, decision=str(query_type), features={"searches": len(plan.steps)},
            suggested_k=plan.steps[0].dense_k, use_rerank=cache.use_rerank, max_iterations=1,
        )
        await self._prepare_overviews(req)

        self._stop_if_cancelled(req)
        found, search_stats = await self._search(req, plan, comparison_ids, routing)
        if req.search_aborted:
            # Also when only one of several searches was stopped: half a comparison is not an answer.
            return self._index_updating_response(req)
        chunks, retrieval = await self._read_results(req, plan, found, routing, search_stats)
        report = current_screening_report() or ScreeningReport()
        if not chunks and report.anything_withheld:
            self._register_screened_sources(redactor, report)
            return self._build_withheld_only_response(req, report)
        coverage, missing = question_coverage(query, chunks)
        decision_log.log_retrieval_verdict(
            query=query,
            verdict="empty" if not chunks else "weak" if retrieval["second_step"] else "enough",
            confidence=None,
            chunks_count=len(chunks),
            iteration=2 if retrieval["second_step"] else 1,
            corrective_action=retrieval["second_step"],
            coverage_ratio=coverage,
            # Pieces of a value cut out of the question no longer look like one.
            missing_aspects=None if redactor.active else missing[:5],
        )
        if query_mode == QueryMode.GROUNDED and not chunks:
            return self._no_evidence_response(req, plan)
        if cfg.abstain_when_unverified:
            weak = self._abstention_rules.check(
                chunks=chunks,
                coverage_ratio=coverage,
                plan_coverage_ratio=coverage,
                query=query,
                score_scale=self._resolve_score_scale(
                    rerank_enabled=cache.use_rerank, colbert_enabled=retrieval["colbert_enabled"],
                    precision_stats=retrieval["precision_stats"], routing_params=routing,
                ),
            )
            if weak.should_abstain:
                return self._build_abstention_response(req, weak, chunks)

        # From here on chunk n is the passage numbered [n] in the prompt, in
        # the check and in the response.
        chunks, passages, citations = self._choose_evidence(req, chunks)
        with req.step("conflict_detection") as step:
            conflicts = self._conflict_detector.detect(chunks)
            step.details = {
                "has_conflicts": conflicts.has_conflicts,
                "conflict_count": len(conflicts.conflicts),
                "conflicts_summary": [
                    f"{redactor.clip(one, 50)}... vs {redactor.clip(other, 50)}..."
                    for one, other, _ in conflicts.conflicts[:3]
                ],
            }

        self._stop_if_cancelled(req)
        no_documents_used = query_mode == QueryMode.OPEN_DOMAIN and not passages
        answer, generation = await self._answer_from_evidence(
            req, passages, conflicts.has_conflicts, open_domain=query_mode == QueryMode.OPEN_DOMAIN,
        )
        no_generator_reason = _no_generator_reason(generation)
        # The text is then an error message: nothing below may judge or save it.
        generation_failed = generation["status"] == "error"
        truncated = bool(generation.get("truncated"))
        check, passed, citation_check = None, None, {}
        if not generation_failed and not truncated and not no_documents_used:
            check, passed = self._check_answer(req, answer, chunks)
            with req.step("citation_verification") as step:
                citation_result = self._citation_verifier.verify(answer, chunks)
                step.details = citation_check = citation_result.to_trace_dict()
                step.status = "passed" if citation_result.final_pass else "flagged"
        claims = list(check.claim_verifications) if check is not None else []

        # Read before the app adds words of its own below: they are not the model's answer.
        answer_is_empty = not answer.strip()
        semantic_status = "disabled"
        if semantic_evidence.model_path() and no_generator_reason is None and not truncated and not no_documents_used:
            with req.step("semantic_verification") as step:
                try:
                    verdict = await asyncio.to_thread(semantic_evidence.verify_claims, claims, chunks)
                    semantic_status = "passed" if verdict["passed"] else "insufficient"
                except semantic_evidence.EvidenceRuntimeUnavailable as exc:
                    verdict = {"passed": False, "claims": len(claims), "unavailable": True, "error": str(exc)}
                    semantic_status = "needs_extra"
                except Exception:
                    verdict = {"passed": False, "claims": len(claims), "unavailable": True}
                    semantic_status = "unavailable"
                step.details = verdict
            if not verdict["passed"]:
                passed = False
                if query_mode == QueryMode.GROUNDED:
                    answer = (f"I couldn't verify this answer because {verdict['error']}"
                              if semantic_status == "needs_extra" else
                              "I couldn't verify this answer because the local evidence model is unavailable."
                              if semantic_status == "unavailable" else
                              "I couldn't verify every claim against the cited passages. Review the sources or narrow the question.")

        declined = check is not None and check.declined
        # "The documents do not say" is more than a search by shared words can know.
        not_found_by_keywords = declined and req.keywords_only
        if not_found_by_keywords:
            answer = KEYWORDS_ONLY_MESSAGE
        if truncated:
            notice = f"\n\n{_TRUNCATED_ANSWER_NOTICE}" if answer.strip() else _TRUNCATED_ANSWER_NOTICE
            answer = f"{answer}{notice}" if answer.strip() else notice
            if on_token is not None:
                on_token(notice)
        confidence = build_confidence_block(
            claims,
            declined=declined,
            keywords_only=req.keywords_only,
            check_failed=check is None or semantic_status in ("unavailable", "needs_extra"),
            truncated=truncated,
            no_documents_used=no_documents_used,
            no_generator_reason=no_generator_reason,
            hallucination_pass=passed,
            statements_skipped=check.statements_skipped if check is not None else 0,
        )
        # Score the answer that will be returned.
        quality: dict[str, Any] = {}
        if not generation_failed:
            ragas = self._ragas_evaluator.evaluate(query, answer, chunks)
            decision_log.log_answer_quality(
                query=query, answer_length=len(answer), chunks_used=len(chunks), support=confidence["support"],
                faithfulness=ragas.faithfulness, answer_relevance=ragas.answer_relevance,
                context_precision=ragas.context_precision, context_recall=ragas.context_recall,
                overall_score=ragas.overall_score,
            )
            decision_log.update_outcome(query=query, outcome_quality=ragas.overall_score, request_id=trace_id)
            quality = {
                "faithfulness": ragas.faithfulness, "coherence": ragas.overall_score, "ragas": ragas.to_dict(),
            }

        # Source screening summary. The notice names no document content.
        report = current_screening_report() or ScreeningReport()
        # Before the answer, memory, trace and cache are redacted below.
        self._register_screened_sources(redactor, report)
        req.record(self._source_screening_step(report))
        if report.anything_withheld:
            notice = f"\n\n{report.notice()}"
            answer = f"{answer}{notice}"
            if on_token is not None:
                on_token(notice)

        for citation, chunk in zip(citations, chunks, strict=True):
            citation.update(
                trust_level=chunk.trust_level, source_document_ids=list(chunk_source_document_ids(chunk)),
                chunk_id=chunk.chunk_id or chunk.id, start_char=chunk.start_char, end_char=chunk.end_char,
            )
        metrics = {
            **retrieval,
            "chunks": len(chunks),
            "context_chunks": len(chunks),
            "coverage": coverage,
            "coverage_ratio": coverage,
            "coverage_target": plan.coverage_target,
            "tokens": sum(len(chunk.snippet) for chunk in chunks) // CHARS_PER_TOKEN,
            "query_type": str(query_type),
            "follow_up": req.is_follow_up,
            "semantic_verification": semantic_status,
            "rerank_enabled": cache.use_rerank,
            "support": confidence["support"],
            "answer_confidence": confidence["overall"],
            "firewall_pass_rate": round(check.pass_rate, 3) if check is not None and check.total_claims else None,
            **({"truncated": True} if truncated else {}),
            **quality,
        }
        if comparison_ids:
            returned = {doc_id for citation in citations for doc_id in citation["source_document_ids"]}
            metrics["comparison_documents"] = len(comparison_ids)
            metrics["comparison_sources"] = len(returned.intersection(comparison_ids))
        result = self._finish(
            req, answer,
            metrics=metrics,
            remember=None if (generation_failed or answer_is_empty) else {
                "chunks_used": [chunk.id for chunk in chunks],
                "sources_count": len(citations),
                "query_type": str(query_type),
            },
            chunks=[self._public_chunk(chunk) for chunk in chunks],
            sources=citations,
            conflicts=[conflict.to_dict() for conflict in conflicts.structured_conflicts],
            claim_verifications=claims,
            confidence=confidence,
            answered=not (no_generator_reason or answer_is_empty),
            **({} if generation_failed else self._grounding(req, found=not not_found_by_keywords)),
        )
        result = redactor.result(self._attach_screening(result, report))
        result["trace_bundle_available"] = self._publish_trace_bundle(result, req, cache, confidence, citation_check)
        self._save_answer(req, cache, result, unusable=(
            "generation_failed" if generation_failed
            else "truncated" if truncated
            else "verification_unavailable" if check is None and not no_documents_used
            else "empty_answer" if answer_is_empty
            else "verification_unavailable" if semantic_status in ("unavailable", "needs_extra")
            else KEYWORDS_ONLY if not_found_by_keywords else None
        ))
        return result

    def _stop_if_cancelled(self, req: AnswerRequest) -> None:
        if req.trace_id in self._cancelled_traces:
            raise asyncio.CancelledError(f"Trace {req.trace_id} cancelled by user")

    def _saved_answer_key(self, req: AnswerRequest, query_mode: QueryMode, cache_scope: str | None) -> _SavedAnswerKey:
        """Everything a saved answer depends on, read once before the search."""
        cfg = getattr(self._config, "retrieval", None)
        engine_cfg = getattr(self._retrieval, "_config", None)
        use_rerank = bool(getattr(cfg, "use_reranking", True) or getattr(engine_cfg, "use_reranking", False))
        use_colbert = bool(getattr(cfg, "use_colbert", False) or getattr(engine_cfg, "use_colbert", False))
        corpus_version, engine_flags = self._corpus_state()
        mode = RetrievalMode(engine_flags)
        if isinstance(self._retrieval, HybridRetrievalEngine):
            mode = mode | RetrievalMode.RERANK if use_rerank else mode & ~RetrievalMode.RERANK
            mode = mode | RetrievalMode.COLBERT if use_colbert else mode & ~RetrievalMode.COLBERT
        # Grounded and open-domain answers never share an entry.
        scope = self._query_cache_scope(
            document_ids=req.document_ids, history=req.history, conversation_id=req.conversation_id,
            cache_scope=cache_scope, query_mode=query_mode, memory_context=req.memory_context,
        )
        config_hash = self._cache_config_hash(req.document_ids, scope)
        provider = self._config.provider if self._config else None
        return _SavedAnswerKey(
            corpus_version=corpus_version,
            engine_flags=engine_flags,
            retrieval_mode=int(mode),
            preset_id=self._resolve_active_preset_id(),
            model_ids={
                role: getattr(provider, f"{role}_model", "") or "" for role in ("planner", "gatherer", "generator")
            } if provider else {},
            # Disk keys need the same configuration identity as memory keys,
            # including across process restarts.
            scope_key=f"{scope}:{config_hash}",
            config_hash=config_hash,
            use_rerank=use_rerank,
            use_colbert=use_colbert,
        )

    def _corpus_state(self) -> tuple[str, int]:
        version = getattr(self._retrieval, "get_corpus_version", str)()
        flags = getattr(self._retrieval, "get_retrieval_mode_flags", lambda: RetrievalMode.STANDARD)()
        return version, int(flags)

    def _saved_answer(self, req: AnswerRequest, key: _SavedAnswerKey) -> dict | None:
        with req.step("cache", "Checking for a saved answer") as step:
            store = get_disk_query_cache()
            saved = store.get(query=req.query, **key.lookup())
            event = store.get_last_event()
            if saved is not None and self._corpus_state()[0] != key.corpus_version:
                saved = None
            step.details = {
                "query_cache": "enabled",
                "disk_backed": True,
                "cache_event": event.to_dict() if event else None,
                "corpus_version": key.corpus_version,
                "retrieval_mode": key.retrieval_mode,
                "preset_id": key.preset_id,
                "cache_hit": saved is not None,
            }
        if saved is not None:
            saved["steps"] = [pipeline_step_to_public_dict(step) for step in req.steps]
            saved["from_cache"] = True
        return saved

    def _save_answer(self, req: AnswerRequest, key: _SavedAnswerKey, result: dict, *, unusable: str | None) -> None:
        """Keep the answer for the same question, unless what it was made from has changed since."""
        skipped = unusable
        if self._corpus_state() != (key.corpus_version, key.engine_flags):
            # Made from an earlier index: not stored under the newer version.
            skipped = "corpus_changed"
        elif self._screening_changed_during_request():
            # Trust, policy and detector changes do not change the corpus version.
            skipped = "screening_changed"
        if skipped:
            result["metrics"]["cache_write_skipped"] = skipped
            return
        steps = [step for step in result["steps"] if step["name"] != "cache"]
        get_disk_query_cache().set(query=req.query, result={**result, "steps": steps}, **key.lookup())

    async def _plan(self, req: AnswerRequest) -> Any:
        with req.step("planning", "Working out what to search for") as step:
            corpus_size = len(getattr(self._retrieval, "_chunks", None) or [])

            def call(plan: Callable[..., Any]) -> Any:
                return plan(req.query, corpus_size=corpus_size) if _accepts_kwarg(plan, "corpus_size") else plan(req.query)

            if hasattr(self._planner, "plan_async"):
                plan = await call(self._planner.plan_async)
            else:
                plan = call(self._planner.plan)
            # The search may read the earlier question, on this machine only.
            # The planner, the checks and the trace keep to the current one.
            embedding_model = getattr(self._config.retrieval, "embedding_model", "")
            if (req.history and not self._screening_changed_during_request()
                    and not EmbeddingModelPreset.get_info(embedding_model).get("requires_api")):
                req.search_query = follow_up_query(req.query, req.history)
            step.details = {
                "num_steps": len(plan.steps),
                "queries": [plan_step.query for plan_step in plan.steps],
                "query_type": str(getattr(plan, "query_type", "factual")),
                "follow_up": req.is_follow_up,
                "evidence_budget_tokens": plan.target_tokens,
                "coverage_target": plan.coverage_target,
                "planner_mode": getattr(self._planner, "_last_planner_mode", "simple"),
                "planner_discarded": getattr(plan, "planner_discarded", 0),
            }
            # Words cut out of the question: only their count when redacting.
            req.redactor.words(step.details, "expanded_terms", getattr(plan, "expanded_terms", []))
        return plan

    async def _prepare_overviews(self, req: AnswerRequest) -> None:
        """Build the document overviews and the graph if their settings are on and they are missing."""

        def on_progress(stage: str, done: int, total: int, detail: str | None = None) -> None:
            req.progress(stage, detail, items_done=done, items_total=total)

        cfg = self._config.retrieval
        if cfg.raptor and not self._hierarchy_ready:
            await self._ensure_hierarchy_context(force=False, on_progress=on_progress)
        if not cfg.graph:
            return
        details: dict[str, Any] = {"already_ready": self._graph_ready, "chunks_available": len(self._chunk_records)}
        if self._graph_ready and self._graph_scope_matches(req.document_ids):
            req.note("graph_build", details, "skipped")
        elif self._provider is None or not self._chunk_records:
            details["reason"] = "no_provider" if self._provider is None else "no_chunks"
            req.note("graph_build", details, "skipped")
        else:
            with req.step("graph_build") as step:
                await self._ensure_graph_context(force=False, document_ids=req.document_ids, on_progress=on_progress)
                step.details = {
                    **details,
                    "graph_ready": self._graph_ready,
                    "entity_count": len(self._graph_rag.entities) if self._graph_rag else 0,
                }
                step.status = "completed" if self._graph_ready else "failed"

    def _forget_earlier_question_if_screening_moved(self, req: AnswerRequest) -> None:
        if req.is_follow_up and self._screening_changed_during_request():
            req.search_query = req.query

    async def _search(
        self, req: AnswerRequest, plan: Any, comparison_ids: list[str], routing: dict[str, Any]
    ) -> tuple[list[EvidenceChunk], dict[str, Any]]:
        """Search once per planned query, and once per compared document that nothing was found for."""
        cfg = self._config.retrieval
        total = len(plan.steps)
        with req.step("gatherer", "Searching your documents") as step:
            self._forget_earlier_question_if_screening_moved(req)
            queries = [plan_step.query for plan_step in plan.steps]
            hyde: dict[str, Any] = {"enabled": cfg.use_hyde}
            if req.is_follow_up:
                queries[0] = req.search_query
            elif cfg.use_hyde:
                queries[0] = await self._hyde_query(req, plan, queries[0], hyde)

            async def search(index: int, plan_step: PlanStep) -> tuple[Any, float]:
                started = time.perf_counter()
                label = req.redactor.clip(plan_step.query, 50, "...")
                req.progress("gatherer", f'Search {index + 1} of {total}: "{label}"', items_done=index, items_total=total)
                evidence = await self._gatherer.gather(
                    queries[index],
                    top_k=plan_step.dense_k,
                    document_ids=req.document_ids,
                    routing_params=routing,
                    on_progress=lambda message, value: req.progress("gatherer", f"{label}: {message}", value),
                )
                return evidence, round((time.perf_counter() - started) * 1000, 2)

            tasks = [asyncio.create_task(search(index, plan_step)) for index, plan_step in enumerate(plan.steps)]
            try:
                results = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                raise

            chunks: list[EvidenceChunk] = []
            sub_queries = []
            aborted = False
            for plan_step, (evidence, duration_ms) in zip(plan.steps, results, strict=True):
                chunks.extend(evidence.chunks)
                step_aborted = (
                    evidence.cache_info.get("index_changed") == "retrieval_aborted"
                    or evidence.cache_info.get("source_changed") == "retrieval_aborted"
                )
                aborted = aborted or step_aborted
                sub_queries.append({
                    "query": plan_step.query,
                    "top_k": plan_step.dense_k,
                    "chunks_found": len(evidence.chunks),
                    "duration_ms": duration_ms,
                    "embedding_cache": evidence.cache_info.get("embedding_cache"),
                    "literal_hits": evidence.cache_info.get("literal_hits", 0),
                    **({"search_aborted": True} if step_aborted else {}),
                })
            represented = {chunk.doc_id for chunk in chunks if chunk.snippet.strip()}
            absent = [doc_id for doc_id in comparison_ids if doc_id not in represented]
            for doc_id in absent:
                # Keep the original question and run normal source screening.
                # Each result retains its rank within this document.
                extra = await self._gatherer.gather(req.query, top_k=2, document_ids=[doc_id], routing_params=routing)
                aborted = aborted or (
                    extra.cache_info.get("index_changed") == "retrieval_aborted"
                    or extra.cache_info.get("source_changed") == "retrieval_aborted"
                )
                chunks.extend(chunk for chunk in extra.chunks if chunk.doc_id == doc_id)
            req.search_aborted = aborted
            embedding_cache = [sub_query["embedding_cache"] for sub_query in sub_queries]
            # What these searches did, not what is configured: "skipped" means no embeddings were compared.
            req.keywords_only = bool(embedding_cache) and set(embedding_cache) == {"skipped"}

            overviews: list[EvidenceChunk] = []
            # "What is this about?" shares no word with a document. If the model can't answer from the overviews
            # either, the reply says that search runs without its model.
            if cfg.raptor and (chunks or req.keywords_only) and not aborted:
                try:
                    overviews = await self._retrieve_with_raptor(req.query, req.document_ids, chunks)
                except Exception as exc:
                    logger.warning("Document overviews could not be read: %s", req.redactor.error(exc))
            graph_chunks: list[EvidenceChunk] = []
            if cfg.graph:
                with req.step("graph_retrieval") as graph_step:
                    try:
                        if self._graph_rag is not None:
                            graph_chunks = await self._retrieve_with_graph(req.query, req.document_ids)
                    except Exception as exc:
                        logger.warning("The knowledge graph could not be read: %s", req.redactor.error(exc))
                    graph_step.details = {"graph_ready": bool(self._graph_rag), "chunks_added": len(graph_chunks)}
                    graph_step.status = "completed" if graph_chunks else "skipped"
            chunks = [*chunks, *overviews, *graph_chunks]
            req.redactor.register_chunks(chunks)
            step.details = {
                "sub_queries": sub_queries,
                "searches": total + len(absent),
                "comparison_searches": len(absent),
                "raptor_total": len(overviews),
                "graph_total": len(graph_chunks),
                "hyde": hyde,
            }
        return chunks, {
            "searches": total + len(absent),
            "embedding_cache_hits": embedding_cache.count("hit"),
            "embedding_cache_misses": embedding_cache.count("miss"),
            "retrieval_mode": (
                "combined" if overviews and graph_chunks else "graph" if graph_chunks
                else "raptor" if overviews else "standard"
            ),
        }

    async def _hyde_query(self, req: AnswerRequest, plan: Any, query: str, details: dict[str, Any]) -> str:
        """Search with a made-up answer added to the question (opt-in, one model call)."""
        query_type = getattr(plan, "query_type", "factual")
        allowed, reason = self._should_use_hyde(req.query, query_type)
        if not allowed:
            details["gated_off_reason"] = reason
        elif self._provider is not None:
            try:
                result = await self._hyde_generator.generate(req.query, self._provider, query_type=str(query_type))
                if result.hypotheticals:
                    details["hypothetical_preview"] = req.redactor.clip(result.hypotheticals[0], 200)
                    return result.embedding_text
            except Exception as exc:
                details["error"] = str(exc)
        return query

    async def _read_results(
        self, req: AnswerRequest, plan: Any, found: list[EvidenceChunk], routing: dict[str, Any], stats: dict[str, Any]
    ) -> tuple[list[EvidenceChunk], dict[str, Any]]:
        """Screen and order what the search found, and add what those passages point to.

        Returns the passages, best first with verified sources ahead, and the
        numbers the response reports about them.
        """
        cfg = self._config.retrieval
        store, screener, redactor = self._document_store, self._source_screener, req.redactor
        stats = {
            **stats, "second_step": None, "references_opened": 0, "table_spans": 0,
            "precision_stats": {}, "colbert_enabled": False, "retrieval_backend": "float32",
        }
        with req.step("retrieval") as step:
            # Source screening guard: whatever path produced a chunk, a
            # withheld document's text stops here. Verified sources go first.
            chunks = order_by_trust(screener.screen_chunks(aggregate_evidence(found)))
            report = current_screening_report()
            if not chunks and report is not None and report.anything_withheld:
                return [], stats

            self._forget_earlier_question_if_screening_moved(req)
            references = await asyncio.to_thread(
                follow_references, req.search_query, chunks, store, req.document_ids,
                screener, lambda: req.trace_id in self._cancelled_traces,
            )
            if references:
                redactor.register_chunks(references)
                chunks = order_by_trust([*chunks[:1], *references, *chunks[1:]])
            stats["references_opened"] = len(references)

            coverage, missing = question_coverage(req.query, chunks)
            redactor.words(step.details, "missing_aspects", missing[:5])
            stats["second_step"], added = self._second_step(req, plan, chunks, coverage, missing)
            chunks = order_by_trust([*chunks, *added])

            rows = table_evidence(req.search_query, chunks, store, screener, req.document_ids)
            if rows:
                redactor.register_chunks(rows)
                chunks = order_by_trust([*rows, *chunks])
            stats["table_spans"] = len(rows)

            merged = 0
            if cfg.merge_adjacent_chunks:
                try:
                    chunks, merged = merge_adjacent_evidence_chunks(
                        chunks, store, max_merged_chars=cfg.max_merged_chars, max_gap_chars=cfg.max_merge_gap_chars,
                    )
                except Exception as exc:
                    logger.warning("Neighbouring passages were not joined: %s", redactor.error(exc))

            chunks = order_by_trust(screener.screen_chunks(chunks))
            guard = cfg.corpus_poisoning_guard
            chunks, cohort = apply_cohort_guard(
                chunks, policy=guard,
                embeddings=self._cohort_embeddings_for_chunks(chunks) if chunks and guard != "off" else None,
            )
            if cohort is not None and report is not None:
                report.cohort_security = cohort.to_dict()
            redactor.register_chunks(chunks)

            for name in ("model_status", "get_model_status"):
                step.details.update(getattr(self._retrieval, name, dict)())
            bq_debug = getattr(self._retrieval, "get_last_bq_debug", dict)()
            if bq_debug:
                step.details["bq_debug"] = bq_debug
                stats["retrieval_backend"] = bq_debug.get("mode", "binary")
            if isinstance(self._retrieval, HybridRetrievalEngine):
                stats["precision_stats"] = self._retrieval.precision_stats()
                stats["colbert_enabled"] = bool(routing["use_colbert"])
            step.details.update(
                stats,
                total_chunks=len(chunks),
                unique_sources=len({chunk.title for chunk in chunks}),
                span_bridge_added=len(added),
                adjacent_chunks_merged=merged,
                reranked=bool(routing.get("use_reranking")),
            )
            if req.document_ids:
                # Kept with every answer, so a long list is only counted.
                step.details["document_filter_count"] = len(req.document_ids)
                if len(req.document_ids) <= 20:
                    step.details["document_filter"] = req.document_ids
        return chunks, stats

    def _second_step(
        self, req: AnswerRequest, plan: Any, chunks: list[EvidenceChunk], coverage: float, missing: list[str]
    ) -> tuple[str | None, list[EvidenceChunk]]:
        """When the search came back weak, look for the missing words in the documents' own text.

        Weak means that a name, number or quoted phrase of the question is in
        none of the passages, or that they contain too few of its words. No
        model is asked. Returns why it ran, or None, and the passages it added.
        """
        if not self._config.retrieval.enable_local_span_bridge or self._document_store is None:
            return None, []
        if _has_missing_identifiers(req.query, chunks):
            why = "exact_words_missing"
        elif coverage < plan.coverage_target:
            why = "low_coverage"
        else:
            return None, []

        def is_withheld(doc_id: str) -> bool:
            with outside_request_report():
                return self._source_screener.is_withheld(doc_id)

        with req.step("second_step") as step:
            try:
                spans = find_bridge_spans(
                    req.query, chunks, self._document_store,
                    allowed_doc_ids=set(req.document_ids) if req.document_ids else None,
                    is_withheld=is_withheld,
                    is_cancelled=lambda: req.trace_id in self._cancelled_traces,
                    missing_aspects=missing,
                )
            except Exception as exc:
                logger.warning("The second look failed: %s", req.redactor.error(exc))
                spans = []
            known = {chunk.id for chunk in chunks}
            added = [span for span in self._source_screener.screen_chunks(list(spans)) if span.id not in known]
            req.redactor.register_chunks(added)
            step.details = {"why": why, "coverage": round(coverage, 3), "added": len(added)}
        return why, added

    def _choose_evidence(
        self, req: AnswerRequest, chunks: list[EvidenceChunk]
    ) -> tuple[list[EvidenceChunk], list[dict], list[dict]]:
        """Pick the passages the model reads. Returns them with their numbered bodies and citations."""
        cfg = self._config.retrieval
        with req.step("evidence") as step:
            # Last guard before any model sees document text, then verified first.
            chunks = order_by_trust(self._source_screener.screen_chunks(chunks))
            if req.redactor.active:
                # Redact every passage body and title before packing, prompting and
                # post-answer verification so the model and the check read the same text.
                chunks = [
                    dataclasses.replace(
                        chunk,
                        title=req.redactor.text(chunk.title),
                        snippet=req.redactor.text(chunk.snippet),
                        novelty_text=(
                            req.redactor.text(chunk.novelty_text)
                            if chunk.novelty_text is not None
                            else None
                        ),
                    )
                    for chunk in chunks
                ]
            room = self._room_for_evidence(req)
            budget = max(1, min(cfg.target_tokens, room // CHARS_PER_TOKEN))
            while True:
                repeated: list[EvidenceChunk] = []
                if cfg.compression and chunks:
                    compressed = self._compressor.compress(
                        chunks, query=req.query, max_tokens=budget, strategy="extractive", redact=req.redactor.text,
                    )
                    passages, citations = compressed.passages, compressed.citations
                    by_id = {chunk.id: chunk for chunk in chunks}
                    shown = [by_id[passage["chunk_id"]] for passage in passages]
                    shown_ids = {chunk.id for chunk in shown}
                    left_out = [chunk for chunk in chunks if chunk.id not in shown_ids]
                else:
                    shown, repeated, left_out = pack_evidence(chunks, budget)
                    passages, citations = self._compressor.format_passages(shown, redact=req.redactor.text)
                # The label line of each passage takes room too. The best passage always stays.
                framed = render_evidence_block(
                    passages, new_boundary(), datamark_unverified=cfg.datamark_unverified_evidence)
                size = len(framed.encode())
                if size <= room or len(passages) <= 1 or budget == 1:
                    break
                budget = max(1, min(budget - max(1, budget // 20), budget * room // size))
            step.details = {
                "budget_tokens": budget,
                "estimated_tokens": sum(len(passage["body"]) for passage in passages) // CHARS_PER_TOKEN,
                "passages": len(passages),
                "compressed": bool(cfg.compression),
                "repeats_dropped": len(repeated),
                "left_out": [{"id": chunk.id, "title": chunk.title} for chunk in left_out],
            }
        return shown, passages, citations

    def _prompt_bytes(self) -> int:
        """The most the whole prompt may take."""
        return max(0, int(self._config.retrieval.max_context_tokens)) * CHARS_PER_TOKEN

    @staticmethod
    def _earlier_turns(req: AnswerRequest) -> list[dict[str, str]]:
        return [
            {"role": turn["role"], "content": turn["content"]}
            for turn in req.history or []
            if turn.get("role") in ("user", "assistant") and turn.get("content")
        ]

    def _room_for_evidence(self, req: AnswerRequest) -> int:
        """Bytes left for the passages after the rules, the question and up to a quarter of earlier turns."""
        whole = self._prompt_bytes()
        rules = system_prompt(
            new_boundary(), datamark_unverified=self._config.retrieval.datamark_unverified_evidence,
            sources_disagree=True,
        )
        earlier = sum(len(turn["content"].encode()) for turn in self._earlier_turns(req))
        earlier += len(req.memory_context.encode())
        return max(0, whole - len(rules.encode()) - len(user_prompt(req.query, "").encode()) - min(whole // 4, earlier))

    def _fit_earlier_turns(
        self,
        req: AnswerRequest,
        required_bytes: int,
    ) -> tuple[str | None, list[dict[str, str]], int]:
        """Keep the newest whole history turns and memory within a quarter of the context budget."""
        budget_bytes = self._prompt_bytes()
        remaining = max(0, budget_bytes - required_bytes)
        history_room = min(budget_bytes // 4, remaining)

        eligible = self._earlier_turns(req)
        kept_reversed: list[dict[str, str]] = []
        used = 0
        for turn in reversed(eligible):
            size = len(turn["content"].encode())
            if used + size > history_room:
                break
            kept_reversed.append(turn)
            used += size
        kept_turns = list(reversed(kept_reversed))
        omitted = len(eligible) - len(kept_turns)

        memory_text: str | None = None
        if req.memory_context:
            mem_size = len(req.memory_context.encode())
            if used + mem_size <= history_room:
                memory_text = req.memory_context
        return memory_text, kept_turns, omitted

    async def _answer_from_evidence(
        self,
        req: AnswerRequest,
        passages: list[dict],
        sources_disagree: bool,
        *,
        open_domain: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """The one model call that writes the answer."""
        # One random boundary per request delimits the retrieved passages.
        boundary = new_boundary()
        datamark = self._config.retrieval.datamark_unverified_evidence
        evidence = render_evidence_block(passages, boundary, datamark_unverified=datamark)
        if self._provider is None:
            # The framed block is model input. A person gets the passages
            # without the boundary and label lines.
            text = plain_evidence_text(evidence, boundary, datamark_unverified=datamark)
            answer = f"(No provider configured.) Context summary:\n{text}" if evidence else "No documents ingested yet."
            details = {"provider": "none", "fallback": True, "status": "skipped"}
            with req.step("generation") as step:
                step.details = details
                req.redactor.register(answer)
            return answer, details

        if open_domain and not passages:
            sys_text = DIRECT_PROMPT
            usr_text = req.query
            mode = "open_domain"
        else:
            sys_text = system_prompt(boundary, datamark_unverified=datamark, sources_disagree=sources_disagree)
            usr_text = user_prompt(req.query, evidence)
            mode = "standard"
        messages = [{"role": "system", "content": sys_text}]
        # History and memory were accepted under the screening the request
        # started with. If it moved since, neither is sent, and the response
        # and the trace say so.
        screening_moved = self._screening_changed_during_request()
        report = current_screening_report()
        if req.history and report is not None and screening_moved:
            report.history_left_out = True
            report.history_turns_withheld += sum(turn.get("role") == "assistant" for turn in req.history)
        turns_omitted = 0
        if not screening_moved:
            required_bytes = len(sys_text.encode()) + len(usr_text.encode())
            memory_text, kept_turns, turns_omitted = self._fit_earlier_turns(req, required_bytes)
            if memory_text:
                messages.append({"role": "system", "content": memory_text})
            messages.extend(kept_turns)
            if report is not None:
                report.history_sent = bool(kept_turns)
                report.history_too_long = turns_omitted > 0 and not kept_turns
        messages.append({"role": "user", "content": usr_text})
        return await self._write(
            req,
            messages,
            {"num_citations": len(passages), "mode": mode, "history_turns_omitted": turns_omitted},
        )

    async def _write(
        self, req: AnswerRequest, messages: list[dict[str, str]], details: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Ask the model, passing its words on as they arrive."""
        provider = self._provider
        with req.step("generation") as step:
            step.details = details
            details.update(provider="configured", prompt_chars=sum(len(message["content"]) for message in messages))
            try:
                if req.on_token is None:
                    answer = await provider.chat(messages)
                else:
                    pieces: list[str] = []
                    details["streaming"] = True
                    try:
                        async for piece in provider.chat_stream(messages):
                            pieces.append(piece)
                            req.on_token(piece)
                    except NotImplementedError:
                        pieces = [await provider.chat(messages)]
                        req.on_token(pieces[0])
                        details["streaming"] = False
                    answer = "".join(pieces)
                details["status"] = "success"
                if getattr(provider, "last_finish_reason", None) == "length":
                    details["truncated"] = True
                    details["finish_reason"] = "length"
            except ProviderError:
                answer = PUBLIC_PROVIDER_ERROR_MESSAGE
                details["status"] = "error"
                details["error"] = PUBLIC_PROVIDER_ERROR_MESSAGE
            # A failed generation's held-back tail is dropped, not flushed.
            req.redactor.end_token_stream(discard=details["status"] == "error")
            req.redactor.register(answer)
        return answer, details

    def _check_answer(
        self, req: AnswerRequest, answer: str, chunks: list[EvidenceChunk]
    ) -> tuple[FirewallResult | None, bool | None]:
        """Compare each statement with the passages it cites. A check that crashes gives no result, not a pass."""
        try:
            with req.step("verification") as step:
                step.details = {"pass_rate": None}
                result = self._hallucination_firewall.verify(answer=answer, chunks=chunks, query=req.query)
                # An answer without a statement, such as a refusal, neither passes nor fails.
                passed = result.details["meets_threshold"] if result.total_claims else None
                step.details = {
                    "verified_claims": result.verified_claims,
                    "total_claims": result.total_claims,
                    "statements_skipped": result.statements_skipped,
                    "pass_rate": round(result.pass_rate, 3) if result.total_claims else None,
                    "flagged_claims_count": len(result.flagged_claims),
                    "meets_threshold": passed,
                    "declined": result.declined,
                }
        except Exception as exc:
            logger.warning("The answer could not be checked: %s", req.redactor.error(exc))
            return None, None
        return result, passed

    @staticmethod
    def _public_chunk(chunk: EvidenceChunk) -> dict[str, Any]:
        return {
            "id": chunk.id,
            "title": chunk.title,
            "score": chunk.score,
            "snippet": chunk.snippet,
            "trust_level": chunk.trust_level,
            "source_document_ids": list(chunk_source_document_ids(chunk)),
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "chunk_id": chunk.chunk_id or chunk.id,
        }

    def _finish(
        self, req: AnswerRequest, answer: str, *, metrics: dict[str, Any],
        remember: dict[str, Any] | None = None, **fields: Any,
    ) -> dict:
        """Redact, remember and record the answer, and build the response. Every new answer ends here.

        ``remember`` is what conversation memory notes about the exchange; None
        keeps it out of memory.
        """
        redactor = req.redactor
        # Redact before anything is stored (memory, trace, cache).
        answer = redactor.text(answer)
        question = redactor.text(req.query)
        fields = redactor.payload(fields)
        memory = None
        if (remember is not None and answer.strip() and req.conversation_id and self._memory is not None
                and not self._screening_changed_during_request()):
            memory = self._memory.record_exchange(
                conversation_id=req.conversation_id,
                screening_revision=self._request_screening_revision(),
                user_query=question,
                answer=answer,
                metadata=remember,
            )
            if self._screening_changed_during_request():
                # Screening changed between the check and the write: the change
                # cleared memory first, so clear what this request just added.
                self._forget_after_screening_change()
                memory = None
        metrics = {
            "chunks": 0,
            "coverage": 0.0,
            "tokens": 0,
            "cache_hit": False,
            **metrics,
            "duration_ms": req.duration_ms,
            "pii_redacted": redactor.redacted,
            "deployment_profile": req.runtime_profile.get("deployment_profile", ""),
            "runtime_backends": req.runtime_profile.get("backends", {}),
            "conversation_id": req.conversation_id or "",
            "memory_written": bool(memory and memory.get("memory_written")),
            "memory_score": memory.get("memory_score", 0.0) if memory else 0.0,
        }
        trace = self._record_trace(
            prompt=question, answer=answer, metrics=metrics, steps=req.steps, started_at=req.started_at,
        )
        return {
            "answer": answer,
            "answered": True,  # A search that found nothing says so, and that is an answer.
            "chunks": [],
            "sources": [],
            "conflicts": [],
            "claim_verifications": [],
            **fields,
            "trace_id": trace.id,
            "metrics": dict(metrics),
            "steps": [pipeline_step_to_public_dict(step) for step in req.steps],
        }

    def _publish_trace_bundle(
        self, result: dict, req: AnswerRequest, key: _SavedAnswerKey, confidence: dict[str, Any], citation_check: dict
    ) -> bool:
        """Keep the last answer's trace for export."""
        bundle = create_trace_bundle(
            query=req.redactor.text(req.query),
            answer=result["answer"],
            steps=result["steps"],
            corpus_version=self._corpus_state()[0],
            config_hash=key.config_hash,
            retrieval_mode=key.retrieval_mode,
            evaluator_verdicts={"support": confidence["support"]},
            citation_check=req.redactor.payload(citation_check),
            total_duration_ms=result["metrics"]["duration_ms"],
        )
        # Not published if a delete landed during the request: it may quote the
        # deleted text. Checked again after, for a delete that clears the
        # bundle in between.
        if self._deleted_during_request():
            return False
        self._last_trace_bundle = bundle
        if self._deleted_during_request():
            if self._last_trace_bundle is bundle:
                self._last_trace_bundle = None
            return False
        return True

    async def _generate_direct_answer(self, req: AnswerRequest) -> dict:
        """Answer small talk and arithmetic without a search."""
        failed = self._provider is None
        truncated = False
        if self._provider is None:
            answer = NO_PROVIDER_MESSAGE
            req.note("generation", {"provider": "none", "mode": "direct_no_retrieval", "status": "error"})
        else:
            messages = [{"role": "system", "content": DIRECT_PROMPT}]
            # Memory was read under the screening the request started with.
            if req.memory_context and not self._screening_changed_during_request():
                messages.append({"role": "system", "content": req.memory_context})
            messages.append({"role": "user", "content": req.query})
            answer, details = await self._write(req, messages, {"mode": "direct_no_retrieval"})
            failed = details["status"] == "error"
            truncated = bool(details.get("truncated"))
            if truncated:
                notice = f"\n\n{_TRUNCATED_ANSWER_NOTICE}" if answer.strip() else _TRUNCATED_ANSWER_NOTICE
                answer = f"{answer}{notice}" if answer.strip() else notice
                if req.on_token is not None:
                    req.on_token(notice)
        return self._finish(
            req, answer,
            metrics={"mode": "direct_no_retrieval", **({"truncated": True} if truncated else {})},
            remember=None if (failed or not answer.strip()) else {"chunks_used": [], "sources_count": 0, "query_type": "direct"},
            answered=not failed and bool(answer.strip()),
            **({"confidence": build_confidence_block([], truncated=True)} if truncated else {}),
        )

    def _index_updating_response(self, req: AnswerRequest) -> dict:
        """The search was stopped while the index is being updated: say so, keep nothing."""
        confidence = build_confidence_block(
            [], no_generator_reason="The search index is being updated, so no search ran."
        )
        req.note("retrieval", {"reason": "index_updating", "search_aborted": True}, "skipped")
        if req.on_token is not None:
            req.on_token(INDEX_UPDATING_MESSAGE)
        result = self._finish(
            req,
            INDEX_UPDATING_MESSAGE,
            metrics={
                "mode": "index_updating",
                "support": confidence["support"],
                "answer_confidence": confidence["overall"],
                "cache_write_skipped": "index_updating",
            },
            remember=None,
            confidence=confidence,
            answered=False,
        )
        result["metrics"]["total_duration_ms"] = result["metrics"]["duration_ms"]
        return result

    def _no_evidence_response(self, req: AnswerRequest, plan: Any) -> dict:
        documents = getattr(self._retrieval, "_docs", None)
        base = build_no_evidence_answer(
            query=req.query,
            corpus_doc_count=len(
                documents.list() if hasattr(documents, "list") else getattr(self._retrieval, "_document_store", None) or []
            ),
            corpus_chunk_count=len(getattr(self._retrieval, "_chunks", None) or []),
            search_terms_tried=[plan_step.query for plan_step in plan.steps],
            keywords_only=req.keywords_only,
        )
        reason = KEYWORDS_ONLY if req.keywords_only else "no_supporting_documents"
        req.note("no_evidence", {"mode": "grounded", "reason": reason}, "no_evidence")
        result = self._finish(req, base["answer"], metrics=base["metrics"], grounding=base["grounding"])
        result["metrics"]["total_duration_ms"] = result["metrics"]["duration_ms"]
        return result

    def _build_abstention_response(
        self, req: AnswerRequest, abstention: AbstentionResult, chunks: list[EvidenceChunk]
    ) -> dict:
        """Say that the evidence is too weak to answer from, and show what was found (opt-in setting)."""
        reason = abstention.reason.value if abstention.reason else "unknown"
        req.note("abstention", {"reason": reason, **abstention.details}, "abstained")
        shown = [self._public_chunk(chunk) for chunk in chunks[:5]]
        return self._finish(
            req,
            KEYWORDS_ONLY_MESSAGE if req.keywords_only
            else self._abstention_rules.format_abstention_response(abstention, req.query, include_details=False),
            metrics={
                "chunks": len(chunks),
                "coverage": abstention.details.get("coverage_ratio", 0.0),
                "mode": "abstained",
                "abstention_reason": reason,
            },
            chunks=shown,
            sources=[
                {**{key: value for key, value in chunk.items() if key != "snippet"},
                 "snippet_preview": req.redactor.clip(chunk["snippet"], 200)}
                for chunk in shown
            ],
            confidence=build_confidence_block(
                [], no_generator_reason="The passages found were too weak to answer from, so no answer was written."
            ),
            **self._grounding(req, found=False),
        )

    @staticmethod
    def _grounding(req: AnswerRequest, *, found: bool) -> dict[str, Any]:
        """The response's ``grounding`` when the search only found shared words, and whether that gave an answer."""
        if not req.keywords_only:
            return {}
        return {"grounding": {"grounded": found, "search_mode": KEYWORDS_ONLY}}

    def get_trace_bundle(self) -> TraceBundle | None:
        """Get the last trace bundle for export (E1 requirement).

        Returns:
            TraceBundle if available from last query, None otherwise
        """
        return self._last_trace_bundle

    def forget_trace_bundle(self) -> bool:
        """Drop the last trace bundle, for a document delete. Returns whether there was one."""
        bundle, self._last_trace_bundle = self._last_trace_bundle, None
        return bundle is not None

    def forget_trace_bundle_before(self, cutoff: datetime, dry_run: bool = False) -> bool:
        """Drop the last trace bundle if it was created before ``cutoff``, for retention.

        With ``dry_run`` it only says whether it would.
        """
        bundle = self._last_trace_bundle
        if bundle is None:
            return False
        try:
            created = datetime.fromisoformat(bundle.created_at)
        except ValueError:
            created = None
        if created is not None and created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        # A bundle whose time cannot be read is dropped: its age is unknown.
        if created is None or created < cutoff:
            # Only the bundle that was checked: a query may have published a new one.
            if not dry_run and self._last_trace_bundle is bundle:
                self._last_trace_bundle = None
            return True
        return False

    def export_trace_json(self) -> str | None:
        """Export last trace bundle as JSON string (E1).

        Returns:
            JSON string if trace available, None otherwise
        """
        if self._last_trace_bundle:
            return self._last_trace_bundle.to_json()
        return None

    def trigger_artifact_build(self, force: bool = False) -> dict:
        """Manually trigger background artifact build (G4)."""
        if not self._chunk_records:
            return {"status": "error", "message": "No documents ingested yet"}

        try:
            # Read before the chunks are taken. A delete or a screening change
            # after this point, even before the build task starts, discards
            # the graph build.
            generation = self._artifact_builder.generation
            screening = (self._source_screener.screening_revision(), self._source_screener.policy())
            provider = self._provider or self._providers.get_default_provider()
            corpus_version = ""
            if hasattr(self._retrieval, "get_corpus_version"):
                corpus_version = self._retrieval.get_corpus_version()
            evidence_chunks = []
            # Records from text replaced since the snapshot are left out.
            build_redactor = _RequestRedactor(self.pii_redaction_state().active)
            current_records = self._current_chunk_records()
            if build_redactor.active:
                seen_docs: set[str] = set()
                for doc_id, _ in current_records:
                    if doc_id in seen_docs:
                        continue
                    seen_docs.add(doc_id)
                    stored = self._source_screener.stored_document(doc_id)
                    if stored is not None:
                        build_redactor.register(getattr(stored, "title", None), getattr(stored, "text", None))
            for doc_id, chunk in current_records:
                # Basic reconstruction - title lookup would be better but this is sufficient for v1
                evidence_chunks.append(EvidenceChunk(
                    id=f"{doc_id}-{chunk.index}",
                    title=build_redactor.text(f"Document {doc_id}"),
                    snippet=build_redactor.text(chunk.text),
                    score=1.0,
                    doc_id=doc_id,
                ))

            asyncio.create_task(self._artifact_builder.build_all_async(
                evidence_chunks,
                provider,
                corpus_version=corpus_version or "manual_trigger",
                force_rebuild=force,
                generation=generation,
                screening=screening,
            ))

            return {
                "status": "triggered",
                "message": "Background build started",
                "chunk_count": len(evidence_chunks)
            }
        except Exception as e:
            return {"status": "error", "message": f"Failed to trigger artifact build: {e}"}

    def get_artifact_build_status(self) -> dict:
        """Get current status of background artifact builds (G4).

        Returns:
            Dict with graph_rag and raptor build status
        """
        progress = self._artifact_builder.progress
        payload = progress.to_dict()
        payload.update({
            "graph_rag_status": progress.graph_rag.status.value,
            "raptor_status": progress.raptor.status.value,
            "graph_build_progress": progress.graph_rag.progress,
            "raptor_build_progress": progress.raptor.progress,
            "graph_version": progress.graph_rag.corpus_version,
            "raptor_version": progress.raptor.corpus_version,
        })
        if hasattr(self._retrieval, "get_corpus_version"):
            payload["corpus_version"] = self._retrieval.get_corpus_version()
        return payload

    def _graph_documents_are_current(self, graph: Any) -> bool:
        """True only when every document the graph was written from is stored with the same text.

        Missing provenance means False: an entity with no mention, a mention or
        relationship chunk not in the graph's chunk table, or a community
        naming an entity the graph does not hold.
        """
        entities = getattr(graph, "entities", {}) or {}
        relationships = getattr(graph, "relationships", []) or []
        communities = getattr(graph, "communities", []) or []
        if not (entities or relationships or communities):
            return True
        chunk_documents = getattr(graph, "chunk_documents", {}) or {}
        if not chunk_documents:
            return False
        chunk_ids: list[str] = []
        for entity in entities.values():
            mentions = getattr(entity, "mentions", []) or []
            if not mentions:
                return False
            chunk_ids.extend(mentions)
        for relationship in relationships:
            ids = getattr(relationship, "chunk_ids", []) or []
            if not ids:
                return False
            chunk_ids.extend(ids)
        for community in communities:
            if any(name not in entities for name in getattr(community, "entities", []) or []):
                return False
        if not chunk_ids:
            return False
        document_ids: set[str] = set()
        for chunk_id in chunk_ids:
            doc_id = chunk_documents.get(chunk_id)
            if not doc_id:
                return False
            document_ids.add(str(doc_id))
        return all(self._artifact_is_current(doc_id) for doc_id in document_ids)

    def get_graph_data(self) -> dict[str, Any]:
        """Get detailed GraphRAG data for visualization.

        Served only when every document behind the graph is still stored with
        the text it was built from; otherwise the empty shape with ``stale``.
        """
        empty: dict[str, Any] = {"entities": [], "relationships": [], "communities": []}
        graph = self._graph_rag
        from_builder = graph is None
        if from_builder:
            # The builder's graph is checked the same way and not adopted:
            # a read does not change what queries use.
            graph = self._artifact_builder.get_graph()
        if not graph:
            return empty
        if not self._graph_documents_are_current(graph):
            if not from_builder:
                with self._derived_lock:
                    if self._graph_rag is graph:
                        self._graph_rag = None
                        self._graph_ready = False
                        self._graph_scope_document_ids = None
            return {**empty, "stale": True}

        return {
            "entities": [
                {"name": e.name, "type": e.type.value if hasattr(e.type, 'value') else str(e.type), "description": e.description}
                for e in graph.entities.values()
            ],
            "relationships": [
                {"source": r.source, "target": r.target, "description": r.description}
                for r in graph.relationships
            ],
            "communities": [
                {"id": c.id, "entities": c.entities, "summary": c.summary}
                for c in graph.communities
            ]
        }

    def get_raptor_data(self) -> dict[str, Any]:
        """Get RAPTOR tree data for visualization.

        Only trees whose document is still stored with the text they were
        built from are returned.
        """
        # The builder's trees are a fallback for this read only, not adopted.
        trees = self._document_trees or self._artifact_builder.get_trees()
        trees = {doc_id: tree for doc_id, tree in trees.items() if self._artifact_is_current(doc_id)}

        if not trees:
            return {"trees": {}}

        result = {}
        for doc_id, tree in trees.items():
            nodes_data = []
            for node_id, node in tree.nodes.items():
                nodes_data.append({
                    "id": node_id,
                    "title": node.title,
                    "summary": node.summary,
                    "level": node.level,
                    "children": node.children,
                    "parent": node.parent_id
                })
            result[doc_id] = {
                "doc_id": doc_id,
                "root_id": tree.root_id,
                "nodes": nodes_data
            }
        return {"trees": result}

    async def stop(self) -> None:
        """Gracefully stop agentic components and cancel active tasks."""
        for task in list(self._active_tasks.values()):
            if not task.done():
                task.cancel()
        self._active_tasks.clear()
        if hasattr(self._artifact_builder, "stop"):
            await self._artifact_builder.stop()

    def get_model_status(self) -> dict[str, Any]:
        """Get loading status of local models (G1)."""
        if hasattr(self._retrieval, "get_model_status"):
            return self._retrieval.get_model_status()
        return {}

    def get_readiness_status(self) -> dict[str, Any]:
        """Return a truthful operator readiness contract."""
        checks: dict[str, dict[str, Any]] = {
            "orchestrator": {
                "status": "ok",
                "message": None,
                "details": {"configured": self._config is not None},
            }
        }

        try:
            snapshot = (
                self._retrieval.get_readiness_snapshot()
                if hasattr(self._retrieval, "get_readiness_snapshot")
                else {}
            )
        except Exception as exc:
            snapshot = {}
            checks["retrieval_engine"] = {
                "status": "fail",
                "message": f"Retrieval status unavailable: {exc}",
                "details": {},
            }

        document_count = int(snapshot.get("document_count", 0) or 0)
        chunk_count = int(snapshot.get("chunk_count", 0) or 0)
        embedding_count = int(snapshot.get("embedding_count", 0) or 0)
        index_ready = bool(snapshot.get("index_ready", False))
        model_status = snapshot.get("model_status", {}) if isinstance(snapshot.get("model_status"), dict) else {}
        config = snapshot.get("config", {}) if isinstance(snapshot.get("config"), dict) else {}

        checks.setdefault("retrieval_engine", {
            "status": "ok",
            "message": None,
            "details": {
                "chunk_count": chunk_count,
                "sparse_ready": bool(snapshot.get("sparse_ready", False)),
                "dense_ready": bool(snapshot.get("dense_ready", False)),
                "bq_enabled": bool(snapshot.get("bq_enabled", False)),
                "bq_ready": bool(snapshot.get("bq_ready", False)),
            },
        })
        checks["document_store"] = {
            "status": "ok",
            "message": None,
            "details": {"document_count": document_count},
        }
        checks["retrieval_index"] = {
            "status": "ok" if index_ready else "fail",
            "message": None if index_ready else "Documents exist but no retrieval chunks are indexed",
            "details": {
                "document_count": document_count,
                "chunk_count": chunk_count,
                "embedding_count": embedding_count,
            },
        }

        embedding = model_status.get("embedding_model", {}) if isinstance(model_status, dict) else {}
        embedding_state = embedding.get("status", "unknown") if isinstance(embedding, dict) else "unknown"
        checks["embedding_model"] = {
            "status": "ok" if embedding_state in {"ready", "pending"} else "warn",
            "message": MODEL_MESSAGES["embedding_model"].get(
                embedding_state, "Embedding model is not ready; sparse retrieval may still work" if embedding_state == "unknown" else None),
            "details": {
                "state": embedding_state,
                "model": embedding.get("name") if isinstance(embedding, dict) else config.get("embedding_model"),
                "backend_id": embedding.get("backend_id") if isinstance(embedding, dict) else None,
            },
        }

        reranker = model_status.get("reranker_model", {}) if isinstance(model_status, dict) else {}
        reranker_state = reranker.get("status", "disabled") if isinstance(reranker, dict) else "disabled"
        use_reranking = bool(config.get("use_reranking", False))
        checks["reranker_model"] = {
            "status": "warn" if use_reranking and reranker_state not in {"ready", "pending", "disabled"} else "ok",
            "message": (
                MODEL_MESSAGES["reranker_model"].get(
                    reranker_state, "Reranker is enabled but not ready" if reranker_state == "unknown" else None)
                if use_reranking
                else None
            ),
            "details": {
                "state": reranker_state,
                "model": reranker.get("name") if isinstance(reranker, dict) else config.get("reranker_model"),
                "enabled": use_reranking,
                "backend_id": reranker.get("backend_id") if isinstance(reranker, dict) else None,
            },
        }

        checks["provider"] = {
            "status": "ok" if self._provider is not None else "warn",
            "message": None if self._provider is not None else "No generator provider configured; grounded summaries remain available",
            "details": {"configured": self._provider is not None},
        }

        has_failures = any(check["status"] == "fail" for check in checks.values())
        has_warnings = any(check["status"] == "warn" for check in checks.values())
        return {
            "ready": not has_failures,
            "level": "not_ready" if has_failures else ("degraded" if has_warnings else "ready"),
            "checks": checks,
        }

    def get_eval_audit_context(self) -> dict[str, Any]:
        """Return redacted runtime context for durable eval reports."""
        corpus = (
            self._retrieval.get_corpus_manifest()
            if hasattr(self._retrieval, "get_corpus_manifest")
            else {}
        )
        runtime_profile = (
            self._retrieval.get_runtime_profile()
            if hasattr(self._retrieval, "get_runtime_profile")
            else {}
        )
        model_status = self.get_model_status()
        config_snapshot: dict[str, Any] = {}
        if self._config is not None:
            config_snapshot = self._redacted_config_snapshot(self._config.model_dump(mode="json"))

        return {
            "corpus": corpus,
            "runtime_profile": runtime_profile,
            "model_status": model_status,
            "config_snapshot": config_snapshot,
        }

    @staticmethod
    def _redacted_config_snapshot(value: Any) -> Any:
        """Remove secret-shaped values from config snapshots."""
        secret_terms = ("apikey", "authorization", "token", "secret", "password", "credential")
        if isinstance(value, dict):
            return {
                key: (
                    "[redacted]"
                    if any(term in re.sub(r"[^a-z0-9]", "", key.lower()) for term in secret_terms)
                    and item is not None
                    else Orchestrator._redacted_config_snapshot(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [Orchestrator._redacted_config_snapshot(item) for item in value]
        return value

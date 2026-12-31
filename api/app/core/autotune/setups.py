"""The search setups an exam compares, each run through the app's own search engine."""

from __future__ import annotations

import copy
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ...schemas.config import AppConfig
from ..documents import DocumentStore
from ..gatherer import Gatherer
from ..hybrid_retrieval import EmbeddingModelPreset, HybridConfig, HybridRetrievalEngine
from ..planner import Planner
from ..smart_planner import SmartPlanner
from ..source_screening import SourceScreener
from .job import ExamError, Job
from .model import Passage

DEPTH = 10
MAX_SETUPS = 8
# The settings a setup may change. Applying one touches nothing else.
FIELDS = (
    "hybrid", "fusion_mode", "dense_weight", "sparse_weight",
    "use_reranking", "rerank_pool", "chunk_size", "chunk_overlap",
)


@dataclass(frozen=True)
class Setup:
    id: str
    label: str
    changes: dict[str, Any] = field(default_factory=dict)


def with_setup(config: AppConfig, setup: Setup) -> AppConfig:
    """The user's config with only this setup's settings changed, checked by the same schema."""
    unknown = set(setup.changes) - set(FIELDS)
    if unknown:
        raise ValueError(f"A setup cannot change {sorted(unknown)}")
    raw = config.model_dump()
    raw["retrieval"].update(setup.changes)
    return AppConfig.model_validate(raw)


def candidates(config: AppConfig, *, dense: bool) -> list[Setup]:
    """At most eight setups worth trying, the current one first.

    Published tuning studies found that about ten sensible setups get most of
    the available gain, and each extra one makes a lucky winner more likely.

    ``dense_k`` is not here: the smart planner picks the number of passages per
    question type and never reads it, so tuning it would change nothing live.
    """
    now = config.retrieval
    setups = [Setup("current", "Your current setup")]

    def add(id: str, label: str, **changes: Any) -> None:
        if all(getattr(now, key) == value for key, value in changes.items()):
            return
        setups.append(Setup(id, label, changes))

    if now.use_reranking:
        add("no_rerank", "Skip the reranker", use_reranking=False)
    else:
        add("rerank", "Rerank the results", use_reranking=True)
    if dense:
        add("keyword_lean", "Lean on keywords", hybrid=True, dense_weight=0.3, sparse_weight=0.7)
        add("meaning_lean", "Lean on meaning", hybrid=True, dense_weight=0.8, sparse_weight=0.2)
        other = "cc_dbsf" if now.fusion_mode == "rrf" else "rrf"
        add("other_fusion", "Combine the two searches by " + ("score" if other == "cc_dbsf" else "rank"),
            fusion_mode=other)
    smaller = max(200, now.chunk_size // 2)
    larger = min(1600, now.chunk_size * 2)
    if smaller < now.chunk_size:
        add("smaller_chunks", f"Smaller passages ({smaller} characters)", chunk_size=smaller,
            chunk_overlap=min(now.chunk_overlap, smaller // 4))
    if larger > now.chunk_size:
        add("larger_chunks", f"Larger passages ({larger} characters)", chunk_size=larger)
    if now.rerank_pool < 40:
        add("deeper", "Consider 50 passages before ranking", rerank_pool=50)
    else:
        add("shallower", "Consider 15 passages before ranking", rerank_pool=15)
    return setups[:MAX_SETUPS]


class TrialEngine(HybridRetrievalEngine):
    """The real engine over a throwaway index held in memory.

    It reads the same documents as the live index, so the only difference is
    the setting under test. Withheld documents are dropped from its results by
    the same screening as live. It borrows the live engine's loaded models, so
    a comparison never holds a second copy of them, and shares the on-disk vector cache, which stores
    hashes and numbers but no text. It never writes an index.
    """

    def __init__(self, documents: Any, config: HybridConfig, live: HybridRetrievalEngine, reranker: Any) -> None:
        self._borrowed = (live._embedder, reranker)
        super().__init__(documents, config=config, persist_path="not written, see _get_persistence",
                         document_view=live._masked.view)

    def _init_models(self) -> None:
        self._embedder, self._reranker = self._borrowed

    def _get_persistence(self) -> None:
        return None

    def _rebuild_trees_parallel(self, on_progress: Any = None, docs: Any = None) -> None:
        """Section trees add context to an answer. They do not change which passages are found."""


def load_reranker(live: HybridRetrievalEngine) -> Any:
    """The live reranker, or a freshly loaded one when the current setup has it turned off."""
    if live._reranker is not None:
        return live._reranker
    loader = copy.copy(live)
    loader._config = copy.copy(live._config)
    loader._config.use_reranking = True
    loader._reranker_failed = False
    loader._init_models()
    return loader._reranker


def live_view(live: HybridRetrievalEngine, config: HybridConfig, reranker: Any) -> HybridRetrievalEngine:
    """The live index seen through other search settings. The live engine itself is not changed."""
    with live._index_lock:
        # Without a search model nothing will ever have a vector, and words alone can be compared.
        if live._index_building or (live.has_embedder and live._missing()):
            raise ExamError("The search index is being updated. Try again when it is ready.")
        view = copy.copy(live)
        view._indexed_source_hashes = live._indexed_source_hashes.copy()
        view._doc_content_hashes = live._doc_content_hashes.copy()
        view._digests = {}
        if getattr(live, "_bq_store", None) is not None:
            # The store replaces its packed array on updates. Give the trial its own list of records.
            view._bq_store = copy.copy(live._bq_store)
            view._bq_store._chunks = live._bq_store._chunks.copy()
        live._index_shared = True  # The next added file goes into a new word index, not into the one both read.
    # The copy never hears when the live engine is done.
    view._taking_in, view._building_graph, view._preparing, view._replacement_ids = False, False, 0, {}
    view._config = config
    view._reranker = reranker
    if getattr(view, "_bq_enabled", False) and not getattr(view, "_bq_ready", False):
        # Live search falls back to full vectors here too. A query must not start building binary ones.
        view._bq_enabled = False
    return view


class Searcher:
    """One setup's search, with the settings the live path would pick for each question.

    One difference from a live question remains: with a model configured, the
    planner may add its own rewrites of the question. The exam searches for
    the question as asked, so results repeat and need no model.
    """

    def __init__(self, config: AppConfig, engine: HybridRetrievalEngine, store: DocumentStore) -> None:
        self._engine = engine
        self._store = store
        screener = SourceScreener(store, lambda: config.retrieval.untrusted_directive_policy)
        self._gatherer = Gatherer(engine, screener)
        self._smart = config.retrieval.planner_mode != "simple"
        self._planner = SmartPlanner(config) if self._smart else Planner(config)
        self._rerank = config.retrieval.use_reranking

    async def search(
        self, question: str, depth: int = DEPTH, document_ids: list[str] | None = None, **routing: Any
    ) -> list[Passage]:
        plan = self._planner.plan(question)
        params = {**(getattr(plan, "routing_params", None) or {}), "use_reranking": self._rerank, **routing}
        bundle = await self._gatherer.gather(question, top_k=depth, document_ids=document_ids, routing_params=params)
        return [
            Passage(c.doc_id, c.title, c.start_char, c.end_char, c.snippet, c.trust_level)
            for c in bundle.chunks
            if c.doc_id and c.start_char is not None and c.end_char is not None
        ]


class Bench:
    """Builds the searcher for each setup, keeping at most one throwaway index in memory."""

    def __init__(self, container: Any, config: AppConfig) -> None:
        from ...services import _build_retrieval_config

        self._engine_config: Callable[[AppConfig], HybridConfig] = _build_retrieval_config
        self._live = container.retrieval_engine
        self._store = container.document_store
        self._config = config
        self._reranker: Any = None
        self._trial: tuple[tuple[Any, ...], TrialEngine] | None = None

    @staticmethod
    def index_key(config: AppConfig) -> tuple[Any, ...]:
        r = config.retrieval
        return r.chunking_strategy, r.chunk_size, r.chunk_overlap

    def searcher(self, setup: Setup, job: Job) -> Searcher:
        config = with_setup(self._config, setup)
        engine_config = self._engine_config(config)
        if config.retrieval.use_reranking and self._reranker is None:
            self._reranker = load_reranker(self._live)
        if config.retrieval.use_reranking and self._reranker is None and setup.changes.get("use_reranking"):
            raise ExamError("The reranker model could not be loaded.")
        reranker = self._reranker if config.retrieval.use_reranking else None
        if self.index_key(config) == self.index_key(self._config):
            return Searcher(config, live_view(self._live, engine_config, reranker), self._store)
        return Searcher(config, self._trial_engine(self.index_key(config), engine_config, reranker, job), self._store)

    def _trial_engine(self, key: tuple[Any, ...], config: HybridConfig, reranker: Any, job: Job) -> TrialEngine:
        config.graph = False
        config.raptor = False
        if self._trial is None or self._trial[0] != key:
            self._trial = None  # Let the last one go before building the next.
            engine = TrialEngine(self._store, config, self._live, reranker)
            engine.build(on_progress=lambda stage, done, total: job.check())
            if engine._embedder is not None and engine._embeddings is None:
                raise ExamError("The passages could not be turned into vectors for one of the setups.")
            self._trial = (key, engine)
        engine = self._trial[1]
        engine._config = config
        engine._reranker = reranker
        return engine


def ready_for_exam(container: Any, config: AppConfig) -> None:
    if EmbeddingModelPreset.get_info(config.retrieval.embedding_model).get("requires_api"):
        raise ExamError("The exam runs hundreds of searches. Choose a local embedding model first.")
    if not container.retrieval_engine._chunks:
        raise ExamError("The search index is empty. Add documents or wait until they are ready.")


def ready_to_tune(config: AppConfig) -> None:
    r = config.retrieval
    if r.retrieval_mode != "float32" or r.bq_hybrid_shortlist:
        raise ExamError("Tuning covers standard search. Switch off binary search first.")


async def milliseconds(a: Searcher, b: Searcher, questions: Sequence[str], job: Job) -> tuple[float, float]:
    """The middle search time of two setups on the same questions, taken in turns so a busy machine slows both."""
    times: tuple[list[float], list[float]] = ([], [])
    for question in questions:
        job.check()
        await a.search(question)  # Not timed, so neither setup pays to embed the question.
        for searcher, kept in zip((a, b), times, strict=True):
            started = time.perf_counter()
            await searcher.search(question)
            kept.append((time.perf_counter() - started) * 1000)
    return statistics.median(times[0]), statistics.median(times[1])

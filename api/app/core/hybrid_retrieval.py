"""Hybrid retrieval engine with dense embeddings, BM25, and reranking.

This module provides configurable hybrid retrieval combining:
- Dense vector search using sentence-transformers
- BM25 sparse retrieval for keyword matching
- Reciprocal Rank Fusion (RRF) for combining results
- Cross-encoder reranking for precision
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import gc
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import weakref
from bisect import bisect_left
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack, asynccontextmanager, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
import numpy as np

from ..agent import is_small_service
from ..embedding_profiles import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_PROFILES,
    ProfiledEmbedder,
    embedding_fingerprint,
    encode_query,
    fits,
    load_profiled_embedder,
    stored_as_int8,
    to_int8,
)
from ..model_store import (
    EXTRA_COMMAND, GET_COMMAND, LIGHT_MODELS, LOAD_LOCK, ModelMissing, can_load_again, load_reranker, shared_model,
)
from .auth import get_auth
from .cache import get_cache_manager
from .added_lines import added_lines
from .chunking import Chunk, ChunkingStrategy, get_chunker
from .document_view import DocumentView, MaskedStore
from .documents import Document, DocumentStore
from .model_inputs import check_view, using_view
from .markdown_text import uses_hash_headings
from .hierarchy import DocumentTree
from .masked import Shown
from .passages import cut_passages, searched_text
from .paths import data_path
from .postings import WordIndex, best, with_all
from .secrets_vault import get_secrets_vault
from .words import QUESTION_WORDS, question_words, says_something, words

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder, SentenceTransformer

# Lazy-loaded heavy ML modules (deferred until ColBERT is explicitly used)
torch: Any = None
F: Any = None
AutoTokenizer: Any = None
AutoModel: Any = None
_colbert_imports_lock = threading.Lock()
_torch_import_attempted = False
_transformers_import_attempted = False

# Lazy imports for optional dependencies
_sentence_transformer = None
_cross_encoder = None


def _ensure_torch_loaded() -> tuple[Any, Any]:
    """Lazy-load torch and torch.nn.functional once, thread-safely."""
    global torch, F, _torch_import_attempted
    if torch is not None and F is not None:
        return torch, F
    with _colbert_imports_lock:
        if torch is not None and F is not None:
            return torch, F
        if not _torch_import_attempted:
            _torch_import_attempted = True
            try:
                import torch as _torch
                import torch.nn.functional as _F

                torch = _torch
                F = _F
            except ImportError:
                pass
    return torch, F


def _ensure_transformers_loaded() -> tuple[Any, Any]:
    """Lazy-load transformers AutoTokenizer/AutoModel once, thread-safely."""
    global AutoTokenizer, AutoModel, _transformers_import_attempted
    if AutoTokenizer is not None and AutoModel is not None:
        return AutoTokenizer, AutoModel
    with _colbert_imports_lock:
        if AutoTokenizer is not None and AutoModel is not None:
            return AutoTokenizer, AutoModel
        if not _transformers_import_attempted:
            _transformers_import_attempted = True
            try:
                from transformers import AutoModel as _AutoModel
                from transformers import AutoTokenizer as _AutoTokenizer

                AutoTokenizer = _AutoTokenizer
                AutoModel = _AutoModel
            except ImportError:
                pass
    return AutoTokenizer, AutoModel


def _get_sentence_transformer():
    """Lazy load sentence-transformers."""
    global _sentence_transformer
    if _sentence_transformer is None:
        try:
            from sentence_transformers import SentenceTransformer

            _sentence_transformer = SentenceTransformer
        except ImportError:
            _sentence_transformer = False
    return _sentence_transformer if _sentence_transformer else None


def _get_cross_encoder():
    """Lazy load cross-encoder."""
    global _cross_encoder
    if _cross_encoder is None:
        try:
            from sentence_transformers import CrossEncoder

            _cross_encoder = CrossEncoder
        except ImportError:
            _cross_encoder = False
    return _cross_encoder if _cross_encoder else None


class RemoteEmbeddingClient:
    """HTTP-based embedding client for API-backed models."""

    supports_semantic_chunking = False

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client_lock = threading.Lock()
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(timeout=self.timeout)
            return self._client

    def close(self) -> None:
        """Close the persistent HTTP client connection pool."""
        with self._client_lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def encode(
        self, texts, convert_to_numpy: bool = False, show_progress_bar: bool = False
    ):
        inputs = [texts] if isinstance(texts, str) else list(texts)

        from .providers import bearer

        headers = {"Authorization": bearer(self.api_key)}
        payload = {"model": self.model, "input": inputs}
        client = self._get_client()
        response = client.post(
            f"{self.base_url}/embeddings", json=payload, headers=headers
        )
        response.raise_for_status()
        data = response.json()
        items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
        embeddings = [item.get("embedding", []) for item in items]

        if convert_to_numpy:
            return np.array(embeddings, dtype=np.float32)
        return embeddings


@dataclass
class RetrievalResult:
    """A ranked result with a query-local diagnostic score and source info.

    score may be a single channel's raw value, weighted RRF, or a reranker
    output (with recency adjustments). Compare it only within its ranking
    stage, never across queries or as confidence. Returned order also includes
    MMR selection; Gatherer records that order for iterative aggregation.
    """

    document: Document
    score: float
    chunk_text: str
    retrieval_method: str = "hybrid"
    # Span-level citation metadata
    chunk_id: str = ""  # Unique ID for this chunk (doc_id-chunk_index)
    start_char: int = 0  # Start offset in original document text
    end_char: int = 0  # End offset in original document text
    # Id of the stored document this chunk came from. ``document`` is a
    # transient per-chunk copy whose id is the chunk id, so screening and
    # response assembly read the source from here, never from the chunk id.
    source_document_id: str = ""
    source_digest: str = ""


class _ReconfigurationRejected(ValueError):
    """Validation failed before changing any index data."""


class _IndexChangedDuringQuery(RuntimeError):
    """Abort ordinal ranking when its source index has changed."""


@dataclass
class QuestionSearch:
    """Shared by one answer's searches, including parallel steps, corrections and retries."""

    allow_keyword_fallback: bool
    error: Exception | None = None
    used_model: bool = False
    found: bool = False
    interrupted: bool = False  # A build or a changed source left the search without usable hits.


question_search: ContextVar[QuestionSearch | None] = ContextVar("question_search", default=None)


@dataclass(frozen=True)
class Preparing:
    """How far a new index is: the documents that can be found by their words, and after that those the search model has read.

    With access keys, who asks may not know of every document. Then it says tens of percent and no counts.
    """

    step: Literal["words", "meaning"]
    done: int
    total: int

    @property
    def _percent(self) -> int:
        return self.done * 10 // max(self.total, 1) * 10

    @property
    def notice(self) -> str:
        what = "Search by meaning is" if self.step == "meaning" else "Your documents are"
        return f"{what} being prepared: {f'{self._percent}%' if get_auth().require_auth() else f'{self.done:,} of {self.total:,}'}."

    def as_field(self) -> dict[str, Any]:
        far = {"percent": self._percent} if get_auth().require_auth() else {"done": self.done, "total": self.total}
        return {"ready": False, "step": self.step, **far}


class IndexNotReady(RuntimeError):
    """Something that needs the whole index was asked for before it stands."""

    def __init__(self, preparing: Preparing | None = None) -> None:
        self.preparing = preparing
        super().__init__(f"Not ready yet. {preparing.notice if preparing else 'The search index is being updated.'} "
                         "Nothing was measured. Try again when that is done.")


def need_whole_index(engine: Any) -> None:
    """Refuse to measure on an index that is still being made."""
    preparing = getattr(engine, "preparing", None)
    if callable(preparing) and isinstance(state := preparing(), Preparing):
        raise IndexNotReady(state)
    if getattr(engine, "_index_building", False) is True and not engine._chunks:
        raise IndexNotReady


# What a person reads in /readyz, by model state. No names or paths: that endpoint is public.
MODEL_MESSAGES = {
    "embedding_model": {
        "loading": "The search model is still loading. Search works now, by keywords only, and improves by itself.",
        "missing": "The search model is not on this computer, so search uses keywords only. "
                   f"To get it, open Settings and choose Download, or run: {GET_COMMAND}",
        "failed": "The search model could not be loaded, so search uses keywords only. The server log has the reason.",
        "needs_extra": "The chosen search model needs the optional PyTorch packages, so search uses keywords only. "
                       f"Install them with: {EXTRA_COMMAND}, or choose a light model in Settings.",
        "indexing": "Search works by keywords. Meaning-based search starts when the stored documents are processed.",
        "catching_up": "New documents are searched by keywords until the search model has read them. "
                       "The others are searched by meaning too.",
        "no_vectors": "The search model could not read the stored documents, so search uses keywords only. "
                      "Restart the app to try again. The server log has the reason.",
    },
    "reranker_model": {
        "loading": "The model that sorts results is still loading. Search works without it.",
        "missing": "The model that sorts results is not on this computer. Search works without it. "
                   f"To get it, open Settings and choose Download, or run: {GET_COMMAND}",
        "needs_extra": "The model that sorts results needs the optional PyTorch packages. Search works without it. "
                       f"Install them with: {EXTRA_COMMAND}, or choose a light model in Settings.",
        "failed": "The model that sorts results could not be loaded. Search works without it. The server log has the reason.",
    },
}


def _take_load_lock(engine_ref: weakref.ref) -> bool:
    """Wait for a turn to load. False when the engine was closed or discarded meanwhile."""
    while not LOAD_LOCK.acquire(timeout=0.2):
        engine = engine_ref()
        if engine is None or engine._closed.is_set():
            return False
        del engine
    return True


def _load_in_background(engine_ref: weakref.ref) -> None:
    """Thread body of ``start_loading``."""
    while True:
        try:
            engine = engine_ref()
            built = engine is not None and engine._loader_building
            if built:
                engine._prepare_words()
                engine._index_changed()
            del engine
            if not _take_load_lock(engine_ref):
                return
            try:
                engine = engine_ref()
                if engine is None or engine._closed.is_set():
                    return
                engine._init_models()
            finally:
                LOAD_LOCK.release()
            if not built and engine._split_after_load():
                engine._index_changed()
            engine._tidy_up()  # Needs the passages, not their vectors.
            if engine._complete_vectors():
                engine._index_changed()
        except Exception as error:
            print(f"Error: loading in the background stopped: {type(error).__name__}: {error}")
        engine = engine_ref()
        if engine is None or not engine._loads_again():
            return
        del engine


def _tidy_again(engine_ref: weakref.ref, closed: threading.Event) -> None:
    """Thread body: until the old search files are gone. With a full disk that can take until someone makes room."""
    wait = 0.5
    while not closed.wait(wait):
        engine = engine_ref()
        if engine is None:
            return
        engine._tidied()
        with engine._tidy_turn:
            if not engine._files_left:
                engine._tidier = None
                return
        del engine
        wait = min(wait * 2, 60.0)


# Added files are saved together: this many seconds after the last one, and at the latest this many after the first.
SAVE_WHEN_QUIET_FOR, SAVE_AT_LATEST_AFTER = 2.0, 30.0
# Direct callers that supply vectors can reopen a small snapshot immediately.
SAVE_AT_ONCE_BYTES = 1024 * 1024
# The search model reads this many passages at a time. More when that was quick, fewer when it was slow.
FEWEST_PASSAGES, MOST_PASSAGES, QUICK, SLOW = 16, 2048, 2.0, 8.0
# A file waits this long for running questions before it goes into the index, and a question this long for a file.
# A question that a file has cut off once gets more time for its second try.
WAIT_FOR_QUESTIONS, WAIT_FOR_SECOND_TRY, WAIT_FOR_FILE = 2.0, 30.0, 10.0
# A change of what search reads waits this long until the work on the old index has stopped.
WAIT_FOR_STOP = 30.0


def _save_in_background(engine_ref: weakref.ref) -> None:
    engine = engine_ref()
    if engine is None or engine._closed.is_set():
        return
    try:
        with engine._index_write_lock:
            if engine._unsaved_since is not None:
                engine.save_index()
    except Exception as error:
        print(f"Warning: the index was not saved: {type(error).__name__}")


def _is_missing(error: Exception) -> bool:
    """True when a load failed because the weights are not on this computer."""
    seen: BaseException | None = error
    while seen is not None:
        if isinstance(seen, ModelMissing) or type(seen).__name__ == "LocalEntryNotFoundError":
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def _dot_rows(rows: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """rows @ vector. Integer rows are widened a block at a time to keep memory flat."""
    if rows.dtype.kind == "f":
        return np.dot(rows, vector)
    vector = np.asarray(vector, dtype=np.float32)
    out = np.empty(len(rows), dtype=np.float32)
    for at in range(0, len(rows), 4096):
        out[at:at + 4096] = rows[at:at + 4096].astype(np.float32) @ vector
    return out


def _row_norms(rows: np.ndarray) -> np.ndarray:
    if rows.dtype.kind == "f":
        return np.linalg.norm(rows, axis=1)
    out = np.empty(len(rows), dtype=np.float32)
    for at in range(0, len(rows), 4096):
        out[at:at + 4096] = np.linalg.norm(rows[at:at + 4096].astype(np.float32), axis=1)
    return out


class EmbeddingModelPreset:
    """Legacy presets plus current versioned profiles for local retrieval.

    Model metadata is not a corpus-specific quality guarantee.
    """

    # Solid baseline - good balance of speed and accuracy
    BGE_BASE = "BAAI/bge-base-en-v1.5"
    # Multi-lingual, multi-granularity - excellent for diverse corpora
    BGE_M3 = "BAAI/bge-m3"
    # MTEB leader - instruction-tuned for high accuracy (larger model)
    GTE_QWEN = "Alibaba-NLP/gte-Qwen2-1.5B-instruct"
    # High accuracy with long context support
    E5_MISTRAL = "intfloat/e5-mistral-7b-instruct"
    # OpenAI API model (requires OPENAI_API_KEY)
    TEXT_EMBEDDING_3_LARGE = "text-embedding-3-large"
    # Fast/lightweight for resource-constrained environments
    SENTENCE_MINI = "sentence-transformers/all-MiniLM-L6-v2"

    # Model metadata for auto-configuration
    MODEL_INFO = {
        BGE_BASE: {"dimensions": 768, "max_tokens": 512, "requires_api": False},
        BGE_M3: {"dimensions": 1024, "max_tokens": 8192, "requires_api": False},
        GTE_QWEN: {"dimensions": 1536, "max_tokens": 32768, "requires_api": False},
        E5_MISTRAL: {"dimensions": 4096, "max_tokens": 32768, "requires_api": False},
        TEXT_EMBEDDING_3_LARGE: {
            "dimensions": 3072,
            "max_tokens": 8191,
            "requires_api": True,
        },
        SENTENCE_MINI: {"dimensions": 384, "max_tokens": 512, "requires_api": False},
    }

    @classmethod
    def get_info(cls, model: str) -> dict:
        """Get model metadata for configuration."""
        if model in EMBEDDING_PROFILES:
            profile = EMBEDDING_PROFILES[model]
            return {"dimensions": profile.dimensions, "max_tokens": profile.max_tokens, "requires_api": False}
        return cls.MODEL_INFO.get(
            model, {"dimensions": 768, "max_tokens": 512, "requires_api": False}
        )


class AutoHybridWeights:
    """Heuristic per-query hybrid weight computation.

    Analyzes query features to adjust dense/sparse fusion weights.
    Keyword-heavy queries get more sparse weight; conceptual/natural
    language queries get more dense weight. Workload-specific evaluation is
    required to establish whether this improves on fixed fusion weights.
    """

    # Question words indicate semantic/conceptual intent
    QUESTION_WORDS = QUESTION_WORDS

    @classmethod
    def compute_weights(
        cls,
        query: str,
        base_dense: float = 0.6,
        base_sparse: float = 0.4,
    ) -> tuple[float, float]:
        """Compute per-query dense/sparse weights.

        Returns (dense_weight, sparse_weight) normalized to sum to 1.0.
        """
        if not query or not query.strip():
            return base_dense, base_sparse

        text = query.strip().lower()
        tokens = re.findall(r"\w+", text)
        if not tokens:
            return base_dense, base_sparse

        dense_adj = 0.0
        sparse_adj = 0.0

        # Feature 1: Query length — short queries are more keyword-like
        if len(tokens) <= 3:
            sparse_adj += 0.15
        elif len(tokens) >= 10:
            dense_adj += 0.10

        # Feature 2: Question words indicate semantic intent
        has_question_word = any(tok in cls.QUESTION_WORDS for tok in tokens)
        if has_question_word:
            dense_adj += 0.12

        # Feature 3: Quoted phrases indicate exact-match (sparse) intent
        if '"' in query:
            sparse_adj += 0.10

        # Feature 4: Numbers, IDs, codes indicate keyword lookup
        has_numbers = any(re.search(r"\d", tok) for tok in tokens)
        if has_numbers:
            sparse_adj += 0.08

        # Feature 5: Natural language indicators (long, multi-clause)
        if len(text) > 80 or text.count(" ") > 8:
            dense_adj += 0.05

        dense = max(0.1, min(0.9, base_dense + dense_adj - sparse_adj))
        sparse = max(0.1, min(0.9, base_sparse + sparse_adj - dense_adj))

        total = dense + sparse
        if total > 0:
            dense /= total
            sparse /= total

        return dense, sparse


@dataclass
class HybridConfig:
    """Configuration for hybrid retrieval."""

    # Model configuration; preserve explicitly configured legacy models
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    model_preset: str | None = (
        None  # Set to EmbeddingModelPreset value to auto-configure
    )
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    dense_weight: float = 0.6
    sparse_weight: float = 0.4
    use_reranking: bool = True
    rerank_top_k: int = 20  # Candidates for reranking
    recency_weight: float = 0.1
    recency_half_life_days: float = 90.0
    title_boost: float = 0.6
    heading_boost: float = 0.4
    proximity_weight: float = 0.5
    diversity: float = 0.0  # MMR lambda: 0.0 = pure relevance, 1.0 = pure diversity

    # Matryoshka embedding support: truncate vectors to this dim for fast
    # search, then rescore top-k with full-dim vectors. 0 = disabled.
    matryoshka_dim: int = 0

    chunking_strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC
    chunk_size: int = 400
    chunk_overlap: int = 50

    raptor: bool = False
    graph: bool = False
    use_colbert: bool = False
    colbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    colbert_top_k: int = 12
    fusion_mode: str = "rrf"  # "rrf" (default) or "cc_dbsf"
    deployment_profile: str = "local_only"
    backend_map: dict[str, str] = field(default_factory=dict)
    fallback_map: dict[str, list[str]] = field(default_factory=dict)
    masking: str = ""  # The rules of the masks when search works on the masked texts, see ``search_masking``.

    def __post_init__(self):
        """Apply model preset if specified."""
        if self.model_preset:
            self.embedding_model = self.model_preset


# Sentinel: persist indexes under <data dir>/indexes, resolved when the engine is built.
DEFAULT_INDEX_DIR: Any = object()


class HybridRetrievalEngine:
    """Advanced retrieval engine with hybrid search and reranking.

    Combines dense vector search (semantic) with BM25 (keyword) retrieval,
    then optionally applies cross-encoder or ColBERT-style reranking.

    Supports disk persistence for indexes to avoid rebuild on restart.
    """

    def __init__(
        self,
        documents: DocumentStore,
        config: HybridConfig | None = None,
        persist_path: str | Path | None = DEFAULT_INDEX_DIR,
        load_models: bool = True,
        document_view: DocumentView | None = None,
    ) -> None:
        """``persist_path`` defaults to ``<data dir>/indexes``; ``None`` disables persistence.

        With ``load_models=False`` nothing is loaded here. Call ``start_loading`` to load
        in the background; until it is done, search uses keywords.
        """
        self.view_ended = threading.Event()
        self._stored = documents
        self._masked = MaskedStore(documents, document_view or DocumentView())
        self._config = config or HybridConfig()
        if persist_path is DEFAULT_INDEX_DIR:
            persist_path = data_path("indexes")
        self._persist_path = str(persist_path) if persist_path is not None else None

        self._embedder: SentenceTransformer | None = None
        self._reranker: CrossEncoder | None = None
        self._embedder_failed = False
        self._reranker_failed = False
        self._model_trouble: dict[str, str] = {}  # model kind -> missing, needs_extra or failed
        self._model_lock = threading.RLock()
        self._loader_lock = threading.Lock()  # Guards the next three. Never held during a load.
        self._loader: threading.Thread | None = None
        self._loader_ending = False
        self._loader_building = False  # A new index is wanted, and its words are not in yet.
        self._words_done = (0, 0)  # Of so many documents in all.
        self._meaning_due = False  # The search model still has to read the new index.
        self._settings_turn = threading.Lock()
        self._halted = False  # The settings are about to change what the index is made from.
        self.tidy: Callable[[HybridRetrievalEngine, float | None], None] | None = None
        self._tidy_turn = threading.Lock()
        self.saved_index_stays = False  # The loader could not delete the index that it replaced.
        self._files_left = False  # The last try to tidy up failed.
        self._tidier: threading.Thread | None = None  # Tries again until then. One at most.
        self.made_at = time.monotonic()
        self._masking_changed_at: float | None = None
        # The documents without passages because they could not be cut, and why. Not known why ("") right after an index was loaded.
        self.unsplit: dict[str, str] = {}
        self.on_built: Callable[[], None] | None = None
        self._retry_wanted = False
        self._on_index_changed: Callable[[], None] | None = None
        self._closed = threading.Event()
        self._chunked_without_embedder = False

        self._chunks: list[tuple[str, Chunk]] = []  # (doc_id, chunk)
        self._embeddings: np.ndarray | None = None
        self._vector_room: np.ndarray | None = None  # The array that _embeddings is the first part of.
        # Rows of _embeddings that are still zeros: the model has not read these passages. Replaced, never changed.
        self._no_vector: list[int] = []
        self._vectors_failed = False  # The model could not read some passage. Nobody tries again before the next document.
        self._vectors_turn = threading.Lock()  # Held by the one thread that gives passages their vectors.
        self._embeddings_model_name: str = ""
        self._bm25: WordIndex | None = None
        self._tokenized_corpus: list[list[str]] = []
        self._title_term_doc_ids: dict[str, list[str]] = {}
        self._heading_term_chunk_indices: dict[str, list[int]] = {}
        self._last_cache_var: ContextVar[dict[str, Any] | None] = ContextVar(
            f"hybrid_retrieval_last_cache_{id(self)}", default=None
        )
        self._cache_manager = get_cache_manager()
        self._colbert_tokenizer = None
        self._colbert_model = None
        self._colbert_failed = False
        self._colbert_device = "cpu"
        self._colbert_lock = threading.Lock()
        self._last_colbert_stats_var: ContextVar[dict[str, Any] | None] = ContextVar(
            f"hybrid_retrieval_last_colbert_stats_{id(self)}", default=None
        )
        self._last_literal_phrase_indices_var: ContextVar[set[int] | None] = ContextVar(
            f"hybrid_retrieval_last_literal_phrases_{id(self)}", default=None
        )
        self._doc_title_tokens: dict[str, set[str]] = {}
        self._doc_slots: dict[str, list[int]] = {}
        self._documents_without_passages: set[str] = set()
        self._chunk_heading_tokens: dict[int, set[str]] = {}

        # Persistence and corpus versioning (G3: Cache never stale)
        self._index_persistence = None
        self._corpus_version: str = ""
        self._config_hash: str = ""
        self._corpus_version_counter: int = 0  # Monotonically increasing on any change
        self._doc_content_hashes: dict[
            str, str
        ] = {}  # doc_id -> content_hash for incremental
        self._indexed_source_hashes: dict[str, str] = {}
        self._digests: dict[str, tuple[str, str]] = {}  # doc_id -> (text, its hash)
        self._index_lock = threading.RLock()
        self._index_write_lock = threading.RLock()
        self._index_generation = 0
        self._index_version_key: tuple[int, ...] | None = None
        self._index_version = ""
        self.passage_revision = 0  # Filling vector rows leaves the passages and their trees unchanged.
        self._embedding_norms_key: tuple[int, int] | None = None
        self._embedding_norms: np.ndarray | None = None
        self._mrl_key: tuple[int, int, int] | None = None
        self._mrl_embeddings: np.ndarray | None = None
        self._index_building = False
        self._index_mutation_depth = 0
        self._checked_revision: str | None = None  # Of the store, when all that is indexed was seen to be current.
        self._text_change = -1
        self._index_shared = False  # True when a copy of this engine reads the same word index.
        self._questions = self._second_tries = self._hurried = self._preparing = 0
        self._replacement_ids: dict[object, str | None] = {}
        self._questions_done = threading.Condition(self._index_lock)
        self._taking_in = False  # A file is going into the index right now.
        self._unsaved_since: float | None = None
        self._save_timer: threading.Timer | None = None

        # Phase 4/6/5: Hierarchical & Graph structures
        self._trees: dict[str, Any] = {}  # doc_id -> DocumentTree
        self._graph_rag: Any | None = None
        self._graph_ready: bool = False
        self._graph_failed: bool = False
        self._graph_step: Callable[[], None] | None = None  # Builds the graph once the passages can be searched.
        self._building_graph = False

        if load_models:
            self._init_models()

    @property
    def _last_cache(self) -> dict[str, Any]:
        current = self._last_cache_var.get()
        if current is None:
            current = {}
            self._last_cache_var.set(current)
        return current

    @_last_cache.setter
    def _last_cache(self, value: dict[str, Any]) -> None:
        self._last_cache_var.set(dict(value) if isinstance(value, dict) else value)

    @property
    def _last_colbert_stats(self) -> dict[str, Any]:
        current = self._last_colbert_stats_var.get()
        if current is None:
            current = {"applied": False}
            self._last_colbert_stats_var.set(current)
        return current

    @_last_colbert_stats.setter
    def _last_colbert_stats(self, value: dict[str, Any]) -> None:
        self._last_colbert_stats_var.set(dict(value) if isinstance(value, dict) else value)

    @property
    def _last_literal_phrase_indices(self) -> set[int] | None:
        return self._last_literal_phrase_indices_var.get()

    @_last_literal_phrase_indices.setter
    def _last_literal_phrase_indices(self, value: set[int] | None) -> None:
        self._last_literal_phrase_indices_var.set(set(value) if value is not None else None)

    @staticmethod
    def _embedder_model_id(embedder: Any) -> str:
        """Return the model id carried by the embedder object itself, not from settings."""
        if embedder is None:
            return ""
        if isinstance(embedder, ProfiledEmbedder):
            return embedder.profile.model_id
        if isinstance(embedder, RemoteEmbeddingClient):
            return embedder.model
        for attr in ("model_id", "model_name"):
            value = getattr(embedder, attr, None)
            if isinstance(value, str) and value:
                return value
        return ""

    def _expected_embedding_dim(self, embedder: Any = None) -> int | None:
        """Return known embedding dimension for the active embedder/model, or None."""
        embedder = self._embedder if embedder is None else embedder
        if isinstance(embedder, ProfiledEmbedder):
            return int(embedder.profile.dimensions)
        if embedder is not None:
            get_dim = getattr(embedder, "get_sentence_embedding_dimension", None)
            if callable(get_dim):
                try:
                    dim = get_dim()
                    if isinstance(dim, int) and not isinstance(dim, bool) and dim > 0:
                        return dim
                except Exception:
                    pass
            for attr in ("embedding_dim", "dimensions", "dimension"):
                val = getattr(embedder, attr, None)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return val
            if not isinstance(embedder, RemoteEmbeddingClient):
                return None
        model = self._embedder_model_id(embedder) or self._config.embedding_model
        if model in EMBEDDING_PROFILES:
            return int(EMBEDDING_PROFILES[model].dimensions)
        if model in EmbeddingModelPreset.MODEL_INFO:
            return int(EmbeddingModelPreset.MODEL_INFO[model]["dimensions"])
        return None

    def _embedding_namespace(self, prompt_mode: str = "document", embedder: Any = None) -> str:
        """Compute collision-resistant cache namespace for the active embedding contract."""
        embedder = self._embedder if embedder is None else embedder
        model_id = self._embedder_model_id(embedder) or self._config.embedding_model
        expected_dim = self._expected_embedding_dim(embedder)
        profiled = isinstance(embedder, ProfiledEmbedder) or embedder is None and model_id in EMBEDDING_PROFILES
        normalization = "l2" if profiled else "model_default"
        payload = {
            "embedding_fingerprint": embedding_fingerprint(model_id),
            "prompt_mode": prompt_mode,
            "embedding_backend": self._config.backend_map.get("embedding", ""),
            "deployment_profile": self._config.deployment_profile,
            "base_url": str(getattr(embedder, "base_url", "") or ""),
            "expected_dim": expected_dim,
            "normalization": normalization,
            "cache_schema": "v1_full_dim",
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _encode_documents_cached(
        self,
        texts: list[str],
        *,
        batch_size: int = 64,
        on_batch: Callable[[int, int], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        expected_dim: int | None = None,
        embedder: Any = None,
    ) -> np.ndarray | None:
        """Encode document chunks with batched DiskEmbeddingCache reuse."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        embedder = self._embedder if embedder is None else embedder
        if embedder is None:
            raise RuntimeError("Embedding model unavailable")

        model_id = self._embedder_model_id(embedder) or self._config.embedding_model
        disk_cache = None
        if self._persist_path is not None and bool((model_id or "").strip()):
            try:
                from .persistence import get_disk_embedding_cache

                disk_cache = get_disk_embedding_cache()
            except Exception:
                disk_cache = None

        dim_hint = expected_dim if expected_dim is not None else self._expected_embedding_dim(embedder)
        namespace = self._embedding_namespace(prompt_mode="document", embedder=embedder)
        if stored_as_int8(model_id):
            return self._encode_int8(texts, embedder, disk_cache, namespace, on_batch, should_stop, dimensions=dim_hint)

        cached_map: dict[str, np.ndarray] = {}
        if disk_cache is not None:
            try:
                cached_map = disk_cache.get_many(
                    texts,
                    model=namespace,
                    expected_dim=dim_hint,
                    track_hits=False,
                )
            except Exception:
                cached_map = {}

        cached_dim: int | None = None
        if cached_map:
            cached_dims = {int(vec.shape[0]) for vec in cached_map.values()}
            if len(cached_dims) != 1:
                cached_map.clear()
            else:
                cached_dim = next(iter(cached_dims))

        unique_misses = list(dict.fromkeys(t for t in texts if t not in cached_map))
        total_chunks = len(texts)
        step = max(1, int(batch_size))

        if should_stop is not None and should_stop():
            return None

        encoded_map: dict[str, np.ndarray] = {}
        encoded_dim: int | None = None

        def _encode_unique(
            items: list[str],
            done_base: int,
        ) -> bool:
            nonlocal encoded_dim
            for start in range(0, len(items), step):
                if should_stop is not None and should_stop():
                    return False
                batch = items[start : start + step]
                check_view(self.view_ended)
                raw = embedder.encode(
                    batch,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                arr = np.asarray(raw, dtype=np.float32)
                if arr.ndim == 1 and len(batch) == 1:
                    arr = arr.reshape(1, -1)
                if arr.ndim != 2 or arr.shape[0] != len(batch) or arr.shape[1] == 0:
                    raise ValueError("Embedding rows do not match batch size")
                batch_dim = int(arr.shape[1])
                if encoded_dim is None:
                    encoded_dim = batch_dim
                elif batch_dim != encoded_dim:
                    raise ValueError("Inconsistent embedding dimensions across batches")
                for text_item, row in zip(batch, arr, strict=True):
                    encoded_map[text_item] = row
                if on_batch is not None:
                    on_batch(min(done_base + start + len(batch), total_chunks), total_chunks)
            return True

        if unique_misses:
            hit_chunk_count = sum(1 for t in texts if t in cached_map)
            if not _encode_unique(unique_misses, hit_chunk_count):
                return None

            if cached_dim is not None and encoded_dim is not None and cached_dim != encoded_dim:
                # Cached vectors disagree with the live embedder dimension; re-encode all hits.
                stale_hits = list(dict.fromkeys(t for t in texts if t in cached_map))
                cached_map.clear()
                if not _encode_unique(stale_hits, len(unique_misses)):
                    return None
        elif on_batch is not None:
            on_batch(total_chunks, total_chunks)

        if disk_cache is not None and encoded_map:
            finite_texts: list[str] = []
            finite_vecs: list[np.ndarray] = []
            for text_item, vec in encoded_map.items():
                if bool(np.isfinite(vec).all()):
                    finite_texts.append(text_item)
                    finite_vecs.append(vec)
            if finite_texts and not self.closed:
                try:
                    disk_cache.set_many(finite_texts, finite_vecs, model=namespace)
                except Exception:
                    pass

        combined = {**cached_map, **encoded_map}
        return np.vstack([combined[t] for t in texts]).astype(np.float32, copy=False)

    def _stored_vectors(self, texts: list[str], embedder: Any) -> tuple[np.ndarray | None, list[int]]:
        """The rows for ``texts`` that were made before, zeros for the others, and which those are."""
        from .persistence import get_disk_embedding_cache

        dimensions = self._expected_embedding_dim(embedder)
        if self._persist_path is None or not dimensions:
            return None, []
        namespace = self._embedding_namespace(prompt_mode="document", embedder=embedder)
        small = stored_as_int8(self._embedder_model_id(embedder) or self._config.embedding_model)
        rows = np.zeros((len(texts), dimensions), dtype=np.int8 if small else np.float32)
        missing, cache = [], get_disk_embedding_cache()
        for start in range(0, len(texts), 512):
            part = texts[start:start + 512]
            known = (cache.get_rows(part, namespace, dimensions) if small
                     else cache.get_many(part, model=namespace, expected_dim=dimensions, track_hits=False))
            for row, text in enumerate(part, start):
                if text in known:
                    rows[row] = known[text]
                else:
                    missing.append(row)
        return (rows, missing) if len(missing) < len(texts) else (None, [])

    def _encode_int8(
        self, texts: list[str], embedder: Any, cache: Any, namespace: str,
        on_batch: Callable[[int, int], None] | None, should_stop: Callable[[], bool] | None,
        *, dimensions: int | None = None,
    ) -> np.ndarray | None:
        """int8 rows for ``texts``, reading and writing the disk cache step by step."""
        dimensions = dimensions or self._expected_embedding_dim(embedder)
        rows = np.zeros((len(texts), dimensions), dtype=np.int8)
        step = 512
        for start in range(0, len(texts), step):
            if should_stop is not None and should_stop():
                return None
            part = texts[start:start + step]
            known = cache.get_rows(part, namespace, dimensions) if cache is not None else {}
            missing = list(dict.fromkeys(text for text in part if text not in known))
            if missing:
                check_view(self.view_ended)
                made = to_int8(np.asarray(embedder.encode(missing), dtype=np.float32))
                if made.shape != (len(missing), dimensions):
                    raise ValueError("Embedding rows do not match batch size")
                known.update(zip(missing, made, strict=True))
                if cache is not None and not self.closed:
                    cache.set_rows(missing, made, namespace)
            for offset, text in enumerate(part):
                rows[start + offset] = known[text]
            if on_batch is not None:
                on_batch(min(start + step, len(texts)), len(texts))
        return rows

    # =========================================================================
    # Loading models in the background
    # =========================================================================

    def start_loading(
        self, *, build: bool = False, retry: bool = False,
        on_index_changed: Callable[[], None] | None = None,
    ) -> None:
        """Load the models in a thread, then add any vectors the index lacks.

        ``build`` first indexes the stored documents for keyword search. ``retry``
        tries again after a failed load, for example when a download has finished.
        ``on_index_changed`` runs after each change to the index.
        """
        with self._loader_lock:
            if self._closed.is_set():
                return
            if build:
                self.expect_build()
            if self.loading() and not self._loader_ending:
                self._retry_wanted |= retry  # The running loader takes it when it is done.
                return
            if retry:
                self._forget_failures()
            self._on_index_changed = on_index_changed
            self._loader_ending = False
            # A weak reference: a waiting loader must not keep a discarded engine alive.
            self._loader = threading.Thread(
                target=_load_in_background, args=(weakref.ref(self),), name="autorag-model-loader", daemon=True)
            self._loader.start()

    def expect_build(self) -> None:
        """If there are documents, the loader makes the index from now on, and nobody else does. Questions are told how far it is."""
        with self._index_lock:
            self._words_done = (0, len(self._stored.list()))
            self._loader_building = self._words_done[1] > 0

    def preparing(self) -> Preparing | None:
        """How far the new index is, or None when it stands."""
        with self._index_lock:
            if self._loader_building:
                return Preparing("words", *self._words_done)
            if self._meaning_due and self._embedder is not None and (missing := self._missing()):
                total = len(self._indexed_source_hashes)
                return Preparing("meaning", total - len({self._chunks[row][0] for row in missing}), total)
            return None

    def _prepare_words(self) -> None:
        """Put the words of all documents into a new index. Once, or again when one was deleted or replaced meanwhile."""
        try:
            if _take_load_lock(weakref.ref(self)):
                try:  # First, because it says how long a passage can be.
                    with self._model_lock:
                        self._load_embedder()
                finally:
                    LOAD_LOCK.release()
            while self._loader_building and not self._closed.is_set():
                if self._halted:
                    time.sleep(0.01)
                    continue
                with self._index_write_lock:
                    with self._mutating_index():
                        self._build_index(vectors=False)
                        self._vectors_added()
                    while self._indexed_source_hashes and (added := self._waiting()):
                        self._take_in(added, False, name_failures=True)
                self._built()
                with self._index_lock:
                    if not self._stored.list():
                        self._loader_building = False
        except BaseException:
            self._loader_building = False  # The next question tries again.
            raise

    def _words_are_in(self) -> None:
        """The end of ``_prepare_words``, under the lock. Whoever deletes a document leaves the index to the loader until then."""
        if (self._loader_building and threading.current_thread() is self._loader and self._indexed_source_hashes
                and not self._indexed_sources_changed(self._indexed_source_hashes)):
            self._loader_building, self._meaning_due = False, True

    @property
    def old_files_left(self) -> bool:
        """With masking on: something made from the stored texts could not be deleted yet."""
        return self.masks and self._files_left

    @property
    def masking_changed(self) -> bool:
        """Whether masking was turned on or off since the start."""
        return self._masking_changed_at is not None

    def _tidy_up(self) -> None:
        self._tidied()
        with self._tidy_turn:
            if self._files_left and self._tidier is None:
                self._tidier = threading.Thread(target=_tidy_again, args=(weakref.ref(self), self._closed), name="autorag-tidy", daemon=True)
                self._tidier.start()

    def _tidied(self) -> None:
        with self._tidy_turn:
            if self.tidy is None or self._closed.is_set() or self._loader_building:
                return
            try:
                self.tidy(self, self._masking_changed_at)
                self._files_left = False
            except Exception as error:
                print(f"Warning: old search files could not be deleted yet: {type(error).__name__}")
                self._files_left = True

    def _built(self) -> None:
        if self.on_built is not None:
            try:
                self.on_built()
            except Exception as error:
                print(f"Warning: the documents that could not be split were not marked: {type(error).__name__}")

    def _cut(self, doc: Document, chunker: Any, name_failures: bool) -> list[Chunk]:
        """The passages of a document. If ``on_built`` names one that can't be cut, it has none, and the others stay searchable."""
        try:
            with using_view(self):
                chunks = cut_passages(doc, chunker, self._config.chunk_size, self._fits) if doc.text.strip() else []
        except Exception as error:
            if not name_failures or self.on_built is None:
                raise
            self.unsplit[doc.id] = str(error) or type(error).__name__
            return []
        self.unsplit.pop(doc.id, None)
        return chunks

    def _split_again(self, doc_ids: Iterable[str], vectors: bool) -> bool:
        """Under the write lock: another try for documents that could not be cut before. True if the index has one more now."""
        stored = {doc_id: self._docs.get(doc_id) for doc_id in doc_ids if doc_id in self.unsplit}
        for doc_id in [doc_id for doc_id, doc in stored.items() if doc is None]:
            del self.unsplit[doc_id], stored[doc_id]
        if not stored or not self._indexed_source_hashes:
            return False
        try:
            self._take_in([Document(doc.id, doc.title, doc.text, dict(doc.metadata)) for doc in stored.values()], vectors, name_failures=True)
        except Exception as error:  # They stay marked, and the next change tries again.
            print(f"Warning: documents without passages could not be indexed: {type(error).__name__}")
        self._built()
        return any(self.has_passages(doc_id) for doc_id in stored)

    def _split_after_load(self) -> bool:
        if not self.unsplit or self._closed.is_set():
            return False
        with self._index_write_lock:
            return not self._loader_building and self._split_again(list(self.unsplit), False)

    def has_passages(self, doc_id: str) -> bool:
        with self._index_lock:
            return not self._index_building and bool(self._doc_rows(doc_id))

    def start_over(self, config: HybridConfig) -> None:
        """Take settings under which search reads other texts. Nothing of the old index is used after this, and the loader makes a new one."""
        with self._index_write_lock:
            with self._mutating_index(), self._index_lock:
                self._config = config
                self.view_ended.set()
                self.view_ended = threading.Event()
                self._masking_changed_at = time.time()
                self._reset_index_data()
                self._meaning_due = False
                self.expect_build()
            try:
                if persistence := self._get_persistence():
                    persistence.delete_index("default")
            except OSError as error:  # It was made with other settings, so no start loads it. The loader tries again.
                print(f"Warning: the old index was not deleted: {type(error).__name__}")
        self.start_loading(build=True, on_index_changed=self._on_index_changed)

    def _forget_failures(self) -> None:
        self._retry_wanted = False
        self._embedder_failed = self._reranker_failed = False
        self._model_trouble.clear()

    def _loads_again(self) -> bool:
        """Called by the loader as it ends: is there a retry that came in meanwhile?"""
        with self._loader_lock:
            if self._closed.is_set():
                self._loader_ending = True
                return False
            if self._retry_wanted:
                self._forget_failures()
                return True
            if self._halted:
                time.sleep(0.01)
            if self._loader_building or self._halted:
                return True
            self._loader_ending = True
            self._meaning_due = False
            return False

    def _index_changed(self) -> None:
        if self._on_index_changed is not None:
            self._on_index_changed()

    def close(self, seconds: float = 5.0) -> None:
        """Stop background work and let go of the models. The engine loads nothing after this.

        A model load that has begun cannot be interrupted. If it takes longer than
        ``seconds``, its thread lets go of the model when it ends.
        """
        self._closed.set()
        with self._index_lock:
            self._replacement_ids.clear()
        self.wait_for_models(seconds)
        if (tidier := self._tidier) is not None:
            tidier.join(seconds)
        if self._save_timer is not None:
            self._save_timer.cancel()
        if self._unsaved_since is not None and self._index_write_lock.acquire(timeout=seconds):
            try:
                self.save_index()
            except Exception as error:  # The next start builds what is not saved.
                print(f"Warning: the index was not saved: {type(error).__name__}")
            finally:
                self._index_write_lock.release()
        self._on_index_changed = self.tidy = self.on_built = None
        self._release_models()

    def _release_models(self) -> None:
        with self._index_lock:
            self._embedder = self._reranker = None
            self._colbert_model = self._colbert_tokenizer = None
        gc.collect()  # PyTorch models can contain reference cycles.

    def loading(self) -> bool:
        loader = self._loader
        return loader is not None and loader.is_alive()

    def wait_for_models(self, seconds: float | None = None) -> bool:
        """Wait for background loading and its vectors. True when it has finished."""
        loader = self._loader
        if loader is not None:
            loader.join(seconds)
        return not self.loading()

    def _indexed_sources_changed(self, indexed_sources: dict[str, str]) -> bool:
        """True when any document in ``indexed_sources`` was deleted or replaced."""
        if not indexed_sources:
            return False
        if len(indexed_sources) == 1:
            doc_id, digest = next(iter(indexed_sources.items()))
            doc = self._docs.get(doc_id)
            return doc is None or self.compute_content_hash(doc.text) != digest
        current = self._source_hashes(self._docs.list())
        return any(current.get(doc_id) != digest for doc_id, digest in indexed_sources.items())

    def _drop_index_if_stale(self, indexed_sources: dict[str, str]) -> bool:
        """Empty an index that holds a deleted or replaced document. The next search rebuilds it."""
        with self._index_lock:
            if not self._indexed_sources_changed(indexed_sources):
                return False
            self._reset_index_data()
            self._index_generation += 1
            self.increment_corpus_version()
            return True

    def _fits(self, text: str) -> bool:
        return self._embedder is None or fits(self._embedder, text)

    def _missing(self) -> Sequence[int]:
        """The rows without a vector."""
        rows = self._embeddings
        return self._no_vector if rows is not None and len(rows) == len(self._chunks) else range(len(self._chunks))

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    @property
    def has_embedder(self) -> bool:
        return self._embedder is not None

    def has_document(self, doc_id: str) -> bool:
        """A build records source hashes before it knows the passages."""
        with self._index_lock:
            if self._index_building or doc_id not in self._indexed_source_hashes:
                return False
            stored = self._docs.get(doc_id)
            if stored is None or self._indexed_source_hashes[doc_id] != self._source_hashes([stored])[doc_id]:
                return False
            mapped = len(self._doc_slots) + len(self._documents_without_passages)
            return mapped == len(self._indexed_source_hashes) and (
                bool(self._doc_slots.get(doc_id)) or doc_id in self._documents_without_passages)

    def documents_with_words(self, text: str) -> set[str] | None:
        """The indexed documents that hold every word of ``text``, in whatever order. None when it has no word to look up."""
        with self._index_lock:
            # A longer run of letters may have been cut in two.
            terms = {term for term in self._tokenize(text) if len(term) <= 40}
            if not terms or self._bm25 is None:
                return None
            found: set[str] | None = None
            for term in terms:
                places = self._bm25.get(term)
                holds = set() if places is None else {self._chunks[row][0] for row in places[0].tolist()}
                found = holds if found is None else found & holds
            return found

    def count_passages(self, doc_ids: set[str]) -> tuple[int, int]:
        """How many passages these documents have, and how many of them the search model has not read."""
        with self._index_lock:
            return (sum(len(self._doc_slots.get(doc_id, ())) for doc_id in doc_ids),
                    sum(self._chunks[row][0] in doc_ids for row in self._missing()))

    def index_version(self) -> str:
        """The same for the same texts, cut and read the same way, also after a restart. Never a time or a counter."""
        with self._index_lock:
            key = (self._index_generation, self.passage_revision, len(self._chunks), len(self._missing()), id(self._embeddings))
            if self._index_version_key != key:
                sources, settings = self._compute_versions(self._indexed_source_hashes)
                parts = [sources, settings, str(len(self._chunks)), str(len(self._chunks) - len(self._missing()))]
                self._index_version = hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]
                self._index_version_key = key
            return self._index_version

    def has_vectors(self, doc_id: str) -> bool:
        """False while this document is not in the index, or some of it can be found by keywords only."""
        with self._index_lock:
            if not self.has_document(doc_id):
                return False
            missing = self._missing()  # In rising order.
            return not any(
                (at := bisect_left(missing, row)) < len(missing) and missing[at] == row
                for row in self._doc_rows(doc_id))

    def unread_documents(self) -> set[str]:
        """The documents that only keywords find for now, because the search model is still reading them."""
        with self._index_lock:
            if self._index_building or self._model_state("embedding_model") not in {"indexing", "catching_up"}:
                return set()
            return {self._chunks[row][0] for row in self._missing()}

    def finish_vectors(self, on_read: Callable[[], None] | None = None) -> bool:
        """Wait for a loading model, then give every passage without a vector its own. True when the index changed.

        ``on_read`` runs each time more passages have theirs.
        """
        self._init_models()
        return self._complete_vectors(on_read)

    def _complete_vectors(self, on_read: Callable[[], None] | None = None) -> bool:
        """Give passages without a vector theirs, some at a time. Search goes on, and finds the others by keywords."""
        while not self._vectors_turn.acquire(timeout=0.2):
            if self._closed.is_set():
                return False
        try:
            self._vectors_failed = False
            return self._read_missing(on_read)
        except Exception:
            self._vectors_failed = True
            raise
        finally:
            self._vectors_turn.release()

    def _read_missing(self, on_read: Callable[[], None] | None) -> bool:
        changed, size = False, 64
        while not (self._closed.is_set() or self._halted or self._loader_building):
            with self._index_write_lock, self._index_lock:
                view_ended = self.view_ended
                embedder, missing = self._embedder, self._missing()
                if embedder is None or not missing:
                    break
                generation = self._index_generation
                rows = list(missing[:size])
                passages = [self._chunks[row] for row in rows]
                sources = {doc_id: self._indexed_source_hashes.get(doc_id) for doc_id, _ in passages}
                cut_again = self._chunked_without_embedder and (
                    self._cuts_by_meaning(embedder) or not all(fits(embedder, searched_text(self._chunks[row][1])) for row in missing))
                if self._check_sources():
                    return True
            if cut_again:
                self.build()  # This model also decides where passages end, or can't read one of them whole.
                return True
            # Encoding is outside the write lock: documents can still be added, and are searched by keywords at once.
            began = time.monotonic()
            made = self._encode_documents_cached(
                [searched_text(chunk) for _, chunk in passages],
                should_stop=lambda sources=sources, view=view_ended: view.is_set() or self._closed.is_set() or self._halted or self._indexed_sources_changed(sources),
                embedder=embedder,
            )
            took = time.monotonic() - began
            if view_ended.is_set():
                return changed
            if made is None:
                continue
            if len(made) != len(passages):
                raise ValueError("Embedding rows do not match indexed chunks")
            with self._questions_done:  # These rows can wait. A question under way would have to start again.
                self._questions_done.wait_for(lambda: not self._questions or self._closed.is_set(), WAIT_FOR_SECOND_TRY)
            if self.closed:
                return False
            with self._index_write_lock, self._no_questions(), self._mutating_index():
                with self._index_lock:
                    if self._embedder is not embedder:
                        continue
                    self._put_vectors(rows, passages, made, moved=self._index_generation != generation + 1)
                    self._embeddings_model_name = self._embedder_model_id(embedder)
                    done = not self._no_vector
                changed = True
                if done:
                    self._vectors_added()
            if done and self._persist_path:
                if self._unsaved_since is None:
                    self.save_index()
                else:
                    self._save_soon()
            if on_read is not None:
                on_read()
            size = min(size * 2, MOST_PASSAGES) if took < QUICK else max(size // 2, FEWEST_PASSAGES) if took > SLOW else size
        # A reader can finish encoding after shutdown. Checking the sources would reopen the store.
        with self._index_write_lock, self._index_lock:
            if self.closed:
                return False
            return self._check_sources() or changed

    def _check_sources(self) -> bool:
        """Check the whole snapshot only if a text could have changed since we last checked it."""
        if self._checked_revision is not None and self._last_text_change()[0] == self._text_change >= 0:
            return False
        return self._drop_index_if_stale(self._indexed_source_hashes)

    def _last_text_change(self) -> tuple[int, str | None]:
        return self._docs.last_text_change() if isinstance(self._docs, (DocumentStore, MaskedStore)) else (-1, None)

    def _put_vectors(self, rows: list[int], passages: list[tuple[str, Chunk]], made: np.ndarray, moved: bool) -> None:
        """Write the vectors of ``passages`` where these stand now: other documents may have come in between."""
        missing = self._missing()
        if moved:
            place = {id(self._chunks[row][1]): row for row in missing}
            found = [(place[id(chunk)], number) for number, (_, chunk) in enumerate(passages) if id(chunk) in place]
            rows, made = [row for row, _ in found], made[[number for _, number in found]]
        if self._embeddings is None or len(self._embeddings) != len(self._chunks):
            self._embeddings, self._vector_room = np.zeros((len(self._chunks), made.shape[1]), dtype=made.dtype), None
        elif made.dtype != self._embeddings.dtype or made.shape[1] != self._embeddings.shape[1]:
            raise ValueError("Embedding dimensions do not match existing index")
        elif self._index_shared or self._questions:
            # A trial or an in-flight question may still be scoring the old rows.
            self._embeddings, self._vector_room = self._embeddings.copy(), None
        self._embeddings[rows] = made
        given = set(rows)
        self._no_vector = [row for row in missing if row not in given]

    def _vectors_added(self) -> None:
        """Hook for engines that derive more data from the vectors."""

    def _init_models(self) -> None:
        with LOAD_LOCK, self._model_lock:
            for load in (self._load_embedder, self._load_reranker):
                if self._closed.is_set():
                    break
                load()
            if self._closed.is_set():
                self._release_models()

    def _load_embedder(self) -> None:
        """Load the configured embedder unless it is loaded. Never downloads."""
        with self._index_lock:
            model_id = self._config.embedding_model
            if not model_id or self._embedder_failed or self._embedder is not None:
                return

        loaded: Any = None
        trouble: str | None = None
        model_info = EmbeddingModelPreset.get_info(model_id)
        if model_info.get("requires_api") and is_small_service():
            trouble = "failed"  # The service that agents start sends nothing to another computer.
        elif model_info.get("requires_api"):
            vault = get_secrets_vault()
            api_key = vault.get("OPENAI_API_KEY") or ""
            base_url = os.environ.get(
                "OPENAI_BASE_URL", "https://api.openai.com/v1"
            )
            if not api_key:
                print(
                    "Error: OPENAI_API_KEY not set for API-backed embedding model."
                )
                trouble = ""
            else:
                loaded = RemoteEmbeddingClient(
                    model=model_id,
                    api_key=api_key,
                    base_url=base_url,
                )
                print(
                    f"Embedding model configured via API: {model_id} ({base_url})"
                )
        elif model_id in LIGHT_MODELS:
            try:
                loaded = load_profiled_embedder(None, model_id)
                print(f"Embedding model ready: {model_id}")
            except Exception as e:
                trouble = "missing" if _is_missing(e) else "failed"
                print(f"Warning: could not load {model_id}: {e}")
        else:
            SentenceTransformer = _get_sentence_transformer()
            if SentenceTransformer:
                try:
                    is_local = os.path.isdir(model_id)
                    location = (
                        "Local path" if is_local else "HuggingFace cache/remote"
                    )
                    print(
                        f"Loading embedding model: {model_id} ({location})..."
                    )
                    if model_id in EMBEDDING_PROFILES:
                        loaded = load_profiled_embedder(
                            SentenceTransformer, model_id, local_files_only=True)
                    else:
                        loaded = self._shared_on_cpu("embedder", SentenceTransformer, model_id)
                    print(f"Embedding model loaded successfully from {location}.")
                except Exception as e:
                    trouble = "missing" if _is_missing(e) else "failed"
                    print(f"Warning: could not load {model_id}: {e}")
            else:
                trouble = "needs_extra"
                print(
                    "Warning: sentence-transformers not installed. Dense retrieval disabled."
                )

        with self._index_lock:
            if self._closed.is_set() or self._config.embedding_model != model_id or self._embedder is not None:
                return
            if loaded is not None:
                self._embedder = loaded
            elif trouble is not None:
                self._embedder = None
                self._embedder_failed = True
                if trouble:
                    self._model_trouble["embedding_model"] = trouble

    def _load_reranker(self) -> None:
        """Load the configured reranker unless it is loaded or switched off. Never downloads."""
        with self._index_lock:
            if (
                not self._config.use_reranking
                or not self._config.reranker_model
                or self._reranker_failed
                or self._reranker is not None
            ):
                return
            model_id = self._config.reranker_model

        loaded: Any = None
        trouble: str | None = None
        CrossEncoder = None if model_id in LIGHT_MODELS else _get_cross_encoder()
        if model_id in LIGHT_MODELS:
            try:
                loaded = load_reranker(model_id)
                print(f"Reranker ready: {model_id}")
            except Exception as e:
                trouble = "missing" if _is_missing(e) else "failed"
                print(f"Warning: could not load {model_id}: {e}")
        elif CrossEncoder:
            try:
                is_local = os.path.isdir(model_id)
                location = "Local path" if is_local else "HuggingFace cache/remote"
                print(
                    f"Loading reranker model: {model_id} ({location})..."
                )
                loaded = self._shared_on_cpu("reranker", CrossEncoder, model_id)
                print(f"Reranker model loaded successfully from {location}.")
            except Exception as e:
                trouble = "missing" if _is_missing(e) else "failed"
                print(f"Warning: could not load {model_id}: {e}")
        else:
            trouble = "needs_extra"

        with self._index_lock:
            if (
                self._closed.is_set()
                or not self._config.use_reranking
                or self._config.reranker_model != model_id
                or self._reranker is not None
            ):
                return
            if loaded is not None:
                self._reranker = loaded
            elif trouble is not None:
                self._reranker = None
                self._reranker_failed = True
                self._model_trouble["reranker_model"] = trouble

    @staticmethod
    def _shared_on_cpu(kind: str, factory: Any, model_id: str) -> Any:
        """A PyTorch model on the CPU, shared by every engine that asks for the same one."""
        def load() -> Any:
            try:
                # These arguments keep the weights off the "meta" device.
                model = factory(model_id, device="cpu", local_files_only=True,
                                model_kwargs={"low_cpu_mem_usage": False, "device_map": None})
            except TypeError:
                model = factory(model_id, device="cpu", local_files_only=True)
            if getattr(model, "model_id", None) is None:
                with suppress(AttributeError, TypeError):
                    model.model_id = model_id
            return model

        return shared_model((kind, model_id, factory, "cpu"), load)

    @property
    def _docs(self) -> DocumentStore | MaskedStore:
        """What search reads. With masking on that is the masked documents, also for the vectors, the trees and the graph."""
        return self._masked if self._config.masking else self._stored

    @property
    def searched_documents(self) -> DocumentStore | MaskedStore:
        return self._docs

    @property
    def masks(self) -> bool:
        return bool(self._config.masking)

    @property
    def searched_as(self) -> str:
        """The rules that search masks by, or nothing."""
        return self._config.masking

    @property
    def vector_name(self) -> str:
        """What kept vectors of passages are filed under, also while the search model is missing."""
        return self._embedding_namespace(prompt_mode="document")

    def as_searched(self, document: Document) -> Document:
        """This stored document as search and the model read it."""
        return self._masked.view.masked(document) if self.masks else document

    def stored_hashes(self, documents: list[Document]) -> dict[str, str]:
        """The hash of the text of each stored document."""
        if not self.masks:
            return self._source_hashes(documents)
        return {document.id: self._masked.view.digest(document) for document in documents}

    def _indexed_versions(self) -> dict[str, str]:
        """The hash of the stored text that each document has in the index. One that has changed since may be missing."""
        if not self.masks:
            return self._indexed_source_hashes
        stored = self._stored.list()
        searched = self._source_hashes(self._masked.view.all_masked(stored))
        return {doc_id: digest for doc_id, digest in self.stored_hashes(stored).items()
                if searched[doc_id] == self._indexed_source_hashes.get(doc_id)}

    def _stored_digest(self, doc_id: str, digest: str) -> str:
        """The hash of the stored text of a document in the index, where ``digest`` is that of the text search reads."""
        if not self.masks:
            return digest
        stored = self._stored.get(doc_id)
        return "" if stored is None else self._masked.view.digest(stored)

    def _requires_rebuild(self, config: HybridConfig) -> bool:
        """Check if config changes require index rebuild."""
        fields = ("embedding_model", "chunking_strategy", "chunk_size", "chunk_overlap", "masking")
        return any(getattr(self._config, f) != getattr(config, f) for f in fields)

    @contextmanager
    def settings_slot(self, stops: Callable[[], bool] = lambda: False) -> Iterator[bool]:
        """Reserve the writer and model loader through apply and rollback.

        Where the change ``stops`` what is being done to the index, because it makes that useless, the work ends for it.
        If the change isn't saved in the end, the work goes on.
        """
        with ExitStack() as stack:
            for lock in (self._settings_turn, self._vectors_turn, self._index_write_lock, LOAD_LOCK):
                # Allow a short handoff between batches, never queue behind a build.
                if not lock.acquire(timeout=0.05):
                    if lock is self._settings_turn or not (self._halted or stops()):
                        yield False
                        return
                    if not self._halted:
                        self._halted = True
                        stack.callback(self._go_on)
                    if not lock.acquire(timeout=WAIT_FOR_STOP):
                        yield False
                        return
                stack.callback(lock.release)
            yield True

    def _go_on(self) -> None:
        self._halted = False
        if not self._closed.is_set() and self._missing_or_empty():
            self.start_loading(build=not self._chunks, on_index_changed=self._on_index_changed)

    def _missing_or_empty(self) -> bool:
        return bool(self._missing()) or not self._chunks and bool(self._stored.list())

    def reconfigure(self, config: HybridConfig, rebuild: bool | None = None, later: bool = False) -> bool:
        with self._mutating_index():
            return self._reconfigure(config, rebuild, later)

    def _reconfigure(self, config: HybridConfig, rebuild: bool | None = None, later: bool = False) -> bool:
        """Apply a new retrieval config and rebuild indexes if needed.

        With ``later`` the index stays as it is, because ``start_over`` or the config before comes next.
        Returns True if a rebuild was triggered.
        """
        with self._index_lock:
            previous = self._config
            previous_models = {name: getattr(self, name) for name in (
                "_embedder", "_embedder_failed", "_reranker", "_reranker_failed",
                "_colbert_model", "_colbert_tokenizer", "_colbert_failed", "_colbert_device",
            )}
            previous_trouble = dict(self._model_trouble)
            embedder_was_missing = self._embedder is None
            previous_api_key = getattr(self._embedder, "api_key", None)
            rebuild_needed = self._requires_rebuild(config)
            graph_enabled = config.graph and not previous.graph
            raptor_enabled = config.raptor and not previous.raptor

            if rebuild_needed and rebuild is False and self._chunks:
                raise _ReconfigurationRejected("Index-affecting changes require rebuilding the index")
            self._config = config
            if previous.masking != config.masking and not later:  # Nobody searches the other texts while the index is made again.
                self._reset_index_data()

            # A hosted model holds a copy of the API key, which may have been changed or removed.
            if (
                previous.embedding_model != config.embedding_model
                or EmbeddingModelPreset.get_info(config.embedding_model).get("requires_api")
            ):
                self._embedder = None
                self._embedder_failed = False
                self._model_trouble.pop("embedding_model", None)
            if (
                previous.reranker_model != config.reranker_model
                or previous.use_reranking != config.use_reranking
            ):
                self._reranker = None
                self._reranker_failed = False
                self._model_trouble.pop("reranker_model", None)
            if (
                previous.use_colbert != config.use_colbert
                or previous.colbert_model != config.colbert_model
            ):
                self._colbert_model = None
                self._colbert_tokenizer = None
                self._colbert_failed = False

        # Free a model that is being replaced before its successor loads, so a switch never
        # needs memory for both. It is loaded again if the switch fails.
        freed = [name for name in ("_embedder", "_reranker")
                 if getattr(self, name) is None and previous_models[name] is not None
                 and can_load_again(previous_models[name])]
        if freed:
            previous_models.update(dict.fromkeys(freed))
            gc.collect()

        self._init_models()
        if (previous.embedding_model != config.embedding_model
                and config.embedding_model in EMBEDDING_PROFILES
                and self._embedder is None and (self._chunks or self._docs.list())):
            # Do not discard a working collection when an optional model/runtime
            # is unavailable. The caller can install it and retry explicitly.
            with self._index_lock:
                self._config = previous
                for name, value in previous_models.items():
                    setattr(self, name, value)
                self._model_trouble = previous_trouble
            if freed:
                self._init_models()
            outcome = ("previous model restored" if "_embedder" not in freed or self._embedder is not None else
                       "the previous model could not be loaded again, so search uses keywords only")
            help_text = (f"Download it first in Settings, or run: {GET_COMMAND} {config.embedding_model}"
                         if config.embedding_model in LIGHT_MODELS else
                         f"It needs the optional PyTorch packages ({EXTRA_COMMAND}) and a download in Settings.")
            raise _ReconfigurationRejected(f"Selected embedding model could not load; {outcome} and source "
                                           f"documents retained. {help_text}")

        previous_models.clear()  # A rebuild takes long. Do not hold a replaced model meanwhile.
        if later:
            return False

        if rebuild is True or (rebuild is None and rebuild_needed):
            if not self.load_index():
                self.build()
            return True

        if graph_enabled:
            self.build()
            return True

        # A document added while the model was missing, or refused its key, has no vectors.
        model_is_back = self._embedder is not None and (
            embedder_was_missing or getattr(self._embedder, "api_key", None) != previous_api_key
        )
        if model_is_back and rebuild is not False and self._missing():
            self.build()
            return True

        if raptor_enabled and self._chunks:
            self._rebuild_trees_parallel()

        return False

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text for BM25 and sparse matching.

        Splits on non-alphanumeric boundaries so punctuation does not stay
        attached to terms. Without this, a query like "What is AutoRAG?"
        tokenizes the final term as "autorag?" and fails to match the indexed
        corpus token "autorag", which silently breaks BM25/sparse retrieval
        when dense (sentence-transformers) retrieval is unavailable. The same
        tokenizer is used for both corpus indexing and query parsing, so
        normalizing here keeps the two sides aligned.
        """
        return words(text)

    def _lexical_query_tokens(self, query: str) -> list[str]:
        return question_words(query)

    def _tokenize_terms(self, text: str) -> list[str]:
        """Tokenize text into alphanumeric terms for scoring boosts."""
        return words(text)

    def _parse_timestamp(self, value: str) -> datetime | None:
        """Parse common timestamp formats into timezone-aware UTC datetime."""
        if not value:
            return None
        raw = value.strip()
        if not raw:
            return None
        # Epoch seconds or milliseconds
        if re.fullmatch(r"\d{10,}", raw):
            try:
                epoch = int(raw)
                if len(raw) > 10:
                    epoch = int(epoch / 1000)
                return datetime.fromtimestamp(epoch, tz=UTC)
            except Exception:
                return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed.astimezone(UTC)
        except Exception:
            return None

    def _extract_doc_timestamp(self, metadata: dict[str, str]) -> datetime | None:
        """Extract the most recent timestamp from document metadata."""
        if not metadata:
            return None
        keys = (
            "updated_at",
            "published_at",
            "created_at",
            "uploaded_at",
            "processed_at",
            "timestamp",
            "date",
        )
        best: datetime | None = None
        for key in keys:
            value = metadata.get(key)
            if not value:
                continue
            parsed = self._parse_timestamp(value)
            if parsed and (best is None or parsed > best):
                best = parsed
        return best

    def _doc_rows(self, doc_id: str) -> list[int]:
        return self._bm25.rows(self._doc_slots.get(doc_id, ())) if self._bm25 else []

    @property
    def _doc_chunk_indices(self) -> dict[str, list[int]]:
        """Current passage numbers by document, in the same order as get_chunk_records."""
        return {doc_id: self._doc_rows(doc_id) for doc_id in self._doc_slots}

    def _describe_documents(self, docs: Iterable[Document], start: int = 0, stop: int | None = None) -> None:
        """Keep the title and heading words of ``docs``, whose passages begin at ``start``."""
        self.passage_revision += 1
        places: dict[str, dict[int, int]] = {}
        for idx in range(start, len(self._chunks) if stop is None else stop):
            doc_id, chunk = self._chunks[idx]
            slot = self._bm25.slot(idx)
            self._doc_slots.setdefault(doc_id, []).append(slot)
            places.setdefault(doc_id, {})[chunk.index] = slot
        for doc in docs:
            if doc.id not in self._doc_slots:
                self._documents_without_passages.add(doc.id)
            if doc.title:
                self._doc_title_tokens[doc.id] = set(self._tokenize_terms(doc.title))
                for term in self._doc_title_tokens[doc.id]:
                    self._title_term_doc_ids.setdefault(term, []).append(doc.id)
            headings: dict[int, set[str]] = {}
            tree = self._trees.get(doc.id)
            for node in tree.nodes.values() if tree is not None else ():
                if not node.chunk_ids:
                    continue
                words = {word for heading in (node, *tree.get_ancestors(node.id))
                         for word in self._tokenize_terms(heading.title)}
                for chunk_id in node.chunk_ids if words else ():
                    with suppress(ValueError, KeyError):
                        headings.setdefault(places[doc.id][int(chunk_id)], set()).update(words)
            for idx, words in headings.items():
                self._chunk_heading_tokens[idx] = words
                for term in words:
                    self._heading_term_chunk_indices.setdefault(term, []).append(idx)

    def _forget_descriptions(self) -> None:
        self.passage_revision += 1
        self._documents_without_passages = set()
        self._doc_title_tokens, self._title_term_doc_ids = {}, {}
        self._doc_slots, self._chunk_heading_tokens, self._heading_term_chunk_indices = {}, {}, {}

    def _normalize_routing_params(
        self, routing_params: dict[str, Any] | None
    ) -> dict[str, float]:
        """Normalize per-query routing params and merge with defaults."""
        params = dict(routing_params or {})
        has_explicit_weights = "dense_weight" in params or "sparse_weight" in params
        if not has_explicit_weights:
            dense_w, sparse_w = AutoHybridWeights.compute_weights(
                query=str(params.get("query", "")),
                base_dense=self._config.dense_weight,
                base_sparse=self._config.sparse_weight,
            )
            params["dense_weight"] = dense_w
            params["sparse_weight"] = sparse_w

        sparse_weight = float(
            params.get("sparse_weight", self._config.sparse_weight) or 0.0
        )
        dense_weight = float(
            params.get("dense_weight", self._config.dense_weight) or 0.0
        )
        if "dense_weight" not in params and "sparse_weight" in params:
            dense_weight = max(0.0, 1.0 - sparse_weight)
        total = dense_weight + sparse_weight
        if total > 0:
            dense_weight /= total
            sparse_weight /= total
        literal_weight = float(
            params.get("literal_weight", max(0.2, min(0.6, sparse_weight)))
        )
        return {
            "dense_weight": dense_weight,
            "sparse_weight": sparse_weight,
            "literal_weight": literal_weight,
            "diversity": float(params.get("diversity", self._config.diversity) or 0.0),
            "title_boost": float(
                params.get("title_boost", self._config.title_boost) or 0.0
            ),
            "heading_boost": float(
                params.get("heading_boost", self._config.heading_boost) or 0.0
            ),
            "proximity_weight": float(
                params.get("proximity_weight", self._config.proximity_weight) or 0.0
            ),
            "recency_weight": float(
                params.get("recency_weight", self._config.recency_weight) or 0.0
            ),
            "recency_half_life_days": float(
                params.get(
                    "recency_half_life_days", self._config.recency_half_life_days
                )
                or 1.0
            ),
        }

    def _field_boost(
        self,
        idx: int,
        query_terms: set[str],
        title_boost: float,
        heading_boost: float,
        *,
        chunks: list[tuple[str, Chunk]] | None = None,
        doc_title_tokens: dict[str, set[str]] | None = None,
        chunk_heading_tokens: dict[int, set[str]] | None = None,
    ) -> float:
        """Compute field-aware boost for title and heading matches."""
        if not query_terms:
            return 0.0
        chunk_list = self._chunks if chunks is None else chunks
        title_map = self._doc_title_tokens if doc_title_tokens is None else doc_title_tokens
        heading_map = (
            self._chunk_heading_tokens
            if chunk_heading_tokens is None
            else chunk_heading_tokens
        )
        doc_id = chunk_list[idx][0] if idx < len(chunk_list) else ""
        title_terms = title_map.get(doc_id)
        heading_terms = heading_map.get(self._bm25.slot(idx) if chunk_heading_tokens is None and self._bm25 else idx)
        title_hits = len(query_terms & title_terms) if title_terms else 0
        heading_hits = len(query_terms & heading_terms) if heading_terms else 0
        return (title_hits * title_boost) + (heading_hits * heading_boost)

    def _term_proximity(
        self,
        query_terms: set[str],
        chunk_terms: list[str],
    ) -> float:
        """Compute a proximity score based on minimal term window."""
        if len(query_terms) < 2 or not chunk_terms:
            return 0.0
        positions: list[tuple[int, str]] = []
        for idx, term in enumerate(chunk_terms):
            if term in query_terms:
                positions.append((idx, term))
        if len(positions) < 2:
            return 0.0
        positions.sort()
        needed = set(query_terms)
        counts: dict[str, int] = {}
        covered = 0
        left = 0
        best_window: int | None = None
        for right, (_, term) in enumerate(positions):
            if counts.get(term, 0) == 0:
                covered += 1
            counts[term] = counts.get(term, 0) + 1
            while covered == len(needed) and left <= right:
                window_size = positions[right][0] - positions[left][0] + 1
                if best_window is None or window_size < best_window:
                    best_window = window_size
                left_term = positions[left][1]
                counts[left_term] -= 1
                if counts[left_term] == 0:
                    covered -= 1
                left += 1
        if best_window is None:
            return 0.0
        return 1.0 / (1.0 + float(best_window))

    def _apply_recency_boost(
        self,
        results: list[tuple[int, float]],
        recency_weight: float,
        half_life_days: float,
    ) -> list[tuple[int, float]]:
        """Apply sign-safe recency prior to result scores."""
        if recency_weight <= 0 or half_life_days <= 0:
            return results
        now = datetime.now(UTC)
        with self._index_lock:
            chunks = self._chunks
            ids = {chunks[idx][0] for idx, _ in results if 0 <= idx < len(chunks)}
        # Processing status can change the date without changing a single passage.
        doc_timestamps = {key: self._extract_doc_timestamp(doc.metadata)
                          for key, doc in self._fetch_documents_by_id(ids).items()}
        adjusted: list[tuple[int, float]] = []
        for idx, score in results:
            doc_id = chunks[idx][0] if idx < len(chunks) else ""
            ts = doc_timestamps.get(doc_id)
            if not ts:
                adjusted.append((idx, score))
                continue
            age_days = max(0.0, (now - ts).total_seconds() / 86400.0)
            decay = math.exp(-math.log(2) * age_days / half_life_days)
            boost = recency_weight * decay
            if score == 0.0:
                boosted = boost * 0.01
            else:
                boosted = score + abs(score) * boost
            adjusted.append((idx, boosted))
        return adjusted

    def _apply_diversity_rerank(
        self,
        candidates: list[tuple[int, float]],
        top_k: int,
        diversity: float,
    ) -> list[tuple[int, float]]:
        """Apply MMR (Maximal Marginal Relevance) diversity rerank.

        Uses precomputed normalized embedding cosine similarity when available,
        falling back to token Jaccard similarity only when embeddings are
        absent (using ``None`` rather than ``-1.0`` as the missing sentinel so
        valid negative cosine similarities are preserved).
        """
        if diversity <= 0 or len(candidates) <= 1:
            return candidates[:top_k]
        pool = candidates[: max(top_k * 4, top_k)]
        # RRF scores, BM25 scores, and cross-encoder logits have different
        # scales. Normalize only the MMR objective, preserving returned scores.
        low = min(score for _, score in pool)
        high = max(score for _, score in pool)
        relevance = {
            idx: (score - low) / (high - low) if high > low else 1.0
            for idx, score in pool
        }

        with self._index_lock:
            chunks = self._chunks
            embeddings = self._embeddings
            cached_norms = (
                self._embedding_norms
                if self._embedding_norms_key == (self._index_generation, id(embeddings))
                else None
            )

        # Precompute unit-normalized vectors once outside the lock and loop.
        norm_vecs: dict[int, np.ndarray | None] = {}
        if embeddings is not None:
            valid_pool = [idx for idx, _ in pool if 0 <= idx < len(embeddings)]
            if valid_pool:
                sub = np.asarray(embeddings[valid_pool], dtype=np.float32)
                if cached_norms is not None and len(cached_norms) == len(embeddings):
                    norms = np.asarray(cached_norms[valid_pool], dtype=np.float32)
                else:
                    norms = np.linalg.norm(sub, axis=1)
                for pos, idx in enumerate(valid_pool):
                    n = float(norms[pos])
                    if np.isfinite(n) and n > 0.0:
                        norm_vecs[idx] = sub[pos] / n  # The others are compared by their words.

        token_cache: dict[int, set[str]] = {}

        def tokens_for(idx: int) -> set[str]:
            cached = token_cache.get(idx)
            if cached is not None:
                return cached
            if idx < 0 or idx >= len(chunks):
                token_cache[idx] = set()
                return token_cache[idx]
            _, chunk = chunks[idx]
            token_cache[idx] = set(self._tokenize_terms(chunk.text))
            return token_cache[idx]

        def pair_similarity(idx_a: int, idx_b: int) -> float:
            vec_a = norm_vecs.get(idx_a)
            vec_b = norm_vecs.get(idx_b)
            if vec_a is not None and vec_b is not None:
                return float(np.dot(vec_a, vec_b))
            toks_a = tokens_for(idx_a)
            toks_b = tokens_for(idx_b)
            if not toks_a or not toks_b:
                return 0.0
            union = len(toks_a | toks_b)
            return len(toks_a & toks_b) / union if union else 0.0

        selected: list[tuple[int, float]] = []
        remaining = list(pool)
        # Incrementally track max similarity to the selected set: O(k * |pool|).
        max_sims: dict[int, float | None] = {idx: None for idx, _ in remaining}
        rel_weight = 1.0 - diversity

        while remaining and len(selected) < top_k:
            best_pos = -1
            best_score: float | None = None
            for pos, (idx, _) in enumerate(remaining):
                sim_val = max_sims[idx]
                max_sim = 0.0 if sim_val is None else sim_val
                mmr_score = (rel_weight * relevance[idx]) - (diversity * max_sim)
                if best_score is None or mmr_score > best_score:
                    best_score = mmr_score
                    best_pos = pos
            if best_pos < 0:
                break
            chosen = remaining.pop(best_pos)
            selected.append(chosen)
            if not remaining or len(selected) >= top_k:
                break

            chosen_idx = chosen[0]
            chosen_vec = norm_vecs.get(chosen_idx)
            if chosen_vec is not None:
                emb_positions: list[int] = []
                emb_rows: list[np.ndarray] = []
                fallback_indices: list[int] = []
                for idx, _ in remaining:
                    vec = norm_vecs.get(idx)
                    if vec is not None:
                        emb_positions.append(idx)
                        emb_rows.append(vec)
                    else:
                        fallback_indices.append(idx)
                if emb_rows:
                    sims = np.asarray(emb_rows, dtype=np.float32) @ chosen_vec
                    for idx, sim_f in zip(emb_positions, sims.tolist(), strict=False):
                        prev = max_sims[idx]
                        max_sims[idx] = sim_f if prev is None else max(prev, sim_f)
                for idx in fallback_indices:
                    sim_f = pair_similarity(idx, chosen_idx)
                    prev = max_sims[idx]
                    max_sims[idx] = sim_f if prev is None else max(prev, sim_f)
            else:
                for idx, _ in remaining:
                    sim_f = pair_similarity(idx, chosen_idx)
                    prev = max_sims[idx]
                    max_sims[idx] = sim_f if prev is None else max(prev, sim_f)

        return selected

    def model_status(self) -> dict[str, bool]:
        """Return availability of dense and rerank models."""
        return {
            "dense_enabled": self._embedder is not None,
            "reranker_enabled": self._reranker is not None
            and self._config.use_reranking,
        }

    # =========================================================================
    # Corpus Version Management (Guarantee G3: Cache never stale)
    # =========================================================================

    def get_corpus_version(self) -> str:
        """Return current corpus version as string.

        Used in cache keys to ensure stale results are never returned
        after corpus changes.
        """
        with self._index_lock:
            if self._index_building:
                return f"updating:{self._index_generation}"
            # The store revision also changes before asynchronous indexing
            # starts, and survives restarts unlike the in-memory counter.
            # An answer found while a model is absent must not be reused once it
            # is there, so each such state has a version of its own.
            absent = ""
            if self._config.embedding_model and (self._embedder is None or self._embeddings is None):
                absent += ":no-vectors"
            if self._config.use_reranking and self._config.reranker_model and self._reranker is None:
                absent += ":no-reranker"
            return f"{self._docs.get_revision()}:{self._corpus_version_counter}{absent}"

    def increment_corpus_version(self) -> int:
        """Increment corpus version counter on any corpus change.

        Called on document ingest, delete, or re-chunk operations.
        Returns the new version number.
        """
        self._corpus_version_counter += 1
        # Also invalidate hash-based version since corpus changed
        self._corpus_version = ""
        return self._corpus_version_counter

    def get_retrieval_mode_flags(self) -> int:
        """Get current retrieval mode as bitmask for cache keys.

        Returns an integer bitmask indicating which retrieval modes are enabled.
        Used in cache keys to prevent stale hits when modes are toggled.
        """
        from .cache import RetrievalMode

        return int(
            RetrievalMode.from_config(
                raptor=self._config.raptor,
                graph=self._config.graph,
                rerank=self._config.use_reranking,
                colbert=self._config.use_colbert,
            )
        )

    def compute_content_hash(self, text: str) -> str:
        """Compute SHA-256 hash of document content for change detection.

        Used by incremental ingestion to skip re-processing unchanged docs.
        """
        import hashlib

        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def is_doc_changed(self, doc_id: str, content_hash: str) -> bool:
        """Check if document content has changed since last indexing.

        Args:
            doc_id: The document identifier
            content_hash: Hash of current document content

        Returns:
            True if document is new or changed, False if unchanged
        """
        existing_hash = self._doc_content_hashes.get(doc_id)
        return existing_hash != content_hash

    def register_doc_hash(self, doc_id: str, content_hash: str) -> None:
        """Register document content hash after successful indexing."""
        self._doc_content_hashes[doc_id] = content_hash

    def indexed_by_older_version(self) -> bool:
        """True when a rebuild would cut some of the texts better than the index has them."""
        with self._index_lock:
            # A passage from the very start of a text that begins with added lines has them in it.
            starts = [doc_id for doc_id, chunk in self._chunks
                      if chunk.start_char == 0 and chunk.text.startswith(("Document: ", "[Document: "))]
        return any(doc is not None and added_lines(doc) for doc in map(self._docs.get, starts))

    def rebuild_seconds(self) -> float | None:
        """About how long a rebuild takes here, from the time the search model needs for a few passages. None when unknown.

        A search model behind an API is not asked: that would send text out, and cost money, only for an estimate.
        """
        with self._index_lock:
            view = self.view_ended
            embedder, texts = self._embedder, [chunk.text for _, chunk in self._chunks]
        if embedder is None or isinstance(embedder, RemoteEmbeddingClient) or not texts:
            return None
        sample = texts[::max(1, len(texts) // 8)][:8]
        try:
            check_view(view)
            embedder.encode(sample[:1])  # The first call after a start is slower.
            started = time.perf_counter()
            check_view(view)
            embedder.encode(sample)
        except Exception:
            return None
        letters = sum(len(doc.text) for doc in self._docs.list())
        return (time.perf_counter() - started) * letters / max(1, sum(map(len, sample)))

    def clear_cache(self, include_disk: bool = True) -> bool:
        with self._mutating_index():
            return self._clear_cache(include_disk)

    def _clear_cache(self, include_disk: bool = True) -> bool:
        """Clear all cached indexes and reset to fresh state.

        Args:
            include_disk: If True, also delete persisted index files on disk.

        Returns:
            True if cache was cleared successfully.
        """
        if include_disk:
            persistence = self._get_persistence()
            if persistence:
                try:
                    persistence.delete_index("default")
                    print("HybridRetrievalEngine: Cleared disk cache")
                except Exception as e:
                    print(f"HybridRetrievalEngine: Failed to clear disk cache: {e}")
            if self._persist_path is not None:
                try:
                    from .persistence import get_disk_embedding_cache

                    get_disk_embedding_cache().clear()
                except Exception as e:
                    print(f"HybridRetrievalEngine: Failed to clear disk embedding cache: {e}")

        with self._index_lock:
            self._reset_index_data()

        print("HybridRetrievalEngine: Cache cleared")
        return True

    def build(
        self,
        on_progress: Callable[[str, int, int, str | None], None] | None = None,
        vectors: bool = True,
    ) -> None:
        # Serialize mutations and mark both boundaries. Queries may run while
        # an index is being built, but must never reuse its old ordinal scores.
        if self._loader_building:
            return  # The loader reads the documents as they are now, and starts again when one was deleted.
        with self._index_write_lock:
            unsplit = list(self.unsplit)
            if on_progress is not None or not self._apply_deletion(vectors):
                unsplit = []  # This tries all of them.
                with self._no_questions() if not vectors else nullcontext(), self._mutating_index():
                    self._build_index(on_progress, vectors or not self._words_first())
                    self._vectors_added()
            while self._indexed_source_hashes and (added := self._waiting()):
                self._take_in(added, vectors or not self._words_first(), name_failures=True)
            self._split_again(unsplit, vectors or not self._words_first())
        self._built()

    def _apply_deletion(self, vectors: bool) -> bool:
        """Keep the index when the only change since the last build is one missing document."""
        if (not self._bm25 or self._index_mutation_depth or self._config.graph
                or (vectors and self._embedder is not None and self._missing())):
            return False
        revision = self._docs.get_revision()
        change, doc_id = self._last_text_change()
        if (self._checked_revision is None or change != self._text_change + 1 or not doc_id
                or len(self._indexed_source_hashes) <= 1 or doc_id not in self._indexed_source_hashes
                or self._docs.get(doc_id) is not None):
            return False
        with self._no_questions(wait=not self._words_first()) if not vectors else nullcontext(), self._mutating_index():
            with self._index_lock:
                self._checked_revision = revision
                self._text_change = change
                del self._indexed_source_hashes[doc_id]
                self._digests.pop(doc_id, None)
                self._splice(doc_id, [], [], None, {})
            self._documents_changed({doc_id})
        if self._persist_path:
            self._save_soon()
        return True

    def _build_index(
        self,
        on_progress: Callable[[str, int, int, str | None], None] | None = None,
        vectors: bool = True,
    ) -> None:
        """Build the retrieval index from all documents.

        Args:
            on_progress: Optional callback (stage, current, total) for progress updates.
                        stage: Name of current processing stage
                        current: Current item being processed (0-indexed)
                        total: Total items to process
        """
        # Read before the documents are. A delete or a screening change after
        # this point moves it, and the graph build below then sends no more
        # of this snapshot's text to a model and keeps no graph.
        graph_screener = self._graph_source_screener()
        snapshot_revision = graph_screener.screening_revision()
        snapshot_policy = graph_screener.policy()
        if not self._mask_all():
            return
        text_change = self._last_text_change()[0]

        def snapshot_is_current() -> bool:
            return not graph_screener.screening_moved(snapshot_revision, snapshot_policy)

        docs = [Document(doc.id, doc.title, doc.text, dict(doc.metadata)) for doc in self._docs.list()]

        def snapshot_stopped() -> bool:
            """Stop when a document this build read is gone or has other text (#209).

            An added document or a trust change does not stop it. The delete
            or replace that stopped it runs its own rebuild.
            """
            if len(self._still_stored(docs)) == len(docs) and not self._stops_now:
                return False
            with self._index_lock:
                self._reset_index_data()
            print("HybridRetrievalEngine: the documents or settings changed during the build; the build stopped")
            emit("build_stopped", 0, len(docs))
            return True

        with self._index_lock:
            self._reset_index_data()
            self._indexed_source_hashes = self._source_hashes(docs)
        # The saved files hold the text of the index being replaced, including
        # documents deleted since. Remove them first: an empty corpus saves
        # nothing, and a build without a graph or trees does not overwrite
        # the old graph and tree files.
        self._delete_saved()
        print(f"HybridRetrievalEngine: Building index for {len(docs)} documents...")

        def emit(stage: str, current: int, total: int) -> None:
            if on_progress:
                on_progress(stage, current, total)

        emit("loading_documents", 0, len(docs))

        if not docs:
            print("HybridRetrievalEngine: No documents found in store.")
            self._chunks = []
            self._embeddings = None
            self._bm25 = None
            return

        chunker = get_chunker(
            strategy=self._config.chunking_strategy,
            embedder=self._embedder,
            target_size=self._config.chunk_size,
            overlap=self._config.chunk_overlap,
        )

        self._chunks = []
        corpus_texts: list[str] = []
        tokenized: list[list[str]] = []

        for idx, doc in enumerate(docs):
            emit("chunking_documents", idx, len(docs))
            self._words_done = ((len(docs) + idx) // 2 if self.masks else idx, len(docs))
            # The semantic chunker sends the text to the embedder.
            if snapshot_stopped():
                return
            if not doc.text.strip():
                print(f"HybridRetrievalEngine: Skipping empty document: {doc.title}")
                continue

            chunks = self._cut(doc, chunker, name_failures=True)
            print(
                f"HybridRetrievalEngine: Processing '{doc.title}' -> {len(chunks)} chunks"
            )
            for chunk in chunks:
                self._chunks.append((doc.id, chunk))
                corpus_texts.append(searched_text(chunk))
                tokenized.append(self._tokenize(corpus_texts[-1]))

        self._chunked_without_embedder = self._embedder is None
        emit("chunking_documents", len(docs), len(docs))

        if not corpus_texts:
            self._describe_documents(docs)
            print(
                "HybridRetrievalEngine: No text chunks generated (all docs might be empty)."
            )
            return

        # Build dense embeddings with batching and disk cache reuse
        embedder = self._embedder
        if embedder:
            stopped = False

            def _check_build_stopped() -> bool:
                nonlocal stopped
                if snapshot_stopped():
                    stopped = True
                    return True
                return False

            try:
                if vectors:
                    embeddings, no_vector = self._encode_documents_cached(
                        corpus_texts,
                        batch_size=64,
                        on_batch=lambda done, total: emit("embedding_chunks", done, total),
                        should_stop=_check_build_stopped,
                        embedder=embedder,
                    ), []
                else:
                    embeddings, no_vector = self._stored_vectors(corpus_texts, embedder)
                if stopped:
                    return
                self._embeddings, self._no_vector = embeddings, no_vector
                self._embeddings_model_name = self._embedder_model_id(embedder)
            except Exception as e:
                print(f"Warning: Embedding failed: {e}")
                self._vectors_failed = True
                self._embeddings = None
                self._embeddings_model_name = ""

        emit("building_sparse_index", 0, 1)

        self._tokenized_corpus = tokenized

        self._bm25 = WordIndex(self._tokenized_corpus)

        emit("building_sparse_index", 1, 1)

        if (
            self._config.raptor
            or self._config.chunking_strategy != ChunkingStrategy.FIXED
        ):
            if snapshot_stopped():
                return
            self._rebuild_trees_parallel(on_progress=on_progress, docs=docs)

        def graph_is_wanted() -> bool:
            """False when a changed document or setting waits for this build. The graph is made again or dropped then."""
            nonlocal text_change
            if self._stops_now:
                return False
            change = self._last_text_change()[0]
            if change != text_change:
                if self._source_hashes(self._docs.list()) != self._indexed_source_hashes:
                    return False
                text_change = change
            return snapshot_is_current()

        # Build GraphRAG if enabled (restricted to max chunks for build time)
        def add_graph() -> None:
            emit("building_knowledge_graph", 0, 1)
            try:
                # Use a background loop for async GraphRAG building if we're in a sync context
                from .gatherer import EvidenceChunk
                from .graph_rag import GraphRAG
                from .providers import ProviderFactory

                # We need a provider for building. Default to OpenAI if not fixed.
                # In JR-AutoRAG, Orchestrator usually provides this, but here we try factory.
                factory = ProviderFactory()
                provider = factory.get_default_provider()  # Simplified for build phase

                if provider:
                    # Built aside and published only if the snapshot is still
                    # current when the build ends.
                    graph = GraphRAG()
                    max_graph_chunks = 100  # Safety limit for build phase
                    evidence = [
                        EvidenceChunk(
                            id=f"{did}-{c.index}", title=did, snippet=c.text, score=1.0, doc_id=did
                        )
                        for did, c in self._chunks
                    ]
                    # Withheld documents never reach graph extraction.
                    from .source_screening import outside_request_report

                    with outside_request_report():
                        evidence = graph_screener.screen_chunks(evidence)[:max_graph_chunks]

                    async def build_g():
                        # Checked before every model call: a document deleted
                        # while this build runs is in its snapshot.
                        await graph.build_from_chunks(evidence, provider, should_continue=graph_is_wanted)
                        if not graph_is_wanted():
                            return
                        graph.detect_communities()
                        await graph.summarize_communities(provider, should_continue=graph_is_wanted)
                        if graph_is_wanted():
                            with self._index_lock:
                                self._graph_rag = graph
                                self._graph_ready = True
                                self.increment_corpus_version()
                        else:
                            print("HybridRetrievalEngine: documents or screening changed during the graph build; "
                                  "the graph was not kept")

                    try:
                        try:
                            asyncio.get_running_loop()
                        except RuntimeError:
                            # A question that started this build goes on without the graph.
                            search = question_search.set(None)
                            try:
                                asyncio.run(build_g())
                            finally:
                                question_search.reset(search)
                        else:
                            graph.pauses = False  # The questions of this event loop wait until the build is done.
                            error: Exception | None = None
                            done = threading.Event()

                            def runner():
                                nonlocal error
                                try:
                                    asyncio.run(build_g())
                                except Exception as exc:
                                    error = exc
                                finally:
                                    done.set()

                            thread = threading.Thread(
                                target=runner,
                                name="autorag-graph-build",
                                daemon=True,
                            )
                            thread.start()
                            done.wait()
                            if error:
                                raise error
                    except Exception as e:
                        print(f"Warning: GraphRAG building async execution failed: {e}")
                        self._graph_failed = True
            except Exception as e:
                print(f"Warning: GraphRAG indexing failed: {e}")
                self._graph_failed = True
            emit("building_knowledge_graph", 1, 1)
            save()

        emit("building_metadata_cache", 0, 1)

        self._describe_documents(docs)

        emit("building_metadata_cache", 1, 1)

        def save() -> None:
            if self._persist_path and self._chunks:
                emit("saving_index", 0, 1)
                self.save_index()
                emit("saving_index", 1, 1)

        if (self._config.graph or self._persist_path) and snapshot_stopped():
            return
        if self._config.graph:
            self._graph_step = add_graph
        else:
            save()

    @property
    def _stops_now(self) -> bool:
        return self.view_ended.is_set() or self._halted or self._closed.is_set() and threading.current_thread() is self._loader

    def _mask_all(self) -> bool:
        """Mask the documents before the index is made from them, which is half of the work. False when that was stopped."""
        documents = self._stored.list() if self.masks else []
        for number, document in enumerate(documents):
            if self._stops_now:
                with self._index_lock:
                    self._reset_index_data()
                return False
            self._words_done = (number // 2, len(documents))
            self._masked.view.masked(document)
        return True

    @property
    def can_publish_words(self) -> bool:
        """Whether an upload can publish its passages before encoding them."""
        return self._words_first()

    def publish_replacement(self, doc: Document, *, inline: bool) -> bool:
        """Only the background worker can wait out a long build."""
        if not self._index_write_lock.acquire(timeout=2 if inline else -1):
            return False
        try:
            if self.closed:
                return True  # The next start indexes anything stored while we waited.
            if self._words_first():
                self.index_documents([doc], vectors=False)
                return True
        finally:
            self._index_write_lock.release()

        # A model loaded while we waited. It decides where passages end, outside the request.
        if inline:
            return False
        self.index_documents([doc], vectors=False)
        return True

    def _words_first(self) -> bool:
        """True when a document can be searched by keywords before the search model has read it."""
        return self._embedder is None or not self._cuts_by_meaning(self._embedder)

    def _cuts_by_meaning(self, embedder: Any) -> bool:
        """True when the search model decides where passages end."""
        return (self._config.chunking_strategy == ChunkingStrategy.SEMANTIC
                and getattr(embedder, "supports_semantic_chunking", True) is not False)

    def index_documents(self, docs: list[Document], vectors: bool = True) -> None:
        """Index new and replaced documents, and any other stored document that is not in the index as it is stored.

        With ``vectors=False`` they can be searched by keywords after this, and ``finish_vectors`` does the rest.
        """
        if not docs:
            return
        vectors = vectors or not self._words_first()
        if vectors:
            # Wait for a loading model here, not while others wait for the write lock.
            self._init_models()
            vectors = not (self.loading() and self._words_first())  # The loader reads what has no vector yet.
        with self._index_write_lock:
            docs = [self.as_searched(doc) for doc in docs]
            if self._loader_building and not self._indexed_source_hashes:
                return  # The build that is about to start reads the store, with these documents.
            waiting = self._waiting(docs)
            unsplit = self.unsplit.keys() - {doc.id for doc in waiting}
            while waiting:
                try:
                    self._take_in(waiting, vectors)
                except BaseException:
                    self._drop_index_if_stale(self._indexed_source_hashes)
                    raise
                # Nothing is left after a delete or a replacement came in between: the next build starts over.
                waiting = self._waiting() if self._indexed_source_hashes else []
            if unsplit:
                self._split_again(unsplit, vectors)

    def _waiting(self, docs: Iterable[Document] = ()) -> list[Document]:
        """Stored documents to index, in stored order: new, replaced, or one of ``docs`` and still as given there."""
        revision = self._docs.get_revision()
        if not docs and revision == self._checked_revision:
            return []
        given = {doc.id: doc.text for doc in docs}
        change, changed_id = self._last_text_change()
        indexed = self._indexed_source_hashes
        if (self._checked_revision is not None and change == self._text_change + 1 and changed_id in indexed
                and given.keys() == {changed_id} and (doc := self._docs.get(changed_id)) is not None):
            self._text_change, self._checked_revision = change, revision
            return [Document(doc.id, doc.title, doc.text, dict(doc.metadata))]
        stored, digests = self._docs.list(), self._digests
        # Most texts are the ones seen last time. Only the others are hashed.
        odd = [doc for doc in stored if doc.id in given or (seen := digests.get(doc.id)) is None
               or seen[0] is not doc.text or indexed.get(doc.id) != seen[1]]
        hashes = self._source_hashes(odd)
        new = sum(doc.id not in indexed for doc in odd)
        replaced = any(indexed.get(doc.id, hashes[doc.id]) != hashes[doc.id] for doc in odd)
        self._checked_revision = None if replaced or len(indexed) != len(stored) - new else revision
        self._text_change = change
        return [Document(doc.id, doc.title, doc.text, dict(doc.metadata)) for doc in odd
                if indexed.get(doc.id) != hashes[doc.id] or given.get(doc.id) == doc.text]

    def _take_in(self, docs: list[Document], with_vectors: bool = True, name_failures: bool = False) -> None:
        """Put these documents into the index, in the place a full build gives them.

        Reading and embedding them comes first. Search goes on with the index as it was meanwhile.
        """
        first = not self._indexed_source_hashes
        chunker = get_chunker(
            strategy=self._config.chunking_strategy,
            embedder=self._embedder,
            target_size=self._config.chunk_size,
            overlap=self._config.chunk_overlap,
        )
        cut: dict[str, list[tuple[str, Chunk]]] = {}
        for doc in docs:
            # A semantic chunker sends the text to the embedder, so not that of a document deleted meanwhile (#209).
            stored = self._docs.get(doc.id)
            if stored is not None and stored.text == doc.text:
                cut[doc.id] = [(doc.id, chunk) for chunk in self._cut(doc, chunker, name_failures)]
        docs = [doc for doc in docs if doc.id in cut and not self._failed_again(doc) and not self._same_as_indexed(doc, cut[doc.id], with_vectors)]
        if not docs:
            self._drop_index_if_stale(self._indexed_source_hashes)
            return

        ids = {doc.id for doc in docs}
        replaced = ids & self._indexed_source_hashes.keys()
        passages = [passage for doc in docs for passage in cut[doc.id]]
        words = [self._tokenize(searched_text(chunk)) for _, chunk in passages]
        splice = (len(ids) == 1 and bool(replaced) and self._bm25 is not None
                  and (self._embeddings is None or len(self._embeddings) == len(self._chunks))
                  and (not with_vectors or self._embedder is None or self._embeddings is not None))
        if splice:
            vectors = self._vectors_with(passages, docs, []) if with_vectors else None
        else:
            kept = [row for row, (doc_id, _) in enumerate(self._chunks) if doc_id not in ids] if replaced else None
            vectors, no_vector = (self._vectors_with(passages, docs, kept), []) if with_vectors else self._room_for(passages, kept)
        if self._docs.get_revision() != self._checked_revision and len(self._still_stored(docs)) != len(docs):
            # Deleted or replaced while it was read. It has to go from the index too, if that holds an earlier text.
            self._drop_index_if_stale(self._indexed_source_hashes)
            return

        trees = {}
        if self._config.raptor or self._config.chunking_strategy != ChunkingStrategy.FIXED:
            from .hierarchy import HierarchyBuilder

            builder = HierarchyBuilder()
            for doc in docs:
                if doc.text.strip():
                    trees[doc.id] = builder.build(doc.text, doc.id, doc.title, hash_headings=uses_hash_headings(doc.metadata))
                    builder.associate_chunks(trees[doc.id], [chunk for _, chunk in cut[doc.id]], doc.text)

        with self._no_questions(), self._mutating_index():
            with self._index_lock:
                self._chunked_without_embedder |= self._embedder is None
                self._indexed_source_hashes.update(self._source_hashes(docs))
                if splice:
                    start = self._splice(docs[0].id, passages, words, vectors, trees)
                    if start is not None:
                        self._trees.update(trees)
                        self._describe_documents(docs, start, start + len(passages))
                else:
                    self._embeddings, self._no_vector = vectors, no_vector
                if self._embeddings is None:
                    self._vector_room = None
                if (vectors is not None and with_vectors) or self._embeddings is None:
                    self._embeddings_model_name = self._embedder_model_id(self._embedder) if self._embeddings is not None else ""
                if not splice and (replaced or self._index_shared or not self._follows_the_rest(ids)):
                    self._put_in_order(passages, words, ids, trees)
                elif not splice:
                    start = len(self._chunks)
                    # In place: a question that is reading them finds the earlier passages where they were.
                    self._chunks.extend(passages)
                    self._tokenized_corpus.extend(words)
                    if self._bm25 is None:
                        self._bm25 = WordIndex()
                    self._bm25.add(words)
                    self._trees.update(trees)
                    self._describe_documents(docs, start)
                self._graph_ready = False
                self._graph_rag = None
                self._graph_failed = False
                for doc in docs:
                    if content_hash := (doc.metadata or {}).get("content_hash"):
                        self.register_doc_hash(doc.id, content_hash)
            self._documents_changed(ids)
        if self._persist_path:
            if replaced or first:
                # The saved files hold titles and headings of the text that was replaced, maybe before this start.
                self._delete_saved()
                if first or (with_vectors and self._embeddings is not None and self._embeddings.nbytes <= SAVE_AT_ONCE_BYTES):
                    self.save_index()
                    return
            self._save_soon()

    def _doc_start(self, doc_id: str) -> int:
        """An empty document has no rows. Its place is just after the previous nonempty document."""
        if rows := self._doc_rows(doc_id):
            return rows[0]
        start = 0
        for doc in self._docs.list():
            if doc.id == doc_id:
                break
            if rows := self._doc_rows(doc.id):
                start = rows[-1] + 1
        return start

    def _splice(self, doc_id: str, passages: list[tuple[str, Chunk]], words: list[list[str]],
                vectors: np.ndarray | None, trees: dict[str, DocumentTree]) -> int | None:
        """Return the first row to describe, or None when the shared-index path described all rows."""
        self._doc_content_hashes.pop(doc_id, None)
        self._graph_ready = self._graph_failed = False
        self._graph_rag = None
        self._vector_room = self._mrl_embeddings = self._embedding_norms = None
        # A trial can join during encoding. Decide under the publication lock,
        # before touching postings or descriptions it still reads.
        if self._index_shared:
            kept = [i for i, (key, _) in enumerate(self._chunks) if key != doc_id]
            self._embeddings, self._no_vector = self._room_for(passages, kept, vectors)
            self._put_in_order(passages, words, {doc_id}, trees)
            return None
        start = self._doc_start(doc_id)
        self._documents_without_passages.discard(doc_id)
        self.passage_revision += 1
        old_slots = self._doc_slots.pop(doc_id, [])
        end = start + len(old_slots)
        delta = len(passages) - len(old_slots)
        self._trees.pop(doc_id, None)
        for term in self._doc_title_tokens.pop(doc_id, ()):
            docs = self._title_term_doc_ids[term]
            docs.remove(doc_id)
            if not docs:
                del self._title_term_doc_ids[term]
        for slot in old_slots:
            for term in self._chunk_heading_tokens.pop(slot, ()):
                slots = self._heading_term_chunk_indices[term]
                slots.remove(slot)
                if not slots:
                    del self._heading_term_chunk_indices[term]
        self._bm25.replace(start, self._tokenized_corpus[start:end], words)
        self._chunks = self._chunks.copy()
        self._chunks[start:end] = passages
        self._tokenized_corpus = self._tokenized_corpus.copy()
        self._tokenized_corpus[start:end] = words
        if self._embeddings is not None:
            old = self._embeddings
            missing = [i for i in self._no_vector if i < start]
            if vectors is None:
                vectors = np.zeros((len(passages), old.shape[1]), dtype=old.dtype)
                missing.extend(range(start, start + len(passages)))
            self._no_vector = missing + [i + delta for i in self._no_vector if i >= end]
            self._embeddings = np.concatenate((old[:start], vectors, old[end:]))
        else:
            self._embeddings, self._no_vector = vectors, []
        return start

    @contextmanager
    def _no_questions(self, wait: bool = True) -> Iterator[None]:
        """Wait a moment for the running questions, and let the next ones wait for this change."""
        with self._questions_done:
            if wait:
                self._questions_done.wait_for(lambda: not self._questions, WAIT_FOR_QUESTIONS)
            self._questions_done.wait_for(lambda: not self._second_tries or self._hurried, WAIT_FOR_SECOND_TRY)
            self._taking_in = True
        try:
            yield
        finally:
            with self._index_lock:
                self._taking_in = False

    def _failed_again(self, doc: Document) -> bool:
        """True when this text could not be cut and the index has no passage of it, as before."""
        return (doc.id in self.unsplit and not self._doc_rows(doc.id)
                and self._indexed_source_hashes.get(doc.id) == self.compute_content_hash(doc.text))

    def _same_as_indexed(self, doc: Document, passages: list[tuple[str, Chunk]], with_vectors: bool = True) -> bool:
        """True when the index has this very document, so that indexing it again would change nothing."""
        with self._index_lock:
            if self._indexed_source_hashes.get(doc.id) != self.compute_content_hash(doc.text) or (
                    with_vectors and self._embedder is not None and self._missing()):
                return False
            rows = self._doc_rows(doc.id)
            tree = self._trees.get(doc.id)
            same = ([self._chunks[row] for row in rows] == passages
                    and (tree is None or tree.nodes[tree.root_id].title == doc.title)  # a tree keeps the title as it was typed
                    and self._doc_title_tokens.get(doc.id, set()) == set(self._tokenize_terms(doc.title)))
            return same

    def _follows_the_rest(self, ids: set[str]) -> bool:
        """True when these new documents are stored after every indexed one."""
        left = set(ids)
        for doc in reversed(self._docs.list()):
            if not left:
                break
            if doc.id in self._indexed_source_hashes and doc.id not in ids:
                return False
            left.discard(doc.id)
        return True

    def _put_in_order(
        self, passages: list[tuple[str, Chunk]], words: list[list[str]], ids: set[str], trees: dict[str, Any],
    ) -> None:
        """Merge ``passages`` of the documents ``ids`` in stored order. ``_embeddings`` holds kept rows, then new ones."""
        kept = [row for row, (doc_id, _) in enumerate(self._chunks) if doc_id not in ids]
        chunks = [self._chunks[row] for row in kept] + passages
        tokenized = [self._tokenized_corpus[row] for row in kept] + words
        docs = [doc for doc in self._docs.list() if doc.id in self._indexed_source_hashes]
        place = {doc.id: number for number, doc in enumerate(docs)}
        # A document that is gone keeps some place here. The mutation boundary drops this index.
        order = sorted(range(len(chunks)), key=lambda row: place.get(chunks[row][0], -1))
        self._chunks = [chunks[row] for row in order]
        self._tokenized_corpus = [tokenized[row] for row in order]
        if self._embeddings is not None:
            self._embeddings, self._vector_room = self._embeddings[order], None
            missing = set(self._no_vector)
            self._no_vector = [new for new, old in enumerate(order) if old in missing] if missing else []
        self._bm25 = WordIndex(self._tokenized_corpus)
        self._trees = {doc_id: tree for doc_id, tree in self._trees.items() if doc_id not in ids} | trees
        self._forget_descriptions()
        self._describe_documents(docs)
        self._index_shared = False

    def _vectors_with(
        self, passages: list[tuple[str, Chunk]], docs: list[Document], kept: list[int] | None,
    ) -> np.ndarray | None:
        """The rows of the ``kept`` passages (None: of all), then those of the new ``passages``. None without a model."""
        with self._index_lock:
            embedder, rows = self._embedder, self._embeddings
            chunks = self._chunks if kept is None else [self._chunks[row] for row in kept]
            complete = kept == [] or not self._missing()
        if embedder is None:
            return None
        if complete and rows is not None and kept is not None:
            rows = rows[kept]
        if not complete:
            if self.loading():
                return None  # _complete_vectors is encoding this index and starts over with these passages.
            # An embedding failed before, or was left for later. Rows of the new texts alone would belong to the wrong passages.
            passages, rows = chunks + passages, None
        if not passages:
            return rows
        # Every document whose text is sent must still be stored with the text it had when it was read.
        expected = {doc_id: self._indexed_source_hashes.get(doc_id) for doc_id, _ in passages} | self._source_hashes(docs)
        stopped = False

        def should_stop() -> bool:
            nonlocal stopped
            stopped = stopped or self._indexed_sources_changed(expected)
            return stopped

        try:
            made = self._encode_documents_cached(
                [searched_text(chunk) for _, chunk in passages], batch_size=64, should_stop=should_stop,
                expected_dim=None if rows is None or not len(rows) else int(rows.shape[1]), embedder=embedder,
            )
            if made is None:
                return None  # Stopped: the caller sees the change too, and leaves the index alone or drops it.
            if len(made) != len(passages):
                raise ValueError("Embedding rows do not match indexed chunks")
            return made if rows is None or not len(rows) else self._rows_and(rows, made)
        except Exception as e:
            print(f"Warning: Incremental embedding failed: {e}")
            self._vectors_failed = True
            return None

    def _room_for(
        self, passages: list[tuple[str, Chunk]], kept: list[int] | None, vectors: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, list[int]]:
        """Keep existing rows, then append the new vectors or reserve zero rows until they are ready."""
        with self._index_lock:
            rows, missing = self._embeddings, self._no_vector
            if rows is None or len(rows) != len(self._chunks):
                return None, []
        if kept is not None:
            left_out = set(missing)
            rows, missing = rows[kept], [new for new, old in enumerate(kept) if old in left_out]
        if vectors is not None:
            return self._rows_and(rows, vectors), missing
        total = len(rows) + len(passages)
        room = self._rows_and(rows, np.zeros((len(passages), rows.shape[1]), dtype=rows.dtype)) if passages else rows
        return room, [*missing, *range(len(rows), total)]

    def _rows_and(self, rows: np.ndarray, made: np.ndarray) -> np.ndarray:
        """``rows`` followed by ``made``. There is room for an eighth more, so that not every file copies all rows."""
        if made.dtype != rows.dtype or made.shape[1] != rows.shape[1]:
            raise ValueError("Embedding dimensions do not match existing index")
        total = len(rows) + len(made)
        if self._vector_room is None or rows.base is not self._vector_room or total > len(self._vector_room):
            self._vector_room = np.empty((total + total // 8 + 64, rows.shape[1]), dtype=rows.dtype)
            self._vector_room[:len(rows)] = rows
        self._vector_room[len(rows):total] = made
        return self._vector_room[:total]

    def _documents_changed(self, doc_ids: set[str]) -> None:
        """Hook for engines that derive more data from the passages. Runs inside the mutation."""

    def _save_soon(self) -> None:
        """Save the index once for a row of added files.

        Stopped before that, the next start builds it again: the documents are stored, and their vectors cached.
        """
        with self._index_lock:
            if self._embeddings is None:
                return
            now = time.monotonic()
            if self._unsaved_since is None:
                self._unsaved_since = now
            if self._missing():
                return  # finish_vectors schedules the save.
            if self._save_timer is not None:
                self._save_timer.cancel()
            wait = min(SAVE_WHEN_QUIET_FOR, max(0.0, self._unsaved_since + SAVE_AT_LATEST_AFTER - now))
            self._save_timer = threading.Timer(wait, _save_in_background, (weakref.ref(self),))
            self._save_timer.daemon = True
            self._save_timer.start()

    def _delete_saved(self) -> None:
        """Who changes a document is told when this fails. The loader goes on, because search needs the new index, and ``Leftovers`` tries again."""
        try:
            if persistence := self._get_persistence():
                persistence.delete_index("default")
            self.saved_index_stays = False
        except OSError as error:
            if threading.current_thread() is not self._loader:
                raise
            self.saved_index_stays = True
            print(f"Warning: the old index was not deleted: {type(error).__name__}")

    def delete_saved_again(self) -> None:
        """Raises when it fails again. The index in use is saved anew."""
        with self._index_write_lock:
            self._delete_saved()
            self._save_soon()

    def _get_persistence(self):
        """Lazy-load persistence manager."""
        if self._index_persistence is None and self._persist_path:
            from .persistence import IndexPersistence

            with self._index_lock:
                if self._index_persistence is None:
                    self._index_persistence = IndexPersistence(self._persist_path)
                    if isinstance(self._stored, DocumentStore):
                        self._stored.register_index(self._persist_path, self._index_persistence.delete_index)
        return self._index_persistence

    def _still_stored(self, docs: list[Document]) -> list[Document]:
        """The documents in ``docs`` that are still stored with the same text."""
        stored = {doc.id: doc.text for doc in self._docs.list()}
        return [doc for doc in docs if stored.get(doc.id) == doc.text]

    def _source_hashes(self, docs: list[Document]) -> dict[str, str]:
        """The hash of each text. A text that was hashed before is not read again."""
        known, hashes = self._digests, {}
        for doc in docs:
            seen = known.get(doc.id)
            if seen is None or seen[0] is not doc.text:
                seen = known[doc.id] = (doc.text, self.compute_content_hash(doc.text))
            hashes[doc.id] = seen[1]
        return hashes

    def _compute_versions(self, source_hashes: dict[str, str] | None = None) -> tuple[str, str]:
        """Compute corpus version and config hash for cache invalidation."""
        import hashlib
        import json

        # IDs alone do not detect replacing a document's text. Include the
        # indexed source fingerprint so a restart cannot load stale passages.
        sources = sorted((self._source_hashes(self._docs.list()) if source_hashes is None else source_hashes).items())
        corpus_str = json.dumps(sources, separators=(",", ":"))
        corpus_version = hashlib.sha256(corpus_str.encode()).hexdigest()[:16]

        config_dict = {
            "embedding_model": embedding_fingerprint(self._config.embedding_model),
            "chunk_size": self._config.chunk_size,
            "chunk_overlap": self._config.chunk_overlap,
            "chunking_strategy": str(self._config.chunking_strategy),
            # Rebuild legacy persisted chunks with reconstructed/invalid spans.
            "chunking_version": "source_spans_v2",
        }
        if self.masks:
            config_dict["masking"] = self._config.masking
        config_str = json.dumps(config_dict, sort_keys=True)
        config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:16]

        return corpus_version, config_hash

    def save_index(self, index_name: str = "default") -> bool:
        with self._index_write_lock, getattr(self._docs, "index_files", nullcontext()):
            return self._save_index(index_name)

    def _save_index(self, index_name: str = "default") -> bool:
        """Save current index to disk for fast reload."""
        persistence = self._get_persistence()
        if not persistence:
            return False

        with self._index_lock:
            chunks = list(self._chunks)
            embeddings = None if self._missing() else self._embeddings
            embeddings_model_name = self._embeddings_model_name or self._embedder_model_id(self._embedder)
            indexed_sources = dict(self._indexed_source_hashes)
            trees = dict(self._trees)
            graph_data = (
                self._graph_rag.to_dict()
                if self._graph_rag and self._graph_ready
                else None
            )

        if not chunks or embeddings is None:
            persistence.remove_legacy_sparse_files(index_name)
            print("HybridRetrievalEngine: No index to save")
            return False

        import time

        from .persistence import IndexMetadata

        corpus_version, config_hash = self._compute_versions(indexed_sources)
        docs = self._docs.list()
        if corpus_version != self._compute_versions(self._source_hashes(docs))[0]:
            persistence.remove_legacy_sparse_files(index_name)
            print("HybridRetrievalEngine: Source changed during indexing; not saving stale snapshot")
            return False
        self._corpus_version = corpus_version
        self._config_hash = config_hash

        metadata = IndexMetadata(
            corpus_version=corpus_version,
            config_hash=config_hash,
            chunk_count=len(chunks),
            created_at=time.time(),
            model_name=embeddings_model_name,
        )

        try:
            self._unsaved_since = None
            persistence.save_dense_index(
                index_name=index_name,
                embeddings=embeddings,
                chunks=chunks,
                metadata=metadata,
                sources={doc.id: doc.text for doc in docs},
            )
            print(f"HybridRetrievalEngine: Saved dense index ({len(chunks)} chunks)")
        except Exception as e:
            print(f"HybridRetrievalEngine: Failed to save dense index: {e}")
            return False

        # The keyword index is not saved. It is built from the passages, and was larger than the text.
        if graph_data:
            try:
                persistence.save_graph(
                    index_name=index_name,
                    graph_data=graph_data,
                    metadata=metadata,
                )
                print("HybridRetrievalEngine: Saved knowledge graph")
            except Exception as e:
                print(f"HybridRetrievalEngine: Failed to save graph: {e}")

        if trees:
            try:
                persistence.save_trees(
                    index_name=index_name,
                    trees={doc_id: tree.to_dict() for doc_id, tree in trees.items()},
                    metadata=metadata,
                )
                print("HybridRetrievalEngine: Saved document trees")
            except Exception as e:
                print(f"HybridRetrievalEngine: Failed to save trees: {e}")

        return True

    def load_index(
        self,
        index_name: str = "default",
        on_progress: Callable[[str, int, int, str | None], None] | None = None,
    ) -> bool:
        with self._mutating_index():
            return self._load_index(index_name, on_progress)

    def _load_index(
        self,
        index_name: str = "default",
        on_progress: Callable[[str, int, int, str | None], None] | None = None,
    ) -> bool:
        """Load index from disk if valid for current corpus/config."""
        persistence = self._get_persistence()
        if not persistence:
            return False

        # Without reading the documents, which can take long.
        if not persistence.is_valid(index_name, None, self._compute_versions({})[1]):
            persistence.remove_legacy_sparse_files(index_name)
            print("HybridRetrievalEngine: Saved index missing or made with other settings, will rebuild")
            return False

        revision = self._docs.get_revision()
        change, _ = self._last_text_change()
        docs = [Document(doc.id, doc.title, doc.text, dict(doc.metadata)) for doc in self._docs.list()]
        source_hashes = self._source_hashes(docs)
        corpus_version, config_hash = self._compute_versions(source_hashes)

        if not persistence.is_valid(index_name, corpus_version, config_hash):
            persistence.remove_legacy_sparse_files(index_name)
            print("HybridRetrievalEngine: Saved index invalid or stale, will rebuild")
            return False

        try:
            sources = {doc.id: doc.text for doc in docs}
            embeddings, chunks, metadata = persistence.load_dense_index(index_name, sources)
            if embeddings is None or chunks is None or metadata is None:
                return False
            if self._config.embedding_model and metadata.model_name and metadata.model_name != self._config.embedding_model:
                print("HybridRetrievalEngine: Saved vectors were made by a different model; will rebuild")
                return False
            if len(embeddings) != len(chunks) or any(
                doc_id not in sources or not 0 <= chunk.start_char <= chunk.end_char <= len(sources[doc_id])
                or sources[doc_id][chunk.start_char:chunk.end_char] != chunk.text
                for doc_id, chunk in chunks
            ):
                print("HybridRetrievalEngine: Saved chunks do not match source spans; will rebuild")
                return False

            with self._index_lock:
                self._embeddings = embeddings
                self._embeddings_model_name = metadata.model_name
                self._chunks = chunks
                self._corpus_version = corpus_version
                self._config_hash = config_hash
                self._indexed_source_hashes = source_hashes
                # The file says nothing of a document that could not be cut.
                self.unsplit = dict.fromkeys({doc.id for doc in docs if doc.text.strip()} - {doc_id for doc_id, _ in chunks}, "")
                self._checked_revision = revision
                self._text_change = change
                self._no_vector = []
                self._chunked_without_embedder = False
            persistence.take_over(index_name, corpus_version)
            print(f"HybridRetrievalEngine: Loaded dense index ({len(chunks)} chunks)")
        except Exception as e:
            print(f"HybridRetrievalEngine: Failed to load dense index: {e}")
            return False

        tokenized = [self._tokenize(searched_text(chunk)) for _, chunk in chunks]
        with self._index_lock:
            self._tokenized_corpus = tokenized
            self._bm25 = WordIndex(tokenized)

        if self._config.graph:
            try:
                graph_data, graph_metadata = persistence.load_graph(index_name)
                if graph_data and graph_metadata.corpus_version == metadata.corpus_version:
                    from .graph_rag import GraphRAG

                    with self._index_lock:
                        self._graph_rag = GraphRAG.from_dict(graph_data)
                        self._graph_ready = True
                    print("HybridRetrievalEngine: Loaded knowledge graph")
            except Exception as e:
                print(f"HybridRetrievalEngine: Failed to load graph: {e}")

        if (
            self._config.raptor
            or self._config.chunking_strategy != ChunkingStrategy.FIXED
        ):
            try:
                trees_data, trees_metadata = persistence.load_trees(index_name)
                # Stopped between saving the passages and the trees, the trees are those of the save before.
                if trees_data and trees_metadata.corpus_version == metadata.corpus_version:
                    from .hierarchy import DocumentTree

                    with self._index_lock:
                        self._trees = {
                            id: DocumentTree.from_dict(d)
                            for id, d in trees_data.items()
                        }
                    print(
                        f"HybridRetrievalEngine: Loaded {len(self._trees)} document trees"
                    )
                else:
                    self._rebuild_trees_parallel()
            except Exception as e:
                print(f"HybridRetrievalEngine: Failed to load trees: {e}")
                self._rebuild_trees_parallel()

        if self._compute_versions()[0] != corpus_version:
            with self._index_lock:
                self._reset_index_data()
            return False
        with self._index_lock:
            self._forget_descriptions()
            self._describe_documents(docs)

        return True

    def _rebuild_trees_parallel(
        self,
        on_progress: Callable[[str, int, int, str | None], None] | None = None,
        docs: list[Document] | None = None,
    ) -> None:
        """Rebuild document trees in parallel.

        A build passes the documents its chunks came from, so new text is
        never paired with old chunks.
        """
        if docs is None:
            docs = self._docs.list()
        if not docs or not self._chunks:
            return

        from .hierarchy import HierarchyBuilder

        hb = HierarchyBuilder()
        print(f"HybridRetrievalEngine: Rebuilding {len(docs)} trees in parallel...")

        chunks_by_doc: dict[str, list[Chunk]] = {}
        for did, chunk in self._chunks:
            chunks_by_doc.setdefault(did, []).append(chunk)

        def process_doc(idx_doc):
            idx, doc = idx_doc
            if on_progress:
                on_progress("building_hierarchy", idx, len(docs))
            tree = hb.build(doc.text, doc.id, doc.title, hash_headings=uses_hash_headings(doc.metadata))
            doc_chunks = chunks_by_doc.get(doc.id, [])
            hb.associate_chunks(tree, doc_chunks, doc.text)
            return doc.id, tree

        with concurrent.futures.ThreadPoolExecutor() as executor:
            results = list(executor.map(process_doc, enumerate(docs)))
            with self._index_lock:
                for doc_id, tree in results:
                    self._trees[doc_id] = tree

        if on_progress:
            on_progress("building_hierarchy", len(docs), len(docs))

    @contextmanager
    def _mutating_index(self):
        """Mark nested index mutations without blocking readers on model work."""
        with self._index_write_lock:
            with self._index_lock:
                self._index_generation += 1
                self._index_mutation_depth += 1
                self._index_building = True
            try:
                yield
                # Persistence can reject a stale snapshot, but readers also
                # need its in-memory state discarded. Check at the outermost
                # mutation boundary, after optional binary stages finish, even
                # when persistence or embeddings are disabled.
                with self._index_lock:
                    # A document stored meanwhile is no reason: whoever added it, or this writer, takes it in next.
                    if (not self.closed and self._index_mutation_depth == 1 and self._docs.get_revision() != self._checked_revision
                            and self._indexed_sources_changed(self._indexed_source_hashes)):
                        self._reset_index_data()
            except _ReconfigurationRejected:
                # Preflight failures did not change chunks or vectors. Preserve
                # the working index only if its source snapshot is still valid.
                with self._index_lock:
                    if self._indexed_sources_changed(self._indexed_source_hashes):
                        self._reset_index_data()
                raise
            except BaseException:
                # A failed writer may have replaced chunks before rebuilding
                # sparse/dense state. Do not make that partial index queryable.
                with self._index_lock:
                    self._reset_index_data()
                raise
            finally:
                with self._index_lock:
                    self._index_generation += 1
                    self._index_mutation_depth -= 1
                    self._index_building = self._index_mutation_depth > 0
                    if not self._index_building:
                        self.increment_corpus_version()
                        self._words_are_in()
                        # One writer may have published several waiting files, or rebuilt after a delete.
                        if self._replacements:
                            for token, key in list(self._replacement_ids.items()):
                                if key is not None and (self._docs.get(key) is None or self.has_document(key)):
                                    del self._replacement_ids[token]
            # A graph takes many model calls. Questions search the finished passages meanwhile.
            if self._graph_step is not None and not self._index_mutation_depth:
                with self._index_lock:
                    step, self._graph_step = self._graph_step, None
                    self._taking_in, self._building_graph = False, True
                try:
                    step()
                finally:
                    self._building_graph = False

    def _reset_index_data(self) -> None:
        """Reset every ordinal-dependent structure while holding _index_lock."""
        self._chunks = []
        self._embeddings = None
        self._vector_room = None
        self._no_vector = []
        self._vectors_failed = False
        self._embeddings_model_name = ""
        self._embedding_norms = None
        self._embedding_norms_key = None
        self._mrl_key = None
        self._mrl_embeddings = None
        self._bm25 = None
        self._tokenized_corpus = []
        self._trees = {}
        self._graph_rag = None
        self._graph_ready = False
        self._graph_failed = False
        self._graph_step = None
        self._doc_content_hashes = {}
        self._indexed_source_hashes = {}
        self._checked_revision = None
        self._digests = {}  # They hold the texts, also those of deleted documents.
        self._unsaved_since = None
        self._forget_descriptions()

    def _check_index_generation(self, expected: int | None) -> None:
        with self._index_lock:
            if expected is not None and (self._index_building or self._index_generation != expected):
                raise _IndexChangedDuringQuery("Retrieval index changed during query")

    def _encode_question(self, embedder: Any, query: str) -> np.ndarray | None:
        try:
            check_view(self.view_ended)
            return encode_query(embedder, [query], convert_to_numpy=True)[0]
        except _IndexChangedDuringQuery:
            raise
        except Exception as exc:
            search = question_search.get()
            if search is None:
                raise
            search.error = exc
            if not search.allow_keyword_fallback:
                raise
            if isinstance(exc, httpx.HTTPError):
                logging.getLogger(__name__).warning("Question embedding failed: %s", type(exc).__name__)
            else:
                logging.getLogger(__name__).exception("Could not encode the question")
        self._last_cache = {"embedding_cache": "failed"}
        return None

    def _note_question_search(self, results: list[RetrievalResult]) -> None:
        search = question_search.get()
        if search is not None and results:
            search.found = True
        elif search is not None and self._last_cache.get("source_changed"):
            search.interrupted = True
        if search is not None and self._last_cache.get("embedding_cache") in {"hit", "miss"}:
            search.used_model = True

    def _dense_search(
        self, query: str, top_k: int, allowed_indices: set[int] | None = None,
        expected_generation: int | None = None,
    ) -> list[tuple[int, float]]:
        """Dense vector similarity search with optional two-stage Matryoshka rescoring."""
        with self._index_lock:
            self._check_index_generation(expected_generation)
            embedder = self._embedder
            embeddings = self._embeddings
            cache_key = self._embedding_cache_key(query)
            norms_key = (self._index_generation, id(embeddings))
            document_norms = self._embedding_norms if self._embedding_norms_key == norms_key else None
            m_dim = int(self._config.matryoshka_dim or 0)
            mrl_key = (self._index_generation, id(embeddings), m_dim) if embeddings is not None else None
            mrl_embeddings = (
                self._mrl_embeddings
                if mrl_key is not None and self._mrl_key == mrl_key
                else None
            )
        if embedder is None or embeddings is None:
            self._last_cache = {"embedding_cache": "skipped"}
            return []
        cached = self._cache_manager.embeddings.get(cache_key)
        if cached is not None:
            query_embedding = np.asarray(cached, dtype=np.float32)
            self._last_cache = {"embedding_cache": "hit"}
        else:
            query_embedding = self._encode_question(embedder, query)
            if query_embedding is None:
                return []
            query_embedding = np.asarray(query_embedding, dtype=np.float32)
            self._cache_manager.embeddings.set(cache_key, query_embedding.tolist())
            self._last_cache = {"embedding_cache": "miss"}

        query_norm = np.linalg.norm(query_embedding)
        if not np.isfinite(query_norm) or query_norm <= 0:
            return []

        if embeddings.ndim == 2 and (
            query_embedding.ndim != 1 or len(query_embedding) != embeddings.shape[1]
        ):
            return []

        num_vecs = len(embeddings)
        if allowed_indices is None:
            indices = np.arange(num_vecs, dtype=int)
        else:
            indices = np.array(
                sorted(i for i in allowed_indices if 0 <= i < num_vecs),
                dtype=int,
            )
        if top_k <= 0 or len(indices) == 0:
            return []

        # Two-stage Matryoshka search: fast prefix shortlist + exact full-dim rescore.
        if (
            embeddings.ndim == 2
            and 0 < m_dim < embeddings.shape[1]
            and len(query_embedding) >= m_dim
        ):
            q_short = np.asarray(query_embedding[:m_dim], dtype=np.float32)
            q_short_norm = float(np.linalg.norm(q_short))
            if np.isfinite(q_short_norm) and q_short_norm > 0.0:
                q_short_unit = q_short / q_short_norm
                if mrl_embeddings is None:
                    prefix = np.asarray(embeddings[:, :m_dim], dtype=np.float32)
                    p_norms = np.linalg.norm(prefix, axis=1, keepdims=True)
                    mrl_embeddings = np.divide(
                        prefix,
                        p_norms,
                        out=np.zeros_like(prefix, dtype=np.float32),
                        where=np.isfinite(p_norms) & (p_norms > 0),
                    )
                    with self._index_lock:
                        if (
                            not self._index_building
                            and (self._index_generation, id(self._embeddings), m_dim) == mrl_key
                        ):
                            self._mrl_key = mrl_key
                            self._mrl_embeddings = mrl_embeddings

                shortlist_k = min(len(indices), max(top_k * 4, 64))
                if len(indices) > shortlist_k:
                    short_scores = mrl_embeddings[indices] @ q_short_unit
                    short_scores = np.where(np.isfinite(short_scores), short_scores, -np.inf)
                    part = np.argpartition(-short_scores, shortlist_k - 1)[:shortlist_k]
                    shortlist_indices = indices[part]
                else:
                    shortlist_indices = indices

                cand_vecs = np.asarray(embeddings[shortlist_indices], dtype=np.float32)
                cand_norms = (
                    document_norms[shortlist_indices]
                    if document_norms is not None
                    else np.linalg.norm(cand_vecs, axis=1)
                )
                denom = cand_norms * query_norm
                cand_sims = np.divide(
                    cand_vecs @ query_embedding,
                    denom,
                    out=np.full(len(shortlist_indices), -np.inf, dtype=np.float64),
                    where=denom > 0,
                )
                finite_mask = np.isfinite(cand_sims)
                valid_indices = shortlist_indices[finite_mask]
                valid_sims = cand_sims[finite_mask]
                if len(valid_indices) == 0:
                    return []
                if len(valid_indices) > top_k * 2:
                    part = np.argpartition(-valid_sims, top_k - 1)[:top_k]
                    top_idx = valid_indices[part]
                    top_sim = valid_sims[part]
                    order = np.lexsort((top_idx, -top_sim))
                    return [(int(top_idx[i]), float(top_sim[i])) for i in order]
                order = np.lexsort((valid_indices, -valid_sims))[:top_k]
                return [(int(valid_indices[i]), float(valid_sims[i])) for i in order]

        if document_norms is None:
            document_norms = _row_norms(embeddings)
            with self._index_lock:
                if not self._index_building and (self._index_generation, id(self._embeddings)) == norms_key:
                    self._embedding_norms_key = norms_key
                    self._embedding_norms = document_norms
        # Cache only the O(N) norms, never another reference to the O(ND)
        # corpus matrix. Mutation generations prevent stale norm reuse.
        denominator = document_norms * query_norm
        similarities = np.divide(_dot_rows(embeddings, query_embedding), denominator,
                                 out=np.full(len(embeddings), -np.inf), where=denominator > 0)
        indices = indices[np.isfinite(similarities[indices])]
        if len(indices) == 0:
            return []
        if len(indices) > top_k * 2:
            cand_scores = similarities[indices]
            part = np.argpartition(-cand_scores, top_k - 1)[:top_k]
            part_indices = indices[part]
            order = np.lexsort((part_indices, -similarities[part_indices]))
            top_indices = part_indices[order]
        else:
            top_indices = indices[np.argsort(-similarities[indices], kind="stable")[:top_k]]
        return [(int(idx), float(similarities[idx])) for idx in top_indices]

    def _embedding_cache_key(self, query: str) -> str:
        """Keep shared float/binary query vectors within one model identity."""
        import json

        identity = [embedding_fingerprint(self._config.embedding_model), self._config.deployment_profile,
                    self._config.backend_map.get("embedding", "")]
        return json.dumps([identity, query], separators=(",", ":"))

    def _sparse_search(
        self,
        query: str,
        top_k: int,
        title_boost: float = 0.0,
        heading_boost: float = 0.0,
        proximity_weight: float = 0.0,
        allowed_indices: set[int] | None = None,
        expected_generation: int | None = None,
        shown: Shown | None = None,
    ) -> list[tuple[int, float]]:
        """BM25 keyword search, with extra points for words in the title, in the headings, and close together."""
        query_tokens = self._lexical_query_tokens(query)
        query_terms = {t for t in query_tokens if len(t) > 2}
        with self._index_lock:
            self._check_index_generation(expected_generation)
            words, tokenized_corpus, passages = self._bm25, self._tokenized_corpus, len(self._chunks)
            if words is None or top_k <= 0:
                return []
            # Read under the lock: the next added file extends these numbers in place.
            if shown is None:
                found = {term: words.get(term) for term in query_tokens}
                weights = {term: words.weight(term) for term in found}
            else:
                found = {term: shown.get(words, term) for term in query_tokens}
                weights = {term: words.worth(len(rows[0]), shown.passages) if rows else 0.0 for term, rows in found.items()}
            lengths, average_length = words.lengths, words.average_length
            boosts = np.zeros(passages)
            if title_boost > 0:
                hits = np.zeros(passages, dtype=np.int32)
                for term in query_terms:
                    for doc_id in self._title_term_doc_ids.get(term, ()):
                        if shown is None or shown.in_title(doc_id, term):
                            hits[self._doc_rows(doc_id)] += 1
                boosts += hits * title_boost
            if heading_boost > 0:
                hits = np.zeros(passages, dtype=np.int32)
                for term in query_terms:
                    rows = words.rows(self._heading_term_chunk_indices.get(term, ()))
                    hits[rows if shown is None else [row for row in rows if shown.in_heading(row, term)]] += 1
                boosts += hits * heading_boost

        k1, b = words.k1, words.b
        scores = np.zeros(passages)
        for term, repeats in Counter(query_tokens).items():
            if found[term] is None or weights[term] == 0.0:
                continue
            rows, counts = found[term]
            scores[rows] += weights[term] * repeats * (
                counts * (k1 + 1.0) / (counts + k1 * (1.0 - b) + k1 * b / average_length * lengths[rows]))
        scores += boosts
        if proximity_weight > 0 and len(query_terms) > 1:
            # Only a passage with every query term has a term window.
            for idx in with_all([found[term] for term in query_terms]):
                if allowed_indices is None or int(idx) in allowed_indices:
                    held = tokenized_corpus[idx] if shown is None or idx not in shown.masked else shown.masked[idx][1]
                    scores[idx] += proximity_weight * self._term_proximity(query_terms, held)
        np.maximum(scores, 0.0, out=scores)
        if allowed_indices is not None:
            inside = np.zeros(passages, dtype=bool)
            inside[[i for i in allowed_indices if 0 <= i < passages]] = True
            scores[~inside] = 0.0
        return best(scores, top_k)

    def set_source_screener(self, source_screener: Any) -> None:
        """Screener used before index-time graph extraction sends chunks to a model."""
        self._source_screener = source_screener

    def _graph_source_screener(self) -> Any:
        screener = getattr(self, "_source_screener", None)
        if screener is None:
            from .source_screening import SourceScreener

            # Not wired to an orchestrator yet: screen with the default policy.
            screener = SourceScreener(self._stored)
        return screener

    def get_document_trees(self) -> dict[str, DocumentTree]:
        """Expose built document trees for RAPTOR-style retrieval."""
        with self._index_lock:
            return dict(self._trees)

    def get_keyword_graph_index(self) -> dict[str, set[int]]:
        """Every longer word with the numbers of the passages that hold it."""
        with self._index_lock:
            return {} if self._bm25 is None else {
                term: rows for term, rows in self._bm25.terms().items() if len(term) > 4}

    def get_chunk_records(self) -> list[tuple[str, Chunk]]:
        """Return chunk records for downstream multi-resolution retrieval."""
        with self._index_lock:
            return list(self._chunks)

    def _literal_search(
        self, query: str, top_k: int, allowed_indices: set[int] | None = None,
        expected_generation: int | None = None, pairs: bool = False, shown: Shown | None = None,
    ) -> tuple[list[tuple[int, float]], int]:
        """Literal grep-style scoring for exact phrase/token matches. ``pairs`` counts letters written without spaces too."""
        with self._index_lock:
            self._check_index_generation(expected_generation)
            chunks = self._chunks
            chunks_len = len(chunks)
            cleaned = query.strip().lower()
            all_tokens = self._lexical_query_tokens(cleaned)
            found = {} if self._bm25 is None else {
                token: self._bm25.get(token) if shown is None else shown.get(self._bm25, token) for token in all_tokens}

        def text_of(row: int) -> str:
            return ((shown.text(row) if shown is not None else None) or chunks[row][1].text).lower()

        if not chunks or top_k <= 0:
            self._last_literal_phrase_indices = set()
            return [], 0
        if not cleaned:
            self._last_literal_phrase_indices = set()
            return [], 0

        tokens = [t for t in all_tokens if len(t) > 2 or (pairs and says_something(t, 3))]
        phrase_pattern = re.compile(r"(?<!\w)" + re.escape(cleaned) + r"(?!\w)")
        scores: list[tuple[int, float]] = []
        exact_phrase_indices: set[int] = set()

        if tokens:
            # Postings-prefiltered path: any chunk with a phrase match or token
            # match must appear in the union of postings for `tokens`.
            hits = np.zeros(chunks_len, dtype=np.float64)
            for token in tokens:
                if found.get(token) is not None:
                    hits[found[token][0]] += 1
            if allowed_indices is not None:
                inside = np.zeros(chunks_len, dtype=bool)
                inside[[i for i in allowed_indices if 0 <= i < chunks_len]] = True
                hits[~inside] = 0
            # The whole phrase needs every token, so only those passages are read.
            for idx in np.flatnonzero(hits == len(tokens)).tolist():
                text = text_of(idx)
                phrase_hits = len(phrase_pattern.findall(text)) if cleaned in text else 0
                if phrase_hits:
                    exact_phrase_indices.add(idx)
                    hits[idx] += 5.0 + phrase_hits
            self._last_literal_phrase_indices = exact_phrase_indices
            return best(hits, top_k), int(np.count_nonzero(hits))
        elif all_tokens:
            # Short-token / symbol query (e.g. "c++", "a.b"): only exact phrase
            # matches can score, and every such chunk must contain all ASCII tokens.
            for idx in with_all([found.get(token) for token in dict.fromkeys(all_tokens)]).tolist():
                if allowed_indices is None or idx in allowed_indices:
                    text = text_of(idx)
                    phrase_hits = len(phrase_pattern.findall(text)) if cleaned in text else 0
                    if phrase_hits:
                        exact_phrase_indices.add(idx)
                        scores.append((idx, 5.0 + phrase_hits))
        else:
            # Non-ASCII / punctuation-only query: every passage is read.
            candidate_iter = (
                range(len(chunks))
                if allowed_indices is None
                else sorted(i for i in allowed_indices if 0 <= i < len(chunks))
            )
            for idx in candidate_iter:
                text = text_of(idx)
                score = 0.0
                # A literal substring is required before its word boundaries can match.
                phrase_hits = len(phrase_pattern.findall(text)) if cleaned in text else 0
                if phrase_hits:
                    exact_phrase_indices.add(idx)
                    score += 5.0 + phrase_hits
                if score > 0:
                    scores.append((idx, score))

        self._last_literal_phrase_indices = exact_phrase_indices
        if not scores:
            return [], 0
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k], len(scores)

    @staticmethod
    def _with_unread(
        dense: list[tuple[int, float]], sparse: list[tuple[int, float]], unread: set[int], top_k: int,
    ) -> list[tuple[int, float]]:
        """The dense results, with each passage the model has not read yet at the place that keywords give it.

        Otherwise every older passage gets points here that a new one can't get, and stands before it.
        """
        ranked = list(dense)
        for place, (row, _) in enumerate(sparse):
            if row in unread:
                place = min(place, len(ranked))
                ranked.insert(place, (row, ranked[min(place, len(ranked) - 1)][1]))
        return ranked[:top_k]

    def _reciprocal_rank_fusion(
        self,
        result_lists: list[list[tuple[int, float]]],
        k: int = 60,
        weights: list[float] | None = None,
    ) -> list[tuple[int, float]]:
        """Combine multiple result lists using RRF.

        RRF score = sum(1 / (k + rank_i)) for each result list
        """
        scores: dict[int, float] = {}

        weight_list = weights or [1.0] * len(result_lists)
        for results, weight in zip(result_lists, weight_list, strict=False):
            for rank, (idx, _) in enumerate(results):
                if idx not in scores:
                    scores[idx] = 0.0
                scores[idx] += weight / (k + rank + 1)

        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results

    def _dbsf_fusion(
        self,
        result_lists: list[list[tuple[int, float]]],
        weights: list[float] | None = None,
    ) -> list[tuple[int, float]]:
        """Distribution-Based Score Fusion (3-sigma normalization + convex combination)."""
        scores: dict[int, float] = {}
        weight_list = weights or [1.0] * len(result_lists)
        for results, weight in zip(result_lists, weight_list, strict=False):
            if not results or weight <= 0:
                continue
            raw = np.array([s for _, s in results], dtype=np.float64)
            mean = float(np.mean(raw))
            std = float(np.std(raw))
            if std > 1e-12:
                low = mean - 3.0 * std
                span = 6.0 * std
                normalized = np.clip((raw - low) / span, 0.0, 1.0)
            elif len(results) == 1:
                normalized = np.ones(1, dtype=np.float64)
            else:
                normalized = np.full(len(results), 0.5, dtype=np.float64)
            for (idx, _), norm_val in zip(results, normalized.tolist(), strict=False):
                scores[idx] = scores.get(idx, 0.0) + float(weight) * float(norm_val)

        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

    def _apply_dominance_guard(
        self,
        fused: list[tuple[int, float]],
        literal_results: list[tuple[int, float]],
        literal_weight: float,
        exact_phrase_indices: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Protect a unique dominant exact-phrase/identifier literal match from fusion tax."""
        if not fused or not literal_results or literal_weight <= 0:
            return fused
        exact_idx, top_lit = literal_results[0]
        if exact_phrase_indices is not None:
            # Only boost when a single chunk explicitly matched the exact phrase/identifier
            # (never on 6+ word non-phrase bag-of-words token overlap).
            if len(exact_phrase_indices) != 1 or exact_idx not in exact_phrase_indices:
                return fused
        else:
            # Legacy fallback when called directly without explicit phrase indices.
            if top_lit < 6.0:
                return fused
            if len(literal_results) > 1:
                second_lit = literal_results[1][1]
                if second_lit >= 6.0 or top_lit < second_lit * 1.5:
                    return fused
        if fused[0][0] == exact_idx:
            return fused
        top_fused_score = fused[0][1]
        boost_target = top_fused_score + max(abs(top_fused_score) * 0.05, 1e-6)
        updated: list[tuple[int, float]] = []
        found = False
        for idx, score in fused:
            if idx == exact_idx:
                updated.append((idx, max(score, boost_target)))
                found = True
            else:
                updated.append((idx, score))
        if not found:
            updated.append((exact_idx, boost_target))
        updated.sort(key=lambda x: (-x[1], x[0]))
        return updated

    def _fetch_documents_by_id(self, doc_ids: set[str]) -> dict[str, Document]:
        """Fetch only the documents referenced by candidate results.

        Uses targeted ``DocumentStore.get(doc_id)`` lookups instead of copying
        the full corpus via ``list()`` on every query, while staying compatible
        with custom stores or test hooks that directly override ``list`` on the
        store instance.
        """
        if not doc_ids:
            return {}
        docs_dict = getattr(self._docs, "__dict__", None)
        if not callable(getattr(self._docs, "get", None)) or (
            isinstance(docs_dict, dict) and ("list" in docs_dict or "get" in docs_dict)
        ):
            return {doc.id: doc for doc in self._docs.list() if doc.id in doc_ids}
        fetched: dict[str, Document] = {}
        for doc_id in doc_ids:
            doc = self._docs.get(doc_id)
            if doc is not None:
                fetched[doc_id] = doc
        return fetched

    def _rerank(
        self, query: str, candidates: list[tuple[int, float]], top_k: int,
        expected_generation: int | None = None, opening: int | None = None, shown: Shown | None = None,
    ) -> list[tuple[int, float]]:
        """Rerank candidates using cross-encoder."""
        if self._reranker is None or not candidates:
            return candidates[:top_k]

        with self._index_lock:
            self._check_index_generation(expected_generation)
            pair_indices = [idx for idx, _ in candidates if 0 <= idx < len(self._chunks)]
            # Names and dates in the opening can lack the search terms. Keep the original list for fallback.
            if opening is not None and top_k > 1 and len(pair_indices) == top_k and opening not in pair_indices:
                pair_indices[-1] = opening
            pairs = [(query, (shown.text(idx) if shown is not None else None) or searched_text(self._chunks[idx][1]))
                     for idx in pair_indices]

        if not pairs:
            return candidates[:top_k]

        try:
            check_view(self.view_ended)
            scores = self._reranker.predict(pairs)

            reranked = [
                (pair_indices[i], float(scores[i])) for i in range(len(scores))
            ]
            reranked.sort(key=lambda x: x[1], reverse=True)

            return reranked[:top_k]
        except Exception as e:
            # Only the type: the message can quote the question or chunk text.
            print(f"Warning: Reranking failed: {type(e).__name__}")
            return candidates[:top_k]

    def _apply_colbert_rerank(
        self,
        query: str,
        candidates: list[tuple[int, float]],
        top_k: int,
        expected_generation: int | None = None,
        enabled: bool | None = None,
    ) -> list[tuple[int, float]]:
        """Apply lightweight ColBERT-style late interaction reranking."""
        use_colbert = self._config.use_colbert if enabled is None else bool(enabled)
        if not candidates or not use_colbert:
            return candidates[:top_k]
        if not self._ensure_colbert_ready(force=use_colbert):
            return candidates[:top_k]
        try:
            query_embed = self._encode_colbert(query)
        except Exception as exc:
            print(f"Warning: ColBERT query encoding failed: {type(exc).__name__}")
            return candidates[:top_k]

        scored: list[tuple[int, float]] = []
        limit = min(len(candidates), self._config.colbert_top_k)
        with self._index_lock:
            self._check_index_generation(expected_generation)
            chunk_texts = [
                (idx, searched_text(self._chunks[idx][1]))
                for idx, _ in candidates[:limit]
                if idx < len(self._chunks)
            ]

        if not chunk_texts:
            return candidates[:top_k]

        batched_embeddings = None
        torch_mod, f_mod = _ensure_torch_loaded()
        if (
            self._colbert_tokenizer is not None
            and self._colbert_model is not None
            and torch_mod is not None
            and f_mod is not None
        ):
            try:
                batched_embeddings = self._encode_colbert_batch(
                    [text for _, text in chunk_texts]
                )
            except Exception as exc:
                print(
                    f"Warning: ColBERT batched encoding failed, falling back: {type(exc).__name__}"
                )
                batched_embeddings = None

        if batched_embeddings is not None and len(batched_embeddings) == len(chunk_texts):
            for (idx, _), chunk_embed in zip(chunk_texts, batched_embeddings, strict=True):
                try:
                    score = self._colbert_similarity(query_embed, chunk_embed)
                    scored.append((idx, score))
                except Exception as exc:
                    print(f"Warning: ColBERT similarity failed: {type(exc).__name__}")
                    continue
        else:
            for idx, text in chunk_texts:
                try:
                    chunk_embed = self._encode_colbert(text)
                    score = self._colbert_similarity(query_embed, chunk_embed)
                    scored.append((idx, score))
                except Exception as exc:
                    print(f"Warning: ColBERT chunk encoding failed: {type(exc).__name__}")
                    continue

        if not scored:
            return candidates[:top_k]
        scored.sort(key=lambda x: x[1], reverse=True)

        seen = set()
        refined: list[tuple[int, float]] = []
        for idx, score in scored:
            refined.append((idx, score))
            seen.add(idx)
            if len(refined) >= top_k:
                break
        if len(refined) < top_k:
            for idx, score in candidates:
                if idx not in seen:
                    refined.append((idx, score))
                if len(refined) >= top_k:
                    break
        self._last_colbert_stats = {
            "applied": True,
            "candidates": len(candidates),
            "scored": len(scored),
            "model": self._config.colbert_model,
        }
        return refined[:top_k]

    def _ensure_colbert_ready(self, force: bool = False) -> bool:
        """Lazy-load ColBERT model/tokenizer if enabled (thread-safe)."""
        if (not self._config.use_colbert and not force) or self._colbert_failed:
            return False
        if self._colbert_model is not None and self._colbert_tokenizer is not None:
            torch_mod, f_mod = _ensure_torch_loaded()
            return torch_mod is not None and f_mod is not None
        with self._colbert_lock:
            if (not self._config.use_colbert and not force) or self._colbert_failed:
                return False
            if self._colbert_model is not None and self._colbert_tokenizer is not None:
                torch_mod, f_mod = _ensure_torch_loaded()
                return torch_mod is not None and f_mod is not None
            torch_mod, f_mod = _ensure_torch_loaded()
            tok_cls, model_cls = _ensure_transformers_loaded()
            if tok_cls is None or model_cls is None or torch_mod is None or f_mod is None:
                self._colbert_failed = True
                print("Warning: transformers/torch not available. ColBERT disabled.")
                return False
            try:
                tokenizer = tok_cls.from_pretrained(self._config.colbert_model, local_files_only=True)
                model = model_cls.from_pretrained(self._config.colbert_model, local_files_only=True)
                model.eval()
                device = "cpu"
                if torch_mod.cuda.is_available():
                    device = "cuda"
                    model.to(device)
                self._colbert_device = device
                self._colbert_tokenizer = tokenizer
                self._colbert_model = model
                return True
            except Exception as exc:
                print(
                    f"Warning: Failed to load ColBERT model '{self._config.colbert_model}': {exc}"
                )
                self._colbert_failed = True
                return False

    def _encode_colbert(self, text: str):
        """Encode text into token embeddings for ColBERT scoring."""
        torch_mod, f_mod = _ensure_torch_loaded()
        if (
            self._colbert_tokenizer is None
            or self._colbert_model is None
            or torch_mod is None
            or f_mod is None
        ):
            raise RuntimeError("ColBERT model not available")
        inputs = self._colbert_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        inputs = {k: v.to(self._colbert_device) for k, v in inputs.items()}
        with torch_mod.no_grad():
            check_view(self.view_ended)
            outputs = self._colbert_model(**inputs)
        token_embeddings = outputs.last_hidden_state.squeeze(0)
        mask = inputs["attention_mask"].squeeze(0).bool()
        valid_embeddings = token_embeddings[mask]
        normalized = f_mod.normalize(valid_embeddings, p=2, dim=-1)
        return normalized

    def _encode_colbert_batch(self, texts: list[str]) -> list[Any]:
        """Batch-encode candidate passages in a single padded forward pass."""
        torch_mod, f_mod = _ensure_torch_loaded()
        if (
            self._colbert_tokenizer is None
            or self._colbert_model is None
            or torch_mod is None
            or f_mod is None
        ):
            raise RuntimeError("ColBERT model not available")
        if not texts:
            return []
        inputs = self._colbert_tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        inputs = {k: v.to(self._colbert_device) for k, v in inputs.items()}
        with torch_mod.no_grad():
            check_view(self.view_ended)
            outputs = self._colbert_model(**inputs)
        hidden = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].bool()
        embeddings: list[Any] = []
        for i in range(len(texts)):
            valid = hidden[i][attention_mask[i]]
            embeddings.append(f_mod.normalize(valid, p=2, dim=-1))
        return embeddings

    def _colbert_similarity(self, query_embed, passage_embed) -> float:
        """Compute ColBERT-style MaxSim similarity."""
        torch_mod, _ = _ensure_torch_loaded()
        if torch_mod is None:
            raise RuntimeError("ColBERT model not available")
        if query_embed.shape[0] == 0 or passage_embed.shape[0] == 0:
            return -1.0
        scores = torch_mod.matmul(query_embed, passage_embed.T)
        max_scores, _ = torch_mod.max(scores, dim=1)
        return float(max_scores.mean().item())

    def set_precision_mode(self, enable_colbert: bool) -> None:
        """Enable/disable late-interaction reranking dynamically."""
        enable = bool(enable_colbert)
        if self._config.use_colbert == enable:
            if enable:
                self._ensure_colbert_ready()
            return
        self._config.use_colbert = enable
        if enable:
            self._ensure_colbert_ready()

    def colbert_enabled(self) -> bool:
        """Return True if ColBERT precision mode is active."""
        return bool(self._config.use_colbert and self._colbert_model is not None)

    def precision_stats(self) -> dict[str, Any]:
        """Return latest ColBERT precision stats for telemetry."""
        return dict(self._last_colbert_stats)

    def set_rerank_mode(self, enabled: bool) -> None:
        """Enable/disable cross-encoder reranking on the fly."""
        if not enabled:
            self._config.use_reranking = False
            return
        self._config.use_reranking = bool(self._reranker)

    async def query(
        self,
        text: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        routing_params: dict[str, Any] | None = None,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve against one index generation. Start again when the index changed meanwhile, for a limited time."""
        if self._waited_already() or self._loader_building and top_k > 0:
            return self._give_up()
        interrupted = False
        give_up = float("inf")
        for attempt in count():
            await self._until_ready(built=interrupted)
            # A stopped build can clear the passages between the empty check and the question guard.
            generation = self._index_generation
            # Build on demand unless the loader is at it. Another writer may be indexing the first document: wait for it.
            if top_k > 0 and not self._chunks and not self._loader_building:
                if on_progress:
                    on_progress("Building retrieval index...", 0.0)
                await self._prepare(self._build_if_empty)
                generation = self._index_generation
                interrupted = True
            try:
                async with self._question(min(attempt, 1)):
                    results = await self._query_once(text, top_k, document_ids, routing_params, on_progress)
                    if not results and (self._index_building or self._index_generation != generation):
                        raise _IndexChangedDuringQuery  # It may have found an index that was just emptied.
                # New words may have no hits at all in the old passages. Leave the question
                # guard before waiting so the writer can publish the replacement.
                if not results and top_k > 0 and text.strip() and self._replacement_pending(document_ids):
                    give_up = min(give_up, time.monotonic() + WAIT_FOR_FILE)
                    if not await self._wait_for_replacement(generation, document_ids, give_up):
                        return self._give_up()
                    continue
                if attempt:
                    self._last_cache["index_changed"] = "retrieval_retried"
                self._note_question_search(results)
                return results
            except _IndexChangedDuringQuery:
                interrupted = True  # So the next try waits for the build.
                if self._loader_building:
                    return self._give_up()
                give_up = min(give_up, time.monotonic() + WAIT_FOR_FILE)
                # A delete can stop a build and start its own, so one more try is not always enough.
                if attempt and time.monotonic() >= give_up:
                    return self._give_up()

    def _waited_already(self) -> bool:
        """An answer can search many times. Only its first search waits for a long build."""
        search = question_search.get()
        return search is not None and search.interrupted and self._index_building

    def _give_up(self) -> list[RetrievalResult]:
        self._last_cache["index_changed"] = "retrieval_aborted"
        search = question_search.get()
        if search is not None:
            search.interrupted = True
        return []

    @property
    def _replacements(self) -> int:
        return len(self._replacement_ids)

    @contextmanager
    def replacing(self) -> Iterator[Callable[[Document], None]]:
        """Cover the store write, then only searches that include the changed file."""
        token = object()
        with self._index_lock:
            if not self.closed:
                self._replacement_ids[token] = None

        def stored(doc: Document) -> None:
            with self._index_lock:
                if token not in self._replacement_ids:
                    return
                current = self._stored.get(doc.id)
                if current is None or current.text != doc.text:
                    del self._replacement_ids[token]
                else:
                    for earlier, key in list(self._replacement_ids.items()):
                        if key == doc.id:
                            del self._replacement_ids[earlier]
                    self._replacement_ids[token] = doc.id

        try:
            yield stored
        finally:
            with self._index_lock:
                self._replacement_ids.pop(token, None)

    def _replacement_pending(self, document_ids: list[str] | None) -> bool:
        if not self._replacements:
            return False
        with self._index_lock:
            return any(key is None or not document_ids or key in document_ids for key in self._replacement_ids.values())

    async def _wait_for_replacement(self, generation: int, document_ids: list[str] | None, deadline: float) -> bool:
        search = question_search.get()
        while time.monotonic() < deadline and not (search is not None and search.interrupted):
            if self._index_generation != generation or not self._replacement_pending(document_ids):
                return True
            await asyncio.sleep(0.002)
        return False

    @contextmanager
    def hurry(self) -> Iterator[None]:
        """For a delete or a cleared cache: files that go in before it don't wait for slow questions."""
        with self._questions_done:
            self._hurried += 1
            self._questions_done.notify_all()
        try:
            yield
        finally:
            with self._questions_done:
                self._hurried -= 1

    def _build_if_empty(self) -> None:
        with self._index_write_lock:
            for _ in range(3):
                revision = self._docs.get_revision()
                if not self._chunks:
                    self.build()
                if self._docs.get_revision() == revision:
                    return  # Otherwise a document deleted meanwhile may have stopped the build and left the index empty.
            if not self._chunks:
                self._give_up()

    async def _prepare(self, step: Callable[[], None]) -> None:
        """Do what a question needs first, without stopping the app. Other questions wait until it is done."""

        async def work() -> None:
            try:
                await asyncio.to_thread(step)
            finally:
                with self._index_lock:
                    self._preparing -= 1

        with self._index_lock:
            self._preparing += 1
        task = asyncio.create_task(work())  # It goes on when this question is cancelled.
        while not task.done() and not self._building_graph:
            await asyncio.wait({task}, timeout=0.01)
        if task.done():
            task.result()
        await self._until_ready(built=True)

    async def _until_ready(self, built: bool = False) -> None:
        """Wait for a build another question started, and for a delete that came in during it and builds again."""
        built = built or bool(self._preparing)
        while self._preparing and not self._building_graph:
            await asyncio.sleep(0.01)
        give_up = time.monotonic() + WAIT_FOR_FILE
        while built and self._index_building and not self._loader_building and time.monotonic() < give_up:
            await asyncio.sleep(0.002)

    @asynccontextmanager
    async def _question(self, attempt: int = 0) -> AsyncIterator[None]:
        """Keep the next file out of the index until this question has its passages."""
        await self._until_ready()
        with self._index_lock:
            self._questions += 1
            self._second_tries += attempt
        try:
            # One file may be going in right now, which takes milliseconds. The one after it already waits for this question.
            give_up = time.monotonic() + WAIT_FOR_FILE
            while self._taking_in and time.monotonic() < give_up:
                await asyncio.sleep(0.002)
            yield
        finally:
            with self._questions_done:
                self._questions -= 1
                self._second_tries -= attempt
                self._questions_done.notify_all()

    async def _query_once(
        self,
        text: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        routing_params: dict[str, Any] | None = None,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> list[RetrievalResult]:
        """Execute hybrid retrieval query.

        1. Dense search for semantic matches
        2. Sparse BM25 search for keyword matches
        3. RRF fusion to combine results
        4. Cross-encoder reranking for precision
        """

        def emit(msg: str, val: float) -> None:
            if on_progress:
                on_progress(msg, val)

        self._last_cache = {}
        if top_k <= 0 or not self._chunks or not text.strip():
            return []

        # Inject query text for per-query weight computation
        params_with_query = dict(routing_params or {})
        params_with_query.setdefault("query", text)
        overrides = self._normalize_routing_params(params_with_query)
        # Get candidates from both methods in parallel
        # Keep evidence alternatives until all ranking stages have run. MMR
        # cannot select diverse evidence from a pool already cut to top_k.
        rerank_k = max(top_k, self._config.rerank_top_k)
        if overrides["diversity"] > 0:
            rerank_k = max(rerank_k, top_k * 4)
        allowed_ids = set(document_ids) if document_ids else None
        with self._index_lock:
            generation = self._index_generation
            source_revision = self._docs.get_revision()
            self._check_index_generation(generation)
            unread = set(self._no_vector) if self._embeddings is not None else set()
            allowed_indices = (
                {idx for idx, (doc_id, _) in enumerate(self._chunks) if doc_id in allowed_ids}
                if allowed_ids is not None else None
            )
        if allowed_indices is not None and not allowed_indices:
            return []
        if allowed_indices is not None:
            unread.intersection_update(allowed_indices)
        # Only the layer for agents says what may be shown. The app's own search reads the passages as they are stored.
        shown = None
        if (masked := params_with_query.get("_masked")) is not None:
            with self._index_lock:
                self._check_index_generation(generation)
                rows_of = {doc_id: self._doc_rows(doc_id) for doc_id in masked}
                versions = self._indexed_versions()
                replaced = {row for doc_id, rows in rows_of.items() for row in rows
                            if versions.get(doc_id) != masked[doc_id].version}
                if replaced:  # Their new text is not in the index yet, and what is masked in the old one is not known.
                    allowed_indices = (set(range(len(self._chunks))) if allowed_indices is None else allowed_indices) - replaced
                    unread -= replaced
                shown = Shown(self._chunks, allowed_indices, masked, rows_of)
                params_with_query["_word_weights"].update(
                    (term, shown.rarity(shown.get(self._bm25, term) if self._bm25 is not None else None))
                    for term in dict.fromkeys(self._lexical_query_tokens(text)))
        read = allowed_indices
        if shown is not None and shown.masked:  # The search model has read their values. Their words give them their place.
            read = (set(range(len(self._chunks))) if allowed_indices is None else allowed_indices) - shown.masked.keys()
            if self._embeddings is not None:
                unread |= shown.masked.keys()
        loop = asyncio.get_event_loop()

        async def run_dense():
            emit("Semantic search (dense)...", 0.1)

            if params_with_query.get("use_dense") is False:  # The caller wants to search by words only.
                return [], {}

            def _dense_in_context():
                self._last_cache = {}
                res = self._dense_search(text, rerank_k, read, generation)
                return res, dict(self._last_cache)

            dense_ctx = contextvars.copy_context()
            return await loop.run_in_executor(None, dense_ctx.run, _dense_in_context)

        async def run_sparse():
            emit("Keyword search (sparse)...", 0.3)
            return await loop.run_in_executor(
                None,
                self._sparse_search,
                text,
                rerank_k,
                overrides["title_boost"],
                overrides["heading_boost"],
                overrides.get("proximity_weight", 0.0),
                allowed_indices,
                generation,
                shown,
            )

        async def run_literal(pairs: bool = False):
            emit("Literal search...", 0.4)

            def _literal_in_context():
                self._last_literal_phrase_indices = None
                res, hits = self._literal_search(text, rerank_k, allowed_indices, generation, pairs, shown)
                return res, hits, self._last_literal_phrase_indices

            literal_ctx = contextvars.copy_context()
            return await loop.run_in_executor(None, literal_ctx.run, _literal_in_context)

        dense_task = asyncio.create_task(run_dense())
        sparse_task = asyncio.create_task(run_sparse())
        literal_task = asyncio.create_task(run_literal(pairs=bool(unread)))

        (
            (dense_results, dense_cache),
            sparse_results,
            (literal_results, literal_hits, exact_phrase_indices),
        ) = await asyncio.gather(dense_task, sparse_task, literal_task)
        self._check_index_generation(generation)

        if dense_cache:
            self._last_cache.update(dense_cache)
        if literal_hits:
            self._last_cache["literal_hits"] = literal_hits
        if unread and dense_results:
            # In a two-passage library BM25 can give every matching word zero weight.
            dense_results = self._with_unread(dense_results, sparse_results or literal_results, unread, rerank_k)

        # Handle fallback cases
        if not dense_results and not sparse_results and not literal_results:
            if unread:  # The literal search already counted pairs.
                return []
            # In a library of one or two files every word is common, and counts for nothing in the keyword search. Longer
            # words were counted by the literal search. Chinese, Japanese and Thai are searched by every two letters.
            literal_results, literal_hits, exact_phrase_indices = await run_literal(pairs=True)
            self._check_index_generation(generation)
            if not literal_results:
                return []
            self._last_cache["literal_hits"] = literal_hits

        emit("Fusing results...", 0.5)
        fusion_mode = str(
            params_with_query.get("fusion_mode") or self._config.fusion_mode or "rrf"
        ).lower()
        result_lists = [
            lst for lst in (dense_results, sparse_results, literal_results) if lst
        ]
        if len(result_lists) > 1:
            weights: list[float] = []
            for result_list in result_lists:
                if result_list is dense_results:
                    weights.append(overrides["dense_weight"])
                elif result_list is sparse_results:
                    weights.append(overrides["sparse_weight"])
                else:
                    weights.append(overrides["literal_weight"])
            if fusion_mode in ("cc_dbsf", "dbsf"):
                fused = self._dbsf_fusion(result_lists, weights=weights)
            else:
                fused = self._reciprocal_rank_fusion(result_lists, weights=weights)
            fused = self._apply_dominance_guard(
                fused,
                literal_results,
                overrides["literal_weight"],
                exact_phrase_indices=exact_phrase_indices,
            )
        else:
            fused = result_lists[0]
        before_reranking = fused

        use_reranking = (
            bool(params_with_query["use_reranking"])
            if params_with_query.get("use_reranking") is not None
            else self._config.use_reranking
        )
        use_colbert = (
            bool(params_with_query["use_colbert"])
            if params_with_query.get("use_colbert") is not None
            else self._config.use_colbert
        )

        # Both changes to the reranker's list were measured with these models only.
        light = (
            self._config.embedding_model.startswith("hotchpotch/bekko-")
            and self._config.reranker_model.startswith("cross-encoder/ettin-reranker-")
        )
        if use_reranking and self._reranker and light:
            # Keep fusion order within each group, including the protected literal at the front.
            first = {i for seq in (dense_results, sparse_results) for i, _ in seq[:10]}
            if (
                literal_results and overrides["literal_weight"] > 0
                and exact_phrase_indices == {literal_results[0][0]}
            ):
                first.add(literal_results[0][0])
            fused = sorted(fused, key=lambda pair: pair[0] not in first)
        fused = fused[:rerank_k]

        # Rerank if enabled (Slowest step, run in executor)
        if use_reranking and self._reranker:
            emit("Reranking candidates...", 0.6)
            one_document = allowed_indices and allowed_ids and len(allowed_ids) == 1
            opening = min(allowed_indices) if light and one_document else None
            final_results = await loop.run_in_executor(
                None, contextvars.copy_context().run, self._rerank, text, fused, rerank_k, generation, opening, shown
            )
        else:
            final_results = fused

        # A reranker that failed hands its list back as it was.
        reranked = final_results if use_reranking and self._reranker and final_results != fused else []
        self._last_colbert_stats = {
            "applied": False,
            "candidates": len(final_results),
            "scored": 0,
        }
        if use_colbert:
            emit("Applying ColBERT rerank...", 0.8)

            def _colbert_in_context():
                self._last_colbert_stats = {
                    "applied": False,
                    "candidates": len(final_results),
                    "scored": 0,
                }
                res = self._apply_colbert_rerank(
                    text,
                    final_results,
                    rerank_k,
                    generation,
                    True,
                )
                return res, dict(self._last_colbert_stats)

            colbert_ctx = contextvars.copy_context()
            final_results, colbert_stats = await loop.run_in_executor(
                None, colbert_ctx.run, _colbert_in_context
            )
            self._last_colbert_stats = colbert_stats

        emit("Finalizing results...", 0.9)
        final_results = self._apply_recency_boost(
            final_results,
            recency_weight=overrides["recency_weight"],
            half_life_days=overrides["recency_half_life_days"],
        )
        final_results.sort(key=lambda x: x[1], reverse=True)
        candidates = final_results
        final_results = await loop.run_in_executor(
            None,
            self._apply_diversity_rerank,
            final_results,
            top_k,
            overrides["diversity"],
        )

        with self._index_lock:
            self._check_index_generation(generation)
            needed_doc_ids = {
                self._chunks[idx][0]
                for idx, _ in final_results
                if 0 <= idx < len(self._chunks)
            }
        id_to_doc = self._fetch_documents_by_id(needed_doc_ids)
        results: list[RetrievalResult] = []

        with self._index_lock:
            self._check_index_generation(generation)
            retrieval_method = (
                "hybrid"
                if len(result_lists) > 1
                else (
                    "dense"
                    if dense_results
                    else "sparse"
                    if sparse_results
                    else "literal"
                )
            )

            for idx, score in final_results:
                if idx < len(self._chunks):
                    doc_id, chunk = self._chunks[idx]
                    if allowed_ids is not None and doc_id not in allowed_ids:
                        continue
                    doc = id_to_doc.get(doc_id)
                    digest = self._indexed_source_hashes.get(doc_id, "")
                    if (not doc or digest != self.compute_content_hash(doc.text)
                            or not 0 <= chunk.start_char <= chunk.end_char <= len(doc.text)
                            or doc.text[chunk.start_char:chunk.end_char] != chunk.text):
                        self._last_cache["source_changed"] = "retrieval_aborted"
                        continue

                    extra_context = []
                    if self._config.raptor and doc_id in self._trees:
                        from .hierarchy import HierarchicalRetriever

                        hr = HierarchicalRetriever(self._trees[doc_id])
                        extra_context = hr.get_context_chain(f"{chunk.index}")

                    # Create a transient document for the chunk
                    chunk_text = chunk.text
                    if extra_context:
                        context_str = "\n".join(extra_context)
                        chunk_text = f"[Hierarchy Context]\n{context_str}\n\n[Chunk Content]\n{chunk.text}"

                    chunk_doc = Document(
                        id=f"{doc.id}-{chunk.index}",
                        title=doc.title,
                        text=chunk_text,
                        metadata=doc.metadata,
                    )
                    results.append(
                        RetrievalResult(
                            document=chunk_doc,
                            score=score,
                            chunk_text=chunk.text,
                            retrieval_method=retrieval_method,
                            chunk_id=f"{doc.id}-{chunk.index}",
                            start_char=chunk.start_char,
                            end_char=chunk.end_char,
                            source_document_id=doc.id,
                            source_digest=self._stored_digest(doc_id, digest),
                        )
                    )

            # Only the gatherer asks for the shortlist below top_k. Report
            # its ranks after the source check so failed attempts leave none.
            ranks = params_with_query.get("_candidate_ranks")
            if isinstance(ranks, dict):
                candidate_ids = [self._chunks[i][0] for i, _ in candidates if 0 <= i < len(self._chunks)]
            # What each score is made of: (place in the list, score) by passage.
            score_parts = params_with_query.get("_score_parts")
            if isinstance(score_parts, dict):
                score_parts.clear()
                for name, ranked in (("words", sparse_results), ("exact", literal_results), ("meaning", dense_results),
                                     ("fused", before_reranking), ("rerank", reranked)):
                    for place, (i, value) in enumerate(ranked, 1):
                        if 0 <= i < len(self._chunks):
                            score_parts.setdefault(f"{self._chunks[i][0]}-{self._chunks[i][1].index}", {})[name] = (place, value)

        if self._sources_changed(results, source_revision):
            raise _IndexChangedDuringQuery("Source documents changed during retrieval")
        if isinstance(ranks, dict):
            for rank, doc_id in enumerate(candidate_ids, 1):
                ranks.setdefault(doc_id, rank)
        return results

    def _sources_changed(self, results: list[RetrievalResult], revision: str) -> bool:
        """True when a document behind these results was deleted or replaced since ``revision``. Other uploads don't matter."""
        if self._docs.get_revision() == revision:
            return False
        ids = {result.source_document_id for result in results}
        stored = self._fetch_documents_by_id(ids)
        return any(doc_id not in stored or self._indexed_source_hashes.get(doc_id) != self.compute_content_hash(stored[doc_id].text)
                   for doc_id in ids)

    def get_last_cache_info(self) -> dict[str, Any]:
        return dict(self._last_cache)

    def _model_state(self, kind: str) -> str:
        """ready, indexing, no_vectors, loading, missing, needs_extra, failed, or pending (nobody asked for it yet)."""
        loaded, failed = ((self._embedder, self._embedder_failed) if kind == "embedding_model"
                          else (self._reranker, self._reranker_failed))
        if loaded:
            with self._index_lock:
                missing = kind == "embedding_model" and len(self._missing())
                if missing:
                    if self._vectors_failed and not (self.loading() or self._index_building):
                        return "no_vectors"
                    return "indexing" if missing == len(self._chunks) else "catching_up"
            return "ready"
        if failed:
            return self._model_trouble.get(kind, "failed")
        return "loading" if self.loading() else "pending"

    def get_model_status(self) -> dict[str, Any]:
        """Get loading status of internal models (G1)."""
        status = {
            "deployment_profile": self._config.deployment_profile,
            "backend_map": dict(self._config.backend_map),
            "embedding_model": {
                "name": self._config.embedding_model,
                "status": self._model_state("embedding_model"),
                "is_local": os.path.isdir(self._config.embedding_model)
                if self._config.embedding_model
                else False,
                "backend_id": self._config.backend_map.get("embedding", ""),
            },
            "reranker_model": {
                "name": self._config.reranker_model,
                "status": self._model_state("reranker_model"),
                "is_local": os.path.isdir(self._config.reranker_model)
                if self._config.reranker_model
                else False,
                "backend_id": self._config.backend_map.get("reranker", ""),
            },
        }
        return status

    def get_readiness_snapshot(self) -> dict[str, Any]:
        """Return non-invasive retrieval readiness facts."""
        docs = self._stored.list()
        chunk_count = len(self._chunks)
        embedding_count = chunk_count - len(self._missing())
        sparse_ready = bool(self._bm25 and self._tokenized_corpus)
        dense_ready = self._embeddings is not None and embedding_count > 0
        model_status = self.get_model_status()
        bq_enabled = bool(getattr(self, "_bq_enabled", False))
        bq_ready = bool(getattr(self, "_bq_ready", False))

        return {
            "document_count": len(docs),
            "chunk_count": chunk_count,
            "embedding_count": embedding_count,
            "sparse_ready": sparse_ready,
            "dense_ready": dense_ready,
            "bq_enabled": bq_enabled,
            "bq_ready": bq_ready,
            "index_ready": len(docs) == 0 or chunk_count > 0,
            "model_status": model_status,
            "config": {
                "embedding_model": self._config.embedding_model,
                "reranker_model": self._config.reranker_model,
                "use_reranking": self._config.use_reranking,
                "use_colbert": self._config.use_colbert,
                "raptor": self._config.raptor,
                "graph": self._config.graph,
                "deployment_profile": self._config.deployment_profile,
            },
        }

    def get_corpus_manifest(self) -> dict[str, Any]:
        """Return a content-safe corpus manifest for eval reproducibility."""
        documents = sorted(self._docs.list(), key=lambda doc: doc.id)
        document_hashes = []
        secret_terms = (
            "apikey",
            "authorization",
            "token",
            "secret",
            "password",
            "credential",
        )
        for doc in documents:
            metadata = {
                key: value
                for key, value in sorted((doc.metadata or {}).items())
                if not any(
                    term in re.sub(r"[^a-z0-9]", "", key.lower())
                    for term in secret_terms
                )
            }
            payload = {
                "id": doc.id,
                "title": doc.title,
                "text_sha256": hashlib.sha256(doc.text.encode("utf-8")).hexdigest(),
                "metadata": metadata,
            }
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            ).hexdigest()
            document_hashes.append({"id": doc.id, "title": doc.title, "sha256": digest})

        fingerprint_payload = {
            "documents": document_hashes,
            "chunk_count": len(self._chunks),
            "embedding_count": len(self._chunks) - len(self._missing()),
            "corpus_version": self.get_corpus_version(),
        }
        fingerprint = hashlib.sha256(
            json.dumps(
                fingerprint_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()

        return {
            "fingerprint": fingerprint,
            "document_count": len(documents),
            "chunk_count": len(self._chunks),
            "embedding_count": len(self._chunks) - len(self._missing()),
            "corpus_version": self.get_corpus_version(),
            "documents": document_hashes,
        }

    def get_runtime_profile(self) -> dict[str, Any]:
        return {
            "deployment_profile": self._config.deployment_profile,
            "backends": dict(self._config.backend_map),
            "fallbacks": dict(self._config.fallback_map),
            "embedding_model": self._config.embedding_model,
            "reranker_model": self._config.reranker_model,
            "chunking_strategy": self._config.chunking_strategy.value,
        }


# Backward compatibility: alias for the old class name
class RetrievalEngine(HybridRetrievalEngine):
    """Alias for backward compatibility with existing code."""

    def __init__(self, documents: DocumentStore) -> None:
        # Use a simpler config for backward compat
        config = HybridConfig(
            use_reranking=False,  # Don't require reranking for basic usage
            chunking_strategy=ChunkingStrategy.FIXED,  # Original behavior
        )
        super().__init__(documents, config)


__all__ = [
    "RetrievalResult",
    "HybridRetrievalEngine",
    "RetrievalEngine",
    "HybridConfig",
]

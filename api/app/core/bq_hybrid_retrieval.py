"""Hybrid retrieval engine with optional binary-quantized search (Milvus HAMMING).

This wraps the existing HybridRetrievalEngine and adds a binary retrieval mode
that uses the in-process Milvus-compatible store for memory-efficient search.
"""

from __future__ import annotations

from ..embedding_profiles import embedding_fingerprint

import asyncio
import contextvars
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .answer_budget import optional
from .binary_quantization import (
    BQ_VERSION,
    batch_float32_to_binary,
    float32_to_binary,
    validate_dimension,
)
from .binary_vector_store import (
    _POPCOUNT_LUT,
    MilvusChunk,
    MilvusSearchResult,
    MilvusVectorStore,
)
from .bq_retrieval import BQRetrievalConfig, RetrievalDebug, RetrievalModeV2, RetrievalTimings
from .chunking import Chunk
from .documents import Document
from .hybrid_retrieval import (
    DEFAULT_INDEX_DIR,
    HybridConfig,
    HybridRetrievalEngine,
    RetrievalResult,
    WAIT_FOR_FILE,
    _IndexChangedDuringQuery,
    _ReconfigurationRejected,
    question_search,
)
from .passages import searched_text

_last_bq_debug: contextvars.ContextVar[RetrievalDebug | None] = contextvars.ContextVar(
    "last_bq_debug", default=None
)
_bq_hybrid_shortlist_active: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "bq_hybrid_shortlist_active", default=None
)
_FALLBACK_TO_FLOAT32 = object()


class BQHybridRetrievalEngine(HybridRetrievalEngine):
    """Hybrid retrieval engine with binary quantization mode.

    When binary mode is enabled, searches run against a binary vector store
    (HAMMING distance). Float32 hybrid retrieval is still available for
    fallback or when binary mode is disabled.
    """

    def __init__(
        self,
        documents,
        config: HybridConfig | None = None,
        bq_config: BQRetrievalConfig | None = None,
        bq_enabled: bool = False,
        persist_path: str | Path | None = DEFAULT_INDEX_DIR,
        load_models: bool = True,
    ) -> None:
        super().__init__(documents, config=config, persist_path=persist_path, load_models=load_models)
        self._bq_config = bq_config or BQRetrievalConfig(default_mode=RetrievalModeV2.FLOAT32)
        self._bq_enabled = bool(bq_enabled) or self._bq_config.default_mode == RetrievalModeV2.BINARY
        self._bq_store: MilvusVectorStore | None = None
        self._bq_initialized = False
        self._bq_ready = False
        self._bq_embedding_dim = int(self._bq_config.embedding_dim or 0)
        self._last_bq_error: str | None = None
        self._bq_bits_key: tuple[int, int, str, bool] | None = None
        self._bq_bits_matrix: np.ndarray | None = None

    def reconfigure(self, config: HybridConfig, rebuild: bool | None = None) -> bool:
        with self._mutating_index():
            prev_model = self._bq_config.embedding_model
            prev_bq_state = (
                self._bq_store,
                self._bq_initialized,
                self._bq_ready,
                self._bq_bits_key,
                self._bq_bits_matrix,
            )
            model_changed = config.embedding_model != self._config.embedding_model
            if model_changed or prev_model != config.embedding_model:
                self._bq_config.embedding_model = config.embedding_model
                if model_changed:
                    self._bq_store = None
                    self._bq_initialized = False
                    self._bq_ready = False
                    self._bq_bits_key = None
                    self._bq_bits_matrix = None
            try:
                rebuilt = super()._reconfigure(config, rebuild)
            except _ReconfigurationRejected:
                self._bq_config.embedding_model = prev_model
                (
                    self._bq_store,
                    self._bq_initialized,
                    self._bq_ready,
                    self._bq_bits_key,
                    self._bq_bits_matrix,
                ) = prev_bq_state
                raise
            except Exception:
                self._bq_config.embedding_model = self._config.embedding_model
                raise
            self._bq_config.embedding_model = self._config.embedding_model
            return rebuilt

    def set_bq_config(
        self,
        config: BQRetrievalConfig,
        enabled: bool | None = None,
        rebuild: bool = True,
    ) -> None:
        with self._mutating_index():
            self._set_bq_config(config, enabled, rebuild)

    def _set_bq_config(self, config: BQRetrievalConfig, enabled: bool | None, rebuild: bool) -> None:
        """Update binary retrieval configuration and optionally rebuild the index."""
        previous = self._bq_config
        self._bq_config = config
        self._bq_enabled = bool(enabled) if enabled is not None else self._bq_enabled
        if enabled is None and self._bq_config.default_mode == RetrievalModeV2.BINARY:
            self._bq_enabled = True
        if not self._bq_enabled:
            self._try_binary_update(self._clear_binary)

        index_fields = ("embedding_dim", "embedding_model", "bq_config", "milvus_config")
        if any(getattr(previous, f) != getattr(self._bq_config, f) for f in index_fields):
            self._bq_store = None
            self._bq_initialized = False
            self._bq_ready = False
            self._bq_bits_key = None
            self._bq_bits_matrix = None

        if rebuild and self._bq_enabled and self._chunks and self._embeddings is not None:
            self._try_binary_update(self._build_bq_index)

    def _try_binary_update(self, update: Callable[[], None]) -> None:
        """Degrade only the optional binary stage; preserve a healthy base index.

        Callers keep their outer generation boundary active so readers cannot
        see a partial binary update. Base build/index/load failures still
        propagate through the all-index fail-closed mutation handler.
        """
        self._bq_ready = False
        self._last_bq_error = None
        try:
            update()
        except Exception as error:
            # Discard a possibly partially updated binary handle, not the
            # coherent float/BM25 index produced before this optional stage.
            self._bq_store = None
            self._bq_initialized = False
            self._bq_ready = False
            self._last_bq_error = f"Binary index update failed ({type(error).__name__})"

    def _clear_binary(self) -> None:
        self._bq_ready = False
        self._bq_bits_key = None
        self._bq_bits_matrix = None
        if self._bq_store is not None:
            self._bq_store.clear()

    def _words_first(self) -> bool:
        return not self._bq_enabled and super()._words_first()  # Binary rows are added file by file, from the vectors.

    def _vectors_added(self) -> None:
        if self._bq_enabled:
            self._try_binary_update(self._build_bq_index)

    def get_last_bq_debug(self) -> dict[str, Any]:
        """Return the last binary retrieval debug payload (if any)."""
        debug = _last_bq_debug.get()
        return debug.to_dict() if debug else {}

    def get_retrieval_mode_flags(self) -> int:
        mode = super().get_retrieval_mode_flags()
        try:
            from .cache import RetrievalMode
        except Exception:
            return mode
        if self._bq_enabled and self._bq_config.default_mode == RetrievalModeV2.BINARY:
            mode |= int(RetrievalMode.BINARY)
        return int(mode)

    def _ensure_bq_store(self, embedding_dim: int) -> MilvusVectorStore:
        """Ensure the binary store exists and matches the embedding dimension."""
        if self._bq_store is None or self._bq_embedding_dim != embedding_dim:
            self._bq_embedding_dim = embedding_dim
            self._bq_store = MilvusVectorStore(
                config=self._bq_config.milvus_config,
                embedding_dim=embedding_dim,
                bq_config=self._bq_config.bq_config,
            )
            self._bq_store.set_embedding_version(embedding_fingerprint(self._bq_config.embedding_model))
            self._bq_initialized = False
            self._bq_ready = False

        if not self._bq_initialized:
            self._bq_store.connect()
            self._bq_store.create_collection(drop_existing=True)
            self._bq_initialized = True

        return self._bq_store

    def _build_bq_index(self) -> None:
        """Build or rebuild the binary index from current chunks + embeddings."""
        self._last_bq_error = None
        if not self._bq_enabled or self._missing() or not self._chunks:
            self._clear_binary()
            return

        embedding_dim = int(self._embeddings.shape[1])
        if not validate_dimension(embedding_dim):
            self._last_bq_error = (
                f"Embedding dim {embedding_dim} not divisible by 8; "
                "binary quantization disabled."
            )
            self._bq_ready = False
            return

        store = self._ensure_bq_store(embedding_dim)
        store.clear()

        docs = {doc.id: doc for doc in self._docs.list()}
        try:
            bq_vectors = batch_float32_to_binary(self._embeddings, self._bq_config.bq_config)
        except Exception as exc:
            self._last_bq_error = f"Binary quantization failed: {exc}"
            self._bq_ready = False
            return

        chunks: list[MilvusChunk] = []
        for idx, (doc_id, chunk) in enumerate(self._chunks):
            doc = docs.get(doc_id)
            if not doc:
                continue
            if idx >= len(bq_vectors):
                continue
            chunks.append(
                self._build_milvus_chunk(
                    doc=doc,
                    chunk=chunk,
                    bq_vector=bq_vectors[idx],
                )
            )

        if not chunks:
            self._bq_ready = False
            return

        store.bulk_insert(chunks)
        store.build_index()
        self._bq_ready = True

    def _reindex_bq_docs(self, doc_ids: set[str]) -> None:
        """Update binary index for a subset of documents."""
        if not self._bq_enabled or not doc_ids:
            return
        embedding_dim = int(self._embeddings.shape[1])
        if not validate_dimension(embedding_dim):
            self._bq_ready = False
            return

        store = self._ensure_bq_store(embedding_dim)
        for doc_id in doc_ids:
            store.delete_by_doc_id(doc_id)

        docs = {doc.id: doc for doc in self._docs.list()}
        indices = sorted(i for doc_id in doc_ids for i in self._doc_rows(doc_id))
        if not indices:
            self._bq_ready = True
            return

        try:
            bq_vectors = batch_float32_to_binary(self._embeddings[indices], self._bq_config.bq_config)
        except Exception:
            self._bq_ready = False
            return

        chunks: list[MilvusChunk] = []
        for local_idx, global_idx in enumerate(indices):
            doc_id, chunk = self._chunks[global_idx]
            doc = docs.get(doc_id)
            if not doc:
                continue
            chunks.append(
                self._build_milvus_chunk(
                    doc=doc,
                    chunk=chunk,
                    bq_vector=bq_vectors[local_idx],
                )
            )

        if chunks:
            order = {key: i for i, key in enumerate(docs)} if indices[0] < len(self._chunks) - len(indices) else None
            store.bulk_insert(chunks, document_order=order)
            store.build_index()
            self._bq_ready = True

    def _build_milvus_chunk(
        self,
        doc: Document,
        chunk: Chunk,
        bq_vector: bytes,
    ) -> MilvusChunk:
        source = (
            doc.metadata.get("source")
            or doc.metadata.get("filename")
            or doc.title
        )
        metadata: dict[str, Any] = {
            "chunk_index": chunk.index,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "doc_title": doc.title,
            "doc_metadata": dict(doc.metadata or {}),
        }
        if chunk.metadata:
            metadata.update(chunk.metadata)
        return MilvusChunk(
            doc_id=doc.id,
            chunk_id=f"{doc.id}-{chunk.index}",
            source=str(source),
            text=chunk.text,
            metadata=metadata,
            bq_vector=bq_vector,
        )

    def clear(self, include_disk: bool = True) -> bool:
        cleared = self.clear_cache(include_disk=include_disk)
        if self._bq_store:
            self._bq_store.clear()
        self._bq_initialized = False
        self._bq_ready = False
        return cleared

    def load_index(
        self,
        index_name: str = "default",
        on_progress: Callable[[str, int, int, str | None], None] | None = None,
    ) -> bool:
        with self._mutating_index():
            loaded = super().load_index(index_name=index_name, on_progress=on_progress)
            if loaded and self._bq_enabled:
                self._try_binary_update(self._build_bq_index)
            return loaded

    def _documents_changed(self, doc_ids: set[str]) -> None:
        if not self._bq_enabled or self._missing() or not self._chunks:
            self._try_binary_update(self._clear_binary)
            return
        # Subset updates require a complete existing binary store. Capture
        # readiness before the optional-stage wrapper resets it; a prior
        # failure may have discarded the handle or left partial contents.
        complete_store = (
            self._bq_ready and self._bq_initialized and self._bq_store is not None
            and self._embeddings is not None
            and self._bq_embedding_dim == int(self._embeddings.shape[1])
        )
        if complete_store:
            self._try_binary_update(lambda: self._reindex_bq_docs(doc_ids))
        else:
            self._try_binary_update(self._build_bq_index)

    def _reset_index_data(self) -> None:
        super()._reset_index_data()
        self._clear_binary()

    def _get_or_build_bq_bits_matrix(
        self,
        embeddings: np.ndarray,
        bits_key: tuple[int, int, str, bool],
    ) -> np.ndarray:
        """Return cached packed uint8 bit-matrix for Hamming shortlist search."""
        with self._index_lock:
            if self._bq_bits_key == bits_key and self._bq_bits_matrix is not None:
                return self._bq_bits_matrix

        arr = np.asarray(embeddings, dtype=np.float32)
        bq_cfg = self._bq_config.bq_config
        if bq_cfg.normalize:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            arr = arr / norms
        if bq_cfg.rule != "sign_threshold_0":
            raise ValueError(f"Unknown quantization rule: {bq_cfg.rule}")
        bits = (arr >= 0).astype(np.uint8)
        packed = np.packbits(bits, axis=1, bitorder="big")

        with self._index_lock:
            if (
                not self._index_building
                and (
                    self._index_generation,
                    id(self._embeddings),
                    bq_cfg.rule,
                    bq_cfg.normalize,
                )
                == bits_key
            ):
                self._bq_bits_key = bits_key
                self._bq_bits_matrix = packed
        return packed

    def _dense_search(
        self,
        query: str,
        top_k: int,
        allowed_indices: set[int] | None = None,
        expected_generation: int | None = None,
    ) -> list[tuple[int, float]]:
        """Dense search using optional two-stage BQ Hamming shortlist + exact float32 rescore."""
        active = _bq_hybrid_shortlist_active.get()
        if active is None:
            active = bool(self._bq_config.bq_hybrid_shortlist)
        with self._index_lock:
            active = active and not self._missing()
        if not active:
            return super()._dense_search(
                query,
                top_k,
                allowed_indices=allowed_indices,
                expected_generation=expected_generation,
            )

        with self._index_lock:
            self._check_index_generation(expected_generation)
            embedder = self._embedder
            embeddings = self._embeddings
            cache_key = self._embedding_cache_key(query)
            norms_key = (self._index_generation, id(embeddings))
            document_norms = (
                self._embedding_norms if self._embedding_norms_key == norms_key else None
            )
            bq_cfg = self._bq_config.bq_config
            bits_key = (
                self._index_generation,
                id(embeddings),
                bq_cfg.rule,
                bq_cfg.normalize,
            )

        if embedder is None or embeddings is None:
            self._last_cache = {"embedding_cache": "skipped"}
            return []

        if embeddings.ndim != 2 or not validate_dimension(int(embeddings.shape[1])):
            return super()._dense_search(
                query,
                top_k,
                allowed_indices=allowed_indices,
                expected_generation=expected_generation,
            )

        cached = self._cache_manager.embeddings.get(cache_key)
        if cached is not None:
            query_embedding = np.asarray(cached, dtype=np.float32)
            self._last_cache = {"embedding_cache": "hit"}
        else:
            encoded = self._encode_question(embedder, query)
            if encoded is None:
                return []
            query_embedding = np.asarray(encoded, dtype=np.float32)
            self._cache_manager.embeddings.set(cache_key, query_embedding.tolist())
            self._last_cache = {"embedding_cache": "miss"}

        if query_embedding.ndim != 1 or len(query_embedding) != embeddings.shape[1]:
            return super()._dense_search(
                query,
                top_k,
                allowed_indices=allowed_indices,
                expected_generation=expected_generation,
            )

        query_norm = float(np.linalg.norm(query_embedding))
        if not np.isfinite(query_norm) or query_norm <= 0.0:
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

        stage1_k = max(top_k * 4, int(self._bq_config.stage1_candidates))
        if len(indices) > stage1_k:
            try:
                bits_matrix = self._get_or_build_bq_bits_matrix(embeddings, bits_key)
                query_bq = float32_to_binary(query_embedding, bq_cfg)
            except ValueError:
                return super()._dense_search(
                    query,
                    top_k,
                    allowed_indices=allowed_indices,
                    expected_generation=expected_generation,
                )
            query_bits = np.frombuffer(query_bq, dtype=np.uint8)
            xor = np.bitwise_xor(bits_matrix[indices], query_bits)
            hamming_dists = _POPCOUNT_LUT[xor].sum(axis=1)
            part = np.argpartition(hamming_dists, stage1_k - 1)[:stage1_k]
            shortlist_indices = indices[part]
        else:
            shortlist_indices = indices

        cand_vecs = embeddings[shortlist_indices]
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

    def _should_use_bq_hybrid_shortlist(self, routing_params: dict[str, Any] | None) -> bool:
        raw_mode = (
            str(routing_params.get("retrieval_mode", "")).strip().lower()
            if routing_params and "retrieval_mode" in routing_params
            else ""
        )
        if raw_mode == "binary_hybrid":
            return True
        if raw_mode in {"float32", "binary", "bq", "hamming"}:
            return False
        return bool(self._bq_config.bq_hybrid_shortlist)

    def _make_binary_ready(self) -> None:
        with self._mutating_index():
            if not self._bq_ready:
                self._try_binary_update(self._build_bq_index)

    async def query(
        self,
        text: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        routing_params: dict[str, Any] | None = None,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> list[RetrievalResult]:
        if not text.strip() or top_k <= 0:
            _last_bq_debug.set(None)
            return []
        if self._waited_already():
            return self._give_up()
        give_up = time.monotonic() + WAIT_FOR_FILE
        while True:
            await self._until_ready(built=True)  # For a build that is under way, also one that nobody asked for.
            generation = self._index_generation
            results = await self._query_in_mode(text, top_k, document_ids, routing_params, on_progress)
            if self._last_cache.get("index_changed") != "retrieval_aborted":
                if results or not self._replacement_pending(document_ids):
                    self._note_question_search(results)
                    return results
                if not optional("search_retry") or not await self._wait_for_replacement(generation, document_ids, give_up):
                    return self._give_up()
                if not optional("search_retry"):
                    return self._give_up()
                continue
            search = question_search.get()
            if time.monotonic() >= give_up or (search is not None and search.interrupted) or not optional("search_retry"):
                return self._give_up()

    async def _query_in_mode(
        self,
        text: str,
        top_k: int,
        document_ids: list[str] | None,
        routing_params: dict[str, Any] | None,
        on_progress: Callable[[str, float], None] | None,
    ) -> list[RetrievalResult]:
        self._last_cache = {}
        async with self._question():
            building = self._index_building
        if building:
            self._last_cache["index_changed"] = "retrieval_aborted"
            return []

        if self._should_use_bq_hybrid_shortlist(routing_params):
            total_start = time.perf_counter()
            token = _bq_hybrid_shortlist_active.set(True)
            try:
                results = await super().query(
                    text,
                    top_k=top_k,
                    document_ids=document_ids,
                    routing_params=routing_params,
                    on_progress=on_progress,
                )
            finally:
                _bq_hybrid_shortlist_active.reset(token)
            timings = RetrievalTimings(
                t_total_ms=(time.perf_counter() - total_start) * 1000
            )
            _last_bq_debug.set(
                RetrievalDebug(
                    mode="binary_hybrid",
                    top_k=top_k,
                    candidates_searched=max(top_k * 4, int(self._bq_config.stage1_candidates)),
                    results_returned=len(results),
                    timings=timings,
                    chunk_ids=[r.chunk_id for r in results],
                    embedding_version=embedding_fingerprint(self._bq_config.embedding_model),
                    quantization_version=self._bq_config.bq_config.version or BQ_VERSION,
                )
            )
            return results

        if not self._should_use_binary(routing_params):
            _last_bq_debug.set(None)
            token = _bq_hybrid_shortlist_active.set(False)
            try:
                return await super().query(
                    text,
                    top_k=top_k,
                    document_ids=document_ids,
                    routing_params=routing_params,
                    on_progress=on_progress,
                )
            finally:
                _bq_hybrid_shortlist_active.reset(token)

        if not self._chunks:
            await self._prepare(self._build_if_empty)

        with self._index_lock:
            missing = bool(self._missing())
            binary_buildable = (
                bool(self._chunks) and not missing
                and validate_dimension(int(self._embeddings.shape[1]))
            )
        # Missing or unaligned embeddings cannot become binary-ready until the
        # base index changes. A futile per-query mutation invalidates otherwise
        # correct float/BM25 answer caches. Transient store failures still retry.
        if not self._bq_ready and binary_buildable:
            await self._prepare(self._make_binary_ready)

        if not binary_buildable or not self._bq_ready:
            # Ordinary search keeps the caller's weights and finds unread passages by their words.
            fallback_debug = self._fallback_debug(
                top_k, RetrievalTimings(),
                "Some passages have no vector yet" if missing else self._last_bq_error or "Binary index unavailable",
            )
            token = _bq_hybrid_shortlist_active.set(False)
            try:
                fallback_results = await super().query(
                    text,
                    top_k=top_k,
                    document_ids=document_ids,
                    routing_params=routing_params,
                    on_progress=on_progress,
                )
            finally:
                _bq_hybrid_shortlist_active.reset(token)
            if self._last_cache.get("embedding_cache") in {"skipped", "failed"}:
                fallback_debug.mode = "binary->keywords"
            fallback_debug.results_returned = len(fallback_results)
            _last_bq_debug.set(fallback_debug)
            return fallback_results

        def _run_binary_sync():
            self._last_cache = {}
            res = self._query_binary_sync(text, top_k, document_ids, routing_params)
            return res, dict(self._last_cache)

        async with self._question():
            with self._index_lock:
                generation = self._index_generation
                source_revision = self._docs.get_revision()
                if self._index_building:
                    self._last_cache["index_changed"] = "retrieval_aborted"
                    return []
            (results, debug), binary_cache = await asyncio.to_thread(_run_binary_sync)
        if binary_cache:
            self._last_cache = binary_cache
        if results is _FALLBACK_TO_FLOAT32:
            token = _bq_hybrid_shortlist_active.set(False)
            try:
                fallback_results = await super().query(
                    text,
                    top_k=top_k,
                    document_ids=document_ids,
                    routing_params=routing_params,
                    on_progress=on_progress,
                )
            finally:
                _bq_hybrid_shortlist_active.reset(token)
            debug.results_returned = len(fallback_results)
            _last_bq_debug.set(debug)
            return fallback_results

        try:
            self._check_index_generation(generation)
            if self._sources_changed(results, source_revision):
                raise _IndexChangedDuringQuery("Source documents changed during binary retrieval")
        except _IndexChangedDuringQuery:
            self._last_cache["index_changed"] = "retrieval_aborted"
            return []
        _last_bq_debug.set(debug)
        return results

    def _should_use_binary(self, routing_params: dict[str, Any] | None) -> bool:
        if not self._bq_enabled:
            return False
        if routing_params and "retrieval_mode" in routing_params:
            mode = RetrievalModeV2.from_string(str(routing_params["retrieval_mode"]))
            return mode == RetrievalModeV2.BINARY
        return self._bq_config.default_mode == RetrievalModeV2.BINARY

    def _embed_query_cached(self, query: str) -> list[float] | None:
        with self._index_lock:
            embedder = self._embedder
            cache_key = self._embedding_cache_key(query)
        if embedder is None:
            self._last_cache = {"embedding_cache": "skipped"}
            return None
        cached = self._cache_manager.embeddings.get(cache_key)
        if cached is not None:
            self._last_cache = {"embedding_cache": "hit"}
            return list(cached)
        embedding = self._encode_question(embedder, query)
        if embedding is None:
            return None
        self._cache_manager.embeddings.set(cache_key, embedding.tolist())
        self._last_cache = {"embedding_cache": "miss"}
        return embedding.tolist()

    def _query_binary_sync(
        self,
        query: str,
        top_k: int,
        document_ids: list[str] | None,
        routing_params: dict[str, Any] | None,
    ) -> tuple[list[RetrievalResult], RetrievalDebug]:
        total_start = time.perf_counter()
        timings = RetrievalTimings()

        embed_start = time.perf_counter()
        first_search = (routing_params or {}).get("_first_search", False)
        if not first_search and not optional("query_embedding"):
            return [], self._fallback_debug(top_k, timings, "Answer time limit")
        embedding = self._embed_query_cached(query)
        timings.t_embed_query_ms = (time.perf_counter() - embed_start) * 1000

        if embedding is None:
            debug = self._fallback_debug(
                top_k,
                timings,
                "Embedding model unavailable",
            )
            return _FALLBACK_TO_FLOAT32, debug

        quant_start = time.perf_counter()
        try:
            query_bq = float32_to_binary(embedding, self._bq_config.bq_config)
        except Exception as exc:
            timings.t_quantize_query_ms = (time.perf_counter() - quant_start) * 1000
            debug = self._fallback_debug(
                top_k,
                timings,
                f"Quantization failed: {exc}",
            )
            return _FALLBACK_TO_FLOAT32, debug

        timings.t_quantize_query_ms = (time.perf_counter() - quant_start) * 1000

        search_k = top_k
        if self._bq_config.two_stage_enabled:
            search_k = max(search_k, self._bq_config.stage1_candidates)

        search_start = time.perf_counter()
        try:
            results, sources = self._current_binary_hits(query_bq, search_k, document_ids)
        except Exception as exc:
            timings.t_milvus_search_ms = (time.perf_counter() - search_start) * 1000
            debug = self._fallback_debug(top_k, timings, f"Binary search failed: {exc}")
            return _FALLBACK_TO_FLOAT32, debug
        timings.t_milvus_search_ms = (time.perf_counter() - search_start) * 1000

        if self._bq_config.fallback_enabled:
            if len(results) < self._bq_config.fallback_min_results:
                debug = self._fallback_debug(
                    top_k,
                    timings,
                    f"Insufficient results: {len(results)}",
                )
                return _FALLBACK_TO_FLOAT32, debug
            if results and results[0].distance > self._bq_config.fallback_distance_threshold:
                debug = self._fallback_debug(
                    top_k,
                    timings,
                    f"High distance: {results[0].distance}",
                )
                return _FALLBACK_TO_FLOAT32, debug

        reranked_scores: dict[str, float] | None = None
        if (self._bq_config.two_stage_enabled and self._reranker and len(results) > top_k
                and (first_search or optional("rerank"))):
            rerank_start = time.perf_counter()
            reranked_scores = self._rerank_binary(query, results)
            timings.t_rerank_ms = (time.perf_counter() - rerank_start) * 1000
            results = [r for r, _ in sorted(
                zip(results, [reranked_scores.get(r.chunk_id, r.score) for r in results], strict=False),
                key=lambda item: item[1],
                reverse=True,
            )][:top_k]
        else:
            results = results[:top_k]

        context_start = time.perf_counter()
        retrieval_results = self._build_binary_results(
            results, reranked_scores, sources=sources
        )
        timings.t_context_build_ms = (time.perf_counter() - context_start) * 1000
        timings.t_total_ms = (time.perf_counter() - total_start) * 1000

        debug = RetrievalDebug(
            mode="binary",
            top_k=top_k,
            candidates_searched=search_k,
            results_returned=len(retrieval_results),
            timings=timings,
            distances=[r.distance for r in results],
            chunk_ids=[r.chunk_id for r in results],
            embedding_version=embedding_fingerprint(self._bq_config.embedding_model),
            quantization_version=self._bq_config.bq_config.version or BQ_VERSION,
        )

        return retrieval_results, debug

    def _current_binary_hits(
        self, query_bq: bytes, top_k: int, document_ids: list[str] | None,
    ) -> tuple[list[MilvusSearchResult], dict[str, Document]]:
        """Widen the shortlist only when a source changed before its new passages were published."""
        allowed = set(document_ids) if document_ids else None
        limit = top_k
        while True:
            hits = self._search_binary(query_bq, limit, document_ids)
            sources = self._fetch_documents_by_id({hit.doc_id for hit in hits if allowed is None or hit.doc_id in allowed})
            valid = []
            for hit in hits:
                doc = sources.get(hit.doc_id)
                if doc is None:
                    self._last_cache["source_changed"] = "retrieval_aborted"
                    continue
                start = int(hit.metadata.get("start_char", 0))
                end = int(hit.metadata.get("end_char", 0))
                if (self._indexed_source_hashes.get(doc.id) != self.compute_content_hash(doc.text)
                        or not 0 <= start <= end <= len(doc.text) or doc.text[start:end] != hit.text):
                    self._last_cache["source_changed"] = "retrieval_aborted"
                    continue
                valid.append(hit)
                if len(valid) == top_k:
                    break
            if len(valid) == top_k or len(hits) < limit or limit >= len(self._chunks):
                return valid, sources
            limit = min(2 * limit, len(self._chunks))

    def _search_binary(
        self,
        query_bq: bytes,
        top_k: int,
        document_ids: list[str] | None,
    ) -> list[MilvusSearchResult]:
        store = self._ensure_bq_store(self._bq_embedding_dim)
        return store.search_binary(query_bq, top_k=top_k, document_ids=document_ids)

    def _dedupe_by_chunk(self, results: list[MilvusSearchResult]) -> list[MilvusSearchResult]:
        by_id: dict[str, MilvusSearchResult] = {}
        for result in results:
            existing = by_id.get(result.chunk_id)
            if existing is None or result.distance < existing.distance:
                by_id[result.chunk_id] = result
        return sorted(by_id.values(), key=lambda r: r.distance)

    def _rerank_binary(self, query: str, results: list[MilvusSearchResult]) -> dict[str, float]:
        pairs = [(query, searched_text(r)) for r in results]
        scores = self._reranker.predict(pairs)
        return {result.chunk_id: float(score) for result, score in zip(results, scores, strict=False)}

    def _build_binary_results(
        self,
        results: list[MilvusSearchResult],
        rerank_scores: dict[str, float] | None,
        sources: dict[str, Document] | None = None,
    ) -> list[RetrievalResult]:
        docs = (
            sources
            if sources is not None
            else self._fetch_documents_by_id({r.doc_id for r in results})
        )
        retrieval_results: list[RetrievalResult] = []

        for result in results:
            doc = docs.get(result.doc_id)
            if not doc:
                continue
            start = int(result.metadata.get("start_char", 0))
            end = int(result.metadata.get("end_char", 0))
            digest = self._indexed_source_hashes.get(doc.id, "")
            if digest != self.compute_content_hash(doc.text) or not 0 <= start <= end <= len(doc.text) or doc.text[start:end] != result.text:
                self._last_cache["source_changed"] = "retrieval_aborted"
                return []

            chunk_index = int(result.metadata.get("chunk_index", -1))
            extra_context: list[str] = []
            if self._config.raptor and chunk_index >= 0 and result.doc_id in self._trees:
                from .hierarchy import HierarchicalRetriever
                hr = HierarchicalRetriever(self._trees[result.doc_id])
                extra_context = hr.get_context_chain(str(chunk_index))

            chunk_text = result.text
            if extra_context:
                context_str = "\n".join(extra_context)
                chunk_text = f"[Hierarchy Context]\n{context_str}\n\n[Chunk Content]\n{result.text}"

            score = rerank_scores.get(result.chunk_id, result.score) if rerank_scores else result.score
            chunk_doc = Document(
                id=result.chunk_id,
                title=doc.title,
                text=chunk_text,
                metadata=doc.metadata,
            )
            retrieval_results.append(
                RetrievalResult(
                    document=chunk_doc,
                    score=float(score),
                    chunk_text=result.text,
                    retrieval_method="binary",
                    chunk_id=result.chunk_id,
                    start_char=int(result.metadata.get("start_char", 0)),
                    end_char=int(result.metadata.get("end_char", 0)),
                    source_document_id=doc.id,
                    source_digest=digest,
                )
            )

        return retrieval_results

    def _fallback_debug(
        self,
        top_k: int,
        timings: RetrievalTimings,
        reason: str,
    ) -> RetrievalDebug:
        timings.t_total_ms = timings.t_total_ms or 0.0
        return RetrievalDebug(
            mode="binary->float32",
            top_k=top_k,
            candidates_searched=0,
            results_returned=0,
            timings=timings,
            fallback_triggered=True,
            fallback_reason=reason,
            embedding_version=embedding_fingerprint(self._bq_config.embedding_model),
            quantization_version=self._bq_config.bq_config.version or BQ_VERSION,
        )

"""Service registry and dependencies for FastAPI routes."""

from __future__ import annotations

import gc
import logging
import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from .core import (
    BQConfig,
    BQHybridRetrievalEngine,
    BQRetrievalConfig,
    ChunkingStrategy,
    ConfigStore,
    ConversationMemory,
    DocumentStore,
    Gatherer,
    HybridConfig,
    IngestPipeline,
    LocalFirstRegistry,
    MilvusConfig,
    Orchestrator,
    Planner,
    ProviderFactory,
    RetrievalModeV2,
    SmartPlanner,  # Phase 2: Smart planning
    TelemetryStore,
)
from .core.orchestrator import planner_config_state, restore_planner_config_state
from .core.paths import configured_data_dir, migrate_legacy_files, set_active_data_dir
from .schemas.config import AppConfig

logger = logging.getLogger(__name__)


def _build_retrieval_config(cfg: AppConfig) -> HybridConfig:
    return HybridConfig(
        embedding_model=cfg.retrieval.embedding_model,
        reranker_model=cfg.retrieval.reranker_model,
        use_reranking=cfg.retrieval.use_reranking,
        rerank_top_k=cfg.retrieval.rerank_pool,
        chunking_strategy=ChunkingStrategy(cfg.retrieval.chunking_strategy),
        chunk_size=cfg.retrieval.chunk_size,
        chunk_overlap=cfg.retrieval.chunk_overlap,
        dense_weight=cfg.retrieval.dense_weight if cfg.retrieval.hybrid else 0.0,
        sparse_weight=cfg.retrieval.sparse_weight if cfg.retrieval.hybrid else 1.0,
        raptor=getattr(cfg.retrieval, "raptor", False),
        graph=getattr(cfg.retrieval, "graph", False),
        use_colbert=getattr(cfg.retrieval, "use_colbert", False),
        colbert_model=getattr(cfg.retrieval, "colbert_model", "sentence-transformers/all-MiniLM-L6-v2"),
        colbert_top_k=getattr(cfg.retrieval, "colbert_top_k", 12),
        recency_weight=getattr(cfg.retrieval, "recency_weight", 0.1),
        recency_half_life_days=getattr(cfg.retrieval, "recency_half_life_days", 90.0),
        title_boost=getattr(cfg.retrieval, "title_boost", 0.6),
        heading_boost=getattr(cfg.retrieval, "heading_boost", 0.4),
        proximity_weight=getattr(cfg.retrieval, "proximity_weight", 0.5),
        diversity=getattr(cfg.retrieval, "diversity", 0.0),
        matryoshka_dim=getattr(cfg.retrieval, "matryoshka_dim", 0),
        fusion_mode=getattr(cfg.retrieval, "fusion_mode", "rrf"),
        deployment_profile=cfg.deployment_profile.value,
        backend_map={key: backend.backend_id for key, backend in cfg.backends.items()},
        fallback_map={key: fallback.order for key, fallback in cfg.fallbacks.items()},
    )


class ServiceContainer:
    def __init__(self, base_path: Path | None = None) -> None:
        self.demo_mode = os.environ.get("JR_DEMO_MODE", "").lower() in {"1", "true", "yes"}
        self._demo_tmpdir: tempfile.TemporaryDirectory[str] | None = None
        if base_path is None and self.demo_mode and not os.environ.get("JR_DATA_DIR"):
            self._demo_tmpdir = tempfile.TemporaryDirectory(prefix="jr-autorag-demo-")
            data_dir = Path(self._demo_tmpdir.name)
        else:
            data_dir = Path(base_path) if base_path is not None else configured_data_dir()
        data_dir = data_dir.absolute()
        data_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = data_dir
        # Every store that resolves its own path (indexes, caches, audit log,
        # ACLs, vault, snapshots, artifacts, logs) follows this directory while
        # the container is alive.
        set_active_data_dir(data_dir, owner=self)
        migrate_legacy_files()
        self.config_store = ConfigStore(data_dir / "config.json")
        self.document_store = DocumentStore(
            data_dir / "documents.db",
            legacy_json_path=data_dir / "documents.json",
        )
        self.telemetry = TelemetryStore(data_dir / "traces.json")

        cfg = self.config_store.read()
        sanitized = self._sanitize_config(cfg)
        if sanitized.model_dump() != cfg.model_dump():
            self.config_store.write(sanitized)
            cfg = sanitized
        self.local_first = LocalFirstRegistry(cfg)
        self.memory = ConversationMemory()
        self._enforce_runtime_policy(cfg)

        from .core.auth import get_auth
        from .core.document_acl import get_acl_enforcer, resolve_acl_defaults
        auth_enabled = get_auth().require_auth()
        default_public, _ = resolve_acl_defaults(auth_enabled)
        get_acl_enforcer(default_public=default_public)

        retrieval_config = _build_retrieval_config(cfg)

        bq_config, bq_enabled = self._build_bq_config(cfg)
        self.retrieval_engine = BQHybridRetrievalEngine(
            self.document_store,
            retrieval_config,
            bq_config=bq_config,
            bq_enabled=bq_enabled,
            persist_path=data_dir / "indexes",
            load_models=False,
        )
        # Reading a saved index is quick. Everything slow (models, and a new index if
        # there is none) runs in the background, started below.
        index_loaded = self.retrieval_engine.load_index()

        self.provider_factory = ProviderFactory()
        self.ingest = IngestPipeline(
            self.document_store,
            self.retrieval_engine,
            config_getter=self.config_store.read,
            data_dir=data_dir,
            policy_registry=self.local_first,
        )
        self.gatherer = Gatherer(self.retrieval_engine)
        self.simple_planner = Planner(cfg)
        self.smart_planner = SmartPlanner(cfg)
        self.planner = self.smart_planner if cfg.retrieval.planner_mode != "simple" else self.simple_planner
        self.orchestrator = Orchestrator(
            planner=self.planner,
            retrieval=self.retrieval_engine,
            gatherer=self.gatherer,
            provider_factory=self.provider_factory,
            telemetry=self.telemetry,
            memory_store=self.memory,
            policy_registry=self.local_first,
            document_store=self.document_store,
        )
        self.orchestrator.rebuild(cfg)
        self.ingest.set_on_index_updated(self.orchestrator.sync_derived_from_retriever)
        self.retrieval_engine.start_loading(
            build=not index_loaded, on_index_changed=self.orchestrator.sync_derived_from_retriever)

        # Register orchestrator in global state for traces.py access
        from .state import set_orchestrator
        set_orchestrator(self.orchestrator)

    def close(self, seconds: float = 5.0) -> None:
        """Stop loading models and let go of the engine, its index and its models.

        The stores stay open; whoever shuts the service down closes those. The
        container cannot answer searches after this. Closing twice is fine.
        """
        from . import state
        from .core.corpus_health import forget_corpus_health_checker

        engine = self.__dict__.get("retrieval_engine")
        if engine is None:
            return
        if state.get_orchestrator() is self.orchestrator:
            state.set_orchestrator(None)
        forget_corpus_health_checker()
        self.orchestrator.release_artifact_builder()
        for name in ("retrieval_engine", "gatherer", "ingest", "orchestrator"):
            del self.__dict__[name]
        engine.close(seconds)
        del engine
        _forget_container(self)
        gc.collect()  # The engine and the orchestrator refer to each other.

    def _sanitize_config(
        self,
        cfg: AppConfig,
        existing: AppConfig | None = None,
    ) -> AppConfig:
        from .core.providers import _infer_secret_key_name
        from .core.secrets_vault import get_secrets_vault

        vault = get_secrets_vault()

        def store_secret(key_name: str, value: str) -> bool:
            try:
                vault.set(key_name, value)
                return True
            except Exception:
                return False

        def sanitize_provider(provider, existing_provider):
            if provider is None:
                return None
            key_name = _infer_secret_key_name(provider.name, str(provider.base_url))
            candidate = (provider.api_key or "").strip()
            existing_key_name = (
                _infer_secret_key_name(existing_provider.name, str(existing_provider.base_url))
                if existing_provider
                else None
            )
            fallback = (
                (existing_provider.api_key or "").strip()
                if existing_provider and existing_key_name == key_name
                else ""
            )

            if candidate:
                if store_secret(key_name, candidate):
                    return provider.model_copy(update={"api_key": None})
                return provider

            if fallback:
                if store_secret(key_name, fallback):
                    return provider.model_copy(update={"api_key": None})
                return provider.model_copy(update={"api_key": fallback})

            if vault.get(key_name):
                return provider.model_copy(update={"api_key": None})

            return provider.model_copy(update={"api_key": None})

        sanitized_provider = sanitize_provider(cfg.provider, existing.provider if existing else None)
        existing_profiles = {p.name: p for p in (existing.provider_profiles if existing else [])}
        sanitized_profiles = []
        for profile in cfg.provider_profiles:
            existing_profile = existing_profiles.get(profile.name)
            provider = sanitize_provider(
                profile.provider,
                existing_profile.provider if existing_profile else None,
            )
            sanitized_profiles.append(profile.model_copy(update={"provider": provider}))

        return cfg.model_copy(
            update={"provider": sanitized_provider, "provider_profiles": sanitized_profiles}
        )

    def prepare_config_for_storage(self, cfg: AppConfig) -> AppConfig:
        """Store any secrets in vault and redact them from config."""
        current = self.config_store.read()
        return self._sanitize_config(cfg, existing=current)

    def _build_bq_config(self, cfg: AppConfig) -> tuple[BQRetrievalConfig, bool]:
        """Build BQ retrieval configuration from app config."""
        from .core.hybrid_retrieval import EmbeddingModelPreset
        model_info = EmbeddingModelPreset.get_info(cfg.retrieval.embedding_model)
        embedding_dim = model_info.get("dimensions", 768)

        milvus_config = MilvusConfig(
            host=getattr(cfg.retrieval, "milvus_host", "localhost"),
            port=getattr(cfg.retrieval, "milvus_port", 19530),
            collection_name=getattr(cfg.retrieval, "milvus_collection", "jr_autorag_chunks_bq"),
            index_type=getattr(cfg.retrieval, "milvus_index_type", "BIN_FLAT"),
            metric_type=getattr(cfg.retrieval, "milvus_metric", "HAMMING"),
            nlist=getattr(cfg.retrieval, "milvus_nlist", 128),
            nprobe=getattr(cfg.retrieval, "milvus_nprobe", 16),
        )

        bq_config = BQConfig(
            rule=getattr(cfg.retrieval, "bq_rule", "sign_threshold_0"),
            normalize=getattr(cfg.retrieval, "bq_normalize", False),
        )

        retrieval_mode = RetrievalModeV2.from_string(
            getattr(cfg.retrieval, "retrieval_mode", "float32")
        )
        bq_enabled = bool(getattr(cfg.retrieval, "bq_enabled", False)) or (
            retrieval_mode == RetrievalModeV2.BINARY
        )

        bq_retrieval_config = BQRetrievalConfig(
            default_mode=retrieval_mode,
            top_k=cfg.retrieval.top_n,
            two_stage_enabled=getattr(cfg.retrieval, "bq_two_stage", False),
            stage1_candidates=getattr(cfg.retrieval, "bq_stage1_candidates", 50),
            bq_hybrid_shortlist=getattr(cfg.retrieval, "bq_hybrid_shortlist", False),
            fallback_enabled=getattr(cfg.retrieval, "bq_fallback_enabled", True),
            fallback_distance_threshold=getattr(cfg.retrieval, "bq_fallback_threshold", 500.0),
            milvus_config=milvus_config,
            bq_config=bq_config,
            embedding_dim=embedding_dim,
            embedding_model=cfg.retrieval.embedding_model,
        )
        return bq_retrieval_config, bq_enabled

    def _enforce_runtime_policy(self, cfg: AppConfig) -> None:
        """Check ``cfg`` against its own policy without changing the shared registry."""
        registry = LocalFirstRegistry(cfg)
        subsystems = [
            "document_parser",
            "ocr",
            "embedding",
            "reranker",
            "vector_store",
            "sparse_index",
            "graph_store",
            "memory",
            "eval",
            "telemetry",
        ]
        for subsystem in subsystems:
            registry.ensure_runtime_allowed(subsystem)
        if cfg.provider:
            # Orchestrator.rebuild makes the same check; doing it here first
            # means a refused provider fails before anything is changed.
            registry.ensure_runtime_allowed("llm")

    def apply_config(self, cfg: AppConfig, persist: Callable[[], AppConfig] | None = None) -> AppConfig | None:
        """Apply ``cfg`` to the running service, all or nothing.

        Everything the new config needs (provider, retrieval and binary
        retrieval configs) is built before anything changes. If a later step
        fails, the planners, the orchestrator and the retrieval engine are put
        back as they were and the error is raised, so the service keeps
        running the previous config and every report agrees with it. The
        shared registry, which /config/policy, the posture report and the
        install report read, moves to the new config only after every other
        step has succeeded.

        ``persist`` stores the config. It runs as the last step that can be
        undone, so a failed write puts the running config back too. Returns
        what it returns.
        """
        self._enforce_runtime_policy(cfg)
        retrieval_config = _build_retrieval_config(cfg)
        bq_settings = (
            self._build_bq_config(cfg) if hasattr(self.retrieval_engine, "set_bq_config") else None
        )
        provider = self.orchestrator.build_provider(cfg)

        previous_screening_policy = self.orchestrator.screening_policy()
        snapshot = self._config_snapshot()
        try:
            self.simple_planner.rebuild(cfg)
            self.smart_planner.rebuild(cfg)
            self.planner = self.smart_planner if cfg.retrieval.planner_mode != "simple" else self.simple_planner
            self.orchestrator.set_planner(self.planner)
            self.retrieval_engine.reconfigure(retrieval_config)
            self.orchestrator.rebuild(
                cfg,
                policy_registry=LocalFirstRegistry(cfg),
                provider=provider,
                update_screening=False,
            )
            if bq_settings is not None:
                bq_config, bq_enabled = bq_settings
                self.retrieval_engine.set_bq_config(bq_config, enabled=bq_enabled, rebuild=True)
            stored = persist() if persist is not None else None
        except BaseException:
            self._restore_config_snapshot(snapshot)
            raise
        # Clearing conversation memory and advancing the screening revision
        # cannot be undone, so they wait until every step has succeeded.
        self.orchestrator.apply_screening_inputs(previous_screening_policy)
        self.local_first.refresh(cfg)
        return stored

    def _config_snapshot(self) -> dict:
        engine = self.retrieval_engine
        return {
            "planner": self.planner,
            "planners": [
                (planner, planner_config_state(planner))
                for planner in (self.simple_planner, self.smart_planner)
            ],
            "orchestrator": self.orchestrator.config_state(),
            "retrieval": getattr(engine, "_config", None),
            "bq": (
                (engine._bq_config, engine._bq_enabled)
                if hasattr(engine, "_bq_config") and hasattr(engine, "_bq_enabled")
                else None
            ),
        }

    def _restore_config_snapshot(self, snapshot: dict) -> None:
        """Put back what apply_config changed. Each step is tried on its own."""
        self.planner = snapshot["planner"]
        for planner, state in snapshot["planners"]:
            restore_planner_config_state(planner, state)
        self.orchestrator.restore_config_state(snapshot["orchestrator"])
        engine = self.retrieval_engine
        previous = snapshot["retrieval"]
        if previous is not None and getattr(engine, "_config", None) is not previous:
            try:
                engine.reconfigure(previous)
            except Exception as exc:  # pragma: no cover - best effort
                logger.error("Could not restore the retrieval config: %s", type(exc).__name__)
        bq = snapshot["bq"]
        if bq is not None and (engine._bq_config, engine._bq_enabled) != bq:
            try:
                engine.set_bq_config(bq[0], enabled=bq[1], rebuild=True)
            except Exception as exc:  # pragma: no cover - best effort
                logger.error("Could not restore the binary retrieval config: %s", type(exc).__name__)


_container: ServiceContainer | None = None
_container_lock = threading.RLock()


def get_container() -> ServiceContainer:
    """The container of this process, built on first use."""
    global _container
    with _container_lock:
        if _container is None:
            _container = ServiceContainer()
        return _container


def _forget_container(container: ServiceContainer) -> None:
    global _container
    with _container_lock:
        if _container is container:
            _container = None

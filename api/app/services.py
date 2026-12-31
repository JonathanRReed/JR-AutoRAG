"""Service registry and dependencies for FastAPI routes."""

from __future__ import annotations

import gc
import logging
import os
import tempfile
import threading
from dataclasses import replace
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .agent import is_small_service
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
from .core.autotune.exam import Exam
from .core.cache import get_cache_manager
from .core.document_view import DocumentView, is_masked, search_masking
from .core.leftovers import Leftovers
from .core.orchestrator import planner_config_state, restore_planner_config_state
from .core.own_files import finish_deletions
from .core.paths import configured_data_dir, keep_private, migrate_legacy_files, release_active_data_dir, set_active_data_dir
from .core.secrets_vault import restore_key_changes
from .schemas.config import AppConfig, ProviderConfig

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
        # The small service for agents calls no language model, and only one can build the graph.
        graph=getattr(cfg.retrieval, "graph", False) and not is_small_service(),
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
        masking=search_masking(cfg),
    )


class ProviderKeyNotSavedError(RuntimeError):
    def __init__(self, provider: str, key_name: str) -> None:
        super().__init__(
            f"The key for {provider} was not saved, because secure storage does not work on this computer, "
            "and keys are never written to a plain file. Your other changes were not saved either. "
            f"You can set the key as the environment variable {key_name} and restart the API."
        )


class ProviderKeyDamagedError(RuntimeError):
    def __init__(self, provider: str) -> None:
        super().__init__(
            f"The key for {provider} was not saved, because it holds a line break or a sign that no key has. "
            "Your other changes were not saved either. Copy the key again and paste it in one piece."
        )


class OldKeyWouldBeLostError(RuntimeError):
    def __init__(self, key_name: str) -> None:
        super().__init__(
            f"Nothing was saved. {key_name} is still in config.json, because secure storage does not work on this "
            "computer, and this change would delete it. If you no longer need it, remove it under Saved keys first. "
            f"To keep it, set {key_name} as an environment variable before you remove it."
        )


def _providers(cfg: AppConfig) -> Iterator[ProviderConfig]:
    """The active provider and the one in every saved profile."""
    for provider in (cfg.provider, *(profile.provider for profile in cfg.provider_profiles)):
        if provider is not None:
            yield provider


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
        keep_private(data_dir)
        self.data_dir = data_dir
        # Every store that resolves its own path (indexes, caches, audit log,
        # ACLs, vault, snapshots, artifacts, logs) follows this directory while
        # the container is alive.
        set_active_data_dir(data_dir, owner=self)
        migrate_legacy_files()
        finish_deletions(data_dir)
        self.config_store = ConfigStore(data_dir / "config.json")
        self.document_store = DocumentStore(
            data_dir / "documents.db",
            legacy_json_path=data_dir / "documents.json",
        )
        for name in ("documents.db", "documents.db-wal", "documents.db-shm"):  # It holds the secret of the citation ids.
            keep_private(data_dir / name)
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
        enforcer = get_acl_enforcer(default_public=default_public)
        if auth_enabled and default_public:
            open_to_all = sum(enforcer.store.get(doc.id) is None for doc in self.document_store.list())
            if open_to_all:
                logger.warning(
                    "Keys are required, but %d stored documents have no access rule, so every key can read them. "
                    "That is normal for documents added while no key was required. If the access file "
                    "(document_acls.json) was lost, put it back and restart.", open_to_all,
                )

        self.document_view = DocumentView(data_dir / "document_view.json", self.document_store.index_secret)
        retrieval_config = _build_retrieval_config(cfg)

        bq_config, bq_enabled = self._build_bq_config(cfg)
        self.retrieval_engine = BQHybridRetrievalEngine(
            self.document_store,
            retrieval_config,
            bq_config=bq_config,
            bq_enabled=bq_enabled,
            persist_path=data_dir / "indexes",
            load_models=False,
            document_view=self.document_view,
        )
        # Reading a saved index is quick. Everything slow (models, and a new index if
        # there is none) runs in the background, started below.
        if not self.retrieval_engine.load_index():
            self.retrieval_engine.expect_build()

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
        for files in (self.orchestrator._artifact_builder, self.ingest._langextract):
            files.take_over(lambda: {doc.id for doc in self.document_store.list()})
        self.exam = Exam(self)
        self.ingest.set_on_index_updated(self.orchestrator.sync_derived_from_retriever)
        self._leftovers = Leftovers(data_dir)
        self.retrieval_engine.tidy = self._leftovers.tidy
        if not self.retrieval_engine.masks:
            self._expect_leftovers()
        self.retrieval_engine.on_built = self.ingest.name_unsplit
        self.retrieval_engine.start_loading(on_index_changed=self.orchestrator.sync_derived_from_retriever)
        self.ingest.resume()
        self._prepare_document_view()

        # Register orchestrator in global state for traces.py access
        from .state import set_orchestrator
        set_orchestrator(self.orchestrator)

    def _expect_leftovers(self) -> None:
        try:
            self._leftovers.expect()
        except OSError as error:  # Tried again after the index is made, and at the next change of masking.
            logger.warning("The note about deleted search files could not be taken away: %s", type(error).__name__)

    def _prepare_document_view(self) -> None:
        if is_masked(self):
            threading.Thread(target=self.document_view.prepare, args=(self.document_store,), name="document-view", daemon=True).start()

    # Keys that are deleted but that the running provider may still hold.
    _keys_half_removed: frozenset[str] = frozenset()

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
        self.document_view.close()
        self.orchestrator.release_artifact_builder()
        for name in ("retrieval_engine", "gatherer", "ingest", "orchestrator"):
            del self.__dict__[name]
        engine.close(seconds)
        del engine
        release_active_data_dir(self)
        _forget_container(self)
        gc.collect()  # The engine and the orchestrator refer to each other.

    def _sanitize_config(
        self,
        cfg: AppConfig,
        existing: AppConfig | None = None,
    ) -> AppConfig:
        from .core.providers import _infer_secret_key_name, key_is_whole
        from .core.secrets_vault import get_secrets_vault

        vault = get_secrets_vault()

        def keys_in(config: AppConfig) -> Iterator[tuple[str, ProviderConfig, str]]:
            for provider in _providers(config):
                if key := (provider.api_key or "").strip():
                    yield _infer_secret_key_name(provider.name, str(provider.base_url)), provider, key

        # Keys an older version left in config.json, the active provider's first.
        # At start (no ``existing``) every key in the file is one of those.
        left_over: dict[str, list[str]] = {}
        for name, _, key in keys_in(existing or cfg):
            if key not in left_over.setdefault(name, []):
                left_over[name].append(key)

        # An old key typed again is the one to keep.
        chosen: set[str] = set()
        for provider in _providers(cfg):
            name = _infer_secret_key_name(provider.name, str(provider.base_url))
            old = left_over.get(name, [])
            if name not in chosen and (key := (provider.api_key or "").strip()) in old:
                old.insert(0, old.pop(old.index(key)))
            chosen.add(name)

        # Look at all of them before the first is stored, so a refused save changes nothing.
        for name, provider, key in keys_in(cfg):
            if key not in left_over.get(name, ()) and not key_is_whole(key):
                raise ProviderKeyDamagedError(provider.name)

        typed: set[str] = set()
        for name, provider, key in keys_in(cfg):
            if name in typed or key in left_over.get(name, ()):
                continue
            try:
                vault.set(name, key)
            except Exception as exc:
                raise ProviderKeyNotSavedError(provider.name, name) from exc
            typed.add(name)

        # The rest move to secure storage, unless a new key has just replaced them.
        kept_in_file: set[str] = set()
        for name, keys in left_over.items():
            if name in typed:
                continue
            try:
                vault.set(name, keys[0])
            except Exception as exc:
                kept_in_file.add(name)
                logger.warning(
                    "%s is still in config.json as plain text: secure storage failed (%s).", name, type(exc).__name__,
                )
            else:
                if len(keys) > 1:
                    logger.warning("config.json held %d different keys for %s. Only the first was kept.", len(keys), name)

        # Only the provider that uses a key can carry it in the file.
        if lost := sorted(kept_in_file - chosen):
            raise OldKeyWouldBeLostError(lost[0])

        def without_stored_key(provider: ProviderConfig | None) -> ProviderConfig | None:
            if provider is None:
                return None
            name = _infer_secret_key_name(provider.name, str(provider.base_url))
            key = (provider.api_key or "").strip() or left_over[name][0] if name in kept_in_file else None
            return provider.model_copy(update={"api_key": key})

        return cfg.model_copy(update={
            "provider": without_stored_key(cfg.provider),
            "provider_profiles": [
                profile.model_copy(update={"provider": without_stored_key(profile.provider)})
                for profile in cfg.provider_profiles
            ],
        })

    def prepare_config_for_storage(self, cfg: AppConfig) -> AppConfig:
        """Store any secrets in vault and redact them from config."""
        current = self.config_store.read()
        sanitized = self._sanitize_config(cfg, existing=current)
        chosen, before = (
            provider and (provider.name, str(provider.base_url)) for provider in (sanitized.provider, current.provider)
        )
        if chosen and chosen != before:
            # Say so now, not at the first question. Other settings can still be saved after a key was removed.
            ProviderFactory().build(sanitized.provider).require_key()
        return sanitized

    def provider_keys(self) -> list[dict[str, Any]]:
        """Names of the provider keys in use or saved here, never their values."""
        from .core.hybrid_retrieval import EmbeddingModelPreset
        from .core.providers import _infer_secret_key_name
        from .core.secrets_vault import get_secrets_vault

        vault = get_secrets_vault()
        # The running provider still holds a key whose removal failed half-way.
        still_held = self._keys_half_removed
        used_by: dict[str, set[str]] = {}
        in_config: set[str] = set()
        cfg = self.config_store.read()
        for provider in _providers(cfg):
            name = _infer_secret_key_name(provider.name, str(provider.base_url))
            used_by.setdefault(name, set()).add(provider.name)
            if provider.api_key:
                in_config.add(name)
        if EmbeddingModelPreset.get_info(cfg.retrieval.embedding_model).get("requires_api"):
            used_by.setdefault("OPENAI_API_KEY", set()).add("OpenAI search model")
        rows = [
            {
                "name": name,
                "used_by": sorted(used_by.get(name, ())),
                "saved": name in in_config or name in still_held or vault.is_saved(name),
                "from_environment": bool(os.environ.get(name)),
            }
            for name in sorted({*vault.list_keys(), *vault.KNOWN_SECRETS, *used_by, *still_held})
        ]
        return [row for row in rows if row["saved"] or (row["from_environment"] and row["used_by"])]

    def remove_provider_key(self, name: str) -> bool:
        """Delete one saved key everywhere this app keeps it, and stop using it now.

        False when there was none. Raises when a copy could not be deleted.
        """
        from .core.providers import _infer_secret_key_name
        from .core.secrets_vault import get_secrets_vault

        if not any(row["name"] == name and row["saved"] for row in self.provider_keys()):
            return False
        vault = get_secrets_vault()
        vault.delete(name)
        if vault.is_saved(name):
            raise RuntimeError("it is still in this computer's secure storage.")

        def without_key(provider):
            if provider is None or _infer_secret_key_name(provider.name, str(provider.base_url)) != name:
                return provider
            return provider.model_copy(update={"api_key": None})

        cfg = self.config_store.read()
        cleaned = cfg.model_copy(update={
            "provider": without_key(cfg.provider),
            "provider_profiles": [
                profile.model_copy(update={"provider": without_key(profile.provider)})
                for profile in cfg.provider_profiles
            ],
        })
        # Listed until this has worked, so a removal that fails here can be tried again.
        self._keys_half_removed |= {name}
        # Builds the provider again, so the running one lets go of the key too.
        self.apply_config(cleaned, persist=lambda: self.config_store.write(cleaned))
        return True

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

        Where search reads other texts from now on, masked or not, the old
        index is emptied right after that, and a new one is made in the
        background.
        """
        self._enforce_runtime_policy(cfg)
        retrieval_config = _build_retrieval_config(cfg)
        masking = getattr(getattr(self.retrieval_engine, "_config", None), "masking", retrieval_config.masking)
        other_texts = masking != retrieval_config.masking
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
            if other_texts:
                self.retrieval_engine.reconfigure(replace(retrieval_config, masking=masking), later=True)
            else:
                self.retrieval_engine.reconfigure(retrieval_config)
            self.orchestrator.rebuild(
                cfg,
                policy_registry=LocalFirstRegistry(cfg),
                provider=provider,
                update_screening=False,
            )
            if bq_settings is not None:
                bq_config, bq_enabled = bq_settings
                self.retrieval_engine.set_bq_config(bq_config, enabled=bq_enabled, rebuild=not other_texts)
            if other_texts and not retrieval_config.masking:
                self._leftovers.expect()  # Masking is only turned off once it is noted that files made from now on have to go again.
            if other_texts:
                self.retrieval_engine.view_ended.set()
            stored = persist() if persist is not None else None
        except BaseException as exc:
            if other_texts:
                self.retrieval_engine.view_ended.clear()
            # Restore keys before rebuilding search so the restored embedder reads the old key.
            key_restore_failed = False
            try:
                restore_key_changes()
            except Exception as key_exc:
                key_restore_failed = True
                logger.error("Could not restore the saved provider keys: %s", type(key_exc).__name__)
            self._restore_config_snapshot(snapshot, rebuild_provider=key_restore_failed, same_index=other_texts)
            if key_restore_failed and isinstance(exc, Exception):
                raise RuntimeError(f"{exc}. The saved provider keys could not be restored.") from exc
            raise
        if other_texts:
            self._expect_leftovers()
            stopped = self.exam.stop_for_view_change()
            self.retrieval_engine.start_over(retrieval_config)
            self.exam = Exam(self)
            self.exam.job = stopped
            self.memory.clear_all()  # Shortened summaries belong to the previous view.
            self.orchestrator.forget_derived_artifacts(files=False)  # With masking on, ``Leftovers`` deletes them.
            get_cache_manager().queries.invalidate_all()
        # Clearing conversation memory and advancing the screening revision
        # cannot be undone, so they wait until every step has succeeded.
        self.orchestrator.apply_screening_inputs(previous_screening_policy)
        self.local_first.refresh(cfg)
        self._keys_half_removed = frozenset()
        self._prepare_document_view()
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

    def _restore_config_snapshot(self, snapshot: dict, *, rebuild_provider: bool = False, same_index: bool = False) -> None:
        """Put back what apply_config changed. Each step is tried on its own."""
        self.planner = snapshot["planner"]
        for planner, state in snapshot["planners"]:
            restore_planner_config_state(planner, state)
        self.orchestrator.restore_config_state(snapshot["orchestrator"])
        if rebuild_provider:
            # When keys could not be restored, align answers and planners with the vault too.
            restored_cfg = getattr(self.orchestrator, "_config", None)
            if restored_cfg is not None:
                try:
                    rebuilt = self.orchestrator.build_provider(restored_cfg)
                    self.orchestrator._provider = rebuilt
                    for planner in (self.simple_planner, self.smart_planner, self.planner):
                        if hasattr(planner, "set_provider"):
                            planner.set_provider(rebuilt)
                except Exception as exc:  # pragma: no cover - best effort
                    logger.error("Could not rebuild the provider from the vault: %s", type(exc).__name__)
        engine = self.retrieval_engine
        previous = snapshot["retrieval"]
        if previous is not None and (rebuild_provider or getattr(engine, "_config", None) is not previous):
            try:
                engine.reconfigure(previous, **({"later": True} if same_index else {}))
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

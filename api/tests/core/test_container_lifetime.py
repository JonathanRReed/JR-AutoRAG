"""A closed service container leaves nothing behind: no loader thread, engine or model.

These tests look at objects and threads, not at megabytes. Model loads are slow fakes.
"""

from __future__ import annotations

import gc
import threading
import time
import weakref

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import model_store, services, state
from app.core import hybrid_retrieval
from app.core.artifact_builder import get_artifact_builder
from app.core.hybrid_retrieval import HybridConfig
from app.core.source_screening import POLICY_WITHHOLD
from app.embedding_profiles import DEFAULT_EMBEDDING_MODEL

LOADER = "autorag-model-loader"


class SlowModels:
    """Stands in for the PyTorch model classes and counts the loads that overlap."""

    def __init__(self, seconds: float = 0.05) -> None:
        self.seconds, self.gate, self.started = seconds, None, threading.Event()
        self.loads: list[str] = []
        self.offline: list[bool] = []
        self.beside: list[list[str]] = []  # The models in memory when each load begins.
        self.broken: set[str] = set()
        self.now = self.most = 0
        self._lock = threading.Lock()
        outer = self

        class Model:
            def __init__(self, name, **options):
                with outer._lock:
                    outer.loads.append(name)
                    outer.offline.append(options.get("local_files_only") is True)
                    outer.now += 1
                    outer.most = max(outer.most, outer.now)
                    outer.beside.append(sorted(key[1] for key in outer.in_use()))
                    if name in outer.broken:
                        outer.now -= 1
                        raise OSError("damaged weights")
                outer.started.set()
                if outer.gate is None:
                    time.sleep(outer.seconds)
                else:
                    assert outer.gate.wait(10)
                with outer._lock:
                    outer.now -= 1
                self.itself = self  # A cycle, as real PyTorch modules can have.

            def encode(self, texts, **_):
                return np.ones((len(texts), 768), dtype=np.float32)

            def predict(self, pairs, **_):
                return np.zeros(len(pairs), dtype=np.float32)

        class Reranker(Model):
            pass

        self.Model, self.Reranker = Model, Reranker


@pytest.fixture()
def slow(monkeypatch):
    models = SlowModels()
    monkeypatch.setattr(hybrid_retrieval, "_get_sentence_transformer", lambda: models.Model)
    monkeypatch.setattr(hybrid_retrieval, "_get_cross_encoder", lambda: models.Reranker)
    before = {t for t in threading.enumerate() if t.name == LOADER}
    models.loaders = lambda: [t for t in threading.enumerate() if t.name == LOADER and t not in before]
    gc.collect()
    models.others = set(model_store._loaded)  # Left by tests that never close their engine.
    models.in_use = lambda: [key for key in list(model_store._loaded) if key not in models.others]
    return models


def build(folder, **retrieval):
    """A container whose configuration names PyTorch models."""
    container = services.ServiceContainer(base_path=folder)
    engine = container.retrieval_engine
    assert engine.wait_for_models(10)
    engine.reconfigure(HybridConfig(embedding_model="org/embedder", reranker_model="org/reranker",
                                    use_reranking=True, **retrieval))
    return container


def test_closed_containers_leave_no_loader_engine_or_model(slow, tmp_path, monkeypatch):
    engines = []
    for number in range(5):
        # Keep looking up the same builder after the container releases its directory.
        monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / str(number)))
        container = services.ServiceContainer()
        builder = get_artifact_builder()
        engines.append(weakref.ref(container.retrieval_engine))
        container.close(seconds=10)  # Usually while its loader is at work or waiting.
        container.close()
        assert get_artifact_builder() is builder
        assert builder._source_screener.policy() == POLICY_WITHHOLD
    # The last container is still referenced here. Its engine must be gone all the same.
    gc.collect()
    assert slow.most <= 1
    assert slow.loaders() == []
    assert [ref() for ref in engines] == [None] * 5
    assert slow.in_use() == []
    assert state.get_orchestrator() is None
    # The shared artifact builder held the last engine through its screener. It must still screen.
    assert get_artifact_builder()._source_screener.policy() == POLICY_WITHHOLD


def test_containers_closed_during_a_load_stop_before_the_next_one(slow, tmp_path):
    slow.gate = threading.Event()
    containers = [services.ServiceContainer(base_path=tmp_path / str(n)) for n in range(3)]
    engines = [weakref.ref(c.retrieval_engine) for c in containers]
    assert slow.started.wait(10)
    threads = slow.loaders()
    for container in containers:
        container.close(seconds=0)
    slow.gate.set()
    for thread in threads:
        thread.join(10)
    gc.collect()
    assert len(slow.loads) == 1  # Neither the reranker nor the other containers' models.
    assert slow.loaders() == []
    assert [ref() for ref in engines] == [None] * 3
    assert slow.in_use() == []


def test_containers_share_one_model_until_the_last_one_closes(slow, tmp_path):
    first, second = build(tmp_path / "a"), build(tmp_path / "b")
    assert first.retrieval_engine._embedder is second.retrieval_engine._embedder
    assert first.retrieval_engine._reranker is second.retrieval_engine._reranker
    assert slow.loads.count("org/embedder") == slow.loads.count("org/reranker") == 1
    assert all(slow.offline)  # Loading never downloads.
    first.close()
    assert {key[:2] for key in slow.in_use()} == {("embedder", "org/embedder"), ("reranker", "org/reranker")}
    second.close()
    assert slow.in_use() == []


def test_a_settings_change_frees_the_old_model_before_loading_the_new_one(slow, tmp_path, monkeypatch):
    container = build(tmp_path)
    engine, seen = container.retrieval_engine, []
    slow.beside.clear()
    monkeypatch.setattr(engine, "load_index", lambda: seen.append(sorted(key[1] for key in slow.in_use())) or True)
    engine.reconfigure(HybridConfig(embedding_model="org/other", reranker_model="org/reranker", use_reranking=True))
    assert slow.beside == [["org/reranker"]]
    assert seen == [["org/other", "org/reranker"]]
    engine.reconfigure(HybridConfig(embedding_model="org/other", reranker_model="org/reranker", use_reranking=False))
    assert [key[1] for key in slow.in_use()] == ["org/other"]
    container.close()


@pytest.mark.parametrize("old_is_gone", [False, True])
def test_a_failed_switch_loads_the_old_model_again(slow, tmp_path, old_is_gone):
    container = build(tmp_path)
    engine, chunks = container.retrieval_engine, [("sentinel", object())]
    before, engine._chunks = engine._config, chunks
    slow.broken = {DEFAULT_EMBEDDING_MODEL} | ({"org/embedder"} if old_is_gone else set())
    expected = "uses keywords only" if old_is_gone else "previous model restored"
    with pytest.raises(ValueError, match=expected):
        engine.reconfigure(HybridConfig(embedding_model=DEFAULT_EMBEDDING_MODEL, use_reranking=False))
    assert engine._config is before
    assert engine._chunks is chunks
    assert engine._reranker is not None
    assert (engine._embedder is None) == old_is_gone
    assert engine._model_trouble == ({"embedding_model": "failed"} if old_is_gone else {})
    container.close()


def test_a_retry_during_a_load_is_not_lost(slow, tmp_path):
    """A download can finish while the loader is busy with the other model."""
    container = build(tmp_path)
    engine = container.retrieval_engine
    engine._release_models()
    slow.gate, slow.started = threading.Event(), threading.Event()
    engine._reranker_failed = True
    engine._model_trouble["reranker_model"] = "missing"
    engine.start_loading()
    assert slow.started.wait(10)  # Now it is loading the embedder.
    engine.start_loading(retry=True)
    slow.gate.set()
    assert engine.wait_for_models(10)
    assert engine._reranker is not None
    assert "reranker_model" not in engine._model_trouble
    container.close()


def test_the_app_closes_its_container_on_shutdown(slow, tmp_path, monkeypatch):
    from app import main

    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(services, "_container", None)
    with TestClient(main.app) as client:
        assert client.get("/healthz").status_code == 200
        first = weakref.ref(services.get_container().retrieval_engine)
        assert first() is not None
    gc.collect()
    assert services._container is None
    assert first() is None
    assert slow.loaders() == []
    assert slow.in_use() == []

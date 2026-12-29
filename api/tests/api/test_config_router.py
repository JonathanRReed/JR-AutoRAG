from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.core.providers import ProviderError
from app.core.audit import AuditAction
from app.routers import audit_trail
from app.routers import config as config_router
from app.routers.config import list_models, update_config
from app.schemas.config import AppConfig, DeploymentProfile, ProviderConfig


class RecordingConfigStore:
    def __init__(self) -> None:
        self.writes: list[AppConfig] = []

    def read(self) -> AppConfig:
        return AppConfig()

    def write(self, cfg: AppConfig) -> AppConfig:
        self.writes.append(cfg)
        return cfg


class RecordingContainer:
    def __init__(self, *, fail_apply: bool = False) -> None:
        self.config_store = RecordingConfigStore()
        self.fail_apply = fail_apply
        self.events: list[str] = []

    def prepare_config_for_storage(self, cfg: AppConfig) -> AppConfig:
        self.events.append("prepare")
        return cfg

    def apply_config(self, _cfg: AppConfig, persist=None) -> AppConfig | None:
        self.events.append("apply")
        if self.fail_apply:
            raise ProviderError("Ollama Cloud requires an API key")
        return persist() if persist is not None else None


class RecordingAuditLog:
    def __init__(self) -> None:
        self.entries: list = []

    def log(self, entry) -> None:
        self.entries.append(entry)


@pytest.fixture(autouse=True)
def audit_log(monkeypatch: pytest.MonkeyPatch) -> RecordingAuditLog:
    log = RecordingAuditLog()
    monkeypatch.setattr(audit_trail, "get_audit_log", lambda: log)
    return log


def test_update_config_does_not_persist_when_apply_fails(audit_log: RecordingAuditLog) -> None:
    container = RecordingContainer(fail_apply=True)
    cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="Ollama Cloud",
            base_url="https://ollama.com",
            planner_model="llama3",
            generator_model="llama3",
            gatherer_model="llama3",
            api_key="",
        )
    )

    with pytest.raises(HTTPException) as exc_info:
        update_config(cfg, request=None, container=container)

    assert exc_info.value.status_code == 400
    assert "Ollama Cloud requires an API key" in str(exc_info.value.detail)
    assert container.config_store.writes == []
    assert container.events == ["prepare", "apply"]
    [entry] = audit_log.entries
    assert (entry.action, entry.success) == (AuditAction.CONFIG_CHANGE, False)
    assert entry.details == {"source": "put_config", "error": "ProviderError"}


def test_update_config_persists_after_successful_apply() -> None:
    container = RecordingContainer()
    cfg = AppConfig()

    stored = update_config(cfg, request=None, container=container)

    assert stored == cfg
    assert container.config_store.writes == [cfg]
    assert container.events == ["prepare", "apply"]



def test_untrusted_directive_policy_round_trips_through_put_config() -> None:
    assert AppConfig().retrieval.untrusted_directive_policy == "withhold"
    container = RecordingContainer()
    payload = AppConfig().model_dump(mode="json")
    payload["retrieval"]["untrusted_directive_policy"] = "flag"

    stored = update_config(AppConfig.model_validate(payload), request=None, container=container)

    assert stored.retrieval.untrusted_directive_policy == "flag"
    assert stored.model_dump(mode="json")["retrieval"]["untrusted_directive_policy"] == "flag"

@pytest.mark.asyncio
async def test_model_discovery_uses_active_deployment_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    container = RecordingContainer()
    discover = AsyncMock(return_value=[])
    monkeypatch.setattr(config_router, "discover_models", discover)
    provider = ProviderConfig(name="OpenAI", base_url="https://api.openai.com/v1")

    result = await list_models(provider, container=container)

    assert result == []
    discover.assert_awaited_once_with(
        provider,
        deployment_profile=DeploymentProfile.LOCAL_ONLY,
    )


def test_a_failed_config_write_puts_the_running_config_back(tmp_path, monkeypatch) -> None:
    from app.services import ServiceContainer

    container = ServiceContainer(base_path=tmp_path)
    assert container.retrieval_engine.wait_for_models(30)
    before = container.config_store.read()
    assert before.data_policy.pii_redaction_required is True
    revision = container.document_store.get_screening_revision()
    update = before.model_copy(deep=True)
    update.data_policy.pii_redaction_required = False
    update.retrieval.untrusted_directive_policy = "flag"
    planner = container.planner
    update.retrieval.planner_mode = "simple"

    def refuse(cfg: AppConfig) -> AppConfig:
        raise OSError("config file is read-only")

    monkeypatch.setattr(container.config_store, "write", refuse)
    with pytest.raises(HTTPException) as exc_info:
        update_config(update, request=None, container=container)

    assert exc_info.value.status_code == 400
    assert container.orchestrator._config.data_policy.pii_redaction_required is True
    assert container.planner is container.orchestrator._planner is planner
    assert planner._config == before
    assert container.orchestrator.screening_policy() == "withhold"
    assert container.document_store.get_screening_revision() == revision


@pytest.mark.parametrize("busy", ["build", "loading", "empty", "vectors", "preset"])
def test_busy_index_refuses_settings_before_any_change(tmp_path, monkeypatch, busy):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from unittest.mock import Mock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.model_store import LOAD_LOCK
    from app.services import ServiceContainer, get_container

    monkeypatch.setattr("app.core.hybrid_retrieval._get_sentence_transformer", lambda: None)
    monkeypatch.setattr("app.core.hybrid_retrieval._get_cross_encoder", lambda: None)
    container = ServiceContainer(base_path=tmp_path)
    engine = container.retrieval_engine
    assert engine.wait_for_models(20)
    if busy != "empty":
        container.document_store.add("Library", "Opening hours are nine to five.")
        engine.build(vectors=False)
    before = container.config_store.read()
    update = before.model_copy(deep=True)
    update.retrieval.planner_mode = "simple"
    prepare = Mock(wraps=container.prepare_config_for_storage)
    monkeypatch.setattr(container, "prepare_config_for_storage", prepare)
    app = FastAPI()
    app.include_router(config_router.router, prefix="/config")
    app.dependency_overrides[get_container] = lambda: container
    entered, release = Event(), Event()

    def pause(*args):
        entered.set()
        assert release.wait(5)

    def index():
        if busy in {"empty", "loading", "vectors"}:
            with engine._vectors_turn if busy == "vectors" else LOAD_LOCK:
                pause()
        else:
            engine.build(on_progress=lambda *args: None)

    original_build = engine._build_index
    monkeypatch.setattr(engine, "_build_index", pause)
    try:
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as workers:
            def save():
                if busy == "preset":
                    return client.post("/config/presets/fast")
                return client.put("/config", json=update.model_dump(mode="json"))

            writing = workers.submit(index)
            try:
                assert entered.wait(2)
                response = workers.submit(save).result(timeout=1)
                assert response.status_code == 409
                assert "try again" in response.json()["detail"].lower()
                prepare.assert_not_called()
                assert container.config_store.read() == before
                assert container.orchestrator._config == before
            finally:
                release.set()
                writing.result(timeout=2)
            assert container.config_store.read() == before
            monkeypatch.setattr(engine, "_build_index", original_build)
            assert save().status_code == 200
            assert container.config_store.read() != before
    finally:
        container.close()


@pytest.mark.parametrize("preset", [True, False])
def test_save_holds_the_slot_from_the_first_read(tmp_path, monkeypatch, preset):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from app.services import ServiceContainer

    monkeypatch.setattr("app.core.hybrid_retrieval._get_sentence_transformer", lambda: None)
    monkeypatch.setattr("app.core.hybrid_retrieval._get_cross_encoder", lambda: None)
    container = ServiceContainer(base_path=tmp_path)
    assert container.retrieval_engine.wait_for_models(10)
    read = container.config_store.read
    pages_off = read()
    pages_off.data_policy.show_original_pages = False
    first, resume = Event(), Event()

    def paused_read():
        cfg = read()
        if not first.is_set():
            first.set()
            assert resume.wait(4)
        return cfg

    def save():
        if preset:
            return config_router.apply_preset("fast", request=None, container=container)
        return update_config(AppConfig(), request=None, container=container)

    monkeypatch.setattr(container.config_store, "read", paused_read)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(save)
            try:
                assert first.wait(2)
                with pytest.raises(HTTPException) as refused:
                    update_config(pages_off, request=None, container=container)
                assert refused.value.status_code == 409
            finally:
                resume.set()
                pending.result(timeout=3)
            update_config(pages_off, request=None, container=container)
            save()
            assert read().data_policy.show_original_pages is False
    finally:
        container.close()


@pytest.mark.parametrize("action", ["promote", "rollback", "apply", "undo", "delete"])
def test_other_settings_changes_wait_for_the_same_writer(tmp_path, monkeypatch, action):
    from unittest.mock import Mock

    from app.routers import exam, experiments
    from app.services import ServiceContainer

    monkeypatch.setattr("app.core.hybrid_retrieval._get_sentence_transformer", lambda: None)
    monkeypatch.setattr("app.core.hybrid_retrieval._get_cross_encoder", lambda: None)
    container = ServiceContainer(base_path=tmp_path)
    try:
        assert container.retrieval_engine.wait_for_models(10)
        read = Mock(side_effect=AssertionError("read settings while another save was pending"))
        monkeypatch.setattr(container.config_store, "read", read)
        store = Mock()
        with container.retrieval_engine.settings_slot() as ready:
            assert ready
            with pytest.raises(HTTPException) as refused:
                if action == "delete":
                    config_router.remove_provider_key("test", None, container)
                elif action in ("apply", "undo"):
                    exam._change("test", None, container.exam, container, action)
                else:
                    change = experiments.promote_experiment if action == "promote" else experiments.rollback_experiment
                    change("test", None, container, store)
            assert refused.value.status_code == 409
            read.assert_not_called()
            store.get.assert_not_called()
    finally:
        container.close()

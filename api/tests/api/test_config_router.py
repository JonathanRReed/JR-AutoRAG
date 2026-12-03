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
    with pytest.raises(ValueError):
        AppConfig.model_validate({"retrieval": {"untrusted_directive_policy": "ignore"}})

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
    before = container.config_store.read()
    assert before.data_policy.pii_redaction_required is True
    revision = container.document_store.get_screening_revision()
    update = before.model_copy(deep=True)
    update.data_policy.pii_redaction_required = False
    update.retrieval.untrusted_directive_policy = "flag"

    def refuse(cfg: AppConfig) -> AppConfig:
        raise OSError("config file is read-only")

    monkeypatch.setattr(container.config_store, "write", refuse)
    with pytest.raises(HTTPException) as exc_info:
        update_config(update, request=None, container=container)

    assert exc_info.value.status_code == 400
    assert container.orchestrator._config.data_policy.pii_redaction_required is True
    assert container.orchestrator.screening_policy() == "withhold"
    assert container.document_store.get_screening_revision() == revision

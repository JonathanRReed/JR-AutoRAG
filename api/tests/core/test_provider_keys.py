"""Provider keys: stored securely or refused, and removable."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core import secrets_vault
from app.core.config_store import ConfigStore
from app.core.providers import _infer_secret_key_name, resolve_provider_api_key
from app.core.secrets_vault import EncryptedVaultBackend, SecretsVault
from app.routers import audit_trail
from app.routers import config as config_routes
from app.schemas.config import AppConfig, DeploymentProfile, ProviderConfig, ProviderProfile
from app.services import ServiceContainer, get_container

OPENAI = {"name": "OpenAI", "base_url": "https://api.openai.com/v1"}
HOUSE = {"name": "House", "base_url": "https://models.example.org/v1"}
HOUSE_KEY = _infer_secret_key_name(**HOUSE)


@pytest.fixture
def keys(tmp_path, monkeypatch):
    """The real vault, config file and routes, without search, models or a keychain."""
    for name in SecretsVault.KNOWN_SECRETS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AUTORAG_VAULT_KEY", raising=False)
    vault = SecretsVault(prefer_keychain=False, vault_path=tmp_path / "secrets.vault")
    monkeypatch.setattr(secrets_vault, "get_secrets_vault", lambda: vault)
    monkeypatch.setattr("app.core.providers.get_secrets_vault", lambda: vault)
    records = []
    monkeypatch.setattr(audit_trail, "record", lambda *args, **kwargs: records.append(args[2]))

    container = object.__new__(ServiceContainer)
    container.config_store = ConfigStore(tmp_path / "config.json")
    container.config_store.write(AppConfig(deployment_profile=DeploymentProfile.CLOUD_ACCELERATED))
    container.running = None

    def apply_config(cfg, persist=None):
        # What the real one does with a key: build the provider from the config, then save.
        container.running = resolve_provider_api_key(cfg.provider.name, str(cfg.provider.base_url), cfg.provider.api_key)
        return persist() if persist else cfg

    container.apply_config = apply_config
    app = FastAPI()
    app.include_router(config_routes.router, prefix="/config")
    app.dependency_overrides[get_container] = lambda: container
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client, container=container, vault=vault, path=tmp_path, records=records,
            save=lambda provider, **rest: client.put("/config", json={
                "deployment_profile": "cloud_accelerated", "provider": provider, **rest,
            }),
            file=lambda: (tmp_path / "config.json").read_text(),
        )


def break_storage(monkeypatch):
    def full(*args, **kwargs):
        raise OSError("No space left on device")
    monkeypatch.setattr(secrets_vault.os, "replace", full)


def test_a_key_that_cannot_be_stored_securely_is_refused_and_written_nowhere(keys, monkeypatch):
    before = keys.file()
    with monkeypatch.context() as broken:
        broken.setattr(keys.vault, "_vault", None)
        response = keys.save({**OPENAI, "api_key": "sk-typed"})
    assert response.status_code == 400
    assert "was not saved" in response.json()["detail"]
    assert "OPENAI_API_KEY" in response.json()["detail"]
    assert "sk-typed" not in response.text
    assert keys.file() == before


def test_a_failed_write_keeps_the_old_keys_and_does_not_look_saved(keys, monkeypatch):
    assert keys.save({**OPENAI, "api_key": "sk-first"}).status_code == 200
    with monkeypatch.context() as broken:
        break_storage(broken)
        assert keys.vault._vault.get("OPENAI_API_KEY") == "sk-first"
        with pytest.raises(OSError):
            keys.vault.set("OPENAI_API_KEY", "sk-second")
        with pytest.raises(OSError):
            keys.vault.delete("OPENAI_API_KEY")
    assert keys.vault.get("OPENAI_API_KEY") == "sk-first"
    again = EncryptedVaultBackend(vault_path=keys.path / "secrets.vault")
    assert again.get("OPENAI_API_KEY") == "sk-first"
    assert sorted(p.name for p in keys.path.iterdir()) == [".vault_key", "config.json", "secrets.vault"]
    assert (keys.path / "secrets.vault").stat().st_mode & 0o077 == 0


def test_a_key_left_in_the_file_by_an_older_version_survives_and_moves(keys, monkeypatch, caplog):
    old = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED, provider=ProviderConfig(**OPENAI, api_key="sk-old"),
    )
    keys.container.config_store.write(old)
    with monkeypatch.context() as broken:
        broken.setattr(keys.vault, "_vault", None)
        # At start, and on a later save that says nothing about the key.
        assert keys.container._sanitize_config(old).provider.api_key == "sk-old"
        assert keys.save(OPENAI).status_code == 200
        assert "sk-old" in keys.file()
        assert "sk-old" not in caplog.text and "OpenAI" in caplog.text
        # A new one is still refused.
        assert keys.save({**OPENAI, "api_key": "sk-new"}).status_code == 400
        assert "sk-new" not in keys.file()
    assert keys.save(OPENAI).status_code == 200
    assert "sk-old" not in keys.file()
    assert keys.vault.get("OPENAI_API_KEY") == "sk-old"


def test_an_old_key_never_moves_to_another_address(keys):
    keys.container.config_store.write(AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED, provider=ProviderConfig(**OPENAI, api_key="sk-old"),
    ))
    assert keys.save(HOUSE).status_code == 200
    assert keys.vault.get(HOUSE_KEY) is None


def test_a_saved_key_is_listed_by_name_and_can_be_removed(keys):
    assert keys.save({**HOUSE, "api_key": "house-secret"}).status_code == 200
    listed = keys.client.get("/config/provider-keys")
    assert listed.json() == [{"name": HOUSE_KEY, "used_by": ["House"], "saved": True, "from_environment": False}]
    assert "house-secret" not in listed.text
    assert keys.container.running == "house-secret"

    # An empty field means "unchanged", not "delete".
    assert keys.save({**HOUSE, "api_key": ""}).status_code == 200
    assert keys.vault.get(HOUSE_KEY) == "house-secret"

    assert keys.client.delete(f"/config/provider-keys/{HOUSE_KEY}").json() == []
    assert keys.container.running is None
    assert EncryptedVaultBackend(vault_path=keys.path / "secrets.vault").get(HOUSE_KEY) is None
    assert keys.records[-1] == {"source": "remove_provider_key", "key_name": HOUSE_KEY}
    assert keys.client.delete(f"/config/provider-keys/{HOUSE_KEY}").status_code == 404


def test_removing_also_clears_copies_in_the_config_file(keys):
    provider = ProviderConfig(**OPENAI, api_key="sk-old")
    keys.container.config_store.write(AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED, provider=provider,
        provider_profiles=[
            ProviderProfile(name="work", provider=provider),
            ProviderProfile(name="house", provider=ProviderConfig(**HOUSE, api_key="house-secret")),
        ],
    ))
    remaining = keys.client.delete("/config/provider-keys/OPENAI_API_KEY").json()
    assert [row["name"] for row in remaining] == [HOUSE_KEY]
    assert "sk-old" not in keys.file()
    assert "house-secret" in keys.file()


def test_an_environment_key_is_named_but_not_removed(keys, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    assert keys.save(OPENAI).status_code == 200
    assert keys.client.get("/config/provider-keys").json() == [
        {"name": "OPENAI_API_KEY", "used_by": ["OpenAI"], "saved": False, "from_environment": True},
    ]
    assert keys.client.delete("/config/provider-keys/OPENAI_API_KEY").status_code == 404


def test_a_key_the_keychain_will_not_let_go_is_reported(keys, monkeypatch):
    monkeypatch.setattr(keys.vault, "_keychain", SimpleNamespace(get=lambda name: "stuck", delete=lambda name: False))
    response = keys.client.delete("/config/provider-keys/OPENAI_API_KEY")
    assert response.status_code == 500
    assert "could not be removed" in response.json()["detail"]
    assert "stuck" not in response.text

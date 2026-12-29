"""Provider keys: stored securely or refused, and removable."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core import secrets_vault
from app.core.config_store import ConfigStore
from app.core.documents import DocumentStore
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine, RemoteEmbeddingClient
from app.core.providers import ProviderError, ProviderFactory, _infer_secret_key_name
from app.core.secrets_vault import EncryptedVaultBackend, SecretsVault
from app.routers import audit_trail
from app.routers import config as config_routes
from app.schemas.config import AppConfig, DeploymentProfile, ProviderConfig, ProviderProfile
from app.services import ServiceContainer, get_container

OPENAI = {"name": "OpenAI", "base_url": "https://api.openai.com/v1"}
HOUSE = {"name": "House", "base_url": "https://models.example.org/v1"}
OLLAMA_CLOUD = {"name": "Ollama Cloud", "base_url": "https://ollama.com"}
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
        # What the real one does with a key: build the provider from the config, save, and
        # keep the old provider when the save fails.
        provider = ProviderFactory().build(cfg.provider)
        stored = persist() if persist else cfg
        container.running = provider
        container._keys_half_removed = frozenset()
        return stored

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


@pytest.mark.parametrize("key", ["sk-first\nhalf", "sk-first\thalf", "sk-first\u200bhalf", "sk-first\u2026"])
def test_a_key_that_was_pasted_badly_is_refused_and_not_repeated(keys, caplog, capsys, key):
    before = keys.file()
    response = keys.save({**OPENAI, "api_key": key})
    assert response.status_code == 400
    assert "Copy the key again" in response.json()["detail"]
    printed = capsys.readouterr()
    assert "sk-first" not in response.text + caplog.text + printed.out + printed.err
    assert keys.file() == before
    assert keys.vault.get("OPENAI_API_KEY") is None
    assert keys.save({**OPENAI, "api_key": " sk-whole\n"}).status_code == 200, "a line break at the end does no harm"
    assert keys.vault.get("OPENAI_API_KEY") == "sk-whole"


def test_one_badly_pasted_key_keeps_the_good_one_from_being_saved_too(keys):
    assert keys.save({**OPENAI, "api_key": "sk-old"}).status_code == 200
    profiles = [{"name": "house", "provider": {**HOUSE, "api_key": "house\nhalf"}}]
    assert keys.save({**OPENAI, "api_key": "sk-new"}, provider_profiles=profiles).status_code == 400
    assert keys.vault.get("OPENAI_API_KEY") == "sk-old"


def test_words_in_place_of_a_key_are_fine_for_a_local_server(keys):
    assert keys.save({**HOUSE, "api_key": "not needed"}).status_code == 200


@pytest.mark.parametrize("name", ["OpenAI", "Ollama Cloud", "OpenRouter"])
def test_a_damaged_key_that_was_saved_before_is_never_repeated(keys, monkeypatch, caplog, capsys, name):
    provider = {
        "OpenAI": OPENAI, "Ollama Cloud": OLLAMA_CLOUD, "OpenRouter": {"name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1"},
    }[name]
    keys.vault.set(_infer_secret_key_name(**provider), "made-up-first\nhalf")
    monkeypatch.setattr("httpx.AsyncHTTPTransport.handle_async_request", lambda *args: pytest.fail("it was sent"))
    built = ProviderFactory().build(ProviderConfig(**provider, generator_model="model"))
    with pytest.raises(ProviderError, match="Copy the key again") as refused:
        asyncio.run(built.chat([{"role": "user", "content": "hello"}]))
    assert "made-up" not in str(refused.value)
    with pytest.raises(ProviderError, match="Copy the key again"):
        RemoteEmbeddingClient(model="text-embedding-3-small", api_key="made-up-first\nhalf").encode(["hello"])
    printed = capsys.readouterr()
    assert "made-up" not in caplog.text + printed.out + printed.err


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
        assert "sk-old" not in caplog.text and "OPENAI_API_KEY" in caplog.text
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
    assert keys.container.running.api_key == "house-secret"

    # An empty field means "unchanged", not "delete".
    assert keys.save({**HOUSE, "api_key": ""}).status_code == 200
    assert keys.vault.get(HOUSE_KEY) == "house-secret"

    assert keys.client.delete(f"/config/provider-keys/{HOUSE_KEY}").json() == []
    assert keys.container.running.api_key is None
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


def with_profile(active_key, profile_key):
    """What an older version could leave in config.json: two keys for one address."""
    return AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(**OPENAI, api_key=active_key),
        provider_profiles=[ProviderProfile(name="work", provider=ProviderConfig(**OPENAI, api_key=profile_key))],
    )


def test_removing_the_ollama_cloud_key_leaves_an_app_that_runs_and_starts(keys):
    assert keys.save({**OLLAMA_CLOUD, "api_key": "oc-secret"}).status_code == 200
    assert keys.client.delete("/config/provider-keys/OLLAMA_API_KEY").json() == []
    assert keys.container.running.api_key is None
    # The next start builds this same provider. It may only fail when it is asked something.
    provider = ProviderFactory().build(keys.container.config_store.read().provider)
    with pytest.raises(ProviderError, match="requires an API key"):
        asyncio.run(provider.chat([{"role": "user", "content": "hi"}]))
    # Another setting can still be saved.
    assert keys.save(OLLAMA_CLOUD, retrieval={"top_k": 7}).status_code == 200


def test_choosing_ollama_cloud_without_a_key_is_still_refused_at_once(keys):
    before = keys.file()
    response = keys.save(OLLAMA_CLOUD)
    assert response.status_code == 400
    assert "requires an API key" in response.json()["detail"]
    assert keys.file() == before


def test_two_old_keys_for_one_address_do_not_stop_the_start(keys, monkeypatch, caplog):
    old = with_profile("sk-active", "sk-profile")
    with monkeypatch.context() as broken:
        broken.setattr(keys.vault, "_vault", None)
        kept = keys.container._sanitize_config(old)
        assert kept.model_dump() == old.model_dump()
    moved = keys.container._sanitize_config(old)
    assert (moved.provider.api_key, moved.provider_profiles[0].provider.api_key) == (None, None)
    assert keys.vault.get("OPENAI_API_KEY") == "sk-active"
    assert "2 different keys for OPENAI_API_KEY" in caplog.text and "sk-" not in caplog.text


def test_an_old_key_never_replaces_the_one_just_typed(keys):
    old = with_profile("sk-old", "sk-old")
    keys.container.config_store.write(old)
    profiles = [{"name": "work", "provider": OPENAI}]
    assert keys.save({**OPENAI, "api_key": "sk-new"}, provider_profiles=profiles).status_code == 200
    assert keys.vault.get("OPENAI_API_KEY") == "sk-new"
    assert "sk-" not in keys.file()


def test_an_old_key_is_kept_when_another_provider_is_chosen(keys):
    keys.container.config_store.write(with_profile("sk-old", "sk-old"))
    assert keys.save({**HOUSE, "api_key": "house-secret"}).status_code == 200
    assert keys.vault.get("OPENAI_API_KEY") == "sk-old"
    assert "sk-old" not in keys.file()


def test_a_change_that_would_lose_an_old_key_is_refused_while_storage_is_broken(keys, monkeypatch):
    keys.container.config_store.write(with_profile("sk-old", "sk-old"))
    before = keys.file()
    ollama = {"name": "Ollama", "base_url": "http://127.0.0.1:9"}
    with monkeypatch.context() as broken:
        break_storage(broken)
        # Writing config.json still works; only secure storage is broken.
        broken.setattr(keys.container.config_store, "write", lambda cfg: pytest.fail("the key would be gone"))
        refused = keys.save(ollama)
    assert refused.status_code == 400
    assert "OPENAI_API_KEY is still in config.json" in refused.json()["detail"]
    assert "sk-old" not in refused.text
    assert keys.file() == before

    with monkeypatch.context() as broken:
        broken.setattr(keys.vault, "_vault", None)
        assert keys.client.delete("/config/provider-keys/OPENAI_API_KEY").json() == []
        assert keys.save(ollama).status_code == 200, "the way out that the message names works"


def test_a_removal_that_failed_half_way_can_be_tried_again(keys, monkeypatch):
    assert keys.save({**OPENAI, "api_key": "sk-secret"}).status_code == 200
    with monkeypatch.context() as full_disk:
        full_disk.setattr(
            keys.container.config_store, "write", lambda cfg: (_ for _ in ()).throw(OSError("No space left on device"))
        )
        assert keys.client.delete("/config/provider-keys/OPENAI_API_KEY").status_code == 500
    assert keys.container.running.api_key == "sk-secret"
    assert [row["name"] for row in keys.client.get("/config/provider-keys").json()] == ["OPENAI_API_KEY"]

    again = keys.client.delete("/config/provider-keys/OPENAI_API_KEY")
    assert (again.status_code, again.json()) == (200, [])
    assert keys.container.running.api_key is None


def test_typing_the_second_of_two_old_keys_keeps_that_one(keys):
    keys.container.config_store.write(with_profile("sk-active", "sk-profile"))
    profiles = [{"name": "work", "provider": {**OPENAI, "api_key": "sk-profile"}}]
    assert keys.save({**OPENAI, "api_key": "sk-profile"}, provider_profiles=profiles).status_code == 200
    assert keys.vault.get("OPENAI_API_KEY") == "sk-profile"


def test_search_by_meaning_comes_back_with_the_key(tmp_path, monkeypatch):
    class Embedder:
        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 4), dtype=np.float32)

    available = True
    monkeypatch.setattr(HybridRetrievalEngine, "_init_models", lambda self: setattr(
        self, "_embedder", Embedder() if available else None))
    store = DocumentStore(tmp_path / "documents.db")
    config = HybridConfig(embedding_model="text-embedding-3-large", use_reranking=False)
    engine = HybridRetrievalEngine(store, config, persist_path=None)
    store.add(title="One", text="Payroll questions go to the service desk.")
    engine.build()
    assert engine._embeddings is not None

    available = False
    engine.reconfigure(config)
    engine.index_documents([store.add(title="Two", text="Trains are booked at the travel desk.")])
    assert engine._embeddings is None

    available = True
    engine.reconfigure(config)
    assert len(engine._embeddings) == len(engine._chunks) == 2


def test_search_by_meaning_comes_back_when_a_mistyped_key_is_corrected(keys, monkeypatch, tmp_path):
    from app.core.hybrid_retrieval import RemoteEmbeddingClient

    asked: list[str] = []

    def encode(self, texts, **kwargs):
        asked.append(self.api_key)
        if self.api_key != "sk-right":
            raise RuntimeError("401")
        return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setattr(RemoteEmbeddingClient, "encode", encode)
    monkeypatch.setattr("app.core.hybrid_retrieval.get_secrets_vault", lambda: keys.vault)
    keys.vault.set("OPENAI_API_KEY", "sk-wrong")
    config = HybridConfig(embedding_model="text-embedding-3-large", use_reranking=False)
    store = DocumentStore(tmp_path / "documents.db")
    engine = HybridRetrievalEngine(store, config, persist_path=None)
    store.add(title="One", text="Payroll questions go to the service desk.")
    engine.build()
    assert engine._embeddings is None

    # Saving the settings again with the same key asks for nothing.
    asked.clear()
    engine.reconfigure(config)
    assert asked == []

    keys.vault.set("OPENAI_API_KEY", "sk-right")
    engine.reconfigure(config)
    assert len(engine._embeddings) == len(engine._chunks) == 1


def test_search_lets_go_of_a_removed_openai_key(keys, monkeypatch, tmp_path):
    monkeypatch.setattr("app.core.hybrid_retrieval.get_secrets_vault", lambda: keys.vault)
    keys.vault.set("OPENAI_API_KEY", "sk-first")
    config = HybridConfig(embedding_model="text-embedding-3-large", use_reranking=False)
    engine = HybridRetrievalEngine(DocumentStore(tmp_path / "documents.db"), config, persist_path=tmp_path / "indexes")
    engine._init_models()
    assert engine._embedder.api_key == "sk-first"
    keys.vault.set("OPENAI_API_KEY", "sk-second")
    engine.reconfigure(config)
    assert engine._embedder.api_key == "sk-second"
    keys.vault.delete("OPENAI_API_KEY")
    engine.reconfigure(config)
    assert engine._embedder is None

    cfg = AppConfig(retrieval={"embedding_model": "text-embedding-3-large"})
    keys.container.config_store.write(cfg)
    keys.vault.set("OPENAI_API_KEY", "sk-third")
    assert keys.client.get("/config/provider-keys").json()[0]["used_by"] == ["OpenAI search model"]


@pytest.mark.parametrize("action", ["replace", "add", "remove"])
def test_config_write_failure_restores_stored_keys(keys, monkeypatch, action):
    name = "OPENAI_API_KEY"
    if action != "add":
        assert keys.save({**OPENAI, "api_key": "sk-first"}).status_code == 200
    before = keys.file()
    monkeypatch.setattr(keys.container.config_store, "write", lambda cfg: (_ for _ in ()).throw(OSError("full")))
    if action == "remove":
        assert keys.client.delete(f"/config/provider-keys/{name}").status_code == 500
    else:
        assert keys.save({**OPENAI, "api_key": "sk-second"}).status_code == 400
    assert keys.file() == before
    expected = None if action == "add" else "sk-first"
    assert keys.vault.get(name) == expected
    assert EncryptedVaultBackend(vault_path=keys.path / "secrets.vault").get(name) == expected


@pytest.mark.parametrize("action", ["replace", "remove"])
def test_config_write_failure_restores_keys_before_rebuilding_search(tmp_path, monkeypatch, action):
    for name in SecretsVault.KNOWN_SECRETS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AUTORAG_VAULT_KEY", raising=False)
    vault = SecretsVault(prefer_keychain=False, vault_path=tmp_path / "secrets.vault")
    monkeypatch.setattr(secrets_vault, "get_secrets_vault", lambda: vault)
    monkeypatch.setattr("app.core.providers.get_secrets_vault", lambda: vault)
    monkeypatch.setattr("app.core.hybrid_retrieval.get_secrets_vault", lambda: vault)
    monkeypatch.setattr("app.core.hybrid_retrieval._get_sentence_transformer", lambda: None)
    monkeypatch.setattr("app.core.hybrid_retrieval._get_cross_encoder", lambda: None)
    used_keys: list[str] = []

    def encode(self, texts, **kwargs):
        used_keys.append(self.api_key)
        return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setattr(RemoteEmbeddingClient, "encode", encode)

    container = ServiceContainer(base_path=tmp_path)
    try:
        assert container.retrieval_engine.wait_for_models(10)
        container.document_store.add("Guide", "Payroll questions go to the service desk.")
        app = FastAPI()
        app.include_router(config_routes.router, prefix="/config")
        app.dependency_overrides[get_container] = lambda: container
        with TestClient(app) as client:
            initial = {
                "deployment_profile": "cloud_accelerated",
                "provider": {**OPENAI, "api_key": "sk-first"},
                "retrieval": {"embedding_model": "text-embedding-3-large", "use_reranking": False},
            }
            assert client.put("/config", json=initial).status_code == 200
            assert container.retrieval_engine._embedder is not None
            assert container.retrieval_engine._embedder.api_key == "sk-first"

            def disk_full(_cfg):
                raise OSError("No space left on device")

            monkeypatch.setattr(container.config_store, "write", disk_full)
            if action == "remove":
                assert client.delete("/config/provider-keys/OPENAI_API_KEY").status_code == 500
            else:
                replaced = {
                    **initial,
                    "provider": {**OPENAI, "api_key": "sk-second"},
                }
                assert client.put("/config", json=replaced).status_code == 400

            assert vault.get("OPENAI_API_KEY") == "sk-first"
            assert container.retrieval_engine._embedder is not None
            assert container.retrieval_engine._embedder.api_key == "sk-first"
            used_keys.clear()
            assert asyncio.run(container.retrieval_engine.query(f"payroll {action}"))
            assert used_keys == ["sk-first"]
    finally:
        container.close()


@pytest.mark.parametrize("action", ["replace", "remove"])
def test_double_failure_aligns_search_planner_and_answers_with_vault(tmp_path, monkeypatch, action):
    for name in SecretsVault.KNOWN_SECRETS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AUTORAG_VAULT_KEY", raising=False)
    vault = SecretsVault(prefer_keychain=False, vault_path=tmp_path / "secrets.vault")
    monkeypatch.setattr(secrets_vault, "get_secrets_vault", lambda: vault)
    monkeypatch.setattr("app.core.providers.get_secrets_vault", lambda: vault)
    monkeypatch.setattr("app.core.hybrid_retrieval.get_secrets_vault", lambda: vault)
    monkeypatch.setattr("app.core.hybrid_retrieval._get_sentence_transformer", lambda: None)
    monkeypatch.setattr("app.core.hybrid_retrieval._get_cross_encoder", lambda: None)
    monkeypatch.setattr(
        RemoteEmbeddingClient,
        "encode",
        lambda self, texts, **kwargs: np.ones((len(texts), 4), dtype=np.float32),
    )

    container = ServiceContainer(base_path=tmp_path)
    try:
        assert container.retrieval_engine.wait_for_models(10)
        app = FastAPI()
        app.include_router(config_routes.router, prefix="/config")
        app.dependency_overrides[get_container] = lambda: container
        with TestClient(app) as client:
            initial = {
                "deployment_profile": "cloud_accelerated",
                "provider": {**OPENAI, "api_key": "sk-first"},
                "retrieval": {"embedding_model": "text-embedding-3-large", "use_reranking": False},
            }
            assert client.put("/config", json=initial).status_code == 200
            assert container.orchestrator._provider.api_key == "sk-first"
            assert container.smart_planner._provider.api_key == "sk-first"
            assert container.retrieval_engine._embedder.api_key == "sk-first"

            # First failure: config write fails. Second failure: restoring the vault fails too.
            def disk_full(_cfg):
                break_storage(monkeypatch)
                raise OSError("No space left on device")

            monkeypatch.setattr(container.config_store, "write", disk_full)
            if action == "remove":
                response = client.delete("/config/provider-keys/OPENAI_API_KEY")
                assert response.status_code == 500
                expected = None
            else:
                replaced = {
                    **initial,
                    "provider": {**OPENAI, "api_key": "sk-second"},
                }
                response = client.put("/config", json=replaced)
                assert response.status_code == 400
                expected = "sk-second"

            assert "keys could not be restored" in response.json()["detail"].lower()
            assert vault.get("OPENAI_API_KEY") == expected
            assert container.orchestrator._provider.api_key == expected
            assert container.smart_planner._provider.api_key == expected
            if expected is None:
                assert container.retrieval_engine._embedder is None
            else:
                assert container.retrieval_engine._embedder is not None
                assert container.retrieval_engine._embedder.api_key == expected
    finally:
        container.close()

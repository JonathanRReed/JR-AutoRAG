"""Settings, keys and access rules of the last release still work, and survive a stop halfway through a save.

The files in fixtures/saved_by_v032 were written by the code of 0.3.2. The keys in them are made up.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from app.core import document_acl, secrets_vault
from app.core.providers import _infer_secret_key_name
from app.core.secrets_vault import SecretsVault
from app.services import ServiceContainer

OLD_FILES = Path(__file__).parents[1] / "fixtures" / "saved_by_v032"
OPENAI, HOUSE = "OPENAI_API_KEY", _infer_secret_key_name("House", "https://models.example.org/v1")
OLD_KEYS = {OPENAI: "made-up-openai-key", HOUSE: "made-up-house-key"}


class PowerCut(BaseException):
    """Everything stops here, also the cleanup that an ordinary error would still get."""


@pytest.fixture
def data(tmp_path, monkeypatch):
    for name in SecretsVault.KNOWN_SECRETS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AUTORAG_VAULT_KEY", raising=False)
    folder = tmp_path / "data"
    shutil.copytree(OLD_FILES, folder)
    return folder


@pytest.fixture
def start(data, monkeypatch):
    """Start the app on the data folder, with nothing left in memory from the time before."""
    def start() -> ServiceContainer:
        vault = SecretsVault(prefer_keychain=False, vault_path=data / "secrets.vault")
        monkeypatch.setattr(secrets_vault, "get_secrets_vault", lambda: vault)
        monkeypatch.setattr("app.core.providers.get_secrets_vault", lambda: vault)
        monkeypatch.setattr(document_acl, "_acl_store", None)
        monkeypatch.setattr(document_acl, "_acl_enforcer", None)
        return ServiceContainer(data)
    return start


def keys_in_use(container: ServiceContainer) -> dict[str, str | None]:
    """The key each provider would be called with."""
    cfg = container.config_store.read()
    return {
        _infer_secret_key_name(provider.name, str(provider.base_url)): container.provider_factory.build(provider).api_key
        for provider in (cfg.provider, *(profile.provider for profile in cfg.provider_profiles))
    }


# Settings of answer steps that are gone. An older version that opens the data uses its own defaults for them.
GONE = {"flare_generation", "enforce_evidence_contract", "multi_resolution", "self_rag_critic"}


def kept_from(old, now):
    """``now`` without the settings that 0.3.2 did not have."""
    if isinstance(old, dict) and isinstance(now, dict):
        return {name: kept_from(value, now[name]) for name, value in old.items() if name in now}
    return now


def readable_files(data: Path) -> str:
    return "\n".join(file.read_text(errors="replace") for file in data.rglob("*") if file.is_file())


def cut_the_power(monkeypatch, data: Path, step: int):
    """Stop at a step of the saves: odd steps just before a file is replaced, even ones just after."""
    steps: list[str] = []
    real_replace, real_unlink = os.replace, os.unlink
    kept = {"config.json", "secrets.vault", "document_acls.json"}

    def replace(source, target, **kwargs):
        if Path(target).name not in kept:
            return real_replace(source, target, **kwargs)
        for part in ("before", "after"):
            steps.append(f"{part} {Path(target).name}")
            if len(steps) >= step:
                raise PowerCut
            if part == "before":
                real_replace(source, target, **kwargs)

    def unlink(path, **kwargs):
        if len(steps) >= step:
            raise PowerCut
        return real_unlink(path, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(os, "unlink", unlink)
    return steps


def assert_nothing_was_lost(container: ServiceContainer, data: Path, keys: dict[str, str]) -> None:
    assert keys_in_use(container) == keys
    old = json.loads((OLD_FILES / "config.json").read_text())
    now = container.config_store.read().model_dump(mode="json")
    for name in GONE:
        old["retrieval"].pop(name)
    for settings in (old, now):
        for provider in (settings["provider"], settings["provider_profiles"][0]["provider"]):
            provider.pop("api_key")
    assert kept_from(old, now) == old
    rules = document_acl.get_acl_store()
    assert rules.get("doc-ann").can_read("ann") and not rules.get("doc-ann").can_read("bob")
    assert rules.get("doc-open").can_read("bob")
    text = readable_files(data)
    assert not [key for key in {*keys.values(), *OLD_KEYS.values()} if key in text], "a key is on the disk as plain text"


def test_files_of_the_last_release_work_after_the_update(data, start):
    assert all(key in readable_files(data) for key in OLD_KEYS.values())
    assert_nothing_was_lost(start(), data, OLD_KEYS)
    assert_nothing_was_lost(start(), data, OLD_KEYS)


# Two keys move to secure storage, then the settings file is written without them.
@pytest.mark.parametrize("step", range(1, 7))
def test_the_first_start_after_the_update_may_be_cut_off(data, start, monkeypatch, step):
    with monkeypatch.context() as patch:
        steps = cut_the_power(patch, data, step)
        with pytest.raises(PowerCut):
            start()
    assert steps[-1].endswith("secrets.vault" if step <= 4 else "config.json")
    assert_nothing_was_lost(start(), data, OLD_KEYS)


@pytest.mark.parametrize("step", range(1, 5))
def test_saving_a_new_key_may_be_cut_off(data, start, monkeypatch, step):
    container = start()
    changed = container.config_store.read()
    changed.provider.api_key = "made-up-new-key"
    with monkeypatch.context() as patch:
        steps = cut_the_power(patch, data, step)
        with pytest.raises(PowerCut):  # The two steps of PUT /config.
            stored = container.prepare_config_for_storage(changed)
            container.apply_config(stored, persist=lambda: container.config_store.write(stored))
    assert steps[-1].endswith("secrets.vault" if step <= 2 else "config.json")
    # The old key or the new one, never none, and nothing else changed.
    now = OLD_KEYS if step == 1 else {**OLD_KEYS, OPENAI: "made-up-new-key"}
    assert_nothing_was_lost(start(), data, now)


@pytest.mark.parametrize("step", [1, 2])
def test_changing_an_access_rule_may_be_cut_off(data, start, monkeypatch, step):
    running = start()  # Kept: the data folder is only in use while the app that chose it is alive.
    rules = document_acl.get_acl_store()
    rule = rules.get("doc-ann")
    rule.readers.append("carol")
    with monkeypatch.context() as patch:
        cut_the_power(patch, data, step)
        with pytest.raises(PowerCut):
            rules.set(rule)
    del running
    container = start()
    assert document_acl.get_acl_store().get("doc-ann").can_read("carol") is (step == 2)
    assert_nothing_was_lost(container, data, OLD_KEYS)

"""Tests for persisted configuration handling."""

from __future__ import annotations

import json

from app.core.config_store import ConfigStore
from app.schemas.config import AppConfig


def test_config_store_repairs_persisted_zero_dense_k(tmp_path) -> None:
    path = tmp_path / "config.json"
    payload = AppConfig().model_dump(mode="json")
    payload["retrieval"]["dense_k"] = 0
    path.write_text(json.dumps(payload), encoding="utf-8")
    store = ConfigStore(path)

    cfg = store.read()

    assert cfg.retrieval.dense_k == 1
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["retrieval"]["dense_k"] == 1


def test_a_saved_config_that_names_removed_settings_still_loads(tmp_path) -> None:
    path = tmp_path / "config.json"
    saved = AppConfig().model_dump(mode="json")
    saved["retrieval"].update(
        dense_k=7, enforce_evidence_contract=True, multi_resolution=True, self_rag_critic=True,
        thinking_outline_mode="sync", flare_generation=True,
    )
    path.write_text(json.dumps(saved))
    retrieval = ConfigStore(path).read().retrieval
    assert retrieval.dense_k == 7
    assert "flare_generation" not in retrieval.model_dump()

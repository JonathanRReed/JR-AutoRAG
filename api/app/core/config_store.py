"""Configuration persistence utilities."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from threading import RLock

from ..schemas.config import AppConfig
from .paths import data_path


class ConfigStore:
    """JSON-backed AppConfig persistence.

    Persists a single configuration profile to disk so the admin console can
    read/write settings without restarting the FastAPI process.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path or data_path("config.json"))
        self._lock = RLock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self.write(AppConfig())

    @property
    def path(self) -> Path:
        return self._path

    def _atomic_write_text(self, text: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self._path.parent,
            prefix=f".{self._path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self._path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def read(self) -> AppConfig:
        with self._lock:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            # Saved partial configs predate the modern default. Preserve their
            # legacy space rather than silently rebuilding an existing corpus.
            if isinstance(data, dict):
                legacy_retrieval = data.setdefault("retrieval", {})
                if isinstance(legacy_retrieval, dict):
                    legacy_retrieval.setdefault("embedding_model", "BAAI/bge-base-en-v1.5")
                    legacy_retrieval.setdefault("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
                    legacy_retrieval.setdefault("rerank_pool", 20)
                    legacy_retrieval.setdefault("use_reranking", True)
            repaired = False
            retrieval = data.get("retrieval") if isinstance(data, dict) else None
            if isinstance(retrieval, dict) and retrieval.get("dense_k") == 0:
                retrieval["dense_k"] = 1
                repaired = True
            cfg = AppConfig.model_validate(data)
            if repaired:
                payload = cfg.model_dump(mode="json")
                self._atomic_write_text(json.dumps(payload, indent=2))
            return cfg

    def write(self, cfg: AppConfig) -> AppConfig:
        payload = cfg.model_dump(mode="json")
        with self._lock:
            self._atomic_write_text(json.dumps(payload, indent=2))
        return cfg

"""The two small models that a shelf can be searched with. Both come from the app's own model store, and nothing is downloaded here."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

from .. import model_store
from ..model_store import LIGHT_MODELS

logger = logging.getLogger(__name__)

SEARCH = "hotchpotch/bekko-embedding-v1-a25m"
RERANKING = "cross-encoder/ettin-reranker-32m-v1-full"
NUMBERS = 384  # Of one vector.
_EXCERPTS = 1  # Another number when other excerpts are taken from a file. Then all vectors have to be made again.


def made_with() -> dict[str, Any]:
    """What the vectors of today are made with. Those of two shelves can only be compared when this is the same."""
    model = LIGHT_MODELS[SEARCH]
    return {"name": model.model_id, "revision": model.revision, "sha256": model.onnx.sha256, "excerpts": _EXCERPTS}


def begun(state: dict[str, Any] | None) -> dict[str, Any]:
    """The vectors that a shelf has, or none yet when they were made with something else."""
    return state if state and state["model"] == made_with() else {"model": made_with(), "batches": [], "gone": None, "upto": 1}


def is_there(name: str) -> bool:
    return model_store._runtime_available() and model_store.installed(name)


def processors() -> int:
    """How many this process may use, which can be fewer than the computer has."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


class Models:
    """The models of one reader. Each is loaded at the first question that needs it, and then kept."""

    def __init__(self) -> None:
        self._loaded: dict[str, Any] = {}
        self._lock = threading.Lock()

    def get(self, name: str) -> Any | None:
        """The model, or None when it isn't on this computer or can't be used."""
        with self._lock:
            if name not in self._loaded:
                if not is_there(name):
                    return None
                # A question waits for its model, so all processors may work on it.
                os.environ.setdefault("AUTORAG_ONNX_THREADS", str(min(16, processors())))
                try:
                    load = model_store.load_embedder if LIGHT_MODELS[name].dimensions else model_store.load_reranker
                    self._loaded[name] = load(name)
                except Exception as error:  # A damaged file, for example. The search by words still works.
                    logger.warning("The model %s could not be loaded: %s", name, error)
                    self._loaded[name] = None
            return self._loaded[name]

    def state(self, name: str) -> str:
        """``unchecked``: its files are there. Their checksums are compared when it is loaded, at the first question that needs it."""
        if name in self._loaded:
            return "failed" if self._loaded[name] is None else "ready"
        return "unchecked" if is_there(name) else "missing"

"""Core services for JR AutoRAG backend."""
from importlib import import_module
from typing import Any

# Loaded when they are first asked for: a program that only needs one part should not have to load all of them.
_HOME = {
    "ConfigStore": "config_store",
    "DocumentStore": "documents",
    "Planner": "planner",
    "ProviderFactory": "providers",
    "IngestPipeline": "ingest",
    "Gatherer": "gatherer",
    "Orchestrator": "orchestrator",
    "TelemetryStore": "telemetry",
    "ChunkingStrategy": "chunking",
    "BQHybridRetrievalEngine": "bq_hybrid_retrieval",
    "HybridConfig": "hybrid_retrieval",
    "SmartPlanner": "smart_planner",
    "ConversationMemory": "memory",
    "LocalFirstRegistry": "local_first",
    "BQConfig": "binary_quantization",
    "MilvusConfig": "binary_vector_store",
    "RetrievalModeV2": "bq_retrieval",
    "BQRetrievalConfig": "bq_retrieval",
}
__all__ = list(_HOME)


def __getattr__(name: str) -> Any:
    if name not in _HOME:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{_HOME[name]}", __name__), name)

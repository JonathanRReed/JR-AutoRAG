"""Cache management API routes."""

from fastapi import APIRouter, Depends, Request
from starlette.concurrency import run_in_threadpool

from ..core.artifact_builder import get_artifact_builder
from ..core.audit import AuditAction
from ..core.cache import get_cache_manager
from ..core.ingest import _INDEX_LOCK
from ..core.persistence import get_disk_embedding_cache, get_disk_query_cache
from ..services import ServiceContainer, get_container
from . import audit_trail

router = APIRouter(prefix="/api/cache", tags=["cache"])


def _clear_engine(container: ServiceContainer, include_disk: bool) -> None:
    with container.retrieval_engine.hurry():
        container.retrieval_engine.clear_cache(include_disk=include_disk)


@router.delete("/clear", status_code=200)
async def clear_cache(
    request: Request,
    include_disk: bool = True,
    container: ServiceContainer = Depends(get_container),
):
    """Clear all cached indexes and query results.

    Args:
        include_disk: If True, also delete persisted index files and disk query cache.

    Returns:
        Status and confirmation message.
    """
    cache_manager = get_cache_manager()

    cache_manager.embeddings.clear()
    cache_manager.queries.invalidate_all()

    try:
        # Reset artifact builder state (G4)
        get_artifact_builder().reset()
    finally:
        if include_disk:
            get_disk_query_cache().clear()
            get_disk_embedding_cache().clear()
        # Clear retrieval engine cache (both in-memory and optionally disk),
        # also when a saved graph file could not be removed.
        await run_in_threadpool(_clear_engine, container, include_disk)

    audit_trail.record(request, AuditAction.SYSTEM, {
        "action": "cache_clear",
        "include_disk": include_disk,
    })

    return {
        "status": "cleared",
        "message": "All caches invalidated",
        "disk_cleared": include_disk,
    }


@router.get("/status")
async def cache_status(container: ServiceContainer = Depends(get_container)):
    """Get current cache statistics.

    Returns:
        Cache statistics including embedding cache, query cache, and index status.
    """
    cache_manager = get_cache_manager()

    index_valid = bool(container.retrieval_engine._chunks)
    chunk_count = len(container.retrieval_engine._chunks) if index_valid else 0

    return {
        "embeddings": cache_manager.embeddings.stats(),
        "queries": cache_manager.queries.stats(),
        "index": {
            "valid": index_valid,
            "chunk_count": chunk_count,
            "corpus_version": container.retrieval_engine.get_corpus_version(),
        },
    }


@router.get("/older-index")
def older_index(container: ServiceContainer = Depends(get_container)):
    """Say whether an older version made the index, and about how many seconds a rebuild takes on this computer."""
    engine = container.retrieval_engine
    older = engine.indexed_by_older_version()
    return {"older": older, "rebuild_seconds": engine.rebuild_seconds() if older else None}


@router.post("/rebuild", status_code=200)
async def rebuild_index(
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    """Force a full index rebuild.

    This will clear existing index and rebuild from all documents.

    Returns:
        Status and new index statistics.
    """

    def _do_rebuild() -> tuple[int, str]:
        with container.retrieval_engine.hurry(), _INDEX_LOCK:
            container.retrieval_engine.clear_cache(include_disk=True)
            container.retrieval_engine.build()
            orchestrator = getattr(container, "orchestrator", None)
            sync_derived = getattr(orchestrator, "sync_derived_from_retriever", None)
            if callable(sync_derived):
                sync_derived()
            get_cache_manager().queries.clear()
            get_disk_query_cache().clear()
            return (
                len(container.retrieval_engine._chunks),
                container.retrieval_engine.get_corpus_version(),
            )

    chunk_count, corpus_version = await run_in_threadpool(_do_rebuild)
    audit_trail.record(request, AuditAction.SYSTEM, {
        "action": "index_rebuild",
        "chunk_count": chunk_count,
        "corpus_version": corpus_version,
    })

    return {
        "status": "rebuilt",
        "chunk_count": chunk_count,
        "corpus_version": corpus_version,
    }

"""Replacements can finish indexing after the caller gets the stored document's id."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from anyio.to_thread import current_default_thread_limiter
from fastapi import FastAPI
from uploads_ready import wait_until_ready

from app.core import ingest
from app.core.folder_watcher import FolderWatcher, FolderWatcherConfig
from app.core.hybrid_retrieval import HybridRetrievalEngine
from app.routers import documents, monitoring
from app.services import ServiceContainer, get_container


@pytest.fixture()
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(HybridRetrievalEngine, "_init_models", lambda self: None)
    world = ServiceContainer(base_path=tmp_path / "data")
    assert world.retrieval_engine.wait_for_models(10)
    yield world
    world.close()
    world.document_store.close()


def replace(world, doc, word):
    return world.ingest.ingest_file(doc.title, f"The quay has a {word}.".encode(), on_duplicate="replace")


async def check_text(world, doc, word):
    wait_until_ready(world, doc.id)
    expected = f"The quay has a {word}."
    assert world.document_store.get(doc.id).text == expected
    hits = await world.retrieval_engine.query(word, top_k=1)
    assert [(hit.source_document_id, hit.chunk_text) for hit in hits] == [(doc.id, expected)]


@pytest.mark.asyncio
async def test_list_documents_during_replacements_and_a_rebuild(library, tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(documents.router)
    app.include_router(monitoring.router)
    app.dependency_overrides[get_container] = lambda: library
    folder = tmp_path / "watched"
    folder.mkdir()
    watcher = FolderWatcher(library, FolderWatcherConfig(watch_dirs=(folder,)))
    monkeypatch.setattr(monitoring, "get_or_create_folder_watcher", lambda _: watcher)
    for name in ("East", "West", "South", "North"):
        (folder / f"{name}.txt").write_text(f"The {name} quay is closed.")
    assert (await watcher.scan_once(force=True))["ingested"] == 4
    changes = list(zip(library.document_store.list(), ("crane", "market", "tram", "bridge"), strict=True))
    for doc, word in changes:
        (folder / doc.title).write_text(f"The quay has a {word}.")

    started, resume = threading.Event(), threading.Event()

    def pause(stage, *_):
        if stage == "loading_documents":
            started.set()
            assert resume.wait(10)

    # Both the replacement calls and the real list route use the same two request threads.
    pool = current_default_thread_limiter()
    previous = pool.total_tokens
    scan = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        build = worker.submit(library.retrieval_engine.build, on_progress=pause)
        try:
            assert started.wait(5)
            pool.total_tokens = 2
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                scan = asyncio.create_task(client.post("/monitoring/watchers/scan?force=true"))
                async with asyncio.timeout(3):
                    while sum(doc.metadata["processing_status"] == "processing" for doc in library.document_store.list()) < 2:
                        await asyncio.sleep(0.005)
                response = await asyncio.wait_for(client.get("/documents"), 1)
                assert response.status_code == 200
                assert sum(row["metadata"]["processing_status"] == "processing" for row in response.json()) >= 2
                result = await asyncio.wait_for(scan, 4)
                assert result.status_code == 200 and result.json()["updated"] == 4, result.text
                assert all(doc.metadata["processing_status"] == "processing" for doc in library.document_store.list())
        finally:
            resume.set()
            pool.total_tokens = previous
            build.result(5)
            if scan is not None:
                await asyncio.gather(scan, return_exceptions=True)
    for doc, word in changes:
        await check_text(library, doc, word)


@pytest.mark.asyncio
@pytest.mark.parametrize("next_step", ["replace", "delete", "restart"])
async def test_a_stored_replacement_while_indexing_waits(library, next_step, tmp_path):
    store = library.document_store
    doc = store.add(title="East.txt", text="The quay is closed.")
    library.retrieval_engine.build()
    with ThreadPoolExecutor(max_workers=1) as worker, ingest._INDEX_LOCK:
        result = worker.submit(replace, library, doc, "crane").result(1)
        assert result.document_id == doc.id
        assert store.get(doc.id).metadata["processing_status"] == "processing"
        if next_step == "replace":
            assert worker.submit(replace, library, doc, "bridge").result(1).document_id == doc.id
        elif next_step == "delete":
            store.delete(doc.id)
            library.retrieval_engine.build(vectors=False)
            library.ingest.remove_document_artifacts(doc.id)
        else:
            library.close()
            store.close()

    ingest._INDEX_EXECUTOR.submit(int).result(10)
    if next_step == "replace":
        await check_text(library, doc, "bridge")
    elif next_step == "delete":
        assert store.get(doc.id) is None
        assert doc.id not in library.ingest.unread()
        assert all(key != doc.id for key, _ in library.retrieval_engine.get_chunk_records())
    else:
        again = ServiceContainer(base_path=tmp_path / "data")
        try:
            await check_text(again, doc, "crane")
        finally:
            again.close()
            again.document_store.close()


@pytest.mark.asyncio
async def test_a_worker_waiting_for_the_writer_leaves_the_restart_to_finish(library, tmp_path, monkeypatch):
    store, engine = library.document_store, library.retrieval_engine
    doc = store.add(title="East.txt", text="The quay is closed.")
    engine.build()
    waiting = threading.Event()
    current = library.ingest._current

    def started(doc):
        result = current(doc)
        waiting.set()
        return result

    monkeypatch.setattr(library.ingest, "_current", started)
    with ThreadPoolExecutor(max_workers=1) as worker, engine._index_write_lock:
        with ingest._INDEX_LOCK:
            assert worker.submit(replace, library, doc, "crane").result(1).document_id == doc.id
        assert waiting.wait(5)
        library.close()
        store.close()
        again = ServiceContainer(base_path=tmp_path / "data")
        await check_text(again, doc, "crane")
    try:
        ingest._INDEX_EXECUTOR.submit(int).result(5)
        assert again.document_store.get(doc.id).metadata["processing_status"] == "ready"
    finally:
        again.close()
        again.document_store.close()

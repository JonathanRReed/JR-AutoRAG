"""A scan that takes longer than its request is read all the same, and the person is told."""

from __future__ import annotations

import asyncio
import threading

import httpx
import pytest
import pytest_asyncio
import uvicorn

from app.core import ingest, security_middleware
from app.core.folder_watcher import set_folder_watcher
from app.core.ocr import PDF_TIMEOUT_SECONDS
from app.main import app
from tests.api.test_document_delete_artifacts import env  # noqa: F401
from tests.core.test_pdf_pages import pdf

SCAN = pdf(("typed", "The annual report of the harbour office."), ("scan", "The fee is ten euros."))


@pytest.fixture()
def slow_ocr(monkeypatch):
    """OCR that takes until ``release`` is set."""
    release, reads = threading.Event(), []

    def read(self, content, pages):
        reads.append(len(pages))
        assert release.wait(20)
        pages[1].text, pages[1].state, pages[1].engine = "The fee is ten euros.", "ocr", "tesseract"
        return pages

    monkeypatch.setattr(ingest.OCRRouter, "read", read)
    yield release, reads
    release.set()


@pytest.fixture()
def short_wait(monkeypatch):
    for route in ("/documents/upload", "/monitoring/watchers/scan"):
        monkeypatch.setitem(security_middleware.ROUTE_TIMEOUTS, route, 1)


@pytest_asyncio.fixture()
async def client(env):  # noqa: F811
    """A real server, because only there does an answer that comes too late leave the work behind it running."""
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error", lifespan="off"))
    serving = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
        yield client
    server.should_exit = True
    await serving
    set_folder_watcher(None)


def upload(client: httpx.AsyncClient, **fields: str):
    return client.post("/documents/upload", data={"title": "Fees", **fields}, files={"file": ("fees.pdf", SCAN, "application/pdf")})


async def stored(client: httpx.AsyncClient, count: int = 1) -> list[dict]:
    for _ in range(200):
        documents = (await client.get("/documents")).json()
        if len(documents) >= count:
            return documents
        await asyncio.sleep(0.05)
    raise AssertionError("the document never came")


def test_an_upload_may_take_longer_than_one_pdf():
    assert security_middleware.ROUTE_TIMEOUTS["/documents/upload"] >= PDF_TIMEOUT_SECONDS + 300


@pytest.mark.asyncio
async def test_an_upload_that_runs_out_of_time_says_that_the_reading_goes_on(client, slow_ocr, short_wait):
    release, reads = slow_ocr
    late = await upload(client)
    assert late.status_code == 504
    assert "may yet appear in the Library" in late.text
    release.set()
    document, = await stored(client)
    assert "ten euros" in document["text"]
    assert reads == [2]


@pytest.mark.asyncio
async def test_a_folder_scan_that_waits_too_long_says_that_it_goes_on(client, slow_ocr, short_wait, tmp_path):
    release, reads = slow_ocr
    folder = tmp_path / "scans"
    folder.mkdir()
    (folder / "fees.pdf").write_bytes(SCAN)
    assert (await client.post("/monitoring/watchers/dirs", json={"path": str(folder)})).status_code == 200
    late = await client.post("/monitoring/watchers/scan?force=true")
    assert late.status_code == 504
    assert "still running" in late.text
    release.set()
    await stored(client)
    # And it does go on: the next scan finds the file as it was.
    assert (await client.post("/monitoring/watchers/scan?force=true")).json()["ingested"] == 0
    assert reads == [2]

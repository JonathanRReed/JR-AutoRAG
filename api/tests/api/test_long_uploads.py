"""A scan that takes longer than anyone waits is still read, once, and the person can tell."""

from __future__ import annotations

import asyncio
import contextvars
import gc
import threading
import time
import weakref
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
import uvicorn

from app.core import ingest, security_middleware, uploads as uploads_module
from app.core.folder_watcher import set_folder_watcher
from app.core.ocr import PDF_TIMEOUT_SECONDS
from app.core.uploads import TooManyUploadsError, Uploads
from app.main import app
from app.routers import documents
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
async def client(env, monkeypatch):  # noqa: F811
    """A real server, because only there does an answer that comes too late leave the work behind it running."""
    monkeypatch.setattr(documents, "uploads", Uploads())  # Not the files that an earlier test is still reading.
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
    for _ in range(600):
        documents = (await client.get("/documents")).json()
        if len(documents) >= count:
            return documents
        await asyncio.sleep(0.05)
    raise AssertionError("the document never came")


def test_an_upload_may_take_longer_than_one_pdf():
    assert security_middleware.ROUTE_TIMEOUTS["/documents/upload"] >= PDF_TIMEOUT_SECONDS + 300


@pytest.mark.asyncio
async def test_an_upload_in_the_background_answers_at_once(client, slow_ocr):
    release, reads = slow_ocr
    answer = await upload(client, background="true")
    assert (answer.status_code, answer.json()["status"]) == (202, "reading")
    where = f"/documents/reading/{answer.json()['upload_id']}"
    assert (await client.get(where)).json()["status"] == "reading"
    assert (await client.get("/documents")).json() == []

    # Sending it again does not read it twice.
    again = await upload(client, background="true")
    assert again.status_code == 409
    assert "still being read" in again.json()["detail"]

    release.set()
    document, = await stored(client)
    for _ in range(200):  # The document is there a moment before its upload counts as finished.
        if (status := (await client.get(where)).json())["status"] != "reading":
            break
        await asyncio.sleep(0.05)
    assert (status["status"], status["document_id"]) == ("stored", document["id"])
    assert "ten euros" in document["text"]
    assert reads == [2]


@pytest.mark.asyncio
async def test_a_file_that_cannot_be_stored_says_why(client, slow_ocr):
    slow_ocr[0].set()
    first = await upload(client)
    assert (first.status_code, first.json()["title"]) == (200, "Fees")
    where = f"/documents/reading/{(await upload(client, background='true')).json()['upload_id']}"
    for _ in range(200):
        if (status := (await client.get(where)).json())["status"] != "reading":
            break
        await asyncio.sleep(0.05)
    assert (status["status"], status["document_id"]) == ("failed", None)
    assert "already exists" in status["error"]
    assert (await client.get("/documents/reading/unknown")).status_code == 404


@pytest.mark.asyncio
async def test_a_request_that_waits_too_long_says_that_the_reading_goes_on(client, slow_ocr, short_wait):
    release, reads = slow_ocr
    late = await upload(client)
    assert late.status_code == 504
    assert "may yet appear in the Library" in late.text
    assert (await upload(client)).status_code == 409
    release.set()
    assert len(await stored(client)) == 1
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


async def outcome(client: httpx.AsyncClient, answer: httpx.Response) -> dict:
    for _ in range(200):
        status = (await client.get(f"/documents/reading/{answer.json()['upload_id']}")).json()
        if status["status"] != "reading":
            return status
        await asyncio.sleep(0.05)
    raise AssertionError("the reading never ended")


@pytest.mark.asyncio
async def test_a_stored_document_is_not_called_failed_when_the_audit_log_is_full(client, slow_ocr, monkeypatch):
    slow_ocr[0].set()

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device", "/private/place")

    monkeypatch.setattr(documents, "_record_ingest", full)
    assert (await outcome(client, await upload(client, background="true")))["status"] == "stored"
    direct = await client.post("/documents/upload", data={"title": "More"}, files={"file": ("a.txt", b"More text.", "text/plain")})
    assert direct.status_code == 500
    assert "/private/place" not in direct.text


def result() -> ingest.IngestResult:
    return ingest.IngestResult("doc", "Fees", 1)


def test_only_who_sent_a_file_can_ask_about_it(monkeypatch):
    mine = Uploads()
    monkeypatch.setattr(documents, "uploads", mine)
    sent, done = mine.start("Fees", "ann", lambda begin: result())
    done.result(5)
    asks = lambda user: SimpleNamespace(state=SimpleNamespace(user_id=user))  # noqa: E731
    assert documents.upload_status(sent.id, asks("ann")).status == "stored"
    with pytest.raises(documents.HTTPException):
        documents.upload_status(sent.id, asks("bob"))


def test_closing_the_app_waits_for_what_is_being_stored_and_gives_up_the_rest():
    uploads, storing, reading, go = Uploads(), threading.Event(), threading.Event(), threading.Event()
    stored = []

    def store(begin):
        begin()
        storing.set()
        assert go.wait(5)
        stored.append("first")
        return result()

    def still_read(begin):
        reading.set()
        assert go.wait(5)
        begin()
        stored.append("second")
        return result()

    uploads.start("first", None, store)
    second, _ = uploads.start("second", None, still_read)
    assert storing.wait(5) and reading.wait(5)
    closing = threading.Thread(target=uploads.stop_and_wait)
    closing.start()
    closing.join(0.2)
    assert closing.is_alive()
    go.set()
    closing.join(5)
    assert not closing.is_alive()
    assert second.done.wait(5)
    assert (stored, second.result) == (["first"], None)
    assert "upload it again" in second.error
    # The next run knows which one never arrived, until its owner has seen it or sends it again.
    started = Uploads()
    started.resume()
    left, = started.of(None)
    assert (left.title, left.cut_off, started.of("ann")) == ("second", True, [])
    started.start("second", None, lambda begin: result())[1].result(5)
    assert started.of(None) == []
    last = Uploads()
    last.resume()
    assert last.of(None) == []


@pytest.mark.asyncio
async def test_the_owner_is_told_when_the_app_was_killed_while_it_read_a_file(client, slow_ocr, monkeypatch):
    sent = (await upload(client, background="true")).json()
    assert [file["status"] for file in (await client.get("/documents/reading")).json()] == ["reading"]
    started = Uploads()  # The next run. The first one had no time to say anything.
    started.resume()
    monkeypatch.setattr(documents, "uploads", started)
    told, = (await client.get("/documents/reading")).json()
    assert (told["upload_id"], told["title"], told["status"]) == (sent["upload_id"], "Fees", "failed")
    assert "upload it again" in told["error"]
    # A page that was waiting for it hears the same.
    assert (await client.get(f"/documents/reading/{sent['upload_id']}")).json() == told
    assert (await client.delete(f"/documents/reading/{sent['upload_id']}")).status_code == 204
    assert (await client.get("/documents/reading")).json() == []


@pytest.mark.asyncio
async def test_the_access_rule_is_there_before_the_text_can_be_found(client, slow_ocr, monkeypatch):
    """Between storing a text and its rule, others could find it."""
    seen = []
    store = documents.get_acl_enforcer(default_public=True).store
    documents_kept = app.dependency_overrides[documents.get_container]().document_store
    real = documents_kept._write_doc

    def write(doc, *args, **kwargs):
        seen.append((doc.id, store.get(doc.id) is not None))
        return real(doc, *args, **kwargs)

    monkeypatch.setattr(documents_kept, "_write_doc", write)
    slow_ocr[0].set()
    assert (await upload(client)).status_code == 200
    document, = await stored(client)
    assert seen[0] == (document["id"], True)


def test_a_file_that_failed_does_not_stay_in_memory():
    class Content(bytes):
        pass

    def start(uploads: Uploads):
        content = Content(b"x")

        def read(begin):
            here = content  # noqa: F841
            try:
                raise ValueError("inner")
            except ValueError as exc:
                raise RuntimeError("This file is damaged.") from exc

        upload, _ = uploads.start("Fees", None, read)
        return upload, weakref.ref(read)

    uploads = Uploads()
    gc.disable()
    try:
        upload, held = start(uploads)
        assert upload.done.wait(5)
        for _ in range(100):
            if held() is None:
                break
            time.sleep(0.02)
        assert held() is None
    finally:
        gc.enable()
    assert uploads.get(upload.id).error == "This file is damaged."


def test_waiting_uploads_have_a_limit_and_a_thread_that_cannot_start_leaves_nothing_behind(monkeypatch):
    uploads, go = Uploads(), threading.Event()

    def wait(begin):
        go.wait(5)
        return result()

    monkeypatch.setattr("app.core.uploads.IN_BACKGROUND", 3)
    for number in range(3):
        uploads.start(f"file {number}", None, wait, background=True)
    with pytest.raises(TooManyUploadsError):
        uploads.start("one more", None, wait, background=True)
    uploads.start("somebody waits for this one", None, wait)
    go.set()

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("can't start new thread")))
        with pytest.raises(RuntimeError):
            uploads.start("Fees", None, wait)
    assert uploads.start("Fees", None, wait)[1].result(5)


def test_stop_and_wait_gives_up_after_its_time_limit():
    uploads, storing, release = Uploads(), threading.Event(), threading.Event()

    def stalled(begin):
        begin()
        storing.set()
        release.wait(5)
        return result()

    uploads.start("Stalled", None, stalled, background=True)
    assert storing.wait(5)
    closing = threading.Thread(target=uploads.stop_and_wait, kwargs={"timeout": 0.1})
    closing.start()
    closing.join(1.0)
    try:
        assert not closing.is_alive()
    finally:
        release.set()
        closing.join(5)


def test_an_upload_waiting_for_its_turn_does_not_start_reading_after_stop(monkeypatch):
    uploads = Uploads()
    monkeypatch.setattr("app.core.uploads.AT_ONCE", 1)
    uploads._turns = threading.Semaphore(1)
    storing, release, second_read = threading.Event(), threading.Event(), threading.Event()

    def first(begin):
        begin()
        storing.set()
        assert release.wait(5)
        return result()

    def second(begin):
        second_read.set()
        begin()
        return result()

    uploads.start("first", None, first, background=True)
    assert storing.wait(5)
    waiting, _ = uploads.start("second", None, second, background=True)
    closing = threading.Thread(target=uploads.stop_and_wait, kwargs={"timeout": 5.0})
    closing.start()
    for _ in range(100):
        if uploads._stopping:
            break
        time.sleep(0.01)
    assert uploads._stopping
    release.set()
    closing.join(5)
    assert waiting.done.wait(5)
    assert not second_read.is_set()
    assert waiting.cut_off and waiting.result is None


@pytest.mark.asyncio
async def test_a_waiting_upload_cut_off_by_shutdown_answers_503(client, slow_ocr):
    release, _ = slow_ocr
    active = documents.uploads
    in_flight = asyncio.create_task(upload(client, title="InFlight"))
    for _ in range(200):
        if any(item.title == "InFlight" for item in active.of(None)):
            break
        await asyncio.sleep(0.01)
    assert any(item.title == "InFlight" for item in active.of(None))
    active.stop_and_wait(timeout=1.0)
    release.set()
    cut_off = await in_flight
    assert cut_off.status_code == 503
    assert "upload it again" in cut_off.json()["detail"]
    after_stop = await upload(client, title="AfterStop")
    assert after_stop.status_code == 503


def test_failure_before_thread_start_leaves_no_slot_or_title_behind(monkeypatch):
    uploads = Uploads()
    with monkeypatch.context() as patch:
        patch.setattr(contextvars, "copy_context", lambda: (_ for _ in ()).throw(RuntimeError("ctx boom")))
        with pytest.raises(RuntimeError, match="ctx boom"):
            uploads.start("Leaked", None, lambda begin: result(), background=True)
    assert uploads.of(None) == []
    assert uploads.start("Leaked", None, lambda begin: result(), background=True)[1].result(5) == result()


@pytest.mark.asyncio
async def test_starting_an_upload_does_not_block_the_event_loop(client, monkeypatch):
    real_write = uploads_module._atomic_write_text
    writing, release = threading.Event(), threading.Event()

    def slow_write(path, text):
        if not writing.is_set():
            writing.set()
            assert release.wait(5)
        return real_write(path, text)

    monkeypatch.setattr(uploads_module, "_atomic_write_text", slow_write)
    sent = asyncio.create_task(
        client.post("/documents/upload", data={"title": "SlowDisk", "background": "true"}, files={"file": ("a.txt", b"Hello.", "text/plain")})
    )
    try:
        assert await asyncio.to_thread(writing.wait, 5)
        health = await asyncio.wait_for(client.get("/healthz"), timeout=1.0)
        assert health.status_code == 200
    finally:
        release.set()
    assert (await sent).status_code == 202


@pytest.mark.asyncio
async def test_titles_that_match_in_the_document_store_are_not_read_side_by_side(client, slow_ocr):
    release, reads = slow_ocr
    first = await upload(client, title="Fees", background="true")
    assert first.status_code == 202
    for duplicate in ("fees", " Fees "):
        again = await upload(client, title=duplicate, background="true")
        assert again.status_code == 409
    release.set()
    await stored(client)
    assert reads == [2]


@pytest.mark.asyncio
async def test_adding_text_or_reuploading_with_different_case_clears_a_cut_off_note(client, slow_ocr, monkeypatch):
    release, _ = slow_ocr
    old_uploads = documents.uploads
    assert (await upload(client, title="Fees", background="true")).status_code == 202
    assert (await upload(client, title="Budget", background="true")).status_code == 202
    old_uploads.stop_and_wait(timeout=1.0)
    release.set()
    for item in old_uploads.of(None):
        assert item.done.wait(5)
    started = Uploads()
    started.resume()
    monkeypatch.setattr(documents, "uploads", started)
    assert {item["title"] for item in (await client.get("/documents/reading")).json()} == {"Fees", "Budget"}

    added = await client.post("/documents/text", json={"title": " fees ", "text": "The fee is ten euros.", "sync": True})
    assert added.status_code == 200
    assert [item["title"] for item in (await client.get("/documents/reading")).json()] == ["Budget"]

    restarted = Uploads()
    restarted.resume()
    assert [item.title for item in restarted.of(None)] == ["Budget"]

    reupload = await upload(client, title="budget", background="true")
    assert reupload.status_code == 202
    await outcome(client, reupload)
    assert (await client.get("/documents/reading")).json() == []

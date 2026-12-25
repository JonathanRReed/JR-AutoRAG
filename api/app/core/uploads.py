"""Files that are being read. Reading goes on when nobody waits for the answer any more."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field

from .ingest import IngestResult

logger = logging.getLogger("autorag.uploads")

AT_ONCE = 8  # The rest wait their turn. A short file should not have to wait for one or two long scans.
IN_BACKGROUND = 32  # Each keeps its bytes in memory, and nobody notices when too many pile up.
KEPT_SECONDS = 60 * 60.0  # How long the outcome can be asked for.


class StillBeingReadError(RuntimeError):
    def __init__(self, title: str) -> None:
        super().__init__(
            f'"{title}" is still being read from an earlier upload. A long scan can take many minutes. '
            "It will appear in the Library when it is done."
        )


class TooManyUploadsError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("Too many files are waiting to be read. Upload this one again when some of them are done.")


class NotRecordedError(RuntimeError):
    """The document is stored, but writing it down in the audit log failed."""


@dataclass
class Upload:
    title: str
    user_id: str | None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    result: IngestResult | None = None
    error: str | None = None
    storing: bool = False
    done_at: float | None = None
    done: threading.Event = field(default_factory=threading.Event)


class Uploads:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._turns = threading.Semaphore(AT_ONCE)
        self._uploads: dict[str, Upload] = {}
        self._stopping = False

    def start(
        self,
        title: str,
        user_id: str | None,
        read: Callable[[Callable[[], None]], IngestResult],
        record: Callable[[IngestResult], None] = lambda result: None,
        *,
        background: bool = False,
    ) -> tuple[Upload, Future[IngestResult]]:
        """Read a file in its own thread. ``read`` gets a function to call right before it stores the document."""
        upload = Upload(title, user_id)
        with self._lock:
            now = time.monotonic()
            self._uploads = {
                key: old for key, old in self._uploads.items() if old.done_at is None or now - old.done_at < KEPT_SECONDS
            }
            unfinished = [old for old in self._uploads.values() if old.done_at is None]
            if any(old.title == title for old in unfinished):
                raise StillBeingReadError(title)
            if background and len(unfinished) >= IN_BACKGROUND:
                raise TooManyUploadsError
            self._uploads[upload.id] = upload

        def begin_storing() -> None:
            with self._lock:
                if self._stopping:
                    raise RuntimeError("The app was closed before this file was read. Upload it again.")
                upload.storing = True

        def run(outcome: Future[IngestResult], read: Callable, record: Callable) -> None:
            try:
                with self._turns:
                    upload.result = read(begin_storing)
                try:
                    record(upload.result)
                except Exception as exc:
                    logger.exception("Could not record the upload of document %s", upload.result.document_id)
                    raise NotRecordedError from exc
            except BaseException as exc:
                if upload.result is None:
                    upload.error = str(exc) or type(exc).__name__
                self._finish(upload)
                outcome.set_exception(exc)
            else:
                self._finish(upload)
                outcome.set_result(upload.result)
            finally:
                del outcome, read, record  # They hold the file, and an error holds on to this frame.

        outcome: Future[IngestResult] = Future()
        # A daemon, so that a long scan does not keep the app from closing.
        thread = threading.Thread(
            target=contextvars.copy_context().run, args=(run, outcome, read, record), name="autorag-upload", daemon=True
        )
        try:
            thread.start()
        except BaseException:
            self._finish(upload)
            raise
        return upload, outcome

    def _finish(self, upload: Upload) -> None:
        upload.done_at = time.monotonic()
        upload.done.set()

    def get(self, upload_id: str) -> Upload | None:
        with self._lock:
            return self._uploads.get(upload_id)

    def resume(self) -> None:
        self._stopping = False

    def stop_and_wait(self) -> None:
        """Let documents that are being stored get there. What is still being read is given up, with nothing stored."""
        with self._lock:
            self._stopping = True
            storing = [upload for upload in self._uploads.values() if upload.storing]
        for upload in storing:
            upload.done.wait()


async def finished(outcome: Future[IngestResult]) -> IngestResult:
    """Wait for the outcome. Giving up on the wait does not stop the reading."""
    return await asyncio.shield(asyncio.wrap_future(outcome))


uploads = Uploads()

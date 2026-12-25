"""Files that are being read. Reading goes on when nobody waits for the answer any more."""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field

from .documents import normalize_title
from .ingest import IngestResult
from .paths import data_path
from .persistence import _atomic_write_text

logger = logging.getLogger("autorag.uploads")

AT_ONCE = 8  # The rest wait their turn. A short file should not have to wait for one or two long scans.
# Cap on all unfinished uploads (being read or waiting, background or waiting request) before new background uploads get 503.
IN_BACKGROUND = 32
KEPT_SECONDS = 60 * 60.0  # How long the outcome can be asked for.
UNFINISHED = "unfinished_uploads.json"  # The names of files being read, so that a restart can say which ones never arrived.
CUT_OFF = "The app stopped while it was reading this file. If it is not in the Library, upload it again."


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


class CutOffError(RuntimeError):
    """The app stopped while this upload was waiting or being read."""

    def __init__(self) -> None:
        super().__init__(CUT_OFF)


@dataclass
class Upload:
    title: str
    user_id: str | None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    result: IngestResult | None = None
    error: str | None = None
    storing: bool = False
    cut_off: bool = False  # by the end of the app. Kept until its owner has seen it.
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
        normalized = normalize_title(title)
        with self._lock:
            if self._stopping:
                raise CutOffError()
            now = time.monotonic()
            self._uploads = {
                key: old for key, old in self._uploads.items() if old.done_at is None or old.cut_off or now - old.done_at < KEPT_SECONDS
            }
            unfinished = [old for old in self._uploads.values() if old.done_at is None]
            if normalized and any(normalize_title(old.title) == normalized for old in unfinished):
                raise StillBeingReadError(title)
            if background and len(unfinished) >= IN_BACKGROUND:
                raise TooManyUploadsError
            # Sent again, so nobody has to be told about the first try any more.
            removed = self._clear_cut_off_locked(title, user_id)
            self._uploads[upload.id] = upload
            self._write_down()

        def begin_storing() -> None:
            with self._lock:
                if self._stopping:
                    raise CutOffError()
                upload.storing = True

        def run(outcome: Future[IngestResult], read: Callable, record: Callable) -> None:
            try:
                with self._turns:
                    with self._lock:
                        if self._stopping:
                            raise CutOffError()
                    upload.result = read(begin_storing)
                try:
                    record(upload.result)
                except Exception as exc:
                    logger.exception("Could not record the upload of document %s", upload.result.document_id)
                    raise NotRecordedError from exc
            except BaseException as exc:
                with self._lock:
                    if upload.result is None:
                        upload.cut_off = self._stopping and not upload.storing
                        upload.error = CUT_OFF if upload.cut_off else str(exc) or type(exc).__name__
                    upload.done_at = time.monotonic()
                    self._write_down()
                upload.done.set()
                outcome.set_exception(exc)
            else:
                self._finish(upload)
                outcome.set_result(upload.result)
            finally:
                del outcome, read, record  # They hold the file, and an error holds on to this frame.

        try:
            outcome: Future[IngestResult] = Future()
            # A daemon, so that a long scan does not keep the app from closing.
            thread = threading.Thread(
                target=contextvars.copy_context().run, args=(run, outcome, read, record), name="autorag-upload", daemon=True
            )
            thread.start()
        except BaseException:
            with self._lock:
                self._uploads.pop(upload.id, None)
                for old in removed:
                    self._uploads.setdefault(old.id, old)
                upload.done_at = time.monotonic()
                self._write_down()
            upload.done.set()
            raise
        return upload, outcome

    def _finish(self, upload: Upload) -> None:
        with self._lock:
            upload.done_at = time.monotonic()
            self._write_down()
        upload.done.set()

    def _write_down(self) -> None:
        left = [
            {"id": upload.id, "title": upload.title, "user_id": upload.user_id}
            for upload in self._uploads.values() if upload.done_at is None or upload.cut_off
        ]
        try:
            _atomic_write_text(data_path(UNFINISHED), json.dumps(left))
        except OSError:
            logger.warning("Could not note which files are being read", exc_info=True)

    def get(self, upload_id: str) -> Upload | None:
        with self._lock:
            return self._uploads.get(upload_id)

    def of(self, user_id: str | None) -> list[Upload]:
        """The files of this person that are being read, and those that a restart cut off."""
        with self._lock:
            return [
                upload for upload in self._uploads.values()
                if upload.user_id == user_id and (upload.done_at is None or upload.cut_off)
            ]

    def _clear_cut_off_locked(self, title: str, user_id: str | None) -> list[Upload]:
        normalized = normalize_title(title)
        if not normalized:
            return []
        removed = [
            old for old in self._uploads.values()
            if old.cut_off and old.user_id == user_id and normalize_title(old.title) == normalized
        ]
        for old in removed:
            del self._uploads[old.id]
        return removed

    def clear_cut_off(self, title: str, user_id: str | None) -> None:
        """The document arrived another way, so its owner does not need to be told it was cut off."""
        with self._lock:
            if self._clear_cut_off_locked(title, user_id):
                self._write_down()

    def forget(self, upload: Upload) -> None:
        with self._lock:
            if upload.cut_off and self._uploads.pop(upload.id, None):
                self._write_down()

    def resume(self) -> None:
        """Start with what the last run did not finish."""
        with self._lock:
            self._stopping = False
            try:
                left = json.loads(data_path(UNFINISHED).read_text(encoding="utf-8"))
                cut_off = [
                    Upload(str(old["title"]), old["user_id"], str(old["id"]), error=CUT_OFF, cut_off=True, done_at=time.monotonic())
                    for old in left
                ]
            except FileNotFoundError:
                return
            except (OSError, ValueError, TypeError, KeyError):
                logger.warning("Could not read which files were left unfinished", exc_info=True)
                return
            for upload in cut_off:
                upload.done.set()
                self._uploads.setdefault(upload.id, upload)

    def stop_and_wait(self, timeout: float = 30.0) -> None:
        """Let documents that are being stored get there, up to ``timeout`` seconds.

        What is still being read or waiting its turn is given up, with nothing stored.
        """
        with self._lock:
            self._stopping = True
            storing = [upload for upload in self._uploads.values() if upload.storing]
        deadline = time.monotonic() + timeout
        for upload in storing:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            upload.done.wait(timeout=remaining)


async def finished(outcome: Future[IngestResult]) -> IngestResult:
    """Wait for the outcome. Giving up on the wait does not stop the reading."""
    return await asyncio.shield(asyncio.wrap_future(outcome))


uploads = Uploads()

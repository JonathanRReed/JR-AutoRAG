"""Files that are being read. Reading goes on when nobody waits for the answer any more."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field

from .ingest import IngestResult

AT_ONCE = 8  # The rest wait their turn. A short file should not have to wait for one or two long scans.
KEPT_SECONDS = 60 * 60.0  # How long the outcome can be asked for.


class StillBeingReadError(RuntimeError):
    def __init__(self, title: str) -> None:
        super().__init__(
            f'"{title}" is still being read from an earlier upload. A long scan can take many minutes. '
            "It will appear in the Library when it is done."
        )


@dataclass
class Upload:
    title: str
    user_id: str | None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    outcome: Future[IngestResult] = field(default_factory=Future)
    done_at: float | None = None


class Uploads:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._turns = threading.Semaphore(AT_ONCE)
        self._uploads: dict[str, Upload] = {}

    def start(self, title: str, user_id: str | None, read: Callable[[], IngestResult]) -> Upload:
        upload = Upload(title, user_id)
        with self._lock:
            now = time.monotonic()
            self._uploads = {
                key: old for key, old in self._uploads.items() if old.done_at is None or now - old.done_at < KEPT_SECONDS
            }
            if any(old.title == title and old.done_at is None for old in self._uploads.values()):
                raise StillBeingReadError(title)
            self._uploads[upload.id] = upload

        def run() -> None:
            try:
                with self._turns:
                    result = read()
            except BaseException as exc:
                upload.done_at = time.monotonic()
                upload.outcome.set_exception(exc)
            else:
                upload.done_at = time.monotonic()
                upload.outcome.set_result(result)

        # A daemon, so that a long scan does not keep the app from closing. Nothing is stored before the end.
        context = contextvars.copy_context()
        threading.Thread(target=context.run, args=(run,), name="autorag-upload", daemon=True).start()
        return upload

    def get(self, upload_id: str) -> Upload | None:
        with self._lock:
            return self._uploads.get(upload_id)


async def finished(upload: Upload) -> IngestResult:
    """Wait for the outcome. Giving up on the wait does not stop the reading."""
    return await asyncio.shield(asyncio.wrap_future(upload.outcome))


uploads = Uploads()

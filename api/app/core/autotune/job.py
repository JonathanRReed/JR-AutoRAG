"""A long step the user can watch, stop and pick up again later."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from ..model_inputs import MaskingChanged
from ..providers import close_shared_client

logger = logging.getLogger(__name__)


class ExamError(RuntimeError):
    """Something the user can act on. The message is written for them."""


class JobStopped(BaseException):
    """The user cancelled the job or its time ran out.

    Not an ``Exception``: the search engine turns a failed embedding into an
    index without vectors, and a stop must not look like that.
    """


@dataclass
class Job:
    kind: str
    seconds: float
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: float = field(default_factory=time.time)
    stage: str = "Starting"
    done: int = 0
    total: int = 0
    status: str = "running"
    message: str = ""
    finished_at: float | None = None
    model_calls: int = 0
    model_seconds: float = 0.0
    run_id: str | None = None
    _cancelled: threading.Event = field(default_factory=threading.Event)
    _stop: Callable[[], None] | None = None
    _reason: str = ""

    def __post_init__(self) -> None:
        self._deadline = time.monotonic() + self.seconds

    def remaining(self) -> float:
        return max(0.0, self._deadline - time.monotonic())

    def check(self) -> None:
        if self._cancelled.is_set():
            raise JobStopped("Stopped by you. What was finished is kept.")
        if not self.remaining():
            raise JobStopped("The time limit was reached. What was finished is kept, so run it again to continue.")

    def step(self, stage: str, done: int = 0, total: int = 0) -> None:
        """Say where the job is. Also the place where a stop takes effect."""
        self.stage, self.done, self.total = stage, done, total
        self.check()

    def cancel(self, reason: str = "") -> None:
        self._reason = reason or self._reason
        self._cancelled.set()
        if self._stop is not None:
            self._stop()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    @property
    def running(self) -> bool:
        return self.finished_at is None


def start(job: Job, work: Callable[[Job], Awaitable[str]], finished: Callable[[], None] | None = None) -> threading.Thread:
    """Run ``work`` on its own thread and event loop, so searches and index builds never block the API."""

    async def main() -> None:
        loop = asyncio.get_running_loop()
        task = asyncio.ensure_future(work(job))
        # Cancelling the task ends a model call that is already under way.
        job._stop = lambda: loop.call_soon_threadsafe(task.cancel)
        if job.cancelled:
            task.cancel()
        try:
            job.message = await task
            job.status = "finished"
        except (JobStopped, asyncio.CancelledError, MaskingChanged) as stop:
            job.status = "cancelled" if job.cancelled or isinstance(stop, MaskingChanged) else "out_of_time"
            job.message = job._reason or str(stop) or "Stopped by you. What was finished is kept."
        except Exception as exc:
            job.status = "failed"
            # Library errors can quote document text. Only errors written for the user pass through.
            job.message = str(exc) if isinstance(exc, ExamError) else f"Something went wrong ({type(exc).__name__})."
            raise
        finally:
            job._stop = None
            await close_shared_client()

    def run() -> None:
        try:
            asyncio.run(main())
        except ExamError:
            pass  # Already told to the user in job.message.
        except Exception:
            logger.exception("Exam job failed: %s", job.kind)
        finally:
            try:
                if finished is not None:
                    finished()
            finally:
                job.finished_at = time.time()

    thread = threading.Thread(target=run, name=f"exam-{job.kind}", daemon=True)
    thread.start()
    return thread

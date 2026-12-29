"""One local background call across worker threads and event loops. Questions never wait here."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from functools import wraps

from ..schemas.config import is_client_owned_provider_url

_lock = threading.Lock()
_busy = False
_questions = 0
_evaluation = ContextVar("evaluation", default=False)


def local(provider) -> bool:
    from .providers import LMStudioProvider, OllamaCloudProvider, OllamaProvider

    if isinstance(provider, OllamaCloudProvider):
        return False
    return isinstance(provider, (OllamaProvider, LMStudioProvider)) or is_client_owned_provider_url(
        str(getattr(provider, "base_url", ""))
    )


def question(method):
    @wraps(method)
    async def run(*args, **kwargs):
        global _questions
        if _evaluation.get():
            return await method(*args, **kwargs)
        with _lock:
            _questions += 1
        try:
            return await method(*args, **kwargs)
        finally:
            with _lock:
                _questions -= 1

    return run


async def evaluation(answer):
    """Evaluation questions yield between calls, even within one answer."""
    token = _evaluation.set(True)
    try:
        return await answer
    finally:
        _evaluation.reset(token)


def evaluation_call(method):
    @wraps(method)
    async def run(provider, *args, **kwargs):
        async with background(_evaluation.get() and local(provider)):
            return await method(provider, *args, **kwargs)

    return run


def _take():
    global _busy
    with _lock:
        if _questions or _busy:
            return False
        _busy = True
        return True


def _release():
    global _busy
    with _lock:
        _busy = False


@asynccontextmanager
async def background(enabled=True, *, check=None):
    if enabled:
        while not _take():
            if check:
                check()
            await asyncio.sleep(0.05)
    try:
        if check:
            check()
        yield
    finally:
        if enabled:
            _release()


@contextmanager
def background_sync(enabled, *, deadline=None):
    if enabled:
        while not _take():
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError
            time.sleep(0.05)
    try:
        if enabled and deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError
        yield
    finally:
        if enabled:
            _release()

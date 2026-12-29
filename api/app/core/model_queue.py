"""Local background calls share a turn across threads and event loops."""

from __future__ import annotations

import asyncio
import re
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from functools import wraps

import httpx

from ..schemas.config import is_client_owned_provider_url

_lock = threading.Lock()
_busy = False
_questions = 0
_waiting_questions = 0
_waiters: dict[object, float] = {}
_yielded = False
MAX_WAIT = 600
_evaluation = ContextVar("evaluation", default=False)


def local(provider, model=None) -> bool:
    from .providers import OllamaCloudProvider

    if isinstance(provider, OllamaCloudProvider):
        return False
    name = model or getattr(provider, "default_model", "") or ""
    return not re.search(r"[:-]cloud(?![a-z0-9])", str(name), re.I) and is_client_owned_provider_url(
        str(getattr(provider, "base_url", ""))
    )


def question(method):
    @wraps(method)
    async def run(*args, **kwargs):
        global _questions, _waiting_questions, _yielded
        if _evaluation.get():
            return await method(*args, **kwargs)
        with _lock:
            _waiting_questions += 1
        admitted = False
        try:
            while True:
                with _lock:
                    # Drain overlapping answers before granting an overdue turn.
                    if _yielded or not _waiters or time.monotonic() - next(iter(_waiters.values())) < MAX_WAIT:
                        _waiting_questions -= 1
                        _questions += 1
                        admitted = True
                        _yielded = False
                        break
                await asyncio.sleep(0.025)
            return await method(*args, **kwargs)
        finally:
            with _lock:
                if admitted:
                    _questions -= 1
                else:
                    _waiting_questions -= 1

    return run


async def evaluation(answer):
    """Evaluation questions yield between calls without changing generation settings."""
    token = _evaluation.set(True)
    try:
        return await answer
    finally:
        _evaluation.reset(token)


def evaluation_call(method):
    @wraps(method)
    async def run(provider, path, payload):
        async with background(_evaluation.get() and local(provider, payload.get("model"))):
            return await method(provider, path, payload)

    return run


@contextmanager
def _turn(enabled):
    global _busy
    ticket = object()
    with _lock:
        if enabled:
            _waiters[ticket] = time.monotonic()

    def take():
        global _busy, _yielded
        if not enabled:
            return True
        with _lock:
            if _busy or _questions or next(iter(_waiters)) is not ticket:
                return False
            if _waiting_questions and (_yielded or time.monotonic() - _waiters[ticket] < MAX_WAIT):
                return False
            del _waiters[ticket]
            _busy = True
            _yielded = True
            return True

    try:
        yield take
    finally:
        if enabled:
            with _lock:
                if ticket in _waiters:
                    del _waiters[ticket]
                else:
                    _busy = False


@asynccontextmanager
async def background(enabled=True, *, check=None):
    with _turn(enabled) as take:
        while not take():
            if check:
                check()
            await asyncio.sleep(0.05)
        if check:
            check()
        yield


@contextmanager
def background_sync(enabled, *, deadline=None):
    with _turn(enabled) as take:
        while not take():
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError
            time.sleep(0.05)
        if enabled and deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError
        yield


def unsupported_thinking(response):
    return response.status_code == 400 and "does not support thinking" in response.text.lower()


async def background_chat(provider, messages, limit=None, should_continue=None, *, check=None, **kwargs):
    """Recheck after waiting and before a compatibility retry. Hosted calls keep their options."""
    from .providers import LLMProvider, OllamaProvider, ProviderError

    model = kwargs.get("model") or getattr(provider, "default_model", None)
    if not local(provider, model):
        return await provider.chat(messages=messages, **kwargs)

    if isinstance(provider, OllamaProvider):
        if limit:
            kwargs["num_predict"] = limit
        if model not in getattr(provider, "_unsupported_think", set()):
            kwargs["think"] = False
    elif limit and isinstance(provider, LLMProvider):
        kwargs["max_tokens"] = limit

    def current():
        if check:
            check()
        if should_continue and not should_continue():
            raise _Stopped

    while True:
        try:
            async with background(check=current):
                return await provider.chat(messages=messages, **kwargs)
        except _Stopped:
            return None
        except ProviderError as exc:
            cause = exc.__cause__
            if ("think" not in kwargs or not isinstance(cause, httpx.HTTPStatusError)
                    or not unsupported_thinking(cause.response)):
                raise
            provider._unsupported_think = getattr(provider, "_unsupported_think", set()) | {model}
            del kwargs["think"]


class _Stopped(Exception):
    pass

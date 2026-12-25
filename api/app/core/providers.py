"""Provider abstractions for Ollama, LM Studio, and cloud endpoints."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import os
import re
import threading
import weakref
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

from ..schemas.config import (
    DeploymentProfile,
    LocalProviderInfo,
    ProviderConfig,
    ProviderKind,
    is_client_owned_provider_url,
    is_local_provider_url,
    is_public_provider_url,
)
from .secrets_vault import get_secrets_vault

DEFAULT_PROVIDER_TIMEOUT = 300.0
DEFAULT_STREAM_TIMEOUT = 300.0
DEFAULT_CLOUD_TIMEOUT = 120.0

_shared_clients_by_loop: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, httpx.AsyncClient
] = weakref.WeakKeyDictionary()
# Track (weakref_to_loop, client) so finished/GC'd loops' clients can still be
# cleanly closed without ever touching another active loop's pooled client.
_tracked_loop_clients: list[
    tuple[weakref.ReferenceType[asyncio.AbstractEventLoop], httpx.AsyncClient]
] = []
_fallback_async_client: httpx.AsyncClient | None = None
_shared_client_lock = threading.Lock()
_client_overrides: contextvars.ContextVar[
    tuple[httpx.Timeout | None, dict[str, str] | None] | None
] = contextvars.ContextVar("_provider_client_overrides", default=None)


def _create_pooled_client() -> httpx.AsyncClient:
    return _PooledAsyncClient(
        timeout=httpx.Timeout(
            connect=30.0,
            read=DEFAULT_PROVIDER_TIMEOUT,
            write=60.0,
            pool=5.0,
        ),
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=30.0,
        ),
    )


class _PooledAsyncClient(httpx.AsyncClient):
    """Shared pooled AsyncClient honoring per-task timeout/header overrides from get_client()."""

    def build_request(
        self,
        method: str,
        url: httpx.URL | str,
        *,
        headers: Any = None,
        timeout: Any = httpx.USE_CLIENT_DEFAULT,
        **kwargs: Any,
    ) -> httpx.Request:
        overrides = _client_overrides.get()
        if overrides is not None:
            ctx_timeout, ctx_headers = overrides
            if ctx_headers:
                merged = httpx.Headers(ctx_headers)
                if headers is not None:
                    merged.update(headers)
                headers = merged
            if ctx_timeout is not None and isinstance(timeout, type(httpx.USE_CLIENT_DEFAULT)):
                timeout = ctx_timeout
        return super().build_request(method, url, headers=headers, timeout=timeout, **kwargs)


def _schedule_client_close(
    client: httpx.AsyncClient,
    old_loop: asyncio.AbstractEventLoop | None,
    current_loop: asyncio.AbstractEventLoop | None,
) -> None:
    """Close a superseded pooled AsyncClient safely without leaking sockets or raising."""

    async def _safe_close() -> None:
        try:
            await client.aclose()
        except Exception:
            pass

    try:
        if old_loop is not None and not old_loop.is_closed() and old_loop.is_running():
            if old_loop is current_loop:
                old_loop.create_task(_safe_close())
            else:
                asyncio.run_coroutine_threadsafe(_safe_close(), old_loop)
            return
        if current_loop is not None and not current_loop.is_closed() and current_loop.is_running():
            current_loop.create_task(_safe_close())
    except Exception:
        pass


def _extract_stream_error(data: Any) -> str | None:
    """Extract a human-readable error message from a mid-stream JSON error frame."""
    if not isinstance(data, dict):
        return None
    err = data.get("error")
    if not err:
        return None
    if isinstance(err, dict):
        return str(err.get("message") or err.get("error") or err.get("code") or err)
    return str(err)


def _message_text(message: Any, error: str) -> str:
    """Text of a chat reply. Null content is a blank reply; some servers send a list of text parts."""
    if not isinstance(message, dict) or "content" not in message:
        raise ProviderError(error)
    content = message["content"]
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    raise ProviderError(error)


def _extract_ollama_chat_content(data: Any) -> str:
    """Extract reply content from Ollama /api/chat JSON, raising on missing fields."""
    if not isinstance(data, dict):
        raise ProviderError("Ollama returned an invalid reply.")
    if err_msg := _extract_stream_error(data):
        raise ProviderError(f"Ollama error: {err_msg}")
    return _message_text(data.get("message"), "Ollama returned no reply message.")


def _extract_ollama_generate_text(data: Any) -> str:
    """Extract reply text from Ollama /api/generate JSON, raising on missing fields."""
    if not isinstance(data, dict):
        raise ProviderError("Ollama returned an invalid reply.")
    if err_msg := _extract_stream_error(data):
        raise ProviderError(f"Ollama error: {err_msg}")
    if not isinstance(data.get("response"), str):
        raise ProviderError("Ollama returned no reply text.")
    return data["response"]


def _extract_openai_chat_content(data: Any, provider_name: str = "Provider") -> str:
    """Extract reply content from OpenAI-style chat JSON, raising on missing choices."""
    if not isinstance(data, dict):
        raise ProviderError(f"{provider_name} returned an invalid reply.")
    if err_msg := _extract_stream_error(data):
        raise ProviderError(f"{provider_name} error: {err_msg}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderError(f"{provider_name} returned no choices.")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    return _message_text(message, f"{provider_name} returned no reply message.")


def _extract_openai_completion_text(data: Any, provider_name: str = "Provider") -> str:
    """Extract reply text from OpenAI-style completion JSON, raising on missing choices."""
    if not isinstance(data, dict):
        raise ProviderError(f"{provider_name} returned an invalid reply.")
    if err_msg := _extract_stream_error(data):
        raise ProviderError(f"{provider_name} error: {err_msg}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderError(f"{provider_name} returned no choices.")
    first = choices[0]
    if not isinstance(first, dict) or not isinstance(first.get("text"), str):
        raise ProviderError(f"{provider_name} returned no completion text.")
    return first["text"]

_TRUSTED_CLOUD_SECRET_KEYS = {
    "https://api.openai.com": "OPENAI_API_KEY",
    "https://openrouter.ai": "OPENROUTER_API_KEY",
    "https://ollama.com": "OLLAMA_API_KEY",
    "https://api.anthropic.com": "ANTHROPIC_API_KEY",
    "https://generativelanguage.googleapis.com": "GOOGLE_API_KEY",
}


def _build_timeout(timeout: float | httpx.Timeout | None) -> httpx.Timeout | None:
    if timeout is None:
        return None
    if isinstance(timeout, httpx.Timeout):
        return timeout
    return httpx.Timeout(
        connect=30.0,
        read=float(timeout),
        write=60.0,
        pool=5.0,
    )


def get_shared_client() -> httpx.AsyncClient:
    """Get or create a per-event-loop pooled httpx AsyncClient.

    Each running event loop gets its own pooled client stored in a
    WeakKeyDictionary so background ``asyncio.run(...)`` calls on worker
    threads never close another loop's active streaming client. Clients whose
    owning loop has closed or been garbage-collected are swept and closed.
    """
    global _fallback_async_client
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    stale_clients: list[httpx.AsyncClient] = []

    with _shared_client_lock:
        alive_tracked: list[
            tuple[weakref.ReferenceType[asyncio.AbstractEventLoop], httpx.AsyncClient]
        ] = []
        for loop_ref, tracked_client in _tracked_loop_clients:
            loop_obj = loop_ref()
            if loop_obj is None or loop_obj.is_closed():
                if not tracked_client.is_closed:
                    stale_clients.append(tracked_client)
                if loop_obj is not None:
                    _shared_clients_by_loop.pop(loop_obj, None)
            elif not tracked_client.is_closed:
                alive_tracked.append((loop_ref, tracked_client))
        _tracked_loop_clients[:] = alive_tracked

        if current_loop is None:
            if _fallback_async_client is None or _fallback_async_client.is_closed:
                _fallback_async_client = _create_pooled_client()
            client = _fallback_async_client
        else:
            client = _shared_clients_by_loop.get(current_loop)
            if client is None or client.is_closed:
                client = _create_pooled_client()
                _shared_clients_by_loop[current_loop] = client
                _tracked_loop_clients.append((weakref.ref(current_loop), client))

    for stale in stale_clients:
        _schedule_client_close(stale, None, current_loop)
    return client


async def close_shared_client() -> None:
    """Close the current loop's pooled httpx client and any closed-loop leftovers."""
    global _fallback_async_client
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    to_close: list[httpx.AsyncClient] = []
    with _shared_client_lock:
        if current_loop is not None:
            current_client = _shared_clients_by_loop.pop(current_loop, None)
            if current_client is not None and not current_client.is_closed:
                to_close.append(current_client)

        alive_tracked: list[
            tuple[weakref.ReferenceType[asyncio.AbstractEventLoop], httpx.AsyncClient]
        ] = []
        for loop_ref, tracked_client in _tracked_loop_clients:
            loop_obj = loop_ref()
            if tracked_client in to_close:
                continue
            if loop_obj is None or loop_obj.is_closed():
                if not tracked_client.is_closed:
                    to_close.append(tracked_client)
                if loop_obj is not None:
                    _shared_clients_by_loop.pop(loop_obj, None)
            elif not tracked_client.is_closed:
                alive_tracked.append((loop_ref, tracked_client))
        _tracked_loop_clients[:] = alive_tracked

        if _fallback_async_client is not None:
            if not _fallback_async_client.is_closed:
                to_close.append(_fallback_async_client)
            _fallback_async_client = None

    for client in to_close:
        if not client.is_closed:
            try:
                await client.aclose()
            except RuntimeError:
                # Transport belonged to an already-closed event loop; drop cleanly.
                pass


@asynccontextmanager
async def get_client(timeout: float | httpx.Timeout | None = None, headers: dict[str, str] | None = None):
    """Yield the shared pooled httpx.AsyncClient with optional per-task timeout/header defaults.

    When ``timeout`` or ``headers`` are passed, they apply to requests made
    within this context block via ContextVar isolation while preserving
    connection pooling on the shared client. Explicit per-request kwargs still
    take precedence.
    """
    client = get_shared_client()
    if timeout is None and headers is None:
        yield client
        return
    resolved_timeout = _build_timeout(timeout) if timeout is not None else None
    resolved_headers = dict(headers) if headers else None
    token = _client_overrides.set((resolved_timeout, resolved_headers))
    try:
        yield client
    finally:
        _client_overrides.reset(token)


def _get_timeout(env_key: str, default: float) -> float:
    raw = os.environ.get(env_key)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _normalized_origin(base_url: str) -> str:
    parsed = urlparse((base_url or "").strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not scheme or not host:
        return ""
    port = parsed.port
    if port is None or (scheme == "https" and port == 443) or (scheme == "http" and port == 80):
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def _infer_secret_key_name(name: str, base_url: str) -> str:
    origin = _normalized_origin(base_url)
    trusted_key = _TRUSTED_CLOUD_SECRET_KEYS.get(origin)
    if trusted_key:
        return trusted_key

    sanitized = "".join(ch if ch.isalnum() else "_" for ch in (name or "PROVIDER").upper())
    origin_digest = hashlib.sha256(origin.encode()).hexdigest()[:16].upper()
    return f"PROVIDER_{sanitized}_{origin_digest}_API_KEY"


def _is_trusted_cloud_provider_url(base_url: str) -> bool:
    return _normalized_origin(base_url) in _TRUSTED_CLOUD_SECRET_KEYS


DAMAGED_KEY = (
    "The saved key holds a line break or a sign that no key has, so it can't be sent. "
    "Copy the key again and save it in Settings."
)


def key_is_whole(key: str) -> bool:
    """False for a key with a line break or a sign no key has. "not needed" is fine: local servers take any words."""
    return all(" " <= sign <= "~" for sign in key)


def bearer(key: str) -> str:
    """The Authorization value. A damaged key is stopped here: the error of the request would repeat it."""
    if not key_is_whole(key.strip()):
        raise ProviderError(DAMAGED_KEY)
    return f"Bearer {key.strip()}"


def resolve_provider_api_key(
    name: str,
    base_url: str,
    api_key: str | None = None,
    fallback: str | None = None,
) -> str | None:
    if api_key:
        trimmed = api_key.strip()
        if trimmed:
            return trimmed
    if fallback:
        trimmed = fallback.strip()
        if trimmed:
            return trimmed
    vault = get_secrets_vault()
    return (vault.get(_infer_secret_key_name(name, base_url)) or "").strip() or None


class ProviderError(RuntimeError):
    """Raised when a provider request fails."""


class LLMProvider:
    """Minimal interface for chat/complete operations."""

    def __init__(self, base_url: str, default_model: str | None = None) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.default_model = default_model
        self._finish_reason_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            f"provider_finish_reason_{id(self)}", default=None
        )

    @property
    def last_finish_reason(self) -> str | None:
        return self._finish_reason_var.get()

    def _set_finish_reason(self, reason: Any) -> None:
        self._finish_reason_var.set(str(reason).strip().lower() if reason else None)

    async def chat(self, messages: Iterable[dict[str, Any]], **kwargs: Any) -> str:
        raise NotImplementedError

    async def complete(self, prompt: str, **kwargs: Any) -> str:
        raise NotImplementedError

    async def chat_stream(self, messages: Iterable[dict[str, Any]], **kwargs: Any) -> AsyncIterator[str]:
        raise NotImplementedError

    def require_key(self) -> None:
        """Raise when every request would be refused for want of a key."""

    # Optional: surface token-level stats for uncertainty monitoring.
    # Subclasses can override; default returns empty stats.
    def get_token_stats(self, text: str) -> dict[str, float | None]:  # pragma: no cover - optional hook
        return {"avg_logprob": None, "entropy": None, "logit_margin": None}


class _HTTPProvider(LLMProvider):
    """Shared utilities for HTTP based providers."""

    endpoint: str = ""

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            timeout = _build_timeout(_get_timeout("JR_PROVIDER_TIMEOUT", DEFAULT_PROVIDER_TIMEOUT))
            async with get_client() as client:
                response = await client.post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f"Provider error {exc.response.status_code}: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Provider request failed ({type(exc).__name__}): {exc}") from exc
        except ValueError as exc:
            raise ProviderError("Provider returned invalid JSON.") from exc

    async def _iter_openai_sse_stream(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        error_prefix: str = "Provider",
    ) -> AsyncIterator[str]:
        """Stream OpenAI-compatible Server-Sent Events (SSE) chat completions."""
        url = f"{self.base_url}{path}"
        self._set_finish_reason(None)
        saw_done = False
        saw_choice = False
        finish_reason: str | None = None
        try:
            timeout = _build_timeout(_get_timeout("JR_PROVIDER_STREAM_TIMEOUT", DEFAULT_STREAM_TIMEOUT))
            async with get_client() as client, client.stream(
                "POST", url, json=payload, headers=headers, timeout=timeout
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    stripped = line.strip()
                    if not stripped.startswith("data:"):
                        if stripped.startswith("{"):
                            try:
                                bare_data = json.loads(stripped)
                            except json.JSONDecodeError:
                                continue
                            err_msg = _extract_stream_error(bare_data)
                            if err_msg:
                                raise ProviderError(f"{error_prefix} stream error: {err_msg}")
                        continue
                    data_str = stripped[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        if data_str == "[DONE]":
                            saw_done = True
                            break
                        continue
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    err_msg = _extract_stream_error(data)
                    if err_msg:
                        raise ProviderError(f"{error_prefix} stream error: {err_msg}")
                    choices = data.get("choices")
                    if isinstance(choices, list) and choices:
                        first = choices[0]
                        if not isinstance(first, dict):
                            raise ProviderError(f"{error_prefix} returned an invalid choice.")
                        saw_choice = True
                        if first.get("finish_reason"):  # Some servers send "" while they are still writing.
                            finish_reason = str(first["finish_reason"])
                        delta = first.get("delta")
                        if delta is not None:
                            if not isinstance(delta, dict):
                                raise ProviderError(f"{error_prefix} returned an invalid delta.")
                            content = delta.get("content")
                            if isinstance(content, str) and content:
                                yield content
                            elif isinstance(content, list):
                                joined = "".join(
                                    part["text"]
                                    for part in content
                                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                                )
                                if joined:
                                    yield joined
            # Some servers close the stream after the finish reason and never send [DONE].
            if not saw_done and finish_reason is None:
                raise ProviderError(f"{error_prefix} stream ended before the answer was complete.")
            if not saw_choice:
                raise ProviderError(f"{error_prefix} stream returned no choices.")
            self._set_finish_reason(finish_reason)
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f"{error_prefix} error {exc.response.status_code}: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"{error_prefix} request failed ({type(exc).__name__}): {exc}") from exc


def _ollama_generation_controls(kwargs: dict[str, Any]) -> dict[str, Any]:
    # Pass only documented Ollama generation controls, never arbitrary kwargs.
    controls = {}
    options = {key: kwargs[key] for key in (
        "temperature", "top_p", "top_k", "num_ctx", "num_predict", "seed", "repeat_penalty"
    ) if kwargs.get(key) is not None}
    if options:
        controls["options"] = options
    for key in ("format", "think", "keep_alive"):
        if key in kwargs and kwargs[key] is not None:
            controls[key] = kwargs[key]
    return controls


def _select_local_chat_model(models: list[str]) -> str | None:
    # Discovery frequently returns embedders first. They cannot generate text.
    candidates = [model for model in models if not re.search(
        r"embed|rerank|(?:^|/)(?:bge-|all-minilm|gte-|e5-)", model, re.I)]
    for preferred in ("qwen3.5:4b", "qwen3.5:9b", "gemma4:e4b", "gemma4:e2b"):
        if preferred in candidates:
            return preferred
    return candidates[0] if candidates else None


CONTEXT_STEP = 4096


class OllamaProvider(_HTTPProvider):
    """Provider for local Ollama instances."""

    # Tokens the model may read and write in one request. Ollama cuts off the
    # start of a longer prompt without an error, so it is told the size. None
    # leaves it to the server.
    context_window: int | None = None

    def __init__(self, base_url: str, default_model: str | None = None, api_key: str | None = None) -> None:
        super().__init__(base_url, default_model)
        self.api_key = api_key

    def _get_headers(self) -> dict[str, str] | None:
        if self.api_key:
            return {
                "Authorization": bearer(self.api_key),
                "X-API-Key": self.api_key,
                "X-Ollama-Key": self.api_key,
            }
        return None

    def _controls(self, kwargs: dict[str, Any], text: Iterable[Any]) -> dict[str, Any]:
        """Generation controls, with a window that holds the prompt and room for the answer.

        Sends the chosen window whenever the prompt and answer fit in it; only
        steps up when they do not, because Ollama cuts off a longer prompt silently.
        """
        if self.context_window and kwargs.get("num_ctx") is None:
            # Bytes, not letters: one Chinese letter is about a token, three English ones are.
            needed = sum(len(str(part).encode()) for part in text) // 3 + 1024
            if needed <= self.context_window:
                num_ctx = self.context_window
            else:
                steps = -(-needed // CONTEXT_STEP)
                num_ctx = steps * CONTEXT_STEP
            kwargs = {**kwargs, "num_ctx": num_ctx}
        return _ollama_generation_controls(kwargs)

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = self._get_headers()
        try:
            timeout = _build_timeout(_get_timeout("JR_PROVIDER_TIMEOUT", DEFAULT_PROVIDER_TIMEOUT))
            async with get_client() as client:
                response = await client.post(url, json=payload, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f"Ollama error {exc.response.status_code}: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama request failed ({type(exc).__name__}): {exc}") from exc
        except ValueError as exc:
            raise ProviderError("Ollama returned invalid JSON.") from exc

    async def chat(self, messages: Iterable[dict[str, Any]], **kwargs: Any) -> str:
        self._set_finish_reason(None)
        model = kwargs.get("model") or self.default_model or "qwen3.5:4b"
        messages = list(messages)
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            **self._controls(kwargs, (message.get("content") or "" for message in messages)),
        }
        data = await self._post("/api/chat", payload)
        content = _extract_ollama_chat_content(data)
        self._set_finish_reason(data.get("done_reason"))
        return content

    async def chat_stream(self, messages: Iterable[dict[str, Any]], **kwargs: Any):
        self._set_finish_reason(None)
        model = kwargs.get("model") or self.default_model or "qwen3.5:4b"
        messages = list(messages)
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            **self._controls(kwargs, (message.get("content") or "" for message in messages)),
        }
        url = f"{self.base_url}/api/chat"
        headers = self._get_headers()
        saw_done = saw_message = False
        done_reason: Any = None
        try:
            timeout = _build_timeout(_get_timeout("JR_PROVIDER_STREAM_TIMEOUT", DEFAULT_STREAM_TIMEOUT))
            async with get_client() as client, client.stream(
                "POST", url, json=payload, headers=headers, timeout=timeout
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(data, dict):
                        raise ProviderError("Ollama returned an invalid reply.")
                    err_msg = _extract_stream_error(data)
                    if err_msg:
                        raise ProviderError(f"Ollama stream error: {err_msg}")
                    if data.get("done") is True:
                        saw_done = True
                        done_reason = data.get("done_reason")
                        if "message" in data or not saw_message:
                            content = _message_text(data.get("message"), "Ollama returned no reply message.")
                            if content:
                                yield content
                        break
                    if "message" in data:
                        saw_message = True
                        content = _message_text(data.get("message"), "Ollama returned no reply message.")
                        if content:
                            yield content
            if not saw_done:
                raise ProviderError("Ollama stream ended before completion.")
            self._set_finish_reason(done_reason)
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f"Provider error {exc.response.status_code}: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Provider request failed ({type(exc).__name__}): {exc}") from exc

    async def complete(self, prompt: str, **kwargs: Any) -> str:
        self._set_finish_reason(None)
        model = kwargs.get("model") or self.default_model or "qwen3.5:4b"
        payload = {"model": model, "prompt": prompt, "stream": False,
                   **self._controls(kwargs, [prompt])}
        data = await self._post("/api/generate", payload)
        text = _extract_ollama_generate_text(data)
        self._set_finish_reason(data.get("done_reason"))
        return text


class OllamaCloudProvider(OllamaProvider):
    """Provider for Ollama Cloud service (https://ollama.com).

    Ollama Cloud provides access to models without requiring local GPU.
    Uses the same API as local Ollama but requires authentication.

    Environment variables:
    - OLLAMA_API_KEY: API key from https://ollama.com/settings/keys

    Features:
    - Free tier available with hourly/weekly limits
    - No data retention
    - Access to large models that may not fit on local GPUs
    """

    OLLAMA_CLOUD_URL = "https://ollama.com"

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        resolved_url = base_url or self.OLLAMA_CLOUD_URL
        resolved_key = resolve_provider_api_key("ollama cloud", resolved_url, api_key)
        super().__init__(resolved_url, default_model or "llama3", resolved_key)

    def _get_headers(self) -> dict[str, str] | None:
        # Checked per request, not when built: removing the key, or a start without it, must leave the app running.
        self.require_key()
        return super()._get_headers()

    def require_key(self) -> None:
        if not self.api_key:
            raise ProviderError("Ollama Cloud requires an API key. Set OLLAMA_API_KEY or provide api_key parameter.")

    async def list_models(self) -> list[str]:
        """Fetch available cloud models from Ollama."""
        headers = self._get_headers()
        try:
            async with get_client() as client:
                response = await client.get(f"{self.base_url}/api/tags", headers=headers, timeout=15.0)
            response.raise_for_status()
            data = response.json()
            return [model.get("name", "") for model in data.get("models", []) if model.get("name")]
        except httpx.HTTPError as exc:
            raise ProviderError(f"Failed to list Ollama Cloud models: {exc}") from exc


class LMStudioProvider(_HTTPProvider):
    async def chat(self, messages: Iterable[dict[str, Any]], **kwargs: Any) -> str:
        self._set_finish_reason(None)
        model = kwargs.get("model") or self.default_model or "gpt-3.5-turbo"
        payload: dict[str, Any] = {"model": model, "messages": list(messages)}
        if kwargs.get("temperature") is not None:
            payload["temperature"] = kwargs["temperature"]
        if kwargs.get("max_tokens") is not None:
            payload["max_tokens"] = kwargs["max_tokens"]
        data = await self._post("/v1/chat/completions", payload)
        content = _extract_openai_chat_content(data, "LM Studio")
        self._set_finish_reason(data["choices"][0].get("finish_reason"))
        return content

    async def chat_stream(self, messages: Iterable[dict[str, Any]], **kwargs: Any) -> AsyncIterator[str]:
        model = kwargs.get("model") or self.default_model or "gpt-3.5-turbo"
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": True,
        }
        if kwargs.get("temperature") is not None:
            payload["temperature"] = kwargs["temperature"]
        if kwargs.get("max_tokens") is not None:
            payload["max_tokens"] = kwargs["max_tokens"]
        async for chunk in self._iter_openai_sse_stream(
            "/v1/chat/completions",
            payload,
            error_prefix="LM Studio",
        ):
            yield chunk

    async def complete(self, prompt: str, **kwargs: Any) -> str:
        self._set_finish_reason(None)
        model = kwargs.get("model") or self.default_model or "gpt-3.5-turbo-instruct"
        payload = {"model": model, "prompt": prompt}
        data = await self._post("/v1/completions", payload)
        text = _extract_openai_completion_text(data, "LM Studio")
        self._set_finish_reason(data["choices"][0].get("finish_reason"))
        return text


class CloudProvider(_HTTPProvider):
    def __init__(self, base_url: str, default_model: str | None = None, api_key: str | None = None) -> None:
        super().__init__(base_url, default_model)
        self.api_key = api_key

    def _get_headers(self) -> dict[str, str] | None:
        return {"Authorization": bearer(self.api_key)} if self.api_key else None

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = self._get_headers()
        try:
            timeout = _build_timeout(_get_timeout("JR_PROVIDER_TIMEOUT", DEFAULT_CLOUD_TIMEOUT))
            async with get_client() as client:
                response = await client.post(url, json=payload, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f"Cloud provider error {exc.response.status_code}: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Cloud provider request failed ({type(exc).__name__}): {exc}") from exc
        except ValueError as exc:
            raise ProviderError("Cloud provider returned invalid JSON.") from exc

    async def chat(self, messages: Iterable[dict[str, Any]], **kwargs: Any) -> str:
        self._set_finish_reason(None)
        model = kwargs.get("model") or self.default_model or "gpt-4o-mini"
        payload: dict[str, Any] = {"model": model, "messages": list(messages)}
        if kwargs.get("temperature") is not None:
            payload["temperature"] = kwargs["temperature"]
        if kwargs.get("max_tokens") is not None:
            payload["max_tokens"] = kwargs["max_tokens"]
        data = await self._post("/v1/chat/completions", payload)
        content = _extract_openai_chat_content(data, "Cloud provider")
        self._set_finish_reason(data["choices"][0].get("finish_reason"))
        return content

    async def chat_stream(self, messages: Iterable[dict[str, Any]], **kwargs: Any) -> AsyncIterator[str]:
        model = kwargs.get("model") or self.default_model or "gpt-4o-mini"
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": True,
        }
        if kwargs.get("temperature") is not None:
            payload["temperature"] = kwargs["temperature"]
        if kwargs.get("max_tokens") is not None:
            payload["max_tokens"] = kwargs["max_tokens"]
        async for chunk in self._iter_openai_sse_stream(
            "/v1/chat/completions",
            payload,
            headers=self._get_headers(),
            error_prefix="Cloud provider",
        ):
            yield chunk

    async def complete(self, prompt: str, **kwargs: Any) -> str:
        self._set_finish_reason(None)
        model = kwargs.get("model") or self.default_model or "gpt-4o-mini"
        payload = {"model": model, "prompt": prompt}
        data = await self._post("/v1/completions", payload)
        text = _extract_openai_completion_text(data, "Cloud provider")
        self._set_finish_reason(data["choices"][0].get("finish_reason"))
        return text


class OpenRouterProvider(_HTTPProvider):
    """Provider for OpenRouter - unified API for 300+ cloud models.

    OpenRouter provides access to models from OpenAI, Anthropic, Google, Meta,
    Mistral, and many others through a single API endpoint.

    Environment variables:
    - OPENROUTER_API_KEY: API key for authentication
    """

    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        resolved_url = base_url or self.OPENROUTER_BASE_URL
        super().__init__(resolved_url, default_model or "openai/gpt-4o-mini")
        self.api_key = resolve_provider_api_key("openrouter", resolved_url, api_key)

    def _get_headers(self) -> dict[str, str]:
        headers = {}
        if self.api_key:
            headers["Authorization"] = bearer(self.api_key)
        return headers

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = self._get_headers()
        try:
            timeout = _build_timeout(_get_timeout("JR_PROVIDER_TIMEOUT", DEFAULT_CLOUD_TIMEOUT))
            async with get_client() as client:
                response = await client.post(url, json=payload, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f"OpenRouter error {exc.response.status_code}: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"OpenRouter request failed ({type(exc).__name__}): {exc}") from exc
        except ValueError as exc:
            raise ProviderError("OpenRouter returned invalid JSON.") from exc

    async def chat(self, messages: Iterable[dict[str, Any]], **kwargs: Any) -> str:
        self._set_finish_reason(None)
        model = kwargs.get("model") or self.default_model
        payload = {
            "model": model,
            "messages": list(messages),
        }
        if kwargs.get("temperature") is not None:
            payload["temperature"] = kwargs["temperature"]
        if kwargs.get("max_tokens") is not None:
            payload["max_tokens"] = kwargs["max_tokens"]

        data = await self._post("/chat/completions", payload)
        content = _extract_openai_chat_content(data, "OpenRouter")
        self._set_finish_reason(data["choices"][0].get("finish_reason"))
        return content

    async def chat_stream(self, messages: Iterable[dict[str, Any]], **kwargs: Any) -> AsyncIterator[str]:
        model = kwargs.get("model") or self.default_model
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": True,
        }
        if kwargs.get("temperature") is not None:
            payload["temperature"] = kwargs["temperature"]
        if kwargs.get("max_tokens") is not None:
            payload["max_tokens"] = kwargs["max_tokens"]
        async for chunk in self._iter_openai_sse_stream(
            "/chat/completions",
            payload,
            headers=self._get_headers(),
            error_prefix="OpenRouter",
        ):
            yield chunk

    async def complete(self, prompt: str, **kwargs: Any) -> str:
        messages = [{"role": "user", "content": prompt}]
        return await self.chat(messages, **kwargs)

    async def list_models(self) -> list[dict[str, Any]]:
        """Fetch available models from OpenRouter."""
        headers = self._get_headers()
        try:
            async with get_client() as client:
                response = await client.get(f"{self.base_url}/models", headers=headers, timeout=15.0)
            response.raise_for_status()
            data = response.json()
            return data.get("data", [])
        except httpx.HTTPError as exc:
            raise ProviderError(f"Failed to list OpenRouter models: {exc}") from exc


@dataclass
class ProviderFactory:
    """Build provider clients based on `ProviderConfig`."""

    api_key: str | None = None

    def build(self, cfg: ProviderConfig) -> LLMProvider:
        name = (cfg.name or "").lower()
        base_url = str(cfg.base_url).lower()
        resolved_key = resolve_provider_api_key(cfg.name, str(cfg.base_url), cfg.api_key, self.api_key)

        if "ollama.com" in base_url or "ollama_cloud" in name or "ollama cloud" in name:
            return OllamaCloudProvider(
                api_key=resolved_key,
                default_model=cfg.generator_model or cfg.planner_model,
                base_url=str(cfg.base_url),
            )
        if "ollama" in name:
            return OllamaProvider(str(cfg.base_url), cfg.generator_model or cfg.planner_model, resolved_key)
        if "lm" in name or "studio" in name:
            return LMStudioProvider(str(cfg.base_url), cfg.generator_model)
        if "openrouter" in name:
            return OpenRouterProvider(
                api_key=resolved_key,
                default_model=cfg.generator_model,
                base_url=str(cfg.base_url),
            )
        return CloudProvider(str(cfg.base_url), cfg.generator_model, api_key=resolved_key)

    def get_default_provider(self) -> LLMProvider | None:
        """Get a default local provider for background tasks like GraphRAG.

        Probes Ollama and LM Studio endpoints synchronously.
        Returns None if no local provider is available.
        """
        import httpx

        ollama_url = os.environ.get("JR_OLLAMA_URL", "http://localhost:11434")
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(f"{ollama_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                models = [m.get("name") for m in data.get("models", []) if m.get("name")]
                selected = _select_local_chat_model(models)
                if selected:
                    return OllamaProvider(ollama_url, selected)
        except (httpx.HTTPError, httpx.RequestError):
            pass

        lmstudio_url = os.environ.get("JR_LMSTUDIO_URL", "http://localhost:1234")
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(f"{lmstudio_url}/v1/models")
                resp.raise_for_status()
                data = resp.json()
                models = [m.get("id") for m in data.get("data", []) if m.get("id")]
                selected = _select_local_chat_model(models)
                if selected:
                    return LMStudioProvider(lmstudio_url, selected)
        except (httpx.HTTPError, httpx.RequestError):
            pass

        return None


async def discover_models(
    cfg: ProviderConfig,
    deployment_profile: DeploymentProfile | None = None,
) -> list[str]:
    """Fetch available model names for a provider."""

    base = str(cfg.base_url).rstrip("/")
    base_lower = base.lower()
    kind = (cfg.name or "").lower()
    if deployment_profile == DeploymentProfile.LOCAL_ONLY and not is_local_provider_url(base):
        raise ProviderError("Local-only mode permits model discovery only from localhost providers.")
    if (
        deployment_profile == DeploymentProfile.CLIENT_SAFE
        and not is_client_owned_provider_url(base)
    ):
        raise ProviderError("Client-safe mode permits model discovery only from client-owned providers.")

    ollama_cloud = _normalized_origin(base) == "https://ollama.com"
    local_provider = "lm" in kind or "studio" in kind or ("ollama" in kind and not ollama_cloud)
    if local_provider:
        permitted_local_url = is_local_provider_url(base) or (
            deployment_profile == DeploymentProfile.CLIENT_SAFE
            and is_client_owned_provider_url(base)
        )
        if not permitted_local_url:
            raise ProviderError("Local provider discovery requires a localhost or loopback URL.")
    else:
        if not is_public_provider_url(base):
            raise ProviderError("Cloud provider discovery URL must resolve to a public network address.")
        if not _is_trusted_cloud_provider_url(base):
            raise ProviderError("Model discovery is limited to a trusted cloud provider origin.")
    api_key = resolve_provider_api_key(cfg.name, base, cfg.api_key)
    headers = {"Authorization": bearer(api_key)} if api_key else None

    def _models_url(base_url: str) -> str:
        if base_url.endswith("/v1"):
            return f"{base_url}/models"
        return f"{base_url}/v1/models"

    async with get_client() as client:
        try:
            if "ollama" in kind:
                resp = await client.get(f"{base}/api/tags", headers=headers, timeout=15.0)
                resp.raise_for_status()
                data = resp.json()
                return [model.get("name", "") for model in data.get("models", []) if model.get("name")]
            if "openrouter" in kind or "openrouter.ai" in base_lower:
                if not api_key:
                    raise ProviderError("OpenRouter requires an API key.")
                resp = await client.get(_models_url(base), headers=headers, timeout=15.0)
                resp.raise_for_status()
                data = resp.json()
                return [item.get("id", "") for item in data.get("data", []) if item.get("id")]
            if "lm" in kind or "studio" in kind:
                resp = await client.get(_models_url(base), headers=headers, timeout=15.0)
                resp.raise_for_status()
                data = resp.json()
                return [item.get("id", "") for item in data.get("data", []) if item.get("id")]
            resp = await client.get(_models_url(base), headers=headers, timeout=15.0)
            resp.raise_for_status()
            data = resp.json()
            return [item.get("id", "") for item in data.get("data", []) if item.get("id")]
        except httpx.HTTPError as exc:
            raise ProviderError(f"Failed to discover models: {exc}") from exc


_DEFAULT_OLLAMA_URL = os.environ.get("JR_OLLAMA_URL", "http://localhost:11434")
_DEFAULT_LMSTUDIO_URL = os.environ.get("JR_LMSTUDIO_URL", "http://localhost:1234")


async def _probe_ollama(base_url: str) -> LocalProviderInfo:
    base = base_url.rstrip("/")
    async with get_client() as client:
        try:
            tags = await client.get(f"{base}/api/tags", timeout=3.0)
            tags.raise_for_status()
            data = tags.json()
        except (httpx.HTTPError, httpx.RequestError) as exc:
            raise ProviderError(f"Ollama tags request failed: {exc}") from exc

        models = [model.get("name", "") for model in data.get("models", []) if model.get("name")]

        running: list[str] = []
        try:
            ps_resp = await client.get(f"{base}/api/ps", timeout=3.0)
            ps_resp.raise_for_status()
            running = [model.get("model", "") for model in ps_resp.json().get("models", []) if model.get("model")]
        except (httpx.HTTPError, httpx.RequestError):
            running = []

        version: str | None = None
        try:
            version_resp = await client.get(f"{base}/api/version", timeout=3.0)
            version_resp.raise_for_status()
            version = version_resp.json().get("version")
        except (httpx.HTTPError, httpx.RequestError):
            version = None

    return LocalProviderInfo(
        kind=ProviderKind.OLLAMA,
        name="Ollama",
        base_url=base_url,
        models=models,
        running=[m for m in running if m],
        version=version,
    )


async def _probe_lmstudio(base_url: str) -> LocalProviderInfo:
    base = base_url.rstrip("/")
    async with get_client() as client:
        try:
            models_resp = await client.get(f"{base}/api/v0/models", timeout=3.0)
            models_resp.raise_for_status()
        except (httpx.HTTPError, httpx.RequestError) as exc:
            raise ProviderError(f"LM Studio models request failed: {exc}") from exc

        payload = models_resp.json()
        entries = payload.get("data", [])
        models = [entry.get("id", "") for entry in entries if entry.get("id")]
        running = [entry.get("id", "") for entry in entries if entry.get("state") == "loaded" and entry.get("id")]

        version: str | None = None
        try:
            version_resp = await client.get(f"{base}/api/v0/version", timeout=3.0)
            version_resp.raise_for_status()
            version = version_resp.json().get("version")
        except (httpx.HTTPError, httpx.RequestError):
            version = None

    return LocalProviderInfo(
        kind=ProviderKind.LM_STUDIO,
        name="LM Studio",
        base_url=base_url,
        models=models,
        running=running,
        version=version,
    )


async def discover_local_providers() -> list[LocalProviderInfo]:
    probes = [
        (ProviderKind.OLLAMA, "Ollama", _DEFAULT_OLLAMA_URL, _probe_ollama),
        (ProviderKind.LM_STUDIO, "LM Studio", _DEFAULT_LMSTUDIO_URL, _probe_lmstudio),
    ]

    providers: list[LocalProviderInfo] = []
    for kind, name, base, func in probes:
        if not base:
            continue
        try:
            info = await func(base)
            info.status = "ok"
            providers.append(info)
        except ProviderError as exc:
            providers.append(
                LocalProviderInfo(
                    kind=kind,
                    name=name,
                    base_url=base,
                    models=[],
                    running=[],
                    status="error",
                    error_message=str(exc),
                )
            )
    return providers

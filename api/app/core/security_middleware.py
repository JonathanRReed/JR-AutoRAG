"""Security middleware for FastAPI.

Integrates authentication, rate limiting, audit logging, and request guards
into a cohesive security layer for production deployments.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
from collections import deque
from collections.abc import Callable

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import APIKeyHeader
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .audit import get_audit_log
from .auth import get_auth
from .rate_limiter import get_rate_limiter

# =============================================================================
# Configuration
# =============================================================================

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:3001",
    "http://127.0.0.1:5173",
]

PUBLIC_PATHS = {
    "/",
    "/healthz",
    "/readyz",
    "/docs",
    "/openapi.json",
    "/redoc",
}

DOCS_PATHS = {"/docs", "/openapi.json", "/redoc"}

ROUTE_SCOPES = {
    "/api/artifacts/build": "admin",
    "/api/artifacts/stop": "admin",
    "/api/cache/clear": "admin",
    "/api/cache/older-index": "admin",  # Only who may rebuild is offered it.
    "/api/cache/rebuild": "admin",
    "/api/metrics/presets/clear": "admin",
    "/monitoring/cache/clear": "admin",
    "/monitoring/watchers/scan": "admin",
    "/monitoring/watchers/dirs": "admin",
    "/monitoring/watchers/config": "admin",
    # These show text, titles or folder names from documents that a smaller key
    # may not be allowed to read, and none of them checks that per document.
    "/api/artifacts/graph": "admin",
    "/api/artifacts/raptor": "admin",
    "/api/metrics/corpus": "admin",
    "/monitoring/health": "admin",
    "/monitoring/stream": "admin",
    "/monitoring/watchers": "admin",
    "/rag/audit": "admin",
    "/retention": "admin",
    "/query": "read",
    "/documents": "write",
    "/config": "admin",
    "/experiments": "admin",
    "/exam": "admin",
    "/evaluation": "read",
    "/providers": "admin",
    "/security": "read",
    "/install": "read",
    "/onboarding": "read",
    "/monitoring": "read",
    "/api/artifacts": "read",
    "/api/cache": "read",
    "/api/metrics": "read",
    "/admin": "admin",
    "/api/keys": "admin",
}

# Request size limits (bytes)
MAX_REQUEST_SIZE = int(os.environ.get("AUTORAG_MAX_REQUEST_SIZE", 50 * 1024 * 1024))  # 50MB default

# Per-route timeout configurations (seconds)
ROUTE_TIMEOUTS = {
    "/query": 300,
    "/query/stream": 300,
    "/documents/upload": 1200,  # longer than PDF_TIMEOUT_SECONDS plus storing and indexing
    "/evaluation/batch": 900,
    "/evaluation/gates": 900,
    "/experiments/pipeline": 300,
    "/experiments": 130,
    # Long work runs as a job. Applying a setup can rebuild the search index.
    "/exam": 900,
    "/api/cache/rebuild": 3600,
    "/monitoring/watchers/scan": 300,
    "/monitoring/stream": 300,
    "default": 60,
}


# Work that goes on after its request has timed out.
STILL_RUNNING = {
    "/documents/upload": "The file is still being read and may yet appear in the Library, so look there before you upload it again.",
    "/api/cache/rebuild": "The library is still being rebuilt. Questions find it again when that is done.",
    "/monitoring/watchers/scan": "The scan is still running. Its files appear in the Library as they are read.",
}


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_allowed_origins() -> list[str]:
    """Get allowed CORS origins from environment or defaults."""
    env_origins = os.environ.get("AUTORAG_ALLOWED_ORIGINS", "")
    if env_origins:
        return [o.strip() for o in env_origins.split(",") if o.strip()]
    return DEFAULT_ALLOWED_ORIGINS


def is_exposed_mode() -> bool:
    """Check if server is in exposed mode (non-localhost binding)."""
    return os.environ.get("AUTORAG_EXPOSE", "false").lower() in ("true", "1", "yes")


def _resolve_required_scope(path: str, method: str) -> str | None:
    """Resolve required scope based on request path and method."""
    read_methods = {"GET", "HEAD", "OPTIONS"}
    method = method.upper()
    if path.startswith("/monitoring/traces") or path.startswith("/api/traces"):
        return "admin"
    if path in {"/query/traces", "/query/cancel"}:
        return "admin"
    if method == "POST" and re.fullmatch(r"/documents/[^/]+/page-search", path):
        return "read"
    if path.startswith("/documents"):
        return "read" if method in read_methods else "write"
    if path == "/install/report":
        return "admin"
    if path.startswith("/evaluation/runs/") and path.endswith("/report"):
        return "admin"
    if path.startswith("/evaluation/runs/") and method == "DELETE":
        return "admin"
    if path.startswith("/evaluation/golden-sets/") and method in read_methods:
        return "admin"  # The questions and expected answers. The list has names and counts.
    if path.startswith("/evaluation"):
        return "read" if method in read_methods else "eval"
    if path.startswith("/onboarding"):
        return "read" if method in read_methods else "write"
    for prefix, scope in sorted(ROUTE_SCOPES.items(), key=lambda item: len(item[0]), reverse=True):
        if path.startswith(prefix):
            return scope
    return None


def _resolve_route_timeout(path: str) -> int:
    """Resolve route timeout using the most specific prefix first."""
    timeout = ROUTE_TIMEOUTS.get("default", 60)
    for prefix, route_timeout in sorted(
        ((key, value) for key, value in ROUTE_TIMEOUTS.items() if key != "default"),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if path.startswith(prefix):
            return route_timeout
    return timeout


async def verify_api_key(
    request: Request,
    api_key: str | None = Depends(api_key_header),
) -> str | None:
    """FastAPI dependency for API key verification.

    Returns:
        User identifier if authenticated, None if auth not required

    Raises:
        HTTPException: If auth required but key invalid
    """
    auth = get_auth()
    path = request.url.path

    # Default user context to None for downstream consumers
    request.state.user_id = None
    request.state.scopes = []

    if path in PUBLIC_PATHS:
        return None

    if is_exposed_mode() and not auth.require_auth():
        raise HTTPException(
            status_code=503,
            detail=(
                "Refusing unauthenticated access while AUTORAG_EXPOSE=true. "
                "Enable AUTORAG_AUTH_ENABLED and configure AUTORAG_API_KEYS."
            ),
        )

    if not auth.require_auth():
        return None

    # Fail closed if auth enabled but no keys configured
    if not auth.has_keys():
        raise HTTPException(
            status_code=500,
            detail="Authentication is enabled but no API keys are configured. Set AUTORAG_API_KEYS.",
        )

    if not api_key:
        audit_log = get_audit_log()
        audit_log.log_auth(
            success=False,
            ip_address=request.client.host if request.client else None,
            reason="Missing API key",
        )
        raise HTTPException(
            status_code=401,
            detail="API key required. Provide X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    required_scope = _resolve_required_scope(path, request.method)

    if required_scope is None:
        audit_log = get_audit_log()
        audit_log.log_auth(
            success=False,
            ip_address=request.client.host if request.client else None,
            reason=f"No scope mapping for protected route: {path}",
        )
        raise HTTPException(
            status_code=403,
            detail="Protected route is not configured with an authorization scope.",
        )

    if not auth.verify(api_key, required_scope=required_scope):
        audit_log = get_audit_log()
        audit_log.log_auth(
            success=False,
            ip_address=request.client.host if request.client else None,
            reason=f"Invalid key or missing scope: {required_scope}",
        )
        raise HTTPException(
            status_code=403,
            detail="Invalid API key or insufficient permissions.",
        )

    scopes = auth.get_scopes(api_key)
    audit_log = get_audit_log()
    user_id = hashlib.sha256(api_key.encode()).hexdigest()[:16]
    audit_log.log_auth(
        success=True,
        user_id=user_id + "...",  # Log short hash for identification
        ip_address=request.client.host if request.client else None,
    )

    request.state.user_id = user_id
    request.state.scopes = scopes
    return user_id


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Middleware that enforces rate limiting per client."""

    def __init__(self, app: ASGIApp, limiter=None) -> None:
        super().__init__(app)
        self._limiter = limiter

    @property
    def limiter(self):
        return self._limiter if self._limiter is not None else get_rate_limiter()

    @limiter.setter
    def limiter(self, value) -> None:
        self._limiter = value

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.url.path in {"/healthz", "/readyz"} or request.method == "OPTIONS":
            return await call_next(request)

        api_key = request.headers.get("X-API-Key", "")
        auth = get_auth()
        if api_key and auth.require_auth() and auth.verify(api_key, required_scope=None):
            # Only key on a verified, enabled API key; otherwise prevent
            # unverified random X-API-Key headers from bypassing IP rate limits.
            rate_key = f"key:{hashlib.sha256(api_key.encode()).hexdigest()[:16]}"
        else:
            client_ip = request.client.host if request.client else "unknown"
            rate_key = f"ip:{client_ip}"

        limiter = self.limiter
        if not limiter.allow(rate_key):
            wait_time = limiter.get_wait_time(rate_key)
            return Response(
                content=f"Rate limit exceeded. Retry after {wait_time:.1f} seconds.",
                status_code=429,
                headers={
                    "Retry-After": str(int(wait_time) + 1),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Limit": str(limiter._requests_per_minute),
                },
            )

        response = await call_next(request)
        remaining = limiter.get_remaining(rate_key)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Limit"] = str(limiter._requests_per_minute)

        return response


class ExposedDocsBlockerMiddleware(BaseHTTPMiddleware):
    """Middleware that disables interactive docs when the API is exposed."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.url.path in DOCS_PATHS and is_exposed_mode():
            return JSONResponse(
                {"detail": "Interactive API docs are disabled while AUTORAG_EXPOSE=true."},
                status_code=404,
            )
        return await call_next(request)


class _RequestTooLargeError(Exception):
    """Internal signal raised when a streamed request exceeds MAX_REQUEST_SIZE."""


def _contains_too_large_error(exc: BaseException) -> bool:
    if isinstance(exc, _RequestTooLargeError):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return any(_contains_too_large_error(sub) for sub in exc.exceptions)
    return False


class RequestSizeLimitMiddleware:
    """Enforce the body limit against declared and actually received bytes.

    Uses a bounded prefix pre-read (up to ``min(MAX_REQUEST_SIZE, 64 KiB)``) so
    small/oversized-prefix payloads are rejected before invoking downstream,
    followed by zero-buffer streaming byte counting for larger uploads.
    """

    PREREAD_LIMIT_BYTES = 64 * 1024

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method", "GET").upper() not in {
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
        }:
            await self.app(scope, receive, send)
            return

        max_request_size = MAX_REQUEST_SIZE

        # Smuggling-safe Content-Length inspection: examine every header occurrence.
        content_length_values = [
            value for key, value in scope.get("headers", []) if key.lower() == b"content-length"
        ]
        if content_length_values:
            parsed_lengths: list[int] = []
            for raw_value in content_length_values:
                stripped = raw_value.strip()
                if not stripped or not stripped.isdigit():
                    await Response(
                        content="Invalid Content-Length header.", status_code=400
                    )(scope, receive, send)
                    return
                parsed_lengths.append(int(stripped))
            if len(set(parsed_lengths)) > 1:
                await Response(
                    content="Conflicting Content-Length headers.", status_code=400
                )(scope, receive, send)
                return
            if parsed_lengths[0] > max_request_size:
                await self._reject(scope, receive, send)
                return

        preread_limit = min(max_request_size, self.PREREAD_LIMIT_BYTES)
        preread: deque[Message] = deque()
        received_size = 0
        while True:
            message = await receive()
            preread.append(message)
            msg_type = message["type"]
            if msg_type == "http.disconnect":
                break
            if msg_type != "http.request":
                continue
            received_size += len(message.get("body", b""))
            if received_size > max_request_size:
                await self._reject(scope, receive, send)
                return
            if not message.get("more_body", False):
                break
            if received_size >= preread_limit and preread_limit < max_request_size:
                break

        response_started = False
        limit_exceeded = False

        async def counting_receive() -> Message:
            nonlocal received_size, limit_exceeded
            if preread:
                return preread.popleft()
            message = await receive()
            if message["type"] == "http.request":
                received_size += len(message.get("body", b""))
                if received_size > max_request_size:
                    limit_exceeded = True
                    raise _RequestTooLargeError
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if limit_exceeded:
                raise _RequestTooLargeError
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except _RequestTooLargeError:
            if not response_started:
                await self._reject(scope, receive, send)
            return
        except Exception as exc:
            if limit_exceeded and (_contains_too_large_error(exc) or not response_started):
                if not response_started:
                    await self._reject(scope, receive, send)
                return
            raise

        if limit_exceeded and not response_started:
            await self._reject(scope, receive, send)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send) -> None:
        maximum_megabytes = MAX_REQUEST_SIZE // (1024 * 1024)
        await Response(
            content=f"Request too large. Maximum size is {maximum_megabytes}MB.",
            status_code=413,
        )(scope, receive, send)


class UnsafeOriginGuardMiddleware:
    """Reject browser-initiated state changes from origins outside the CORS allowlist."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method", "GET").upper() not in {
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
        }:
            await self.app(scope, receive, send)
            return

        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        raw_origin = headers.get(b"origin")
        if raw_origin is not None:
            origin = raw_origin.decode("latin-1").strip()
            if origin not in get_allowed_origins():
                await JSONResponse(
                    {"detail": "Cross-origin state-changing request is not allowed."},
                    status_code=403,
                )(scope, receive, send)
                return

        await self.app(scope, receive, send)


class TimeoutMiddleware(BaseHTTPMiddleware):
    """Middleware that enforces route-level timeouts."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path

        timeout = _resolve_route_timeout(path)

        request.state.timeout = timeout
        request.state.start_time = time.time()

        try:
            response = await asyncio.wait_for(call_next(request), timeout=timeout)
        except TimeoutError:
            content = f"Request timed out after {timeout} seconds."
            for prefix, still_running in STILL_RUNNING.items():
                if path.startswith(prefix):
                    content = f"{content} {still_running}"
            return Response(content=content, status_code=504)

        elapsed = time.time() - request.state.start_time
        response.headers["X-Response-Time"] = f"{elapsed:.3f}s"

        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Middleware that adds security headers to responses."""

    _DOCS_CSP_EXEMPT_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc"})

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"

        if not (request.url.path in self._DOCS_CSP_EXEMPT_PATHS and not is_exposed_mode()):
            response.headers["Content-Security-Policy"] = "default-src 'none'"

        return response


def configure_security(
    app: FastAPI,
    *,
    strict: bool = False,
    include_security_headers: bool = True,
) -> None:
    """Configure all security middleware for the application.

    Args:
        app: FastAPI application instance
        strict: If True, enable stricter security (for production)
        include_security_headers: If True, add SecurityHeadersMiddleware outermost
            here. Set False when the caller adds CORSMiddleware and then adds
            SecurityHeadersMiddleware outermost itself.
    """
    # Starlette executes middleware in LIFO order (last added is outermost).
    # Innermost -> outermost:
    # Timeout -> RequestSizeLimit -> RateLimit -> ExposedDocsBlocker -> UnsafeOriginGuard
    # (-> CORSMiddleware in main.py) -> SecurityHeadersMiddleware (outermost).
    app.add_middleware(TimeoutMiddleware)
    app.add_middleware(RequestSizeLimitMiddleware)
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(ExposedDocsBlockerMiddleware)
    app.add_middleware(UnsafeOriginGuardMiddleware)
    if include_security_headers:
        app.add_middleware(SecurityHeadersMiddleware)

    auth = get_auth()
    rate_limiter = get_rate_limiter()

    print("Security configured:")
    print(f"  - Authentication: {'enabled' if auth.require_auth() else 'disabled'}")
    print(f"  - Rate limiting: {'enabled' if rate_limiter.enabled else 'disabled'}")
    print(f"  - Max request size: {MAX_REQUEST_SIZE // (1024*1024)}MB")
    print(f"  - Allowed origins: {get_allowed_origins()}")
    print(f"  - Exposed mode: {is_exposed_mode()}")


__all__ = [
    "verify_api_key",
    "RateLimitMiddleware",
    "ExposedDocsBlockerMiddleware",
    "RequestSizeLimitMiddleware",
    "UnsafeOriginGuardMiddleware",
    "TimeoutMiddleware",
    "SecurityHeadersMiddleware",
    "configure_security",
    "get_allowed_origins",
    "is_exposed_mode",
    "_resolve_route_timeout",
    "PUBLIC_PATHS",
    "ROUTE_SCOPES",
    "MAX_REQUEST_SIZE",
    "ROUTE_TIMEOUTS",
    "DOCS_PATHS",
]

"""The service's side: answers the command line, in the running app and in the small service alike."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import __version__
from ..core.audit import get_audit_log
from ..core.auth import get_auth
from . import is_small_service
from .contract import NO_ACCESS, AgentError, error_body, serialize
from .layer import Layer
from .meeting import STOP, Meeting

if TYPE_CHECKING:
    from ..services import ServiceContainer

logger = logging.getLogger(__name__)

_LONGEST_REQUEST = 16 * 1024 * 1024
_HANDOVER = 20.0  # So long the app waits for the small service to finish its file.


class Door:
    def __init__(self, meeting: Meeting) -> None:
        self._meeting = meeting
        self._layer: Layer | None = None
        self._server: asyncio.Server | None = None
        self._token = secrets.token_urlsafe(24)
        self._lines: set[asyncio.StreamWriter] = set()
        self._working = 0
        self._used = time.monotonic()
        self._outdated: Callable[[], bool] = lambda: False
        self.stopping = asyncio.Event()

    @classmethod
    async def reserve(cls, data_dir: Path) -> Door | None:
        """Be the only one who serves this folder. None when that is not possible; the app then runs as it would without."""
        try:
            meeting = Meeting(data_dir)
            give_up = time.monotonic() + _HANDOVER
            while not meeting.take():
                if is_small_service() or not await asyncio.to_thread(_ask_to_stop, meeting) or time.monotonic() > give_up:
                    logger.info("Another process answers the command line for this folder")
                    return None
                await asyncio.sleep(0.1)
        except OSError:
            logger.warning("The command line for agents can't reach this app", exc_info=True)
            return None
        return cls(meeting)

    async def open(self, container: ServiceContainer, *, read_only: bool = False, outdated: Callable[[], bool] | None = None) -> None:
        self._layer = await asyncio.to_thread(Layer, container, read_only=read_only)
        self._outdated = outdated or self._outdated
        if self._meeting.by_socket:
            path = self._meeting.socket_path
            path.unlink(missing_ok=True)  # Left behind by a service that was killed. The lock says that it is gone.
            before = os.umask(0o177)
            try:
                self._server = await asyncio.start_unix_server(self._talk, path, limit=_LONGEST_REQUEST)
            finally:
                os.umask(before)
        else:
            self._server = await asyncio.start_server(self._talk, "127.0.0.1", 0, limit=_LONGEST_REQUEST)
            self._meeting.publish_port(self._server.sockets[0].getsockname()[1], self._token)
        # Reserving the folder can precede the first chance to answer by the entire startup time.
        self._used = time.monotonic()

    def _take_no_more(self) -> None:
        self.stopping.set()
        if self._server is not None and self._server.is_serving():
            self._server.close()
            path = self._meeting.socket_path if self._meeting.by_socket else self._meeting.port_path
            path.unlink(missing_ok=True)

    async def close(self) -> None:
        self._take_no_more()
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(_HANDOVER):
                while self._working:
                    await asyncio.sleep(0.02)
        for line in list(self._lines):
            line.close()

    def release(self) -> None:
        self._meeting.leave()

    def idle_for(self) -> float:
        """Seconds since the last answer, or 0 while there is something to do."""
        if self._working or self._layer is None or self._layer.busy:
            self._used = time.monotonic()
            return 0.0
        return time.monotonic() - self._used

    async def _talk(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._lines.add(writer)
        waiting = asyncio.ensure_future(reader.readline())
        try:
            while text := await waiting:
                # Read on while it works: an empty line says that the caller has gone.
                waiting = asyncio.ensure_future(reader.readline())
                answer = await self._answer(text, writer, lambda line=waiting: not (line.done() or self.stopping.is_set()))
                writer.write(json.dumps(answer).encode() + b"\n")
                await writer.drain()
                if "exit_code" not in answer:
                    break
        except (OSError, ValueError, KeyError):
            logger.debug("A caller of the command line has gone", exc_info=True)
        finally:
            waiting.cancel()
            with contextlib.suppress(asyncio.CancelledError, OSError, ValueError):
                await waiting
            self._lines.discard(writer)
            writer.close()

    async def _answer(self, text: bytes, writer: asyncio.StreamWriter, stays: Callable[[], bool]) -> dict[str, Any]:
        request = json.loads(text)
        if not self._meeting.by_socket and not secrets.compare_digest(str(request.get("token")).encode(), self._token.encode()):
            return {"refused": True}
        if request["command"] == STOP:
            if is_small_service():
                self._take_no_more()
            return {"stopping": is_small_service()}
        if is_small_service() and (request.get("app_version") != __version__ or self._outdated()):
            self._take_no_more()
            return {"restart": True}
        assert self._layer is not None
        loop = asyncio.get_running_loop()

        def progress(line: str) -> bool:
            if stays():
                loop.call_soon_threadsafe(writer.write, json.dumps({"progress": line}).encode() + b"\n")
            return stays()

        self._working += 1
        try:
            command = str(request["command"])
            try:
                user = self._user(key := request.get("key"), "write" if command == "index" else "read")
            except AgentError as error:
                return {"exit_code": error.exit_code, "body": serialize(error_body(command, error))}
            code, body = await self._layer.answer(command, request.get("args") or {}, user, progress,
                                                   admin=bool(user) and "admin" in get_auth().get_scopes(key))
            return {"exit_code": code, "body": body}
        finally:
            self._working -= 1
            self._used = time.monotonic()

    @staticmethod
    def _user(key: str | None, scope: str) -> str | None:
        """Who asks, as the web API would see it."""
        auth = get_auth()
        if not auth.require_auth():
            return None
        if not key or not auth.verify(key, required_scope=scope):
            get_audit_log().log_auth(success=False, reason="Agent layer: missing or refused API key")
            raise AgentError(NO_ACCESS, "key_needed", "This app asks for an API key." if not key else "This API key may not do that.",
                             "Set the environment variable JR_AUTORAG_API_KEY to a key with the right to "
                             + ("add documents." if scope == "write" else "read."))
        return hashlib.sha256(key.encode()).hexdigest()[:16]


def _ask_to_stop(meeting: Meeting) -> bool:
    """False when another app holds the folder: that one stays."""
    line = meeting.connect()
    if line is None:
        return True  # It is starting or stopping. Look again.
    try:
        line.send({"command": STOP}, 5.0)
        return bool(line.receive().get("stopping"))
    except (OSError, ValueError):
        return True
    finally:
        line.close()

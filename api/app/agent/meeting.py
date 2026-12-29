"""Where the command line and the service that answers it meet: a socket that only this user can open, one per data folder.

Used by both sides, so nothing of the app is imported here.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import stat
import tempfile
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from filelock import FileLock

RUN_DIR = "JR_AGENT_RUN_DIR"
STOP = "stop"  # Asked for by the app when it starts. Only the small service follows.
ALREADY_SERVED = 75  # How the small service ends when another one was first.
# A longer path does not fit into the address of a socket. Windows has no such sockets for asyncio.
_LONGEST_SOCKET = 100


def run_dir() -> Path:
    """A folder that only this user can look into. Raises OSError when there is nowhere to make one."""
    chosen = os.environ.get(RUN_DIR)
    user = os.getuid() if hasattr(os, "getuid") else 0
    places = [Path(chosen)] if chosen else [
        Path.home() / ".cache" / "jr-autorag" / "run", Path(tempfile.gettempdir()) / f"jr-autorag-{user}"]
    problem: OSError = OSError("no place for the service's files")
    for place in places:
        try:
            place.mkdir(parents=True, exist_ok=True, mode=0o700)
            info = place.lstat()
            if not stat.S_ISDIR(info.st_mode) or (hasattr(os, "getuid") and info.st_uid != user):
                raise PermissionError(f"{place} belongs to somebody else")
            if hasattr(os, "getuid") and info.st_mode & 0o077:
                place.chmod(0o700)
            if not os.access(place, os.W_OK):
                raise PermissionError(f"{place} can't be written to")
            return place
        except OSError as error:
            problem = error
    raise problem


class Meeting:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(os.path.realpath(data_dir))
        folder = run_dir()
        name = hashlib.sha256(str(self.data_dir).encode()).hexdigest()[:16]
        self.socket_path = folder / f"{name}.sock"
        self.port_path = folder / f"{name}.port"
        self.log_path = folder / f"{name}.log"
        self.copy_path = folder / f"{name}.copy"
        self.by_socket = hasattr(socket, "AF_UNIX") and os.name != "nt" and len(os.fsencode(self.socket_path)) <= _LONGEST_SOCKET
        self._lock_path = folder / f"{name}.lock"

    @cached_property
    def _lock(self) -> FileLock:
        from filelock import FileLock  # Loading it takes longer than a search, and a call to a running service needs no lock.

        return FileLock(self._lock_path, thread_local=False)

    def take(self) -> bool:
        """Become the one who serves this folder. The system lets go of the lock when the process ends in any way."""
        from filelock import Timeout

        try:
            self._lock.acquire(timeout=0)
        except Timeout:
            return False
        return True

    def is_free(self) -> bool:
        """True when nobody serves this folder, not even one that is still starting."""
        if not self.take():
            return False
        self.leave()
        return True

    def leave(self) -> None:
        self._lock.release()

    def publish_port(self, port: int, token: str) -> None:
        self.port_path.unlink(missing_ok=True)
        with open(os.open(self.port_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
            json.dump({"port": port, "token": token}, file)

    def connect(self) -> Line | None:
        """A line to the service, or None when nobody answers."""
        token = ""
        try:
            if self.by_socket:
                line = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                address: Any = str(self.socket_path)
            else:
                saved = json.loads(self.port_path.read_text())
                token, address = saved["token"], ("127.0.0.1", saved["port"])
                line = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        except (OSError, ValueError, KeyError):
            return None
        try:
            line.connect(address)
        except OSError:
            line.close()
            return None
        return Line(line, token)


class Line:
    """One JSON object per line, both ways."""

    def __init__(self, connection: socket.socket, token: str) -> None:
        self._socket, self._token = connection, token
        self._file = connection.makefile("rb")

    def send(self, message: dict[str, Any], timeout: float | None) -> None:
        self._socket.settimeout(timeout)
        self._socket.sendall(json.dumps({**message, "token": self._token}).encode() + b"\n")

    def receive(self) -> dict[str, Any]:
        text = self._file.readline()
        if not text.endswith(b"\n"):
            raise ConnectionError("the service has gone")
        return json.loads(text)

    def close(self) -> None:
        self._file.close()
        self._socket.close()

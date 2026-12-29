"""The caller's side: finds the running app or starts the small service, asks, and hands back the answer as it came."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import __version__
from .contract import NOT_READY, AgentError, check, error_body, serialize
from .meeting import Line, Meeting
from .service import ALREADY_SERVED

_START = 120.0
_ANSWER = 600.0
_TRIES = 3


def default_data_dir() -> Path:
    """The folder the app itself uses: ``JR_DATA_DIR``, else ``data`` of this checkout, else ``data`` where you stand."""
    if chosen := os.environ.get("JR_DATA_DIR"):
        return Path(chosen).expanduser().absolute()
    api = Path(__file__).resolve().parents[2]
    if (api.parent / "scripts" / "dev.sh").exists():
        places = [folder for folder in (api.parent / "data", api / "data") if (folder / "documents.db").exists()]
        return places[0] if places else api.parent / "data"
    return Path.cwd() / "data"


class Client:
    def __init__(self, data_dir: Path, say: Callable[[str], None]) -> None:
        self._data_dir, self._say = data_dir, say
        self._line: Line | None = None

    def ask(self, command: str, args: dict[str, Any], progress: Callable[[str], None] | None = None) -> tuple[int, str]:
        """The exit code and the body, word for word as the service made it."""
        try:
            check(command, args)  # A wrong request needs no service to say so.
            return self._ask(command, args, progress or self._say)
        except AgentError as error:
            return error.exit_code, serialize(error_body(command, error))

    def _ask(self, command: str, args: dict[str, Any], progress: Callable[[str], None]) -> tuple[int, str]:
        if not (self._data_dir / "documents.db").exists():
            if command != "index":
                raise AgentError(NOT_READY, "no_index", f"There is no index in {self._data_dir}.",
                                 "Add files first, or name the data folder of the app with --data-dir or JR_DATA_DIR.",
                                 'jr-autorag index "/path/to/folder"')
            self._data_dir.mkdir(parents=True, exist_ok=True)
        try:
            meeting = Meeting(self._data_dir)
        except OSError as error:
            raise AgentError(NOT_READY, "no_run_folder", f"The service has no folder for its files: {error}.",
                             "Set JR_AGENT_RUN_DIR to a folder that you can write to.", "JR_AGENT_RUN_DIR=/tmp/jr jr-autorag status") from None
        request = {"command": command, "args": args, "key": os.environ.get("JR_AUTORAG_API_KEY"), "app_version": __version__}
        for _ in range(_TRIES):  # It may be stopping right now, or somebody has killed it.
            try:
                line = self._line = self._line or meeting.connect() or self._start(meeting)
                line.send(request, None if command == "index" else _ANSWER)
                while True:
                    answer = line.receive()
                    if "progress" not in answer:
                        break
                    progress(answer["progress"])
                if "exit_code" in answer:
                    return answer["exit_code"], answer["body"]
            except TimeoutError:
                self.close()
                raise AgentError(NOT_READY, "no_answer", f"The service gave no answer in {_ANSWER:.0f} seconds.",
                                 "Ask for the status, then try again.", "jr-autorag status") from None
            except (OSError, ValueError):
                pass
            self.close()
        raise self._failed(meeting, "The service stopped before it could answer.")

    def _start(self, meeting: Meeting) -> Line:
        self._say("Starting the local search service...")
        api = str(Path(__file__).resolve().parents[2])
        paths = os.pathsep.join([api, *filter(None, [os.environ.get("PYTHONPATH")])])
        away: dict[str, Any] = (
            {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}  # type: ignore[attr-defined]
            if os.name == "nt" else {"start_new_session": True})

        def start() -> subprocess.Popen[bytes]:
            with open(os.open(meeting.log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "ab") as log:
                if log.tell() > 1024 * 1024:
                    log.truncate(0)
                # -P: files in the current folder must not pass for modules of Python.
                return subprocess.Popen(
                    [sys.executable, "-P", "-m", "app.agent.service", str(meeting.data_dir)], stdin=subprocess.DEVNULL,
                    stdout=log, stderr=log, cwd=meeting.log_path.parent, env={**os.environ, "PYTHONPATH": paths}, **away)

        service: subprocess.Popen[bytes] | None = None
        give_up = time.monotonic() + _START
        while time.monotonic() < give_up:
            if (line := meeting.connect()) is not None:
                return line
            ended = service.poll() if service else ALREADY_SERVED
            if ended not in (None, 0, ALREADY_SERVED):
                raise self._failed(meeting, "The local search service could not start.")
            if ended is not None and meeting.is_free():  # Another caller may have started one, or one is still stopping.
                service = start()
            time.sleep(0.03)
        raise self._failed(meeting, f"The local search service did not start in {_START:.0f} seconds.")

    @staticmethod
    def _failed(meeting: Meeting, message: str) -> AgentError:
        return AgentError(NOT_READY, "service_failed", message, f"Look at its log: {meeting.log_path}", "jr-autorag status")

    def close(self) -> None:
        if self._line is not None:
            self._line.close()
            self._line = None

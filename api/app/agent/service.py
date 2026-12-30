"""The small service: the app without its web server. The command line starts it, and it ends when nobody asks any more.

``python -P -m app.agent.service DATA_DIR``
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import sqlite3
import sys
import time
from pathlib import Path

from . import SMALL_SERVICE
from .meeting import ALREADY_SERVED

IDLE_SECONDS = "JR_AGENT_IDLE_SECONDS"
_IDLE = 600.0
# All that search needs. Saved provider keys, logs and caches stay where they are.
_DATABASE = "documents.db"
_COPIED = (_DATABASE, "config.json", "document_acls.json", "indexes")
_TRIES = 50


def _state(data_dir: Path) -> tuple[object, ...]:
    """Changes when somebody writes to the folder, or puts another in its place."""
    folder, *files = _marks([data_dir, *(data_dir / name for name in (f"{_DATABASE}-wal", *_COPIED[:-1]))])
    return folder and folder[:2], *files


def _marks(paths: list[Path]) -> list[tuple[int, ...] | None]:
    marks: list[tuple[int, ...] | None] = []
    for path in paths:
        try:
            info = path.stat()
            marks.append((info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size))
        except OSError:
            marks.append(None)
    return marks


def _copy_database(source: Path, target: Path) -> None:
    """The database as it is at one moment, also while another process writes to it."""
    files = [source, *(source.with_name(source.name + end) for end in ("-wal", "-shm"))]
    for _ in range(_TRIES):
        try:
            with (contextlib.closing(sqlite3.connect(f"{source.absolute().as_uri()}?mode=ro", uri=True)) as held,
                  contextlib.closing(sqlite3.connect(target)) as copy):
                held.backup(copy)
            return
        except sqlite3.Error:
            pass  # Nobody has it open, and SQLite can't make the files beside it that it needs for reading.
        before = _marks(files)
        for path in files[:2]:
            beside = target.with_name(path.name)
            beside.unlink(missing_ok=True)
            with contextlib.suppress(FileNotFoundError):
                shutil.copyfile(path, beside)
        if _marks(files) == before:
            return
        time.sleep(0.1)
    raise OSError(f"{source} changed each time it was copied")


def _copy(data_dir: Path, target: Path) -> None:
    """What the app writes at each start must go somewhere else when the folder is read-only."""
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(mode=0o700)
    for name in _COPIED:
        source = data_dir / name
        if name == _DATABASE:
            if source.exists():
                _copy_database(source, target / name)
        elif source.is_dir():
            shutil.copytree(source, target / name, copy_function=shutil.copyfile)
        elif source.exists():
            shutil.copyfile(source, target / name)
    for folder, _, names in os.walk(target):
        os.chmod(folder, 0o700)
        for name in names:
            os.chmod(Path(folder, name), 0o600)


async def _serve(data_dir: Path) -> int:
    from .door import Door

    door = await Door.reserve(data_dir)
    if door is None:
        return ALREADY_SERVED
    read_only = not os.access(data_dir, os.W_OK)
    work_dir = door._meeting.copy_path if read_only else data_dir
    try:
        state = _state(data_dir)
        if read_only:
            await asyncio.to_thread(_copy, data_dir, work_dir)
        os.environ["JR_DATA_DIR"] = str(work_dir)
        from ..main import app, running_services
        from ..services import get_container

        def outdated() -> bool:
            now = _state(data_dir)
            return now != state if read_only else now[0] != state[0]

        for name in ("SIGTERM", "SIGINT"):
            with contextlib.suppress(NotImplementedError):  # Windows
                asyncio.get_running_loop().add_signal_handler(getattr(signal, name), door.stopping.set)
        async with running_services(app):
            await door.open(get_container(), read_only=read_only, outdated=outdated)
            most = float(os.environ.get(IDLE_SECONDS) or _IDLE)
            while not door.stopping.is_set() and door.idle_for() < most:
                await asyncio.sleep(min(1.0, most / 4))
            await door.close()
    finally:
        if read_only:
            shutil.rmtree(work_dir, ignore_errors=True)
        door.release()
    return 0


def main() -> int:
    os.environ[SMALL_SERVICE] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"  # It downloads nothing.
    os.environ.pop("JR_DEMO_MODE", None)
    return asyncio.run(_serve(Path(sys.argv[1])))


if __name__ == "__main__":
    raise SystemExit(main())

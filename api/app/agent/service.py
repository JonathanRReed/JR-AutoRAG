"""The small service: the app without its web server. The command line starts it, and it ends when nobody asks any more.

``python -P -m app.agent.service DATA_DIR``
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import sys
from pathlib import Path

from . import SMALL_SERVICE
from .meeting import ALREADY_SERVED

IDLE_SECONDS = "JR_AGENT_IDLE_SECONDS"
_IDLE = 600.0
# All that search needs. Saved provider keys, logs and caches stay where they are.
_COPIED = ("documents.db", "documents.db-wal", "config.json", "document_acls.json", "indexes")


def _state(data_dir: Path) -> tuple[object, ...]:
    """Changes when somebody writes to the folder, or puts another in its place."""
    marks: list[object] = []
    for path in (data_dir, *(data_dir / name for name in _COPIED[:-1])):
        try:
            info = path.stat()
            marks.append((info.st_dev, info.st_ino, *((info.st_mtime_ns, info.st_size) if path != data_dir else ())))
        except OSError:
            marks.append(None)
    return tuple(marks)


def _copy(data_dir: Path, target: Path) -> None:
    """What the app writes at each start must go somewhere else when the folder is read-only."""
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(mode=0o700)
    for name in _COPIED:
        source = data_dir / name
        if source.is_dir():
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

"""Delete only files that this app wrote. Others may keep files in the data folder too, some with similar names.

Before a file is written, its name goes into a list in the data folder. A file that an earlier version wrote is in no list. It goes only
if its whole name is one that this app gives and its content has exactly the fields that this app writes. Everything else stays.
A list that is damaged or gone means that the content decides. Nothing is deleted through a link.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

LIST = ".jr-autorag-files"
# What ``mkstemp`` puts between the name of a file and ".tmp" while an atomic save is not done.
HALF_SAVED = r"\.[a-z0-9_]{8}\.tmp"
_list_lock = threading.Lock()


def plain_file(path: Path) -> bool:
    """Whether this is a file in a real folder. ``path`` is two levels below the data folder, and neither level may be a link."""
    try:
        return stat.S_ISREG(path.lstat().st_mode) and _plain_folder(path.parent)
    except OSError:
        return False


def _plain_folder(folder: Path) -> bool:
    return stat.S_ISDIR(folder.lstat().st_mode) and not getattr(os.path, "isjunction", os.path.islink)(folder)


def say_what_stays(folder: Path, names: Iterable[str]) -> None:
    if names := sorted(names):
        more = f" and {len(names) - 20} more" if len(names) > 20 else ""
        logger.warning("Not deleted from %s, because this app may not have written it: %s%s", folder, ", ".join(names[:20]), more)


class OwnFiles:
    """The files of one kind in ``folder``, which lies in the data folder.

    ``names`` matches the names that this app gives there. ``wrote`` says of a name and the parsed content whether both are from this app.
    ``atomic``: the files are saved with ``_atomic_write_text``, so a save that was killed leaves a file with a longer name.
    """

    def __init__(self, folder: Path, names: re.Pattern[str], wrote: Callable[[str, Any], bool], atomic: bool = False) -> None:
        self._folder, self._names, self._wrote = folder, names, wrote
        self._list = folder.parent / LIST
        self._half = re.compile(rf"\.(?:{names.pattern}){HALF_SAVED}") if atomic else None

    def note(self, name: str) -> None:
        """Call this before the file is written. Without a note, the content decides later."""
        with _list_lock:
            try:
                if self._list.is_symlink():
                    return
                # The line break in front ends a line that was cut off.
                with os.fdopen(os.open(self._list, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600), "ab") as lines:
                    lines.write(f"\n{self._folder.name}/{name}\n".encode())
            except OSError as error:
                logger.warning("%s could not be written: %s", self._list, type(error).__name__)

    def _lines(self) -> list[str]:
        try:
            if stat.S_ISREG(self._list.lstat().st_mode):
                return [line for line in self._list.read_text(encoding="utf-8", errors="replace").split("\n") if line]
        except OSError:
            pass
        return []

    def _take_off(self, names: set[str]) -> None:
        from .persistence import _atomic_write_text

        with _list_lock:
            lines = self._lines()
            left = [line for line in dict.fromkeys(lines) if line not in names]
            if len(left) == len(lines):
                return
            try:
                _atomic_write_text(self._list, "".join(f"{line}\n" for line in left))
            except OSError as error:  # A name too many in the list is harmless: its file is gone.
                logger.warning("%s could not be written: %s", self._list, type(error).__name__)

    def _is_ours(self, path: Path, noted: set[str]) -> bool:
        if not plain_file(path):
            return False
        if self._half is not None and self._half.fullmatch(path.name):
            return True
        if self._names.fullmatch(path.name) and f"{self._folder.name}/{path.name}" in noted:
            return True
        try:
            return self._wrote(path.name, json.loads(path.read_bytes()))
        except Exception:  # It can hold anything.
            return False

    def delete(self, similar: str) -> None:
        """Delete all of them. What ``similar`` matches and stays is named in the log. Every file is tried; the first failure is raised."""
        noted, gone, stays, first = set(self._lines()), set(), [], None
        for path in self._folder.iterdir() if self._folder.is_dir() else ():
            if not self._is_ours(path, noted):
                if path.match(similar):
                    stays.append(path.name)
                continue
            try:
                path.unlink(missing_ok=True)
                gone.add(f"{self._folder.name}/{path.name}")
            except OSError as error:
                first = first or error
        # Also names whose file was never written, or is already gone.
        prefix = f"{self._folder.name}/"
        gone |= {line for line in noted if line.startswith(prefix) and not os.path.lexists(self._folder / line.removeprefix(prefix))}
        self._take_off(gone & noted)
        say_what_stays(self._folder, stays)
        if first is not None:
            raise first

    def delete_one(self, name: str) -> None:
        path = self._folder / name
        if not os.path.lexists(path):
            return
        noted = set(self._lines())
        if self._is_ours(path, noted):
            path.unlink(missing_ok=True)
            self._take_off({f"{self._folder.name}/{name}"} & noted)
        else:
            say_what_stays(self._folder, [name])

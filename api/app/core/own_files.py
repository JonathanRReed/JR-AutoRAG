"""Delete only files that this app wrote. Others may keep files in the data folder too, some with similar names.

Before a file is written, its name and a fingerprint of its content go into a list in the data folder. A file that an earlier version
wrote is in no list. It goes only if its whole name is one that this app gives and its content has exactly the fields that this app writes.
Everything else stays. A list that is damaged or gone means that the content decides. A file that is a link is never touched.

A folder of the app can be a link to another disk. Another installation may use the same place, with the same names and fields. There only
the list decides: a file goes if it still is what this installation wrote. While the disk is away, its files are marked in the list, and
the next start with the disk deletes them.
"""

from __future__ import annotations

import errno
import glob
import hashlib
import json
import logging
import os
import re
import stat
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

LIST = ".jr-autorag-files"
FOLDERS = ("artifacts", "extractions", "indexes", "rag_training_logs")
# What ``mkstemp`` puts between the name of a file and ".tmp" while an atomic save is not done.
HALF_SAVED = r"\.[a-z0-9_]{8}\.tmp"
_LINE = re.compile(r"([+-])([0-9a-f]{64}) ([^/]+)/(.+)")  # "-" marks a file that must go.
_list_lock = threading.RLock()


def plain_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def is_linked(folder: Path) -> bool:
    return folder.is_symlink() or getattr(os.path, "isjunction", os.path.islink)(folder)


def is_away(folder: Path) -> bool:
    """Whether the folder is a link to a disk that isn't there."""
    return is_linked(folder) and not folder.is_dir()


def say_what_stays(folder: Path, names: Iterable[str]) -> None:
    if names := sorted(names):
        more = f" and {len(names) - 20} more" if len(names) > 20 else ""
        logger.warning("Not deleted from %s, because this app may not have written it: %s%s", folder, ", ".join(names[:20]), more)


def _print(content: bytes | Path) -> str:
    if isinstance(content, bytes):
        return hashlib.sha256(content).hexdigest()
    with open(content, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class OwnList:
    """What this installation wrote into ``folder``, which lies in the data folder."""

    def __init__(self, folder: Path) -> None:
        from filelock import FileLock

        self._folder, self._path = folder, folder.parent / LIST
        self._lock = FileLock(f"{self._path}.lock", timeout=10)

    @contextmanager
    def alone(self) -> Iterator[None]:
        """No other thread, and no other process of this installation, changes the list meanwhile."""
        with _list_lock:
            try:
                self._lock.acquire()
            except (OSError, NotImplementedError) as error:  # Not every disk can lock. One process is still safe.
                logger.warning("%s could not be locked: %s", self._path, type(error).__name__)
            try:
                yield
            finally:
                self._lock.release()

    def note(self, name: str, content: bytes | Path) -> None:
        """Call this before the file is written, with its content or a whole copy of it.

        Without a note, the content decides later. In a linked folder nothing else tells whose the file is, so there a failure is raised.
        """
        with self.alone():
            try:
                if self._path.is_symlink():
                    raise OSError(errno.ELOOP, "The list of the app's own files is a link", str(self._path))
                # The line break in front ends a line that was cut off.
                with os.fdopen(os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600), "ab") as lines:
                    lines.write(f"\n{self._line(name, content)}\n".encode())
            except OSError as error:
                if is_linked(self._folder):
                    raise
                logger.warning("%s could not be written: %s", self._path, type(error).__name__)

    def names(self, marks: str = "+-") -> set[str]:
        return {found[4] for line in self._lines() if (found := self._mine(line)) and found[1] in marks}

    def holds(self, path: Path, marks: str = "+-", strict: bool = False) -> bool:
        """Whether this file still is what this installation wrote. ``strict``: raise if it's there and can't be read."""
        prints = {found[2] for line in self._lines() if (found := self._mine(line)) and found[4] == path.name and found[1] in marks}
        if not prints:
            return False
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                return False
            return _print(path) in prints
        except FileNotFoundError:
            return False
        except OSError:
            if strict:
                raise
            return False

    def written(self, name: str) -> None:
        """Call this after a file was replaced: only the last note about it counts."""
        with self.alone():
            last = [line for line in self._lines() if (found := self._mine(line)) and found[4] == name][-1:]
            self._change(lambda line, found: line if found[4] != name or [line] == last else None)

    def drop(self, names: Iterable[str]) -> None:
        """These files are gone."""
        gone = set(names)
        self._change(lambda line, found: None if found[4] in gone else line)

    def mark(self, names: Iterable[str] | None = None, why: str = "the disk is not connected") -> None:
        """These files, or all, can't be deleted now. ``finish_deletions`` does it at a later start."""
        marked = None if names is None else set(names)
        logger.warning("Files in %s could not be deleted: %s", self._folder, why)
        self._change(lambda line, found: f"-{line[1:]}" if marked is None or found[4] in marked else line)

    def _line(self, name: str, content: bytes | Path) -> str:
        return f"+{_print(content)} {self._folder.name}/{name}"

    def _mine(self, line: str) -> re.Match[str] | None:
        found = _LINE.fullmatch(line)
        return found if found and found[3] == self._folder.name else None

    def _lines(self) -> list[str]:
        try:
            if plain_file(self._path):
                return [line for line in self._path.read_text(encoding="utf-8", errors="replace").split("\n") if line]
        except OSError:
            pass
        return []

    def _change(self, new: Callable[[str, re.Match[str]], str | None]) -> None:
        from .persistence import _atomic_write_text

        def changed() -> list[str] | None:
            lines = self._lines()
            left = [kept for line in dict.fromkeys(lines) if (kept := new(line, found) if (found := self._mine(line)) else line)]
            return left if left != lines else None

        if changed() is None:  # Mostly so. Then no lock file is made.
            return
        with self.alone():
            if (left := changed()) is None:
                return
            try:
                _atomic_write_text(self._path, "".join(f"{line}\n" for line in left))
            except OSError as error:  # A name too many in the list is harmless: its file is gone.
                logger.warning("%s could not be written: %s", self._path, type(error).__name__)


def finish_deletions(data_dir: Path) -> None:
    """At the start: delete what could not be deleted while its disk was away. ``IndexPersistence`` does it for the index."""
    for folder in (data_dir / name for name in FOLDERS if name != "indexes"):
        own = OwnList(folder)
        done = []
        for name in own.names("-") if folder.is_dir() else ():
            try:
                if own.holds(folder / name, "-", strict=True):
                    (folder / name).unlink(missing_ok=True)
                done.append(name)
            except OSError as error:  # The next start tries again.
                logger.warning("%s could not be deleted: %s", folder / name, type(error).__name__)
        own.drop(done)


def what_is_left(data_dir: Path) -> str | None:
    """One sentence for whoever deleted documents while a disk was away."""
    if not (away := [name for name in FOLDERS if is_away(data_dir / name)]):
        return None
    return (f"The app's own files in {' and '.join(away)} couldn't be removed because that disk isn't connected; "
            "the app removes them the next time it starts with the disk.")


class OwnFiles:
    """The files of one kind in ``folder``, which lies in the data folder.

    ``names`` matches the names that this app gives there. ``documents`` gives the ids of the documents that a file was made from,
    or None if its name or its parsed content is not from this app.
    ``atomic``: the files are saved with ``_atomic_write_text``, so a save that was killed leaves a file with a longer name.
    A file that isn't in the list is read only if its name matches ``readable`` and it starts with ``begins``: someone else's can be huge.
    """

    def __init__(self, folder: Path, names: re.Pattern[str], documents: Callable[[str, Any], set[str] | None], atomic: bool = False,
                 readable: re.Pattern[str] | None = None, begins: str = "{") -> None:
        self._folder, self._names, self._documents = folder, names, documents
        self._readable, self._begins = readable or names, begins.replace("\n", os.linesep).encode()
        self._list = OwnList(folder)
        self._half = re.compile(rf"\.(.+){HALF_SAVED}", re.DOTALL) if atomic else None

    def note(self, name: str, text: str) -> None:
        self._list.note(name, text.replace("\n", os.linesep).encode())

    def take_over(self, stored: Callable[[], set[str]]) -> None:
        """At the start, in a linked folder: files of an earlier version are ours if they were made from documents stored here."""
        if not is_linked(self._folder):
            return
        noted, ids = self._list.names(), None
        try:
            for path in self._folder.iterdir():
                if path.name not in noted and (made_from := self._made_from(path)):
                    ids = stored() if ids is None else ids
                    if made_from <= ids:
                        self._list.note(path.name, path.read_bytes())
        except OSError as error:  # The next start tries again. The app works without these files.
            logger.warning("%s could not be looked through: %s", self._folder, type(error).__name__)

    def _made_from(self, path: Path) -> set[str] | None:
        if not self._readable.fullmatch(path.name) or not plain_file(path):
            return None
        try:
            with open(path, "rb") as file:
                if file.read(len(self._begins)) != self._begins:
                    return None
            return self._documents(path.name, json.loads(path.read_bytes()))
        except Exception:  # It can hold anything.
            return None

    def _is_half(self, name: str, noted: set[str]) -> bool:
        half = self._half.fullmatch(name) if self._half is not None else None
        return half is not None and (self._names.fullmatch(half[1]) is not None or half[1] in noted and self._readable.fullmatch(half[1]) is not None)

    def _is_ours(self, path: Path, noted: set[str]) -> bool:
        if is_linked(self._folder):
            return path.name in noted and self._list.holds(path, strict=True)
        if not plain_file(path):
            return False
        if self._is_half(path.name, noted):
            return True
        return bool(self._names.fullmatch(path.name)) and path.name in noted or self._made_from(path) is not None

    def delete(self, similar: str) -> None:
        """Delete all of them. What ``similar`` matches and stays is named in the log. Every file is tried; the first failure is raised."""
        if is_away(self._folder):
            self._list.mark()
            return
        noted, gone, stays, first = self._list.names(), set(), [], None
        for path in self._folder.iterdir() if self._folder.is_dir() else ():
            try:
                if not self._is_ours(path, noted):
                    if path.match(similar) or self._is_half(path.name, noted):
                        stays.append(path.name)
                    continue
                path.unlink(missing_ok=True)
                gone.add(path.name)
            except OSError as error:
                first = first or error
        # Also names whose file was never written, or is already gone.
        self._list.drop(gone | {name for name in noted if not os.path.lexists(self._folder / name)})
        say_what_stays(self._folder, stays)
        if first is not None:
            raise first

    def delete_one(self, name: str) -> None:
        path = self._folder / name
        if is_away(self._folder):
            self._list.mark({name})
            return
        if self._half is not None:  # The name has the document's id, so what a killed save left of it is ours in any folder.
            for half in self._folder.glob(f".{glob.escape(name)}.*.tmp"):
                if re.fullmatch(re.escape(f".{name}") + HALF_SAVED, half.name) and plain_file(half):
                    half.unlink(missing_ok=True)
        if os.path.lexists(path):
            if self._is_ours(path, self._list.names()):
                path.unlink(missing_ok=True)
                self._list.drop({name})
            else:
                say_what_stays(self._folder, [name])

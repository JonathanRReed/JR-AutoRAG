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
_ANY = "0" * 64  # Instead of a fingerprint: a half-written file. Its name was new, so the name alone tells whose it is.
_list_lock = threading.RLock()
_WAIT = 60.0  # Seconds. Another process can be saving a large index to a slow disk.


def plain_file(path: Path, strict: bool = False) -> bool:
    """``strict``: raise if the folder doesn't let us see. Whoever deletes must not take that for a file that is gone."""
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        if strict:
            raise
        return False


def is_gone(path: Path) -> bool:
    """Whether nothing is there, for sure."""
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        pass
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
        self._lock = FileLock(f"{self._path}.lock", timeout=_WAIT)

    @contextmanager
    def alone(self) -> Iterator[bool]:
        """No other thread, and no other process of this installation, changes the list meanwhile. False if this disk can't lock.

        Raises ``TimeoutError`` when another process doesn't let go. Then nothing may be changed.
        """
        with _list_lock:
            try:
                self._lock.acquire()
            except TimeoutError:
                raise
            except (OSError, NotImplementedError) as error:  # Not every disk can lock. One process is still safe.
                logger.warning("%s could not be locked: %s", self._path, type(error).__name__)
            try:
                yield self._lock.is_locked
            finally:
                self._lock.release()

    @contextmanager
    def saving(self) -> Iterator[Callable[[str], None] | None]:
        """Around an atomic save, which calls this with the name of its half-written file. A stop then leaves nothing unknown in a linked folder."""
        if not is_linked(self._folder):
            yield None
            return
        begun: list[str] = []

        def begin(name: str) -> None:
            begun.append(name)
            self._add(name, _ANY)

        with self.alone():
            try:
                yield begin
            finally:
                self.drop(name for name in begun if is_gone(self._folder / name))

    def remove_half_written(self) -> None:
        """At the start: what a save left that was killed. Nobody is saving while this holds the lock."""
        if not (names := {name for name in self.names() if name.endswith(".tmp")}):
            return
        try:
            with self.alone() as locked:
                for name in names if locked else ():
                    try:
                        if plain_file(self._folder / name, strict=True):
                            (self._folder / name).unlink(missing_ok=True)
                        self.drop([name])
                    except OSError as error:  # The next start tries again.
                        logger.warning("%s could not be deleted: %s", self._folder / name, type(error).__name__)
        except TimeoutError:  # Somebody is saving. The next start tries again.
            logger.warning("Half-written files in %s were not deleted: another process is saving", self._folder)

    def note(self, name: str, content: bytes | Path) -> None:
        """Call this before the file is written, with its content or a whole copy of it.

        Without a note, the content decides later. In a linked folder nothing else tells whose the file is, so there a failure is raised.
        """
        self._add(name, _print(content))

    def _add(self, name: str, print_: str) -> None:
        try:
            with self.alone():
                if self._path.is_symlink():
                    raise OSError(errno.ELOOP, "The list of the app's own files is a link", str(self._path))
                # The line break in front ends a line that was cut off.
                with os.fdopen(os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600), "ab") as lines:
                    lines.write(f"\n+{print_} {self._folder.name}/{name}\n".encode())
        except OSError as error:
            if is_linked(self._folder):
                raise
            logger.warning("%s could not be written: %s", self._path, type(error).__name__)

    def prints(self, marks: str = "+-") -> dict[str, set[str]]:
        """The names in the list with their fingerprints. For many files, read this once and give it to ``holds``."""
        prints: dict[str, set[str]] = {}
        for line in self._lines():
            if (found := self._mine(line)) and found[1] in marks:
                prints.setdefault(found[4], set()).add(found[2])
        return prints

    def names(self, marks: str = "+-") -> set[str]:
        return set(self.prints(marks))

    def holds(self, path: Path, marks: str = "+-", strict: bool = False, noted: dict[str, set[str]] | None = None) -> bool:
        """Whether this file still is what this installation wrote. ``strict``: raise if it's there, or the list, and can't be read."""
        try:
            prints = (self.prints(marks) if noted is None else noted).get(path.name)
            if not prints:
                return False
            if not stat.S_ISREG(path.lstat().st_mode):
                return False
            return _ANY in prints or _print(path) in prints
        except FileNotFoundError:
            return False
        except OSError:
            if strict:
                raise
            return False

    def written(self, name: str) -> None:
        """Call this after a file was replaced: only the last note about it counts."""
        def last(lines: list[str]) -> Callable[[str, re.Match[str]], str | None]:
            newest = [line for line in lines if (found := self._mine(line)) and found[4] == name][-1:]
            return lambda line, found: line if found[4] != name or [line] == newest else None

        self._change(last)

    def drop(self, names: Iterable[str]) -> None:
        """These files are gone."""
        gone = set(names)
        self._change(lambda _: lambda line, found: None if found[4] in gone else line)

    def drop_gone(self) -> None:
        """Take off all names without a file. Under the lock, because a name comes into the list before its file is there."""
        self._change(lambda _: lambda line, found: None if is_gone(self._folder / found[4]) else line)

    def mark(self, names: Iterable[str] | None = None, why: str = "the disk is not connected") -> None:
        """These files, or all, can't be deleted now. ``finish_deletions`` does it at a later start. Raises if that can't be written down."""
        marked = None if names is None else set(names)
        logger.warning("Files in %s could not be deleted: %s", self._folder, why)
        self._change(lambda _: lambda line, found: f"-{line[1:]}" if marked is None or found[4] in marked else line, strict=True)

    def _mine(self, line: str) -> re.Match[str] | None:
        found = _LINE.fullmatch(line)
        return found if found and found[3] == self._folder.name else None

    def _lines(self) -> list[str]:
        """Raises if the list of a linked folder can't be read: nothing else tells what in there is ours."""
        try:
            if plain_file(self._path, strict=True):
                return [line for line in self._path.read_text(encoding="utf-8", errors="replace").split("\n") if line]
        except OSError:
            if is_linked(self._folder):
                raise
        return []

    def _change(self, rule: Callable[[list[str]], Callable[[str, re.Match[str]], str | None]], strict: bool = False) -> None:
        """``rule`` gets all lines and gives what becomes of each. It's asked again under the lock."""
        from .persistence import _atomic_write_text

        def changed() -> list[str] | None:
            lines = self._lines()
            new = rule(lines)
            left = [kept for line in dict.fromkeys(lines) if (kept := new(line, found) if (found := self._mine(line)) else line)]
            return left if left != lines else None

        try:
            if changed() is None:  # Mostly so. Then no lock file is made.
                return
            with self.alone():
                if (left := changed()) is not None:
                    _atomic_write_text(self._path, "".join(f"{line}\n" for line in left))
        except OSError as error:
            if strict:
                raise
            # A name too many in the list is harmless: its file is gone.
            logger.warning("%s could not be changed: %s", self._path, type(error).__name__)


def finish_deletions(data_dir: Path) -> None:
    """At the start: delete what could not be deleted while its disk was away. ``IndexPersistence`` does it for the index."""
    for folder in (data_dir / name for name in FOLDERS):
        own, done = OwnList(folder), []
        try:
            noted = own.prints("-")
        except OSError as error:  # The next start tries again. Until then, every delete says that it failed.
            logger.warning("The list of the app's own files could not be read: %s", type(error).__name__)
            return
        if folder.is_dir():
            own.remove_half_written()
        for name in noted if folder.is_dir() and folder.name != "indexes" else ():
            try:
                if own.holds(folder / name, strict=True, noted=noted):
                    (folder / name).unlink(missing_ok=True)
                done.append(name)
            except OSError as error:  # The next start tries again.
                logger.warning("%s could not be deleted: %s", folder / name, type(error).__name__)
        own.drop(done)


def not_deleted(container: Any) -> dict[str, str]:
    """After documents were deleted: what stayed of the app's files, for the person and for the audit entry. Mostly nothing."""
    from .decision_logger import get_decision_logger

    if (data_dir := getattr(container, "data_dir", None)) is None:
        return {}
    left = []
    if away := [name for name in FOLDERS if is_away(data_dir / name)]:
        left.append(f"The app's own files in {' and '.join(away)} couldn't be removed because that disk isn't connected; "
                    "the app removes those in its list the next time it starts with the disk. "
                    "Files of earlier versions are not in the list and can stay there, so look there yourself.")
    if marked := [name for name in FOLDERS if name not in away and OwnList(data_dir / name).names("-")]:
        left.append(f"Some of the app's own files in {' and '.join(marked)} couldn't be removed; the app tries again the next time it starts.")
    if logs := get_decision_logger().what_stays():
        left.append(logs)
    return {"not_deleted": " ".join(left)} if left else {}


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
        self._readable = readable or names
        self._begins = (begins.encode(), begins.replace("\n", "\r\n").encode())  # The folder can come from a computer with Windows.
        self._list = OwnList(folder)
        self._half = re.compile(rf"\.(.+){HALF_SAVED}", re.DOTALL) if atomic else None

    def note(self, name: str, text: str) -> None:
        self._list.note(name, text.replace("\n", os.linesep).encode())

    @contextmanager
    def saving(self, name: str, text: str) -> Iterator[Callable[[str], None] | None]:
        """Around the atomic save of this text."""
        with self._list.saving() as begin:
            self.note(name, text)
            yield begin

    def take_over(self, stored: Callable[[], set[str]]) -> None:
        """At the start, in a linked folder: files of an earlier version are ours if they were made from documents stored here."""
        if not is_linked(self._folder):
            return
        ids = None
        try:
            noted = self._list.names()
            for path in self._folder.iterdir():
                if path.name not in noted and (made_from := self._made_from(path)):
                    ids = stored() if ids is None else ids
                    if made_from <= ids:
                        self._list.note(path.name, path.read_bytes())
        except OSError as error:  # The next start tries again. The app works without these files.
            logger.warning("%s could not be looked through: %s", self._folder, type(error).__name__)

    def _made_from(self, path: Path, strict: bool = False) -> set[str] | None:
        """``strict``: raise if it can't be read."""
        if not self._readable.fullmatch(path.name) or not plain_file(path):
            return None
        try:
            with open(path, "rb") as file:
                if not file.read(len(self._begins[1])).startswith(self._begins):
                    return None
            return self._documents(path.name, json.loads(path.read_bytes()))
        except Exception as error:  # It can hold anything.
            if strict and isinstance(error, OSError) and not is_gone(path):
                raise
            return None

    def _is_half(self, name: str, noted: dict[str, set[str]]) -> bool:
        half = self._half.fullmatch(name) if self._half is not None else None
        return half is not None and (self._names.fullmatch(half[1]) is not None or half[1] in noted and self._readable.fullmatch(half[1]) is not None)

    def _is_ours(self, path: Path, noted: dict[str, set[str]], asked: bool = False) -> bool:
        """Raises if the app gives such a name, or ``asked`` for this very file, and it can't be read."""
        if is_linked(self._folder):
            return self._list.holds(path, strict=True, noted=noted)
        if not plain_file(path, strict=True):
            return False
        if self._is_half(path.name, noted):
            return True
        named = self._names.fullmatch(path.name) is not None
        return named and path.name in noted or self._made_from(path, strict=asked or named or path.name in noted) is not None

    def delete(self, similar: str, before: float | None = None) -> None:
        """Delete all of them, or those last written before that time. What ``similar`` matches and stays is named in the log.

        Every file is tried; the first failure is raised.
        """
        if is_away(self._folder):
            self._list.mark()
            return
        noted, stays, first = self._list.prints(), [], None
        for path in self._folder.iterdir() if self._folder.is_dir() else ():
            try:
                if not self._is_ours(path, noted):
                    if path.match(similar) or self._is_half(path.name, noted):
                        stays.append(path.name)
                    continue
                if before is not None and path.lstat().st_mtime >= before:
                    continue
                path.unlink(missing_ok=True)
            except FileNotFoundError:  # The save it belongs to has just ended.
                continue
            except OSError as error:
                first = first or error
        self._list.drop_gone()
        say_what_stays(self._folder, stays)
        if first is not None:
            raise first

    def delete_one(self, name: str) -> None:
        path = self._folder / name
        if is_away(self._folder):
            self._list.mark({name})
            return
        if self._half is not None:  # What a killed save left of it. Another installation can have a document with the same id.
            noted = self._list.names() if is_linked(self._folder) else None
            half_name = re.compile(re.escape(f".{name}") + HALF_SAVED)
            for half in self._folder.iterdir() if self._folder.is_dir() else ():
                if half_name.fullmatch(half.name) and (noted is None or half.name in noted) and plain_file(half, strict=True):
                    half.unlink(missing_ok=True)
                    self._list.drop([half.name])
        if not is_gone(path):
            if self._is_ours(path, self._list.prints(), asked=True):
                path.unlink(missing_ok=True)
                self._list.drop({name})
            else:
                say_what_stays(self._folder, [name])

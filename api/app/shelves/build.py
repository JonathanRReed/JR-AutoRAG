"""Make a shelf from a folder, and bring it up to date again. Both are the same: an empty shelf just has everything to read.

The files are read by several processes at once. What they give is published in batches, so people can search meanwhile, and a
run that was stopped goes on behind its last batch.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
from bisect import bisect_left
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import tantivy
from filelock import Timeout

from ..core.folder_watcher import _is_ignored_name
from ..core.source_screening import screening_rules
from ..core.words import words
from ..agent.contract import without_controls
from . import findings, models, scanning
from .reading import AGAIN, EMPTY, FAILED, FINE, HELD, MARKDOWN, PART, READY, SCAN, TYPES, WAITING, WITHHELD, Reading, failed, sha256_of, unpack, worth_another_try
from .store import NAMES, SCANS, SCHEMAS, VECTORS, WORDS, Files, Shelf, ShelfError, Snapshot, Words, files_of, key, link, pages_to_scan, rules_of, write_batch

if TYPE_CHECKING:
    from .encode import Encoder

Say = Callable[[str], None]

_BATCH_BYTES = 150_000_000  # Of text.
_BATCH_SECONDS = 60.0
_LONGEST_BATCH = 600.0
_FIRST_BATCH = 2.0  # As you go: something to search within seconds.
_NAMES_AT_ONCE = 2000
_FILES_AT_ONCE = 10_000
_LONG = 1_000_000
_NAMES = {scanning.CAREFUL: "Darkline", scanning.QUICK: "Tesseract"}
_MOST_VERSIONS = 5  # Of a text that citations are still good for.
_FAILED_IN_A_ROW = 20  # So many pages that can't be read, and the others of that file wait for the next run as well.
_FEW = 100  # So many files get their vectors at once when a person releases one. More wait for the next update.
_EXCERPTS_IN_A_BATCH = 200_000  # Each takes 0.8 KB of memory until it's on the shelf.
_CLEAN_ABOVE = 0.1  # An update rewrites what is left of old batches when this share of the text on the shelf is of no use any more.
_CLEAN_AFTER = 86_400.0  # Or when something was removed longer ago than this.
_EMPTY = {"generation": 0, "words": None, "names": None, "batches": [], "next_file": 1, "next_row": 0,
          "vectors": None,
          "scans": "",  # The way in which pages that are pictures are to be read, if they are.
          "languages": "",  # In which Tesseract reads them.
          "kinds": [],  # How pages on this shelf were read or tried, see ``kind_of``.
          "looked": True,  # Whether all PDFs were read by a version that sees pictures on pages with text.
          "edges_from": 0,  # The first file whose words around the ends of its passages have to be indexed again. 0: none.
          "alive": {"passages": 0, "words": 0},  # What answers are made of, so that no score depends on a file that is gone.
          "gone": [],  # Files that no answer may use, although the index still holds them.
          "withdrawn": 0,  # Counts how often a file was taken out of the answers. Then a reader begins anew.
          "removed": {},  # By hand, with their size and SHA-256.
          "released": {},  # Files that screening holds and a person has released, and those whose release has ended, see ``release``.
          "changed": [],  # Files that are different on the disk by now.
          "dead": 0, "dead_since": None,  # Passages that are only on the disk, and since when something is.
          "run": {}}


class Reader:
    """One process that reads files, or does other work on them. It is started again when it ends."""

    def __init__(self, module: str, settings: dict[str, str]) -> None:
        self._module, self._settings = module, settings
        self._process: subprocess.Popen[bytes] | None = None

    def _start(self) -> subprocess.Popen[bytes]:
        api = str(Path(__file__).resolve().parents[2])
        paths = os.pathsep.join([api, *filter(None, [os.environ.get("PYTHONPATH")])])
        process = subprocess.Popen([sys.executable, "-P", "-m", self._module], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   env={**os.environ, **self._settings, "PYTHONPATH": paths}, start_new_session=True)
        assert process.stdout is not None
        if process.stdout.readline() != b"ready\n":
            process.wait()
            raise ShelfError("reader_failed", f"The process {self._module} could not start.", "Its message stands above.")
        return process

    def ask(self, job: dict[str, Any]) -> bytes:
        """The result, or nothing when the process ended over it."""
        self._process = self._process or self._start()
        jobs, results = self._process.stdin, self._process.stdout
        assert jobs is not None and results is not None
        try:
            jobs.write(json.dumps(job).encode() + b"\n")
            jobs.flush()
            head = results.read(8)
            size, = struct.unpack("<Q", head)
            data = results.read(size)
            if len(data) == size:
                return data
        except (OSError, struct.error):
            pass
        self.close()
        return b""

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            self._process = None


class Readers:
    """Several of them, with what is still to be done. The jobs at the front go first."""

    def __init__(self, count: int, module: str = "app.shelves.reading", settings: dict[str, str] | None = None) -> None:
        self.count = count
        self._jobs: deque[dict[str, Any]] = deque()
        self._front: deque[dict[str, Any]] = deque()
        self._some = threading.Condition()
        self._done: queue.Queue[tuple[dict[str, Any], bytes | Exception]] = queue.Queue(count * 2)
        self.open = 0  # Jobs without a result.
        self._ended = False
        self._readers = [Reader(module, settings or {}) for _ in range(count)]
        self._threads = [threading.Thread(target=self._work, args=(reader,), daemon=True) for reader in self._readers]
        for thread in self._threads:
            thread.start()

    def _work(self, reader: Reader) -> None:
        while True:
            with self._some:
                while not (self._front or self._jobs or self._ended):
                    self._some.wait()
                if self._ended:
                    return
                job = (self._front or self._jobs).popleft()
                if job.get("taken"):  # It was at the front before.
                    continue
                job["taken"] = True
            result: bytes | Exception
            try:
                result = reader.ask({name: value for name, value in job.items() if name not in ("taken", "entry")})
            except Exception as error:
                result = error
            self._done.put((job, result))

    def add(self, jobs: list[dict[str, Any]]) -> None:
        with self._some:
            self._jobs.extend(jobs)
            self.open += len(jobs)
            self._some.notify_all()

    def prefer(self, jobs: Iterable[dict[str, Any]]) -> None:
        """Do these before the others. They have been added already."""
        with self._some:
            self._front.extend(jobs)

    def results(self, wait: float) -> tuple[dict[str, Any], bytes] | None:
        """The next result, or None when there was none for so long."""
        try:
            job, result = self._done.get(timeout=wait)
        except queue.Empty:
            return None
        self.open -= 1
        if isinstance(result, Exception):
            raise result
        return job, result

    def close(self) -> None:
        with self._some:
            self._ended = True
            self._some.notify_all()
        for reader in self._readers:
            if (process := reader._process) is not None:
                process.kill()
        while any(thread.is_alive() for thread in self._threads):
            try:
                self._done.get(timeout=0.05)
            except queue.Empty:
                pass
        for reader in self._readers:
            reader.close()


# What is in the folder


class Found:
    __slots__ = ("path", "mtime", "size")

    def __init__(self, path: str, mtime: int, size: int) -> None:
        self.path, self.mtime, self.size = path, mtime, size


def type_of(path: str) -> str:
    return PurePosixPath(path).suffix.lower().lstrip(".")


def _is_shelf(names: set[str]) -> bool:
    return {"shelf.json", "secret"} <= names


def look(root: Path, but: Path) -> tuple[list[Found], Counter[str], list[str]]:
    """The files that can be read, how many others there are by their ending, and the folders that could not be opened."""
    files, others, closed = [], Counter[str](), []
    folders = [""]
    while folders:
        folder = folders.pop()
        try:
            with os.scandir(root / folder) as found:
                entries = list(found)
            if _is_shelf({entry.name for entry in entries}):
                continue  # Another shelf has the names and the text of files that this one may not show.
            for entry in entries:
                if _is_ignored_name(entry.name):
                    continue
                path = folder + entry.name
                if entry.is_dir(follow_symlinks=False):
                    if Path(entry.path) != but:
                        folders.append(path + "/")
                elif entry.is_file(follow_symlinks=False):
                    if (kind := type_of(path)) in TYPES:
                        info = entry.stat(follow_symlinks=False)
                        files.append(Found(path, info.st_mtime_ns, info.st_size))
                    else:
                        others[kind if len(kind) <= 5 and kind.isascii() and kind.isalnum() else "other"] += 1
        except OSError:
            closed.append(folder)
    files.sort(key=lambda one: one.path)
    return files, others, closed


def name_entry(number: int, facts: dict[str, Any]) -> tantivy.Document:
    entry = tantivy.Document()
    entry.add_unsigned("file", number)
    entry.add_unsigned("day", facts["day"])
    entry.add_text("words", " ".join(words(f"{facts['path']} {facts['title']}")))
    for field in ("id", "cite", "state", "type"):
        entry.add_text(field, facts[field])
    entry.add_text("path", key(facts["path"]))
    if pages_to_scan(facts) and facts["state"] not in (WITHHELD, FAILED):
        entry.add_text("scanned", "yes")
    elif facts.get("unread_pages"):
        entry.add_text("scanned", "lost")
    if facts.get("pictures") and facts["state"] not in (WITHHELD, FAILED):
        for mark in ("tried", *facts["pictures"]["kinds"]):
            entry.add_text("scanned", mark)
    if facts.get("left_out"):
        entry.add_text("scanned", "part")
    called = {key(name) for name in (PurePosixPath(facts["path"]).name, facts["title"]) if name}
    for name in sorted(called):
        entry.add_text("called", name)
    return entry


def word_entries(facts: dict[str, Any], number: int, first_row: int, held: list[str], edges: list[str]) -> Iterator[tantivy.Document]:
    for row, (one, edge) in enumerate(zip(held, edges, strict=True), first_row):
        entry = tantivy.Document()
        entry.add_unsigned("row", row)
        entry.add_unsigned("file", number)
        entry.add_unsigned("day", facts["day"])
        entry.add_text("type", facts["type"])
        entry.add_text("words", one)
        if edge:
            entry.add_text("edge", edge)
        yield entry


_NOT_STORED = ("found", "name", "places", "headings", "scans", "readers", "hash_headings", "phrases")


class _Pictures:
    """A file whose pages are being read from their pictures. What was read is kept in ``path`` until the file is complete."""

    def __init__(self, facts: dict[str, Any], one: Found, path: Path, pages: list[int], *, wanted: str, failed: set[int]) -> None:
        """``failed``: the pages that this run has tried already."""
        self.facts, self.one, self.path, self.wanted, self.failed = facts, one, path, wanted, failed
        self.done = failed | {number for number, seen in scanning.kept(path).items() if not seen.waits and scanning.fits(seen.kind, wanted)}
        self.begun = self.removed = False
        self.todo: deque[int] = deque()
        self.open = self.failed_on_end = 0
        self.add(pages)

    def add(self, pages: Iterable[int]) -> None:
        self.todo.extend(number for number in pages if number not in self.done)

    def begin(self, before: dict[int, scanning.Seen]) -> None:
        """What a run that broke off wrote last can be half a line. ``before`` stays for the pages that are not read again."""
        self.begun = True
        with open(os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600), "r+b") as file:
            file.truncate(file.read().rfind(b"\n") + 1)
        have = scanning.kept(self.path)
        with self.path.open("a", encoding="utf-8") as file:
            file.writelines(json.dumps([number, seen]) + "\n" for number, seen in before.items() if number not in have)

    def keep(self, number: int, data: bytes) -> str:
        """Gives why the page could not be read, or nothing. Without its place on the disk, the file was removed from the shelf."""
        try:
            seen = scanning.seen_of(json.loads(data))
        except (ValueError, TypeError):
            seen = scanning.Seen(reason=scanning.STOPPED)
        way, _, languages = self.wanted.partition(" ")
        by_darkline = seen.reader == scanning.DARKLINE
        seen = seen._replace(asked=way if by_darkline else self.wanted, language=languages if seen.reader and not by_darkline else "", tries=0)
        self.done.add(number)
        try:
            with open(os.open(self.path, os.O_WRONLY | os.O_APPEND), "a", encoding="utf-8") as file:
                file.write(json.dumps([number, seen]) + "\n")
        except FileNotFoundError:
            self.removed = True
            self.todo.clear()
        self.failed_on_end = self.failed_on_end + 1 if seen.failed else 0
        if not seen.failed:
            return ""
        self.failed.add(number)
        return seen.reason

    def leave_out(self, reason: str) -> None:
        """Count the other pages as tried."""
        while self.todo:
            self.keep(self.todo.popleft(), json.dumps(scanning.Seen(reason=reason)).encode())
        self.failed_on_end = 0


class Builder:
    """The one process that may change the shelf. ``remove_file`` works beside it."""

    def __init__(self, shelf: Shelf, *, readers: int = 0, as_you_go: bool = False, scans: str | None = None, say: Say = lambda _: None) -> None:
        """``scans``: the way to read pages that are pictures, or an empty text for not at all. Without it that stays as it was."""
        self.shelf, self._say, self._as_you_go, self._scans = shelf, say, as_you_go, scans
        self._count = readers or os.cpu_count() or 1
        self._lock = shelf.builder_lock()
        self._desk = shelf.folder / "building"

    def __enter__(self) -> Builder:
        try:
            self._lock.acquire(timeout=0)
        except Timeout:
            raise ShelfError("already_building", f"The shelf {self.shelf.name} is being built right now.",
                             "Wait for that run, or stop it.") from None
        try:
            with self.shelf.publish_lock():
                if (current := self.shelf.read_current()) is None and any((self.shelf.folder / "text").iterdir()):
                    self.shelf.begin()  # Its state was lost, and somebody may still have it open.
                self.shelf.sweep()
            self._current = current or {**_EMPTY, "build": self.shelf.build}
            if self._scans is not None:
                self._current["scans"] = self._scans
            if self._scans or not self._current.get("languages"):
                self._current["languages"] = scanning.chosen_languages()
            self._set_up()
        except BaseException:
            self._lock.release()
            raise
        self._readers = Readers(self._count)
        self._encoder = self._start_encoder()
        self._encoded = time.monotonic()
        self._wanted = self.shelf.folder / "wanted"
        if self._as_you_go:
            self._wanted.mkdir(exist_ok=True, mode=0o700)
        self._batch: list[tuple[dict[str, Any], Reading | None]] = []
        self._replaced: list[int] = []  # Numbers of files that are gone with the next batch.
        self._new_rows = self._new_bytes = 0
        self._began = self._published = self._told = time.monotonic()
        self._run: dict[str, Any] = self._current["run"] or {}
        self._dead = False  # Something on the disk is of no use any more.
        self._withdrawn: set[int] = set()  # Files that were taken off the totals before they are replaced.
        self._changed: set[int] = set()
        self._released = findings.decisions(self._current)
        self._ended: dict[str, tuple[str, str]] = {}  # Releases that don't hold any more, by their mark, and why.
        self._screening, self._masking = screening_rules(), self.shelf.masks
        self._folders: dict[str, list[str]] = {}
        self._failed: dict[str, set[int]] = {}  # Pages of a file whose picture this run could not read.
        return self

    def __exit__(self, *_: Any) -> None:
        self._readers.close()
        if self._encoder:
            self._encoder.close()
        self._writers.clear()
        shutil.rmtree(self._desk, ignore_errors=True)
        shutil.rmtree(self._wanted, ignore_errors=True)
        self._lock.release()

    def _set_up(self) -> None:
        """A copy of the word indexes to work on, made of links. What another run left there is thrown away."""
        shutil.rmtree(self._desk, ignore_errors=True)
        self._writers: dict[str, tantivy.IndexWriter] = {}
        for kind, memory, threads in ((WORDS, 240_000_000, min(4, self._count)), (NAMES, 60_000_000, 1)):
            desk = self._desk / kind
            desk.mkdir(parents=True, mode=0o700)
            if meta := self._current[kind]:
                for name in files_of(meta):
                    link(self.shelf.folder / kind / name, desk / name)
                (desk / "meta.json").write_text(json.dumps(meta))
            index = tantivy.Index.open(str(desk)) if meta else tantivy.Index(SCHEMAS[kind], str(desk))
            self._writers[kind] = index.writer(memory, threads)

    # Which files

    def update(self, *, reread_office: bool = False) -> dict[str, int]:
        """Read what is new or changed, and drop what was deleted."""
        self._count_vectors()
        self._mask_again()
        self._screen_again()
        self._edges_again()
        root = self.shelf.root
        if not root.is_dir():
            raise ShelfError("folder_missing", f"The folder {root} is not there.",
                             "Nothing was changed. Connect the disk or the share, then try again.")
        self._say(f"Looking at {root} ...")
        self._mark(listing=True)
        found, others, closed = look(root, self.shelf.folder)
        self._released = findings.decisions(self.shelf.read_current() or self._current)
        known = self._known()
        place = [(info := root.stat()).st_dev, info.st_ino]
        if known and not found and self._run.get("place") != place or "" in closed:  # Else it's the same folder, and it was emptied.
            self._mark(listing=self._current.get("listing", False))
            raise ShelfError("folder_empty", f"There is nothing to read in {root}, but the shelf holds {len(known)} files.",
                             "Nothing was changed. If the files are really gone, delete the folder of the shelf.")
        counts = Counter[str](new=0, changed=0, deleted=0, unchanged=0)
        new, jobs = [], []
        by_id = {}
        removed = self._current["removed"]
        again_for_pictures = self._with_little_text()
        office_files = 0
        for one in found:
            one_id = self.shelf.id_of(one.path)
            by_id[one_id] = one
            before = known.get(one_id)
            same = before is not None and before[1:3] == (one.mtime, one.size)
            if one_id in removed or not same and self._was_removed(one):
                continue
            known.pop(one_id, None)
            if before is None:
                counts["new"] += 1
                new.append((one, one_id))
                continue
            number, _, _, state, again, mark = before
            if not same:
                counts["changed"] += 1
                self._changed.add(number)
            elif reread_office and type_of(one.path) in {"docx", "pptx", "doc", "ppt"}:
                office_files += 1
                counts["reread"] += 1
            elif state in (WAITING, PART) or again or mark != self._release_of(one_id) and (mark or state == WITHHELD):
                counts["new"] += 1
            else:
                counts["unchanged"] += 1
                if number not in again_for_pictures:
                    continue
            jobs.append(self._job(one, one_id, number, first=self._as_you_go and state == WAITING))
        if reread_office:
            self._say(f"Reading {office_files} Word and PowerPoint files again." if office_files != 1
                      else "Reading 1 Word or PowerPoint file again.")
        out_of_reach = {self._folder(folder)[-1] for folder in closed}
        for number, *_ in known.values():
            if out_of_reach and out_of_reach & set(self._seen.file(number)["above"]):
                continue  # Its folder can't be opened now, which doesn't say that the file is gone.
            counts["deleted"] += 1
            self._replaced.append(number)
        self._dead = self._dead or bool(counts["changed"] or counts["deleted"])
        self._run = {"others": dict(sorted(others.items())), "closed_folders": len(closed), "listed": len(found), "place": place,
                     "page_seconds": self._run.get("page_seconds")}
        if self._replaced or self._changed:
            self._publish()
        jobs += self._list(new)
        self._mark(listing=False)
        self._read(jobs)
        self._read_decided(by_id)
        self._current["looked"] = True
        self._mark(listing=False)
        self._finish()
        self._read_pictures(by_id)
        return dict(counts)

    def _finish(self) -> None:
        self._publish()
        self._tidy()
        self._end()
        self._finish_vectors()

    def _mark(self, *, listing: bool) -> None:
        """Say whether files may be missing from the list. The results stay as they are, and so do their cursors."""
        with self.shelf.publish_lock():
            if now := self.shelf.read_current():
                run = {name: value for name, value in now["run"].items() if name != "stopped"}
                self.shelf.swap({**now, "run": run, "listing": listing, **{name: self._current.get(name, _EMPTY[name]) for name in ("scans", "languages")},
                                 "looked": self._current.get("looked", False)})

    def _with_little_text(self) -> set[int]:
        """PDFs that a version read which didn't look for pictures on pages with text. Only those with little text on a page can have some."""
        if self._current.get("looked") or not self._current["generation"]:
            return set()
        seen = self._seen
        numbers = [number for number in seen.find("state", READY) if (facts := seen.file(number))["type"] == "pdf" and "to_scan" not in facts]
        found = set()
        for part, data in self._over_texts(seen, numbers, "little", lambda number: seen.batch_of(number).more(number, "places")):
            found |= {number for number, little in zip(part, json.loads(data) if data else [True] * len(part), strict=True) if little}
        if found:
            self._say(f"{len(found)} PDFs have pages with little text, and an older version of the app didn't look for pictures there. Reading them again ...")
        return found

    def _was_removed(self, one: Found) -> bool:
        """Whether this is a file that was taken out by hand, under another name. One that can't be read now stays out as well."""
        if not any(size == one.size for size, _ in self._current["removed"].values()):
            return False
        try:
            found = sha256_of(self.shelf.root / one.path)
        except OSError:
            return True
        return any(found == sha256 for _, sha256 in self._current["removed"].values())

    def _known(self) -> dict[str, tuple[int, int, int, str, bool, str | None]]:
        if not self._current["generation"]:
            return {}
        seen = self._seen = self.shelf.snapshot()
        known = {}
        for number in seen.alive(tantivy.Query.all_query()):
            facts = seen.file(number)
            known[facts["id"]] = (number, facts["mtime"], facts["size"], facts["state"], worth_another_try(facts.get("reason", "")), facts.get("released"))
        return known

    def _folder(self, folder: str) -> list[str]:
        """Names for this folder, which ends in a stroke, and all above it. The path itself may hold personal data."""
        if folder not in self._folders:
            above = self._folder(folder[:folder.rfind("/", 0, -1) + 1]) if folder else []
            self._folders[folder] = [*above, self.shelf.seal.of("folder", folder)[:12]] if folder else []
        return self._folders[folder]

    def _job(self, one: Found, one_id: str, number: int, *, first: bool) -> dict[str, Any]:
        path = os.fsencode(self.shelf.root / one.path).hex()
        released = self._release_of(one_id) is not None  # Then its first pages alone say nothing.
        return {"do": "read", "path": path, "name": _readable(one.path), "type": type_of(one.path), "redact": self.shelf.redacts,
                "first": first and type_of(one.path) == "pdf" and not released, "released": released, "entry": (one, one_id, number)}

    def _facts(self, one: Found, one_id: str, shown: str) -> dict[str, Any]:
        return {"id": one_id, "cite": self.shelf.seal.document(one_id), "path": without_controls(shown), "title": "", "type": type_of(one.path),
                "day": int(datetime.fromtimestamp(one.mtime / 1e9, UTC).strftime("%Y%m%d")), "mtime": one.mtime, "size": one.size,
                "above": self._folder(one.path[:one.path.rfind("/") + 1])}

    def _list(self, new: list[tuple[Found, str]]) -> list[dict[str, Any]]:
        """Put the names of new files on the shelf before their text."""
        parts = [new[at:at + _NAMES_AT_ONCE] for at in range(0, len(new), _NAMES_AT_ONCE)]
        self._readers.add([{"do": "names", "names": [_readable(one.path) for one, _ in part], "redact": self.shelf.redacts, "entry": part}
                           for part in parts])
        jobs = []
        while self._readers.open:
            if (got := self._readers.results(1)) is None:
                continue
            job, data = got
            names, held = json.loads(data) if data else ([f"file {one_id[:8]}" for _, one_id in job["entry"]], [])
            for place, ((one, one_id), shown) in enumerate(zip(job["entry"], names, strict=True)):
                facts = {**self._facts(one, one_id, shown), "state": WITHHELD if place in held else WAITING}
                number = self._put(facts, None)
                if place not in held or self._release_of(one_id):
                    jobs.append(self._job(one, one_id, number, first=self._as_you_go))
        jobs.sort(key=lambda job: -job["entry"][0].mtime if self._as_you_go else job["entry"][2])
        if self._as_you_go:  # Then the long ones that can't be read in part.
            jobs.sort(key=lambda job: not job["first"] and job["entry"][0].size > _LONG)
        if new:
            self._publish()
        return jobs

    # Files that a person has decided about

    def _release_of(self, one_id: str) -> str | None:
        """That of the release of this file, when there is one that hasn't ended."""
        return self._released.get(one_id, {}).get("mark")

    def _let_through(self, one_id: str, result: Reading) -> Reading:
        """The same result, but without its text when screening holds it and the release isn't for exactly this."""
        about = result.about
        if (found := about.get("found")) is None or about["state"] == WITHHELD:
            return result
        release = self._released[one_id]
        if why := findings.ended(release, about["sha256"], found):
            self._ended[one_id] = release["mark"], why
            kept = {name: value for name, value in about.items() if name not in ("headings", "text_sha256")}
            return Reading({**kept, "state": WITHHELD, "letters": 0, "places": None}, b"", [], [], [])
        about["released"] = release["mark"]
        return result

    def read_again(self, one: Found, one_id: str) -> None:
        """Put this file on the shelf as a person has just decided, and do nothing else."""
        kept = (self.shelf.read_current() or self._current).get(VECTORS)
        if self._encoder and self._current[VECTORS] != kept:  # All vectors would have to be made. An update does that.
            self._encoder.close()
            self._encoder, self._current[VECTORS] = None, kept
        self._released = {}
        self._read_decided({one_id: one}, always=True)
        self._publish()
        self._end()
        if self.shelf.snapshot().by_meaning[1] <= _FEW:
            self._finish_vectors()

    def _read_decided(self, by_id: dict[str, Found], *, always: bool = False) -> None:
        """Read files again that were released or taken back since this run began."""
        self._publish()
        now = self.shelf.read_current() or self._current
        before, self._released = self._released, findings.decisions(now)
        chosen = [one_id for one_id in ({*before, *self._released} if not always else by_id) if one_id in by_id and one_id not in now["removed"]
                  and (always or before.get(one_id, {}).get("mark") != self._release_of(one_id) and "ended" not in self._released.get(one_id, {}))]
        if not chosen:
            return
        seen = self.shelf.snapshot()
        numbers = {one_id: seen.find("id", one_id) for one_id in chosen}
        jobs = [self._job(by_id[one_id], one_id, found[0], first=False) for one_id, found in numbers.items() if found]
        self._read(jobs + self._list([(by_id[one_id], one_id) for one_id, found in numbers.items() if not found]))

    # Reading

    def _read(self, jobs: list[dict[str, Any]]) -> None:
        by_id = {job["entry"][1]: job for job in jobs} if self._as_you_go else {}
        asked = 0.0
        self._readers.add(jobs)
        most, wait = len(jobs), _FIRST_BATCH if self._as_you_go else _BATCH_SECONDS
        while self._readers.open:
            got = self._readers.results(0.5)
            if got is not None:
                job, data = got
                if again := self._take(job, data):
                    by_id[again["entry"][1]] = again
                    self._readers.add([again])
            wait = self._publish_after(wait)
            now = time.monotonic()
            self._encode()
            if self._as_you_go and now - asked > 0.5:
                asked = now
                self._readers.prefer(by_id[one_id] for one_id in self._wished() if one_id in by_id)
            if now - self._told > 5:
                self._told = now
                self._say(f"{self._readers.open} of {most} files are still to be read.")

    def _publish_after(self, wait: float) -> float:
        """Show what is new when the last time is so many seconds ago. Gives the seconds until the next time."""
        now = time.monotonic()
        if not self._batch or self._new_bytes <= _BATCH_BYTES and now - self._published <= wait:
            return wait
        self._publish()
        return min(wait * 2, _BATCH_SECONDS) if wait < _BATCH_SECONDS else min(max(_BATCH_SECONDS, (now - self._began) / 20), _LONGEST_BATCH)

    def _wished(self) -> list[str]:
        """Files whose names fit a question that somebody has asked."""
        found = []
        for path in self._wanted.glob("[!.]*"):
            try:
                found += path.read_text()[:100_000].split()
                path.unlink()
            except (OSError, ValueError):
                continue
        return found

    def _take(self, job: dict[str, Any], data: bytes) -> dict[str, Any] | None:
        """Keep a result. Gives the next job for a file of which only the first pages were read."""
        one, one_id, before = job["entry"]
        result = self._let_through(one_id, unpack(data) if data else failed(f"file {one_id[:8]}", "the reader crashed on it"))
        about = result.about
        again = None
        if about["state"] in (PART, WAITING):
            again = {**job, "first": False, "taken": False}
            if about["state"] == WAITING:
                return again
        facts = self._facts_of(one, one_id, result)
        if about["state"] == WITHHELD:
            self._withdraw([before])
        if not job["first"]:
            facts["part"] = self._was_part(before, result)
        number = self._put(facts, result, replaces=before)
        if again:
            again["entry"] = (one, one_id, number)
        return again

    def _facts_of(self, one: Found, one_id: str, result: Reading) -> dict[str, Any]:
        about = result.about
        facts = {**self._facts(one, one_id, about["name"]), **{name: value for name, value in about.items() if name not in _NOT_STORED}}
        facts["title"], facts["filtered"] = without_controls(facts["title"]), bool(about.get("phrases"))
        facts["left_out"] = [without_controls(note) for note in about.get("left_out", [])]
        facts["words"] = sum(len(one.split()) for one in result.words)
        scans = {int(page): [int(at), [scanning.Line(*map(int, line)) for line in lines]] for page, (at, lines) in (about.get("scans") or {}).items()}
        readers = {int(page): [str(reader), int(sure), str(language), str(like), str(reason), int(tries), str(asked)]
                   for page, (reader, sure, language, like, reason, tries, asked) in (about.get("readers") or {}).items()}
        facts["lost"] = {str(reason): str(pages) for reason, pages in (about.get("lost") or {}).items()}
        facts["pictures"] = {name: dict(Counter(values)) for name, values in {
            "kinds": [scanning.kind_of(asked, tries) for *_, tries, asked in readers.values() if not 0 < tries < scanning.TRIES],
            "failed": [reason for *_, reason, tries, _ in readers.values() if tries >= scanning.TRIES],
            "languages": [language for _, _, language, *_ in readers.values() if language],
            "looks_like": [like for _, _, _, like, *_ in readers.values() if like],
        }.items()} if readers else {}
        facts["more"] = {"places": about.get("places"), "headings": about.get("headings"), "scans": scans, "readers": readers}
        return facts

    def _was_part(self, number: int, result: Reading) -> list[Any] | None:
        """The version and length of the first pages when their text is still the same. Citations made on them stay good then."""
        for facts, reading_ in self._batch:
            if facts["number"] == number:
                text = reading_.text if reading_ else b""
                break
        else:
            seen = self.shelf.snapshot()
            facts, text = seen.file(number), b""
            if facts["state"] == PART:
                text = seen.batch_of(number).text(number)
        if facts["state"] == PART and result.text.startswith(text):
            return [facts["text_sha256"], facts["letters"]]
        if facts["state"] == READY and facts["text_sha256"] == result.about.get("text_sha256"):
            return facts.get("part")
        return None

    # Pages that are pictures

    def _read_pictures(self, by_id: dict[str, Found]) -> None:
        """Read them when all else is done. A file gets its new text when all its pages are read, those with the fewest pages first.

        Then it goes on with the pages that were read before in another way or language. First come those that Tesseract wasn't sure of.
        """
        folder = self.shelf.folder / SCANS
        way, languages = self._current.get("scans", ""), self._current["languages"]
        everything = self._with_pictures(by_id, folder, 2.0) if way else OrderedDict()
        for path in {*folder.glob("*")} - {one.path for one in everything.values()}:  # Of files that have changed or are gone.
            path.unlink()
        if not everything:
            return
        problem = scanning.problem(way, languages)
        self._careful = scanning.careful_tools() if way == scanning.CAREFUL and not problem else None
        if not problem and not scanning.works(self._careful, languages):
            problem = f"{_NAMES[way]} doesn't work on this computer. It could not even look at an empty page."
        if problem:
            self._stopped(f"Pages that are pictures were not read. {problem}")
        elif self._read_these(self._with_pictures(by_id, folder, scanning.UNSURE), way):
            self._read_these(self._with_pictures(by_id, folder, 2.0), way)

    def _stopped(self, why: str) -> None:
        self._say(why)
        self._run["stopped"] = why
        with self.shelf.publish_lock():
            if now := self.shelf.read_current():
                self.shelf.swap({**now, "run": {**now["run"], "stopped": why}})

    def _read_these(self, files: OrderedDict[str, _Pictures], way: str) -> bool:
        """Whether it went on to the end. It stops when the reading program seems to be at fault, and all pages that are left wait."""
        if not files:
            return True
        self._say(f"Reading pages that are pictures, {'carefully' if way == scanning.CAREFUL else 'quickly'} with {_NAMES[way]} ...")
        self._wanted.mkdir(exist_ok=True, mode=0o700)
        self._current = self.shelf.read_current() or self._current
        self._set_up()
        wait, asked, began, done = _FIRST_BATCH, 0.0, time.monotonic(), 0
        in_a_row = 0  # The pages that could not be read since the last one that could.
        stopped = ""
        for one in list(files.values()):
            self._next_step(files, one)
        while files and (self._readers.open or not stopped):
            while not stopped and self._readers.open < 2 * self._count and (job := self._next_page(files)):
                self._readers.add([job])
            if (got := self._readers.results(0.5)) is not None:
                job, data = got
                one = job["entry"]
                if job["do"] == "scan":
                    one.open -= 1
                    reason = one.keep(job["page"], data)
                    done += 1
                    self._run["page_seconds"] = {**(self._run.get("page_seconds") or {}), way: round((time.monotonic() - began) / done, 4)}
                    in_a_row = in_a_row + 1 if reason else 0
                    # Many damaged files are no reason to stop. The good ones behind them can still be read.
                    if in_a_row and in_a_row % _FAILED_IN_A_ROW == 0 and not stopped and not scanning.works(
                            self._careful, self._current["languages"]):
                        stopped = f"{in_a_row} pages in a row could not be read from their pictures: {reason}. So this was stopped. " \
                                  f"Look whether {_NAMES[way]} works, then run shelf update again. It goes on with the pages that are left."
                    elif one.failed_on_end >= _FAILED_IN_A_ROW and not stopped:
                        one.leave_out(reason)
                else:
                    self._take_pictures(files, one, data)
                self._next_step(files, one)
            wait = self._publish_after(wait)
            self._encode()
            now = time.monotonic()
            if now - asked > 0.5:
                asked = now
                for one_id in reversed(self._wished()):
                    if one_id in files:
                        files.move_to_end(one_id, last=False)
            if now - self._told > 5:
                self._told = now
                self._say(f"{sum(len(one.todo) + one.open for one in files.values())} pages are still to be read from their pictures.")
        self._finish()
        if stopped:
            self._stopped(stopped)
        return not stopped

    def _with_pictures(self, by_id: dict[str, Found], folder: Path, sure: float) -> OrderedDict[str, _Pictures]:
        """The files with pages to read. Pages that were read in another setting are among them when the reader was less sure of them than this."""
        seen = self.shelf.snapshot()
        wanted = scanning.setting(seen.scans, seen.languages)
        numbers = [number for number in seen.find("scanned", seen.to_scan) if number not in seen.changed]
        folder.mkdir(exist_ok=True, mode=0o700)
        found = []
        for facts in map(seen.file, numbers):
            if facts["state"] not in (READY, SCAN, EMPTY) or facts["id"] not in by_id:
                continue
            failed = self._failed.setdefault(facts["id"], set())
            new = [page for page in scanning.pages_in(pages_to_scan(facts)) if page not in failed]
            again = sorted((certainty, int(page)) for page, (_, certainty, _, _, _, tries, asked) in _readers_of(seen, facts).items()
                           if not 0 < tries < scanning.TRIES and certainty < 100 * sure and not scanning.fits(scanning.kind_of(asked, tries), wanted))
            if not new and not again:
                continue
            path = folder / f"{facts['id']}.{facts['mtime']}.{facts['size']}"
            order = (0, len(new)) if new else (1, again[0][0]), -facts["mtime"], facts["number"]
            found.append((order, _Pictures(facts, by_id[facts["id"]], path, [*new, *(page for _, page in again)], wanted=wanted, failed=failed)))
        found.sort(key=lambda one: one[0])
        return OrderedDict((one.facts["id"], one) for _, one in found)

    def _pages_before(self, facts: dict[str, Any]) -> dict[int, scanning.Seen]:
        """What is known of the pictures of a file, as it stands on the shelf. When it isn't known where the words stand, they are read again."""
        seen, number = self.shelf.snapshot(), facts["number"]
        batch = seen.batch_of(number)
        scans = batch.more(number, "scans") or {}
        _, spans, _ = batch.more(number, "places") or ("", [], {})
        text = seen.text(number) if scans else ""
        texts = {str(page): text[start + scans[str(page)][0]:end] for page, start, end in spans if str(page) in scans}
        return {int(page): scanning.Seen(texts.get(page, ""), sure / 100, [scanning.Line(*line) for line in scans.get(page, (0, []))[1]],
                                         int(facts["filtered"]), False, reader, language, like, reason, tries, asked)
                for page, (reader, sure, language, like, reason, tries, asked) in _readers_of(seen, facts).items()
                if scans or not (reader and facts.get("scanned_pages"))}

    def _next_page(self, files: OrderedDict[str, _Pictures]) -> dict[str, Any] | None:
        while one := next((one for one in files.values() if one.todo), None):
            if not one.begun:
                if one.facts["id"] in (self.shelf.read_current() or self._current)["removed"]:
                    del files[one.facts["id"]]
                    continue
                one.begin(self._pages_before(one.facts))
            one.open += 1
            return {**self._job(one.one, one.facts["id"], one.facts["number"], first=False), "do": "scan", "page": one.todo.popleft(),
                    "careful": self._careful, "languages": self._current["languages"], "entry": one}
        return None

    def _next_step(self, files: OrderedDict[str, _Pictures], one: _Pictures) -> None:
        """When all pages of a file are read, it is read once more with them."""
        if one.removed and not one.open:
            files.pop(one.facts["id"], None)
        elif one.facts["id"] in files and not one.todo and not one.open:
            one.open = 1
            job = {**self._job(one.one, one.facts["id"], one.facts["number"], first=False), "pictures": str(one.path), "entry": one}
            self._readers.add([job])
            self._readers.prefer([job])

    def _take_pictures(self, files: OrderedDict[str, _Pictures], one: _Pictures, data: bytes) -> None:
        one.open = 0
        facts = one.facts
        result = self._let_through(facts["id"], unpack(data) if data else failed("", ""))
        about = result.about
        if about["state"] not in (FAILED, WITHHELD) and about["sha256"] == facts["sha256"] and about["to_scan"]:
            one.add(scanning.pages_in(about["to_scan"]))  # A shelf of an older version didn't know these pages.
            if one.todo:
                return
        del files[facts["id"]]
        if about["state"] == FAILED:  # What is on the shelf stays there.
            return
        one.path.unlink(missing_ok=True)
        if about["sha256"] != facts["sha256"]:
            self._changed.add(facts["number"])
            return
        if about["state"] == WITHHELD:
            self._withdraw([facts["number"]])
        new = self._facts_of(one.one, facts["id"], result)
        new["more"]["earlier"] = self._earlier(facts, result)
        self._put(new, result, replaces=facts["number"])

    def _earlier(self, facts: dict[str, Any], result: Reading) -> list[Any]:
        """Where the pages of the text before stand now. Citations made on them stay good then."""
        if facts["state"] != READY:
            return []
        seen = self.shelf.snapshot()
        before, now = seen.text(facts["number"]), result.text.decode()
        batch = seen.batch_of(facts["number"])
        new = {part: (start, end) for part, start, end in _parts(result.about["places"], result.about["scans"])}
        runs: list[list[int]] = []  # From where, how long, and where to.
        for part, start, end in _parts(batch.more(facts["number"], "places"), batch.more(facts["number"], "scans")):
            first, last = new.get(part, (0, 0))
            if before[start:end] != now[first:last]:
                continue
            if runs and [start, first] == [runs[-1][0] + runs[-1][1] + 2, runs[-1][2] + runs[-1][1] + 2]:
                runs[-1][1] = end - runs[-1][0]
            else:
                runs.append([start, end - start, first])
        found = [[facts["text_sha256"], runs]]
        first_pages = [[facts["part"][0], [[0, facts["part"][1], 0]]]] if facts.get("part") else []
        for version, parts in (batch.more(facts["number"], "earlier") or first_pages)[:_MOST_VERSIONS]:
            both = [(start, to, max(to, first), min(to + length, first + size), first, now)
                    for start, length, to in parts for first, size, now in runs]
            found.append([version, [[start + low - to, high - low, now + low - first] for start, to, low, high, first, now in both if low < high]])
        return found

    # Rules that have changed. Few files have to be read again for that.

    def _mask_again(self) -> None:
        """Mask what is on the shelf with the rules of today. Until that is done, a reader holds the shelf back.

        A file in which they hide more is read again. Its name can have changed too, so it gets that one at once.
        """
        old = [(place, one) for place, one in enumerate(self._current["batches"]) if Files(*one).masking != self._masking]
        if not old:
            return
        self._say("The rules for masking personal data have changed. Masking what is on the shelf ...")

        for seen, one, numbers in self._batches_of(old):
            for part, data in self._over_texts(seen, numbers, "mask", lambda number, seen=seen: _names(seen, number)):
                for number, new in zip(part, json.loads(data) if data else [()] * len(part), strict=True):
                    if new is not None:
                        facts = seen.file(number)
                        path, title = map(without_controls, new or (f"file {facts['id'][:8]}", ""))
                        self._stand_in({**facts, "path": path, "title": title}, WITHHELD if facts["state"] == WITHHELD else WAITING)
            one[3] = rules_of(Files(*one).screening, self._masking)

    def _screen_again(self) -> None:
        """Hold what is on the shelf against the screening rules of today."""
        old = [(place, one) for place, one in enumerate(self._current["batches"]) if Files(*one).screening != self._screening]
        if not old:
            return
        self._say("The rules for screening have changed. Screening what is on the shelf ...")

        def shown(seen: Snapshot, number: int) -> tuple[str, bool, list[str]]:
            path, *others = _names(seen, number)
            return path, seen.file(number)["type"] in MARKDOWN, others

        for seen, one, numbers in self._batches_of(old):
            for part, data in self._over_texts(seen, numbers, "screen", lambda number, seen=seen: shown(seen, number)):
                for number, result in zip(part, json.loads(data) if data else [AGAIN] * len(part), strict=True):
                    self._judge(seen.file(number), result)
            one[3] = rules_of(self._screening, Files(*one).masking)

    def _edges_again(self) -> None:
        """A shelf of an older version can't find a word that the end of a passage splits. Its text is here, so no file is read for this."""
        first = self._current.get("edges_from", 1)
        old = [(place, one) for place, one in enumerate(self._current["batches"]) if first and one[1] >= first]
        if not old:
            return
        self._say("Indexing words at the ends of passages again ...")
        for seen, one, numbers in self._batches_of(old):
            numbers = [number for number in numbers if number not in self._withdrawn]  # Else a file removed meanwhile would come back.
            self._drop_from(WORDS, numbers)
            self._words_again(seen, numbers)
            self._current["edges_from"] = 0 if one is old[-1][1] else one[1] + 1

    def _batches_of(self, old: list[tuple[int, list[Any]]]) -> Iterator[tuple[Snapshot, list[Any], list[int]]]:
        """These batches with the files in them that count, one after the other. What was done to them is shown now and then."""
        seen = self.shelf.snapshot()
        alive = seen.alive(tantivy.Query.all_query())
        for place, one in old:
            yield seen, one, alive[bisect_left(alive, one[1]):bisect_left(alive, one[1] + seen._batch(place).files)]
            if time.monotonic() - self._published > _BATCH_SECONDS:
                self._publish(tidied=True)
        self._publish(tidied=True)

    def _judge(self, facts: dict[str, Any], result: str) -> None:
        state = facts["state"]
        if facts.get("released"):
            state = WITHHELD  # What is stored isn't the text that was released, so the file is read again.
        elif state == WITHHELD and result != HELD:
            facts["mtime"] = 0  # Its text was not kept, so the next look at the folder takes it for a changed file.
        elif state == WITHHELD or result == FINE:
            return
        else:
            state = WITHHELD if result == HELD else WAITING
        self._stand_in(facts, state)

    def _stand_in(self, facts: dict[str, Any], state: str) -> None:
        """Take a file out of every answer, with an entry without text in its place. One that was released is held until it's read again."""
        if facts.get("released"):
            state = WITHHELD
        number = facts["number"]
        self._withdraw([number])
        kept = {name: facts[name] for name in ("id", "cite", "path", "title", "type", "day", "mtime", "size", "above")}
        self._put({**kept, "state": state}, None, replaces=number)

    # Writing

    def _put(self, facts: dict[str, Any], result: Reading | None, *, replaces: int = 0) -> int:
        number = facts["number"] = self._current["next_file"] + len(self._batch)
        self._writers[NAMES].add_document(name_entry(number, facts))
        if result is not None:
            for entry in word_entries(facts, number, self._current["next_row"] + self._new_rows, result.words, result.edges):
                self._writers[WORDS].add_document(entry)
            self._new_rows += len(result.passages)
            self._new_bytes += len(result.text)
            result = result._replace(words=[], edges=[])
        self._batch.append((facts, result))
        if replaces:
            self._replaced.append(replaces)
        return number

    def _publish(self, *, tidied: bool = False) -> None:
        """Show everyone what was read since the last time, in one step."""
        before = self._current
        with self.shelf.publish_lock():
            gone = (self.shelf.read_current() or before)["gone"]
        replaced = set(self._replaced)
        self._withdrawn.update(gone)
        self._changed -= replaced | self._withdrawn
        if not (self._batch or replaced or gone or tidied) and before["changed"] == sorted(self._changed) \
                and {**before["run"], **self._run} == before["run"]:
            return  # Nothing is new, so all results stay as they are.
        batches, name = list(before["batches"]), f"{before['next_file']:09}"
        files = rows = 0
        seen = self.shelf.snapshot() if before["generation"] else None
        facts_of = {number: seen.file(number) for number in replaced if number < before["next_file"]} if seen else {}
        lost = {number: _size(facts) for number, facts in facts_of.items()}
        # An answer that is being worked out may hold what was deleted or replaced, so it has to begin anew.
        stay = {facts["id"] for facts, _ in self._batch}
        taken = any(facts["rows"] or facts["id"] not in stay for number, facts in facts_of.items() if number not in self._withdrawn)
        if self._batch:
            files, rows = write_batch(self.shelf.folder / "text" / name, self._batch)
            batches.append([name, before["next_file"], before["next_row"], rules_of(self._screening, self._masking)])
        self._drop([*replaced, *gone])
        vectors = before[VECTORS]
        if vectors and vectors["batches"]:
            from .meaning import without

            vectors = without(self.shelf.folder / VECTORS, vectors, [*replaced, *gone], before["generation"] + 1)
        metas = self._commit()
        with self.shelf.publish_lock():
            now = self.shelf.read_current() or before  # Files may have been removed meanwhile.
            self._withdrawn.update(now["gone"])
            alive, dead = Counter(now["alive"]), now["dead"]
            for number, size in lost.items():
                if number not in self._withdrawn:
                    alive.subtract(size)
                    dead += size["passages"]
            released = findings.decisions(now)
            for one_id, (mark, why) in self._ended.items():
                if released.get(one_id, {}).get("mark") == mark:
                    released[one_id] = {"ended": why, "at": _now()}
            out = {facts["number"] for facts, _ in self._batch if facts["id"] in now["removed"]  # Or its release was taken back.
                   or facts.get("released") != released.get(facts["id"], {}).get("mark") and facts.get("released")}
            late = [number for number in now["gone"] if number not in set(gone)]
            for facts, reading in self._batch:
                size = {"passages": len(reading.passages) if reading else 0, "words": facts.get("words", 0)}
                if facts["number"] in out:
                    late.append(facts["number"])
                    self._withdrawn.add(facts["number"])
                if facts["number"] in out or facts["number"] in replaced:
                    dead += size["passages"]
                else:
                    alive.update(size)
            new = {
                **metas, VECTORS: vectors, "build": self.shelf.build, "generation": now["generation"] + 1, "batches": batches,
                "next_file": before["next_file"] + files, "next_row": before["next_row"] + rows,
                "alive": dict(alive), "gone": late, "withdrawn": now["withdrawn"] + taken, "removed": now["removed"], "released": released,
                "changed": sorted(self._changed - self._withdrawn), "dead": dead,
                "dead_since": now["dead_since"] or (time.time() if self._dead or dead else None),
                "listing": now.get("listing", False), "scans": before.get("scans", ""), "edges_from": before.get("edges_from", 1),
                "languages": before.get("languages", ""), "looked": before.get("looked", False),
                "kinds": sorted({*before.get("kinds", []), *(kind for facts, _ in self._batch for kind in facts.get("pictures", {}).get("kinds", ()))}),
                "run": {**self._run, "saved": _now()},
            }
            self.shelf.swap(new)
            self.shelf.sweep()
        self._current = new
        self._batch, self._replaced, self._ended = [], [], {}
        self._new_rows = self._new_bytes = 0
        self._published = time.monotonic()

    def _withdraw(self, numbers: list[int]) -> None:
        """Take files out of every answer now. What stands in their place comes with the next batch."""
        with self.shelf.publish_lock():
            if (now := self.shelf.read_current()) is None:
                return
            seen = self.shelf.snapshot()
            shown = [number for number in numbers if number < now["next_file"] and number not in self._withdrawn | set(now["gone"])]
            if files := [facts for number in shown if (facts := seen.file(number))["rows"]]:
                self.shelf.swap(taken_out(now, files))

    def _drop(self, numbers: list[int]) -> None:
        if self._encoder:
            self._encoder.drop(numbers)
        for kind, writer in self._writers.items():
            for at in range(0, len(numbers), 10_000):
                writer.delete_documents_by_query(tantivy.Query.term_set_query(SCHEMAS[kind], "file", numbers[at:at + 10_000]))

    def _commit(self) -> dict[str, Any]:
        """Put the state of both word indexes beside those that are in use, and say what belongs to it."""
        metas = {}
        for kind, writer in self._writers.items():
            writer.commit()
            metas[kind] = self._shown(kind)
        return metas

    def _shown(self, kind: str) -> dict[str, Any]:
        while True:
            meta = json.loads((self._desk / kind / "meta.json").read_bytes())
            try:
                for name in files_of(meta):
                    link(self._desk / kind / name, self.shelf.folder / kind / name)
                return meta
            except FileNotFoundError:  # Some parts were made into one at this moment, and the state is a newer one.
                time.sleep(0.01)

    def _end(self) -> None:
        """Wait until the word indexes are in few parts, and show those."""
        for writer in self._writers.values():
            writer.wait_merging_threads()
        metas = {kind: self._shown(kind) for kind in self._writers}
        self._writers.clear()
        with self.shelf.publish_lock():
            now = self.shelf.read_current()
            if now and any(now[kind] != meta for kind, meta in metas.items()):
                self.shelf.swap({**now, **metas, "generation": now["generation"] + 1})
            self.shelf.sweep()

    # Vectors

    def _start_encoder(self) -> Encoder | None:
        """Vectors are only made when their model is on this computer. Those that are there stay in either case."""
        self._current = {**self._current, VECTORS: self._current.get(VECTORS)}
        if not models.is_there(models.SEARCH):
            return None
        from .encode import THREADS, Encoder

        self._current[VECTORS] = models.begun(self._current[VECTORS])
        workers = Readers(max(1, self._count // THREADS), "app.shelves.encode", {"AUTORAG_ONNX_THREADS": str(min(THREADS, self._count))})
        return Encoder(self.shelf, self._current[VECTORS]["upto"], workers)

    def _count_vectors(self) -> None:
        """Say from the start which files still have to get vectors, also when this run is stopped before the first ones are made."""
        with self.shelf.publish_lock():
            now = self.shelf.read_current()
            if now and now.get(VECTORS) != self._current[VECTORS]:
                new = {**now, "generation": now["generation"] + 1, VECTORS: self._current[VECTORS]}
                self.shelf.swap(new)
                self._current = {**self._current, "generation": new["generation"]}

    def _encode(self, wait: float = 0.0, *, everything: bool = False) -> bool:
        """Go on with the vectors, and show those that are done now and then. False when there is nothing more to do for them."""
        if self._encoder is None or not self._current["generation"]:
            return False
        try:
            busy = self._encoder.step(self._current["next_file"], wait)
        except ShelfError as error:
            self._say(f"{error} {error.hint} Until then, files without vectors are only found by their words.")
            self._publish_vectors()
            self._encoder.close()
            self._encoder = None
            return False
        now = time.monotonic()
        due = min(max(_BATCH_SECONDS, (now - self._began) / 20), _LONGEST_BATCH)
        if everything and not busy or self._encoder.excerpts > _EXCERPTS_IN_A_BATCH or self._encoder.excerpts and now - self._encoded > due:
            self._publish_vectors()
        return busy

    def _publish_vectors(self) -> None:
        from .meaning import merged, write

        assert self._encoder is not None
        parts, upto = self._encoder.results()
        vectors = self._current[VECTORS]
        self._encoded = time.monotonic()
        if not parts and upto == vectors["upto"]:
            return
        folder = self.shelf.folder / VECTORS
        folder.mkdir(exist_ok=True, mode=0o700)
        names = [f"{vectors['upto']:09}.{self._current['generation']}"] if parts else []
        for name in names:
            write(folder / name, parts)
        vectors = merged(folder, {**vectors, "upto": upto, "batches": [*vectors["batches"], *names]}, self._current["generation"])
        with self.shelf.publish_lock():
            now = self.shelf.read_current() or self._current
            new = {**now, "generation": now["generation"] + 1, VECTORS: vectors}
            self.shelf.swap(new)
            self.shelf.sweep()
        self._current = {**self._current, "generation": new["generation"], VECTORS: new[VECTORS]}

    def _finish_vectors(self) -> None:
        while self._encode(1.0, everything=True):
            if time.monotonic() - self._told > 5:
                self._told = time.monotonic()
                self._say(f"All files can be found by their words. {self.shelf.snapshot().by_meaning[1]} are still to be made ready for a search by meaning.")

    # Cleaning up

    def clean(self) -> None:
        """Take the text of every deleted and replaced file from the disk now."""
        self._publish()
        self._tidy(everything=True)
        self._end()

    def _tidy(self, *, everything: bool = False) -> None:
        seen = self.shelf.snapshot()
        alive = seen.alive(tantivy.Query.all_query())
        kept = []
        for place, one in enumerate(self._current["batches"]):
            files = seen._batch(place).files
            here = alive[bisect_left(alive, one[1]):bisect_left(alive, one[1] + files)]
            if here:
                kept.append((list(one), files, here))
        dead, since = seen.current["dead"], seen.current["dead_since"]
        old = since is not None and not 0 <= time.time() - since <= _CLEAN_AFTER  # Or the clock was wrong at that time.
        due = everything or old or since is not None and dead > _CLEAN_ABOVE * seen.passages
        if not due:
            if len(kept) < len(self._current["batches"]):
                self._current["batches"] = [one for one, *_ in kept]
                self._publish(tidied=True)
            return
        self._say("Taking deleted files from the disk ...")
        for one, files, here in kept:
            if len(here) < files:
                first_file = one[1]
                one[0] = f"{first_file:09}.{self._current['generation']}"
                write_batch(self.shelf.folder / "text" / one[0], _again(seen, first_file, files, set(here)))
        self._current["batches"] = [one for one, *_ in kept]
        if (vectors := self._current[VECTORS]) and vectors["batches"]:
            from .meaning import cleaned

            self._current[VECTORS] = cleaned(self.shelf.folder / VECTORS, vectors, self._current["generation"])
        self._index_again(seen)
        self._publish(tidied=True)
        with self.shelf.publish_lock():
            now = self.shelf.read_current()
            if now:  # What was taken out since this began is still on the disk.
                clean = not seen.gone and now["withdrawn"] == seen.withdrawn
                self.shelf.swap({**now, "generation": now["generation"] + 1, "dead": now["dead"] - dead,
                                 "dead_since": None if clean else now["dead_since"]})
        self._current = self.shelf.read_current() or self._current

    def _index_again(self, seen: Snapshot) -> None:
        """The words of a deleted file stay in its part of the index until that part is written anew."""
        for kind in (NAMES, WORDS):
            meta = seen.current[kind]
            parts = [part for part in meta["segments"] if part["deletes"]]
            if not parts:
                continue
            old = Words(self.shelf.folder / kind, {**meta, "segments": parts}, kind)
            for first in range(1, self._current["next_file"], _FILES_AT_ONCE):
                asked = tantivy.Query.range_query(old.schema, "file", tantivy.FieldType.Unsigned, first, first + _FILES_AT_ONCE - 1)
                numbers = sorted({number for _, number in old.rows(asked, old.entries, "file")} - seen.gone)
                if not numbers:
                    continue
                self._drop_from(kind, numbers)
                if kind == NAMES:
                    for number in numbers:
                        self._writers[NAMES].add_document(name_entry(number, seen.file(number)))
                else:
                    self._words_again(seen, numbers)

    def _drop_from(self, kind: str, numbers: list[int]) -> None:
        self._writers[kind].delete_documents_by_query(tantivy.Query.term_set_query(SCHEMAS[kind], "file", numbers))

    def _over_texts(self, seen: Snapshot, numbers: list[int], do: str, more: Callable[[int], Any]) -> Iterator[tuple[list[int], bytes]]:
        """Give the texts of these files to the readers once more, several at a time, each with what else they need."""
        at = 0
        while at < len(numbers) or self._readers.open:
            while at < len(numbers) and self._readers.open < self._count * 2:
                part, size = [], 0
                while at < len(numbers) and size < 4_000_000 and len(part) < _NAMES_AT_ONCE:
                    part.append(numbers[at])
                    size += seen.file(numbers[at]).get("letters", 0)
                    at += 1
                self._readers.add([{"do": do, "texts": [(seen.text(number), more(number)) for number in part], "entry": part}])
            if (got := self._readers.results(1)) is not None:
                yield got[0]["entry"], got[1]

    def _words_again(self, seen: Snapshot, numbers: list[int]) -> None:
        for part, data in self._over_texts(seen, numbers, "words", lambda number: seen.batch_of(number).passages(number)):
            if not data:
                raise ShelfError("clean_failed", "The words of some files could not be made again.", "Nothing was lost. Try again.")
            for number, (held, edges) in zip(part, json.loads(data), strict=True):
                facts = seen.file(number)
                for entry in word_entries(facts, number, facts["first_row"], held, edges):
                    self._writers[WORDS].add_document(entry)

def _again(seen: Snapshot, first: int, files: int, alive: set[int]) -> Iterator[tuple[dict[str, Any], Reading | None]]:
    """The files of a batch without the deleted ones. All keep their numbers."""
    for number in range(first, first + files):
        facts, batch = seen.file(number), seen.batch_of(number)
        if number not in alive:
            yield {"rows": facts["rows"]}, None
            continue
        more = {name: batch.more(number, name) for name in facts["more"]}
        rows = batch.passages(number)
        yield ({**{name: value for name, value in facts.items() if name not in ("first_row", "rows")}, "more": more},
               Reading({}, batch.text(number), rows, [], []))


def _names(seen: Snapshot, number: int) -> list[str]:
    """What is shown of a file beside its text: its path, its title, and the names of its parts."""
    facts = seen.file(number)
    _, spans, labels = seen.batch_of(number).more(number, "places") or ("", [], {})
    return [facts["path"], facts["title"], *(name for name, *_ in spans if isinstance(name, str)), *labels.values(), *facts.get("left_out", [])]


def _readers_of(seen: Snapshot, facts: dict[str, Any]) -> dict[str, list[Any]]:
    """How each page was read or tried."""
    return seen.batch_of(facts["number"]).more(facts["number"], "readers") or {} if facts.get("pictures") else {}


def _parts(places: list[Any] | None, scans: dict[Any, Any] | None) -> list[tuple[tuple[Any, bool], int, int]]:
    """Where the typed text of each page stands, and what was read from its picture."""
    begins = {str(page): at for page, (at, _) in (scans or {}).items()}
    found = []
    for name, start, end in (places or ("", []))[1]:
        at = begins.get(str(name))
        if at != 0:
            found.append(((name, False), start, end if at is None else start + at - 2))
        if at is not None:
            found.append(((name, True), start + at, end))
    return found


def _readable(path: str) -> str:
    """A path as text. A name that is not in the system's own encoding gets signs for what can't be read."""
    return os.fsencode(path).decode("utf-8", "replace")


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _size(facts: dict[str, Any]) -> dict[str, int]:
    return {"passages": facts["rows"], "words": facts.get("words", 0)}


def taken_out(now: dict[str, Any], files: list[dict[str, Any]]) -> dict[str, Any]:
    """The same state, but no answer uses these files any more."""
    alive = Counter(now["alive"])
    for facts in files:
        alive.subtract(_size(facts))
    return {**now, "generation": now["generation"] + 1, "withdrawn": now["withdrawn"] + 1, "gone": [*now["gone"], *(facts["number"] for facts in files)],
            "alive": dict(alive), "dead": now["dead"] + sum(facts["rows"] for facts in files), "dead_since": now["dead_since"] or time.time()}


def remove_file(shelf: Shelf, name: str) -> list[dict[str, Any]]:
    """Take a file out of every answer from now on, and keep it out. ``name`` is its path or its id."""
    path = Path(name).expanduser()
    inside = path.relative_to(shelf.root).as_posix() if path.is_absolute() and path.is_relative_to(shelf.root) else name
    with shelf.publish_lock():
        seen = shelf.snapshot()
        numbers = seen.find("id", [name, shelf.id_of(inside)]) or seen.find("path", key(name)) or seen.find("called", key(name))
        files = [seen.file(number) for number in numbers]
        if len({facts["id"] for facts in files}) == 1:
            facts = files[0]
            shelf.swap({**taken_out(seen.current, files), "removed": {**seen.current["removed"], facts["id"]: [facts["size"], facts.get("sha256") or ""]},
                        "released": {one: kept for one, kept in findings.decisions(seen.current).items() if one != facts["id"]}})
            for path in (shelf.folder / SCANS).glob(f"{facts['id']}.*"):
                path.unlink(missing_ok=True)
    return files

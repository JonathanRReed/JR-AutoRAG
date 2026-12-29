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
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import tantivy
from filelock import Timeout

from ..core.folder_watcher import _is_ignored_name
from ..core.words import words
from ..agent.contract import without_controls
from .reading import PART, TYPES, WAITING, WITHHELD, Reading, failed, unpack, worth_another_try
from .store import NAMES, SCHEMAS, WORDS, Shelf, ShelfError, Snapshot, Words, files_of, key, link, write_batch

Say = Callable[[str], None]

_BATCH_BYTES = 150_000_000  # Of text.
_BATCH_SECONDS = 60.0
_LONGEST_BATCH = 600.0
_FIRST_BATCH = 2.0  # As you go: something to search within seconds.
_NAMES_AT_ONCE = 2000
_FILES_AT_ONCE = 10_000
_LONG = 1_000_000
_CLEAN_ABOVE = 0.1  # An update rewrites what is left of old batches when more than this share of the files in them is gone.
_CLEAN_AFTER = 86_400.0  # Or when something was removed longer ago than this.
_EMPTY = {"generation": 0, "words": None, "names": None, "batches": [], "next_file": 1, "next_row": 0, "gone": [], "removed": [],
          "dead_since": None, "run": {}}


class Reader:
    """One process that reads files. It is started again when it ends."""

    def __init__(self) -> None:
        self._process: subprocess.Popen[bytes] | None = None

    def _start(self) -> subprocess.Popen[bytes]:
        api = str(Path(__file__).resolve().parents[2])
        paths = os.pathsep.join([api, *filter(None, [os.environ.get("PYTHONPATH")])])
        process = subprocess.Popen([sys.executable, "-P", "-m", "app.shelves.reading"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   env={**os.environ, "PYTHONPATH": paths}, start_new_session=True)
        assert process.stdout is not None
        if process.stdout.readline() != b"ready\n":
            process.wait()
            raise ShelfError("reader_failed", "The process that reads files could not start.", "Its message stands above.")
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

    def __init__(self, count: int) -> None:
        self._jobs: deque[dict[str, Any]] = deque()
        self._front: deque[dict[str, Any]] = deque()
        self._some = threading.Condition()
        self._done: queue.Queue[tuple[dict[str, Any], bytes | Exception]] = queue.Queue(count * 2)
        self.open = 0  # Jobs without a result.
        self._ended = False
        self._readers = [Reader() for _ in range(count)]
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


def look(root: Path, but: Path) -> tuple[list[Found], Counter[str], list[str]]:
    """The files that can be read, how many others there are by their ending, and the folders that could not be opened."""
    files, others, closed = [], Counter[str](), []
    folders = [""]
    while folders:
        folder = folders.pop()
        try:
            with os.scandir(root / folder) as entries:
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
    if facts.get("unread_pages"):
        entry.add_text("scanned", "yes")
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


_NOT_STORED = ("name", "places", "headings", "hash_headings", "phrases")


class Builder:
    """The one process that may change the shelf. ``remove_file`` works beside it."""

    def __init__(self, shelf: Shelf, *, readers: int = 0, as_you_go: bool = False, say: Say = lambda _: None) -> None:
        self.shelf, self._say, self._as_you_go = shelf, say, as_you_go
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
                self.shelf.sweep()
            self._current = self.shelf.read_current() or dict(_EMPTY)
            self._set_up()
        except BaseException:
            self._lock.release()
            raise
        self._readers = Readers(self._count)
        self._wanted = self.shelf.folder / "wanted"
        if self._as_you_go:
            self._wanted.mkdir(exist_ok=True, mode=0o700)
        self._batch: list[tuple[dict[str, Any], Reading | None]] = []
        self._replaced: list[int] = []  # Numbers of files that are gone with the next batch.
        self._new_rows = self._new_bytes = 0
        self._began = self._published = self._told = time.monotonic()
        self._run: dict[str, Any] = self._current["run"] or {}
        self._dead = False  # Some text on the disk is of no use any more.
        self._folders: dict[str, list[str]] = {}
        return self

    def __exit__(self, *_: Any) -> None:
        self._readers.close()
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

    def update(self) -> dict[str, int]:
        """Read what is new or changed, and drop what was deleted."""
        root = self.shelf.root
        if not root.is_dir():
            raise ShelfError("folder_missing", f"The folder {root} is not there.",
                             "Nothing was changed. Connect the disk or the share, then try again.")
        self._say(f"Looking at {root} ...")
        found, others, closed = look(root, self.shelf.folder)
        known = self._known()
        if known and not found or "" in closed:
            raise ShelfError("folder_empty", f"There is nothing to read in {root}, but the shelf holds {len(known)} files.",
                             "Nothing was changed. If the files are really gone, build the shelf anew.")
        counts = Counter[str](new=0, changed=0, deleted=0, unchanged=0)
        new, jobs = [], []
        removed = set(self._current["removed"])
        for one in found:
            one_id = self.shelf.id_of(one.path)
            before = known.pop(one_id, None)
            if one_id in removed:
                continue
            if before is None:
                counts["new"] += 1
                new.append((one, one_id))
                continue
            number, mtime, size, state, again = before
            if (mtime, size) != (one.mtime, one.size):
                counts["changed"] += 1
            elif state in (WAITING, PART) or again:
                counts["new"] += 1
            else:
                counts["unchanged"] += 1
                continue
            jobs.append(self._job(one, one_id, number, first=self._as_you_go and state == WAITING))
        out_of_reach = {self._folder(folder)[-1] for folder in closed}
        for number, *_ in known.values():
            if out_of_reach and out_of_reach & set(self._seen.file(number)["above"]):
                continue  # Its folder can't be opened now, which doesn't say that the file is gone.
            counts["deleted"] += 1
            self._replaced.append(number)
        self._dead = bool(counts["changed"] or counts["deleted"])
        self._run = {"others": dict(sorted(others.items())), "closed_folders": len(closed), "listed": len(found)}
        if self._replaced:
            self._publish()
        jobs += self._list(new)
        self._read(jobs)
        self._publish()
        self._tidy()
        self._end()
        return dict(counts)

    def _known(self) -> dict[str, tuple[int, int, int, str, bool]]:
        if not self._current["generation"]:
            return {}
        seen = self._seen = self.shelf.snapshot()
        known = {}
        for number in seen.alive(tantivy.Query.all_query()):
            facts = seen.file(number)
            known[facts["id"]] = (number, facts["mtime"], facts["size"], facts["state"], worth_another_try(facts.get("reason", "")))
        return known

    def _folder(self, folder: str) -> list[str]:
        """Names for this folder, which ends in a stroke, and all above it. The path itself may hold personal data."""
        if folder not in self._folders:
            above = self._folder(folder[:folder.rfind("/", 0, -1) + 1]) if folder else []
            self._folders[folder] = [*above, self.shelf.seal.of("folder", folder)[:12]] if folder else []
        return self._folders[folder]

    def _job(self, one: Found, one_id: str, number: int, *, first: bool) -> dict[str, Any]:
        path = os.fsencode(self.shelf.root / one.path).hex()
        return {"do": "read", "path": path, "name": _readable(one.path), "type": type_of(one.path), "redact": self.shelf.redacts,
                "first": first and type_of(one.path) == "pdf", "entry": (one, one_id, number)}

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
                if place not in held:
                    jobs.append(self._job(one, one_id, number, first=self._as_you_go))
        jobs.sort(key=lambda job: -job["entry"][0].mtime if self._as_you_go else job["entry"][2])
        if self._as_you_go:  # Then the long ones that can't be read in part.
            jobs.sort(key=lambda job: not job["first"] and job["entry"][0].size > _LONG)
        if new:
            self._publish()
        return jobs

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
            now = time.monotonic()
            if self._batch and (self._new_bytes > _BATCH_BYTES or now - self._published > wait):
                self._publish()
                wait = min(wait * 2, _BATCH_SECONDS) if wait < _BATCH_SECONDS else min(max(_BATCH_SECONDS, (now - self._began) / 20), _LONGEST_BATCH)
            if self._as_you_go and now - asked > 0.5:
                asked = now
                self._readers.prefer(by_id[one_id] for one_id in self._wished() if one_id in by_id)
            if now - self._told > 5:
                self._told = now
                self._say(f"{self._readers.open} of {most} files are still to be read.")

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
        result = unpack(data) if data else failed(f"file {one_id[:8]}", "the reader crashed on it")
        about = result.about
        again = None
        if about["state"] in (PART, WAITING):
            again = {**job, "first": False, "taken": False}
            if about["state"] == WAITING:
                return again
        facts = {**self._facts(one, one_id, about["name"]), **{name: value for name, value in about.items() if name not in _NOT_STORED}}
        facts["title"], facts["filtered"] = without_controls(facts["title"]), bool(about.get("phrases"))
        facts["more"] = {"places": about.get("places"), "headings": about.get("headings")}
        if not job["first"]:
            facts["part"] = self._was_part(before, result)
        number = self._put(facts, result, replaces=before)
        if again:
            again["entry"] = (one, one_id, number)
        return again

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
        return None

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
        if not (self._batch or self._replaced or gone or tidied) and {**before["run"], **self._run} == before["run"]:
            return  # Nothing is new, so all results stay as they are.
        batches, name = list(before["batches"]), f"{before['next_file']:09}"
        files = rows = 0
        if self._batch:
            files, rows = write_batch(self.shelf.folder / "text" / name, self._batch)
            batches.append([name, before["next_file"], before["next_row"]])
        self._drop([*self._replaced, *gone])
        metas = self._commit()
        with self.shelf.publish_lock():
            now = self.shelf.read_current() or before  # Files may have been removed meanwhile.
            removed = set(now["removed"])
            new = {
                **metas, "generation": now["generation"] + 1, "batches": batches,
                "next_file": before["next_file"] + files, "next_row": before["next_row"] + rows,
                "gone": [number for number in now["gone"] if number not in set(gone)]
                        + [facts["number"] for facts, _ in self._batch if facts["id"] in removed],
                "removed": now["removed"], "dead_since": now["dead_since"] or (time.time() if self._dead else None),
                "run": {**self._run, "saved": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")},
            }
            self.shelf.swap(new)
            self.shelf.sweep()
        self._current = new
        self._batch, self._replaced = [], []
        self._new_rows = self._new_bytes = 0
        self._published = time.monotonic()

    def _drop(self, numbers: list[int]) -> None:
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

    # Cleaning up

    def clean(self) -> None:
        """Take the text of every deleted and replaced file from the disk now."""
        self._publish()
        self._tidy(everything=True)
        self._end()

    def _tidy(self, *, everything: bool = False) -> None:
        seen = self.shelf.snapshot()
        alive = seen.alive(tantivy.Query.all_query())
        kept, dead = [], 0
        for place, (path, first_file, first_row) in enumerate(self._current["batches"]):
            files = seen._batch(place).files
            here = alive[bisect_left(alive, first_file):bisect_left(alive, first_file + files)]
            if here:
                kept.append([path, first_file, first_row, files, here])
                dead += files - len(here)
        since = self._current["dead_since"]
        due = everything or since is not None and (dead > _CLEAN_ABOVE * len(alive) or time.time() - since > _CLEAN_AFTER)
        if not due:
            if len(kept) < len(self._current["batches"]):
                self._current["batches"] = [one[:3] for one in kept]
                self._publish(tidied=True)
            return
        self._say("Taking deleted files from the disk ...")
        for one in kept:
            path, first_file, _, files, here = one
            if len(here) < files:
                one[0] = f"{path[:9]}.{self._current['generation']}"
                write_batch(self.shelf.folder / "text" / one[0], _again(seen, first_file, files, set(here)))
        self._current["batches"] = [one[:3] for one in kept]
        self._index_again(seen)
        self._publish(tidied=True)
        with self.shelf.publish_lock():
            now = self.shelf.read_current()
            if now and not now["gone"]:
                self.shelf.swap({**now, "generation": now["generation"] + 1, "dead_since": None})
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

    def _words_again(self, seen: Snapshot, numbers: list[int]) -> None:
        at = 0
        while at < len(numbers) or self._readers.open:
            while at < len(numbers) and self._readers.open < self._count * 2:
                part, size = [], 0
                while at < len(numbers) and size < 4_000_000:
                    part.append(numbers[at])
                    size += seen.file(numbers[at]).get("letters", 0)
                    at += 1
                texts = [(seen.text(number), seen.batch_of(number).passages(number)) for number in part]
                self._readers.add([{"do": "words", "texts": texts, "entry": part}])
            if (got := self._readers.results(1)) is None:
                continue
            job, data = got
            if not data:
                raise ShelfError("clean_failed", "The words of some files could not be made again.", "Nothing was lost. Try again.")
            for number, (held, edges) in zip(job["entry"], json.loads(data), strict=True):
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


def _readable(path: str) -> str:
    """A path as text. A name that is not in the system's own encoding gets signs for what can't be read."""
    return os.fsencode(path).decode("utf-8", "replace")


def remove_file(shelf: Shelf, name: str) -> list[dict[str, Any]]:
    """Take a file out of every answer from now on, and keep it out. ``name`` is its path or its id."""
    path = Path(name).expanduser()
    inside = path.relative_to(shelf.root).as_posix() if path.is_absolute() and path.is_relative_to(shelf.root) else name
    with shelf.publish_lock():
        seen = shelf.snapshot()
        numbers = seen.find("id", [name, shelf.id_of(inside)]) or seen.find("path", key(name)) or seen.find("called", key(name))
        files = [seen.file(number) for number in numbers]
        ids = {facts["id"] for facts in files}
        if len(ids) == 1:
            now = seen.current
            shelf.swap({**now, "generation": now["generation"] + 1, "gone": [*now["gone"], *numbers],
                        "removed": sorted({*now["removed"], *ids}), "dead_since": now["dead_since"] or time.time()})
    return files

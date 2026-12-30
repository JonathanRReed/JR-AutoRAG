"""A shelf on disk: one folder that is written by one process and read by many, also from a read-only disk.

``current`` names every file that belongs to the shelf at this moment. The files themselves never change. So a new batch is
there all at once, when ``current`` is replaced, and a reader that has begun goes on with what it has open.
"""

from __future__ import annotations

import bisect
import json
import mmap
import os
import re
import shutil
import struct
import tempfile
import threading
import time
import unicodedata
import uuid
import weakref
import zlib
from collections import OrderedDict
from collections.abc import Iterable
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import tantivy
import zstandard
from filelock import FileLock

from ..agent.citations import Seal
from ..core.pii_detector import masking_rules
from .models import processors
from .reading import _PASSAGE, READY, STATES, WAITING, Passage, Reading, packed
from .scanning import fits, setting

if TYPE_CHECKING:
    from .meaning import Meaning

FORMAT = 2
_BLOCK = 65_536
_PLACE = struct.Struct("<QQIIII")  # Of a file in its batch: its text, its facts, how long they are, its first passage, their number.
_MOST_OPEN = 128
_IN_A_GROUP = 1_000_000  # A word index with fewer entries than two of these is searched as a whole.
WORDS, NAMES, VECTORS = "words", "names", "vectors"
SCANS = "scans"  # What was read of files whose pages are still being read from their pictures.
_NAME = re.compile(r"[\w][\w .-]{0,79}")


class ShelfError(Exception):
    """What is wrong with a shelf, and what to do."""

    def __init__(self, code: str, message: str, hint: str) -> None:
        super().__init__(message)
        self.code, self.hint = code, hint


class MadeAnew(ShelfError):
    """Somebody built the shelf again from the start. What was opened before is of no use any more."""

    def __init__(self, name: str) -> None:
        super().__init__("shelf_made_anew", f"The shelf {name} is being made anew right now.", "Try again in a moment.")


def pages_to_scan(facts: dict[str, Any]) -> str:
    """The pages of a file whose picture was not read yet. A shelf of an older version only knows those without text."""
    return facts.get("to_scan", facts.get("unread", ""))


def pages_for(facts: dict[str, Any], wanted: str) -> int:
    """How many pages of a file are to be read from their pictures in this setting, also those that were read in another one."""
    kinds = facts.get("pictures", {}).get("kinds", {})
    return facts.get("to_scan_pages", facts.get("unread_pages", 0)) + sum(count for kind, count in kinds.items() if not fits(kind, wanted))


def is_name(name: str) -> bool:
    return _NAME.fullmatch(name) is not None


def key(name: str) -> str:
    """How a name is looked up."""
    return unicodedata.normalize("NFC", name).casefold()


def schema_of(kind: str) -> tantivy.Schema:
    made = tantivy.SchemaBuilder()
    if kind == WORDS:  # One entry for each passage.
        made.add_unsigned_field("row", fast=True)
        made.add_text_field("words", tokenizer_name="whitespace", index_option="freq")
        made.add_text_field("edge", tokenizer_name="whitespace", index_option="basic")
    else:  # One for each file.
        made.add_text_field("words", tokenizer_name="whitespace", index_option="freq")
        for name in ("id", "cite", "path", "called", "state", "scanned"):
            made.add_text_field(name, tokenizer_name="raw", index_option="basic")
    made.add_unsigned_field("file", indexed=True, fast=True)
    made.add_text_field("type", tokenizer_name="raw", index_option="basic")
    made.add_unsigned_field("day", indexed=True, fast=True)
    return made.build()


SCHEMAS = {kind: schema_of(kind) for kind in (WORDS, NAMES)}


# Files that are there whole or not at all


def _sync(folder: Path) -> None:
    if os.name == "nt":
        return
    handle = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def write_whole(path: Path, data: bytes) -> None:
    beside = path.with_name(f".{path.name}.{os.getpid()}.new")
    with open(os.open(beside, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(beside, path)
    _sync(path.parent)


# A batch: the text of some files, cut into blocks, with where everything is


class Batch:
    """The files that were added in one step. Their numbers and those of their passages follow on each other."""

    def __init__(self, path: Path, first_file: int, first_row: int) -> None:
        self.first_file, self.first_row = first_file, first_row
        with open(path, "rb") as file:
            self._data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        size, = struct.unpack("<Q", self._data[-8:])
        about = json.loads(self._data[-8 - size:-8])
        self.files, self.rows = about["files"], about["rows"]
        self._places, self._passages, self._blocks = about["places"], about["passages"], about["blocks"]
        self._opened: OrderedDict[int, bytes] = OrderedDict()

    def _place(self, number: int) -> tuple[int, ...]:
        return _PLACE.unpack_from(self._data, self._places + (number - self.first_file) * _PLACE.size)

    def facts(self, number: int) -> dict[str, Any]:
        _, at, _, size, first, rows = self._place(number)
        return {**json.loads(self._data[at:at + size]), "number": number, "first_row": self.first_row + first, "rows": rows}

    def more(self, number: int, name: str) -> Any:
        """What is only needed for a file that is shown."""
        facts = self.facts(number)
        if name not in facts["more"]:
            return None
        at, size = facts["more"][name]
        return json.loads(zlib.decompress(self._data[at:at + size]))

    def _block(self, number: int) -> bytes:
        block = self._opened.get(number)
        if block is None:
            start, end = struct.unpack_from("<QQ", self._data, self._blocks + number * 8)
            block = zstandard.ZstdDecompressor().decompress(self._data[start:end], max_output_size=_BLOCK)
            self._opened[number] = block
            while len(self._opened) > 32:
                try:
                    self._opened.popitem(last=False)
                except KeyError:  # Another thread was quicker.
                    break
        return block

    def _bytes(self, start: int, size: int) -> bytes:
        if not size:
            return b""
        first, last = start // _BLOCK, (start + size - 1) // _BLOCK
        part = b"".join(self._block(number) for number in range(first, last + 1)) if last > first else self._block(first)
        return part[start - first * _BLOCK:start - first * _BLOCK + size]

    def text(self, number: int) -> bytes:
        start, _, size, *_ = self._place(number)
        return self._bytes(start, size)

    def passages(self, number: int) -> list[Passage]:
        *_, first, rows = self._place(number)
        at = self._passages + first * _PASSAGE.size
        return [Passage(*one) for one in _PASSAGE.iter_unpack(self._data[at:at + rows * _PASSAGE.size])]

    def passage(self, row: int, number: int) -> tuple[Passage, str]:
        """A passage of this file, by its number in the shelf, with its text."""
        found = Passage(*_PASSAGE.unpack_from(self._data, self._passages + (row - self.first_row) * _PASSAGE.size))
        return found, self._bytes(self._place(number)[0] + found.at, found.bytes).decode()

    def around(self, row: int, number: int, margin: int) -> tuple[Passage, str, int]:
        """A passage with some text on both sides, and where that begins."""
        start, _, size, *_ = self._place(number)
        found, text = self.passage(row, number)
        low, high = max(0, found.at - margin), found.at + found.bytes
        before = self._bytes(start + low, found.at - low).decode("utf-8", "ignore")
        after = self._bytes(start + high, min(margin, size - high)).decode("utf-8", "ignore")
        return found, before + text + after, found.start - len(before)


class _Text:
    """Text that comes in pieces and is kept in blocks."""

    def __init__(self, file: Any) -> None:
        self._file, self._rest, self.length = file, bytearray(), 0
        self._pack = zstandard.ZstdCompressor(level=6).compress
        self.starts = [0]

    def add(self, text: bytes) -> int:
        start = self.length
        self.length += len(text)
        self._rest += text
        whole = len(self._rest) // _BLOCK * _BLOCK
        for at in range(0, whole, _BLOCK):
            self._put(bytes(self._rest[at:at + _BLOCK]))
        del self._rest[:whole]
        return start

    def _put(self, block: bytes) -> None:
        self._file.write(self._pack(block))
        self.starts.append(self._file.tell())

    def end(self) -> None:
        if self._rest:
            self._put(bytes(self._rest))


def write_batch(path: Path, files: Iterable[tuple[dict[str, Any], Reading | None]]) -> tuple[int, int]:
    """The facts and the reading of each file. Without a reading, only the number of its passages is kept, as nothing but blanks."""
    places, passages, facts, rows, count = [], bytearray(), [], 0, 0
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as out:
        text = _Text(out)
        for about, reading in files:
            count += 1
            held = reading.passages if reading else [Passage(0, 0, 0, 0)] * about.pop("rows", 0)
            start = text.add(reading.text if reading else b"")
            places.append([start, len(reading.text) if reading else 0, rows, len(held)])
            passages += b"".join(_PASSAGE.pack(*one) for one in held)
            rows += len(held)
            facts.append(about)
        text.end()
        for place, about in zip(places, facts, strict=True):
            more = {}
            for name, value in about.pop("more", {}).items():
                if data := packed(value):
                    more[name] = [out.tell(), len(data)]
                    out.write(data)
            line = json.dumps({**about, "more": more}, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "replace")
            place[1:1] = [out.tell()]
            place[3:3] = [len(line)]
            out.write(line)
        end = {"files": count, "rows": rows}
        for name, data in (("places", b"".join(_PLACE.pack(*place) for place in places)), ("passages", bytes(passages)),
                           ("blocks", struct.pack(f"<{len(text.starts)}Q", *text.starts))):
            end[name] = out.tell()
            out.write(data)
        last = json.dumps(end).encode()
        out.write(last + struct.pack("<Q", len(last)))
        out.flush()
        os.fsync(out.fileno())
    return count, rows


# The word index


def files_of(meta: dict[str, Any]) -> list[str]:
    """The files that belong to this state of a word index."""
    found = []
    for part in meta["segments"]:
        name = part["segment_id"].replace("-", "")
        found += [f"{name}.{ending}" for ending in ("idx", "pos", "term", "store", "fast", "fieldnorm")]
        if part["deletes"]:
            found.append(f"{name}.{part['deletes']['opstamp']}.del")
    return found


def link(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except FileExistsError:
        pass
    except OSError:
        if not source.exists():
            raise
        shutil.copyfile(source, target)  # A disk without links.


class Words:
    """A word index in one state, opened for reading. With ``others``, the indexes of several shelves as one."""

    def __init__(self, folder: Path, meta: dict[str, Any], kind: str, *others: tuple[Path, dict[str, Any]]) -> None:
        self._states, self.kind = [(folder, meta), *others], kind
        # The library wants a folder that it can write to, with one state in it.
        view = Path(tempfile.mkdtemp(prefix="jr-shelf-"))
        self._end = weakref.finalize(self, shutil.rmtree, view, True)
        self.shelf_of: list[int] = []  # Which of the indexes each part comes from. The library keeps their order.
        parts, files = [], []
        for place, (one, state) in enumerate(self._states):
            for part in state["segments"]:
                name = uuid.UUID(int=len(parts) + 1)  # A copied shelf has the same names once more.
                parts.append({**part, "segment_id": str(name)})
                self.shelf_of.append(place)
                files += [(one.absolute() / file, view / f"{name.hex}.{file.partition('.')[2]}") for file in files_of({"segments": [part]})]
        for source, target in files:
            try:
                os.symlink(source, target)
            except OSError:
                link(source, target)
        (view / "meta.json").write_text(json.dumps({**meta, "segments": parts, "opstamp": max(state["opstamp"] for _, state in self._states)}))
        self.schema = SCHEMAS[kind]
        try:
            self._index = tantivy.Index.open(str(view))
        except ValueError:
            for source, _ in files:
                source.stat()  # When a file is gone there is a newer state, which is another case than a damaged file.
            raise
        self.searcher = self._index.searcher()
        self.entries = self.searcher.num_docs
        self.whole = sum(part["max_doc"] for part in parts)  # With the deleted ones, which the library goes on counting.
        self._joined: tuple[list[Words], Words] | None = None

    @cached_property
    def groups(self) -> list[Words]:
        """The same entries in groups that can be searched at the same time, because the library uses one processor for a search."""
        parts = [(part["max_doc"], place, folder, {**state, "segments": [part]})
                 for place, (folder, state) in enumerate(self._states) for part in state["segments"]]
        sizes = [0] * min(processors(), len(parts), self.whole // _IN_A_GROUP)
        if len(sizes) < 2:
            return [self]
        held: list[list[tuple[int, Path, dict[str, Any]]]] = [[] for _ in sizes]
        for size, place, folder, state in sorted(parts, key=lambda one: -one[0]):
            smallest = sizes.index(min(sizes))
            sizes[smallest] += size
            held[smallest].append((place, folder, state))
        groups = []
        for group in held:
            (_, folder, state), *others = group
            groups.append(Words(folder, state, self.kind, *((folder, state) for _, folder, state in others)))
            groups[-1].shelf_of = [place for place, *_ in group]
        return groups

    @staticmethod
    def joined(indexes: list[Words]) -> Words:
        """These indexes as one, so that a passage is compared with those of all shelves in the same way."""
        first, *others = indexes
        if not others:
            return first
        if (kept := first._joined) is None or kept[0] != others:
            folder, meta = first._states[0]
            kept = first._joined = others, Words(folder, meta, first.kind, *(one._states[0] for one in others))
        return kept[1]

    def rows(self, query: tantivy.Query, limit: int, field: str = "row") -> list[tuple[float, int]]:
        hits = self.searcher.search(query, max(1, min(limit, max(1, self.entries))), count=False).hits
        return [(score, row) for (score, _), row in zip(hits, self.searcher.fast_field_values(field, [at for _, at in hits]), strict=True)]

    def count(self, query: tantivy.Query) -> int:
        return self.searcher.search(query, 1, count=True).count or 0

    def term(self, field: str, value: Any) -> tantivy.Query:
        return tantivy.Query.term_query(self.schema, field, value, index_option="basic")

    def any_of(self, field: str, values: list[Any]) -> tantivy.Query:
        return tantivy.Query.term_set_query(self.schema, field, values)


# The shelf


_MASKED = " masked "


def rules_of(screening: str, masking: str) -> str:
    """The rules that the texts of a batch were screened and masked with, as one name. ``masking`` is empty on a shelf that masks nothing."""
    return f"{screening}{_MASKED}{masking}" if masking else screening


class Files(NamedTuple):
    path: str
    first_file: int
    first_row: int
    rules: str

    @property
    def screening(self) -> str:
        return self.rules.partition(_MASKED)[0]

    @property
    def masking(self) -> str:
        return self.rules.partition(_MASKED)[2]


class Snapshot:
    """The shelf as it was at one moment."""

    def __init__(self, folder: Path, current: dict[str, Any], before: Snapshot | None) -> None:
        self.current = current
        self.generation: int = current["generation"]
        self.build: str = current["build"]
        self.withdrawn: int = current["withdrawn"]
        self.gone = frozenset(current["gone"])
        self.changed = frozenset(current["changed"])
        self.passages: int = current["alive"]["passages"]
        self.all_words: int = current["alive"]["words"]
        self.listing: bool = current.get("listing", False)  # Or the run that did it was stopped.
        self.scans: str = current.get("scans", "")  # The way in which it reads pages that are pictures, if it does.
        self.languages: str = current.get("languages", "")  # That it reads them in with Tesseract.
        self._folder = folder
        self._batches = [Files(*one) for one in current["batches"]]
        self._first_files = [one.first_file for one in self._batches]
        listed = {one.path for one in self._batches}
        # A batch that is open also holds some of its text. That of a file that was withdrawn has to go.
        kept = list(before._opened.items()) if before and before.withdrawn == self.withdrawn else []
        self._opened: OrderedDict[str, Batch] = OrderedDict((path, batch) for path, batch in kept if path in listed)
        self._lock = threading.Lock()
        same = before if before and before.current["words"] == current["words"] and before.current["names"] == current["names"] else None
        self.words = same.words if same else Words(folder / WORDS, current["words"], WORDS)
        self.names = same.names if same else Words(folder / NAMES, current["names"], NAMES)
        self._frequencies: dict[tuple[str, str], int] = {}
        self.vectors: dict[str, Any] | None = current.get(VECTORS)
        # Only those that are still listed, so that a file of vectors that was cleaned away is let go.
        held = before._vectors_open if before else {}
        self._vectors_open = {name: held[name] for name in (self.vectors["batches"] if self.vectors else ()) if name in held}

    @cached_property
    def meaning(self) -> Meaning | None:
        """The vectors, when this shelf has any."""
        if self.vectors is None:
            return None
        from .meaning import Meaning

        found = Meaning(self._folder / VECTORS, self.vectors, self.gone, self._vectors_open)
        self._vectors_open = found.parts
        return found

    def _batch(self, place: int) -> Batch:
        one = self._batches[place]
        with self._lock:
            batch = self._opened.get(one.path)
            if batch is None:
                batch = self._opened[one.path] = Batch(self._folder / "text" / one.path, one.first_file, one.first_row)
            self._opened.move_to_end(one.path)
            while len(self._opened) > _MOST_OPEN:
                self._opened.popitem(last=False)
        return batch

    def batch_of(self, number: int) -> Batch:
        return self._batch(bisect.bisect_right(self._first_files, number) - 1)

    def file(self, number: int) -> dict[str, Any]:
        return self.batch_of(number).facts(number)

    def text(self, number: int) -> str:
        return self.batch_of(number).text(number).decode()

    def passage(self, row: int, number: int) -> tuple[Passage, str]:
        return self.batch_of(number).passage(row, number)

    def around(self, row: int, number: int, margin: int) -> tuple[Passage, str, int]:
        return self.batch_of(number).around(row, number, margin)

    def find(self, field: str, values: str | list[str], limit: int = 1_000_000) -> list[int]:
        """The files with one of these values, in the order in which they were added."""
        names = self.names
        query = names.term(field, values) if isinstance(values, str) else names.any_of(field, values)
        return self.alive(query, limit)

    def starting(self, field: str, opening: str) -> list[int]:
        """The files whose value begins with these letters or digits."""
        return self.alive(tantivy.Query.regex_query(self.names.schema, field, f"{opening}.*"))

    def alive(self, query: tantivy.Query, limit: int = 100_000_000) -> list[int]:
        return sorted(number for _, number in self.names.rows(query, limit, "file") if number not in self.gone)

    def frequency(self, kind: str, word: str) -> int:
        """In how many entries a word stands. Those of files that are gone don't count, also while the index still holds them."""
        found = self._frequencies.get((kind, word))
        if found is None:
            index = self.words if kind == WORDS else self.names
            term = index.term("words", word)
            found = index.searcher.doc_freq("words", word) if index.entries == index.whole else index.count(term)
            if found and self.gone:
                found -= index.count(tantivy.Query.boolean_query(
                    [(tantivy.Occur.Must, term), (tantivy.Occur.Must, index.any_of("file", sorted(self.gone)))]))
            if len(self._frequencies) > 10_000:
                self._frequencies.clear()
            self._frequencies[kind, word] = found
        return found

    @cached_property
    def states(self) -> dict[str, int]:
        """How many files there are in each state. One that has changed since it was read is waiting."""
        counts = {state: self.names.count(self.names.term("state", state)) for state in STATES}
        for number in self.gone:
            if self.names.count(self.names.term("file", number)):
                counts[self.file(number)["state"]] -= 1
        for number in self.changed - self.gone:
            counts[self.file(number)["state"]] -= 1
            counts[WAITING] += 1
        return counts

    def screened_before(self, rules: str) -> int:
        """How many files were screened with other rules than these."""
        return self._in([one.screening != rules for one in self._batches])

    def masked_before(self, rules: str) -> int:
        """How many files were masked with other rules than these."""
        return self._in([one.masking != rules for one in self._batches])

    def _in(self, batches: list[bool]) -> int:
        """How many files there are in the batches that are marked."""
        if not any(batches):  # A shelf without files has no batches either.
            return 0
        ends = [*self._first_files[1:], self.current["next_file"]]
        old = [(one.first_file, end) for one, end, marked in zip(self._batches, ends, batches, strict=True) if marked]
        found = sum(self.names.count(tantivy.Query.range_query(self.names.schema, "file", tantivy.FieldType.Unsigned, first, end - 1))
                    for first, end in old)
        return found - sum(any(first <= number < end for first, end in old) for number in self.gone if self.names.count(self.names.term("file", number)))

    @cached_property
    def waiting_for_scans(self) -> int:
        """How many files have pages whose picture is still to be read, or read again, when this shelf reads pictures."""
        return len(self.find("scanned", self.to_scan)) if self.scans else 0

    @cached_property
    def to_scan(self) -> list[str]:
        """The marks of files with such pages."""
        return ["yes", *(kind for kind in self.current.get("kinds", []) if not fits(kind, setting(self.scans, self.languages)))]

    @property
    def files(self) -> int:
        return sum(self.states.values())

    def with_text(self, first: int, end: int) -> tantivy.Query:
        """Those of the files with these numbers whose whole text is here."""
        return tantivy.Query.boolean_query([
            (tantivy.Occur.Must, self.names.term("state", READY)),
            (tantivy.Occur.Must, tantivy.Query.range_query(self.names.schema, "file", tantivy.FieldType.Unsigned, first, max(first, end - 1)))])

    @cached_property
    def by_meaning(self) -> tuple[int, int]:
        """How many files can be found by meaning, and how many can't yet, although their whole text is here."""
        if self.vectors is None:
            return 0, 0
        upto, end = self.vectors["upto"], self.current["next_file"]
        done, todo = (self.names.count(self.with_text(first, stop)) if first < stop else 0 for first, stop in ((1, upto), (upto, end)))
        for number in self.gone:
            if self.names.count(self.names.term("file", number)) and self.file(number)["state"] == READY:
                done, todo = (done - 1, todo) if number < upto else (done, todo - 1)
        return done, todo


ANEW = "Delete its folder, then run shelf build. Files that were taken out with remove-file have to be taken out again."


class Shelf:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        try:
            about = json.loads((folder / "shelf.json").read_bytes())
            self._secret = (folder / "secret").read_bytes()
        except OSError:
            raise ShelfError("no_shelf", f"There is no shelf in {folder}.", "Make one with shelf build, or name another.") from None
        except ValueError:
            about = {}
        if about.get("format") != FORMAT:
            raise ShelfError("other_format", f"The shelf {folder.name} was made by another version of the app, or is damaged.", ANEW)
        self.name: str = about["name"]
        self.root = Path(about["root"])
        self.redacts: bool = about["redact"]
        self.build: str = about["build"]
        self.seal = Seal(self._secret)
        self._snapshot: Snapshot | None = None
        self._lock = threading.Lock()

    @classmethod
    def make(cls, folder: Path, name: str, root: Path, redact: bool) -> Shelf:
        if not is_name(name):
            raise ShelfError("bad_name", f"{name!r} can't be the name of a shelf.", "Use letters, digits, blanks, dots and hyphens.")
        for one in (folder, folder / WORDS, folder / NAMES, folder / "text"):
            one.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not (folder / "secret").exists():
            write_whole(folder / "secret", os.urandom(32))
        write_whole(folder / "shelf.json", json.dumps({"format": FORMAT, "name": name, "root": str(root), "redact": redact, "build": ""}).encode())
        shelf = cls(folder)
        shelf.begin()
        return shelf

    @property
    def masks(self) -> str:
        """The masking rules of today, or nothing when this shelf keeps personal data."""
        return masking_rules() if self.redacts else ""

    def begin(self) -> None:
        """Files are counted from 1 again. A reader that has this shelf open sees by the new letters that it's another one."""
        self.build = os.urandom(8).hex()
        about = {**json.loads((self.folder / "shelf.json").read_bytes()), "build": self.build}
        write_whole(self.folder / "shelf.json", json.dumps(about).encode())

    def read_current(self) -> dict[str, Any] | None:
        try:
            return json.loads((self.folder / "current").read_bytes())
        except FileNotFoundError:
            return None

    def snapshot(self) -> Snapshot:
        """The newest state. When its files were cleaned away in the meantime, there is a newer one."""
        for _ in range(20):
            current = self.read_current()
            if current is None:
                raise ShelfError("shelf_is_empty", f"The shelf {self.name} holds nothing yet.",
                                 "Wait until shelf build has listed the files. A container has to be started again after its shelf was deleted.")
            if current["build"] != self.build:
                raise MadeAnew(self.name)
            with self._lock:
                if self._snapshot is not None and self._snapshot.current == current:
                    return self._snapshot
                try:
                    self._snapshot = Snapshot(self.folder, current, self._snapshot)
                    return self._snapshot
                except FileNotFoundError:
                    pass
            time.sleep(0.01)
        raise self.damaged()

    def damaged(self) -> ShelfError:
        return ShelfError("shelf_is_damaged", f"Files of the shelf {self.name} are missing, or were taken out just now.",
                          f"Try again. If that doesn't help, run shelf update. If that fails as well: {ANEW}")

    def builder_lock(self) -> FileLock:
        return FileLock(self.folder / "builder.lock", mode=0o600)

    def publish_lock(self) -> FileLock:
        return FileLock(self.folder / "publish.lock", mode=0o600)

    def swap(self, current: dict[str, Any]) -> None:
        """Make this the state that everyone sees. Only while the publish lock is held."""
        write_whole(self.folder / "current", json.dumps(current, separators=(",", ":")).encode())

    def id_of(self, path: str) -> str:
        """The name of a file for callers. The same after every update, and another one in every shelf."""
        return self.seal.of("file", path)[:32]

    def sweep(self) -> None:
        """Delete what no state names any more. Only while the publish lock is held."""
        current = self.read_current()
        vectors = current and current.get(VECTORS)
        listed = {"text": {one[0] for one in current["batches"]} if current else set(),
                  VECTORS: {*vectors["batches"], vectors["gone"]} if vectors else set()}
        for kind in (WORDS, NAMES):
            listed[kind] = set(files_of(current[kind])) if current else set()
        for kind, names in listed.items():
            for path in (self.folder / kind).glob("*"):
                if path.name not in names:
                    path.unlink(missing_ok=True)


def shelves_dir(data_dir: Path) -> Path:
    chosen = os.environ.get("JR_SHELVES_DIR")
    return Path(chosen).expanduser().absolute() if chosen else data_dir / "shelves"


def shelf_folders(folder: Path) -> list[Path]:
    return sorted(path.parent for path in folder.glob("*/shelf.json"))

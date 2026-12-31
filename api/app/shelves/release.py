"""A person looks at a file that screening holds back, releases it, or takes that back.

``current`` keeps the releases, by the ids of the files. Each is for one state of one file and for what the person was shown of it.
The text of a held file isn't on the shelf, so it is read from the file again, in the process that reads all files.
"""

from __future__ import annotations

import errno
import json
import os
import pwd
import tempfile
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from ..core.pii_detector import mask_texts
from ..core.source_screening import scan_document_text
from . import findings, scanning
from .build import Builder, Found, Reader, Readers, _Pictures, look, taken_out, type_of
from .reading import WITHHELD, sha256_of
from .store import SCANS, Shelf, ShelfError, Snapshot, key

Say = Callable[[str], None]


class Held(NamedTuple):
    id: str
    path: str  # As it may be shown.
    by_name: bool  # Its name alone holds it back.
    release: dict[str, Any]  # One that has ended, or that the next update follows. Mostly there is none.


class Looked(NamedTuple):
    """What a person is shown of a file."""

    facts: dict[str, Any]
    path: str
    file: Path
    state: str
    reason: str
    sha256: str
    rules: str
    blocks: list[list[tuple[bool, str]]]
    texts: dict[str, list[list[int]]]  # The places of the sentences, by the name of the text. Two when some pages are pictures.
    complete: bool  # Whether all that was found is in the blocks.
    phrases: int  # That are taken out of the text on every shelf.
    pictures: str  # Why pages that are pictures were not read.


def may_release(shelf: Shelf) -> bool:
    return may_take_back(shelf) and os.access(shelf.folder.parent, os.W_OK)


def may_take_back(shelf: Shelf) -> bool:
    """Also when the log beside the shelf can't be written."""
    return os.access(shelf.folder, os.W_OK)


def _path(shelf: Shelf, facts: dict[str, Any]) -> str:
    """It may have been masked with older rules."""
    return mask_texts(facts["path"])[0] if shelf.redacts else facts["path"]


def on(shelf: Shelf) -> tuple[list[Held], list[Held]]:
    """The files that are held back, and those that a person has released."""
    seen = shelf.snapshot()
    releases = findings.decisions(seen.current)
    held = [Held(facts["id"], _path(shelf, facts), scan_document_text("", facts["path"], False).detected, releases.get(facts["id"], {}))
            for facts in map(seen.file, seen.find("state", WITHHELD))]
    released = [Held(facts["id"], _path(shelf, facts), False, releases[facts["id"]])
                for facts in map(seen.file, seen.find("id", [*releases])) if facts["state"] != WITHHELD and (facts.get("released") or "mark" in releases[facts["id"]])]
    return sorted(held, key=lambda one: one.path), sorted(released, key=lambda one: one.path)


def _called(shelf: Shelf, seen: Snapshot, name: str) -> dict[str, Any]:
    path = Path(name).expanduser()
    inside = path.relative_to(shelf.root).as_posix() if path.is_absolute() and path.is_relative_to(shelf.root) else name
    numbers = seen.find("id", [name.lower(), shelf.id_of(inside)]) or seen.find("path", key(name)) or seen.find("called", key(name))
    if not numbers and len(name) >= 8 and name.isascii() and name.isalnum():
        numbers = seen.starting("id", name.lower())
    if len(numbers) != 1:
        raise ShelfError("several_documents" if numbers else "document_not_found", f"{len(numbers) or 'No'} files are called {name!r}.",
                         "Give the letters in front of its name in the list.")
    return seen.file(numbers[0])


def _found(shelf: Shelf, facts: dict[str, Any]) -> Found:
    """The file itself. Its name on the shelf can be masked, and then only a look through the folder tells which one it is."""
    path = facts["path"]
    if shelf.id_of(path) != facts["id"]:
        path = next((one.path for one in look(shelf.root, shelf.folder)[0] if shelf.id_of(one.path) == facts["id"]), "")
    try:
        info = (shelf.root / path).stat(follow_symlinks=False)
    except OSError:
        info = None
    if not path or info is None:
        raise ShelfError("file_missing", "The file is not in the folder any more, or can't be opened.", "Nothing was changed.")
    return Found(path, info.st_mtime_ns, info.st_size)


def look_at(shelf: Shelf, name: str, say: Say) -> Looked:
    """Read a file that is held back, as an update would, and give what holds it."""
    seen = shelf.snapshot()
    facts = _called(shelf, seen, name)
    if facts["state"] != WITHHELD:
        raise ShelfError("not_held", "This file is not held back.", "Nothing was changed.")
    one = _found(shelf, facts)
    job = {"do": "look", "path": os.fsencode(shelf.root / one.path).hex(), "name": os.fsencode(one.path).decode("utf-8", "replace"),
           "type": type_of(one.path), "redact": shelf.redacts, "first": False}
    reader = Reader("app.shelves.reading", {})
    try:
        told = _ask(reader, job)
        every, pictures = [told], ""
        if seen.scans and told["to_scan"]:
            pictures = scanning.problem(seen.scans, seen.languages)
            if not pictures:
                with tempfile.TemporaryDirectory(prefix="jr-look-") as folder:
                    pages = _read_pictures(seen, facts, one, Path(folder) / "pages", job, told["to_scan"], say)
                    every.append(_ask(reader, {**job, "pictures": str(pages)}))
    finally:
        reader.close()
    blocks: list[list[tuple[bool, str]]] = []
    for each in reversed(every):  # The whole text first. What only its typed part holds comes behind it.
        shown = [part for block in blocks for found, part in block if found]
        blocks += [block for block in each["blocks"] or [] if any(found and part not in shown for found, part in block)]
    holding = [each["found"] for each in every if each["found"]]
    return Looked(facts, _path(shelf, facts), shelf.root / one.path, every[-1]["state"] if not holding else WITHHELD, every[-1]["reason"] or "",
                  told["sha256"] or "", told["rules"], blocks, {found["text"]: found["places"] for found in holding},
                  bool(holding) and all(map(findings.can_be_released, holding)) and len({each["sha256"] for each in every}) == 1,
                  every[-1]["phrases"] or 0, pictures)


def _ask(reader: Reader, job: dict[str, Any]) -> dict[str, Any]:
    if not (data := reader.ask(job)):
        raise ShelfError("not_readable", "The file could not be read: the reader ended over it.", "It stays held back.")
    return json.loads(data)


def _read_pictures(seen: Snapshot, facts: dict[str, Any], one: Found, path: Path, job: dict[str, Any], to_scan: str, say: Say) -> Path:
    pages = scanning.pages_in(to_scan)
    say(f"Reading {len(pages)} pages from their pictures ...")
    kept = _Pictures(facts, one, path, pages, wanted=scanning.setting(seen.scans, seen.languages), failed=set())
    kept.begin({})
    careful = scanning.careful_tools() if seen.scans == scanning.CAREFUL else None
    readers = Readers(min(len(pages), os.cpu_count() or 1))
    try:
        readers.add([{**job, "do": "scan", "page": page, "careful": careful, "languages": seen.languages} for page in pages])
        while readers.open:
            if (got := readers.results(1)) is not None:
                kept.keep(got[0]["page"], got[1])
    finally:
        readers.close()
    return path


# Decisions


def release(shelf: Shelf, looked: Looked) -> str:
    """Release a file for what was shown of it. Gives the mark of the release. It is on the shelf when ``put`` or an update has read it."""
    mark, one_id = os.urandom(8).hex(), looked.facts["id"]
    with shelf.publish_lock():
        seen = shelf.snapshot()
        held = seen.find("id", one_id)
        if not held or seen.file(held[0])["state"] != WITHHELD:
            raise ShelfError("not_held", "This file is not held back any more.", "Nothing was changed.")
        try:
            same = os.path.realpath(looked.file) == str(looked.file) and sha256_of(looked.file) == looked.sha256
        except OSError:
            same = False
        if not looked.complete:
            raise ShelfError("not_all_shown", "Not all of what holds this file back can be shown.", "It stays held back.")
        if not same:
            raise ShelfError("file_changed", "The file has changed since you looked at it.", "It stays held back. Look at it again.")
        who = {**_who(), "at": _now()}
        _log(shelf, {"action": "release", **who, "file": looked.path, "document_id": one_id, "sha256": looked.sha256, "screening": looked.rules})
        _keep(shelf, seen.current, {**findings.decisions(seen.current), one_id: {
            "mark": mark, "sha256": looked.sha256, "texts": looked.texts, "rules": looked.rules, **who}})
    return mark


class Taken(NamedTuple):
    facts: dict[str, Any]  # What the shelf knew of the file.
    path: str
    noted: bool  # Whether there is a line for it in the log.


def _not_taken_back(error: OSError, answers: bool) -> ShelfError:
    full = error.errno in (errno.ENOSPC, errno.EDQUOT)
    now = "This file is STILL in the answers." if answers else "This file is STILL released, and the next shelf update puts it in the answers."
    why = "the disk is full" if full else f"the shelf could not be written: {error.strerror or error}"
    return ShelfError("not_taken_back", f"{now} Its release could not be taken back, because {why}.",
                      f"{'Make room on the disk that holds the shelf' if full else 'Put that right'}, then run the same command again.")


def take_back(shelf: Shelf, name: str) -> Taken:
    """Hold a file back again, at once."""
    try:
        return _take_back(shelf, name)
    except OSError as error:
        raise _not_taken_back(error, _called(shelf, shelf.snapshot(), name)["state"] != WITHHELD) from None


def _take_back(shelf: Shelf, name: str) -> Taken:
    """The line in the log comes afterwards, so that nothing about the log can stand in the way."""
    with shelf.publish_lock():
        seen = shelf.snapshot()
        facts, releases = _called(shelf, seen, name), findings.decisions(seen.current)
        one, path = releases.get(facts["id"], {}), _path(shelf, facts)
        if "mark" not in one and (facts["state"] == WITHHELD or not facts.get("released")):
            raise ShelfError("not_released", "Nobody has released this file.", "Nothing was changed.")
        current = seen.current if facts["state"] == WITHHELD else taken_out(seen.current, [facts])
        try:
            _keep(shelf, current, {one_id: kept for one_id, kept in releases.items() if one_id != facts["id"]})
        except OSError:
            if (shelf.read_current() or seen.current)["generation"] == seen.current["generation"]:
                raise  # Else it was written, and only the last step went wrong.
        noted = True
        try:
            _log(shelf, {"action": "take back", **_who(), "at": _now(), "file": path, "document_id": facts["id"], "sha256": one.get("sha256", ""),
                         "screening": one.get("rules", "")})
        except OSError:
            noted = False
        with suppress(OSError):
            for kept in (shelf.folder / SCANS).glob(f"{facts['id']}.*"):
                kept.unlink(missing_ok=True)
    return Taken(facts, path, noted)


def put(shelf: Shelf, facts: dict[str, Any], say: Say) -> str:
    """Bring one file on the shelf in line with the decision now. Gives its state, or nothing when a run is changing the shelf."""
    try:
        with Builder(shelf, readers=1, say=say) as builder:
            builder.read_again(_found(shelf, facts), facts["id"])
    except ShelfError as error:
        if error.code != "already_building":
            raise
        return ""
    seen = shelf.snapshot()
    return seen.file(numbers[0])["state"] if (numbers := seen.find("id", facts["id"])) else "missing"


def _keep(shelf: Shelf, current: dict[str, Any], releases: dict[str, Any]) -> None:
    now = shelf.read_current() or current
    shelf.swap({**current, "generation": now["generation"] + 1, "released": releases})


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _who() -> dict[str, str]:
    """The account, and the one that signed in at this terminal when that is another. Neither comes from the environment."""
    account = str(os.getuid())
    with suppress(KeyError):
        account = pwd.getpwuid(os.getuid()).pw_name
    login = account
    with suppress(OSError):
        login = os.getlogin()
    return {"account": account, **({"login": login} if login != account else {})}


def log_of(shelf: Shelf) -> Path:
    return shelf.folder.parent / f"{shelf.folder.name}.releases.log"


def _log(shelf: Shelf, entry: dict[str, Any]) -> None:
    """A release writes this first, so that nothing is ever released without a line here."""
    with open(os.open(log_of(shelf), os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600), "a", encoding="utf-8") as file:
        file.write(json.dumps({"at": entry["at"], **entry}) + "\n")
        file.flush()
        os.fsync(file.fileno())

"""The commands on shelves. They run in the calling process, need no service and write nothing on a shelf."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Any

from ..core.places import Places
from ..core.words import _JOINED_LETTER, question_words, words
from ..shelves import search
from ..shelves.reading import EMPTY, FAILED, PART, READY, SCAN, WAITING, WITHHELD, index_words
from ..shelves.store import Shelf, ShelfError, Snapshot, key
from .answers import _LABELS, STRONG, WEAK, Answers, _Cursor, _Page, _quoted, _round, _sentences, _share
from .citations import Citation, Seal, parse, version_name
from .contract import (
    EVIDENCE_IN_SHORT,
    EVIDENCE_RULE,
    FOUND,
    NO_ACCESS,
    NOT_READY,
    NOTHING,
    UNTRUSTED,
    AgentError,
    check,
    envelope,
    error_body,
    serialize,
)
from .fold import Folded
from .quotes import places
from .view import MISSING, Closed, View
from .view import WITHHELD as HELD_BACK

logger = logging.getLogger(__name__)

_MOST_VIEWS = 64
_MOST_READ = 50_000  # So many passages are compared letter by letter for one find.
_MOST_NAMED = 100
_MOST_WISHES = 200
_TRIES = 5
_HINTS = {
    "other_index": "Name the shelf that it comes from with --shelf.",
    "document_withheld": "It may hold orders to a language model. A person can look at the file itself.",
    "no_documents": "Look at the status, or run shelf update.",
}


@dataclass(frozen=True, kw_only=True)
class ShelfView(View):
    seal: Seal
    found_headings: tuple[list[int], list[str]]
    file: Path | None  # Not when a part of its path is masked.
    part: tuple[str, int] | None  # The version and length of the first pages, when they were there before the rest.

    @cached_property
    def headings(self) -> tuple[list[int], list[str]]:
        return self.found_headings


class ShelfGate:
    """The way to the files of the shelves that were named, for one request. What is on no such shelf doesn't exist here."""

    def __init__(self, shelves: list[Shelf], views: OrderedDict[tuple[str, int], ShelfView], lock: threading.Lock) -> None:
        self.shelves = shelves
        self.seen: list[Snapshot] = [shelf.snapshot() for shelf in shelves]
        self._views, self._lock = views, lock

    def find(self, field: str, value: str) -> list[tuple[int, dict[str, Any]]]:
        """The files with this name, in the order of the shelves, whether their text may be shown or not."""
        return [(place, seen.file(number)) for place, seen in enumerate(self.seen) for number in seen.find(field, value)]

    def open(self, document_id: str) -> ShelfView:
        for place, facts in self.find("id", document_id):
            return self.view(place, facts)
        raise Closed(MISSING)

    def view(self, place: int, facts: dict[str, Any]) -> ShelfView:
        if facts["state"] not in (READY, PART):
            raise Closed(HELD_BACK if facts["state"] == WITHHELD else MISSING)
        shelf, number = self.shelves[place], facts["number"]
        with self._lock:
            view = self._views.get((shelf.seal.index, number))
            if view is not None:
                self._views.move_to_end((shelf.seal.index, number))
                return view
        view = _view(shelf, self.seen[place], facts)
        with self._lock:
            self._views[shelf.seal.index, number] = view
            while len(self._views) > _MOST_VIEWS:
                self._views.popitem(last=False)
        return view


def _view(shelf: Shelf, seen: Snapshot, facts: dict[str, Any]) -> ShelfView:
    batch = seen.batch_of(facts["number"])
    known, headings = batch.more(facts["number"], "places"), batch.more(facts["number"], "headings")
    kind, spans, labels = known or ("", [], {})
    day = str(facts["day"])
    return ShelfView(
        id=facts["id"], title=PurePosixPath(facts["path"]).name, path=facts["path"], text=seen.text(facts["number"]),
        version=facts["text_sha256"], file_sha256=facts["sha256"], type=facts["type"], date=f"{day[:4]}-{day[4:6]}-{day[6:]}", trust="untrusted",
        places=Places(kind, [(name, start, end) for name, start, end in spans]) if known else None,
        labels={int(number): label for number, label in labels.items()}, scanned=frozenset(), redacted=shelf.redacts,
        filtered=facts["filtered"], seal=shelf.seal, found_headings=tuple(headings or ([], [])),
        file=None if "\u2588" in facts["path"] else shelf.root / facts["path"], part=tuple(facts["part"]) if facts.get("part") else None)


class ShelfLayer(Answers):
    """The commands on one or many shelves, always in the same order."""

    def __init__(self, shelves: Iterable[Shelf]) -> None:
        self._shelves = sorted(shelves, key=lambda shelf: (shelf.name, shelf.seal.index))
        self._views: OrderedDict[tuple[str, int], ShelfView] = OrderedDict()
        self._lock = threading.Lock()
        seals = [shelf.seal for shelf in self._shelves]
        self._seal = seals[0] if len(seals) == 1 else Seal("".join(seal.of("shelves") for seal in seals).encode())
        self.index = " ".join(seal.index for seal in seals)
        self._name = " ".join(f"--shelf {_quoted(shelf.name)}" for shelf in self._shelves)

    def ask(self, command: str, args: dict[str, Any], progress: Callable[[str], None] | None = None) -> tuple[int, str]:
        """The exit code and the body, as the service of the app gives them."""
        try:
            args = check(command, args)
            code, content = self._run(command, args)
            body = envelope(command, code, content)
        except AgentError as error:
            code, body = error.exit_code, error_body(command, self._here(error))
        except ShelfError as error:
            code, body = NOT_READY, error_body(command, AgentError(NOT_READY, error.code, str(error), error.hint, "jr-autorag shelf status"))
        except Exception as error:
            logger.exception("The command %s failed", command)
            code, body = NOT_READY, error_body(command, AgentError(
                NOT_READY, "failed", f"{command} stopped because of an error in the app ({type(error).__name__}).", "Try again.",
                "jr-autorag shelf status"))
        return code, serialize(body)

    def close(self) -> None:
        """Nothing to close. The service of the app has a connection here."""

    def _here(self, error: AgentError) -> AgentError:
        """The same advice for shelves."""
        found = error.error
        found["hint"] = _HINTS.get(found["code"], found["hint"])
        if "example" in found:
            found["example"] = found["example"].replace("jr-autorag ", f"jr-autorag {self._name} ", 1)
        return error

    def _run(self, command: str, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        run: dict[str, Callable[[ShelfGate, dict[str, Any]], tuple[int, dict[str, Any]]]] = {
            "search": self._search, "find": self._find, "read": self._read, "verify": self._verify, "cite": self._cite, "status": self._status,
        }
        if command not in run:
            raise AgentError(NO_ACCESS, "read_only", "Shelves are only read here.", "Add files to the folder of the shelf, then run shelf update.")
        for left in reversed(range(_TRIES)):
            try:
                return run[command](ShelfGate(self._shelves, self._views, self._lock), args)
            except FileNotFoundError:  # The shelf was cleaned up at this moment, and there is a newer state.
                if not left:
                    raise
                time.sleep(0.05)
        raise AssertionError

    # What stands in every answer

    def _seal_of(self, view: View) -> Seal:
        assert isinstance(view, ShelfView)
        return view.seal

    def _version(self, gate: ShelfGate) -> str:
        return self._seal.of("state", *(f"{shelf.seal.index} {seen.generation}" for shelf, seen in zip(self._shelves, gate.seen, strict=True)))[:12]

    def _index_name(self, gate: ShelfGate) -> dict[str, Any]:
        return {"id": self.index, "version": self._version(gate)}

    def _index_block(self, gate: ShelfGate) -> dict[str, Any]:
        shelves = [{"name": shelf.name, "id": shelf.seal.index, "documents": _shown(seen), "waiting": _to_read(seen)}
                   for shelf, seen in zip(self._shelves, gate.seen, strict=True)]
        waiting = sum(one["waiting"] for one in shelves)
        return {**self._index_name(gate), "documents": sum(one["documents"] for one in shelves), "waiting": waiting, "complete": not waiting,
                "shelves": shelves}

    def _still_reading(self, index: dict[str, Any]) -> list[str]:
        """Said with every answer while it is true."""
        if index["complete"]:
            return []
        read = index["documents"] - index["waiting"]
        return [f"{read} of {index['documents']} files are read so far, so later results can differ. See status."]

    # Which files

    def _called(self, gate: ShelfGate, name: str) -> list[str]:
        found = self._files_called(gate, name)
        open_ = [facts["id"] for _, facts in found if facts["state"] in (READY, PART)]
        if not open_:
            state = found[0][1]["state"]
            if state == WITHHELD:
                raise AgentError(NO_ACCESS, "document_withheld", "Screening holds this document back.", "")
            why = {WAITING: "It was not read yet.", SCAN: "Its pages are pictures, which are not read yet.", EMPTY: "It holds no text."}
            raise AgentError(NOT_READY if state == WAITING else NOTHING, "no_text", why.get(state, f"It could not be read: {found[0][1].get('reason')}."),
                             "See the status.", "jr-autorag status", "place")
        return open_

    def _files_called(self, gate: ShelfGate, name: str) -> list[tuple[int, dict[str, Any]]]:
        for field, value in (("id", name.lower()), ("path", key(name)), ("called", key(name))):
            if found := gate.find(field, value):
                return found
        if len(name) >= 8 and name.isalnum() and name.isascii():
            found = [(place, seen.file(number)) for place, seen in enumerate(gate.seen) for number in seen.starting("id", name.lower())[:_MOST_NAMED]]
            if found:
                return found
        raise AgentError(NOTHING, "document_not_found", f"No document is called {name!r}.",
                         "Use the document_id, title or path from a search result.", f"jr-autorag search {_quoted(name)} --per-document one", "document")

    def _asked_for(self, gate: ShelfGate, args: dict[str, Any]) -> list[search.Which]:
        if not any(_shown(seen) for seen in gate.seen):
            raise AgentError(NOT_READY, "no_documents", "These shelves hold no document that can be shown.", "", "jr-autorag status")
        named: list[set[int]] = [set() for _ in gate.seen]
        for name in args["document"]:
            for place, facts in self._files_called(gate, name):
                named[place].add(facts["number"])
        return [search.which(seen, frozenset(files) if args["document"] else None, args) for seen, files in zip(gate.seen, named, strict=True)]

    # search

    def _search(self, gate: ShelfGate, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        chosen, index = self._asked_for(gate, args), self._index_block(gate)
        cursor = _Cursor(self._seal, index["version"], "search", args, "jr-autorag search " + _quoted(args["question"]))
        asked = list(dict.fromkeys(question_words(args["question"])))
        found, weights = search.candidates(gate.seen, chosen, asked) if asked else ([], {})
        page, least = _Page(args, cursor), _LABELS.index(args["min_evidence"])
        seen: set[str] = set()
        left_out = best = 0
        for number, ranked in enumerate(search.rank(found, asked)):
            one = ranked.candidate
            if args["per_document"] == "one" and one.facts["id"] in seen:
                continue
            view = gate.view(one.shelf, one.facts)
            start, end = view.clip(one.passage.start, one.passage.start + one.passage.letters)
            if start >= end:
                continue
            quote = view.text[start:end]
            held_here = " ".join(index_words(view.text, start, end))
            share, held = _share(weights, f"{held_here}\n{view.title}\n{one.facts['title']}\n{view.section(start, end)}")
            label = 2 if share >= STRONG else 1 if share >= WEAK else 0
            seen.add(view.id)
            if label < least:
                left_out += number >= cursor.offset
                continue
            result = {
                "rank": 0, "score": _round(ranked.score), "evidence": _LABELS[label], **self._source(view, full=args["explain"]),
                **self._on(gate, one.shelf), **self._at(view, start, end), "quote": quote, **self._marks(view), **_so_far(one.facts),
                **({"score_parts": {name: {"score": _round(score)} for name, score in ranked.parts.items()},
                    "words_found": sorted(held), "words_missing": sorted(set(weights) - held), "word_share": round(share, 3)}
                   if args["explain"] else {}),
            }
            if not page.add(number, result):
                break
            best = max(best, label)
        content: dict[str, Any] = {
            "question": args["question"], "index": index,
            "ranking": {"profile": args["profile"], "used": "words", "search_model": None, "reranking_model": None},
            "evidence": {"label": _LABELS[best], "calibrated": False, "rule": EVIDENCE_RULE if args["explain"] else EVIDENCE_IN_SHORT},
            "notice": UNTRUSTED, "results": page.results, "looked_at": len(found), "left_out": left_out, "next_cursor": page.next_cursor,
        }
        if asked and (without := search.unread(gate.seen, chosen, asked, (WAITING, SCAN, FAILED), 5)):
            content["not_read"] = [{**self._on(gate, place), "document_id": facts["id"], "path": facts["path"], "reason": _why(facts)}
                                   for place, facts in without]
        if warnings := self._still_reading(index):
            content["warnings"] = warnings
            self._wish(gate, chosen, asked)
        if not page.results:
            content["hint"] = (
                f"{left_out} passages with weaker evidence were left out. See them with --min-evidence none, or ask in other words."
                if left_out else "Nothing fits. Ask in other words, drop a filter, or look for exact words with find.")
        return (FOUND if page.results and best else NOTHING), content

    def _on(self, gate: ShelfGate, place: int) -> dict[str, Any]:
        return {"shelf": self._shelves[place].name}

    def _wish(self, gate: ShelfGate, chosen: list[search.Which], asked: list[str]) -> None:
        """Ask the builder to read the files next whose names fit. Only it makes the folder for that, and only when it listens."""
        for place, (shelf, seen, one) in enumerate(zip(self._shelves, gate.seen, chosen, strict=True)):
            folder = shelf.folder / "wanted"
            if not asked or not os.access(folder, os.W_OK):
                continue
            ids = [facts["id"] for _, facts in search.unread([seen], [one], asked, (WAITING, PART), _MOST_WISHES)]
            if ids:
                try:
                    beside = folder / f".{os.getpid()}-{threading.get_ident()}-{place}"
                    beside.write_text("\n".join(ids))
                    beside.replace(folder / f"{time.time_ns()}")
                except OSError:
                    pass  # The builder has just ended.

    # find

    def _find(self, gate: ShelfGate, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        chosen, index = self._asked_for(gate, args), self._index_block(gate)
        wanted = Folded(args["words"]).text.strip()
        asked = words(wanted)
        # One letter of an alphabet that joins its words is a part of the pairs in the index.
        inside = args["inside_words"] or any(len(word) == 1 and _JOINED_LETTER.match(word) for word in asked)
        margin = 400 + 4 * len(wanted)
        found, total, exact = [], 0, True
        for place, (seen, one) in enumerate(zip(gate.seen, chosen, strict=True)):
            holding, complete = search.holding(seen, one, asked, inside=inside, most=_MOST_READ)
            exact = exact and complete
            for number, row in holding:
                passage, text, first = seen.around(row, number, margin)
                folded = Folded(text)
                hits = []
                for low, high in places(wanted, folded, 0, len(text), parts=False, inside=args["inside_words"], match_case=args["match_case"]):
                    low, high = folded.span(low, high)
                    if passage.start <= first + low < passage.start + passage.letters:  # Else it belongs to the passage before or behind.
                        hits.append((first + low, first + high))
                if hits:
                    found.append((place, seen.file(number), hits))
                    total += len(hits)
        found.sort(key=lambda one: (key(one[1]["path"]), one[0], one[2][0]))
        page = _Page(args, _Cursor(self._seal, index["version"], "find", args, "jr-autorag find " + _quoted(args["words"])))
        everything = ((place, facts, hit) for place, facts, hits in found for hit in hits)
        for number, (place, facts, (low, high)) in enumerate(everything):
            if number < page.cursor.offset:
                continue
            view = gate.view(place, facts)
            start, end = view.clip(*_sentences(view.text, low, high))
            if not page.add(number, {
                **self._source(view), **self._on(gate, place), **self._at(view, start, end), "quote": view.text[start:end],
                "match": {"text": view.text[low:high], "start": low, "end": high}, **self._marks(view), **_so_far(facts),
            }):
                break
        content: dict[str, Any] = {
            "words": args["words"], "index": index, "notice": UNTRUSTED, "total": total,
            "documents_with_hits": len({(place, facts["number"]) for place, facts, _ in found}), "results": page.results, "next_cursor": page.next_cursor,
        }
        warnings = self._still_reading(index)
        if not exact:
            content["total_is_exact"] = False
            warnings.append(f"The words are so frequent that only the first {_MOST_READ} passages with them were looked at. Add words or a filter.")
        if warnings:
            content["warnings"] = warnings
        if not asked:
            content["hint"] = "Shelves are searched by words. Give at least one letter or digit."
        elif not total:
            content["hint"] = ("Not found with this spelling. The words can still stand there in another form, or inside longer ones: "
                               "try --inside-words, fewer words, or search for the meaning.")
        return (FOUND if total else NOTHING), content

    # read, verify and cite

    def _resolve(self, gate: ShelfGate, text: str) -> tuple[str, View | None, Citation | None]:
        citation = parse(text)
        if citation is None:
            return "bad_citation", None, None
        places_ = [place for place, shelf in enumerate(self._shelves) if shelf.seal.index == citation.index]
        if not places_:
            return "other_index", None, citation
        views, reason = [], ""
        for place in places_:
            for number in gate.seen[place].find("cite", citation.document):
                try:
                    views.append(gate.view(place, gate.seen[place].file(number)))
                except Closed as closed:
                    reason = reason or closed.reason
        for view in views:
            versions = [(view.version, len(view.text)), *([view.part] if view.part else [])]
            for version, length in versions:
                if version_name(view.seal.version(citation.document, version)) == citation.version:
                    start, end = view.clip(citation.start, min(citation.end, length))
                    return ("", view, citation) if start < end and citation.end <= length else ("bad_citation", None, None)
        if views:
            return "changed_document", views[0], citation
        return ("document_withheld" if reason == HELD_BACK else "document_missing"), None, citation

    def _link(self, view: View, start: int, end: int) -> str:
        assert isinstance(view, ShelfView)
        if view.file is None:
            return ""
        page = view.place(start, end).get("page")
        return view.file.as_uri() + (f"#page={page}" if page else "")

    # status

    def _status(self, gate: ShelfGate, _args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        index = self._index_block(gate)
        counts = Counter[str]()
        listed: dict[str, list[dict[str, Any]]] = {state: [] for state in (WAITING, FAILED, SCAN, WITHHELD)}
        for place, seen in enumerate(gate.seen):
            counts.update(seen.states)
            for state, named in listed.items():
                for number in seen.find("state", state, _MOST_NAMED)[:_MOST_NAMED - len(named)]:
                    facts = seen.file(number)
                    # The name of a file that is held back may be an order to a model as well.
                    name = {} if state == WITHHELD else {"title": PurePosixPath(facts["path"]).name, "path": facts["path"]}
                    named.append({"document_id": facts["id"], **self._on(gate, place), **name, "reason": _why(facts)})
        for one, shelf, seen in zip(index["shelves"], self._shelves, gate.seen, strict=True):
            one.update(status_of(shelf, seen))
        return (FOUND if index["documents"] and index["complete"] else NOT_READY), {
            "index": index,
            "documents": {"ready": counts[READY], "waiting": counts[WAITING] + counts[PART], "failed": counts[FAILED], "withheld": counts[WITHHELD],
                          "scans": counts[SCAN], "without_text": counts[EMPTY]},
            "passages": sum(seen.words.entries for seen in gate.seen), "waiting": listed[WAITING], "failed": listed[FAILED], "scans": listed[SCAN],
            "withheld": listed[WITHHELD],
            "models": {"search": {"name": None, "status": "not_used"}, "reranking": {"name": None, "status": "not_used"}},
            "read_only": True,
            "meaning": "While complete is false, documents are still being read and results can change." if index["documents"]
                       else "These shelves hold no document yet.",
        }


def _shown(seen: Snapshot) -> int:
    return seen.files - seen.states[WITHHELD]


def _to_read(seen: Snapshot) -> int:
    return seen.states[WAITING] + seen.states[PART]


def _so_far(facts: dict[str, Any]) -> dict[str, Any]:
    return {"first_pages_only": True} if facts["state"] == PART else {}


def _why(facts: dict[str, Any]) -> str:
    return {WAITING: "not read yet", SCAN: "scan, not read", WITHHELD: "held back by screening"}.get(facts["state"]) or facts.get("reason", "")


def status_of(shelf: Shelf, seen: Snapshot) -> dict[str, Any]:
    """How far a shelf is, and what could not be read, by cause."""
    run = seen.current["run"]
    failed = Counter(seen.file(number)["reason"] for number in seen.find("state", FAILED))
    return {
        **{state: count for state, count in seen.states.items()},
        "failed_because": dict(sorted(failed.items(), key=lambda one: (-one[1], one[0]))),
        "pages_not_read": sum(seen.file(number)["unread_pages"] for number in seen.find("scanned", "yes")),
        "other_files": run.get("others", {}), "folders_not_opened": run.get("closed_folders", 0),
        "redacted": shelf.redacts, "saved": run.get("saved"),
    }

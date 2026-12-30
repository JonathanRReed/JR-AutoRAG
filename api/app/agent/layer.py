"""The commands for agents, on the app's own search, screening and storage. No language model is called from here."""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import math
import os
import re
import time
import unicodedata
import urllib.parse
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import PurePath
from typing import TYPE_CHECKING, Any

from ..core.audit import AuditAction, AuditEntry, get_audit_log
from ..core.chunking import _sentence_spans
from ..core.documents import Document, content_sha256
from ..core.hybrid_retrieval import EmbeddingModelPreset
from ..core.masked import MaskedDocument
from ..core.words import _JOINED_LETTER, words
from .citations import Citation, Seal, looks_like_one, parse, version_name
from .contract import (
    BAD_INPUT,
    EVIDENCE_IN_SHORT,
    EVIDENCE_RULE,
    FOUND,
    NO_ACCESS,
    NOT_READY,
    NOTHING,
    QUOTE_NOTE,
    UNTRUSTED,
    AgentError,
    envelope,
    error_body,
    serialize,
)
from .contract import check as check_args
from .fold import Folded
from .gate import WITHHELD, Closed, Gate, View, Views, day_of
from .indexing import Progress, add_files
from .quotes import MOST_PAIRS, Pair, look_closely, look_for, nearest, pairs_in, places
from .show import place_in_words

if TYPE_CHECKING:
    from ..services import ServiceContainer

logger = logging.getLogger(__name__)

STRONG, WEAK = 0.7, 0.25
_LABELS = ("none", "weak", "strong")
_POOL = 100  # Without the reranking model, this many passages are looked at.
_MODEL_WAIT = 60.0
_SENTENCE_REACH = 1500
_LOADING = {"pending", "loading"}
_MOST_CHECKS = 200
_MOST_SHOWN = 600  # Characters of what an ellipsis left out.
_MOST_QUOTED = 240
_MANY_LETTERS = 5_000_000
_UNCHECKED = {"no_citation", "no_quote", "unclear_quote", "not_checked"}


def tokens_in(value: Any) -> int:
    """About as many as a model counts. The same for everyone, so that a limit always cuts at the same place."""
    return math.ceil(len((value if isinstance(value, str) else serialize(value)).encode()) / 4)


class Layer:
    """The commands on one opened index. A service that serves several indexes would hold one of these for each."""

    def __init__(self, container: ServiceContainer, *, read_only: bool = False) -> None:
        self._container = container
        self._views = Views()
        self._read_only = read_only
        self._indexing = asyncio.Lock()
        self._seal = Seal(container.document_store.index_secret())
        self.index = self._seal.index

    @property
    def busy(self) -> bool:
        """True while files are read or the search model still has some to read. Such a service must not stop."""
        engine = self._container.retrieval_engine
        return self._indexing.locked() or engine.loading() or engine._index_building or bool(self._unread())

    def _unread(self) -> set[str]:
        """What the search model is still going to read. Without that model, words are all there will be."""
        engine = self._container.retrieval_engine
        return set(self._container.ingest.unread()) if engine.has_embedder or engine.loading() else set()

    async def answer(self, command: str, args: dict[str, Any], user_id: str | None, progress: Progress, *,
                     admin: bool = False) -> tuple[int, str]:
        """The exit code and the body, which is the same for every caller."""
        began = time.perf_counter()
        try:
            args = check_args(command, args)
            if command == "index":
                code, content = await self._index(args, Gate(self._container, self._views, user_id, admin), progress)
            elif command == "search":
                code, content = await self._search(args, user_id, progress)
            else:
                code, content = await asyncio.to_thread(self._run, command, args, user_id)
            body = envelope(command, code, content)
        except AgentError as error:
            code, body = error.exit_code, error_body(command, error)
        except Exception as error:
            logger.exception("The command %s failed", command)
            failed = AgentError(NOT_READY, "failed", f"{command} stopped because of an error in the app ({type(error).__name__}).",
                                "Try again. If it stays, look at the log of the service.", "jr-autorag status")
            code, body = NOT_READY, error_body(command, failed)
        self._note(command, code, user_id, began)
        return code, serialize(body)

    def _note(self, command: str, code: int, user_id: str | None, began: float) -> None:
        """For the audit log. Never a question or a text."""
        if command in ("status", "index"):
            return  # Each file that was added has its own entry.
        try:
            get_audit_log().log(AuditEntry(
                timestamp=datetime.now(UTC), action=AuditAction.QUERY, user_id=user_id, success=code in (FOUND, NOTHING),
                details={"source": "agent_layer", "command": command, "exit_code": code},
                duration_ms=(time.perf_counter() - began) * 1000,
            ))
        except Exception:
            logger.warning("A command could not be written to the audit log", exc_info=True)

    def _run(self, command: str, args: dict[str, Any], user_id: str | None) -> tuple[int, dict[str, Any]]:
        gate = Gate(self._container, self._views, user_id)
        run: dict[str, Callable[[Gate, dict[str, Any]], tuple[int, dict[str, Any]]]] = {
            "find": self._find, "read": self._read, "verify": self._verify, "cite": self._cite, "status": self._status,
        }
        return run[command](gate, args)

    # What stands in every answer

    def _version(self, gate: Gate) -> str:
        """Names all that a result depends on: the texts, how they were cut, and what is held back."""
        engine = self._container.retrieval_engine
        return self._seal.of("state", engine.index_version(), str(gate.screening), str(gate.redacts))[:12]

    def _waiting(self, documents: Iterable[Document]) -> tuple[list[Document], list[Document]]:
        """Those that search does not find in full yet, and those that could not be read."""
        engine, unread = self._container.retrieval_engine, self._unread()
        waiting, failed = [], []
        for document in documents:
            status = document.metadata.get("processing_status")
            if status == "error":
                failed.append(document)
            elif status == "processing" or document.id in unread or document.id not in engine._indexed_source_hashes:
                waiting.append(document)
        return waiting, failed

    def _index_block(self, gate: Gate, documents: list[Document]) -> dict[str, Any]:
        engine = self._container.retrieval_engine
        waiting, _ = self._waiting(documents)
        return {
            "id": self.index, "version": self._version(gate), "documents": len(documents), "waiting": len(waiting),
            "complete": not (waiting or engine._index_building or engine.loading() and engine._missing()),
        }

    def _text_version(self, view: View) -> str:
        return self._seal.version(self._seal.document(view.id), view.version)

    def _source(self, view: View, *, full: bool = False) -> dict[str, Any]:
        """Which document, and which version of its text and its file. A plain hash would let someone test guesses for masked text."""
        long = 64 if full else 12
        return {
            "document_id": view.id, "title": view.title, "path": view.path, "type": view.type, "date": view.date,
            "text_version": self._text_version(view)[:long],
            "file_version": self._seal.of("file", view.id, view.file_sha256)[:long] if view.file_sha256 else None,
        }

    def _at(self, view: View, start: int, end: int) -> dict[str, Any]:
        """The place of these characters, in every form that is known."""
        place = {**view.place(start, end), "section": view.section(start, end) or None, "start": start, "end": end}
        return {**place, "citation": self._citation(view, start, end)}

    def _citation(self, view: View, start: int, end: int) -> str:
        return str(Citation(self.index, self._seal.document(view.id), version_name(self._text_version(view)), start, end))

    def _marks(self, view: View) -> dict[str, Any]:
        return {**({"redacted": True} if view.redacted and "\u2588" in view.text else {}),
                **({"phrases_removed": True} if view.filtered else {})}

    # Which documents

    def _filtered(self, gate: Gate, documents: list[Document], args: dict[str, Any]) -> list[Document]:
        if wanted := args["document"]:
            ids = {found.id for name in wanted for found in self._named(gate, documents, name)}
            documents = [document for document in documents if document.id in ids]
        if path := args["path"]:
            pattern = path if "*" in path else f"*{path}*"
            documents = [d for d in documents if fnmatch.fnmatchcase(_nfc(gate.known(d).path).lower(), pattern.lower())]
        if args["type"]:
            types = {kind.lower().lstrip(".") for kind in args["type"]}
            documents = [document for document in documents if gate.known(document).type in types]
        if args["after"]:
            documents = [document for document in documents if day_of(document) >= args["after"]]
        if args["before"]:
            documents = [document for document in documents if "" < day_of(document) <= args["before"]]
        return documents

    def _named(self, gate: Gate, documents: list[Document], name: str) -> list[Document]:
        """The document that an agent means. More than one only when one name fits several."""
        wanted = _nfc(name).casefold()
        for fits in (
            lambda d: d.id == name,
            lambda d: wanted in (_nfc(name_).casefold() for name_ in (gate.title(d), gate.known(d).path)),
            lambda d: PurePath(_nfc(gate.known(d).path).casefold()).name == wanted,
            lambda d: len(name) >= 8 and d.id.startswith(name.lower()),
        ):
            if found := [document for document in documents if fits(document)]:
                return found
        raise AgentError(NOTHING, "document_not_found", f"No document is called {name!r}.",
                         "Use the document_id, title or path from a search result.", f'jr-autorag search "{name}" --per-document one', "document")

    def _need_documents(self, gate: Gate) -> list[Document]:
        documents, held = gate.documents()
        if not documents:
            raise AgentError(NOT_READY, "no_documents", "This index holds no document that can be shown.",
                             "Look at the status for documents that are held back." if held else "Add files first.",
                             "jr-autorag status" if held else 'jr-autorag index "/path/to/folder"')
        return documents

    # search

    async def _search(self, args: dict[str, Any], user_id: str | None, progress: Progress) -> tuple[int, dict[str, Any]]:
        gate, everything, documents, masked = await asyncio.to_thread(self._look_at_documents, args, user_id, progress)
        engine, config = self._container.retrieval_engine, self._container.retrieval_engine._config
        profile, warnings = args["profile"], []
        dense = profile != "words" and bool(config.embedding_model)
        rerank = profile == "best" and config.use_reranking and bool(config.reranker_model)
        if dense and EmbeddingModelPreset.get_info(config.embedding_model).get("requires_api"):
            dense = False  # It would send the question to another computer.
        await self._until_loaded(dense, rerank, progress)
        parts: dict[str, dict[str, tuple[int, float]]] = {}
        weights: dict[str, float] = {}
        pool = config.rerank_top_k if rerank and engine._reranker is not None else _POOL
        bundle = None
        if documents:
            bundle = await self._container.gatherer.gather(
                args["question"], pool,
                None if len(documents) == len(self._container.document_store.list()) else [document.id for document in documents],
                routing_params={
                    "use_dense": dense, "use_reranking": rerank, "use_colbert": False, "retrieval_mode": "float32",
                    "recency_weight": 0, "_score_parts": parts,  # What counts for being new would change every day.
                    "_word_weights": weights,
                    "_masked": masked,
                },
            )
        meaning, reranked = (any(name in found for found in parts.values()) for name in ("meaning", "rerank"))
        used = "best" if reranked else "fast" if meaning else "words"
        if used != profile and bundle and bundle.chunks:
            warnings.append(f"The profile {profile} was asked for, but {used} was used: a model is missing or not ready. See status.")
        elif profile == "best" and not meaning and bundle and bundle.chunks:
            warnings.append("Only words were compared before reranking: the search model is missing or not ready. See status.")
        return await asyncio.to_thread(self._results, gate, args, everything, bundle.chunks if bundle else [], parts, weights, used, warnings)

    def _look_at_documents(self, args: dict[str, Any], user_id: str | None,
                           progress: Progress) -> tuple[Gate, list[Document], list[Document], dict[str, MaskedDocument]]:
        gate = Gate(self._container, self._views, user_id)
        everything = self._need_documents(gate)
        if gate.redacts and self._views.new_letters(everything) > _MANY_LETTERS:
            progress("Looking for personal data to mask. This happens once after a start...")
        documents = self._filtered(gate, everything, args)
        return gate, everything, documents, {document.id: masked for document in documents if (masked := gate.masked(document))}

    async def _until_loaded(self, dense: bool, rerank: bool, progress: Progress) -> None:
        engine = self._container.retrieval_engine
        give_up = time.monotonic() + _MODEL_WAIT

        def loading() -> bool:
            status = engine.get_model_status()
            return (engine._index_building and not engine._chunks
                    or dense and status["embedding_model"]["status"] in _LOADING
                    or rerank and status["reranker_model"]["status"] in _LOADING)

        said = False
        while engine.loading() and loading() and time.monotonic() < give_up:
            if not said:
                progress("Loading the index and the search models...")
                said = True
            await asyncio.sleep(0.05)
        if engine._index_building and not engine._chunks:
            raise AgentError(NOT_READY, "index_is_being_built", "The index is being built.",
                             "Ask the status until complete is true, then search again.", "jr-autorag status")

    def _results(self, gate: Gate, args: dict[str, Any], everything: list[Document], chunks: list[Any],
                 parts: dict[str, Any], weights: dict[str, float], used: str, warnings: list[str]) -> tuple[int, dict[str, Any]]:
        index = self._index_block(gate, everything)
        cursor = _Cursor(self._seal, index["version"], "search", args, "jr-autorag search " + _quoted(args["question"]))
        least = _LABELS.index(args["min_evidence"])
        page = _Page(args, cursor)
        seen: set[str] = set()
        left_out = 0
        best = 0
        ordered = sorted(chunks, key=lambda chunk: (-round(chunk.score, 6), chunk.doc_id or "", chunk.start_char or 0))
        for number, chunk in enumerate(ordered):
            if args["per_document"] == "one" and chunk.doc_id in seen:
                continue
            try:
                view = gate.open(chunk.doc_id or "")
            except Closed:
                continue
            if chunk.source_digest != view.version:
                continue  # Replaced since the search.
            start, end = view.clip(chunk.start_char, chunk.end_char)
            if start >= end:
                continue
            quote, section = view.text[start:end], view.section(start, end)
            share, found = _share(weights, f"{quote}\n{view.title}\n{section}")
            made_of = parts.get(chunk.chunk_id or chunk.id, {})
            label = 2 if share >= STRONG else 1 if share >= WEAK or made_of.get("rerank", (0, 0.0))[1] > 0 else 0
            seen.add(chunk.doc_id)
            if label < least:
                left_out += number >= cursor.offset
                continue
            result = {
                "rank": 0, "score": _round(chunk.score),
                "evidence": _LABELS[label], **self._source(view, full=args["explain"]), **self._at(view, start, end),
                "quote": quote, **self._marks(view),
                **({"score_parts": {name: {"rank": rank, "score": _round(score)} for name, (rank, score) in made_of.items()},
                    "words_found": sorted(found), "words_missing": sorted(set(weights) - found), "word_share": round(share, 3)}
                   if args["explain"] else {}),
            }
            if not page.add(number, result):
                break
            best = max(best, label)
        results = page.results
        if not index["complete"]:
            warnings.append("Documents are still being read, so later results can differ. See status.")
        content: dict[str, Any] = {
            "question": args["question"], "index": index,
            "ranking": self._ranking(args["profile"], used, args["explain"]),
            "evidence": {"label": _LABELS[best], "calibrated": False, "rule": EVIDENCE_RULE if args["explain"] else EVIDENCE_IN_SHORT},
            "notice": UNTRUSTED, "results": results, "looked_at": len(chunks), "left_out": left_out,
            "next_cursor": page.next_cursor,
        }
        if warnings:
            content["warnings"] = warnings
        if not results:
            content["hint"] = (
                f"{left_out} passages with weaker evidence were left out. See them with --min-evidence none, or ask in other words."
                if left_out else "Nothing fits. Ask in other words, drop a filter, or look for exact words with find.")
        return (FOUND if results and best else NOTHING), content

    def _ranking(self, asked: str, used: str, explain: bool) -> dict[str, Any]:
        engine = self._container.retrieval_engine
        config = engine._config
        ranking: dict[str, Any] = {
            "profile": asked, "used": used,
            "search_model": config.embedding_model if used != "words" else None,
            "reranking_model": config.reranker_model if used == "best" else None,
        }
        settings = {
            "chunking": str(getattr(config.chunking_strategy, "value", config.chunking_strategy)), "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap, "dense_weight": config.dense_weight, "sparse_weight": config.sparse_weight,
            "fusion": config.fusion_mode, "title_boost": config.title_boost, "heading_boost": config.heading_boost,
            "proximity_weight": config.proximity_weight, "diversity": config.diversity, "rerank_pool": config.rerank_top_k,
        }
        ranking["settings"] = settings if explain else self._seal.of("settings", serialize(settings))[:12]
        return ranking

    # find

    def _find(self, gate: Gate, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        everything = self._need_documents(gate)
        documents = self._filtered(gate, everything, args)
        engine = self._container.retrieval_engine
        wanted = Folded(args["words"]).text.strip()
        # The index knows which documents hold all the words. Those that it can't speak for are read as well, and so is each one
        # with a masked value, whether it holds the words or not.
        holding = None if args["inside_words"] or _JOINED_LETTER.search(wanted) else engine.documents_with_words(wanted)
        if holding is not None:
            indexed = engine._indexed_source_hashes
            documents = [d for d in documents if d.id in holding or d.id not in indexed or gate.known(d).masked or gate.known(d).cuts_words]
        index = self._index_block(gate, everything)
        page = _Page(args, _Cursor(self._seal, index["version"], "find", args, "jr-autorag find " + _quoted(args["words"])))
        total = holders = 0
        full = False
        for document in sorted(documents, key=lambda d: (_nfc(gate.known(d).path or gate.title(d)).casefold(), d.id)):
            try:
                view = gate.open(document.id)
            except Closed:
                continue
            before = total
            for place in places(wanted, view.folded, 0, len(view.text), parts=False, inside=args["inside_words"], match_case=args["match_case"]):
                total += 1
                if full or total <= page.cursor.offset:
                    continue
                low, high = view.folded.span(*place)
                start, end = view.clip(*_sentences(view.text, low, high))
                full = not page.add(total - 1, {
                    **self._source(view), **self._at(view, start, end), "quote": view.text[start:end],
                    "match": {"text": view.text[low:high], "start": low, "end": high}, **self._marks(view),
                })
            holders += total > before
        content: dict[str, Any] = {
            "words": args["words"], "index": index, "notice": UNTRUSTED, "total": total, "documents_with_hits": holders,
            "results": page.results, "next_cursor": page.next_cursor,
        }
        if not total:
            content["hint"] = ("Not found with this spelling. The words can still stand there in another form, or inside longer ones: "
                               "try --inside-words, fewer words, or search for the meaning.")
        return (FOUND if total else NOTHING), content

    # read

    def _read(self, gate: Gate, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        length, place = args["tokens"] * 4, args["place"]
        low = 0
        if looks_like_one(place):
            view, cited = self._cited(gate, place)
            if any(args[name] is not None for name in ("page", "around", "start")):
                raise AgentError(BAD_INPUT, "too_many_places", "A citation id is a place already.",
                                 "Leave out page, around and start, or name the document instead.",
                                 f"jr-autorag read {view.id} --page 1", "place")
            low, high = cited.start, cited.end
            spare = max(0, length - (high - low)) // 2
            start, end = max(0, low - spare), min(len(view.text), high + spare)
        else:
            found = self._named(gate, self._need_documents(gate), place)
            if len(found) > 1:
                raise AgentError(BAD_INPUT, "several_documents", f"{len(found)} documents are called {place!r}.",
                                 "Use one of the ids.", f"jr-autorag read {found[0].id}", "place",
                                 documents=[self._source(gate.open(document.id)) for document in found[:20]])
            view = gate.open(found[0].id)
            if sum(args[name] is not None for name in ("page", "around", "start")) > 1:
                raise AgentError(BAD_INPUT, "too_many_places", "page, around and start can't go together.", "Give one of them.",
                                 f"jr-autorag read {view.id} --page 1", "page")
            start, end = 0, min(len(view.text), length)
            if args["page"] is not None:
                start, stop = self._page(view, args["page"])
                end = min(stop, start + length)
            elif (around := args["around"]) is not None:
                self._inside(view, around, "around")
                low = around
                start, end = max(0, around - length // 2), min(len(view.text), around + length // 2)
            elif args["start"] is not None:
                self._inside(view, args["start"], "start")
                start, end = args["start"], min(len(view.text), args["start"] + length)
        if args["page"] is None:
            first = args["start"] is not None or start == 0
            start, end = (start if first else _sentences(view.text, start, start)[0]), _sentences(view.text, end, end)[1]
        elif end < stop:
            end = min(stop, _sentences(view.text, end, end)[1])
        cut = view.clip(start, end)
        if cut[0] >= cut[1]:
            raise AgentError(NOTHING, "nothing_to_read", "There is no text at this place.",
                             "Read the document from its start.", f"jr-autorag read {view.id}")
        after = view.clip(cut[1], len(view.text))
        return FOUND, {
            "index": {"id": self.index, "version": self._version(gate)}, "notice": UNTRUSTED, **self._source(view, full=True),
            **self._at(view, *cut), "text": view.text[slice(*cut)], "document_length": len(view.text),
            "next_start": after[0] if after[0] < after[1] else None, **self._marks(view),
        }

    def _inside(self, view: View, place: int, field: str) -> None:
        if place >= len(view.text):
            raise AgentError(BAD_INPUT, "outside_document", f"The document has {len(view.text)} characters.",
                             f"Give a {field} below that.", f"jr-autorag read {view.id} --{field} {max(0, len(view.text) - 1000)}", field)

    def _page(self, view: View, name: str) -> tuple[int, int]:
        """The place of a page by its number in the file, else by the number printed on it."""
        places = view.places
        if places is None:
            raise AgentError(NOTHING, "pages_not_known", "It is not known where the pages of this document begin.",
                             "It was read before pages were kept, or has none. Index the file again, or read by characters.",
                             f"jr-autorag read {view.id} --start 0", "page")
        spans = {str(number): (start, end) for number, start, end in reversed(places.spans)}
        by_label = {view.labels.get(number, "").casefold(): (start, end)  # type: ignore[arg-type]
                    for number, start, end in reversed(places.spans)}
        by_name = {key.casefold(): span for key, span in spans.items()}
        found = spans.get(name) or by_name.get(name.casefold()) or by_label.get(name.casefold())
        if found is None:
            raise AgentError(NOTHING, "page_not_found", f"This document has no text on {places.kind} {name!r}.",
                             f"It has {len(spans)}: {', '.join([str(n) for n, *_ in places.spans[:20]])}{'...' if len(spans) > 20 else ''}.",
                             f"jr-autorag read {view.id} --page {_quoted(str(places.spans[0][0]))}", "page")
        return found

    def _cited(self, gate: Gate, text: str) -> tuple[View, Citation]:
        """The document of a citation, as long as it still has the text that was cited."""
        status, view, citation = self._resolve(gate, text)
        if status == "bad_citation":
            raise AgentError(BAD_INPUT, status, f"{text!r} is not a citation id, or has a typing error.",
                             "Copy the whole id from a result.", 'jr-autorag search "notice period"', "citation")
        if status == "other_index":
            raise AgentError(BAD_INPUT, status, "This citation comes from another index.",
                             f"This index is {self.index}; the id begins with {citation.index if citation else ''}. Open that data folder.",
                             "jr-autorag --data-dir /path/to/data status", "citation")
        if status == "document_withheld":
            raise AgentError(NO_ACCESS, status, "Screening holds this document back.",
                             "A person can look at it in the console and mark it as trusted.", "jr-autorag status")
        same = self._same_text(gate, citation) if status and citation else {}
        if status == "changed_document" and view is not None:
            raise AgentError(NOTHING, status, "The document was replaced after this citation was made.",
                             "Check the quote with verify, or read the document as it is now.", f"jr-autorag read {view.id}",
                             document_id=view.id, **same)
        if view is None or citation is None:
            raise AgentError(NOTHING, "document_missing", "There is no document for this citation here.",
                             "It was deleted, or you may not read it. Search again.", 'jr-autorag search "notice period"', **same)
        return view, citation

    def _resolve(self, gate: Gate, text: str) -> tuple[str, View | None, Citation | None]:
        """What is wrong with a citation, or nothing, and its document. An id never leads to any other document."""
        citation = parse(text)
        if citation is None:
            return "bad_citation", None, None
        if citation.index != self.index:
            return "other_index", None, citation
        named = [document for document in self._container.document_store.list() if self._seal.document(document.id) == citation.document]
        reason = ""
        for document in sorted(named, key=lambda d: (self._version_in(citation, content_sha256(d.text)) != citation.version, d.id)):
            try:
                view = gate.open(document.id)
            except Closed as closed:
                reason = reason or closed.reason
                continue
            if self._version_in(citation, view.version) != citation.version:
                return "changed_document", view, citation
            start, end = view.clip(citation.start, min(citation.end, len(view.text)))
            return ("", view, citation) if start < end and citation.end <= len(view.text) else ("bad_citation", None, None)
        return ("document_withheld" if reason == WITHHELD else "document_missing"), None, citation

    def _version_in(self, citation: Citation, text_sha256: str) -> str:
        """The version letters that this text would have in the cited document."""
        return version_name(self._seal.version(citation.document, text_sha256))

    def _same_text(self, gate: Gate, citation: Citation) -> dict[str, Any]:
        """Other documents with the text that was cited, as a hint. The citation doesn't hold for them.

        None with masked values: that two texts are the same would tell what is masked.
        """
        documents, _ = gate.documents()
        hashes = self._container.retrieval_engine._source_hashes(documents)
        same = [known for d in documents if self._version_in(citation, hashes[d.id]) == citation.version
                and self._seal.document(d.id) != citation.document and not (known := gate.known(d)).masked]
        if not same:
            return {}
        return {
            "same_text_in": [{"document_id": one.document.id, "title": gate.title(one.document), "path": one.path} for one in same[:5]],
            "same_text_note": "The same text also stands in these other documents. This citation does not hold for them.",
        }

    # verify

    def _verify(self, gate: Gate, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        citation, quote, answer = args["citation"], args["quote"], args["answer"]
        if (answer is None) == (citation is None) or (citation is None) != (quote is None):
            raise AgentError(BAD_INPUT, "what_to_check", "Give a citation id with a quote, or an answer.",
                             "The quote goes behind --quote. A whole text goes behind --answer.",
                             'jr-autorag verify k3fa7q2m9x4t6b8c2d5e-1a4-9c --quote "three months\' notice"')
        pairs = [Pair(quote, citation)] if answer is None else pairs_in(answer)
        if len(pairs) > MOST_PAIRS:
            raise AgentError(BAD_INPUT, "answer_too_long", f"The answer holds more than {MOST_PAIRS} quotes with their ids.",
                             f"Check it in parts, with at most {_MOST_CHECKS} quotes each.", "jr-autorag verify --answer -", "answer")
        checks = [self._check(gate, pair, number < _MOST_CHECKS) for number, pair in enumerate(pairs)]
        found = sum(check["found"] for check in checks)
        content: dict[str, Any] = {
            "index": {"id": self.index, "version": self._version(gate)}, "notice": UNTRUSTED,
            "all_found": bool(checks) and found == len(checks),
            "counts": {"checks": len(checks), "found": found, "not_checked": sum(check["status"] in _UNCHECKED for check in checks)},
            "meaning": QUOTE_NOTE, "checks": checks,
        }
        if not checks:
            content["hint"] = "The text holds no quote and no citation id. Write each quote as \"...\" [citation id]."
        elif content["counts"]["not_checked"]:
            content["hint"] = ("Not everything was checked. Write each quote as \"...\" [citation id] with double quotation marks, "
                               f"at most {_MOST_CHECKS} in one call.")
        return (FOUND if content["all_found"] else NOTHING), content

    def _check(self, gate: Gate, pair: Pair, within_limit: bool) -> dict[str, Any]:
        base = {"quote": pair.quote, "citation": pair.citation and pair.citation.strip().strip("[]")}
        if pair.quote is None or pair.citation is None or not pair.clear or not within_limit:
            status = ("unclear_quote" if not pair.clear else "no_quote" if pair.quote is None
                      else "no_citation" if pair.citation is None else "not_checked")
            return {"status": status, "found": False, **base}
        status, view, citation = self._resolve(gate, pair.citation)
        same = self._same_text(gate, citation) if status in ("changed_document", "document_missing") and citation else {}
        if view is None or citation is None:
            return {"status": status, "found": False, **base, **same}
        if status:
            now = {**self._source(view), **self._look(view, pair.quote, 0, len(view.text))}
            return {"status": status, "found": False, **base, "now": now, **same}
        looked = self._look(view, pair.quote, citation.start, citation.end)
        return {"status": (status := looked.pop("status")), "found": status in ("exact", "same_words"), **base, **self._source(view), **looked}

    def _look(self, view: View, quote: str, start: int, end: int) -> dict[str, Any]:
        """Whether the quote stands between these places, else where it stands, else what stands there."""
        match = look_closely(quote, view.text, view.folded, start, end)
        status = "same_words" if match and match.differences else "exact"
        if match is None and (start, end) != (0, len(view.text)):
            match, status = look_closely(quote, view.text, view.folded, 0, len(view.text)), "elsewhere"
        if match is not None and match.gaps is not None:
            return {"status": "with_gap", "actual": self._at(view, match.start, match.end),
                    "left_out": [self._words(view, *gap) for gap in match.gaps]}
        if match is not None and match.outside is not None:
            around = self._words(view, *_around(view.text, match.start, match.end))
            return {"status": "cut_short", "outside": match.outside, "nearest": {
                **around, "similarity": 1.0, "differences": [{"yours": "", "original": match.outside}]}}
        if match is not None:
            if view.redacted and "\u2588" in view.text[match.start:match.end]:
                match = match._replace(differences=[*match.differences, "masked"])  # What stands there is not what is shown.
                status = "same_words" if status == "exact" else status
            different = {"differences": match.differences} if match.differences else {}
            text = {"text": view.text[match.start:match.end]} if different else {}
            return {"status": status, **different, "actual": {**self._at(view, match.start, match.end), **text}}
        close = nearest(quote, view.text, view.folded, start)
        if close is None:
            return {"status": "not_found", "nearest": None}
        start, end = view.clip(close.start, close.end)
        return {"status": "not_found", "nearest": {
            **self._at(view, start, end), "text": view.text[start:end], "similarity": close.similarity, "differences": close.differences}}

    def _words(self, view: View, start: int, end: int) -> dict[str, Any]:
        """The text between two places with its place, or its beginning when it is long."""
        start, end = view.clip(start, end)
        if start >= end:
            return {"text": ""}
        shown = view.clip(start, min(end, start + _MOST_SHOWN))
        return {**self._at(view, *shown), "text": view.text[slice(*shown)], **({"cut": True} if shown[1] < end else {})}

    # cite

    def _cite(self, gate: Gate, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        view, citation = self._cited(gate, args["citation"])
        start, end = view.clip(citation.start, citation.end)
        place = self._at(view, start, end)
        if view.type == "pdf" and place["page"] is None and not view.redacted:
            place["page"] = place["page_end"] = self._page_from_pdf(view, start, end)
        name = place_in_words({**place, "title": view.title})
        query = urllib.parse.urlencode({"document": view.id, "start": start, "end": end, "version": self._text_version(view)[:12]})
        link = f"{os.environ.get('JR_CONSOLE_URL', 'http://localhost:3000').rstrip('/')}/?{query}"
        # Signs that a reader or verify would take for a quotation or for Markdown don't belong into a name.
        name = " ".join(re.sub(r"[\[\]\\\"“”„«»‹›‘‚`*<>「」『』]|(?<!\w)[_']|[_'](?!\w)", " ", name).split())
        line = {
            "plain": f"{name} [{citation}]",
            "markdown": f"[{name}]({link}) [{citation}]",
            "footnote": self._footnote(view, name, citation, start, end),
        }[args["style"]]
        return FOUND, {
            "index": {"id": self.index, "version": self._version(gate)}, "notice": UNTRUSTED, "line": line, "link": link,
            **self._source(view), **place, "citation": str(citation), **self._marks(view),
        }

    def _footnote(self, view: View, name: str, citation: Citation, start: int, end: int) -> str:
        """The name with words of the cited place that verify accepts. A long place is quoted up to a full sentence, else to a word."""
        text, line = view.text, f"{name} [{citation}]"
        ends = [end] if end - start <= _MOST_QUOTED else []
        ends += sorted((stop for _, stop in _spans(text, start, min(end, start + _MOST_QUOTED))), reverse=True)
        ends += [start + found.end() for found in reversed(list(re.finditer(r"\w(?!\w)", text[start:min(end, start + _MOST_QUOTED)])))]
        begins = [start, *(start + found.start() for found in re.finditer(r"(?<=\s)\w", text[start:min(end, start + 60)]))]
        for begin in begins:
            for stop in ends:
                words_ = " ".join(text[begin:stop].split())
                if begin >= stop or look_for(words_, text, view.folded, start, end) is None:
                    continue
                quoted = f"{name}: “{words_}” [{citation}]"
                if pairs_in(quoted) == [Pair(words_, str(citation))]:
                    return quoted
        return line

    def _page_from_pdf(self, view: View, start: int, end: int) -> int | None:
        """For a document stored before pages were kept: look the words up in the PDF itself."""
        from ..core.added_lines import added_lines
        from ..core.pdf_evidence import render_pdf_evidence

        store = self._container.document_store
        document = store.get(view.id)
        if document is None or (pdf := store.get_original_pdf(view.id, document.text)) is None:
            return None
        try:
            return render_pdf_evidence(pdf, document.text, start, min(end, start + 4000), added_lines(document)).get("page_number")
        except Exception:
            logger.info("The page of a citation could not be found in its PDF", exc_info=True)
            return None

    # status and index

    def _status(self, gate: Gate, _args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        documents, held = gate.documents()
        engine = self._container.retrieval_engine
        waiting, failed = self._waiting(documents)
        models = engine.get_model_status()

        def names(found: list[Document]) -> list[dict[str, Any]]:
            known = sorted((gate.known(document) for document in found), key=lambda one: (one.path, one.document.id))
            return [{"document_id": one.document.id, "title": gate.title(one.document), "path": one.path} for one in known[:100]]

        block = self._index_block(gate, documents)
        passages, without_vector = engine.count_passages({document.id for document in documents})
        return (FOUND if documents and block["complete"] else NOT_READY), {
            "index": block,
            "documents": {"ready": len(documents) - len(waiting) - len(failed), "waiting": len(waiting),
                          "failed": len(failed), "withheld": len(held)},
            "passages": passages, "passages_without_vector": without_vector,
            "waiting": names(waiting), "failed": names(failed),
            "withheld": [{"document_id": document_id, "reason": reason} for document_id, reason in sorted(held)[:100]],
            "models": {
                "search": {"name": models["embedding_model"]["name"], "status": models["embedding_model"]["status"]},
                "reranking": {"name": models["reranker_model"]["name"], "status": models["reranker_model"]["status"]},
            },
            "read_only": self._read_only,
            "meaning": "While complete is false, documents are still being read and results can change."
                       if documents else "This index holds no document yet.",
        }

    async def _index(self, args: dict[str, Any], gate: Gate, progress: Progress) -> tuple[int, dict[str, Any]]:
        if self._read_only:
            raise AgentError(NO_ACCESS, "read_only", "This index can't be changed: its folder is read-only.",
                             "Add the files where the index is kept.", "jr-autorag status")
        if self._indexing.locked():
            raise AgentError(NOT_READY, "already_indexing", "Files are being added right now.",
                             "Wait for that run, then start this one.", "jr-autorag status")
        async with self._indexing:
            content = await asyncio.to_thread(add_files, self._container, args["paths"], gate, progress)
        documents, _ = await asyncio.to_thread(gate.documents)
        content["index"] = self._index_block(gate, documents)
        return (FOUND if content["counts"]["failed"] == 0 and not content["stopped"] else NOTHING), content


class _Cursor:
    """Where to go on. It holds for one question on one version of the index."""

    def __init__(self, seal: Seal, version: str, command: str, args: dict[str, Any], again: str) -> None:
        asked = {key: value for key, value in args.items() if key not in ("cursor", "results", "tokens", "explain")}
        self._key = f"{version}.{seal.of('asked', serialize([command, asked]))[:8]}"
        self.offset = 0
        if (text := args["cursor"]) is None:
            return
        parts = text.strip().split(".")
        if len(parts) != 3 or not (parts[2].isascii() and parts[2].isdigit()):
            raise AgentError(BAD_INPUT, "bad_cursor", "This is not a cursor.", "Copy next_cursor from the last result.", again, "cursor")
        if parts[0] != version:
            raise AgentError(BAD_INPUT, "cursor_expired", "The index has changed since this cursor was made.",
                             "Start again without a cursor.", again, "cursor")
        if ".".join(parts[:2]) != self._key:
            raise AgentError(BAD_INPUT, "cursor_of_another_search", "This cursor belongs to another question or other filters.",
                             "Use the same question and filters as in the call that gave it.", again, "cursor")
        self.offset = int(parts[2])

    def at(self, offset: int) -> str:
        return f"{self._key}.{offset}"


class _Page:
    """The results of one call, up to its limits."""

    def __init__(self, args: dict[str, Any], cursor: _Cursor) -> None:
        self._most, self._tokens = args["results"], args["tokens"]
        self.cursor = cursor
        self.results: list[dict[str, Any]] = []
        self.next_cursor: str | None = None
        self._rank = 0

    def add(self, number: int, result: dict[str, Any]) -> bool:
        """False when the page was full before this one, which is where the next page begins."""
        self._rank += 1
        if number < self.cursor.offset:
            return True
        if "rank" in result:
            result["rank"] = self._rank
        needed = tokens_in(result)
        if len(self.results) == self._most or needed > self._tokens:
            if not self.results:
                raise AgentError(BAD_INPUT, "token_limit_too_small", f"The next result needs {needed} tokens.",
                                 "Allow at least that many.", f"--tokens {needed}", "tokens")
            self.next_cursor = self.cursor.at(number)
            return False
        self._tokens -= needed
        self.results.append(result)
        return True


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _quoted(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _round(value: float) -> float:
    return round(float(value), 6)


def _share(weights: dict[str, float], passage: str) -> tuple[float, set[str]]:
    """How much of the question's words the passage holds, and which. Endings may differ: "costs" counts for "cost"."""
    held = words(passage)
    exact = set(held)
    stems = {term: term[:max(4, len(term) - 3)] for term in weights if len(term) > 4}
    openings = {size: {word[:size] for word in exact if len(word) <= size + 6} for size in {len(stem) for stem in stems.values()}}
    found = {term for term in weights if term in exact or term in stems and stems[term] in openings[len(stems[term])]}
    total = sum(weights.values())
    return (sum(weights[term] for term in found) / total if total else 0.0), found


def _around(text: str, start: int, end: int) -> tuple[int, int]:
    """A quote with a few words on both sides."""
    low, high = max(0, start - 40), min(len(text), end + 40)
    first = re.search(r"\s", text[low:start]) if low else None
    last = re.search(r"\s(?=\S*\Z)", text[end:high]) if high < len(text) else None
    return low + first.end() if first else low, end + last.start() if last else high


def _sentences(text: str, start: int, end: int) -> tuple[int, int]:
    """The full sentences that hold this range. A line break ends one too, and none reaches further than a few lines."""
    low, high = max(0, start - _SENTENCE_REACH), min(len(text), end + _SENTENCE_REACH)
    line = text.rfind("\n", low, start)
    low = line + 1 if line >= 0 else low
    line = text.find("\n", end, high)
    high = line if line >= 0 else high
    first, last = start, end
    for a, b in _spans(text, low, high):
        if a <= start < b:
            first = a
        if a < end <= b or a <= end < b:
            last = max(last, b)
    return min(first, start), max(last, end)


def _spans(text: str, low: int, high: int) -> Iterator[tuple[int, int]]:
    for start, end in _sentence_spans(text[low:high]):
        yield low + start, low + end


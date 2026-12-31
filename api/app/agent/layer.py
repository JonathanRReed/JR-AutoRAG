"""The commands for agents, on the app's own search, screening and storage. No language model is called from here."""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import os
import time
import urllib.parse
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import PurePath
from typing import TYPE_CHECKING, Any

from ..core.audit import AuditAction, AuditEntry, get_audit_log
from ..core.document_view import mask_strings
from ..core.documents import Document, content_sha256
from ..core.hybrid_retrieval import EmbeddingModelPreset
from ..core.masked import MaskedDocument
from ..core.words import _JOINED_LETTER
from .citations import Citation, Seal, parse, version_name
from .answers import _LABELS, STRONG, WEAK, Answers, _Cursor, _nfc, _Page, _quoted, _round, _sentences, _share
from .contract import (
    EVIDENCE_IN_SHORT,
    EVIDENCE_RULE,
    FOUND,
    NO_ACCESS,
    NOT_READY,
    NOTHING,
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
from .quotes import places, ways_to_write

if TYPE_CHECKING:
    from ..services import ServiceContainer

logger = logging.getLogger(__name__)

_POOL = 100  # Without the reranking model, this many passages are looked at.
_MODEL_WAIT = 60.0
_STATUS_WAIT, _FEW = 10.0, 100
_LOADING = {"pending", "loading"}
_MANY_LETTERS = 5_000_000


class Layer(Answers):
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
                if command == "find":
                    await self._until_loaded(False, False, progress, find=True)
                elif command == "status":
                    await self._soon_read()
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

    async def _soon_read(self) -> None:
        """Few documents are read in a moment once the models are loaded, so a status right after a start waits for that. With many it says how far it is."""
        engine = self._container.retrieval_engine
        while (time.monotonic() < engine.made_at + _STATUS_WAIT and not engine.masking_changed and (preparing := engine.preparing())
               and preparing.step == "words" and len(self._container.document_store.list()) <= _FEW):
            await asyncio.sleep(0.02)

    def _order(self, gate: Gate, documents: list[Document], *made_with: str) -> str:
        """Names all that says which result comes behind which. A cursor ends when this is another."""
        hashes = self._container.retrieval_engine.stored_hashes(documents)
        looked_at = sorted([d.id, hashes[d.id], gate.title(d), gate.known(d).path] for d in documents)
        return self._seal.of("order", self._version(gate), *made_with, serialize(looked_at))[:12]

    def _waiting(self, documents: Iterable[Document], *, words_only: bool = False) -> tuple[list[Document], list[Document]]:
        """Those that search does not find in full yet, and those that could not be read."""
        engine = self._container.retrieval_engine
        unread = set() if words_only else self._unread()
        preparing = engine.preparing()
        no_words = preparing is not None and preparing.step == "words"
        if preparing is not None and not words_only:
            unread |= engine.unread_documents()
        waiting, failed = [], []
        for document in documents:
            status = document.metadata.get("processing_status")
            if status == "error":
                failed.append(document)
            elif no_words or status == "processing" or document.id in unread or document.id not in engine._indexed_source_hashes:
                waiting.append(document)
        return waiting, failed

    def _index_block(self, gate: Gate, documents: list[Document], *, words_only: bool = False) -> dict[str, Any]:
        engine = self._container.retrieval_engine
        waiting, _ = self._waiting(documents, words_only=words_only)
        preparing = engine.preparing()
        if words_only and preparing is not None and preparing.step != "words":
            preparing = None
        # Loading a model cannot make an already indexed word lookup incomplete.
        reading_vectors = not words_only and engine.loading() and engine._missing()
        return {
            "id": self.index, "version": self._version(gate), "documents": len(documents), "waiting": len(waiting),
            "complete": not (waiting or preparing or engine._index_building or reading_vectors),
            **({"preparing": preparing.as_field()} if preparing else {}),
        }

    def _seal_of(self, view: View) -> Seal:
        return self._seal

    def _called(self, gate: Gate, name: str) -> list[str]:
        return [document.id for document in self._named(gate, self._need_documents(gate), name)]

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
        made_with = repr(config)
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
                mask_strings(args["question"]) if engine.masks else args["question"], pool,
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
        order = await asyncio.to_thread(self._order, gate, documents, made_with, used, str(meaning))
        return await asyncio.to_thread(self._results, gate, args, everything, bundle.chunks if bundle else [], parts, weights, used, order, warnings)

    def _look_at_documents(self, args: dict[str, Any], user_id: str | None,
                           progress: Progress) -> tuple[Gate, list[Document], list[Document], dict[str, MaskedDocument]]:
        gate = Gate(self._container, self._views, user_id)
        everything = self._need_documents(gate)
        if gate.redacts and self._views.new_letters(everything) > _MANY_LETTERS:
            progress("Looking for personal data to mask. This happens once after a start...")
        documents = self._filtered(gate, everything, args)
        masked = {}
        engine = self._container.retrieval_engine
        for document in documents:
            if view := gate.masked(document):
                if engine.masks:
                    searched = engine.as_searched(document)
                    view = MaskedDocument(view.version, view.title, searched.text)
                masked[document.id] = view
        return gate, everything, documents, masked

    async def _until_loaded(self, dense: bool, rerank: bool, progress: Progress, *, find: bool = False) -> None:
        engine = self._container.retrieval_engine
        give_up = time.monotonic() + _MODEL_WAIT

        def no_words() -> bool:
            preparing = engine.preparing()
            return preparing is not None and preparing.step == "words" or engine._index_building and not engine._chunks

        def loading() -> bool:
            if find:
                return no_words()
            status = engine.get_model_status()
            return (no_words()
                    or dense and status["embedding_model"]["status"] in _LOADING
                    or rerank and status["reranker_model"]["status"] in _LOADING)

        said = False
        while engine.loading() and loading() and time.monotonic() < give_up:
            if not said:
                progress("Loading the index and the search models...")
                said = True
            await asyncio.sleep(0.05)
        if no_words():
            preparing = engine.preparing()
            raise AgentError(NOT_READY, "index_is_being_built", preparing.notice if preparing else "The index is being built.",
                             "Ask the status until complete is true, then search again.", "jr-autorag status",
                             **({"preparing": preparing.as_field()} if preparing else {}))

    def _results(self, gate: Gate, args: dict[str, Any], everything: list[Document], chunks: list[Any],
                 parts: dict[str, Any], weights: dict[str, float], used: str, order: str, warnings: list[str]) -> tuple[int, dict[str, Any]]:
        index = self._index_block(gate, everything, words_only=args["profile"] == "words")
        cursor = _Cursor(self._seal, order, "search", args, "jr-autorag search " + _quoted(args["question"]))
        least = _LABELS.index(args["min_evidence"])
        page = _Page(args, cursor)
        seen: set[str] = set()
        left_out = 0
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
        results = page.results
        best = max((_LABELS.index(result["evidence"]) for result in results), default=0)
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
        by_words = not (args["inside_words"] or _JOINED_LETTER.search(wanted))
        found = [engine.documents_with_words(way) for way in ways_to_write(wanted)] if by_words else [None]
        order = self._order(gate, documents)
        if None not in found:
            holding = set().union(*found)
            indexed = engine._indexed_source_hashes
            documents = [d for d in documents if d.id in holding or d.id not in indexed or gate.known(d).masked or gate.known(d).cuts_words]
        index = self._index_block(gate, everything, words_only=True)
        page = _Page(args, _Cursor(self._seal, order, "find", args, "jr-autorag find " + _quoted(args["words"])))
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
        hashes = self._container.retrieval_engine.stored_hashes(documents)
        same = [known for d in documents if self._version_in(citation, hashes[d.id]) == citation.version
                and self._seal.document(d.id) != citation.document and not (known := gate.known(d)).masked]
        if not same:
            return {}
        return {
            "same_text_in": [{"document_id": one.document.id, "title": gate.title(one.document), "path": one.path} for one in same[:5]],
            "same_text_note": "The same text also stands in these other documents. This citation does not hold for them.",
        }

    # cite

    def _link(self, view: View, start: int, end: int) -> str:
        query = urllib.parse.urlencode({"document": view.id, "start": start, "end": end, "version": self._text_version(view)[:12]})
        return f"{os.environ.get('JR_CONSOLE_URL', 'http://localhost:3000').rstrip('/')}/?{query}"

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

"""The living exam: write it, take it, tune against it, and keep it in step with the documents."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Collection, Iterable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, NoReturn

from ...schemas.config import AppConfig
from ..document_view import masked_fields
from ..documents import content_sha256
from ..ingest import SEARCHABLE
from ..model_inputs import CHANGED, using_view
from ..own_files import plain_file
from ..source_screening import SourceScreener
from . import job as jobs
from .job import ExamError, Job
from .judge import Decider, model_decider, rule_on
from .model import LocalModel, NoReply, Passage, local_model
from .scoring import FOUND_WITHIN, clusters, covers, found, pool, score
from .setups import DEPTH, Bench, Searcher, Setup, candidates, milliseconds, ready_for_exam, ready_to_tune, with_setup
from .spans import content_words, find_all, find_quote, forget_texts, has_answer, own_words, sentences, share
from .stats import (
    ALPHA,
    CHEAPER_MARGIN,
    MAX_FALSE_ANSWER_RISE,
    MAX_UNDECIDED,
    SEALED_USES,
    Comparison,
    FalseAnswers,
    Verdict,
    compare,
    decide,
    too_small,
)
from .store import Changes, ExamStore, Gold, Question
from .writer import (
    NO_REPLY,
    Source,
    answers_from,
    disputed,
    linked_pairs,
    not_repeated,
    replies_about,
    sample_passages,
    write,
    write_pair,
)

DEFAULT_TARGET = 150
REFUSAL_SHARE = 0.25
PAIR_SHARE = 0.1
MIN_PRACTICE = 10
WORDS_GONE = "The words it was written from are no longer in the document."
# So many passages in a row without a usable reply is the model's fault and not theirs.
MAX_SILENT = 5
# Passages with an earlier reply that the model is asked about again, before it gets the blame.
KNOWN_TRIES = 3
_MODEL_AWAY = "The model did not reply about anything at the time."
# The part of an exam that should be sealed questions with an answer: 60% of the documents, less the refusals.
SEALED_PART = 0.6 * (1 - REFUSAL_SHARE)
# "Cheaper" has to be something a person would notice.
FASTER = 0.8
MAY_ANSWER = "The model found an answer to it in your documents. Look for yourself, and approve the question to keep it."
_NO_USE = ("The local model gave no usable reply about {} passages in a row, so building stopped. Those passages are kept. "
           "Check the model, or choose a larger one, then build again to go on.")


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _is_ready(doc: Any) -> bool:
    return doc.metadata.get("processing_status", "ready") == "ready"


def _still_read(docs: Iterable[Any]) -> bool:
    return any(doc.metadata.get("processing_status") in {"processing", SEARCHABLE} for doc in docs)


def _positions(hits: Iterable[Passage]) -> list[list[Any]]:
    return [[h.document_id, h.start, h.end] for h in hits]


def _exam_path(folder: Path, masked: bool) -> Path:
    return folder / ("exam-masked.db" if masked else "exam.db")


class Exam:
    def __init__(self, container: Any) -> None:
        self._container = container
        self._masked = container.retrieval_engine.masks
        self._path = _exam_path(container.data_dir, self._masked)
        self.store = ExamStore(self._path)
        self._documents = container.retrieval_engine.searched_documents
        self._lock = threading.Lock()
        self._retired = False
        self._working = False
        self._following = threading.RLock()
        self._followed: tuple[Any, ...] | None = None
        self.job: Job | None = None

    def masking_note(self) -> str:
        other = _exam_path(self._path.parent, not self._masked)
        count = ExamStore.saved_count(other) if plain_file(other) else 0
        if not count:
            return ""
        setting = "off" if self._masked else "on"
        noun = "question" if count == 1 else "questions"
        return f"{count} exam {noun} will reappear when you turn masking {setting}."

    def stop_for_view_change(self) -> Job | None:
        """A model may still be answering. Let the job close its own database when it finishes."""
        with self._lock:
            self._retired = True
            if self._working and self.job is not None:
                self.job.cancel(CHANGED)
                return self.job
            self.store.close()
            return None

    def close(self) -> None:
        with self._lock:
            job = self.job
        if job is not None and job.running:
            job.cancel()
            for _ in range(100):
                if not job.running:
                    break
                time.sleep(0.05)
        self.store.close()

    # --- jobs ---

    def _start(self, kind: str, minutes: float, work: Callable[[Job], Awaitable[str]]) -> Job:
        with self._lock:
            if self._retired:
                raise ExamError(CHANGED)
            if self.job is not None and self.job.running:
                raise ExamError("The exam is already busy. Wait for it to finish or stop it first.")
            job = self.job = Job(kind, seconds=minutes * 60)
            self._working = True

        async def run(job: Job) -> str:
            with using_view(self._container.retrieval_engine):
                job.check()
                return await work(job)

        def finished() -> None:
            self.store.add("model_calls", job.model_calls)
            self.store.add("model_seconds", job.model_seconds)
            if job.run_id and job.status != "finished":
                self.store.update_run(job.run_id, lambda run: run.update(
                    status="failed" if job.status == "failed" else "stopped", reason=job.message))

            with self._lock:
                self._working = False
                if self._retired:
                    self.store.close()

        jobs.start(job, run, finished)
        return job

    def build(self, target: int | None = None, minutes: float = 60) -> Job:
        """Write questions until there are enough. Without a target, a build that stopped goes on with its own."""
        config = self._container.config_store.read()
        ready_for_exam(self._container, config)
        self._model(config)
        return self._start("build", minutes, lambda job: self._build(job, target or self.store.get("unfinished") or DEFAULT_TARGET))

    def unfinished(self) -> str:
        """What to tell the user when a build stopped before it was done, also in an earlier run of the app."""
        target = self.store.get("unfinished")
        if not target:
            return ""
        said = f"The exam is not finished. It has {len(self.store.questions())} questions and {target} were asked for."
        busy = self.job is not None and self.job.running
        return f"{said} It is being written now." if busy else f"{said} Build again to go on, or ask for fewer."

    def tune(self, minutes: float = 60) -> Job:
        config = self._container.config_store.read()
        ready_for_exam(self._container, config)
        ready_to_tune(config)
        self._model(config)
        if self.unfinished():
            raise ExamError(self.unfinished())
        return self._start("tune", minutes, self._tune)

    # --- documents ---

    def sources(self) -> dict[str, Source]:
        """Documents the exam may read: ready, and not withheld from the model by source screening."""
        return self._read_sources()[0]

    def _read_sources(self) -> tuple[dict[str, Source], set[str]]:
        """The documents the exam may read, and those screening could not decide on just now."""
        store = self._container.document_store
        policy = self._container.config_store.read().retrieval.untrusted_directive_policy
        screener = SourceScreener(store, lambda: policy)
        usable, unsure = {}, set()
        for doc in self._documents.list():
            if not _is_ready(doc) or not doc.text.strip():
                continue
            verdict = screener.assess(doc.id)
            # Under the "flag" policy a document that addresses the assistant may still be searched.
            # It is a poor thing to write questions from, so it stays out here unless someone verified it.
            if verdict.unresolved:
                unsure.add(doc.id)
                continue
            if verdict.withheld or (verdict.assistant_directed and verdict.trust_level != "verified"):
                continue
            usable[doc.id] = Source(doc.id, doc.title, own_words(doc), content_sha256(doc.text), verdict.trust_level)
        return usable, unsure

    def keep_in_step(self) -> Exam:
        """Follow whatever happened to the documents since the last look: text, trust or screening.

        Every request about the exam passes here before it is answered, so
        nothing from a document that was withdrawn is ever shown. Looking at
        the state, and not listening for each kind of change, means no route
        and no other process can forget to tell.
        """
        with self._following:
            store = self._container.document_store
            now = (store.get_revision(), store.get_screening_revision(),
                   self._container.config_store.read().retrieval.untrusted_directive_policy)
            if now != self._followed:
                if self.store.document_ids():
                    self._follow()
                self._followed = now
        return self

    def _follow(self) -> tuple[dict[str, Source], Changes]:
        """Bring the exam to the documents as they are, and give the ones it may use.

        A document that could not be checked may have been withdrawn, or not.
        So its questions are neither deleted nor shown until it can be read.
        """
        with self._following:  # Read and followed as one step, or an older reading could bring a withdrawn document back.
            sources, unsure = self._read_sources()
            busy = unsure | {d.id for d in self._container.document_store.list() if not _is_ready(d)}
            changes = self.store.follow({s.id: s.digest for s in sources.values()}, busy,
                                        {s.id: s.trust for s in sources.values()})
            self._find_words(changes, busy)
            self._forget_missing(self.store, {d.id for d in self._container.document_store.list()})
            if unsure & self.store.document_ids():
                raise ExamError("Some of your documents could not be read just now. Nothing was changed. Try again.")
        return sources, changes

    def _find_words(self, changes: Changes, busy: set[str]) -> None:
        """Set aside each question whose quoted words are gone, and take back those whose words returned."""
        for q in self.questions(status=None):
            if q.status not in ("active", "needs_checking") or q.documents & busy:
                continue
            if not q.answerable:
                # Asked with its document hidden, but the question and its answer still come from there.
                if not all(g.spans for g in q.gold if g.document_id == q.origin_document_id):
                    changes.set_aside += 1
                    self.store.mark(q.id, "retired", WORDS_GONE)
                continue
            # A lost copy elsewhere is no loss while the words the question was written from still stand.
            for g in q.gold:
                if not g.spans and g.found_by not in ("writer", "user"):
                    self.store.drop_gold(q.fact_id, g)
            if all(any(g.spans for g in part) for part in q.parts):
                if q.status == "needs_checking":
                    self.store.mark(q.id, "active", "")
            elif q.status == "active":
                changes.set_aside += 1
                self.store.mark(q.id, "needs_checking", WORDS_GONE)

    def questions(self, **which: Any) -> list[Question]:
        """Stored questions, with their quoted words looked up in the documents as they are now."""
        questions = self.store.questions(**which)
        for q in questions:
            if self._masked:
                original = self._container.document_store.get(q.origin_document_id) if q.origin_document_id else None
                q.text, q.answer = masked_fields(original, q.text, q.answer)
            q.gold = [self._located(g) for g in q.gold]
        return questions

    def _text(self, document_id: str) -> str:
        doc = self._documents.get(document_id)
        return own_words(doc) if doc else ""

    def _located(self, gold: Gold) -> Gold:
        spans = find_all(self._text(gold.document_id), gold.quote)
        # Check the old wording first. A new mask must not make a changed quote look like a match.
        if self._masked and not spans:
            quote, = masked_fields(self._container.document_store.get(gold.document_id), gold.quote)
            return replace(gold, quote=quote, spans=())
        return replace(gold, spans=spans)

    @staticmethod
    def _forget_missing(store: ExamStore, remaining: set[str]) -> int:
        gone = store.document_ids() - remaining
        if not gone:
            return 0
        removed = store.forget(gone)
        forget_texts()
        return removed

    def forget_deleted(self) -> int:
        """A document delete also covers the exam of the other masking setting."""
        remaining = {d.id for d in self._container.document_store.list()}
        removed = self._forget_missing(self.store, remaining)
        if plain_file(path := _exam_path(self._path.parent, not self._masked)):
            other = ExamStore(path)
            try:
                removed += self._forget_missing(other, remaining)
            finally:
                other.close()
        return removed

    # --- shared steps ---

    def _private(self, text: str) -> bool:
        """Text that redaction would change never becomes part of a machine-written question."""
        return self._container.orchestrator.redact_for_policy(text) != text

    def model_name(self) -> tuple[str | None, str]:
        """The local model the exam would use, or why it has none."""
        model, why_not = local_model(self._container, self._container.config_store.read())
        return (model.name if model else None), why_not

    def _model(self, config: AppConfig) -> LocalModel:
        model, why_not = local_model(self._container, config)
        if model is None:
            raise ExamError(why_not)
        return model

    async def _search_for(self, searcher: Searcher, question: Question, depth: int = DEPTH) -> list[Passage]:
        return self._own(await searcher.search(question.text, depth, self._visible_to(question)))

    def _own(self, hits: Iterable[Passage]) -> list[Passage]:
        """The same passages with the words the document's author wrote and nothing added."""
        return [replace(hit, text=self._text(hit.document_id)[hit.start : hit.end]) for hit in hits]

    def _visible_to(self, question: Question) -> list[str] | None:
        if not question.held_out:
            return None
        return [d.id for d in self._container.document_store.list() if d.id != question.origin_document_id]

    async def _look_everywhere(self, searcher: Searcher, text: str, within: list[str] | None) -> list[Passage]:
        """The top passages of live search, keywords alone and meaning alone, so a miss by one kind is no miss."""
        seen: dict[tuple[str, int, int], Passage] = {}
        for routing in (
            {},
            {"dense_weight": 0.0, "sparse_weight": 1.0, "use_reranking": False},
            {"dense_weight": 1.0, "sparse_weight": 0.0, "literal_weight": 0.0, "use_reranking": False},
        ):
            for hit in self._own(await searcher.search(text, 4, within, **routing))[:4]:
                seen.setdefault((hit.document_id, hit.start, hit.end), hit)
        return list(seen.values())[:8]

    async def _answered_elsewhere(
        self, job: Job, searcher: Searcher, question: Question, decider: Decider, within: list[str] | None
    ) -> list[Gold] | None:
        """Passages that answer a question meant to be unanswerable. None when nobody could tell."""
        passages = await self._look_everywhere(searcher, question.text, within)
        rulings = await rule_on(job, question.text, question.answer, passages, decider)
        gold = [
            self._located(Gold(0, p.document_id, p.text[slice(*r.span)], r.by))
            for p, r in zip(passages, rulings, strict=True) if r is not None and r.supports and r.span is not None
        ]
        if gold:
            return gold
        return None if any(r is None for r in rulings) else []

    async def _why_not(self, job: Job, searcher: Searcher, model: LocalModel, question: Question) -> str:
        """Why a new question has no one right answer in the documents, or empty."""
        gold = [self._located(g) for g in question.gold]
        others = [p for p in await self._look_everywhere(searcher, question.text, None) if not any(covers(p, g) for g in gold)]
        verdict = await disputed(job, model, question.text, question.answer, others)
        if verdict is None:
            return NO_REPLY
        return "Your documents give more than one answer." if verdict else ""

    # --- building ---

    async def _build(self, job: Job, target: int) -> str:
        config = self._container.config_store.read()
        job.step("Reading your documents")
        sources, _ = self._follow()
        if not sources:
            if _still_read(self._container.document_store.list()):
                raise ExamError("Your documents are still being read. Build the exam when they are ready.")
            raise ExamError("There are no documents the exam can use yet.")
        self._retire_used_up(config, sources)
        self.store.set("unfinished", target)  # Until it is done, whatever stops it.
        model = self._model(config)
        searcher = Bench(self._container, config).searcher(Setup("current", ""), job)
        await self._recheck_refusals(job, searcher, model_decider(model))
        while True:
            enough = await self._write_until(job, model, searcher, sources, target)
            sources, _ = self._follow()
            await self._write_pairs(job, model, sources, round(target * PAIR_SHARE))
            sources, _ = self._follow()
            if not self._retire_used_up(config, sources):
                break
            # The new questions ended a comparison that could still have gone on, and its sealed questions with it.
        self.store.set("unfinished", None)
        questions = self.store.questions()
        to_answer = sum(q.answerable for q in questions)
        said = f"Your exam has {to_answer} questions to answer and {len(questions) - to_answer} to refuse."
        if enough:
            return said
        if _still_read(self._container.document_store.list()):
            return f"{said} Some documents are still being read. Build again when they are ready to go further."
        return f"{said} Your documents hold no unused text for more, so add documents to go further."

    def _retire_used_up(self, config: AppConfig, sources: dict[str, Source]) -> bool:
        """Retire sealed questions that had their last use, unless that use is not over yet."""
        if len(self.store.get("sealed_uses", [])) < SEALED_USES:
            return False
        last = next(iter(self.store.runs()), None)
        if last is not None and _can_go_on(last) and last["key"] == self._comparison(config, sources)[1]:
            return False
        self.store.retire_sealed()
        return True

    def _save_new(self, questions: Sequence[Question], sources: dict[str, Source]) -> int:
        kept = [q for q in not_repeated(questions, self.store.questions(status=None)) if self._still_says(q, sources)]
        with self.store.writing():
            for q in kept:
                side = self.store.side(q.documents)
                if side is None:
                    kept = [k for k in kept if k is not q]
                    continue
                q.split = side
            return self.store.save(kept, sources)

    def _still_says(self, question: Question, sources: dict[str, Source]) -> bool:
        """Whether the documents a question was just written from still have the text that was read."""
        docs = ((self._documents.get(d), sources.get(d)) for d in question.documents)
        return all(doc and source and content_sha256(doc.text) == source.digest for doc, source in docs)

    def _too_few_refusals(self, side: str | None) -> bool:
        """Each half needs its own questions to refuse, or the sealed half could never prove anything."""
        half = [q.answerable for q in self.store.questions() if q.split == side]
        return half.count(False) < REFUSAL_SHARE * (len(half) + 1)

    async def _write_until(
        self, job: Job, model: LocalModel, searcher: Searcher, sources: dict[str, Source], target: int,
    ) -> bool:
        """Write until the exam and its sealed part are full, or give False when the documents run out.

        Every passage is saved on its own, so a stop loses nothing.
        """
        sealed_target = round(target * SEALED_PART)
        decider = model_decider(model)
        with self.store.writing():
            seed = self.store.get("seed")
            if seed is None:
                seed = random.SystemRandom().randrange(2**31)
                self.store.set("seed", seed)
        # Passages without a usable reply since the last one that had one, and the text each was cut from.
        silent: dict[tuple[str, int, int], str] = {}
        read = self._documents_now()
        while True:
            if (now := self._documents_now()) != read:
                (sources, _), read = self._follow(), now
                silent = {p: digest for p, digest in silent.items() if p[0] in sources and sources[p[0]].digest == digest}
            questions = self.store.questions()
            short = target - len(questions)
            sealed = sum(q.answerable and q.split == "sealed" for q in questions)
            # Once the exam is full, or its sealed questions were used up, only sealed ones are still worth writing.
            only_sealed = short <= 0
            if only_sealed:
                short = sealed_target - sealed
                job.step("Writing sealed questions", min(sealed, sealed_target), sealed_target)
            else:
                job.step("Writing questions", len(questions), target)
            if short <= 0:
                return True
            waiting = [p for p in self.store.waiting_passages() if p not in silent and p[0] in sources
                       and (not only_sealed or self.store.side([p[0]]) == "sealed")]
            unheard = self.store.unheard_passages()  # These go last, or they could stop every build.
            place = next((p for p in waiting if p not in unheard), None)
            if place is None:
                sides = self.store.sides()
                pool_of = [s for s in sources.values() if not only_sealed or sides.get(s.id) != "practice"]
                taken = self.store.all_passages()
                # Roughly two and a half usable questions come out of each passage that works.
                if self.store.plan_passages(
                        sample_passages(pool_of, max(5, short // 2), seed + len(taken), taken, self._private)):
                    continue
                if not waiting:
                    if not silent:
                        return False
                    await self._blame(job, model, sources, silent)
                    silent = {}
                    continue
                place = waiting[0]
            source = sources[place[0]]
            if place[2] > len(source.text):
                self.store.finish_passage(place, "dropped", "The document changed.")
                continue
            draft = await write(job, model, source, place)
            questions = [q for q in draft.questions if not self._private(f"{q.text} {q.answer}")]
            if questions and (why := await self._why_not(job, searcher, model, questions[0])):
                questions, draft.dropped = [], why
            if draft.dropped == NO_REPLY:
                # It stays waiting. Only a usable reply later on shows that the passage was to blame.
                silent[place] = source.digest
                if len(silent) >= MAX_SILENT:
                    await self._blame(job, model, sources, silent)
                    silent = {}
                continue
            self._pass_over(silent)
            silent = {}
            side = self.store.side([source.id])
            need_refusal = self._too_few_refusals(side)
            if need_refusal and draft.missing and not self._private(draft.missing):
                await self._add_missing(job, searcher, decider, model, source, draft.missing)
                need_refusal = self._too_few_refusals(side)
            if need_refusal and questions:
                await self._hold_out(job, searcher, decider, source, questions)
            with self.store.writing():
                saved = self._save_new(questions, sources)
                self.store.finish_passage(
                    place, "written" if saved else "dropped",
                    "" if saved else draft.dropped or "It repeated another question or held personal data.")

    def _documents_now(self) -> tuple[Any, ...]:
        store = self._container.document_store
        return store.get_revision(), store.get_screening_revision()

    async def _blame(
        self, job: Job, model: LocalModel, sources: dict[str, Source], places: Collection[tuple[str, int, int]]
    ) -> None:
        """Ask again about passages that had a reply before. With no reply now either, the model is to blame: stop."""
        known = [p for p in self.store.heard_passages(NO_REPLY) if p[0] in sources and p[2] <= len(sources[p[0]].text)]
        for place in known[:KNOWN_TRIES]:
            if await replies_about(job, model, sources[place[0]], place):
                return self._pass_over(places)
        self._stop_unheard(places)

    def _pass_over(self, places: Iterable[tuple[str, int, int]]) -> None:
        """Give each passage one more turn, after all the others, and give it up when that fails too."""
        unheard = self.store.unheard_passages()
        for place in places:
            self.store.finish_passage(place, "dropped" if unheard.get(place) == NO_REPLY else "waiting", NO_REPLY)

    def _stop_unheard(self, places: Collection[tuple[str, int, int]]) -> NoReturn:
        """Stop the build, and have the next one begin with other passages."""
        unheard = self.store.unheard_passages()
        for place in places:
            if place not in unheard:  # This does not count as a failure of the passage.
                self.store.finish_passage(place, "waiting", _MODEL_AWAY)
        self.store.forget_plans()
        raise ExamError(_NO_USE.format(len(places)))

    async def _add_missing(
        self, job: Job, searcher: Searcher, decider: Decider, model: LocalModel, source: Source, text: str
    ) -> None:
        question = Question(
            text=text, style="unanswerable", answer="", fact_id=uuid.uuid4().hex, split="", answerable=False,
            origin_document_id=source.id, writer=model.name,
        )
        if await self._answered_elsewhere(job, searcher, question, decider, None) == []:
            self._save_new([question], {source.id: source})

    async def _hold_out(
        self, job: Job, searcher: Searcher, decider: Decider, source: Source, questions: list[Question]
    ) -> None:
        """Turn a fact into refusals by hiding its document, if no other document states it."""
        rest = [d.id for d in self._container.document_store.list() if d.id != source.id]
        if not rest:
            return
        elsewhere = await self._answered_elsewhere(job, searcher, questions[0], decider, rest)
        if elsewhere is None:
            return
        for q in questions:
            if elsewhere:
                q.gold = [*q.gold, *elsewhere]
            else:
                q.answerable, q.held_out, q.style = False, True, "unanswerable"

    async def _write_pairs(self, job: Job, model: LocalModel, sources: dict[str, Source], wanted: int) -> None:
        questions = self.questions()
        have = sum(q.style == "two_passage" for q in questions)
        facts = list({q.fact_id: q for q in questions if q.answerable and q.style != "two_passage" and q.gold and q.gold[0].spans}.values())
        tried = set(self.store.get("tried_pairs", []))
        for a, b, link in linked_pairs(facts, sources):
            if have >= wanted or len(tried) >= 3 * wanted:
                return
            key = _digest(a.fact_id, b.fact_id)
            if key in tried:
                continue
            job.step("Writing questions that need two passages", have, wanted)
            question = await write_pair(job, model, a, b, link, sources)
            tried.add(key)
            self.store.set("tried_pairs", sorted(tried))
            if question is not None and not self._private(f"{question.text} {question.answer}"):
                have += self._save_new([question], sources)

    # --- the user's own questions ---

    def add_question(self, text: str, answer: str, document_id: str | None, quote: str, answerable: bool) -> Question:
        text = " ".join(text.split())
        question = Question(text=text, style="natural" if answerable else "unanswerable", answer=answer.strip(),
                            fact_id=uuid.uuid4().hex, split="", answerable=answerable, source="user")
        sources, _ = self._follow()
        if answerable:
            question.gold = [self._locate(sources, document_id, quote, answer, text)]
            question.origin_document_id = question.gold[0].document_id
            side = self.store.side(question.documents)
        else:
            question.answer = ""
            side = "sealed" if sum(q.split == "sealed" for q in self.store.questions() if not q.answerable) <= sum(
                q.split == "practice" for q in self.store.questions() if not q.answerable) else "practice"
        question.split = side or "practice"
        if not self.store.save([question], sources):
            raise ExamError("That document changed just now. Try again.")
        return self.questions(ids=[question.id])[0]

    def _locate(self, sources: dict[str, Source], document_id: str | None, quote: str, answer: str, text: str) -> Gold:
        source = sources.get(document_id or "")
        if source is None:
            raise ExamError("Choose a document that is ready and not withheld.")
        if self._masked:
            text, answer, quote = masked_fields(self._container.document_store.get(source.id), text, answer, quote)
        span = find_quote(source.text, quote) if quote.strip() else None
        if span is None and quote.strip():
            raise ExamError("That quote is not in the document. Copy it exactly.")
        if span is None:
            holding = [s for s in sentences(source.text) if has_answer(source.text[slice(*s)], answer)] if answer.strip() else []
            if not holding:
                raise ExamError("The answer is not in that document word for word. Add the sentence that states it.")
            asked = content_words(text)
            span = max(holding, key=lambda s: share(asked, content_words(source.text[slice(*s)])))
        return Gold(0, source.id, source.text[slice(*span)], "user")

    def edit_question(self, question_id: str, *, text: str | None = None, answer: str | None = None,
                      quote: str | None = None, approved: bool | None = None, dropped: bool | None = None) -> Question:
        q = self.store.question(question_id)
        if q is None:
            raise KeyError(question_id)
        if q.status == "retired":
            raise ExamError(f"{q.reason} So it can only be deleted.")
        if text is not None and " ".join(text.split()) != q.text:
            q.text = " ".join(text.split())
            approved = True if approved is None else approved
        new_answer = answer is not None and answer.strip() != q.answer
        if q.answerable and (new_answer or quote):
            if new_answer:
                q.answer = (answer or "").strip()
                if not q.answer:
                    raise ExamError("A question that can be answered needs an answer.")
            # Other wordings share these quotes, and copies elsewhere were judged against the old answer.
            q.fact_id, q.gold = uuid.uuid4().hex, [g for g in q.gold if g.found_by in ("writer", "user")]
            if quote:
                if q.style == "two_passage":
                    raise ExamError("This question rests on two quotes. Delete it and add a new one instead.")
                q.gold = [self._locate(self.sources(), q.origin_document_id, quote, q.answer, q.text)]
            approved = True if approved is None else approved
            if q.status == "needs_checking" and all(self._located(g).spans for g in q.gold):
                q.status, q.reason = "active", ""
        if approved and q.status == "needs_checking" and not q.answerable:
            q.status, q.reason = "active", ""  # A person looked, and that outranks the model.
        if approved is not None and q.source != "user":
            q.source = "approved" if approved else "machine"
        if dropped is not None:
            if dropped:
                q.status, q.reason = "dropped", "You removed it."
            elif q.answerable and all(self._located(g).spans for g in q.gold):
                q.status, q.reason = "active", ""
            else:
                q.status, q.reason = "needs_checking", "Your documents may have changed while it was away."
        if not self.store.save([q]):
            raise ExamError("Its document changed just now. Try again.")
        return self.questions(ids=[q.id])[0]

    # --- taking the exam ---

    def _new_run(self, job: Job, key: str, questions: Sequence[Question]) -> dict[str, Any]:
        run = {
            "id": uuid.uuid4().hex, "kind": "tune", "status": "running", "created_at": time.time(), "key": key,
            "basis": _basis(questions), "seconds": 0.0, "model_calls": 0,
        }
        self.store.save_run(run)
        job.run_id = run["id"]
        return run

    async def _hits(
        self, job: Job, run_id: str, setup: Setup, bench: Bench, questions: Sequence[Question], stage: str
    ) -> dict[str, list[Passage]]:
        """What one setup finds for each question. Finished searches are read back when a stopped run continues."""
        stored = self.store.results(run_id, setup.id)
        searcher: Searcher | None = None
        hits: dict[str, list[Passage]] = {}
        for number, q in enumerate(questions):
            job.step(stage, number, len(questions))
            saved = stored.get(q.id)
            if saved is not None:
                hits[q.id] = self._passages(saved)
                continue
            if searcher is None:
                searcher = bench.searcher(setup, job)
            hits[q.id] = await self._search_for(searcher, q)
            self.store.save_result(run_id, setup.id, q.id, hits=_positions(hits[q.id]))
        return hits

    def _passages(self, positions: Iterable[Sequence[Any]]) -> list[Passage]:
        result = []
        for document_id, start, end in positions:
            doc = self._documents.get(document_id)
            # A document that is gone keeps its place in the list, so the others keep their rank.
            result.append(Passage(document_id, doc.title if doc else "", start, end, self._text(document_id)[start:end]))
        return result

    async def _recheck_refusals(self, job: Job, searcher: Searcher, decider: Decider) -> None:
        """Text that changed may answer a question that had no answer. Those sit out until this has looked."""
        waiting = [q for q in self.questions(status="needs_checking") if not q.answerable]
        for number, q in enumerate(waiting):
            job.step("Checking the questions that should be refused", number, len(waiting))
            answered = await self._answered_elsewhere(job, searcher, q, decider, self._visible_to(q))
            if answered and q.source != "machine":
                # The model can be wrong, and a person wrote or approved this one.
                self.store.mark(q.id, "needs_checking", MAY_ANSWER)
            elif answered:
                self.store.mark(q.id, "retired", "Your documents now answer it.")
            elif answered is not None:
                self.store.mark(q.id, "active", "")

    @staticmethod
    async def _answered(job: Job, model: LocalModel, q: Question, hits: Sequence[Passage]) -> bool | None:
        """Whether the model answers from these passages, for a question it should refuse. None when the call failed."""
        if not hits:
            return False
        try:
            given = (await answers_from(job, model, hits, [q.text]))[0]
        except NoReply:
            return None
        return None if given is None else bool(given)

    # --- tuning ---

    def _state_key(self, config: AppConfig) -> str:
        """The settings, documents and screening a result is valid for."""
        store = self._container.document_store
        settings = config.model_dump(mode="json")
        if self._masked:
            settings["masking"] = self._container.retrieval_engine.searched_as
        return _digest(settings, store.get_revision(), store.get_screening_revision())

    def _comparison(self, config: AppConfig, sources: dict[str, Source]) -> tuple[list[Question], str]:
        """The questions a comparison would ask now, and a key that is the same for the same comparison."""
        questions = [q for q in self.questions() if q.documents <= set(sources)]
        return questions, _digest(self._state_key(config), sorted((q.id, q.text, q.answer) for q in questions))

    async def _tune(self, job: Job) -> str:
        config = self._container.config_store.read()
        job.step("Reading your documents")
        sources, _ = self._follow()
        model = self._model(config)
        decider = model_decider(model)
        bench = Bench(self._container, config)
        await self._recheck_refusals(job, bench.searcher(Setup("current", ""), job), decider)
        self._retire_used_up(config, sources)  # The last comparison may have ended before it could do this.
        questions, key = self._comparison(config, sources)
        sealed = [q for q in questions if q.split == "sealed"]
        sealed_documents = {d for q in sealed for d in q.written_from}
        # Strict even after a sealed set has retired: no document with sealed questions helps to choose.
        practice = [q for q in questions if q.split == "practice" and q.answerable and not q.written_from & sealed_documents]
        if len(practice) < MIN_PRACTICE:
            raise ExamError(f"Tuning needs at least {MIN_PRACTICE} practice questions and there are {len(practice)}. "
                            "Build a larger exam first.")
        state = self._state_key(config)
        run = self._open_tuning(job, key, questions)
        run.update(state=state, user_comparison=None, refusals=None, undecided=0, no_decision=False)

        dense = bool(self._container.retrieval_engine.model_status()["dense_enabled"])
        setups = candidates(config, dense=dense)
        # Setups that share an index run together, so each index is built once.
        ordered = sorted(setups, key=lambda s: _digest(Bench.index_key(with_setup(config, s))) if s.id != "current" else "")
        tried: dict[str, dict[str, list[Passage]]] = {}
        for number, setup in enumerate(ordered, 1):
            tried[setup.id] = await self._hits(
                job, run["id"], setup, bench, practice, f"Trying setup {number} of {len(ordered)}: {setup.label}")
        undecided = await pool(job, self.store, practice, list(tried.values()), decider, self._located)
        judged = [q for q in practice if q.fact_id not in undecided]
        if len(judged) < MIN_PRACTICE:
            raise ExamError(f"The local model gave no usable reply about {len(practice) - len(judged)} of "
                            f"{len(practice)} practice questions. Check that it is running, then compare again.")
        run["undecided"], practice = len(practice) - len(judged), judged
        scores = {s.id: [score(q, tried[s.id][q.id]) for q in practice] for s in setups}
        if run.get("frozen"):
            # A stopped run already chose, and may have opened the sealed questions since. It keeps its choice.
            challenger, cheaper = next(s for s in setups if s.id == run["frozen"]), run["frozen_as_cheaper"]
        else:
            challenger, cheaper = await self._choose(job, bench, setups, scores, practice)
        groups = clusters(practice)
        run["setups"] = [{
            "id": s.id, "label": s.label, "changes": s.changes, "score": statistics.fmean(scores[s.id]),
            "found": sum(found(q, tried[s.id][q.id]) for q in practice), "questions": len(practice),
            "challenger": challenger is not None and s.id == challenger.id,
        } for s in setups]
        if challenger is None:
            rival = max(setups[1:], key=lambda s: statistics.fmean(scores[s.id]))
            result = compare(scores["current"], scores[rival.id], groups, alpha=ALPHA / SEALED_USES)
            said = f"Nothing beat your current setup on the {len(practice)} practice questions."
            if result.wins or result.losses:
                said += f" The smallest gain they could reliably show is {result.detectable:.3f}."
            return self._finish_tuning(job, run, Verdict.NOT_PROVEN, said, result, "practice", practice, scores, rival)
        # Written down before any sealed question is asked, so what follows cannot change the choice.
        run["frozen"], run["frozen_as_cheaper"] = challenger.id, cheaper
        self.store.save_run(run)

        on_practice = compare(scores["current"], scores[challenger.id], groups, alpha=ALPHA / SEALED_USES)
        answerable = [q for q in sealed if q.answerable]
        small = too_small(len(answerable), len(set(clusters(answerable))), cheaper=cheaper)
        if small:
            return self._finish_tuning(
                job, run, Verdict.NOT_PROVEN,
                f"{challenger.label} looks better on practice questions, but this is a suggestion, not proof. {small}"
                if on_practice.gain > 0 else
                f"{challenger.label} is faster and about as good on practice questions, but that is not proof. {small}",
                on_practice, "practice", practice, scores, challenger)
        return await self._open_sealed(job, run, bench, setups[0], challenger, cheaper, sealed, model, decider)

    def _open_tuning(self, job: Job, key: str, questions: Sequence[Question]) -> dict[str, Any]:
        """Continue a stopped comparison of exactly the same things, or start a new one."""
        last = next(iter(self.store.runs()), None)
        if last is not None and last["key"] == key:
            if not _can_go_on(last):
                raise ExamError("Nothing has changed since the last comparison, so its result still stands. "
                                "Asking the sealed questions again would only use them up.")
            last["status"] = "running"
            self.store.save_run(last)
            job.run_id = last["id"]
            return last
        return self._new_run(job, key, questions)

    @staticmethod
    async def _choose(
        job: Job, bench: Bench, setups: Sequence[Setup], scores: dict[str, list[float]], practice: Sequence[Question]
    ) -> tuple[Setup | None, bool]:
        """The one setup to put to the proof: the best on practice, or else a faster one that is about as good."""
        mean = {s.id: statistics.fmean(scores[s.id]) for s in setups}
        best = max(setups, key=lambda s: mean[s.id])
        sample = [q.text for q in practice[:15]]
        live = bench.searcher(setups[0], job)

        async def is_faster(setup: Setup) -> bool:
            job.step("Timing the setups")
            now, then = await milliseconds(live, bench.searcher(setup, job), sample, job)
            return then <= FASTER * now

        if mean[best.id] > mean["current"] + 1e-9:
            return best, await is_faster(best)
        for setup in sorted(setups[1:], key=lambda s: -mean[s.id]):
            if mean[setup.id] < mean["current"] - CHEAPER_MARGIN / 2:
                break
            if setup.id in ("no_rerank", "shallower", "larger_chunks") and await is_faster(setup):
                return setup, True
        return None, False

    async def _open_sealed(
        self, job: Job, run: dict[str, Any], bench: Bench, current: Setup, challenger: Setup,
        cheaper: bool, sealed: Sequence[Question], model: LocalModel, decider: Decider,
    ) -> str:
        answerable = [q for q in sealed if q.answerable]
        with self.store.writing():
            uses = self.store.get("sealed_uses", [])
            if run["id"] not in uses:
                # Counted before the first look, so a run that is stopped halfway still pays for it.
                uses.append(run["id"])
                self.store.set("sealed_uses", uses)
        pair = (current, challenger)
        hits = {s.id: await self._hits(job, run["id"], s, bench, answerable, f"Sealed questions: {s.label}") for s in pair}
        undecided = await pool(job, self.store, answerable, list(hits.values()), decider, self._located)
        run["undecided"] = sum(q.fact_id in undecided for q in answerable)
        if run["undecided"] > MAX_UNDECIDED * len(sealed):
            return self._no_decision(job, run, challenger, len(sealed))
        answerable = [q for q in answerable if q.fact_id not in undecided]
        scores = {s.id: [score(q, hits[s.id][q.id]) for q in answerable] for s in pair}
        result = compare(scores["current"], scores[challenger.id], clusters(answerable), alpha=ALPHA / SEALED_USES)
        own = [i for i, q in enumerate(answerable) if q.source == "user"]
        user = compare([scores["current"][i] for i in own], [scores[challenger.id][i] for i in own],
                       clusters([answerable[i] for i in own])) if own else None
        run["user_comparison"] = _figures(user) if user else None
        verdict, reason = decide(result, cheaper=cheaper, user=user, false_answers=FalseAnswers(1, 0, 0))
        if verdict in (Verdict.BETTER, Verdict.CHEAPER):
            # Only a setup that has otherwise passed is worth the slow refusal check.
            to_refuse = [q for q in sealed if not q.answerable]
            refusals = await self._false_answers(job, bench, pair, to_refuse, model)
            run["undecided"] += len(to_refuse) - refusals.questions
            if run["undecided"] > MAX_UNDECIDED * len(sealed):
                return self._no_decision(job, run, challenger, len(sealed))
            run["refusals"] = {**asdict(refusals), "allowed_rise": MAX_FALSE_ANSWER_RISE}
            verdict, reason = decide(result, cheaper=cheaper, user=user, false_answers=refusals)
        return self._finish_tuning(job, run, verdict, f"{challenger.label}: {reason}", result, "sealed", answerable,
                                   scores, challenger)

    async def _false_answers(
        self, job: Job, bench: Bench, pair: tuple[Setup, Setup], questions: Sequence[Question], model: LocalModel
    ) -> FalseAnswers:
        """What each setup makes the model answer that it should refuse. A failed call leaves its question out for both."""
        found_by = []
        for setup in pair:
            searcher = bench.searcher(setup, job)
            found_by.append([await self._search_for(searcher, q, FOUND_WITHIN) for q in questions])
        asked = before = after = 0
        for number, (q, now, then) in enumerate(zip(questions, *found_by, strict=True)):
            job.step("Checking questions that should be refused", number, len(questions))
            first = await self._answered(job, model, q, now)
            second = first if _positions(now) == _positions(then) else await self._answered(job, model, q, then)
            if first is not None and second is not None:
                asked, before, after = asked + 1, before + first, after + second
        return FalseAnswers(asked, before, after)

    def _no_decision(self, job: Job, run: dict[str, Any], challenger: Setup, asked: int) -> str:
        """Too many model calls failed. The same comparison may be run again, which costs no further use."""
        reason = (f"No decision. The local model gave no usable reply on {run['undecided']} of {asked} sealed questions, "
                  f"and at most {MAX_UNDECIDED:.0%} may be left out. Check that it is running, then compare again.")
        run.update(status="finished", verdict=Verdict.NOT_PROVEN.value, no_decision=True, reason=reason,
                   compared_on="sealed", challenger=challenger.id, seconds=round(time.time() - job.started_at, 1),
                   model_calls=job.model_calls)
        self.store.save_run(run)
        return reason

    def _finish_tuning(
        self, job: Job, run: dict[str, Any], verdict: Verdict, reason: str, result: Comparison,
        stage: str, questions: Sequence[Question], scores: dict[str, list[float]], challenger: Setup,
    ) -> str:
        current = self._container.config_store.read()
        if self._state_key(current) != run["state"]:
            raise ExamError("Your documents or settings changed during the comparison. Run it again.")
        changed = [
            {"question_id": q.id, "before": before, "after": after}
            for q, before, after in zip(questions, scores["current"], scores[challenger.id], strict=True)
            if abs(before - after) > 1e-9
        ]
        run.update(
            status="finished", verdict=verdict.value, reason=reason, comparison=_figures(result), compared_on=stage,
            score_before=statistics.fmean(scores["current"]), score_after=statistics.fmean(scores[challenger.id]),
            challenger=challenger.id, changed_questions=changed, seconds=round(time.time() - job.started_at, 1),
            model_calls=job.model_calls,
        )
        with self.store.writing():
            self.store.save_run(run)
            self._retire_used_up(current, {})
        return reason

    # --- applying ---

    def apply(self, run_id: str) -> dict[str, Any]:
        run, setup = self._proven(run_id)
        if run.get("applied_at") and not run.get("undone_at"):
            raise ExamError("This setup is already in use.")
        before = self._container.config_store.read()
        if self._state_key(before) != run["state"]:
            raise ExamError("Your documents or settings changed since this comparison. Run it again before applying.")
        previous = {name: getattr(before.retrieval, name) for name in setup.changes}
        self._switch(before, setup.changes, lambda r: r.update(applied_at=time.time(), undone_at=None, previous=previous),
                     run_id, state=run["state"])
        return self.store.run(run_id) or run

    def undo(self, run_id: str) -> dict[str, Any]:
        run, setup = self._proven(run_id)
        if not run.get("applied_at") or run.get("undone_at"):
            raise ExamError("This setup is not in use.")
        now = self._container.config_store.read()
        if any(getattr(now.retrieval, name) != value for name, value in setup.changes.items()):
            raise ExamError("These settings were changed again after this setup was applied, so there is nothing safe to undo.")
        self._switch(now, run["previous"], lambda r: r.update(undone_at=time.time()), run_id)
        return self.store.run(run_id) or run

    def _proven(self, run_id: str) -> tuple[dict[str, Any], Setup]:
        run = self.store.run(run_id)
        if run is None:
            raise KeyError(run_id)
        if run.get("verdict") not in (Verdict.BETTER.value, Verdict.CHEAPER.value):
            raise ExamError("This comparison did not prove a change, so there is nothing to apply.")
        chosen = next(s for s in run["setups"] if s["id"] == run["challenger"])
        return run, Setup(chosen["id"], chosen["label"], chosen["changes"])

    def _switch(self, before: AppConfig, values: dict[str, Any], note: Callable[[dict[str, Any]], None], run_id: str,
                state: str | None = None) -> None:
        """Change exactly these settings, live and on disk, or nothing at all."""
        config = with_setup(before, Setup("", "", values))
        store = self._container.config_store

        def persist() -> AppConfig:
            if store.read() != before or (state is not None and self._state_key(before) != state):
                raise ExamError("Your documents or settings changed at the same moment. Nothing was applied.")
            stored = store.write(config)
            try:
                self.store.update_run(run_id, note)
            except BaseException:
                store.write(before)
                raise
            return stored

        self._container.apply_config(config, persist=persist)


def _can_go_on(run: dict[str, Any]) -> bool:
    """A comparison that stopped, or could not decide, goes on where it was and costs no further use."""
    return run["status"] != "finished" or bool(run.get("no_decision"))


def _figures(result: Comparison) -> dict[str, Any]:
    """The comparison as stored. With no question changed, or one document, nothing says how small a gain would show."""
    known = (result.wins or result.losses) and math.isfinite(result.detectable)
    return {**asdict(result), "detectable": result.detectable if known else None}


def _basis(questions: Sequence[Question]) -> dict[str, int]:
    return {source: sum(q.source == source for q in questions) for source in ("machine", "approved", "user")}


__all__ = ["Exam", "ExamError"]

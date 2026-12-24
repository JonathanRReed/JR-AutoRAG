"""The living exam: write it, take it, tune against it, and keep it in step with the documents."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import statistics
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import asdict, replace
from typing import Any

from ...schemas.config import AppConfig
from ..documents import content_sha256
from ..source_screening import SourceScreener
from . import job as jobs
from .job import ExamError, Job
from .judge import Decider, model_decider, rule_on
from .model import LocalModel, Passage, local_model
from .scoring import FOUND_WITHIN, clusters, found, pool, score
from .setups import DEPTH, Bench, Searcher, Setup, candidates, milliseconds, ready_for_exam, ready_to_tune, with_setup
from .spans import content_words, find_all, find_quote, forget_texts, has_answer, own_words, same_answer, sentences, share
from .stats import (
    ALPHA,
    CHEAPER_MARGIN,
    MAX_FALSE_ANSWER_RISE,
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
    Source,
    answers_from,
    linked_pairs,
    not_repeated,
    pattern_questions,
    sample_passages,
    write,
    write_pair,
)

logger = logging.getLogger(__name__)

REFUSAL_SHARE = 0.25
PAIR_SHARE = 0.1
MIN_PRACTICE = 10
# "Cheaper" has to be something a person would notice.
FASTER = 0.8
QUIET_SECONDS = 20.0
AUTO_CHECK_SECONDS = 120.0
NEW_TEXT_PASSAGES = 3
NEW_TEXT_LIMIT = 20

DEFAULT_SETTINGS = {
    # A check after documents change only searches: seconds of work and no model.
    "check_on_change": True,
    # Writing questions wakes the local model, which costs minutes and battery, so it waits to be asked.
    "write_on_change": False,
}


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _is_ready(doc: Any) -> bool:
    return doc.metadata.get("processing_status", "ready") == "ready"


def _positions(hits: Iterable[Passage]) -> list[list[Any]]:
    return [[h.document_id, h.start, h.end] for h in hits]


class Exam:
    def __init__(self, container: Any) -> None:
        self._container = container
        self.store = ExamStore(container.data_dir / "exam.db")
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self.job: Job | None = None

    def close(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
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
            if self.job is not None and self.job.running:
                raise ExamError("The exam is already busy. Wait for it to finish or stop it first.")
            job = self.job = Job(kind, seconds=minutes * 60)

        def finished() -> None:
            self.store.add("model_calls", job.model_calls)
            self.store.add("model_seconds", job.model_seconds)
            if job.run_id and job.status != "finished":
                self.store.update_run(job.run_id, lambda run: run.update(
                    status="failed" if job.status == "failed" else "stopped", reason=job.message))

        jobs.start(job, work, finished)
        return job

    def build(self, target: int = 150, minutes: float = 60, use_model: bool = True) -> Job:
        ready_for_exam(self._container, self._container.config_store.read())
        return self._start("build", minutes, lambda job: self._build(job, target, use_model))

    def check(self, *, answers: bool = False, write_new: bool = False, use_model: bool = True,
              minutes: float = 30, trigger: str = "you") -> Job:
        ready_for_exam(self._container, self._container.config_store.read())
        if not self.store.questions():
            raise ExamError("There is no exam yet. Build one first.")
        return self._start("check", minutes, lambda job: self._check(job, answers, write_new, use_model, trigger))

    def tune(self, minutes: float = 60) -> Job:
        config = self._container.config_store.read()
        ready_for_exam(self._container, config)
        ready_to_tune(config)
        return self._start("tune", minutes, self._tune)

    # --- documents ---

    def sources(self) -> dict[str, Source]:
        """Documents the exam may read: ready, and not withheld from the model by source screening."""
        store = self._container.document_store
        policy = self._container.config_store.read().retrieval.untrusted_directive_policy
        screener = SourceScreener(store, lambda: policy)
        usable = {}
        for doc in store.list():
            if not _is_ready(doc) or not doc.text.strip():
                continue
            verdict = screener.assess(doc.id)
            # Under the "flag" policy a document that addresses the assistant may still be searched.
            # It is a poor thing to write questions from, so it stays out here unless someone verified it.
            if verdict.withheld or verdict.unresolved or (verdict.assistant_directed and verdict.trust_level != "verified"):
                continue
            usable[doc.id] = Source(doc.id, doc.title, own_words(doc.text), content_sha256(doc.text), verdict.trust_level)
        return usable

    def _follow(self, sources: dict[str, Source]) -> None:
        busy = {d.id for d in self._container.document_store.list() if not _is_ready(d)}
        changes = self.store.follow({s.id: s.digest for s in sources.values()}, busy)
        self._find_words(changes, busy)
        self._note(changes)
        self.forget_deleted()  # One may have been deleted since ``sources`` was read.

    def _find_words(self, changes: Changes, busy: set[str]) -> None:
        """Set aside each question whose quoted words are gone, and take back those whose words returned."""
        for q in self.questions(status=None):
            if not q.answerable or q.status not in ("active", "needs_checking") or q.documents & busy:
                continue
            # A lost copy elsewhere is no loss while the words the question was written from still stand.
            for g in q.gold:
                if not g.spans and g.found_by not in ("writer", "user"):
                    self.store.drop_gold(q.fact_id, g)
            if all(any(g.spans for g in part) for part in q.parts):
                changes.kept += bool(q.documents & set(changes.replaced))
                if q.status == "needs_checking":
                    self.store.mark(q.id, "active", "")
            elif q.status == "active":
                changes.set_aside += 1
                self.store.mark(q.id, "needs_checking", "The words it was written from are no longer in the document.")

    def questions(self, **which: Any) -> list[Question]:
        """Stored questions, with their quoted words looked up in the documents as they are now."""
        questions = self.store.questions(**which)
        for q in questions:
            q.gold = [self._located(g) for g in q.gold]
        return questions

    def _text(self, document_id: str) -> str:
        doc = self._container.document_store.get(document_id)
        return own_words(doc.text) if doc else ""

    def _located(self, gold: Gold) -> Gold:
        return replace(gold, spans=find_all(self._text(gold.document_id), gold.quote))

    def _note(self, changes: Changes) -> None:
        """Add to what the next check has to report."""
        if not changes and not changes.set_aside:
            return
        with self.store.writing():
            waiting = Changes(**self.store.get("changes", {}))
            for name in ("added", "replaced", "removed"):
                setattr(waiting, name, sorted({*getattr(waiting, name), *getattr(changes, name)}))
            for name in ("deleted", "set_aside", "kept"):
                setattr(waiting, name, getattr(waiting, name) + getattr(changes, name))
            self.store.set("changes", asdict(waiting))

    def forget_deleted(self) -> int:
        """Delete everything written from documents that are gone. Part of every document delete."""
        gone = self.store.document_ids() - {d.id for d in self._container.document_store.list()}
        if not gone:
            return 0
        removed = self.store.forget(gone)
        forget_texts()
        self._note(Changes(removed=sorted(gone), deleted=removed))
        self.documents_changed()
        return removed

    def documents_changed(self) -> None:
        """Called after the search index moved. Catches up once things have been quiet for a while."""
        if not self.store.document_ids():
            return
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(QUIET_SECONDS, self._catch_up)
            self._timer.daemon = True
            self._timer.start()

    def _catch_up(self) -> None:
        """Retire what the new text no longer supports, then check the exam if the user wants that."""
        try:
            if self.job is not None and self.job.running:
                self.documents_changed()  # Busy. Try again after another quiet spell.
                return
            self._follow(self.sources())
            settings = self.settings()
            if settings["check_on_change"] and self.store.questions():
                writing = settings["write_on_change"]
                self.check(write_new=writing, use_model=writing, trigger="documents changed",
                           minutes=(10 * AUTO_CHECK_SECONDS if writing else AUTO_CHECK_SECONDS) / 60)
        except Exception:
            logger.warning("Could not check the exam after documents changed", exc_info=True)

    def settings(self) -> dict[str, bool]:
        return {**DEFAULT_SETTINGS, **self.store.get("settings", {})}

    # --- shared steps ---

    def _private(self, text: str) -> bool:
        """Text that redaction would change never becomes part of a machine-written question."""
        return self._container.orchestrator.redact_for_policy(text) != text

    def model_name(self) -> tuple[str | None, str]:
        """The local model the exam would use, or why it has none."""
        model, why_not = self._model(self._container.config_store.read())
        return (model.name if model else None), why_not

    def _model(self, config: AppConfig, wanted: bool = True) -> tuple[LocalModel | None, str]:
        return local_model(self._container, config) if wanted else (None, "The model was not used.")

    async def _search_for(self, searcher: Searcher, question: Question, depth: int = DEPTH, **routing: Any) -> list[Passage]:
        return self._own(await searcher.search(question.text, depth, self._visible_to(question), **routing))

    def _own(self, hits: Iterable[Passage]) -> list[Passage]:
        """The same passages with the words the document's author wrote and nothing added."""
        return [replace(hit, text=self._text(hit.document_id)[hit.start : hit.end]) for hit in hits]

    def _visible_to(self, question: Question) -> list[str] | None:
        if not question.held_out:
            return None
        return [d.id for d in self._container.document_store.list() if d.id != question.origin_document_id]

    async def _answered_elsewhere(
        self, job: Job, searcher: Searcher, question: Question, decider: Decider | None, within: list[str] | None
    ) -> list[Gold] | None:
        """Passages that answer a question meant to be unanswerable. None when nobody could tell.

        Looks with keywords alone, with meaning alone and with live search, so
        a miss by one kind of search is not taken for a missing answer.
        """
        seen: dict[tuple[str, int, int], Passage] = {}
        for routing in (
            {},
            {"dense_weight": 0.0, "sparse_weight": 1.0, "use_reranking": False},
            {"dense_weight": 1.0, "sparse_weight": 0.0, "literal_weight": 0.0, "use_reranking": False},
        ):
            for hit in self._own(await searcher.search(question.text, 4, within, **routing))[:4]:
                seen.setdefault((hit.document_id, hit.start, hit.end), hit)
        passages = list(seen.values())[:8]
        rulings = await rule_on(job, question.text, question.answer, passages, decider)
        gold = [
            self._located(Gold(0, p.document_id, p.text[slice(*r.span)], r.by))
            for p, r in zip(passages, rulings, strict=True) if r is not None and r.supports and r.span is not None
        ]
        if gold:
            return gold
        return None if any(r is None for r in rulings) else []

    # --- building ---

    async def _build(self, job: Job, target: int, use_model: bool) -> str:
        config = self._container.config_store.read()
        job.step("Reading your documents")
        sources = self.sources()
        if not sources:
            raise ExamError("There are no documents the exam can use yet.")
        first_time = not self.store.questions(status=None)
        self._follow(sources)
        if first_time:
            self.store.set("changes", {})  # Nothing changed for an exam that does not exist yet.
        model, why_not = self._model(config, use_model)
        if model is None:
            return self._build_from_patterns(sources, target, why_not)
        for q in self.store.questions(status=None):
            if q.writer == "patterns" and q.source == "machine":
                self.store.delete_question(q.id)
        searcher = Bench(self._container, config).searcher(Setup("current", ""), job)
        await self._recheck_refusals(job, searcher, model_decider(model), [])
        await self._write_until(job, model, searcher, sources, target)
        await self._write_pairs(job, model, sources, round(target * PAIR_SHARE))
        counts = self._counts()
        return f"Your exam has {counts['answerable']} questions to answer and {counts['unanswerable']} to refuse."

    def _build_from_patterns(self, sources: dict[str, Source], target: int, why_not: str) -> str:
        existing = self.store.questions(status=None)
        if any(q.writer not in ("", "patterns") for q in existing):
            return f"{why_not} The questions you already have were kept and none were added."
        fresh = [q for q in pattern_questions(self._container.document_store, sources, target)
                 if not self._private(f"{q.text} {q.answer}")]
        saved = self._save_new(fresh, existing)
        return (
            f"{why_not} Wrote {saved} simple questions from sentence patterns instead. They copy your documents' own "
            "words, so they can only suggest a change, not prove one."
        )

    def _save_new(self, questions: Sequence[Question], existing: Iterable[Question]) -> int:
        kept = not_repeated(questions, existing)
        with self.store.writing():
            for q in kept:
                side = self.store.side(q.documents)
                if side is None:
                    kept = [k for k in kept if k is not q]
                    continue
                q.split = side
            return self.store.save(kept)

    def _counts(self) -> dict[str, int]:
        questions = self.store.questions()
        answerable = sum(q.answerable for q in questions)
        return {"answerable": answerable, "unanswerable": len(questions) - answerable}

    async def _write_until(
        self, job: Job, model: LocalModel, searcher: Searcher, sources: dict[str, Source], target: int,
        only: set[str] | None = None, passages: int | None = None,
    ) -> None:
        """Write until the exam is full or the documents run out. Every passage is saved on its own, so a stop loses nothing."""
        decider = model_decider(model)
        with self.store.writing():
            seed = self.store.get("seed")
            if seed is None:
                seed = random.SystemRandom().randrange(2**31)
                self.store.set("seed", seed)
        done = 0
        while passages is None or done < passages:
            counts = self._counts()
            total = sum(counts.values())
            job.step("Writing questions", min(total, target), target)
            if passages is None and total >= target:
                return
            place = next((p for p in self.store.waiting_passages() if only is None or p[0] in only), None)
            if place is None:
                pool_of = [s for s in sources.values() if only is None or s.id in only]
                # Roughly two and a half usable questions come out of each passage that works.
                wanted = passages - done if passages is not None else max(5, (target - total) // 2)
                taken = self.store.all_passages()
                if not self.store.plan_passages(sample_passages(pool_of, wanted, seed + len(taken), taken, self._private)):
                    return
                continue
            done += 1
            source = sources.get(place[0])
            if source is None or place[2] > len(source.text):
                self.store.finish_passage(place, "dropped", "The document changed.")
                continue
            draft = await write(job, model, source, place)
            need_refusal = counts["unanswerable"] < REFUSAL_SHARE * (total + 1)
            questions = [q for q in draft.questions if not self._private(f"{q.text} {q.answer}")]
            if need_refusal and draft.missing and not self._private(draft.missing):
                await self._add_missing(job, searcher, decider, model, source, draft.missing)
                need_refusal = self._counts()["unanswerable"] < REFUSAL_SHARE * (total + 1)
            if need_refusal and questions:
                await self._hold_out(job, searcher, decider, source, questions)
            with self.store.writing():
                saved = self._save_new(questions, self.store.questions())
                self.store.finish_passage(
                    place, "written" if saved else "dropped",
                    "" if saved else draft.dropped or "It repeated another question or held personal data.")

    async def _add_missing(
        self, job: Job, searcher: Searcher, decider: Decider, model: LocalModel, source: Source, text: str
    ) -> None:
        question = Question(
            text=text, style="unanswerable", answer="", fact_id=uuid.uuid4().hex, split="", answerable=False,
            origin_document_id=source.id, writer=model.name,
        )
        if await self._answered_elsewhere(job, searcher, question, decider, None) == []:
            self._save_new([question], self.store.questions())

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
        questions = self.store.questions()
        have = sum(q.style == "two_passage" for q in questions)
        facts = list({q.fact_id: q for q in questions if q.answerable and q.style != "two_passage" and q.gold}.values())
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
                have += self._save_new([question], questions)

    # --- the user's own questions ---

    def add_question(self, text: str, answer: str, document_id: str | None, quote: str, answerable: bool) -> Question:
        text = " ".join(text.split())
        question = Question(text=text, style="natural" if answerable else "unanswerable", answer=answer.strip(),
                            fact_id=uuid.uuid4().hex, split="", answerable=answerable, source="user")
        sources = self.sources()
        self._follow(sources)
        if answerable:
            question.gold = [self._locate(sources, document_id, quote, answer, text)]
            question.origin_document_id = question.gold[0].document_id
            side = self.store.side(question.documents)
        else:
            question.answer = ""
            side = "sealed" if sum(q.split == "sealed" for q in self.store.questions() if not q.answerable) <= sum(
                q.split == "practice" for q in self.store.questions() if not q.answerable) else "practice"
        question.split = side or "practice"
        if not self.store.save([question]):
            raise ExamError("That document changed just now. Try again.")
        return self.questions(ids=[question.id])[0]

    @staticmethod
    def _locate(sources: dict[str, Source], document_id: str | None, quote: str, answer: str, text: str) -> Gold:
        source = sources.get(document_id or "")
        if source is None:
            raise ExamError("Choose a document that is ready and not withheld.")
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
            raise ExamError("The text this question was written from is gone, so it can only be deleted.")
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
        if approved is not None and q.source != "user":
            q.source = "approved" if approved else "machine"
        if dropped is not None:
            q.status, q.reason = ("dropped", "You removed it.") if dropped else ("active", "")
        if not self.store.save([q]):
            raise ExamError("Its document changed just now. Try again.")
        return self.questions(ids=[q.id])[0]

    # --- taking the exam ---

    def _new_run(self, job: Job, kind: str, key: str, trigger: str, questions: Sequence[Question]) -> dict[str, Any]:
        run = {
            "id": uuid.uuid4().hex, "kind": kind, "status": "running", "created_at": time.time(), "key": key,
            "trigger": trigger, "basis": _basis(questions), "seconds": 0.0, "model_calls": 0,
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
            saved = stored.get(q.id, (None, None))[0]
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
            doc = self._container.document_store.get(document_id)
            # A document that is gone keeps its place in the list, so the others keep their rank.
            result.append(Passage(document_id, doc.title if doc else "", start, end, self._text(document_id)[start:end]))
        return result

    async def _check(self, job: Job, answers: bool, write_new: bool, use_model: bool, trigger: str) -> str:
        config = self._container.config_store.read()
        job.step("Reading your documents")
        sources = self.sources()
        self._follow(sources)
        model, why_not = self._model(config, use_model)
        if answers and model is None:
            raise ExamError(why_not)
        decider = model_decider(model) if model else None
        changes = Changes(**self.store.get("changes", {}))
        changed = {*changes.added, *changes.replaced} & set(sources)
        bench = Bench(self._container, config)
        current = Setup("current", "Your current setup")
        searcher = bench.searcher(current, job)
        await self._recheck_refusals(job, searcher, decider, sorted(changed))
        before_writing = {q.id for q in self.store.questions()}
        if write_new and model is not None and changed:
            wanted = min(NEW_TEXT_LIMIT, NEW_TEXT_PASSAGES * len(changed))
            await self._write_until(job, model, searcher, sources, 0, only=changed, passages=wanted)

        questions = self.questions()
        answerable = [q for q in questions if q.answerable]
        config_key = _digest(config.retrieval.model_dump())
        last = next((r for r in self.store.runs() if r["kind"] == "check" and r["status"] == "finished"), None)
        known: dict[str, Any] = {}
        if last is not None:
            known = {k: v for k, v in self.store.results(last["id"], "current").items() if v[0] is not None}
        reusable = known if last is not None and last["key"] == config_key else {}
        run = self._new_run(job, "check", config_key, trigger, questions)

        moved = changed | set(changes.removed)
        hits: dict[str, list[Passage]] = {}
        asked_again: set[str] = set()
        for number, q in enumerate(questions):
            job.step("Searching for each question", number, len(questions))
            if q.id in reusable and not await self._affected(searcher, q, reusable[q.id][0]["hits"], moved, changed, config):
                hits[q.id] = self._passages(reusable[q.id][0]["hits"])
            else:
                asked_again.add(q.id)
                hits[q.id] = await self._search_for(searcher, q)
        pooled = await pool(job, self.store, answerable, [hits], decider, self._located)

        outcomes: dict[str, str] = {}
        if answers and model is not None:
            for number, q in enumerate(questions):
                job.step("Answering each question", number, len(questions))
                earlier = reusable.get(q.id, (None, None))[1]
                outcomes[q.id] = earlier if earlier and q.id not in asked_again else await self._outcome(job, model, q, hits[q.id])

        worked, broke = [], []
        with self.store.writing():
            for q in questions:
                now = q.answerable and found(q, hits[q.id])
                self.store.save_result(run["id"], "current", q.id, answer=outcomes.get(q.id), hits={
                    "hits": _positions(hits[q.id]), "found": now, "score": score(q, hits[q.id]) if q.answerable else 0.0})
                if q.answerable and q.id in known and bool(known[q.id][0]["found"]) != now:
                    (worked if now else broke).append(q.id)
            run.update(
                status="finished", seconds=round(time.time() - job.started_at, 1), model_calls=job.model_calls,
                compared_with=last["id"] if last else None, now_found=worked, now_missed=broke,
                asked_again=len(asked_again), undecided=pooled.undecided,
                documents={"added": len(changes.added), "replaced": len(changes.replaced), "removed": len(changes.removed),
                           "questions_deleted": changes.deleted, "questions_set_aside": changes.set_aside,
                           "questions_kept": changes.kept,
                           "questions_written": sum(q.id not in before_writing for q in questions)},
                results=self._tally(questions, hits, outcomes),
            )
            run["reason"] = self._check_sentence(run, last is not None)
            self.store.save_run(run)
            self.store.set("changes", {})
        return run["reason"]

    async def _recheck_refusals(self, job: Job, searcher: Searcher, decider: Decider | None, changed: list[str]) -> None:
        """New text may answer a question that had no answer. Look only where the text is new."""
        for q in self.store.questions(status=None):
            if q.answerable or q.status not in ("active", "needs_checking"):
                continue
            visible = [d for d in changed if not (q.held_out and d == q.origin_document_id)]
            if q.status == "active" and not visible:
                continue
            job.step("Checking the questions that should be refused")
            within = visible if q.status == "active" else self._visible_to(q)
            answered = await self._answered_elsewhere(job, searcher, q, decider, within)
            if answered is None:
                q.status, q.reason = "needs_checking", "New text may answer it. It sits out until a model can check."
            elif answered:
                q.status, q.reason = "retired", "Your documents now answer it."
            else:
                q.status, q.reason = "active", ""
            self.store.mark(q.id, q.status, q.reason)

    async def _affected(
        self, searcher: Searcher, q: Question, last_hits: Sequence[Sequence[Any]], moved: set[str], changed: set[str],
        config: AppConfig,
    ) -> bool:
        """Whether changed documents can have changed this question's results.

        New text matters only if it reaches the group of passages the reranker
        chooses from. That group is quick to fetch, so the slow step is skipped
        for every question the change does not touch.
        """
        if {h[0] for h in last_hits} & moved or q.documents & moved:
            return True
        if not changed:
            return False
        group = await self._search_for(searcher, q, max(DEPTH, config.retrieval.rerank_pool), use_reranking=False)
        return any(hit.document_id in changed for hit in group)

    async def _outcome(self, job: Job, model: LocalModel, q: Question, hits: Sequence[Passage]) -> str:
        """right, wrong or refused, from one short answer over the passages the search put first."""
        shown = list(hits[:FOUND_WITHIN])
        given = (await answers_from(job, model, shown, [q.text]))[0] if shown else ""
        if not given:
            return "refused"
        if not q.answerable:
            return "wrong"
        agrees = same_answer(q.answer, given)
        if agrees is None:
            reply = await model.ask(
                job, "You compare two short answers to the same question.", [],
                f"Question: {q.text}\nAnswer A: {q.answer}\nAnswer B: {given}\nDo A and B say the same thing?",
                {"type": "object", "properties": {"same": {"type": "boolean"}}, "required": ["same"]}, max_tokens=20)
            agrees = bool(reply and reply.get("same") is True)
        return "right" if agrees else "wrong"

    @staticmethod
    def _tally(questions: Sequence[Question], hits: dict[str, list[Passage]], outcomes: dict[str, str]) -> dict[str, Any]:
        def group(label: str, chosen: Sequence[Question]) -> dict[str, Any]:
            answerable = [q for q in chosen if q.answerable]
            refusals = [q for q in chosen if not q.answerable]
            row: dict[str, Any] = {
                "label": label, "answerable": len(answerable), "found": sum(found(q, hits[q.id]) for q in answerable),
                "score": statistics.fmean([score(q, hits[q.id]) for q in answerable]) if answerable else None,
                "unanswerable": len(refusals),
            }
            if outcomes:
                row.update(
                    right=sum(outcomes[q.id] == "right" for q in answerable),
                    wrong=sum(outcomes[q.id] == "wrong" for q in answerable),
                    refused=sum(outcomes[q.id] == "refused" for q in answerable),
                    correctly_refused=sum(outcomes[q.id] == "refused" for q in refusals),
                )
            return row

        def groups(names: Iterable[tuple[str, Callable[[Question], bool]]]) -> list[dict[str, Any]]:
            rows = [(name, [q for q in questions if test(q)]) for name, test in names]
            return [group(name, chosen) for name, chosen in rows if chosen]

        return {
            "all": group("all", questions),
            "by_style": groups((s, lambda q, s=s: q.style == s) for s in dict.fromkeys(q.style for q in questions)),
            "by_source": groups((s, lambda q, s=s: q.source == s) for s in ("machine", "approved", "user")),
            "by_overlap": groups([
                ("few shared words", lambda q: q.answerable and q.overlap < 0.4),
                ("some shared words", lambda q: q.answerable and 0.4 <= q.overlap < 0.75),
                ("mostly the document's words", lambda q: q.answerable and q.overlap >= 0.75),
            ]),
        }

    @staticmethod
    def _check_sentence(run: dict[str, Any], compared: bool) -> str:
        total = run["results"]["all"]
        base = f"Search finds what it needs for {total['found']} of {total['answerable']} questions"
        if "right" in total:
            base += (f", the model gets {total['right']} right, and it refuses {total['correctly_refused']} of "
                     f"{total['unanswerable']} it should refuse")
        if not compared:
            return f"{base}."
        lost, gained = len(run["now_missed"]), len(run["now_found"])
        if not lost and not gained:
            return f"{base}. Nothing that worked before has stopped working."
        return f"{base}. Since the last check {lost} stopped working and {gained} started working."

    # --- tuning ---

    def _state_key(self, config: AppConfig) -> str:
        """The settings, documents and screening a result is valid for."""
        store = self._container.document_store
        return _digest(config.model_dump(mode="json"), store.get_revision(), store.get_screening_revision())

    async def _tune(self, job: Job) -> str:
        config = self._container.config_store.read()
        job.step("Reading your documents")
        sources = self.sources()
        self._follow(sources)
        if len(self.store.get("sealed_uses", [])) >= SEALED_USES:
            self.store.retire_sealed()  # The last comparison stopped before it could do this.
        questions = [q for q in self.questions() if q.documents <= set(sources)]
        sealed = [q for q in questions if q.split == "sealed"]
        sealed_documents = {d for q in sealed for d in q.written_from}
        # Strict even after a sealed set has retired: no document with sealed questions helps to choose.
        practice = [q for q in questions if q.split == "practice" and q.answerable and not q.written_from & sealed_documents]
        if len(practice) < MIN_PRACTICE:
            raise ExamError(f"Tuning needs at least {MIN_PRACTICE} practice questions and there are {len(practice)}. "
                            "Build a larger exam first.")
        model, why_not = self._model(config)
        weak = any(q.writer == "patterns" for q in questions)
        state = self._state_key(config)
        key = _digest(state, sorted((q.id, q.text, q.answer) for q in questions), model is not None)
        run = self._open_tuning(job, key, questions)
        run.update(state=state, user_comparison=None, refusals=None)

        decider = model_decider(model) if model else None
        bench = Bench(self._container, config)
        dense = bool(self._container.retrieval_engine.model_status()["dense_enabled"])
        setups = candidates(config, dense=dense)
        # Setups that share an index run together, so each index is built once.
        ordered = sorted(setups, key=lambda s: _digest(Bench.index_key(with_setup(config, s))) if s.id != "current" else "")
        tried: dict[str, dict[str, list[Passage]]] = {}
        for number, setup in enumerate(ordered, 1):
            tried[setup.id] = await self._hits(
                job, run["id"], setup, bench, practice, f"Trying setup {number} of {len(ordered)}: {setup.label}")
        pooled = await pool(job, self.store, practice, list(tried.values()), decider, self._located)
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
        run["undecided"] = pooled.undecided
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
        if weak or small:
            why = "The questions came from sentence patterns, which favour keyword search." if weak else small
            return self._finish_tuning(
                job, run, Verdict.NOT_PROVEN,
                f"{challenger.label} looks better on practice questions, but this is a suggestion, not proof. {why}"
                if on_practice.gain > 0 else
                f"{challenger.label} is faster and about as good on practice questions, but that is not proof. {why}",
                on_practice, "practice", practice, scores, challenger)
        return await self._open_sealed(job, run, bench, setups[0], challenger, cheaper, sealed, model, decider)

    def _open_tuning(self, job: Job, key: str, questions: Sequence[Question]) -> dict[str, Any]:
        """Continue a stopped comparison of exactly the same things, or start a new one."""
        last = next((r for r in self.store.runs() if r["kind"] == "tune"), None)
        if last is not None and last["key"] == key:
            if last["status"] == "finished":
                raise ExamError("Nothing has changed since the last comparison, so its result still stands. "
                                "Asking the sealed questions again would only use them up.")
            last["status"] = "running"
            self.store.save_run(last)
            job.run_id = last["id"]
            return last
        return self._new_run(job, "tune", key, "you", questions)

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
        cheaper: bool, sealed: Sequence[Question], model: LocalModel | None, decider: Decider | None,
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
        pooled = await pool(job, self.store, answerable, list(hits.values()), decider, self._located)
        run["undecided"] += pooled.undecided
        scores = {s.id: [score(q, hits[s.id][q.id]) for q in answerable] for s in pair}
        result = compare(scores["current"], scores[challenger.id], clusters(answerable), alpha=ALPHA / SEALED_USES)
        own = [i for i, q in enumerate(answerable) if q.source == "user"]
        user = compare([scores["current"][i] for i in own], [scores[challenger.id][i] for i in own],
                       clusters([answerable[i] for i in own])) if own else None
        run["user_comparison"] = _figures(user) if user else None
        verdict, reason = decide(result, cheaper=cheaper, user=user, false_answers=FalseAnswers(1, 0, 0))
        if verdict in (Verdict.BETTER, Verdict.CHEAPER):
            # Only a setup that has otherwise passed is worth the slow refusal check.
            refusals = await self._false_answers(job, bench, pair, [q for q in sealed if not q.answerable], model)
            run["refusals"] = {**asdict(refusals), "allowed_rise": MAX_FALSE_ANSWER_RISE} if refusals else None
            verdict, reason = decide(result, cheaper=cheaper, user=user, false_answers=refusals)
        return self._finish_tuning(job, run, verdict, f"{challenger.label}: {reason}", result, "sealed", answerable,
                                   scores, challenger)

    async def _false_answers(
        self, job: Job, bench: Bench, pair: tuple[Setup, Setup], questions: Sequence[Question], model: LocalModel | None
    ) -> FalseAnswers | None:
        if model is None or not questions:
            return None
        found_by = []
        for setup in pair:
            searcher = bench.searcher(setup, job)
            found_by.append([await self._search_for(searcher, q, FOUND_WITHIN) for q in questions])
        answered = [0, 0]
        for number, (q, now, then) in enumerate(zip(questions, *found_by, strict=True)):
            job.step("Checking questions that should be refused", number, len(questions))
            first = await self._outcome(job, model, q, now) == "wrong"
            second = first if _positions(now) == _positions(then) else await self._outcome(job, model, q, then) == "wrong"
            answered[0] += first
            answered[1] += second
        return FalseAnswers(len(questions), *answered)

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
            if len(self.store.get("sealed_uses", [])) >= SEALED_USES:
                self.store.retire_sealed()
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


def _figures(result: Comparison) -> dict[str, Any]:
    """The comparison as stored. With no question changed, or one document, nothing says how small a gain would show."""
    known = (result.wins or result.losses) and math.isfinite(result.detectable)
    return {**asdict(result), "detectable": result.detectable if known else None}


def _basis(questions: Sequence[Question]) -> dict[str, int]:
    return {source: sum(q.source == source for q in questions) for source in ("machine", "approved", "user")}


__all__ = ["Exam", "ExamError"]

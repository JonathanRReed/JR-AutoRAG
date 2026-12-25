"""Choosing a setup: what counts as proof, and what the sealed questions may not do."""

from __future__ import annotations

import random
from collections.abc import Callable

import pytest
from exam_world import fill, finish, wait

from app.core.autotune import exam as exam_module
from app.core.autotune import setups
from app.core.autotune.job import ExamError
from app.core.autotune.model import Passage
from app.core.autotune.stats import FalseAnswers, Verdict, compare, decide
from app.core.autotune.store import Gold, Question
from app.core.providers import ProviderError
from app.schemas.config import AppConfig

NAMES = ["current", "no_rerank", "keyword_lean", "meaning_lean", "other_fusion", "smaller_chunks", "larger_chunks", "deeper"]


@pytest.fixture()
def scripted(container, model, monkeypatch):
    """An exam whose searches are scripted: ``place(setup, question)`` is the rank of the right passage, 0 for a miss."""
    ids = fill(container, 60, facts=1)
    store = container.exam.store
    container.exam._follow()
    for i, document_id in enumerate(ids):
        text = container.document_store.get(document_id).text
        quote = text[: text.index(".") + 1]
        name, person = quote.split()[1], quote.split()[-1].rstrip(".")
        side = "practice" if i % 5 < 2 else "sealed"
        store.save([
            Question(id=f"q{i}-{n}", text=f"Which engineer completed the {name} version {n}?", style="natural", answer=person,
                     fact_id=f"f{i}-{n}", split=side, origin_document_id=document_id, writer="fake",
                     gold=[Gold(0, document_id, quote)])
            for n in range(3)
        ] + [
            Question(id=f"r{i}", text=f"What did the {name} cost to paint?", style="unanswerable", answer="",
                     fact_id=f"r{i}", split=side, answerable=False, origin_document_id=document_id, writer="fake")
        ])
    searched: list[tuple[str, str]] = []
    script: dict[str, Callable[[str, Question], int]] = {"place": lambda setup, q: 1}
    by_text = {q.text: q for q in store.questions()}

    class Scripted:
        def __init__(self, setup: setups.Setup) -> None:
            self.id = setup.id

        async def search(self, question, depth=10, document_ids=None, **routing):
            q = by_text.get(question)  # None for one that a build wrote during the test.
            if q and routing.get("use_reranking") is not False:
                searched.append((self.id, q.id))
            miss = [Passage("elsewhere", "", 0, 4, "Nil.") for _ in range(depth)]
            rank = script["place"](self.id, q) if q and q.answerable else 0
            if 0 < rank <= depth:
                g = q.gold[0]
                miss[rank - 1] = Passage(g.document_id, "", 0, len(g.quote), g.quote)
            return miss[:depth]

    monkeypatch.setattr(setups.Bench, "searcher", lambda self, setup, job: Scripted(setup))
    monkeypatch.setattr(exam_module, "candidates",
                        lambda config, dense: [setups.Setup(n, n, {} if n == "current" else {"use_reranking": False}) for n in NAMES])

    async def equal_times(*args):
        return 10.0, 10.0

    monkeypatch.setattr(exam_module, "milliseconds", equal_times)
    container.scripted_searches = searched
    return container, script


def new_settings(container, value: int) -> None:
    """A changed setting makes this a new comparison instead of a repeat of the last one."""
    raw = container.config_store.read().model_dump(mode="json")
    raw["retrieval"]["top_n"] = 5 + value
    container.config_store.write(AppConfig.model_validate(raw))


def tune(container) -> dict:
    return container.exam.store.run(finish(container.exam.tune()).run_id)


def test_useless_setups_are_accepted_no_more_often_than_promised(scripted):
    """Seven setups that are pure luck, three looks at the sealed questions, many exams. The promise is 5% per exam."""
    container, script = scripted
    store = container.exam.store
    original = {q.id: q.split for q in store.questions()}
    exams = 40
    accepted = looks = 0
    for exam in range(exams):
        for look in range(3):
            luck = random.Random(f"{exam}-{look}")
            places: dict[tuple[str, str], int] = {}
            script["place"] = lambda setup, q, luck=luck, places=places: places.setdefault(
                (setup, q.id), luck.choice((1, 1, 2, 3, 0)))
            new_settings(container, (exam * 3 + look) % 90)
            run = tune(container)
            looks += run["compared_on"] == "sealed"
            if run["verdict"] in ("better", "cheaper_and_not_worse"):
                accepted += 1
                break
        with store.writing() as conn:  # The next exam starts fresh.
            store.set("sealed_uses", [])
            conn.execute("DELETE FROM runs")
            conn.execute("DELETE FROM results")
            conn.executemany("UPDATE questions SET split = ? WHERE id = ?", [(s, i) for i, s in original.items()])
    assert looks > exams, "the sealed questions were hardly ever opened, so this proved nothing"
    # At a true rate of 5%, 40 exams give six or more false accepts less than 2% of the time.
    assert accepted <= 5


def test_the_old_two_plus_two_rule_would_have_failed_that_promise():
    from app.core.experiments import improves

    luck = random.Random(1)

    def ranks():
        return [luck.choice((1, 1, 2, 3, None)) for _ in range(2)]

    def lucky_exam():
        now = ranks(), ranks()
        return any(improves(now[0], ranks()) and improves(now[1], ranks()) for _ in range(7))

    assert sum(lucky_exam() for _ in range(200)) / 200 > 0.05


def test_a_really_better_setup_is_proven_applied_and_undone_exactly(scripted):
    container, script = scripted
    script["place"] = lambda setup, q: 1 if setup == "no_rerank" or int(q.id[-1]) % 2 else 3
    before = container.config_store.read()
    run = tune(container)
    assert (run["verdict"], run["challenger"], run["compared_on"]) == ("better", "no_rerank", "sealed")
    assert run["comparison"]["low"] > 0 and run["refusals"]["questions"] == 36
    assert container.config_store.read() == before, "a comparison must not change any setting"

    container.exam.apply(run["id"])
    after = container.config_store.read()
    assert after.retrieval.use_reranking is False
    assert after.model_copy(update={"retrieval": before.retrieval}) == before
    with pytest.raises(ExamError):
        container.exam.apply(run["id"])
    container.exam.undo(run["id"])
    assert container.config_store.read() == before


def test_a_result_is_refused_once_the_documents_have_changed(scripted):
    container, script = scripted
    script["place"] = lambda setup, q: 1 if setup == "no_rerank" else 3
    run = tune(container)
    fill(container, 1)
    before = container.config_store.read()
    with pytest.raises(ExamError, match="changed since"):
        container.exam.apply(run["id"])
    assert container.config_store.read() == before


def test_undo_leaves_a_later_choice_of_the_users_alone(scripted):
    container, script = scripted
    script["place"] = lambda setup, q: 1 if setup == "no_rerank" else 3
    run = tune(container)
    container.exam.apply(run["id"])
    raw = container.config_store.read().model_dump(mode="json")
    raw["retrieval"]["use_reranking"] = True
    container.config_store.write(AppConfig.model_validate(raw))
    with pytest.raises(ExamError, match="nothing safe to undo"):
        container.exam.undo(run["id"])


def test_sealed_questions_never_influence_the_choice(scripted):
    """One setup is best on practice, another on every sealed question. The practice one is the one put to the proof."""
    container, script = scripted
    script["place"] = lambda setup, q: 1 if setup == ("deeper" if q.split == "practice" else "larger_chunks") else 2
    run = tune(container)
    assert run["challenger"] == "deeper" and run["verdict"] == "not_proven"
    splits = {q.id: q.split for q in container.exam.store.questions()}
    opened = {setup for setup, q in container.scripted_searches if splits[q] == "sealed"}
    assert opened == {"current", "deeper"}, "only the chosen setup may see a sealed question"


def test_practice_leaves_out_documents_that_also_hold_sealed_questions(scripted):
    container, script = scripted
    store = container.exam.store
    q = next(q for q in store.questions() if q.split == "practice" and q.answerable)
    store.save([Question(text="Which sealed question shares this document?", style="natural", answer=q.answer, fact_id="x",
                         split="sealed", gold=q.gold, origin_document_id=q.origin_document_id, writer="fake", id="shared")])
    script["place"] = lambda setup, q: 1
    container.exam.store.set("sealed_uses", [])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(exam_module, "too_small", lambda *a, **k: "stop here")
        by_document = {q.id: q.origin_document_id for q in store.questions()}
        # The new question is not in the script, so asking it would fail loudly.
        tune(container)
    assert q.origin_document_id not in {by_document[i] for _, i in container.scripted_searches}


def test_a_stopped_run_keeps_its_choice_and_its_use(scripted, monkeypatch):
    container, script = scripted
    script["place"] = lambda setup, q: 1 if setup == "deeper" else 2
    exam = container.exam
    real = exam._false_answers

    async def pulled_plug(job, *args):
        job.cancel()
        job.check()

    monkeypatch.setattr(exam, "_false_answers", pulled_plug)
    job = exam.tune()
    wait(job)
    assert job.status == "cancelled" and len(exam.store.get("sealed_uses")) == 1
    monkeypatch.setattr(exam, "_false_answers", real)
    script["place"] = lambda setup, q: pytest.fail("finished searches must be read back, not repeated") if q.answerable else 0
    run = tune(container)
    assert run["id"] == job.run_id and run["challenger"] == "deeper" and run["verdict"] == "better"
    assert len(exam.store.get("sealed_uses")) == 1


def test_the_same_comparison_cannot_be_repeated_for_another_look(scripted):
    container, script = scripted
    script["place"] = lambda setup, q: 1 if setup == "deeper" else 2
    tune(container)
    job = container.exam.tune()
    wait(job)
    assert job.status == "failed" and "Nothing has changed" in job.message
    assert len(container.exam.store.get("sealed_uses")) == 1


def test_three_uses_retire_the_sealed_questions_into_practice(scripted):
    container, script = scripted
    for look in range(3):
        best = NAMES[1 + look]
        script["place"] = lambda setup, q, best=best: 1 if setup == best and q.split == "practice" else 2
        new_settings(container, look)
        assert tune(container)["compared_on"] == "sealed"
    questions = container.exam.store.questions()
    assert {q.split for q in questions} == {"practice"}
    new_settings(container, 9)
    script["place"] = lambda setup, q: 1 if setup == "deeper" else 2
    run = tune(container)
    assert run["compared_on"] == "practice" and run["verdict"] == "not_proven"


def test_better_search_that_answers_what_it_should_refuse_is_not_accepted(scripted, model, monkeypatch):
    container, script = scripted
    script["place"] = lambda setup, q: 1 if setup == "deeper" else 3

    async def rise(*args):
        return FalseAnswers(40, 2, 5)

    monkeypatch.setattr(container.exam, "_false_answers", rise)
    run = tune(container)
    assert run["verdict"] == "not_proven" and "should refuse" in run["reason"]


def test_a_failed_model_call_leaves_the_question_out_for_both_setups(scripted, model, monkeypatch):
    container, script = scripted
    script["place"] = lambda setup, q: 1 if setup == "deeper" else 3
    names = [q.text.split()[3] for q in container.exam.store.questions() if not q.answerable and q.split == "sealed"]
    real = model.chat
    silent = names[:2]

    async def sometimes(messages, **options):
        asked = messages[-1]["content"]
        if any(f"the {name} cost" in asked for name in silent):
            if silent[0] in asked:
                raise ProviderError("busy")
            return "I cannot say."
        return await real(messages, **options)

    monkeypatch.setattr(model, "chat", sometimes)
    run = tune(container)
    assert run["verdict"] == "better" and run["undecided"] == 2
    assert run["refusals"]["questions"] == len(names) - 2, "a failed call is not a correct refusal"

    new_settings(container, 1)
    silent[:] = names
    run = tune(container)
    assert run["verdict"] == "not_proven" and run["no_decision"] and "gave no usable reply on 36 of 144" in run["reason"]
    used = len(container.exam.store.get("sealed_uses"))
    silent.clear()
    again = tune(container)
    assert (again["id"], again["verdict"], again["undecided"]) == (run["id"], "better", 0)
    assert len(container.exam.store.get("sealed_uses")) == used, "the same comparison pays once"


def test_questions_with_an_unjudged_passage_count_for_neither_setup(scripted, monkeypatch):
    container, script = scripted
    script["place"] = lambda setup, q: 1 if setup == "deeper" else 3
    real = exam_module.pool

    async def some_undecided(job, store, questions, *args):
        await real(job, store, questions, *args)
        return {q.fact_id for q in questions[: some_undecided.many]}

    monkeypatch.setattr(exam_module, "pool", some_undecided)
    some_undecided.many = 7
    run = tune(container)
    assert (run["verdict"], run["undecided"], run["comparison"]["questions"]) == ("better", 7, 101)
    some_undecided.many = 8  # More than 5% of the 144 sealed questions.
    new_settings(container, 1)
    run = tune(container)
    assert (run["verdict"], run["no_decision"], run["undecided"]) == ("not_proven", True, 8)


def test_without_refusals_or_with_a_loss_on_the_users_questions_nothing_is_proven():
    strong = compare([0.2] * 80, [0.9] * 80, [i // 2 for i in range(80)])
    fine = FalseAnswers(30, 1, 1)
    assert decide(strong, false_answers=fine)[0] is Verdict.BETTER
    assert decide(strong)[0] is Verdict.NOT_PROVEN
    assert decide(strong, false_answers=fine, user=compare([1.0, 0.5], [0.5, 0.5]))[0] is Verdict.NOT_PROVEN
    small = compare([0.2] * 59, [0.9] * 59, list(range(59)))
    assert decide(small, false_answers=fine)[0] is Verdict.NOT_PROVEN


@pytest.mark.parametrize("build_between", [False, True])
def test_a_third_use_that_could_not_decide_is_not_thrown_away(scripted, model, monkeypatch, build_between):
    container, script = scripted
    exam = container.exam
    exam.store.set("sealed_uses", ["one", "two"])
    script["place"] = lambda setup, q: 1 if setup == "deeper" else 3
    real = model.chat

    async def broken(messages, **options):
        raise ProviderError("busy")

    monkeypatch.setattr(model, "chat", broken)
    run = tune(container)
    assert run["no_decision"] and len(exam.store.get("sealed_uses")) == 3
    monkeypatch.setattr(model, "chat", real)
    if build_between:
        finish(exam.build(len(exam.store.questions())))
    again = tune(container)
    assert (again["id"], again["verdict"], again["compared_on"]) == (run["id"], "better", "sealed")
    assert exam.store.get("sealed_uses") == [], "now it was the last use, and they retire"


def test_a_pair_written_after_the_third_use_does_not_cost_the_sealed_questions(scripted, model, monkeypatch):
    container, script = scripted
    exam, documents = container.exam, container.exam.sources()
    exam.store.set("sealed_uses", ["one", "two"])
    script["place"] = lambda setup, q: 1 if setup == "deeper" else 3
    real = model.chat

    async def broken(messages, **options):
        raise ProviderError("busy")

    monkeypatch.setattr(model, "chat", broken)
    assert tune(container)["no_decision"]
    monkeypatch.setattr(model, "chat", real)
    ids = [q.origin_document_id for q in exam.store.questions() if q.split == "sealed" and q.answerable]
    first, second = dict.fromkeys(ids[:6])

    async def one_pair(job, model, sources, wanted):
        exam._save_new([Question(
            id="pair", text="Which of the two was completed first?", style="two_passage", answer="It", fact_id="pair", split="",
            origin_document_id=first, writer="fake",
            gold=[Gold(n, d, documents[d].text[: documents[d].text.index(".") + 1]) for n, d in enumerate((first, second))])], sources)

    monkeypatch.setattr(exam, "_write_pairs", one_pair)
    target = len(exam.store.questions())
    finish(exam.build(target))
    sealed = [q for q in exam.store.questions() if q.split == "sealed" and q.answerable]
    uses = exam.store.get("sealed_uses")
    assert uses == [] and len(sealed) >= round(target * exam_module.SEALED_PART), "or the next comparison throws them away"

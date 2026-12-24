"""Questions follow their documents, down to deleting every word that was quoted."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.autotune.store import ExamStore, Gold, Question

QUOTE = "The Varholt bridge was completed in 1931 by the engineer Brandt."


@pytest.fixture()
def store(tmp_path: Path):
    store = ExamStore(tmp_path / "exam.db")
    store.follow({"a": "h1", "b": "h1"})
    yield store
    store.close()


def gold(document_id="a", part=0, found_by="writer") -> Gold:
    return Gold(part, document_id, QUOTE, found_by)


def question(**changes) -> Question:
    values = dict(text="Who built the Varholt bridge?", style="natural", answer="Brandt", fact_id="f", split="sealed",
                  gold=[gold()], origin_document_id="a", writer="fake")
    return Question(**{**values, **changes})


def test_a_question_is_tied_to_words_and_a_document_and_to_no_position(store: ExamStore):
    columns = {row["name"] for row in store._rows("PRAGMA table_info(gold)")}
    assert columns == {"fact_id", "part", "document_id", "quote", "found_by"}


def test_a_question_that_needs_two_passages_goes_when_one_document_goes(store: ExamStore):
    store.save([question(id="q", style="two_passage", gold=[gold(), gold("b", part=1)])])
    changes = store.follow({"a": "h1"})
    assert (changes.removed, changes.deleted) == (["b"], 1) and store.questions(status=None) == []


def test_an_unanswerable_question_sits_out_when_its_document_changes(store: ExamStore):
    store.save([question(id="q", answerable=False, answer="", gold=[], text="What did it cost?")])
    store.follow({"a": "h2", "b": "h1"})
    assert store.question("q").status == "needs_checking"


def test_a_document_that_is_still_being_processed_is_left_for_later(store: ExamStore):
    store.save([question(id="q")])
    assert store.follow({"b": "h1"}, busy=["a"]).removed == [] and store.question("q")


def test_deleting_a_document_leaves_no_trace_of_its_words_on_disk(tmp_path: Path):
    store = ExamStore(tmp_path / "exam.db")
    store.follow({"a": "h1", "b": "h1"})
    store.save([question(id="q")])
    store.add_gold("f", [gold("b", found_by="rules")])
    store.plan_passages([("a", 0, 50)])
    run = {"id": "r", "kind": "check", "status": "finished", "created_at": 1.0}
    store.save_run(run)
    store.save_result("r", "current", "q", hits=[["a", 0, 50]])

    def on_disk() -> bytes:
        return b"".join(p.read_bytes() for p in tmp_path.glob("exam.db*"))

    assert b"Varholt" in on_disk()
    # The wording came from document a, so it goes even though b also holds the answer.
    assert store.forget(["a"]) == 1
    assert b"Varholt" not in on_disk() and b"Brandt" not in on_disk()
    assert store.all_passages() == [] and store.results("r", "current") == {}
    store.close()


def test_work_in_progress_cannot_bring_a_deleted_document_back(store: ExamStore):
    late = question(id="late")
    store.forget(["a"])
    assert store.save([late]) == 0
    store.add_gold("f", [gold()])
    assert store.questions(status=None) == []


def test_wordings_of_one_fact_and_both_ends_of_a_pair_stay_on_one_side(store: ExamStore):
    assert store.side(["a"]) == store.side(["a"])
    other = "practice" if store.side(["a"]) == "sealed" else "sealed"
    with store.writing() as conn:
        conn.execute("UPDATE documents SET side = ? WHERE document_id = 'b'", (other,))
    assert store.side(["a", "b"]) is None


def test_about_sixty_percent_of_documents_are_sealed(tmp_path: Path):
    store = ExamStore(tmp_path / "exam.db")
    store.follow({f"d{i}": "h" for i in range(100)})
    sides = [store.side([f"d{i}"]) for i in range(100)]
    assert sides.count("sealed") == 60
    store.close()


def test_a_run_that_was_going_when_the_app_stopped_is_marked_stopped(tmp_path: Path):
    store = ExamStore(tmp_path / "exam.db")
    store.save_run({"id": "r", "kind": "tune", "status": "running", "created_at": 1.0})
    store.close()
    store = ExamStore(tmp_path / "exam.db")
    assert store.run("r")["status"] == "stopped"
    store.close()

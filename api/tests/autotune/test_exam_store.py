"""Questions follow their documents: moved, retired, or deleted with every word that was quoted."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.autotune.store import ExamStore, Gold, Question

TEXT = "Intro line.\n\nThe Varholt bridge was completed in 1931 by the engineer Brandt. It is still in use."
QUOTE = "The Varholt bridge was completed in 1931 by the engineer Brandt."


@pytest.fixture()
def store(tmp_path: Path):
    store = ExamStore(tmp_path / "exam.db")
    store.follow({"a": ("h1", TEXT), "b": ("h1", TEXT)})
    yield store
    store.close()


def gold(document_id="a", digest="h1", part=0, found_by="writer") -> Gold:
    start = TEXT.index(QUOTE)
    return Gold(part, document_id, digest, start, start + len(QUOTE), QUOTE, found_by)


def question(**changes) -> Question:
    values = dict(text="Who built the Varholt bridge?", style="natural", answer="Brandt", fact_id="f", split="sealed",
                  gold=[gold()], origin_document_id="a", writer="fake")
    return Question(**{**values, **changes})


def test_a_moved_quote_is_found_again_and_a_changed_one_retires_every_wording(store: ExamStore):
    store.save([question(id="one"), question(id="two", style="keyword", text="Varholt bridge engineer")])
    moved = "A new first paragraph.\n\n" + TEXT
    changes = store.follow({"a": ("h2", moved), "b": ("h1", TEXT)})
    assert (changes.kept, changes.retired, changes.replaced) == (2, 0, ["a"])
    span = store.question("one").gold[0]
    assert moved[span.start : span.end] == QUOTE and span.content_sha256 == "h2"

    changes = store.follow({"a": ("h3", moved.replace("Brandt", "Dvorak")), "b": ("h1", TEXT)})
    assert changes.retired == 2 and store.questions() == []
    gone = store.question("one")
    assert (gone.status, gone.answer, gone.gold) == ("retired", "", [])


def test_a_question_survives_when_another_document_still_answers_it(store: ExamStore):
    store.save([question(id="q")])
    store.add_gold("f", [gold("b", found_by="rules")])
    store.follow({"a": ("h2", "Nothing here any more."), "b": ("h1", TEXT)})
    assert [g.document_id for g in store.question("q").gold] == ["b"]


def test_a_question_that_needs_two_passages_goes_when_one_is_gone(store: ExamStore):
    store.save([question(id="q", style="two_passage", gold=[gold(), gold("b", part=1)])])
    store.follow({"a": ("h1", TEXT), "b": ("h2", "Nothing here any more.")})
    assert store.question("q").status == "retired"


def test_an_unanswerable_question_sits_out_when_its_document_changes(store: ExamStore):
    store.save([question(id="q", answerable=False, answer="", gold=[], text="What did it cost?")])
    store.follow({"a": ("h2", TEXT + " It cost 4 million."), "b": ("h1", TEXT)})
    assert store.question("q").status == "unchecked"


def test_deleting_a_document_leaves_no_trace_of_its_words_on_disk(tmp_path: Path):
    store = ExamStore(tmp_path / "exam.db")
    store.follow({"a": ("h1", TEXT), "b": ("h1", TEXT)})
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
    store.follow({f"d{i}": ("h", "text") for i in range(100)})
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

from app.core.documents import DocumentStore
from app.core.question_drafts import draft_questions


def test_reviewable_drafts_are_grounded_and_split(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    for title in ("Orion", "Lunar", "Acme"):
        store.add(title=title, text=f"{title} requires written notice. {title} provides 20 paid days.")
    cases = draft_questions(store, lambda text: text.replace("20", "21"))
    assert len(cases) == 6
    assert len({row["document_id"] for row in cases[:3]}) == 3
    assert sum(row["validation"] for row in cases) == 2
    assert all("20" not in row["reference"] for row in cases)
    assert cases[0]["question"] == "What does Orion require?"

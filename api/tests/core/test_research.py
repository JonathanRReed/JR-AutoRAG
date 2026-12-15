import asyncio
import pytest
from app.core.documents import DocumentStore
from app.core.gatherer import EvidenceChunk
from app.core.research import follow_references, follow_up_query
from app.core.source_screening import SourceScreener


def test_followup_only_uses_previous_user_question():
    history = [{"role": "user", "content": "What is Orion's notice period?"},
               {"role": "assistant", "content": "Invented answer."}]
    assert follow_up_query("Does that apply in France?", history) == "What is Orion's notice period? Does that apply in France?"
    assert follow_up_query("Summarize Lunar.", history) == "Summarize Lunar."


def test_reference_chain_is_scoped_exact_bounded_and_cancellable(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    a = store.add("A", "Payment is governed by Policy AC-42.")
    b = store.add("B", "Policy AC-42: Pay in 30 days. See Appendix B.")
    c = store.add("C", "Appendix B: Exceptions require approval. See Annex D.")
    store.add("D", "Annex D: Forms")
    chunks = [EvidenceChunk("A1", a.title, a.text, 1, doc_id=a.id)]
    def run(scope, cancelled=False):
        return follow_references("Investigate payment exceptions", chunks, store, scope, SourceScreener(store), lambda: cancelled)
    assert [x.doc_id for x in run(None)] == [b.id, c.id]
    assert [x.doc_id for x in run([a.id, b.id])] == [b.id]
    assert not run([a.id])
    for x in run(None):
        assert x.snippet == store.get(x.doc_id).text[x.start_char:x.end_char]
    with pytest.raises(asyncio.CancelledError):
        run(None, True)
    store.add("Duplicate", "Policy AC-42: competing source")
    assert not run(None)


def test_table_lookup_preserves_exact_header_and_row(tmp_path):
    from app.core.table_evidence import table_evidence
    store = DocumentStore(tmp_path / "tables.db")
    doc = store.add("Plan", "Region | Cost | Units\n---|---|---\nEast | 50 | USD\nWest | 80 | EUR")
    chunks = [EvidenceChunk("hit", doc.title, "West | 80 | EUR", 1, doc_id=doc.id)]
    rows = table_evidence("What is the cost for West?", chunks, store, SourceScreener(store), [doc.id])
    assert [r.snippet for r in rows] == ["Region | Cost | Units", "West | 80 | EUR"]
    assert all(r.snippet == doc.text[r.start_char:r.end_char] for r in rows)
    assert not table_evidence("West cost", chunks, store, SourceScreener(store), ["elsewhere"])

"""A follow-up answer needs a citation to something new in its prompt."""

from test_answer_confidence import answer_pipeline

from app.core import orchestrator
from app.core.evidence_framing import render_evidence_block
def test_rendered_bodies_follow_prompt_order_before_datamarking():
    passages = [{"number": i, "body": body} for i, body in enumerate(["first passage", "second passage"], 1)]
    block = render_evidence_block(passages, "boundary", datamark_unverified=True)
    assert block.bodies == ("first passage", "second passage")
    assert render_evidence_block([], "boundary").bodies == ()

def test_cache_changes_with_the_follow_up_policy(tmp_path, monkeypatch):
    app = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=True)
    key = app._cache_config_hash(None)
    monkeypatch.setattr(orchestrator, "_CONTRACT_RETRY_VERSION", 0, raising=False)
    assert app._cache_config_hash(None) != key


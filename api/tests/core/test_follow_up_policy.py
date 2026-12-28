"""A follow-up answer needs a citation to something new in its prompt."""

from app.core.evidence_framing import render_evidence_block
def test_rendered_bodies_follow_prompt_order_before_datamarking():
    passages = [{"number": i, "body": body} for i, body in enumerate(["first passage", "second passage"], 1)]
    block = render_evidence_block(passages, "boundary", datamark_unverified=True)
    assert block.bodies == ("first passage", "second passage")
    assert render_evidence_block([], "boundary").bodies == ()


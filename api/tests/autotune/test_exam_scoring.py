"""Every passage a setup finds is judged alike, and a silent model is not a verdict."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest

from app.core.autotune.job import Job
from app.core.autotune.judge import model_decider
from app.core.autotune.model import LocalModel, Passage
from app.core.autotune.scoring import pool, score
from app.core.autotune.spans import find_all
from app.core.autotune.store import ExamStore, Gold, Question
from app.core.providers import ProviderError

QUOTE = "The Varholt bridge was completed in 1931 by the engineer Brandt."
# Words the rules cannot settle, so the model has to.
TEXTS = {"home": QUOTE, **{f"a{i}": f"Brandt once saw the Varholt valley, note {i}." for i in range(10)},
         "b0": "Brandt led the Varholt works to their end.", **{f"b{i}": f"Brandt left Varholt, note {i}." for i in range(1, 10)}}


class Judge:
    """Says yes to the one passage that tells who led the works. Fails when told to."""

    def __init__(self, fails: Exception | str | None = None) -> None:
        self.fails = fails

    async def chat(self, messages, **options):
        if isinstance(self.fails, Exception):
            raise self.fails
        bodies = messages[-1]["content"].split("SOURCE [")[1:]
        return self.fails or json.dumps({"supports": [
            {"passage": n, "quote": TEXTS["b0"]} for n, body in enumerate(bodies, 1) if TEXTS["b0"] in body]})


def hits(prefix: str) -> list[Passage]:
    return [Passage(f"{prefix}{i}", "", 0, len(TEXTS[f"{prefix}{i}"]), TEXTS[f"{prefix}{i}"]) for i in range(10)]


def pooled(tmp_path, order: str, judge: Judge):
    store = ExamStore(tmp_path / f"{order}.db")
    store.follow(dict.fromkeys(TEXTS, "h"))
    q = Question(id="q", text="Who completed the Varholt bridge?", style="natural", answer="Brandt", fact_id="f",
                 split="sealed", gold=[Gold(0, "home", QUOTE)], origin_document_id="home")
    store.save([q])
    undecided = asyncio.run(pool(
        Job("test", 60), store, [q], [{"q": hits(prefix)} for prefix in order], model_decider(LocalModel(judge, "judge")),
        lambda g: replace(g, spans=find_all(TEXTS[g.document_id], g.quote))))
    left = store.ruled_out("f")
    store.close()
    return undecided, {prefix: score(q, hits(prefix)) for prefix in order}, left


def test_the_order_of_the_setups_does_not_change_any_score(tmp_path):
    first, then = pooled(tmp_path, "ab", Judge()), pooled(tmp_path, "ba", Judge())
    assert first[:2] == then[:2] == (set(), {"a": 0.0, "b": 1.0})
    assert len(first[2]) == 19, "all twenty passages were judged, not the first eight"


@pytest.mark.parametrize("fails", [ProviderError("down"), "I would say the first one."])
def test_a_failed_judgment_is_no_judgment(tmp_path, fails):
    undecided, _, left = pooled(tmp_path, "ab", Judge(fails))
    assert undecided == {"f"} and left == []

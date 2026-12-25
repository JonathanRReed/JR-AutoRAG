"""What a question costs must not grow with the library."""

from __future__ import annotations

import asyncio
import re

import pytest
from exam_world import fill


class Listener:
    """Counts what a model is sent."""

    default_model = model = name = "fake"

    def __init__(self) -> None:
        self.letters = 0
        self.overviews: set[str] = set()

    async def chat(self, messages, **_):
        self.letters += sum(len(str(message.get("content", ""))) for message in messages)
        self.overviews.update(re.findall(r"Record \d+ \(Overview\)", str(messages)))
        return "The papers do not say."


@pytest.mark.parametrize("raptor", [False, True])
def test_a_question_takes_as_much_text_from_a_large_library_as_from_a_small_one(container, raptor):
    config = container.config_store.read()
    config.retrieval.raptor = raptor
    container.apply_config(config)
    orchestrator, seen = container.orchestrator, []
    for documents in (15, 90):
        fill(container, documents)
        orchestrator.sync_derived_from_retriever()
        orchestrator._provider = listener = Listener()
        orchestrator._planner.set_provider(listener)
        # Finds little. Before, that added an overview of every document in the library.
        result = asyncio.run(orchestrator.answer("Which permits did the zeppelin need?"))
        seen.append((len(result["chunks"]), listener.letters, len(listener.overviews)))
    small, large = seen
    assert 0 < large[0] <= small[0] + 5 and 0 < large[1] <= small[1] * 1.3
    assert (small[2], large[2]) == (0, 0) if not raptor else 0 < large[2] <= 15


@pytest.mark.parametrize("raptor", [False, True])
def test_a_question_about_the_whole_library_gets_a_few_overviews(container, raptor):
    config = container.config_store.read()
    config.retrieval.raptor = raptor
    container.apply_config(config)
    orchestrator, letters = container.orchestrator, []
    for documents in (1, 15, 90):
        fill(container, documents)
        orchestrator.sync_derived_from_retriever()
        orchestrator._provider = listener = Listener()
        orchestrator._planner.set_provider(listener)
        # Shares no word with any document.
        result = asyncio.run(orchestrator.answer("What is this about?"))
        assert result["answer"] == "The papers do not say."
        assert 0 < len(listener.overviews) <= 5
        letters.append(listener.letters)
    assert letters[2] <= letters[1] * 1.3

"""What a question costs must not grow with the library."""

from __future__ import annotations

import asyncio
import re

import pytest
from exam_world import fill

from app.core.answer_prompt import REFUSAL
from app.core.query_mode import KEYWORDS_ONLY_MESSAGE


class Listener:
    """Counts what a model is sent."""

    default_model = model = name = "fake"

    def __init__(self) -> None:
        self.letters = 0
        self.overviews: set[str] = set()

    async def chat(self, messages, **_):
        self.letters += sum(len(str(message.get("content", ""))) for message in messages)
        self.overviews.update(re.findall(r"Record \d+ \(Overview\)", str(messages)))
        return REFUSAL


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


def test_withheld_documents_do_not_use_up_the_places_of_the_overviews(container):
    fill(container, 15)
    orchestrator = container.orchestrator
    orchestrator.sync_derived_from_retriever()
    newest = list(orchestrator._document_trees)[-7:]
    screen = orchestrator._screen_derived
    orchestrator._screen_derived = lambda parts: [part for part in screen(parts) if part.doc_id not in newest]

    overviews = asyncio.run(orchestrator._retrieve_with_raptor("What is this about?", None, []))

    assert len({part.doc_id for part in overviews}) == 5 and not {part.doc_id for part in overviews} & set(newest)


def test_a_long_title_is_not_cut_inside_an_address(container):
    fill(container, 1)
    orchestrator = container.orchestrator
    orchestrator.sync_derived_from_retriever()
    doc_id, tree = next(iter(orchestrator._document_trees.items()))
    tree.get_node(tree.root_id).title = "x " * 96 + "alice@example.com"

    titles = [part.title for part in orchestrator._overviews(doc_id, tree)]

    assert titles[0].endswith("(Overview)") and not any("alice" in title for title in titles)


def test_a_question_about_the_whole_library_gets_a_few_overviews(container):
    config = container.config_store.read()
    config.retrieval.raptor = True
    container.apply_config(config)
    orchestrator, letters = container.orchestrator, []
    for documents in (1, 15, 90):
        fill(container, documents)
        orchestrator.sync_derived_from_retriever()
        orchestrator._provider = listener = Listener()
        orchestrator._planner.set_provider(listener)
        # Shares no word with any document.
        result = asyncio.run(orchestrator.answer("What is this about?"))
        # The model declined, and a search by words can't know that the documents say nothing.
        assert result["answer"] == KEYWORDS_ONLY_MESSAGE
        assert 0 < len(listener.overviews) <= 5
        letters.append(listener.letters)
    assert letters[2] <= letters[1] * 1.3


def test_an_answer_from_the_overviews_is_given(container):
    config = container.config_store.read()
    config.retrieval.raptor = True
    container.apply_config(config)
    fill(container, 3)
    orchestrator = container.orchestrator
    orchestrator.sync_derived_from_retriever()
    orchestrator._provider = listener = Listener()
    orchestrator._planner.set_provider(listener)

    async def answer(messages, **_):
        await Listener.chat(listener, messages)
        return "They are records about cranes [1]."

    listener.chat = answer
    result = asyncio.run(orchestrator.answer("What is this about?"))
    assert result["answer"].startswith("They are records about cranes") and result["sources"]


def test_without_overviews_the_app_says_that_search_runs_without_its_model(container):
    config = container.config_store.read()
    config.retrieval.raptor = False
    container.apply_config(config)
    fill(container, 3)
    orchestrator = container.orchestrator
    orchestrator.sync_derived_from_retriever()
    orchestrator._provider = listener = Listener()
    orchestrator._planner.set_provider(listener)
    assert asyncio.run(orchestrator.answer("What is this about?"))["answer"] == KEYWORDS_ONLY_MESSAGE
    assert listener.letters == 0

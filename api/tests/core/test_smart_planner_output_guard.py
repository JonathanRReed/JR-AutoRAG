"""The LLM planner keeps the user's question and drops echoed prompt text (issue #171)."""

import pytest

from app.core.smart_planner import (
    MAX_PLANNER_SUB_QUERIES,
    PLANNER_FORMAT,
    PLANNER_FORMAT_EXAMPLE,
    SmartPlanner,
)
from app.schemas.config import AppConfig

QUESTION = "How do I get a refund approved?"


def _block(fields: dict[str, str]) -> str:
    return "\n".join(f"{key}: {value}" for key, value in fields.items())


def _plan_queries(response: str) -> tuple[list[str], list[str], int]:
    planner = SmartPlanner(AppConfig())
    analysis = planner._parse_llm_analysis(response, QUESTION)
    plan = planner._build_plan(QUESTION, analysis)
    return [step.query for step in plan.steps], plan.expanded_terms, plan.planner_discarded


ISSUE_FORMAT_ECHO = (
    "TYPE: [factual|comparative|analytical|summary|procedural|conversational]\n"
    'SUB_QUERIES: [semicolon-separated list of 1-15 sub-queries, or "none"]\n'
    "KEY_TERMS: [comma-separated list of 3-5 key terms]\n"
    "COMPLEXITY: [low|medium|high]"
)

CASES = [
    # The four rows from issue #171.
    pytest.param(ISSUE_FORMAT_ECHO, [QUESTION], [], 2, id="issue-format-block-echoed"),
    pytest.param(_block(PLANNER_FORMAT_EXAMPLE), [QUESTION], ["comparison"], 5,
                 id="issue-worked-example-echoed"),
    pytest.param('SUB_QUERIES: "none"', [QUESTION], [], 0, id="issue-quoted-none"),
    pytest.param("SUB_QUERIES: [refund approval steps; refund manager approval]",
                 [QUESTION, "refund approval steps", "refund manager approval"], [], 0,
                 id="issue-bracketed-list"),
    pytest.param("SUB_QUERIES: none", [QUESTION], [], 0, id="bare-none"),
    pytest.param("SUB_QUERIES:", [QUESTION], [], 0, id="empty-line"),
    pytest.param("", [QUESTION], [], 0, id="empty-response"),
    pytest.param(
        "TYPE: procedural\n"
        "SUB_QUERIES: refund approval policy; who approves refunds\n"
        "KEY_TERMS: refund, approval, policy\n"
        "COMPLEXITY: low",
        [QUESTION, "refund approval policy", "who approves refunds"],
        ["refund", "approval", "policy"], 0, id="good-response",
    ),
    pytest.param(
        "SUB_QUERIES: how do i  get a REFUND approved?; refund approval policy; Refund approval  policy",
        [QUESTION, "refund approval policy"], [], 0, id="question-repeated",
    ),
    # Each item quoted inside a bracketed list: the quotes belong to the items.
    pytest.param(
        'SUB_QUERIES: ["refund approval steps"; "refund manager approval"]\n'
        'KEY_TERMS: ["refund", "approval"]',
        [QUESTION, "refund approval steps", "refund manager approval"], ["refund", "approval"], 0,
        id="bracketed-list-of-quoted-items",
    ),
    pytest.param(
        'SUB_QUERIES: "refund approval steps; refund manager approval"',
        [QUESTION, "refund approval steps", "refund manager approval"], [], 0,
        id="quoted-whole-list",
    ),
    pytest.param(
        f'SUB_QUERIES: ["{QUESTION}"; "refund window"]',
        [QUESTION, "refund window"], [], 0, id="quoted-question-repeated",
    ),
    # Template words also occur in real questions and must survive.
    pytest.param(
        "SUB_QUERIES: How does the importer parse comma-separated values?; "
        "Are semicolon-separated files supported?; How are sub-queries merged?",
        [QUESTION, "How does the importer parse comma-separated values?",
         "Are semicolon-separated files supported?", "How are sub-queries merged?"], [], 0,
        id="template-words-in-real-queries-kept",
    ),
    # A partial echo of a placeholder is still dropped.
    pytest.param(
        "SUB_QUERIES: semicolon-separated list of 1-15 sub-queries; refund window",
        [QUESTION, "refund window"], [], 1, id="partial-placeholder-echo",
    ),
    pytest.param(
        f"SUB_QUERIES: \"refund policy\"; {PLANNER_FORMAT['SUB_QUERIES']}; "
        "What is <topic A>?; [low|medium|high]; refund window\n"
        "KEY_TERMS: refund, [comma-separated list of 3-5 key terms], 'approval'",
        [QUESTION, "refund policy", "refund window"], ["refund", "approval"], 4,
        id="mixed-good-and-placeholder",
    ),
]


@pytest.mark.parametrize("response,queries,terms,discarded", CASES)
def test_llm_plan_keeps_question_and_drops_prompt_text(response, queries, terms, discarded):
    assert _plan_queries(response) == (queries, terms, discarded)


def test_sub_queries_are_capped():
    items = "; ".join(f"refund topic {i}" for i in range(MAX_PLANNER_SUB_QUERIES + 5))
    queries, _, _ = _plan_queries(f"SUB_QUERIES: {items}")
    assert queries == [QUESTION] + [f"refund topic {i}" for i in range(MAX_PLANNER_SUB_QUERIES)]


class EchoPromptProvider:
    """Fake provider that answers with the prompt's own format block."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def chat(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        start = prompt.index("Respond with:\n") + len("Respond with:\n")
        return prompt[start:prompt.index("\n\n", start)]


@pytest.mark.asyncio
async def test_prompt_is_built_from_the_filtered_constants():
    provider = EchoPromptProvider()
    planner = SmartPlanner(AppConfig(), provider)
    question = "Compare the refund rules with the exchange rules"
    plan = await planner.plan_async(question)

    prompt = provider.prompts[0]
    assert _block(PLANNER_FORMAT) in prompt
    assert _block(PLANNER_FORMAT_EXAMPLE) in prompt
    assert "format only" in prompt
    assert "Python" not in prompt
    assert [step.query for step in plan.steps] == [question]
    assert plan.expanded_terms == []
    assert plan.planner_discarded == 2


@pytest.mark.parametrize("question,asked", [
    (QUESTION, False),
    ("Why did the outage last so long?", False),
    ("What are the backup rules?", False),
    ("What is the difference between leave types?", True),
    ("Who approves leave? And how long does it take?", True),
])
@pytest.mark.asyncio
async def test_only_a_question_that_needs_several_searches_is_planned_by_the_model(question, asked):
    provider = EchoPromptProvider()
    plan = await SmartPlanner(AppConfig(), provider).plan_async(question)
    assert bool(provider.prompts) is asked
    assert plan.steps[0].query == question
    assert asked or len(plan.steps) == 1

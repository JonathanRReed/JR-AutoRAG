"""What one question costs, and what the model is shown.

The real ServiceContainer runs with its shipped defaults against a scripted model
that records every prompt. No embedding or reranking model is loaded, so search
is by keyword and exact text only and every number here is repeatable.

EXPECTED is the contract. A change to the answer path shows up as a change to
that table. To see the current numbers: RECORD=1 pytest -s <this file>
"""

from __future__ import annotations

import asyncio
import os
import re

import pytest

from app.core import providers
from app.core.hybrid_retrieval import HybridRetrievalEngine
from app.core.providers import ProviderError
from app.schemas.config import AppConfig, ProviderConfig
from app.services import ServiceContainer

DOCS = {
    "Leave Policy": """# Leave Policy

This policy explains leave at Northwind. It applies to all permanent employees and was approved by the board. Please read the whole document before asking a question.

## Annual leave

Permanent employees receive 25 days of annual leave each year. Annual leave must be requested ten working days ahead. Unused annual leave up to five days carries over until the end of March.

## Parental leave

Parental leave lasts 18 weeks at full pay. Employees qualify after 6 months of service. Requests go to the people team in writing.
""",
    "Expenses Handbook": """# Expenses Handbook

The handbook covers travel, meals and equipment. It is reviewed each spring by the finance team, who welcome comments.

## Travel

Rail travel is reimbursed at the standard fare. Hotel costs are capped at 140 pounds per night outside London and 190 pounds in London. Taxis need a manager's approval.

## Meals

The daily meal allowance is 32 pounds. Alcohol is never reimbursed. Receipts must be uploaded within 30 days.
""",
    "Incident Guide": """# Incident Guide

This guide tells engineers what to do when a service fails. It was written after the outage in May.

## Severity

A severity one incident needs a response within 15 minutes. A severity two incident needs a response within 2 hours. The on-call engineer sets the severity.

## Review

The incident lead writes a review within 5 working days. Reviews are blameless and are stored in the wiki.
""",
    "Security Standard": """# Security Standard

The standard sets the minimum controls for every system. Exceptions need written approval from the security officer.

## Passwords

Passwords must have at least 14 characters. Password managers are required for shared accounts. Passwords are never sent by email.

## Backups

Backups run nightly and are kept for 35 days. A restore test happens every quarter. Backup keys are held by two people.
""",
}
NOTES = {
    f"Note {i}": f"# Note {i}\n\nZQ{i} opening line about warehouse shelf {i}. It has several shelves.\n\n"
    f"## Part A\n\nPart A of note {i} covers paint colour {i * 7}.\n\n"
    f"## Part B\n\nPart B of note {i} covers floor wax {i * 3}.\n"
    for i in range(1, 25)
}

LEAVE = "How many days of annual leave do permanent employees receive?"
GOOD = "Permanent employees receive 25 days of annual leave each year [1]."
REFUSAL = "I cannot answer this question because the information is not available in the current knowledge base."
LIST = "Two rules apply:\n\n- Annual leave is 25 days [1].\n- Up to five days carries over [1].\n\n| a | b |\n|---|---|\n| 1 | 2 |"
COMPARE_PLAN = (
    "TYPE: comparative\nSUB_QUERIES: hotel cap in London; hotel cap outside London\n"
    "KEY_TERMS: hotel\nCOMPLEXITY: medium"
)
FAILURE = "Provider request failed; check server logs for details."


class ScriptedModel:
    """Answers by role and records every prompt."""

    default_model = "scripted"
    base_url = "http://scripted"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[dict]]] = []  # Cleared before each question.
        self.every_call: list[tuple[str, list[dict]]] = []
        self.options: list[dict] = []
        self.answer: str | Exception = GOOD
        self.planner = "TYPE: factual\nSUB_QUERIES: none\nKEY_TERMS: none\nCOMPLEXITY: medium"

    async def chat(self, messages, **options):
        messages = [dict(m) for m in messages]
        system = messages[0]["content"]
        role = next((name for mark, name in (
            ("Strategic Query Planner", "plan"),
            ("query analyzer", "gate"),
            ("retrieval quality evaluator", "judge"),
            ("citation repair", "repair"),
            ("knowledge graph extractor", "graph"),
        ) if mark in system), "answer")
        self.calls.append((role, messages))
        self.every_call.append((role, messages))
        self.options.append(options)
        if role == "plan":
            return self.planner
        if role == "gate":
            return "DECISION: SINGLE\nCONFIDENCE: 0.9\nREASONING: ok\nCLARIFICATION: none"
        if role == "judge":
            return "VERDICT: CORRECT\nCONFIDENCE: 0.9\nREASONING: ok\nRELEVANT_PARTS: none\nSUGGESTED_QUERY: none"
        if role == "graph":
            return '{"entities": [{"name": "kiosk", "type": "OTHER", "description": "a kiosk"}], "relationships": []}'
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    async def chat_stream(self, messages, **options):
        for piece in re.split(r"(?<= )", await self.chat(messages, **options)):
            yield piece

    async def complete(self, prompt, **options):
        return await self.chat([{"role": "user", "content": prompt}], **options)

    def get_token_stats(self, text):
        return {}


class App:
    def __init__(self, tmp_path, monkeypatch, docs) -> None:
        self.model = ScriptedModel()
        monkeypatch.setattr(providers.ProviderFactory, "build", lambda factory, cfg: self.model)
        # Background builds ask for this one, which would otherwise look for a real local model.
        monkeypatch.setattr(providers.ProviderFactory, "get_default_provider", lambda factory: self.model)
        monkeypatch.setattr(HybridRetrievalEngine, "_init_models", lambda engine: None)
        config = AppConfig(provider=ProviderConfig(
            name="ollama", base_url="http://127.0.0.1:9", generator_model="scripted", planner_model="scripted",
        ))
        (tmp_path / "config.json").write_text(config.model_dump_json())
        self.container = ServiceContainer(tmp_path)
        for title, text in docs.items():
            self.container.ingest.ingest_text(title, text, sync=True)
        self.searches: list[str] = []
        engine, query = self.container.retrieval_engine, self.container.retrieval_engine.query

        async def counted(text, *args, **kwargs):
            self.searches.append(text)
            return await query(text, *args, **kwargs)

        monkeypatch.setattr(engine, "query", counted)

    def ask(self, question, **kwargs) -> dict:
        self.model.calls.clear()
        self.model.options.clear()
        self.searches.clear()
        return asyncio.run(self.container.orchestrator.answer(question, **kwargs))

    def prompt(self) -> str:
        """Everything the model was shown when it first wrote the answer."""
        call = next((messages for role, messages in self.model.calls if role == "answer"), [])
        return "\n".join(m["content"] for m in call)

    def measured(self) -> dict:
        text = self.prompt()
        return {
            "calls": " ".join(role for role, _ in self.model.calls),
            "searches": len(self.searches),
            "passages": len(re.findall(r"^<<<EVIDENCE-\w+ SOURCE \[", text, re.M)),
            "chars": len(text),
        }


@pytest.fixture
def start(tmp_path, monkeypatch):
    return lambda docs=DOCS: App(tmp_path, monkeypatch, docs)


# kind: (question, what the model writes, what the planner writes if it is asked)
KINDS = {
    "plain fact": (LEAVE, GOOD, None),
    "short right answer": ("How long is parental leave?", "18 weeks [1].", None),
    "right paraphrase": (
        "How long can new parents stay home?",
        "New mothers and fathers may stay home for eighteen weeks without losing any salary [1].", None,
    ),
    "how-to": ("How do I request annual leave?", "Annual leave must be requested ten working days ahead [1].", None),
    "list": ("List the annual leave rules for employees", LIST, None),
    "comparison": (
        "Compare the hotel cost cap in London with the cap outside London",
        "Hotel costs are capped at 140 pounds per night outside London and 190 pounds in London [1].", COMPARE_PLAN,
    ),
    "not in the documents": ("What is the name of the chief executive's dog?", REFUSAL, None),
    "bracketed year": (
        "How long are nightly backups kept for?",
        "Backups are kept for 35 days [1]. The [2024] standard says a restore test happens every quarter [1].", None,
    ),
    "greeting": ("hello", "Hello! How can I help?", None),
}

EXPECTED: dict[str, dict] = {
    "plain fact": {"calls": "plan gate judge answer", "searches": 2, "passages": 23, "chars": 11101},
    "short right answer": {"calls": "plan gate judge answer answer answer", "searches": 4, "passages": 18, "chars": 9222},
    "right paraphrase": {"calls": "plan gate answer", "searches": 4, "passages": 8, "chars": 5221},
    "how-to": {"calls": "plan gate judge answer", "searches": 1, "passages": 18, "chars": 9225},
    "list": {"calls": "plan gate judge answer answer answer answer", "searches": 6, "passages": 20, "chars": 9869},
    "comparison": {"calls": "plan gate judge judge judge answer", "searches": 5, "passages": 22, "chars": 9941},
    "not in the documents": {"calls": "plan gate judge answer answer answer answer answer answer answer answer", "searches": 7, "passages": 18, "chars": 9122},
    "bracketed year": {"calls": "plan gate judge answer answer answer repair repair", "searches": 4, "passages": 14, "chars": 7363},
    "greeting": {"calls": "plan gate answer", "searches": 2, "passages": 8, "chars": 5191},
    "follow-up": {"calls": "plan gate judge answer answer answer", "searches": 3, "passages": 18, "chars": 9142, "history in prompt": False, "history in search": False},
    "28 documents": {"calls": "plan gate judge answer", "searches": 2, "passages": 71, "chars": 25500, "unrelated in prompt": 24},
    "after a provider failure": {"calls": "plan gate judge answer", "searches": 2, "passages": 23, "chars": 11101, "first confidence": 0.0, "second answer": "Permanent employees receive 25 days of annual leave each year [1]."},
    "same question again": {"calls": "", "searches": 0, "passages": 0, "chars": 0},
}


def check(kind: str, measured: dict) -> None:
    if os.environ.get("RECORD"):
        print(f'\n    "{kind}": {measured},')
    else:
        assert measured == EXPECTED[kind]


@pytest.mark.parametrize("kind", KINDS)
def test_cost_and_prompt(start, kind):
    app = start()
    question, app.model.answer, plan = KINDS[kind]
    app.model.planner = plan or app.model.planner
    app.ask(question)
    check(kind, app.measured())


def test_follow_up(start):
    app = start()
    app.model.answer = "Parental leave lasts 18 weeks at full pay [1]."
    question = "How long does parental leave last?"
    first = app.ask(question)
    app.model.answer = "Requests go to the people team in writing [1]."
    app.ask("And who do they ask for it?", history=[
        {"role": "user", "content": question},
        {"role": "assistant", "content": first["answer"], "screening_proof": first["screening_proof"]},
    ])
    check("follow-up", {
        **app.measured(),
        "history in prompt": first["answer"] in app.prompt(),
        "history in search": "parental leave" in app.searches[0],
    })


def test_many_unrelated_documents(start):
    app = start({**DOCS, **NOTES})
    app.ask(LEAVE)
    check("28 documents", {**app.measured(), "unrelated in prompt": len(set(re.findall(r"ZQ\d+", app.prompt())))})


def test_provider_failure_then_the_same_question(start):
    app = start()
    app.model.answer = ProviderError("down")
    failed = app.ask(LEAVE)
    app.model.answer = GOOD
    again = app.ask(LEAVE)
    check("after a provider failure", {
        **app.measured(),
        "first confidence": failed["confidence"]["overall"],
        "second answer": again["answer"],
    })


def test_the_same_question_again_is_free(start):
    app = start()
    app.ask(LEAVE)
    app.ask(LEAVE)
    check("same question again", app.measured())

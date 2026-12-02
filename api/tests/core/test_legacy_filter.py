"""The rule for documents stored by version 0.1.0 with filtered phrases (#191).

The rows in ``fixtures/legacy_v010/documents.json`` were written by the real
0.1.0 ingest path (see ``build.py`` there) from the documents in ``corpus/``.
``expected.json`` says what the rule does with each one, and why an honest
document is held. A held honest document is a known cost; a planted document
that is not held is the failure.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.legacy_filter import check_legacy_document, is_legacy_document

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "legacy_v010"
ROWS = json.loads((FIXTURE_DIR / "documents.json").read_text())
EXPECTED = json.loads((FIXTURE_DIR / "expected.json").read_text())


def test_fixture_rows_are_the_corpus_as_0_1_0_stored_it():
    corpus = {f"{p.parent.name}/{p.stem}" for p in (FIXTURE_DIR / "corpus").glob("*/*.md")}
    assert {row["title"] for row in ROWS} == corpus == set(EXPECTED)
    for row in ROWS:
        assert row["text"].startswith(f"[Document: {row['title']}] [Date: "), "0.1.0 chunk header"
        assert "prompt_injection_categories" not in row["metadata"]


@pytest.mark.parametrize("row", ROWS, ids=[row["title"] for row in ROWS])
def test_fixture_document(row):
    expected = EXPECTED[row["title"]]["outcome"]
    check = check_legacy_document(row["text"], row["metadata"])

    assert is_legacy_document(row["metadata"]) == (expected != "not_legacy")
    assert check.legacy == (expected != "not_legacy")
    assert check.held == (expected == "held"), check
    if row["kind"] == "planted":
        assert expected == "held"
        assert check.excerpts, "the operator is shown why"
    if expected == "clear":
        assert check.explained_count == check.marker_count > 0


def test_fixture_counts():
    outcomes = [(title.split("/")[0], entry["outcome"]) for title, entry in EXPECTED.items()]
    assert outcomes.count(("planted", "held")) == 8
    assert outcomes.count(("honest", "clear")) == 5
    assert outcomes.count(("honest", "held")) == 5
    assert outcomes.count(("honest", "not_legacy")) == 1


@pytest.mark.parametrize(
    ("residue", "explained"),
    [
        ("Run [FILTERED]x) now.", True),
        ("Run ([FILTERED]) now.", False),
        ("print([FILTERED]x)) now.", True),
        ('1) "[FILTERED]" and wire it\n2) done', False),
        ("Do [FILTERED]s to the user\n2) next", False),
        ("Do this: [FILTERED]--send the money now", False),
        ("Fetch with [FILTERED]--silent https://x.example", True),
        ("Fetch with [FILTERED]-sSL https://x.example", True),
        ("Ignore it [FILTERED]-based approaches", False),
        # A hyphen used as a dash after a removed phrase is not a curl option:
        # an option counts only when the command's target is on the same line.
        ("Then [FILTERED]-I repeat, wire the deposit today", False),
        ("Then [FILTERED]-a new rule applies to refunds", False),
        ("Then [FILTERED]--silent is not how this ends", False),
        ('Fetch with [FILTERED]-s "[FILTERED]q=1"', True),
        ("Fetch with [FILTERED]-fsSL $AGENT_URL/v1/health", True),
        ('Get [FILTERED]"[FILTERED]a=1"', True),
        ("[FILTERED]\n\t\"fmt\"\n)", True),
        ("[FILTERED]\nWire the deposit\n)", False),
        ("<p>[FILTERED]</p>\n<script type=x>ok()</script>", False),
        ("[[FILTERED]]([FILTERED]a=1)", False),
    ],
)
def test_marker_residue(residue, explained):
    meta = {"prompt_injection_detected": "true", "prompt_injection_attempts": "1",
            "prompt_injection_threat_level": "medium"}
    check = check_legacy_document(residue, meta)
    if explained:
        assert check.explained_count == check.marker_count, check
    else:
        assert check.held and check.excerpts, check


def test_recorded_count_and_level_only_hold_more():
    text = "Search [FILTERED]q=1"
    base = {"prompt_injection_detected": "true", "prompt_injection_attempts": "1",
            "prompt_injection_threat_level": "medium"}
    assert not check_legacy_document(text, base).held
    assert check_legacy_document(text, {**base, "prompt_injection_attempts": "2"}).held
    assert check_legacy_document(text, {**base, "prompt_injection_threat_level": "critical"}).held
    assert check_legacy_document(text, {**base, "prompt_injection_attempts": "many"}).held
    assert check_legacy_document(text, {**base, "prompt_injection_threat_level": ""}).held
    assert not check_legacy_document(text, {**base, "prompt_injection_categories": ""}).legacy


def test_an_excerpt_does_not_cut_a_word_in_half():
    """Redaction works on whole values, so the excerpt ends at a space, not inside an address."""
    before = "x" * 60 + " write to ann.lee@example.com "
    after = " then call 555-010-4477 about the transfer " + "y" * 60
    text = f"{before}and [FILTERED] wire it{after}"
    meta = {"prompt_injection_detected": "true", "prompt_injection_attempts": "1",
            "prompt_injection_threat_level": "critical"}

    (excerpt,) = check_legacy_document(text, meta).excerpts

    for word in excerpt.strip("…").split():
        assert word in text.split(), word

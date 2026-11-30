"""StreamingRedactor: token streaming keeps working when PII redaction is on.

The stream is redacted as it is generated. Whatever the token boundaries,
the joined output equals the one-shot redaction of the joined input, and no
raw value is ever emitted.
"""

from __future__ import annotations

import random
import re

import pytest

from app.core.pii_detector import (
    _BIRTH_CONTEXT_AFTER,
    PII_MAX_LOOKBEHIND,
    PII_MAX_MATCH_LEN,
    PII_PATTERNS,
    STREAM_HOLD_BACK,
    PIIType,
    StreamingRedactor,
    redact_text,
)

EMAIL = "dana.whitfield@example.com"
PHONE = "(214) 555 0142"
SSN = "123 45 6789"
DOB = "04/12/1987"
RAW_VALUES = (EMAIL, PHONE, SSN, DOB)

RAW_ANSWER = (
    f"Dana Whitfield handles payroll. Write to {EMAIL} or call {PHONE} on weekdays. "
    f"Her SSN on file is {SSN}, and she was born on {DOB} in Austin [1]."
)


def stream(tokens: list[str]) -> tuple[list[str], StreamingRedactor]:
    emitted: list[str] = []
    redactor = StreamingRedactor(emitted.append)
    for token in tokens:
        redactor.feed(token)
    redactor.flush()
    return emitted, redactor


def assert_clean(text: str) -> None:
    for value in RAW_VALUES:
        assert value not in text, f"{value!r} leaked into the stream"


def test_one_shot_redaction_removes_every_value():
    redacted, changed = redact_text(RAW_ANSWER)
    assert changed
    assert_clean(redacted)
    for label in ("EMAIL", "PHONE", "SSN", "DATE_OF_BIRTH"):
        assert f"[{label}_REDACTED]" in redacted


@pytest.mark.parametrize("cut", range(len(RAW_ANSWER) + 1))
def test_every_two_token_split_matches_one_shot(cut):
    emitted, redactor = stream([RAW_ANSWER[:cut], RAW_ANSWER[cut:]])
    joined = "".join(emitted)
    assert_clean(joined)
    assert joined == redact_text(RAW_ANSWER)[0]
    assert redactor.redacted


def test_character_by_character_matches_one_shot():
    emitted, _ = stream(list(RAW_ANSWER))
    joined = "".join(emitted)
    assert_clean(joined)
    assert joined == redact_text(RAW_ANSWER)[0]
    for piece in emitted:
        assert_clean(piece)


def test_random_token_sizes_on_adversarial_text():
    """Digits, separators and context words placed so matches shift as text arrives."""
    rng = random.Random(168)
    fragments = [
        "1", "2", "4", "5", "9", "0", " ", "-", ".", "(", ")", "+1 ", "\n", "555",
        "born ", "DOB ", "version ", "v", "x", "a@b.co", "12/04/1990", "2001-02-03",
        "192.168.1.1", "4111 1111 1111 1111", "123-45-6789", " ssn ",
    ]
    for _ in range(300):
        raw = "".join(rng.choice(fragments) for _ in range(rng.randint(5, 60)))
        tokens, i = [], 0
        while i < len(raw):
            size = rng.randint(1, 6)
            tokens.append(raw[i:i + size])
            i += size
        emitted, _ = stream(tokens)
        assert "".join(emitted) == redact_text(raw)[0], raw


def test_long_answer_streams_before_generation_ends():
    long_answer = " ".join([RAW_ANSWER] * 5)
    emitted: list[str] = []
    redactor = StreamingRedactor(emitted.append)
    words = re.findall(r"\S+\s*", long_answer)
    for word in words:
        redactor.feed(word)
    before_flush = "".join(emitted)
    redactor.flush()

    assert len(emitted) > 10, "output must arrive in many pieces, not one chunk at the end"
    assert len(before_flush) > len(long_answer) // 2
    assert_clean(before_flush)
    assert "".join(emitted) == redact_text(long_answer)[0]


def test_long_unbroken_token_is_never_split():
    url = "https://example.com/" + "a" * 200 + "?contact=" + EMAIL
    emitted, _ = stream(list(f"See {url} for details."))
    # Before the flush, nothing inside the unbroken token may be emitted.
    assert emitted[0] == "See "
    assert "".join(emitted) == redact_text(f"See {url} for details.")[0]
    assert_clean("".join(emitted))


def test_flush_starts_a_new_stream():
    emitted: list[str] = []
    redactor = StreamingRedactor(emitted.append)
    redactor.feed("Call 214-555-")
    redactor.flush()
    redactor.feed("0142 now")
    redactor.flush()
    # Two separate generations, each redacted on its own like the unredacted
    # path, which streams a retry after the first attempt.
    assert "".join(emitted) == "Call 214-555-0142 now"


def test_hold_back_is_derived_from_pattern_limits():
    assert STREAM_HOLD_BACK == max(PII_MAX_MATCH_LEN.values()) + 1 + _BIRTH_CONTEXT_AFTER


def test_pattern_length_constants_match_compiled_patterns():
    # re._parser is private but the only way to read a pattern's maximum
    # width. If it moves, update this test, not the constants.
    parser = re._parser  # type: ignore[attr-defined]
    for pii_type, pattern in PII_PATTERNS.items():
        _, max_width = parser.parse(pattern.pattern, pattern.flags).getwidth()
        if pii_type is PIIType.EMAIL:
            assert pii_type not in PII_MAX_MATCH_LEN
            continue
        assert PII_MAX_MATCH_LEN[pii_type] == max_width, pii_type
    assert len("version") + 2 == PII_MAX_LOOKBEHIND


def test_email_pattern_never_spans_whitespace():
    # The hold-back only bounds patterns that can contain whitespace; email
    # is unbounded, so it must stop at whitespace.
    email = PII_PATTERNS[PIIType.EMAIL]
    for text in ("dana @example.com", "dana@ example.com", "dana@example. com", "dana@exam ple.com"):
        for match in email.finditer(text):
            assert not any(ch.isspace() for ch in match.group()), text

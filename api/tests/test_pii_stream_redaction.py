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
    clip_text,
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


# ---------------------------------------------------------------------------
# Detection must not depend on where the scan starts (review of #182)
# ---------------------------------------------------------------------------

CARD = "4111 1111 1111 1111"
DIGIT_GROUP = re.compile(r"\d{4}")


def test_repeated_cards_streamed_char_by_char_never_emit_a_card():
    """After a trim in the middle of a card, plain finditer grouped the blocks
    one block out of phase and the fifth card went out raw."""
    raw = f"{CARD}\n" * 7
    emitted, _ = stream(list(raw))
    joined = "".join(emitted)
    assert joined == redact_text(raw)[0]
    assert not DIGIT_GROUP.search(joined), joined


def test_card_after_a_year_is_found():
    # The scan used to consume "2024 4111 1111 1111", fail Luhn, and never
    # try the real card that starts five characters later.
    out, changed = redact_text(f"2024 {CARD}")
    assert changed
    assert out == "2024 [CREDIT_CARD_REDACTED]"


def test_ssn_overlapping_a_card_does_not_leave_card_digits():
    # The SSN match "123 45 4111" used to win and the card was discarded,
    # leaving "1111 1111 1111" in the output.
    out, changed = redact_text(f"123 45 {CARD}")
    assert changed
    assert not re.search(r"\d", out), out


@pytest.mark.parametrize("text", [
    "3782 822463 10005",
    "3782-822463-10005",
    "378282246310005",
])
def test_fifteen_digit_cards_are_redacted(text):
    out, changed = redact_text(f"Amex {text} on file")
    assert changed
    assert out == "Amex [CREDIT_CARD_REDACTED] on file"


def test_fifteen_digit_number_failing_luhn_is_kept():
    assert redact_text("ref 3782 822463 10006 ok")[0] == "ref 3782 822463 10006 ok"


@pytest.mark.parametrize(("text", "expected"), [
    ("555-123-4567x12", "[PHONE_REDACTED]x12"),
    ("_555-123-4567_", "_[PHONE_REDACTED]_"),
    ("Ph.555-123-4567", "Ph.[PHONE_REDACTED]"),
    ("电话555-123-4567号", "电话[PHONE_REDACTED]号"),
])
def test_phone_next_to_letters_underscores_dots_and_cjk(text, expected):
    assert redact_text(text)[0] == expected


@pytest.mark.parametrize("text", [
    "order 9555-123-4567",    # tail of a longer number
    "id 555-123-45678",       # head of a longer number
    "build 3.555-123-4567",   # part of a dotted number
    "build 555-123-4567.8",
])
def test_phone_inside_longer_numbers_is_kept(text):
    assert redact_text(text)[0] == text


STANDALONE = (CARD, "378282246310005", "3782 822463 10005", "123-45-6789", "(214) 555 0142")


def _random_digit_text(rng: random.Random) -> str:
    """Long runs of repeated digit groups, with real values set off by "; "."""
    groups = ["4111", "1111", "2024", "3782", "822463", "10005", "123", "45", "6789", "555", "0142"]
    seps = [" ", " ", "-", ".", "\n", "", " x "]
    parts = []
    for _ in range(rng.randint(5, 60)):
        if rng.random() < 0.25:
            parts.append(f"; {rng.choice(STANDALONE)} ;")
        else:
            parts.append(rng.choice(groups))
        parts.append(rng.choice(seps))
    return "".join(parts)


def test_property_long_runs_of_digit_groups():
    """Streaming equals one-shot, and no standalone value survives however
    the digit runs around it line up."""
    rng = random.Random(182)
    for _ in range(250):
        raw = _random_digit_text(rng)
        once = redact_text(raw)[0]
        for value in STANDALONE:
            assert f"; {value} ;" not in once, (value, raw)
        # Text before the run does not change how the run is redacted.
        assert redact_text("Card list; " + raw)[0] == "Card list; " + once, raw
        tokens, i = [], 0
        while i < len(raw):
            size = rng.randint(1, 7)
            tokens.append(raw[i:i + size])
            i += size
        emitted, _ = stream(tokens)
        assert "".join(emitted) == once, raw


def test_discard_drops_a_half_generated_value():
    emitted: list[str] = []
    redactor = StreamingRedactor(emitted.append)
    redactor.feed("Her SSN is 123-45-")
    redactor.discard()
    assert "123" not in "".join(emitted)
    redactor.feed("next stream")
    redactor.flush()
    assert "".join(emitted).endswith("next stream")


@pytest.mark.parametrize("limit", range(1, 40))
def test_clip_text_never_splits_a_value(limit):
    text = f"to {EMAIL} or {PHONE}"
    clipped = clip_text(text, limit)
    assert text.startswith(clipped)
    assert len(clipped) <= limit
    for value in (EMAIL, PHONE):
        start = text.index(value)
        # Either the whole value is kept or none of it.
        kept = len(clipped) - start
        assert kept <= 0 or kept >= len(value), (limit, clipped)

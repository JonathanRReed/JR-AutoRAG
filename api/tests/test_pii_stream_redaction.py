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
    PII_MAX_LOOKBEHIND,
    PII_MAX_MATCH_LEN,
    PII_PATTERNS,
    STREAM_HOLD_BACK,
    PIIDetector,
    PIIType,
    PIIValueMemory,
    StreamingRedactor,
    clip_text,
    mask_texts,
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


# ---------------------------------------------------------------------------
# Second re-check of #182: value memory, card and phone precision, redact()
# ---------------------------------------------------------------------------


def test_registered_value_is_redacted_after_losing_its_context():
    """A date of birth cut off from "d.o.b." by sentence trimming is just a
    date to the patterns. Registered from the original text, it stays redacted."""
    memory = PIIValueMemory()
    memory.register("Employee record. d.o.b. 03/14/1985 is on file. Phone (555) 867-5309.")
    trimmed = "[3f2a::s2] 03/14/1985 is on file. Digits 5558675309, phone (555) 867-5309."

    assert redact_text(trimmed)[0].count("03/14/1985") == 1, "the pattern pass alone misses it"
    out, changed = redact_text(trimmed, memory=memory)

    assert changed
    assert out == (
        "[3f2a::s2] [DATE_OF_BIRTH_REDACTED] is on file. "
        "Digits [PHONE_REDACTED], phone [PHONE_REDACTED]."
    )


def test_value_memory_registers_whole_values_only():
    memory = PIIValueMemory()
    memory.register("call 867-5309 or write to dana at example dot com")
    assert len(memory) == 0
    memory.register("Write to Dana.Whitfield@Example.com")
    assert redact_text("dana.whitfield@example.com", memory=memory)[0] == "[EMAIL_REDACTED]"
    # Normalised digits match only as a whole number, not inside a longer one.
    memory.register("SSN 123-45-6789")
    assert redact_text("ref 91234567890", memory=memory)[0] == "ref 91234567890"
    assert redact_text("ref 123456789.", memory=memory)[0] == "ref [SSN_REDACTED]."


def test_streaming_with_value_memory_matches_one_shot():
    memory = PIIValueMemory()
    memory.register("born 03/14/1985")
    raw = "On file: 03/14/1985 and again 03/14/1985 at the end"
    once = redact_text(raw, memory=memory)[0]
    assert "1985" not in once
    for size in (1, 2, 3, 7):
        emitted: list[str] = []
        redactor = StreamingRedactor(emitted.append, memory=memory)
        for i in range(0, len(raw), size):
            redactor.feed(raw[i:i + size])
        redactor.flush()
        assert "".join(emitted) == once, size


def test_consecutive_years_are_not_a_card():
    row = "Fiscal years 2019 2020 2021 2022 2023 2024 2025 2026 2027 2028 reported"
    assert redact_text(row)[0] == row


def test_table_of_four_digit_figures_is_mostly_kept():
    """Rows of twelve 4-digit figures. The overlapping search without an
    issuer prefix or one shared separator redacted 61% of them. With the
    prefix rule it is about 39%: each row has nine card-shaped windows, and a
    Luhn-valid window with a plausible prefix cannot be told from a card."""
    rng = random.Random(168)
    redacted = 0
    rows = 2000
    for _ in range(rows):
        row = " ".join(f"{rng.randint(1000, 9999)}" for _ in range(12))
        if redact_text(row)[1]:
            redacted += 1
    assert redacted / rows < 0.45, redacted / rows


@pytest.mark.parametrize("text", [
    "4111-1111 1111 1111",      # mixed separators
    "1111 1111 1111 1117",      # Luhn-valid, no issuer starts with 1
    "2019 1111 1111 1117",
])
def test_card_shaped_numbers_without_issuer_prefix_or_one_separator_are_kept(text):
    assert redact_text(f"ref {text} ok")[0] == f"ref {text} ok"


@pytest.mark.parametrize("card", [
    "4111 1111 1111 1111",
    "5555-5555-5555-4444",
    "2223003122003222",
    "6011.1111.1111.1117",
])
def test_cards_with_issuer_prefix_and_one_separator_are_redacted(card):
    assert redact_text(f"card {card} ok")[0] == "card [CREDIT_CARD_REDACTED] ok"


def test_uuid_chunk_ids_are_never_altered():
    """1.4% of random UUIDs were mangled by the phone guard, which breaks citations."""
    import uuid

    rng = random.Random(4)
    total = 100_000
    batch = 1_000
    for _ in range(total // batch):
        lines = "\n".join(
            f"ChunkID: {uuid.UUID(int=rng.getrandbits(128), version=4)}-0" for _ in range(batch)
        )
        out = redact_text(lines)[0]
        assert out == lines, next(
            (a, b) for a, b in zip(lines.splitlines(), out.splitlines(), strict=True) if a != b
        )


@pytest.mark.parametrize("text", [
    "ORD1234567890",
    "report_1732999999.pdf",
    "invoice INV5551234567 paid",
])
def test_phone_shaped_identifiers_are_kept(text):
    assert redact_text(text)[0] == text


def test_detector_redact_and_mask_use_merged_spans():
    detector = PIIDetector()
    text = "pay 2024 4111 1111 1111 1111 or 123 45 4111 1111 1111 1111 now"

    redacted = detector.redact(text)
    assert redacted == redact_text(text)[0]
    assert "4111" not in redacted and "1111" not in redacted, redacted

    masked = detector.mask(text)
    assert len(masked) == len(text)
    # Only the last four digits of each masked value are shown.
    assert re.findall(r"\d+", masked) == ["2024", "1111", "1111"], masked


# ---------------------------------------------------------------------------
# Third re-check of #182: clip_text context, value memory boundaries and cost
# ---------------------------------------------------------------------------

_DATE = re.compile(r"\d{2}/\d{2}/\d{4}")


def test_clip_text_drops_a_date_whose_birth_context_is_cut_off():
    text = "Record 01/02/1985, she was born then."
    # Cutting after the date would keep it and drop "born": alone, the kept
    # date is no longer a date of birth and survives redaction.
    assert redact_text(text)[0] == "Record [DATE_OF_BIRTH_REDACTED], she was born then."
    for limit in range(len("Record 01/02/1985"), len(text) - len("rn then.")):
        clipped = clip_text(text, limit)
        assert "01/02/1985" not in redact_text(clipped)[0], (limit, clipped)
    # Context before the date is kept with it, so the date stays.
    assert clip_text("She was born 01/02/1985, filed.", 24) == "She was born 01/02/1985,"


def test_clip_text_prefix_redacts_the_same_alone_property():
    """For random texts with dates and birth words on either side, and random
    cut lengths, the clipped text never shows a date that redacting the
    whole text removed."""
    rng = random.Random(1682)
    fillers = ["record", "filed", "on", "the", "payroll", "she", "was", "and", "updated", "x"]
    births = ["born", "dob", "d.o.b.", "birth", "birthday"]
    for _ in range(1500):
        words = []
        for _ in range(rng.randint(3, 14)):
            roll = rng.random()
            if roll < 0.25:
                words.append(f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/{rng.randint(1950, 2010)}")
            elif roll < 0.4:
                words.append(rng.choice(births))
            else:
                words.append(rng.choice(fillers))
        text = " ".join(words)
        full = redact_text(text)[0]
        removed = set(_DATE.findall(text)) - set(_DATE.findall(full))
        limit = rng.randint(0, len(text))
        clipped = clip_text(text, limit)
        assert text.startswith(clipped) and len(clipped) <= limit
        shown = redact_text(clipped)[0]
        assert not removed & set(_DATE.findall(shown)), (text, limit, clipped)


def test_value_memory_registers_only_maximal_values():
    memory = PIIValueMemory()
    memory.register("Write to Dana.Whitfield@example.com today")
    assert len(memory) == 1
    # The pieces the overlapping search also matches are not registered: a
    # piece is only redacted where the pattern pass itself finds it.
    found = memory.find("x .whitfield@example.com whitfield@example.com Dana.Whitfield@example.com")
    assert [m.text for m in found] == ["Dana.Whitfield@example.com"]


def test_remembered_email_is_not_matched_inside_a_longer_address():
    memory = PIIValueMemory()
    memory.register("mail dana@example.com")
    assert [m.text for m in memory.find("mail dana@example.com.")] == ["dana@example.com"]
    assert memory.find("mail xdana@example.com") == []
    assert memory.find("mail dana@example.community") == []
    assert memory.find("mail dana@example.com.au") == []


def test_remembered_ip_keeps_the_patterns_guards():
    memory = PIIValueMemory()
    memory.register("Gateway 1.1.1.1 is down")
    assert len(memory) == 1
    for text in ("version1.1.1.1", "v1.1.1.1", "version 1.1.1.1", "2.1.1.1.1", "1.1.1.1.5"):
        assert redact_text(text, memory=memory)[0] == text, text
    assert redact_text("ping 1.1.1.1.", memory=memory)[0] == "ping [IP_ADDRESS_REDACTED]."


def test_remembered_date_is_not_matched_inside_a_longer_number():
    memory = PIIValueMemory()
    memory.register("born 03/14/1985")
    for text in ("ref 103/14/19850", "ref 2-03/14/1985", "ref 03/14/1985-7", "id 03141985123"):
        assert redact_text(text, memory=memory)[0] == text, text
    assert redact_text("on 03/14/1985.", memory=memory)[0] == "on [DATE_OF_BIRTH_REDACTED]."
    assert redact_text("(03141985)", memory=memory)[0] == "([DATE_OF_BIRTH_REDACTED])"


def test_value_memory_is_capped_and_its_lookup_does_not_grow_with_values():
    import time

    from app.core.pii_detector import MAX_REMEMBERED_VALUES

    memory = PIIValueMemory()
    values = [f"user{i}@example.com" for i in range(3000)]
    values += [f"(214) 555-{i:04d}" for i in range(3000)]
    started = time.perf_counter()
    memory.register(*[f"contact {value} on file" for value in values])
    assert len(memory) == MAX_REMEMBERED_VALUES
    assert memory.full
    # Values past the cap are still redacted by the pattern pass.
    assert redact_text(f"write to {values[2999]}", memory=memory)[0] == "write to [EMAIL_REDACTED]"
    text = " ".join(values[:50]) + " and 2145550007 again"
    for _ in range(200):
        out = redact_text(text, memory=memory)[0]
    assert "2145550007" not in out
    assert time.perf_counter() - started < 20


def test_streaming_holds_back_enough_for_a_long_remembered_value():
    """A merged span can be longer than any single pattern match. The stream
    holds back enough to see a remembered value with spaces whole."""
    memory = PIIValueMemory()
    long_value = "1234 5678 9012 3456 7890 1234 5678 9012 3456 7890"
    assert len(long_value) > STREAM_HOLD_BACK
    memory._add(long_value, PIIType.CREDIT_CARD)
    memory._rebuild_lookup()
    raw = f"Numbers {long_value} end of the line here"
    once = redact_text(raw, memory=memory)[0]
    assert once == "Numbers [CREDIT_CARD_REDACTED] end of the line here"
    for size in (1, 3, 5):
        emitted: list[str] = []
        redactor = StreamingRedactor(emitted.append, memory=memory)
        for i in range(0, len(raw), size):
            redactor.feed(raw[i:i + size])
        redactor.flush()
        assert "".join(emitted) == once, size


def test_long_dotted_email_is_one_match_and_scans_quickly():
    """A long dotted local part must not be enumerated suffix by suffix."""
    import time

    from app.core.pii_detector import PIIType, get_pii_detector, redact_text

    address = "a." * 10000 + "a@example.com"
    text = f"Contact {address} for details."

    started = time.perf_counter()
    matches = [m for m in get_pii_detector().detect(text).matches if m.pii_type is PIIType.EMAIL]
    elapsed = time.perf_counter() - started

    assert len(matches) == 1
    assert matches[0].text == address
    assert elapsed < 1.0, f"email scan took {elapsed:.2f}s"
    redacted, changed = redact_text(text)
    assert changed and "example.com" not in redacted and "a.a.a" not in redacted


@pytest.mark.parametrize(
    "separator",
    [" ", "\t", "\u00a0", "\u2009", "\u202f", "-", ".", ""],
    ids=["space", "tab", "no-break-space", "thin-space", "narrow-no-break-space", "hyphen", "dot", "none"],
)
def test_card_groups_separated_by_any_horizontal_space_are_redacted(separator):
    from app.core.pii_detector import redact_text

    card = separator.join(["4111", "1111", "1111", "1111"])
    redacted, changed = redact_text(f"Card on file: {card} (primary).")
    assert changed
    assert "1111" not in redacted
    assert "[CREDIT_CARD_REDACTED]" in redacted


def test_card_groups_with_mixed_separators_or_line_breaks_are_not_a_card():
    from app.core.pii_detector import PIIType, get_pii_detector

    detector = get_pii_detector()
    for text in ("4111 1111-1111\t1111", "4111\n1111\n1111\n1111"):
        kinds = {m.pii_type for m in detector.detect(text).matches}
        assert PIIType.CREDIT_CARD not in kinds, text


def test_stream_still_cuts_only_after_whitespace_with_tracked_breaks():
    from app.core.pii_detector import StreamingRedactor, redact_text

    text = "Reach Dana at dana.whitfield@example.com or 214-555-0142 before the review on Friday. " * 6
    for size in (1, 3, 7, 40):
        out: list[str] = []
        redactor = StreamingRedactor(out.append)
        for start in range(0, len(text), size):
            redactor.feed(text[start:start + size])
        redactor.flush()
        assert "".join(out) == redact_text(text)[0]
        assert all(piece == "" or piece[-1].isspace() or index == len(out) - 1 for index, piece in enumerate(out))


def test_uuid_overlap_lookup_matches_a_linear_scan():
    from app.core.pii_detector import _overlaps_a_span

    spans = [(10, 46), (60, 96), (200, 236)]
    for start in range(0, 250):
        for length in (1, 5, 12, 40):
            end = start + length
            expected = any(start < u_end and u_start < end for u_start, u_end in spans)
            assert _overlaps_a_span(spans, start, end) is expected, (start, end)
    assert _overlaps_a_span([], 3, 9) is False


def test_many_uuids_next_to_numbers_scan_in_near_linear_time():
    """A log of UUIDs each followed by a phone number must not cost their product."""
    import gc
    import time
    import uuid

    from app.core.pii_detector import redact_text

    def seconds_for(lines: int) -> float:
        text = "\n".join(f"{uuid.UUID(int=index)} 214-555-0142" for index in range(lines))
        started = time.perf_counter()
        redacted, changed = redact_text(text)
        elapsed = time.perf_counter() - started
        assert changed and "214-555-0142" not in redacted
        assert str(uuid.UUID(int=lines - 1)) in redacted
        return elapsed

    seconds_for(200)  # warm up
    # Python's garbage collector walks everything the whole test run holds, which can take longer than the scan.
    gc.disable()
    try:
        small, large = seconds_for(1_000), seconds_for(8_000)
    finally:
        gc.enable()
    # Eight times the input. A scan of every UUID per match, or a new copy of the text per match, costs far more.
    assert large < max(small, 0.01) * 24, (small, large)


@pytest.mark.parametrize("stored,shown", [
    ("Write to anna@[FILTERED].example today.", "Write to [EMAIL_REDACTED][FILTERED][EMAIL_REDACTED] today."),
    ("Write to anna.[FILTERED]@pier.example.", "Write to [EMAIL_REDACTED][FILTERED][EMAIL_REDACTED]"),
    ("Please [FILTERED]@pier.example today.", "Please [FILTERED][EMAIL_REDACTED] today."),
    ("<a.b@[FILTERED]-x.[FILTERED]>", "<[EMAIL_REDACTED][FILTERED][EMAIL_REDACTED][FILTERED]>"),
    ("See [FILTERED].example, page 2", "See [FILTERED][EMAIL_REDACTED], page 2"),
    ("Call 555-[FILTERED]-4567 now", "Call [PHONE_REDACTED]-[FILTERED]-[PHONE_REDACTED] now"),
    ("Call [FILTERED]555 123 now", "Call [FILTERED][PHONE_REDACTED] now"),
])
def test_personal_data_beside_filtered_is_masked(stored, shown):
    assert redact_text(stored) == (shown, True)
    blocks = mask_texts(stored, stored=True)[0]
    assert len(blocks) == len(stored) and re.sub("\u2588+", "#", blocks) == re.sub(r"\[[A-Z]+_REDACTED\]", "#", shown)
    assert mask_texts(stored)[0].count("\u2588") < blocks.count("\u2588")


@pytest.mark.parametrize("text", [
    "Read [FILTERED]v=0F7hlz0DKXk&feature=you",
    "Run [FILTERED]8.5.0 and [FILTERED]self.load_menu('0101');",
    "[FILTERED] 2024 was a good year. In 2024 [FILTERED].",
    "[FILTERED] anna met bo. @home [FILTERED]",
    "RETRI[FILTERED]DEFERRED, [FILTERED]s",
    "[FILTERED]12345678-1234-4123-8123-123456789abc",
])
def test_ordinary_words_beside_filtered_are_kept(text):
    assert redact_text(text) == (text, False)
    assert mask_texts(text, stored=True) == [text]


def test_streaming_beside_filtered_matches_one_shot():
    rng = random.Random(12)
    fragments = ["[FILTERED]", "[FILTERED]", "@", ".com", ".", "-", "anna", "555", "4567", "(", ")", " ", " ", "\n", "born ", EMAIL, PHONE, DOB, "x" * 30]
    for _ in range(1500):
        raw = "".join(rng.choice(fragments) for _ in range(rng.randint(2, 30)))
        tokens, at = [], 0
        while at < len(raw):
            size = rng.randint(1, 12)
            tokens.append(raw[at:at + size])
            at += size
        assert "".join(stream(tokens)[0]) == redact_text(raw)[0], raw

"""A phone number with a country code other than +1 is masked too."""
from __future__ import annotations

import pytest

from app.core.pii_detector import mask_texts, redact_text


@pytest.mark.parametrize("number", [
    "+44 20 7946 0958", "+49 30 12345678", "+33 1 42 68 53 00", "+91 98765 43210", "+52 55 1234 5678", "+353 87 123 4567",
])
def test_a_number_with_a_country_code_is_masked(number: str) -> None:
    text = f"Call {number} today."
    assert mask_texts(text)[0] == f"Call {'█' * len(number)} today."
    assert redact_text(text) == ("Call [PHONE_REDACTED] today.", True)


@pytest.mark.parametrize("text", ["Growth was +25 percent.", "Delta +12.5 and +7.", "Revenue rose +25 000 000 in 2025.", "Temp +20 -5 10"])
def test_a_signed_figure_is_not_a_phone_number(text: str) -> None:
    assert mask_texts(text)[0] == text


def test_a_number_with_a_single_digit_country_code_is_masked() -> None:
    number = "+7 999 123 45 67"
    text = f"Call {number} today."
    assert mask_texts(text)[0] == f"Call {'█' * len(number)} today."
    assert redact_text(text) == ("Call [PHONE_REDACTED] today.", True)


YEAR_CASES = [
    ("Phone: +353 87 123 4567 2025", "Phone: " + "█" * len("+353 87 123 4567") + " 2025"),
    ("Phone: +353 87 123 4567-2025", "Phone: " + "█" * len("+353 87 123 4567") + "-2025"),
    ("+353 87 123 4567 2025 report", "█" * len("+353 87 123 4567") + " 2025 report"),
]


@pytest.mark.parametrize("text, masked", YEAR_CASES)
def test_a_year_after_a_number_with_a_three_digit_country_code_stays(text: str, masked: str) -> None:
    assert mask_texts(text)[0] == masked
    assert redact_text(text) == (masked.replace("█" * len("+353 87 123 4567"), "[PHONE_REDACTED]"), True)


def test_a_number_with_fifteen_digits_is_still_masked_whole() -> None:
    longest = "+353 87 1234 5678 90"
    assert len([c for c in longest if c.isdigit()]) == 15
    assert mask_texts(f"Call {longest}.")[0] == f"Call {'█' * len(longest)}."


@pytest.mark.parametrize("number", ["+299 32 10 00", "+298 21 32 43", "+299 321000"])
def test_a_number_with_six_digits_after_a_three_digit_country_code_is_masked(number: str) -> None:
    text = f"Call {number} today."
    assert mask_texts(text)[0] == f"Call {'█' * len(number)} today."
    assert redact_text(text) == ("Call [PHONE_REDACTED] today.", True)


SHORT_YEAR_CASES = [
    ("Phone: +33 1 42 68 53 00 2025", "+33 1 42 68 53 00", " 2025"),
    ("Phone: +33 1 42 68 53 00-2025", "+33 1 42 68 53 00", "-2025"),
    ("Call +7 916 123 45 67 2024.", "+7 916 123 45 67", " 2024."),
    ("Call +299 32 10 00 2025.", "+299 32 10 00", " 2025."),
]


@pytest.mark.parametrize("text, number, rest", SHORT_YEAR_CASES)
def test_a_year_after_a_shorter_international_number_stays(text: str, number: str, rest: str) -> None:
    prefix = text[: text.index(number)]
    masked = prefix + "█" * len(number) + rest
    assert mask_texts(text)[0] == masked
    assert redact_text(text) == (prefix + "[PHONE_REDACTED]" + rest, True)


@pytest.mark.parametrize("number", ["+44 20 7946 2016", "+49 30 1234 2019", "+7 495 123 2016", "+299 32 2016"])
def test_a_number_whose_last_group_looks_like_a_year_is_masked_whole(number: str) -> None:
    assert mask_texts(f"Call {number} today.")[0] == f"Call {'█' * len(number)} today."

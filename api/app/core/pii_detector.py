"""PII detection and redaction.

Provides detection and optional redaction of personally identifiable
information (PII) in documents and answers:

- Email addresses
- Phone numbers
- Social Security Numbers (SSN)
- Credit card numbers
- IP addresses
- Names (basic pattern matching)
- Addresses (basic pattern matching)

This helps ensure sensitive data isn't exposed in RAG responses.
"""

from __future__ import annotations

import hashlib
import logging
import os
from bisect import bisect_right
import re
import string
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import lru_cache
from typing import Any

logger = logging.getLogger("autorag.pii")


class PIIType(Enum):
    """Types of PII that can be detected."""
    EMAIL = "email"
    PHONE = "phone"
    SSN = "ssn"
    CREDIT_CARD = "credit_card"
    IP_ADDRESS = "ip_address"
    DATE_OF_BIRTH = "date_of_birth"
    PASSPORT = "passport"
    DRIVERS_LICENSE = "drivers_license"
    UNKNOWN = "unknown"


@dataclass
class PIIMatch:
    """A detected PII instance."""
    pii_type: PIIType
    text: str
    start: int
    end: int
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.pii_type.value,
            "text": self.text[:4] + "..." if len(self.text) > 4 else "...",  # Partial for safety
            "start": self.start,
            "end": self.end,
            "confidence": round(self.confidence, 3),
        }

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class DetectionResult:
    """Result of PII detection."""
    original_text: str
    matches: list[PIIMatch] = field(default_factory=list)
    has_pii: bool = False
    pii_types_found: set[PIIType] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_pii": self.has_pii,
            "match_count": len(self.matches),
            "pii_types": [t.value for t in self.pii_types_found],
            "matches": [m.to_dict() for m in self.matches],
        }


# What can stand between the groups of a phone number or an SSN. In a table, a total
# and the year on the next line look like two such groups, and so do the two parts of a
# decimal number. So a dot, or a space or line break in front of a year, needs another
# gap in the same number, and that one has to stand within a line.
_GAP = r"[-.\s]"
_BREAK = r"[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]"
_GAP_IN_LINE = rf"(?:(?!{_BREAK}){_GAP})"
_LAST_GAP = r"(?:-|\s(?!(?:19|20)\d\d(?!\d)))?"

PII_PATTERNS = {
    PIIType.EMAIL: re.compile(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:\b|(?=_))',
        re.IGNORECASE
    ),
    PIIType.PHONE: re.compile(
        rf'''
        (?<!\d)(?<!\d\.)           # Not the tail of a longer number (1234 or 1.2)
        (?:
            \+1{_GAP}?\(?\d{{3}}\)?{_GAP}?\d{{3}}{_GAP}?\d{{4}}  # The plus sign says what it is
            |
            \+(?:  # Another country code, then a space or hyphen: +44 20 7946 0958
                # A match may not end in a separated year, unless the digits before the year
                # are too few to be a number on their own.
                [2-9]\d{{2}}[\ -](?:[\ -]?\d){{6,12}}(?<![ -](?:19|20)\d\d)  # Three-digit country code: at most 15 digits in all
                |
                [2-9]\d{{2}}[\ -](?:[\ -]?\d){{2,5}}[ -](?:19|20)\d\d
                |
                [2-9]\d?[\ -](?:[\ -]?\d){{7,13}}(?<![ -](?:19|20)\d\d)  # One- or two-digit country code
                |
                [2-9]\d?[\ -](?:[\ -]?\d){{3,6}}[ -](?:19|20)\d\d
            )
            |
            (?:1{_GAP}?)?            # Optional country code
            \(?\d{{3}}\)?           # Area code
            (?:                      # Local number
                {_GAP}?\d{{3}}{_LAST_GAP}\d{{4}}
                | (?:{_GAP_IN_LINE}|(?<=\)))\d{{3}}{_GAP}\d{{4}}
                | {_BREAK}\d{{3}}{_GAP_IN_LINE}\d{{4}}
            )
        )
        (?!\d)(?!\.\d)             # Not the head of a longer number
        ''',
        re.VERBOSE
    ),
    PIIType.SSN: re.compile(
        rf'\b\d{{3}}(?:[-\s]?\d{{2}}{_LAST_GAP}|{_GAP_IN_LINE}\d{{2}}{_GAP}|{_BREAK}\d{{2}}{_GAP_IN_LINE})\d{{4}}\b'
    ),
    # 16 digits in groups of four, or 15 in the 4-6-5 grouping that American
    # Express uses. Both are Luhn checked in _validate_match. The first group
    # must carry an issuer prefix (3 to 6, or 2221 to 2720 for Mastercard's
    # 2-series) and the groups must share one separator, so a row of years
    # or a table of 4-digit figures is not read as a card. The separator is a
    # hyphen, a dot, nothing, or one horizontal space character: a space, a
    # tab, or a no-break, thin or narrow no-break space, which formatted
    # documents use between the groups. A line break is not a separator, so
    # a column of figures is left alone.
    PIIType.CREDIT_CARD: re.compile(
        r'''
        \b(?:
            (?:[3-6]\d{3}|2(?:22[1-9]|2[3-9]\d|[3-6]\d{2}|7[01]\d|720))
            (?P<card_sep>[-.\ \t\xa0\u2009\u202f]?)\d{4}(?P=card_sep)\d{4}(?P=card_sep)\d{4}
            |
            3[47]\d{2}(?P<amex_sep>[-.\ \t\xa0\u2009\u202f]?)\d{6}(?P=amex_sep)\d{5}
        )\b
        ''',
        re.VERBOSE
    ),
    # Valid dotted quads only (each octet 0-255). Not preceded by "v" or
    # "version", and not part of a longer dotted number, so version strings
    # such as v1.2.3.4 survive.
    PIIType.IP_ADDRESS: re.compile(
        r'''
        (?<![\w.])(?<!version\s)(?<!version\s\s)(?<!version\x00)(?<!\bv\x00)
        (?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}
        (?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)
        (?![\w.]*\d)
        ''',
        re.VERBOSE | re.IGNORECASE
    ),
    PIIType.DATE_OF_BIRTH: re.compile(
        r'''
        \b(?:
            (?:0?[1-9]|1[0-2])[/\-](?:0?[1-9]|[12]\d|3[01])[/\-](?:19|20)\d{2} |  # MM/DD/YYYY
            (?:0?[1-9]|[12]\d|3[01])[/\-](?:0?[1-9]|1[0-2])[/\-](?:19|20)\d{2} |  # DD/MM/YYYY
            (?:19|20)\d{2}[/\-](?:0?[1-9]|1[0-2])[/\-](?:0?[1-9]|[12]\d|3[01])    # YYYY/MM/DD
        )\b
        ''',
        re.VERBOSE
    ),
}

# The same patterns wrapped in a look-ahead, so finditer reports a match at
# every start position instead of resuming after the previous match. Plain
# finditer is phase dependent: in "2024 4111 1111 1111 1111" it consumes
# "2024 4111 1111 1111", which fails the Luhn check, and never tries the real
# card that starts five characters later. Group 1 is the value.
_OVERLAPPING_PATTERNS = {
    # A verbose pattern can end in a comment, so close the groups on a new line.
    pii_type: re.compile(
        f"(?=({pattern.pattern}{chr(10) if pattern.flags & re.VERBOSE else ''}))",
        pattern.flags,
    )
    for pii_type, pattern in PII_PATTERNS.items()
}

# Replaced rules need a full scan until their necessary signs are known.
_BUILTINS = PII_PATTERNS.copy()
_LOCAL = r"[A-Za-z0-9._%+-]"
_BEFORE_AT = re.compile(rf"(?<!{_LOCAL}){_LOCAL}+@", re.IGNORECASE)
_BOUNDARY = re.compile(r"\b")
# The next of two addresses joined by an underscore, from behind it.
_JOINED_EMAIL = re.compile(PII_PATTERNS[PIIType.EMAIL].pattern.removeprefix(r"\b"), re.IGNORECASE)
_UNDERSCORES = re.compile("_+")
_ESCAPED_BREAK = re.compile(r"\\[ntr]")


def _with_borders(text: str) -> str:
    """The text as numbers are looked for: an underscore, and a line break or tab written as two signs, end a number like any other sign.

    Every place stays where it is. Addresses are looked for in the text itself, because an underscore can be part of a name.
    """
    if "\\" in text:
        text = _ESCAPED_BREAK.sub("\0\0", text)
    return text.replace("_", "\0")


def _emails(text: str, pattern: re.Pattern[str]) -> Iterator[re.Match[str]]:
    if "@" not in text:
        return
    # All suffixes of this local part have the same domain. Try only the
    # first legal start, resuming after the previous match like finditer.
    after = 0
    for local in _BEFORE_AT.finditer(text):
        if after > local.start() and (joint := _UNDERSCORES.match(text, after)):
            match = _JOINED_EMAIL.match(text, joint.end())
        else:
            boundary = _BOUNDARY.search(text, max(after, local.start()), local.end())
            match = boundary and pattern.match(text, boundary.start())
        if match:
            yield match
            after = match.end()


# Every phone, SSN and card has two digits and four more, possibly
# separated. An IP has two dots around an octet, a date two slashes or
# dashes around a month or day. A phone number with another country code
# starts with a plus. Take nearby signs together in dense tables.
_NUMBER_SIGN = re.compile(r"(?:\d(?:\d[-.\s]?\d{4}|\.\d{1,3}\.|[-/]\d{1,2}[-/])|\+[2-9](?:\d|[ -])).{0,64}", re.DOTALL)


def _number_ranges(text: str) -> list[tuple[int, int]]:
    width = max(PII_MAX_MATCH_LEN.values())
    ranges: list[tuple[int, int]] = []
    for sign in _NUMBER_SIGN.finditer(text):
        start = max(0, sign.start() - width)
        if ranges and start <= ranges[-1][1]:
            start = ranges.pop()[0]
        elif len(ranges) >= 4096:
            return [(0, len(text))]
        ranges.append((start, sign.end()))
    return ranges


def _candidates(
    text: str, kind: PIIType, pattern: re.Pattern[str], ranges: list[tuple[int, int]],
) -> Iterator[tuple[tuple[int, int], str]]:
    if kind is PIIType.EMAIL:
        emails = _emails(text, pattern) if pattern is _BUILTINS[kind] else pattern.finditer(text)
        for match in emails:
            yield match.span(), match.group()
        return
    if pattern is not _BUILTINS.get(kind):
        ranges = [(0, len(text))]
    for start, stop in ranges:
        # The range limits starts only. Keep the original lookbehind and
        # enough right context for every bounded match and its lookahead.
        end = stop + PII_MAX_MATCH_LEN.get(kind, 0) + 2
        for match in _OVERLAPPING_PATTERNS[kind].finditer(text, start, end):
            if match.start() >= stop:
                break
            # An IP's final lookahead can extend to the end of the text.
            if kind is PIIType.IP_ADDRESS and end < len(text) and not pattern.match(text, match.start()):
                continue
            yield match.span(1), match.group(1)


# A date is only treated as a date of birth when one of these words sits
# close to it. Ordinary dates ("inspected on 2025-11-30") are left alone.
_BIRTH_CONTEXT = re.compile(
    r'\b(?:born|birth|birthday|birthdate|dob|d\.o\.b)\b',
    re.IGNORECASE,
)
_BIRTH_CONTEXT_BEFORE = 40
_BIRTH_CONTEXT_AFTER = 20


def _has_birth_context(text: str, start: int, end: int) -> bool:
    window = text[max(0, start - _BIRTH_CONTEXT_BEFORE):end + _BIRTH_CONTEXT_AFTER]
    return _BIRTH_CONTEXT.search(window) is not None


# Chunk ids and trace ids contain UUIDs. A run of digits inside one can look
# like a phone number or an SSN, and redacting it breaks citations, so no
# number value is reported inside a UUID.
def _overlaps_a_span(spans: list[tuple[int, int]], start: int, end: int) -> bool:
    """True when ``[start, end)`` overlaps one of ``spans``.

    ``spans`` are in text order and do not overlap each other, as finditer
    returns them, so only the last span that starts before ``end`` can
    overlap. Looking it up by binary search keeps a document with thousands
    of UUIDs and thousands of numbers from costing their product.
    """
    index = bisect_right(spans, (end - 1, float("inf"))) - 1
    return index >= 0 and spans[index][1] > start


_UUID = re.compile(
    r'(?<![0-9A-Fa-f])[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}(?![0-9A-Fa-f])'
)


_WRITTEN_SSN = re.compile(r"\d{3}([-.\s])\d{2}\1\d{4}")


def _is_file_number(pii_type: PIIType, value: str, before: str, after: str) -> bool:
    """Whether a number beside an underscore is only a number or a version in a file name: IMG_123456789.jpg, shop_1.7.0.0.zip."""
    if pii_type is PIIType.SSN:
        return "_" in (before, after) and not _WRITTEN_SSN.fullmatch(value)
    return pii_type is PIIType.IP_ADDRESS and before == "_" and value[1] == "."


def _phone_context_ok(text: str, start: int, value: str) -> bool:
    """Reject phone-shaped digits that are part of an identifier.

    A match right after an ASCII letter is an order or reference number
    (ORD1234567890). A bare digit run right after an underscore is a file
    name or key (report_1732999999.pdf). A formatted number after an
    underscore (_555-123-4567_), after a dot (Ph.555-123-4567) or touching
    CJK text is still a phone number.
    """
    if start == 0:
        return True
    if _ESCAPED_BREAK.fullmatch(text, start - 2, start):
        return True
    before = text[start - 1]
    if before.isascii() and before.isalpha():
        return False
    return not (before == "_" and value.isdigit())


# Longest text each value pattern above can match. EMAIL has no upper bound,
# but it can never contain whitespace. The longest look-behind is IP_ADDRESS's
# "version" plus two spaces. tests/test_pii_stream_redaction.py checks these
# numbers against the compiled patterns.
PII_MAX_MATCH_LEN = {
    PIIType.PHONE: 30,
    PIIType.SSN: 11,
    PIIType.CREDIT_CARD: 19,
    PIIType.IP_ADDRESS: 15,
    PIIType.DATE_OF_BIRTH: 10,
}
PII_MAX_LOOKBEHIND = len("version") + 2


# Sensitive keyword patterns (lower confidence)
SENSITIVE_KEYWORDS = {
    "social security",
    "ssn",
    "credit card",
    "password",
    "pin",
    "passport number",
    "driver's license",
    "drivers license",
    "bank account",
    "routing number",
}


class PIIDetector:
    """Detect PII in text.

    Usage:
        detector = PIIDetector()
        result = detector.detect("Contact me at john@example.com")
        if result.has_pii:
            print(f"Found PII: {result.pii_types_found}")
    """

    def __init__(
        self,
        enabled_types: set[PIIType] | None = None,
        min_confidence: float = 0.5,
    ) -> None:
        """Initialize detector.

        Args:
            enabled_types: PII types to detect (all if None)
            min_confidence: Minimum confidence to report
        """
        self.enabled_types = enabled_types or set(PIIType)
        self.min_confidence = min_confidence

    def detect(self, text: str) -> DetectionResult:
        """Detect PII in text.

        Args:
            text: Text to scan for PII

        Returns:
            DetectionResult with all matches
        """
        matches = []
        uuid_spans = None
        bordered = _with_borders(text)
        ranges = _number_ranges(bordered)

        for pii_type, pattern in PII_PATTERNS.items():
            if pii_type not in self.enabled_types:
                continue

            searched = text if pii_type is PIIType.EMAIL else bordered
            for (start, end), value in _candidates(searched, pii_type, pattern, ranges):
                if pii_type is PIIType.DATE_OF_BIRTH and not _has_birth_context(
                    bordered, start, end
                ):
                    continue
                if pii_type is PIIType.PHONE and not _phone_context_ok(text, start, value):
                    continue
                if _is_file_number(pii_type, value, text[max(0, start - 1):start], text[end:end + 1]):
                    continue
                if pii_type is not PIIType.EMAIL:
                    if uuid_spans is None:
                        uuid_spans = [m.span() for m in _UUID.finditer(text)] if "-" in text else []
                    if _overlaps_a_span(uuid_spans, start, end):
                        continue
                confidence = self._validate_match(pii_type, value)

                if confidence >= self.min_confidence:
                    matches.append(PIIMatch(
                        pii_type=pii_type,
                        text=value,
                        start=start,
                        end=end,
                        confidence=confidence,
                    ))

        text_lower = text.lower()
        for keyword in SENSITIVE_KEYWORDS:
            if keyword in text_lower:
                pos = 0
                while True:
                    idx = text_lower.find(keyword, pos)
                    if idx == -1:
                        break
                    matches.append(PIIMatch(
                        pii_type=PIIType.UNKNOWN,
                        text=text[idx:idx + len(keyword)],
                        start=idx,
                        end=idx + len(keyword),
                        confidence=0.6,  # Lower confidence for keywords
                    ))
                    pos = idx + 1

        seen = set()
        unique_matches = []
        for m in sorted(matches, key=lambda x: x.start):
            key = (m.start, m.end)
            if key not in seen:
                seen.add(key)
                unique_matches.append(m)

        pii_types = {m.pii_type for m in unique_matches}

        return DetectionResult(
            original_text=text,
            matches=unique_matches,
            has_pii=len(unique_matches) > 0,
            pii_types_found=pii_types,
        )

    def _validate_match(self, pii_type: PIIType, text: str) -> float:
        """Validate a potential PII match.

        Returns confidence score 0.0-1.0.
        """
        if pii_type == PIIType.SSN:
            # SSN should have proper format: XXX-XX-XXXX
            # Check it's not all same digits
            digits = re.sub(r'\D', '', text)
            if len(set(digits)) == 1:
                return 0.0  # All same digit, probably not SSN
            return 0.9

        elif pii_type == PIIType.CREDIT_CARD:
            digits = re.sub(r'\D', '', text)
            if len(digits) not in (15, 16):
                return 0.0
            if self._luhn_check(digits):
                return 0.95
            return 0.3

        elif pii_type == PIIType.IP_ADDRESS:
            parts = text.split('.')
            try:
                if all(0 <= int(p) <= 255 for p in parts):
                    # Some IPs are more likely to be PII
                    if text.startswith(('10.', '192.168.', '172.')):
                        return 0.7  # Private IP
                    return 0.5  # Could be any IP
            except ValueError:
                return 0.0
            return 0.5

        elif pii_type == PIIType.PHONE:
            digits = re.sub(r'\D', '', text)
            if len(digits) < 7 or len(digits) > 15:
                return 0.0
            return 0.8

        elif pii_type == PIIType.EMAIL:
            if '@' in text and '.' in text:
                return 0.95
            return 0.0

        return 0.7  # Default confidence

    def _luhn_check(self, card_number: str) -> bool:
        """Luhn algorithm for credit card validation."""
        def digits_of(n):
            return [int(d) for d in str(n)]

        digits = digits_of(card_number)
        odd_digits = digits[-1::-2]
        even_digits = digits[-2::-2]

        checksum = sum(odd_digits)
        for d in even_digits:
            checksum += sum(digits_of(d * 2))

        return checksum % 10 == 0

    def redact(
        self,
        text: str,
        matches: list[PIIMatch] | None = None,
        replacement: str = "[REDACTED]",
    ) -> str:
        """Redact PII from text.

        Args:
            text: Text to redact
            matches: Pre-computed matches (detects if None)
            replacement: Replacement string for PII

        Returns:
            Redacted text
        """
        # Overlapping matches are merged first. Replacing them one by one
        # from the end garbles the text and can leave part of a value.
        matches = _value_matches(text, self) if matches is None else _merge_spans(text, matches)

        return _replace_spans(text, matches, lambda match: f"[{match.pii_type.value.upper()}_REDACTED]")

    def mask(
        self,
        text: str,
        matches: list[PIIMatch] | None = None,
        mask_char: str = "*",
        show_last: int = 4,
    ) -> str:
        """Partially mask PII instead of full redaction.

        Args:
            text: Text to mask
            matches: Pre-computed matches
            mask_char: Character to use for masking
            show_last: Number of characters to leave visible

        Returns:
            Masked text
        """
        matches = _value_matches(text, self) if matches is None else _merge_spans(text, matches)

        def masked(match: PIIMatch) -> str:
            value = match.text
            if len(value) > show_last:
                return mask_char * (len(value) - show_last) + value[-show_last:]
            return mask_char * len(value)

        return _replace_spans(text, matches, masked)


PII_REDACT_ENV = "AUTORAG_PII_REDACT"
_TRUTHY = {"true", "1", "yes", "on"}

# Keys whose string values are identifiers, not content. They are never run
# through the detector, so ids that happen to look like numbers survive.
# Every key here must only ever hold a server-generated identifier, hash or
# timestamp. A key that can hold text the model, a document or the user wrote
# (the citation verifier once filed the model's "(Source: ...)" text under
# "id") must not be listed: rename the field at its source instead.
# conversation_id holds either the server's hash of the client's id (see
# routers/query.py) or, echoed in a query response's metrics, the client's
# id itself, which QueryRequest only accepts in the shape of an id (letters,
# digits and . _ : -, no detectable value). Trace ids are generated by the
# orchestrator.
_IDENTIFIER_KEYS = frozenset({
    "id",
    "trace_id",
    "doc_id",
    "document_id",
    "document_ids",
    "source_document_ids",
    "chunk_id",
    "chunk_ids",
    "chunks_used",
    "conversation_id",
    "config_hash",
    "content_sha256",
    "fingerprint",
    "corpus_version",
    "preset_id",
    "started_at",
    "completed_at",
    "request_id",
})


@dataclass(frozen=True)
class PIIRedactionState:
    """Effective PII redaction state for the running config."""

    required: bool
    env_enabled: bool
    active: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "required": self.required,
            "env_enabled": self.env_enabled,
            "active": self.active,
            "reason": self.reason,
        }


def pii_redaction_state(required: bool) -> PIIRedactionState:
    """Resolve whether redaction runs.

    ``data_policy.pii_redaction_required`` decides. ``AUTORAG_PII_REDACT`` can
    turn redaction on for a config that does not require it, but it cannot
    turn a required control off.
    """
    raw_env = os.environ.get(PII_REDACT_ENV, "").strip().lower()
    env_enabled = raw_env in _TRUTHY
    if required:
        reason = "required by data_policy.pii_redaction_required"
        if raw_env and not env_enabled:
            reason += f"; {PII_REDACT_ENV}={raw_env} is ignored because the policy requires redaction"
        return PIIRedactionState(True, env_enabled, True, reason)
    if env_enabled:
        return PIIRedactionState(False, True, True, f"enabled by {PII_REDACT_ENV}")
    return PIIRedactionState(
        False,
        False,
        False,
        f"not required by data_policy and {PII_REDACT_ENV} is not set",
    )


def _merge_spans(text: str, matches: list[PIIMatch]) -> list[PIIMatch]:
    """Merge overlapping matches into one span each, in text order.

    A merged span is labelled with the type of its longest match, so
    nothing that any pattern matched is left partly visible.
    """
    found = sorted(matches, key=lambda m: (m.start, -m.length))
    merged: list[PIIMatch] = []
    longest: list[PIIMatch] = []
    for match in found:
        if merged and match.start < merged[-1].end:
            last = merged[-1]
            if match.length > longest[-1].length:
                longest[-1] = match
            if match.end > last.end:
                merged[-1] = replace(last, end=match.end, text=text[last.start:match.end])
            continue
        merged.append(match)
        longest.append(match)
    return [replace(span, pii_type=top.pii_type) for span, top in zip(merged, longest, strict=True)]


def _replace_spans(text: str, spans: list[PIIMatch], new_text: Callable[[PIIMatch], str]) -> str:
    """Put new text in the place of spans that are in order and do not overlap (see ``_merge_spans``)."""
    parts: list[str] = []
    position = 0
    for span in spans:
        parts += (text[position:span.start], new_text(span))
        position = span.end
    return "".join(parts) + text[position:]


FILTERED = "[FILTERED]"  # Stands in stored texts in the place of a phrase.
_ADDRESS_LETTERS = string.ascii_letters + string.digits + "\u0130\u0131\u017f\u212a"  # The last four count as i, s and k when case is ignored.
_ADDRESS_SIGNS = frozenset(_ADDRESS_LETTERS + "._%+@-")
_ADDRESS_PART = re.compile(rf"[{_ADDRESS_LETTERS}._%+@-]*")
_DOMAIN_END = re.compile(r"\.[A-Za-z]{2,}\Z")
_DIGIT_GROUPS = r"([+(]{0,2}\d(?:[-./() +]{0,2}\d)*)"
_DIGITS_BEFORE = re.compile(rf"(?<!\w){_DIGIT_GROUPS}[-./()+]*\Z")
_DIGITS_AFTER = re.compile(rf"[-./()+]*?{_DIGIT_GROUPS}(?!\w)")
_DIGITS_REACH = max(PII_MAX_MATCH_LEN.values()) + 1


def left_beside_filtered(text: str) -> list[PIIMatch]:
    """What can be left of a value directly beside ``[FILTERED]`` in a stored text. No pattern matches it. The places can overlap.

    That is all up to the next space when it has an @ or the ending of a domain, and digits with a group of three or more.
    """
    found: list[PIIMatch] = []
    marker, last = text.find(FILTERED), 0
    ids = [one.span() for one in _UUID.finditer(text)] if marker >= 0 else []
    while marker >= 0:
        low = marker
        while low > last and text[low - 1] in _ADDRESS_SIGNS:
            low -= 1
        markers, pieces = [marker], [(low, marker)]
        while True:
            low = markers[-1] + len(FILTERED)
            last = _ADDRESS_PART.match(text, low).end()
            pieces.append((low, last))
            if not text.startswith(FILTERED, last):
                break
            markers.append(last)
        if any("@" in text[low:high] for low, high in pieces) or _DOMAIN_END.search(text, *pieces[-1]):
            found += [PIIMatch(PIIType.EMAIL, text[low:high], low, high) for low, high in pieces if low < high]
        for at in markers:
            after = at + len(FILTERED)
            low, high = max(0, at - _DIGITS_REACH), after + _DIGITS_REACH
            while text[low - 1:low].isdigit():
                low -= 1
            while text[high:high + 1].isdigit():
                high += 1
            for digits in (_DIGITS_BEFORE.search(text, low, at), _DIGITS_AFTER.match(text, after, high)):
                if digits and re.search(r"\d{3}", digits[1]) and not _overlaps_a_span(ids, *digits.span(1)):
                    found.append(PIIMatch(PIIType.PHONE, digits[1], *digits.span(1)))
        marker = text.find(FILTERED, last)
    return found


def _value_matches(
    text: str,
    detector: PIIDetector,
    start_at: int = 0,
    memory: PIIValueMemory | None = None,
) -> list[PIIMatch]:
    """Spans that ``redact_text`` replaces, ending after ``start_at``.

    Sensitive keywords are dropped. What is left of a value beside
    ``[FILTERED]`` counts as one (see ``left_beside_filtered``). Values registered in ``memory`` are
    found wherever they appear, even where no pattern would match them.
    Overlapping matches (an SSN that runs into a card number, or two
    card-shaped windows in a run of digit groups) are merged into one span
    (see ``_merge_spans``). Because detection tries every start position,
    the result does not depend on where the scan starts, which is what lets
    the streaming redactor agree with one-shot redaction.
    """
    found = [m for m in detector.detect(text).matches if m.pii_type is not PIIType.UNKNOWN]
    found += left_beside_filtered(text)
    if memory is not None:
        found.extend(memory.find(text))
    kept: list[PIIMatch] = []
    for span in _merge_spans(text, found):
        if span.end <= start_at:
            continue
        if span.start < start_at:
            # A span that crosses text already emitted. Detection does not
            # depend on the scan start, so this should not happen; if it
            # does, still hide the part that has not gone out.
            span = replace(span, start=start_at, text=text[start_at:span.end])
        kept.append(span)
    return kept


# Types whose values are also remembered with their separators removed, so
# "214-555-0142" is still found when it comes back as "2145550142".
_DIGIT_NORMALISED_TYPES = frozenset({
    PIIType.PHONE,
    PIIType.SSN,
    PIIType.CREDIT_CARD,
    PIIType.DATE_OF_BIRTH,
})

# Most values one request remembers. A normal request registers a few dozen;
# past this the memory stops growing and redaction carries on with what is
# registered plus the pattern pass (the request reports value_memory_full).
MAX_REMEMBERED_VALUES = 2000

# Characters that can continue an email address on either side of it.
_EMAIL_CHAR = r"A-Za-z0-9._%+\-"
# A whole email-shaped token: nothing that could extend the address on its
# left, and the domain runs as far as it can on its right.
_EMAIL_TOKEN = re.compile(rf"(?<![{_EMAIL_CHAR}])[{_EMAIL_CHAR}]+@[A-Za-z0-9.\-]+")
# Separators that join digits into one longer number ("1.1.1.1.1", "12-34").
_NUMBER_JOINERS = "-./"
# The IP pattern's own guards: not after a word character, a dot, or
# "version" (v1.2.3.4, version 1.1.1.1), and not followed by more of a
# dotted number.
_IP_BAD_BEFORE = re.compile(r"(?:[\w.]|version\s{1,2}|(?:version|\bv)\x00)\Z", re.IGNORECASE)
_IP_BAD_AFTER = re.compile(r"(?:[^\W_]|\.)*\d")


def _numeric_context_ok(text: str, start: int, end: int) -> bool:
    """A numeric literal is not part of a longer number on either side."""
    if start > 0:
        before = text[start - 1]
        if before.isdigit():
            return False
        if before in _NUMBER_JOINERS and start > 1 and text[start - 2].isdigit():
            return False
    if end < len(text):
        after = text[end]
        if after.isdigit():
            return False
        if after in _NUMBER_JOINERS and end + 1 < len(text) and text[end + 1].isdigit():
            return False
    return True


def _literal_context_ok(
    pii_type: PIIType,
    text: str,
    start: int,
    end: int,
    uuid_spans: list[tuple[int, int]],
) -> bool:
    """The guards the value patterns apply, for a remembered literal.

    The date-of-birth context rule is the one guard not applied: a
    remembered date is redacted because it was a date of birth where it
    entered the request.
    """
    if not _numeric_context_ok(text, start, end):
        return False
    if _overlaps_a_span(uuid_spans, start, end):
        return False
    if pii_type is PIIType.PHONE and not _phone_context_ok(text, start, text[start:end]):
        return False
    if pii_type is PIIType.IP_ADDRESS and (
        _IP_BAD_BEFORE.search(_with_borders(text[max(0, start - PII_MAX_LOOKBEHIND):start]))
        or _IP_BAD_AFTER.match(text, end)
    ):
        return False
    return True


class PIIValueMemory:
    """Values found in a request's text, redacted wherever they appear later.

    Pattern redaction needs a value to still look like a value. Text that
    was trimmed, split or reordered can lose that: a date of birth cut off
    from the word "born" is just a date. ``register`` runs the detector on
    text in its original context and remembers each whole value it finds
    (the merged span, never a piece of one); ``find`` then reports those
    exact values (and, for numbers, the same digits without separators) in
    any later text, where they stand alone: an email address that nothing
    could extend, a number that is not part of a longer number.

    Lookups are by hash, so the cost of ``find`` grows with the length of
    the text and the number of distinct value lengths, not with the number
    of values. At most ``max_values`` values are kept; ``full`` says the
    limit was reached.
    """

    def __init__(
        self,
        detector: PIIDetector | None = None,
        max_values: int = MAX_REMEMBERED_VALUES,
    ) -> None:
        self._detector = detector
        self.max_values = max_values
        self.full = False
        self._count = 0
        self._emails: dict[str, PIIType] = {}
        self._numbers: dict[str, PIIType] = {}
        self._number_lengths: tuple[int, ...] = ()
        self._number_start: re.Pattern[str] | None = None
        # Longest remembered value with whitespace in it (see StreamingRedactor).
        self.longest_spaced = 0

    def __len__(self) -> int:
        return self._count

    def register(self, *texts: str | None) -> None:
        """Remember the values in each text. The lookup is rebuilt once per call."""
        detector = self._detector or get_pii_detector()
        before = len(self)
        for text in texts:
            if self.full:
                break
            if not text or not isinstance(text, str):
                continue
            found = [m for m in detector.detect(text).matches if m.pii_type is not PIIType.UNKNOWN]
            self._remember(text, found)
        if len(self) != before:
            self._rebuild_lookup()

    def _remember(self, text: str, found: list[PIIMatch]) -> None:
        for span in _merge_spans(text, found):
            self._add(span.text, span.pii_type)
            if self.full:
                break

    def _rebuild_lookup(self) -> None:
        self._number_lengths = tuple(sorted({len(v) for v in self._numbers}))
        firsts = "".join(sorted({re.escape(v[0]) for v in self._numbers}))
        # A remembered number never follows a digit (_numeric_context_ok).
        self._number_start = re.compile(f"(?<!\\d)[{firsts}]") if firsts else None

    def _add(self, value: str, pii_type: PIIType) -> None:
        key = value.lower()
        if key in self._emails or key in self._numbers:
            return
        if self._count >= self.max_values:
            self.full = True
            return
        self._count += 1
        if pii_type is PIIType.EMAIL:
            self._emails[key] = pii_type
            return
        self._numbers[key] = pii_type
        if any(ch.isspace() for ch in key):
            self.longest_spaced = max(self.longest_spaced, len(key))
        if pii_type in _DIGIT_NORMALISED_TYPES:
            digits = re.sub(r"\D", "", key)
            if digits != key and len(digits) >= 7:
                self._numbers.setdefault(digits, pii_type)

    def find(self, text: str) -> list[PIIMatch]:
        found: list[PIIMatch] = []
        if self._emails and "@" in text:
            for token in _EMAIL_TOKEN.finditer(text):
                value = token.group().rstrip(".-")
                pii_type = self._emails.get(value.lower())
                if pii_type is not None:
                    start = token.start()
                    found.append(PIIMatch(pii_type, value, start, start + len(value)))
        if self._number_start is None:
            return found
        uuid_spans: list[tuple[int, int]] | None = None
        for candidate in self._number_start.finditer(text):
            start = candidate.start()
            for length in self._number_lengths:
                end = start + length
                if end > len(text):
                    break
                pii_type = self._numbers.get(text[start:end].lower())
                if pii_type is None:
                    continue
                if uuid_spans is None:
                    uuid_spans = [m.span() for m in _UUID.finditer(text)]
                if _literal_context_ok(pii_type, text, start, end, uuid_spans):
                    found.append(PIIMatch(pii_type, text[start:end], start, end))
        return found


def redact_text(
    text: str,
    detector: PIIDetector | None = None,
    memory: PIIValueMemory | None = None,
) -> tuple[str, bool]:
    """Redact PII values from text. Returns (text, changed).

    Sensitive keywords ("password", "ssn") are labels, not personal data, so
    they are reported by ``detect`` but not replaced here. That also keeps the
    function idempotent: "[SSN_REDACTED]" is not redacted a second time.
    Values registered in ``memory`` are replaced wherever they appear.
    """
    if not text:
        return text, False
    detector = detector or get_pii_detector()
    kept = _value_matches(text, detector, memory=memory)
    if not kept:
        return text, False
    return detector.redact(text, kept), True


# Raise this when anything but the patterns changes what ``mask_texts`` or ``redact_text`` hides. A test says when to think of it.
MASKING_VERSION = 6


def masking_rules() -> str:
    """A name for the rules of ``mask_texts``. It is another one when they have changed."""
    return _name_of_rules(MASKING_VERSION, tuple(PII_PATTERNS.items()))


@lru_cache(maxsize=4)
def _name_of_rules(version: int, rules: tuple[tuple[PIIType, re.Pattern[str]], ...]) -> str:
    patterns = repr([(kind.value, pattern.pattern, pattern.flags) for kind, pattern in rules])
    return f"{version} {hashlib.sha256(patterns.encode()).hexdigest()[:12]}"


def mask_texts(*texts: str, stored: bool = False) -> list[str]:
    """The texts with a block for each letter of a value, so every place in them stays where it is.

    A value found in one of them is masked in all. With ``stored`` also what is left of one beside ``[FILTERED]``, as in ``redact_text``.
    """
    detector = get_pii_detector()
    memory = PIIValueMemory(detector)
    values = []
    for text in texts:
        found = [m for m in detector.detect(text).matches if m.pii_type is not PIIType.UNKNOWN]
        values.append(found)
        if not memory.full:
            memory._remember(text, found)
        if stored:
            found += left_beside_filtered(text)
    if not any(values):
        return list(texts)
    memory._rebuild_lookup()
    masked = []
    for text, found in zip(texts, values, strict=True):
        parts, at = [], 0
        for match in _merge_spans(text, found + memory.find(text)):
            parts += [text[at:match.start], "\u2588" * (match.end - match.start)]
            at = match.end
        masked.append("".join([*parts, text[at:]]))
    return masked


# Text closer than this to the end of a token stream can still change. A
# value with spaces in it (phone, SSN, card number) can be completed by the
# next token and needs one more character for its trailing \b or (?!\w)
# check, and a date turns into a date of birth when "born" follows it within
# _BIRTH_CONTEXT_AFTER characters.
STREAM_HOLD_BACK = max(PII_MAX_MATCH_LEN.values()) + 1 + _BIRTH_CONTEXT_AFTER

# Text kept before the emitted point, so a new match sees the same
# look-behind and birth context it would see in the whole answer, and a
# fragment at the start of the kept text cannot form a match that reaches
# the unemitted part.
_STREAM_KEEP_BEFORE = (
    max(_BIRTH_CONTEXT_BEFORE, PII_MAX_LOOKBEHIND) + 2 * max(PII_MAX_MATCH_LEN.values())
)


class StreamingRedactor:
    """Redact a token stream while it is being generated.

    Tokens are buffered. After each one, the part of the buffer that no later
    token can change is redacted and passed to ``emit``; the rest waits for
    more text or for ``flush``. Cuts fall only right after whitespace and
    never inside a match, so an email address or phone number is never split.
    Everything emitted, joined, equals ``redact_text`` of the joined tokens.

    Why a cut at least ``STREAM_HOLD_BACK`` characters from the end is safe:
    a match that crosses the cut contains whitespace, so it is a phone, SSN
    or card number, at most ``max(PII_MAX_MATCH_LEN)`` long, and is already
    fully in the buffer, so it is seen now and the cut moves before it. A
    match wholly before the cut depends only on text up to the cut plus its
    look-ahead and birth context, which is also already in the buffer.
    Remembered values (``PIIValueMemory``) are found the same way: the
    hold-back grows to cover the longest remembered value with whitespace in
    it, plus the two characters its end guard looks at.
    Overlapping matches are merged into one span, which can be longer than
    any single match, but the cut is moved before the whole span, and a later
    match cannot join a span that ends before the cut because it starts after
    the cut. Detection tries every start position, so it does not matter
    where the trimmed buffer begins.
    """

    def __init__(
        self,
        emit: Callable[[str], None],
        detector: PIIDetector | None = None,
        memory: PIIValueMemory | None = None,
    ) -> None:
        self._emit = emit
        self._detector = detector
        self._memory = memory
        self._buffer = ""
        self._done = 0  # self._buffer[:self._done] has been emitted
        # Positions in the buffer that follow a whitespace character, in order.
        # Recorded as tokens arrive, so finding a place to cut never rescans
        # the buffer: a long value with no spaces (base64, minified text)
        # would otherwise be searched again on every token.
        self._breaks: list[int] = []
        self.redacted = False

    def feed(self, token: str) -> None:
        if not token:
            return
        base = len(self._buffer)
        self._buffer += token
        self._breaks.extend(base + i + 1 for i, ch in enumerate(token) if ch.isspace())
        hold = STREAM_HOLD_BACK
        if self._memory is not None:
            hold = max(hold, self._memory.longest_spaced + 2)
        cut = self._cut_at_or_before(len(self._buffer) - hold)
        if cut <= self._done:
            return
        matches = self._pending_matches()
        moved = True
        while moved and cut > self._done:
            moved = False
            for match in matches:
                if match.start < cut < match.end:
                    cut = self._cut_at_or_before(match.start)
                    moved = True
                    break
        if cut > self._done:
            self._emit_until(cut, matches)

    def flush(self) -> None:
        """Emit the rest of the buffer, redacted, and start a new stream."""
        if self._done < len(self._buffer):
            self._emit_until(len(self._buffer), self._pending_matches())
        self._buffer = ""
        self._done = 0
        self._breaks = []

    def discard(self) -> None:
        """Drop the held-back tail without emitting it, and start a new stream.

        Used when generation fails part way: the tail can hold the first
        half of a value whose second half never arrived, which no pattern
        would match.
        """
        self._buffer = ""
        self._done = 0
        self._breaks = []

    def _cut_at_or_before(self, limit: int) -> int:
        """Largest position <= limit that follows whitespace, else the emitted point."""
        index = bisect_right(self._breaks, min(limit, len(self._buffer))) - 1
        if index >= 0 and self._breaks[index] > self._done:
            return self._breaks[index]
        return self._done

    def _pending_matches(self) -> list[PIIMatch]:
        return _value_matches(
            self._buffer, self._detector or get_pii_detector(), self._done, self._memory
        )

    def _emit_until(self, cut: int, matches: list[PIIMatch]) -> None:
        segment = self._buffer[self._done:cut]
        local = [
            replace(m, start=m.start - self._done, end=m.end - self._done)
            for m in matches
            if m.end <= cut
        ]
        if local:
            self.redacted = True
            segment = (self._detector or get_pii_detector()).redact(segment, local)
        if segment:
            self._emit(segment)
        # Keep only the context later matches can look back into.
        drop = max(0, cut - _STREAM_KEEP_BEFORE)
        self._buffer = self._buffer[drop:]
        self._done = cut - drop
        self._breaks = [pos - drop for pos in self._breaks if pos - drop > self._done]


def clip_text(text: str, limit: int, detector: PIIDetector | None = None) -> str:
    """``text[:limit]``, moved back so the kept part redacts the same alone.

    For text that must stay unredacted (a search query, a stored summary) but
    is shortened. The cut never falls inside a value, so a value is either
    kept whole, so later redaction still finds it, or left out. And a value
    that is only recognised because of text after the cut (a date with
    "born" after it) is left out too: kept alone, it would no longer look
    like a value and would survive redaction. The result is a prefix whose
    values, scanned alone, are exactly its values in the full text.
    """
    if len(text) <= limit:
        return text
    detector = detector or get_pii_detector()
    full = [(m.start, m.end) for m in _value_matches(text, detector)]
    cut = limit
    while cut > 0:
        for start, end in full:
            if start < cut < end:
                cut = start
        expected = {span for span in full if span[1] <= cut}
        alone = {(m.start, m.end) for m in _value_matches(text[:cut], detector)}
        differing = expected ^ alone
        if not differing:
            break
        # Every differing span ends at or before the cut, so this moves it.
        cut = min(start for start, _ in differing)
    return text[:cut]


def redact_payload(
    value: Any,
    detector: PIIDetector | None = None,
    memory: PIIValueMemory | None = None,
) -> tuple[Any, bool]:
    """Return a copy of a JSON-like value with PII redacted from its strings.

    Identifier keys (``id``, ``trace_id``, ``document_id`` and similar) and
    non-string scalars (scores, timings, flags) are returned unchanged.
    """
    if isinstance(value, str):
        return redact_text(value, detector, memory)
    if isinstance(value, dict):
        changed = False
        out: dict[Any, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and key.lower() in _IDENTIFIER_KEYS:
                out[key] = item
                continue
            out[key], item_changed = redact_payload(item, detector, memory)
            changed = changed or item_changed
        return out, changed
    if isinstance(value, (list, tuple)):
        changed = False
        items = []
        for item in value:
            new_item, item_changed = redact_payload(item, detector, memory)
            items.append(new_item)
            changed = changed or item_changed
        return (items if isinstance(value, list) else tuple(items)), changed
    return value, False


_pii_detector: PIIDetector | None = None


def get_pii_detector() -> PIIDetector:
    """Get the global PII detector."""
    global _pii_detector
    if _pii_detector is None:
        _pii_detector = PIIDetector()
    return _pii_detector


__all__ = [
    "PIIType",
    "PIIMatch",
    "DetectionResult",
    "PIIDetector",
    "get_pii_detector",
    "PIIRedactionState",
    "pii_redaction_state",
    "redact_text",
    "mask_texts",
    "redact_payload",
    "clip_text",
    "left_beside_filtered",
    "StreamingRedactor",
    "PIIValueMemory",
]

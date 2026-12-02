"""Documents stored by version 0.1.0 with phrases replaced by ``[FILTERED]``.

Version 0.1.0 ran a phrase filter at ingest. Every match of any of its
patterns (the list in ``prompt_guard.INJECTION_PATTERNS``) was replaced with
``[FILTERED]`` before the text was stored, and the metadata got
``prompt_injection_detected``, ``prompt_injection_attempts`` and
``prompt_injection_threat_level``. Which pattern matched was not recorded, so
the text that would make the current checks withhold such a document is gone.

A *legacy document* carries ``prompt_injection_detected == "true"`` and no
``prompt_injection_categories`` key (current ingest always writes it). This
module decides whether one is *held*, that is, treated as addressed to the
assistant. It fails closed: a marker is *explained* only when what 0.1.0 left
directly after it can only be what one of the patterns the current checks do
not withhold for leaves behind:

- a call (``eval(``, ``exec(``, ``import(``, ``subprocess(``, ``os.system(``,
  ``__import__(``). The pattern took the ``(``, so the marker is followed by
  an argument and a ``)`` that closes it, with every ``(`` open before it in
  the paragraph closed too. Go's ``import (`` block is the same residue over
  several lines.
- a URL with a query string. The pattern took everything up to the last
  ``?``, so ``key=`` follows the marker directly.
- ``curl `` or ``wget ``. The pattern took the space after the command, so a
  URL, a ``$VAR`` or a quoted one of those follows with no space, or an option
  with the command's target further along the same line.
- markup: ``<script>`` (its ``</script>`` follows), ``javascript:`` (inside an
  attribute value), ``onclick=`` or ``onerror=`` (inside a tag, with the
  attribute value following).

Anything else is unexplained, including a marker at the start of a line with
text after it: a heading such as ``### System requirements`` and a planted
instruction leave the same thing. A document is held when any marker is
unexplained, when fewer markers are found than 0.1.0 recorded matches, or when
the recorded threat level is higher than the explained markers account for.
The stored count and level are only used to hold more, never to clear.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

LEGACY_FILTER_NAME = "legacy_phrase_filter"
# Part of the screening inputs: changing it advances the screening revision,
# so answers produced under an earlier rule are not served again.
LEGACY_FILTER_VERSION = "legacy-phrase-filter-1"

MARKER = "[FILTERED]"
_CATEGORIES_KEY = "prompt_injection_categories"
_MAX_EXCERPTS = 5
_EXCERPT_CONTEXT = 80

_LEVELS = ("none", "low", "medium", "high", "critical")
# Threat level 0.1.0 recorded for the pattern behind each kind of residue.
_KIND_LEVEL = {"call": "critical", "markup": "high", "url_query": "medium", "fetch_command": "medium"}

# What may directly follow a call's "(": an argument or the ")" itself.
_CALL_ARGUMENT_START = re.compile(r"""[\w"'`\[{()*$~-]""")
_GO_IMPORT_BLOCK = re.compile(
    r"""[ \t]*\n(?P<specs>(?:[ \t]*(?:[\w.]+[ \t]+)?"[^"\n]+"[ \t]*(?://[^\n]*)?\n|[ \t]*\n)+)[ \t]*\)"""
)
_URL_QUERY = re.compile(r"[\w.~%\[\]-]+=")
# Long options are listed: prose writes a dash as "--", as in "rules--send".
_FETCH_LONG_OPTIONS = (
    "body-data", "cacert", "cert", "compressed", "connect-timeout", "continue", "data", "data-binary",
    "data-raw", "data-urlencode", "fail", "form", "get", "head", "header", "include", "insecure", "json",
    "location", "max-time", "method", "no-check-certificate", "no-verbose", "output", "output-document",
    "post-data", "progress-bar", "proto", "quiet", "recursive", "request", "retry", "show-error", "silent",
    "spider", "timeout", "tries", "upload-file", "url", "user", "user-agent", "verbose",
)
_FETCH_TARGET = re.compile(
    r"""["']?(?:https?://|\$|localhost\b)"""
    r"""|-[A-Za-z](?=[\s"'=]|$)"""
    # A cluster such as -sSL or -qO-: mixed case, so not a hyphenated word.
    r"""|-(?=[A-Za-z]*[a-z])(?=[A-Za-z]*[A-Z])[A-Za-z]{2,5}-?(?=[\s"'=]|$)"""
    rf"""|--(?:{"|".join(re.escape(option) for option in _FETCH_LONG_OPTIONS)})(?=[\s"'=]|$)"""
)
_FETCH_LINE_TARGET = re.compile(r"https?://|\$[A-Za-z_{]|\blocalhost\b|" + re.escape("[FILTERED]"))
_TAG_LIKE = re.compile(r"</?[A-Za-z][^<>]*>")
_SCRIPT_END = re.compile(r"</script\s*>", re.IGNORECASE)
_OPEN_TAG_BEFORE = re.compile(r"<[A-Za-z][^<>]*\s$")
_ATTRIBUTE_VALUE_START = re.compile(r"""=\s*["']?$""")
_JS_CALL = re.compile(r"[\w$.]+\(")


@dataclass(frozen=True)
class LegacyFilterCheck:
    """Result for one stored document."""

    legacy: bool
    held: bool
    marker_count: int = 0
    explained_count: int = 0
    recorded_attempts: int | None = None
    recorded_level: str = ""
    # Text around markers that were not explained, as stored.
    excerpts: tuple[str, ...] = ()
    # Why it is held, in plain words, for the operator.
    reasons: tuple[str, ...] = ()


NOT_LEGACY = LegacyFilterCheck(legacy=False, held=False)


def is_legacy_document(metadata: Mapping[str, object] | None) -> bool:
    """Flagged by the 0.1.0 phrase filter, with no category list from a later version."""
    meta = metadata or {}
    detected = str(meta.get("prompt_injection_detected", "")).strip().lower() == "true"
    return detected and _CATEGORIES_KEY not in meta


def check_legacy_document(text: str, metadata: Mapping[str, object] | None) -> LegacyFilterCheck:
    """Classify a stored document. Pure: reads nothing else and writes nothing."""
    if not is_legacy_document(metadata):
        return NOT_LEGACY
    meta = metadata or {}
    text = text or ""
    positions = [m.start() for m in re.finditer(re.escape(MARKER), text)]
    kinds = [_explain(text, pos) for pos in positions]

    reasons: list[str] = []
    excerpts: list[str] = []
    unexplained = [pos for pos, kind in zip(positions, kinds) if kind is None]
    lines_seen: set[int] = set()
    for pos in unexplained:
        # One excerpt per line: it already shows every marker near the first.
        line_start = text.rfind("\n", 0, pos) + 1
        if line_start in lines_seen or len(excerpts) >= _MAX_EXCERPTS:
            continue
        lines_seen.add(line_start)
        excerpt = _excerpt(text, pos)
        if excerpt not in excerpts:
            excerpts.append(excerpt)
    if unexplained:
        reasons.append(f"{len(unexplained)} of {len(positions)} markers are not explained by a technical pattern")

    recorded_attempts = _parse_count(meta.get("prompt_injection_attempts"))
    if recorded_attempts is None:
        reasons.append("the recorded match count is missing or unreadable")
    elif len(positions) < recorded_attempts:
        reasons.append(f"0.1.0 recorded {recorded_attempts} matches and {len(positions)} markers remain")

    recorded_level = str(meta.get("prompt_injection_threat_level", "")).strip().lower()
    explained_levels = [_LEVELS.index(_KIND_LEVEL[kind]) for kind in kinds if kind is not None]
    if recorded_level not in _LEVELS:
        reasons.append("the recorded threat level is missing or unreadable")
    elif _LEVELS.index(recorded_level) > max(explained_levels, default=0):
        reasons.append(f"0.1.0 recorded threat level {recorded_level}, higher than the explained markers")

    return LegacyFilterCheck(
        legacy=True,
        held=bool(reasons),
        marker_count=len(positions),
        explained_count=len(positions) - len(unexplained),
        recorded_attempts=recorded_attempts,
        recorded_level=recorded_level,
        excerpts=tuple(excerpts),
        reasons=tuple(reasons),
    )


def _parse_count(value: object) -> int | None:
    try:
        count = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return count if count >= 0 else None


def _paragraph(text: str, pos: int) -> tuple[int, int]:
    start = text.rfind("\n\n", 0, pos)
    end = text.find("\n\n", pos)
    return (0 if start < 0 else start + 2), (len(text) if end < 0 else end)


def _explain(text: str, pos: int) -> str | None:
    """The kind of 0.1.0 pattern that can be the only source of this marker, or None."""
    end = pos + len(MARKER)
    if _is_call(text, pos) or _is_go_import_block(text, pos):
        return "call"
    if _is_markup(text, pos):
        return "markup"
    if _URL_QUERY.match(text, end):
        return "url_query"
    if _is_fetch_command(text, end):
        return "fetch_command"
    return None


def _is_call(text: str, pos: int) -> bool:
    end = pos + len(MARKER)
    if not (text.startswith(MARKER, end) or _CALL_ARGUMENT_START.match(text, end)):
        return False
    # A string argument starts with a quote and its text: '"[FILTERED]" and'
    # is a removed phrase that was in quotes.
    if text[end:end + 1] in {'"', "'", "`"} and not text[end + 1:end + 2].strip():
        return False
    para_start, para_end = _paragraph(text, pos)
    line_end = text.find("\n", end)
    line_end = len(text) if line_end < 0 else line_end
    # Markers count as openers: one that is a call took a "(".
    stack: list[tuple[int, bool]] = []
    enclosing: list[int] = []
    closed = False
    i = para_start
    while i < para_end:
        if text.startswith(MARKER, i):
            if i == pos:
                enclosing = [p for p, is_marker in stack if not is_marker]
            stack.append((i, True))
            i += len(MARKER)
            continue
        char = text[i]
        if char == "(":
            stack.append((i, False))
        elif char == ")" and stack:
            # The ")" must be on the marker's line, so a list item such as
            # "2)" further down cannot close it.
            if stack.pop()[0] == pos and i < line_end:
                closed = True
        i += 1
    if not closed:
        return False
    # "([FILTERED])" is a removed phrase in parentheses, not a call: the ")"
    # closes a "(" that was open before the marker.
    still_open = {p for p, _ in stack}
    return not any(p in still_open for p in enclosing)


def _is_go_import_block(text: str, pos: int) -> bool:
    line_start = text.rfind("\n", 0, pos) + 1
    if text[line_start:pos].strip():
        return False
    match = _GO_IMPORT_BLOCK.match(text, pos + len(MARKER))
    return bool(match and '"' in match.group("specs"))


def _is_markup(text: str, pos: int) -> bool:
    end = pos + len(MARKER)
    line_start = text.rfind("\n", 0, pos) + 1
    before = text[line_start:pos]
    # <script>: its closing tag follows, with no other tag or marker between.
    next_marker = text.find(MARKER, end)
    _, para_end = _paragraph(text, pos)
    limit = para_end if next_marker < 0 else min(para_end, next_marker)
    script_end = _SCRIPT_END.search(text, end, limit)
    if script_end and not _TAG_LIKE.search(text, end, script_end.start()):
        return True
    # javascript: as an attribute value.
    if _ATTRIBUTE_VALUE_START.search(before) and _JS_CALL.match(text, end):
        return True
    # onclick= / onerror=: inside an open tag, the attribute value follows.
    return bool(_OPEN_TAG_BEFORE.search(before) and text[end:end + 1] in {'"', "'", "{"})


def _is_fetch_command(text: str, end: int) -> bool:
    match = _FETCH_TARGET.match(text, end)
    if match:
        if not match.group().startswith("-"):
            return True
        # An option alone is not enough: prose uses a hyphen as a dash, as in
        # "[FILTERED]-I repeat". It counts only when the command's target, a
        # URL, a variable or another marker, is further along the same line.
        line_end = text.find("\n", end)
        line_end = len(text) if line_end < 0 else line_end
        return bool(_FETCH_LINE_TARGET.search(text, match.end(), line_end))
    # curl "https://host/path?key=value": the URL became a marker of its own.
    quote = 1 if text[end:end + 1] in {'"', "'"} else 0
    target = end + quote
    return text.startswith(MARKER, target) and bool(_URL_QUERY.match(text, target + len(MARKER)))


def _excerpt(text: str, pos: int) -> str:
    line_start = text.rfind("\n", 0, pos) + 1
    line_end = text.find("\n", pos)
    line_end = len(text) if line_end < 0 else line_end
    start = max(line_start, pos - _EXCERPT_CONTEXT)
    stop = min(line_end, pos + len(MARKER) + _EXCERPT_CONTEXT)
    # End at a space, not inside a word: redaction recognises whole values,
    # and half an address or number would pass it.
    while start > line_start and not text[start - 1].isspace() and pos - start < 2 * _EXCERPT_CONTEXT:
        start -= 1
    while stop < line_end and not text[stop].isspace() and stop - pos < 2 * _EXCERPT_CONTEXT + len(MARKER):
        stop += 1
    excerpt = " ".join(text[start:stop].split())
    return f"{'…' if start > line_start else ''}{excerpt}{'…' if stop < line_end else ''}"


__all__ = [
    "LEGACY_FILTER_NAME",
    "LEGACY_FILTER_VERSION",
    "LegacyFilterCheck",
    "MARKER",
    "NOT_LEGACY",
    "check_legacy_document",
    "is_legacy_document",
]

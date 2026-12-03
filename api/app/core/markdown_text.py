"""Remove Markdown markup from an uploaded .md file before its text is stored.

Only markup is removed. That means a heading marker, a quote marker or a
bullet at the start of a line, the backticks of a code fence or a code span,
and the stars around emphasised text. The same characters stay where they are
part of the text, so "C#", "5 * 3", "a*b", a "> " in the middle of a sentence
and a "# comment" inside a code block all come through as written.

The function only deletes characters. Each one it deletes is a "#", "*",
backtick or ">", or the "- " of a bullet, which are the characters the old
version deleted everywhere. Whitespace is never removed, so "# Title" becomes
" Title" as it did before. A "~~~" fence line is kept as written for the same
reason, though the code inside it is still left alone.

It works one line at a time and does not try to be a full CommonMark parser.
When it is not sure a character is markup, it keeps it.
"""

from __future__ import annotations

import re
import string
import unicodedata
from bisect import bisect_right

_ASCII_PUNCTUATION = frozenset(string.punctuation)
_FENCE_OPEN = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^#{1,6}(?=[ \t]|$)")
_STAR_BREAK = re.compile(r"(?:\*[ \t]*){3,}")
_DASH_BREAK = re.compile(r"(?:-[ \t]*){3,}")
_ORDERED_ITEM = re.compile(r"^[ \t]*\d{1,9}[.)](?:[ \t]|$)")
_PLUS_ITEM = re.compile(r"^[ \t]*\+(?:[ \t]|$)")
# Deeper nesting than this is left as written, so one long line stays linear.
_MAX_LINE_MARKERS = 16


def strip_markdown(text: str) -> str:
    """Return ``text`` with its Markdown markup removed and everything else kept."""
    out: list[str] = []
    fence: tuple[str, int, int] | None = None  # (fence char, length, quote depth)
    in_math_block = False
    in_indented_code = False
    in_list = False
    prev_blank = True

    for line in text.split("\n"):
        body, cr = (line[:-1], "\r") if line.endswith("\r") else (line, "")

        if fence is not None:
            prefix, rest = _strip_quote_markers(body, fence[2])
            if _closes_fence(rest, fence):
                rest = rest.replace("`", "")
                fence = None
            out.append(prefix + rest + cr)
            continue

        if not body.strip():
            prev_blank = True
            out.append(line)
            continue

        indent = _indent_width(body)
        if in_math_block or body.strip() == "$$":
            if body.strip() == "$$":
                in_math_block = not in_math_block
            out.append(line)
            prev_blank = False
            continue

        if indent >= 4 and not in_list and (prev_blank or in_indented_code):
            in_indented_code = True
            prev_blank = False
            out.append(line)
            continue
        in_indented_code = False

        if prev_blank and indent == 0:
            in_list = False
        stripped, fence, is_list_item = _strip_line(body, in_list)
        if is_list_item or _ORDERED_ITEM.match(body) or _PLUS_ITEM.match(body):
            in_list = True
        out.append(stripped + cr)
        prev_blank = False

    return "\n".join(out)


def _indent_width(text: str) -> int:
    width = 0
    for char in text:
        if char == " ":
            width += 1
        elif char == "\t":
            width += 4 - width % 4
        else:
            break
    return width


def _strip_quote_markers(body: str, depth: int) -> tuple[str, str]:
    """Drop up to ``depth`` leading quote markers; return (kept prefix, rest)."""
    kept: list[str] = []
    i = 0
    for _ in range(depth):
        j = i
        while j < len(body) and body[j] in " \t":
            j += 1
        if j >= len(body) or body[j] != ">" or _indent_width(body[i:j]) > 3:
            break
        kept.append(body[i:j])
        i = j + 1
    return "".join(kept), body[i:]


def _closes_fence(rest: str, fence: tuple[str, int, int]) -> bool:
    char, length, _ = fence
    candidate = rest.strip(" \t")
    return len(candidate) >= length and candidate == char * len(candidate)


def _strip_line(body: str, in_list: bool) -> tuple[str, tuple[str, int, int] | None, bool]:
    """Remove line-start markers, then inline markup.

    Returns the new line, the fence it opens (if any) and whether it was a
    bullet item.
    """
    kept: list[str] = []
    i = 0
    depth = 0
    is_list_item = False
    for _ in range(_MAX_LINE_MARKERS):
        j = i
        while j < len(body) and body[j] in " \t":
            j += 1
        lead = body[i:j]
        rest = body[j:]
        near = _indent_width(lead) <= 3

        if _STAR_BREAK.fullmatch(rest):
            kept.append(lead + rest.replace("*", ""))
            return "".join(kept), None, is_list_item
        if _DASH_BREAK.fullmatch(rest):
            kept.append(lead + rest)
            return "".join(kept), None, is_list_item

        if rest.startswith(">") and (near or in_list or is_list_item):
            kept.append(lead)
            i = j + 1
            depth += 1
            continue
        if rest.startswith("- "):
            kept.append(lead)
            i = j + 2
            is_list_item = True
            continue
        if rest[:1] == "*" and (len(rest) == 1 or rest[1] in " \t"):
            kept.append(lead)
            i = j + 1
            is_list_item = True
            continue
        break

    rest = body[i:]
    match = _FENCE_OPEN.match(rest)
    if (
        match
        and (_indent_width(match.group(1)) <= 3 or in_list)
        and not (match.group(2)[0] == "`" and "`" in match.group(3))
    ):
        marker = match.group(2)
        line = rest.replace("`", "") if marker[0] == "`" else rest
        kept.append(line)
        return "".join(kept), (marker[0], len(marker), depth), is_list_item

    lead_len = len(rest) - len(rest.lstrip(" \t"))
    heading = _HEADING.match(rest[lead_len:]) if _indent_width(rest[:lead_len]) <= 3 else None
    if heading:
        kept.append(rest[:lead_len])
        content = rest[lead_len + heading.end():]
        kept.append(_strip_inline(_drop_closing_hashes(content)))
        return "".join(kept), None, is_list_item

    kept.append(_strip_inline(rest))
    return "".join(kept), None, is_list_item


def _drop_closing_hashes(content: str) -> str:
    """Drop the optional closing "#" run of a heading, as in "## Title ##"."""
    end = len(content.rstrip(" \t"))
    start = end
    while start > 0 and content[start - 1] == "#":
        start -= 1
    if start == end or (start > 0 and content[start - 1] not in " \t"):
        return content
    if start == 0:
        return content[end:]
    return content[:start] + content[end:]


def _is_punctuation(char: str) -> bool:
    return unicodedata.category(char)[0] in "PS"


def _run_length(text: str, start: int, char: str) -> int:
    end = start
    while end < len(text) and text[end] == char:
        end += 1
    return end - start


def _backtick_runs(text: str) -> dict[int, list[int]]:
    """Start positions of every backtick run, grouped by run length."""
    runs: dict[int, list[int]] = {}
    i = text.find("`")
    while i != -1:
        length = _run_length(text, i, "`")
        runs.setdefault(length, []).append(i)
        i = text.find("`", i + length)
    return runs


def _math_closers(text: str) -> list[int]:
    """Positions of each "$" that can close inline math."""
    return [
        j
        for j, char in enumerate(text)
        if char == "$"
        and j > 0
        and text[j - 1] != "\\"
        and not text[j - 1].isspace()
        and not text[j + 1 : j + 2].isdigit()
    ]


def _find_math_end(text: str, start: int, closers: list[int]) -> int:
    """End index of a ``$...$`` or ``$$...$$`` span starting at ``start``, or -1."""
    if text.startswith("$$", start):
        end = text.find("$$", start + 2)
        return end + 2 if end != -1 else -1
    if start + 1 >= len(text) or text[start + 1].isspace() or text[start + 1] == "$":
        return -1
    k = bisect_right(closers, start + 1)
    return closers[k] + 1 if k < len(closers) else -1


def _strip_inline(text: str) -> str:
    """Drop code-span backticks and emphasis stars; keep everything else."""
    pieces: list[str] = []
    runs: list[list[int]] = []  # [first piece index, length, can_open, can_close, open left, close left]
    backtick_runs = _backtick_runs(text) if "`" in text else {}
    math_closers = _math_closers(text) if "$" in text else []
    i = 0
    n = len(text)
    while i < n:
        char = text[i]
        if char == "\\" and i + 1 < n and text[i + 1] in _ASCII_PUNCTUATION:
            pieces.append(text[i : i + 2])
            i += 2
            continue
        if char == "`":
            length = _run_length(text, i, "`")
            starts = backtick_runs.get(length, [])
            k = bisect_right(starts, i)
            end = starts[k] if k < len(starts) else -1
            if end == -1:
                pieces.append(text[i : i + length])
                i += length
            else:
                pieces.append(text[i + length : end])
                i = end + length
            continue
        if char == "$":
            end = _find_math_end(text, i, math_closers)
            if end == -1:
                pieces.append(char)
                i += 1
            else:
                pieces.append(text[i:end])
                i = end
            continue
        if char == "*":
            length = _run_length(text, i, "*")
            before = text[i - 1] if i > 0 else " "
            after = text[i + length] if i + length < n else " "
            can_open = not after.isspace() and (before.isspace() or _is_punctuation(before))
            can_close = not before.isspace() and (after.isspace() or _is_punctuation(after))
            runs.append([len(pieces), length, can_open, can_close, length, length])
            pieces.extend("*" * length)
            i += length
            continue
        pieces.append(char)
        i += 1

    _match_emphasis(pieces, runs)
    return "".join(pieces)


def _match_emphasis(pieces: list[str], runs: list[list[int]]) -> None:
    """Blank out star delimiters that open and close emphasis around a word."""
    alnum_before = [0]
    for piece in pieces:
        alnum_before.append(alnum_before[-1] + any(ch.isalnum() for ch in piece))
    openers: list[list[int]] = []
    for run in runs:
        first, length, can_open, can_close = run[0], run[1], run[2], run[3]
        while can_close and run[5] > 0 and openers:
            opener = openers[-1]
            inner_start = opener[0] + opener[4]
            inner_end = first + (length - run[5])
            if alnum_before[inner_end] == alnum_before[inner_start]:
                break
            used = min(opener[4], run[5])
            for k in range(inner_start - used, inner_start):
                pieces[k] = ""
            for k in range(inner_end, inner_end + used):
                pieces[k] = ""
            opener[4] -= used
            run[5] -= used
            if opener[4] == 0:
                openers.pop()
        if can_open and run[5] == length:
            openers.append(run)

"""Remove Markdown markup from an uploaded .md file before its text is stored.

Only markup is removed. That means a heading marker, a quote marker or a
bullet at the start of a line, the backticks of a code fence or a code span,
and the stars around emphasised text. The same characters stay where they are
part of the text, so "C#", "5 * 3", "a*b", a "> " in the middle of a sentence
and a "# comment" inside a code block all come through as written.

The function only deletes characters. Each one it deletes is a "#", "*",
backtick or ">", or the "- " of a bullet, which are the characters the old
version deleted everywhere. No other whitespace is removed, so "# Title"
becomes " Title" as it did before. A "~~~" fence line is kept as written for
the same reason, though the code inside it is still left alone.

It reads the file one line at a time and is not a full CommonMark parser.
When it is not sure a character is markup, it keeps it. Markup left in the
text is harmless. Text taken out of a code block is the bug this replaced.
"""

from __future__ import annotations

import io
import re
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass

MARKDOWN_EXTRACTION_METHOD = "markdown_decode"
_NO_HASH_HEADING_METHODS = frozenset({
    MARKDOWN_EXTRACTION_METHOD,
    "docx_native",
    "xlsx_native",
    "pptx_native",
    "eml_native",
    "html_native",
})

_FENCE_OPEN = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^#{1,6}(?=[ \t]|$)")
_ORDERED_ITEM = re.compile(r"^\d{1,9}[.)](?:[ \t]|$)")
_PLUS_ITEM = re.compile(r"^\+(?:[ \t]|$)")
_HTML_BLOCK = re.compile(r"^<(?:!|/?[A-Za-z][A-Za-z0-9-]*(?:[ \t/>]|$))")
# An HTML block that runs to its closing tag, blank lines included.
_RAW_HTML_OPEN = re.compile(r"<(pre|script|style|textarea)(?:[ \t>]|$)")
_LINE_END = re.compile(r"\r\n|\n|\r")
# What the inline pass stops at: a backslash escape, a backtick run, a star
# run, a "$", an HTML tag or autolink, and a link destination, which may hold
# one pair of brackets as in "](https://example.org/a_(b))".
_INLINE_TOKEN = re.compile(
    r"\\[!-/:-@\[-`{-~]|`+|\*+|\$|<[A-Za-z/!?][^<>\n]*>|\]\((?:[^()\s]|\([^()\s]*\))*\)"
)
# Deeper nesting than this is left as written, so one long line stays linear.
_MAX_LINE_MARKERS = 16
# The inline pass holds a few small objects for each star and backtick it
# reads. It reads at most this many characters at a time, so a hostile file
# cannot make it hold them for the whole file. A paragraph or a line longer
# than this keeps its stars and backticks.
_MAX_INLINE_CHARS = 256 * 1024
# Emphasis opens before a word and closes after one. A star next to anything
# else, as in "(*)", "*.py" or "SELECT *, COUNT(*)", is text.
_OPENS_BEFORE = frozenset("_\"'([{<$`~\\")
_CLOSES_AFTER = frozenset("_\"')]}>$`~.!?:;,%")

_BLANK, _PARAGRAPH, _CODE, _OTHER = range(4)


def is_markdown_upload(metadata: Mapping[str, object] | None) -> bool:
    """True for a document whose text came from ``strip_markdown``."""
    return bool(metadata) and metadata.get("extraction_method") == MARKDOWN_EXTRACTION_METHOD


def uses_hash_headings(metadata: Mapping[str, object] | None) -> bool:
    """True only when ``# `` lines in the extracted text can represent real headings."""
    if not metadata:
        return True
    return metadata.get("extraction_method") not in _NO_HASH_HEADING_METHODS


def without_markup_characters(text: str) -> str:
    """Remove every "#", "*", backtick, ">" and "- ", wherever they are.

    This is what a Markdown upload was stored as before ``strip_markdown``.
    It damages the text, so nothing stores it now. Screening reads it beside
    the stored text of a Markdown upload, so a marker kept in the text cannot
    hide a phrase that the old text would have shown. For any input,
    ``without_markup_characters(strip_markdown(x))`` equals
    ``without_markup_characters(x)``.
    """
    for token in ("#", "*", "`", ">", "- ", "* "):
        text = text.replace(token, "")
    return text


def strip_markdown(text: str) -> str:
    """Return ``text`` with its Markdown markup removed and everything else kept."""
    extractor = _Extractor()
    start = 0
    for ending in _LINE_END.finditer(text):
        extractor.feed(text[start : ending.start()], ending.group())
        start = ending.end()
    extractor.feed(text[start:], "")
    extractor.flush()
    return extractor.out.getvalue()


@dataclass
class _Fence:
    char: str
    length: int
    quote_depth: int
    list_indent: int


class _Extractor:
    def __init__(self) -> None:
        # The output is written as it is read, so memory does not grow with
        # the number of lines.
        self.out = io.StringIO()
        # Lines of the paragraph being read: (kept prefix, text, line ending).
        self.paragraph: list[tuple[str, str, str]] = []
        self.paragraph_chars = 0
        self.paragraph_depth = 0
        # True while the rest of a paragraph too long for the inline pass is read.
        self.overflow = False
        self.fence: _Fence | None = None
        self.in_math = False
        self.math_depth = 0
        self.in_html = False
        # The text that ends a "<pre>" block or an HTML comment, while one is open.
        self.html_end: str | None = None
        # Column where the text of the current list item starts, or None outside a list.
        self.list_indent: int | None = None
        self.previous = _BLANK

    def feed(self, body: str, cr: str) -> None:
        """Read one line. ``cr`` is its line ending, kept as written."""
        if self.fence is not None and self._feed_fenced(body, cr):
            return

        if self.html_end is not None:
            if self.html_end in body.lower():
                self.html_end = None
            self._literal(body + cr, _OTHER)
            return

        if not body.strip():
            self.flush()
            self.out.write(body + cr)
            self.previous = _BLANK
            self.in_html = False
            return

        if self.in_math:
            kept, rest, depth = _strip_quote_markers(body, self.math_depth)
            if depth == self.math_depth:
                if rest.strip() == "$$":
                    self.in_math = False
                self._literal(kept + rest + cr, _OTHER)
                return
            # The quote the math was in has ended, and the math with it.
            self.in_math = False

        indent = _indent_width(body)
        if self.list_indent is not None and indent < self.list_indent and self.previous != _PARAGRAPH:
            # Not indented far enough to belong to the list item.
            self.list_indent = indent or None
        base = self.list_indent or 0

        # Indented code. It cannot interrupt a paragraph.
        if indent >= base + 4 and self.previous != _PARAGRAPH:
            self._literal(body + cr, _CODE)
            return

        kept, rest, depth, bullet = self._strip_line_markers(body, base)
        if rest is None:  # a thematic break
            self._literal(kept + cr, _OTHER)
            return
        if depth and not bullet and not rest.strip():
            # A quote marker with nothing after it is a blank line of the quote.
            self.flush()
            self.out.write(kept + rest + cr)
            self.previous = _BLANK
            self.in_html = False
            return
        if depth and not bullet and _indent_width(rest) >= 5 and self.previous != _PARAGRAPH:
            self._literal(kept + rest + cr, _CODE)
            return

        if rest.strip() == "$$":
            self.in_math = True
            self.math_depth = depth
            self._literal(kept + rest + cr, _OTHER)
            return

        if self.in_html or (not bullet and _HTML_BLOCK.match(rest.lstrip(" \t"))):
            raw, self.html_end = _raw_html_end(rest)
            self.in_html = not raw
            self._literal(kept + rest + cr, _OTHER)
            return

        lead_len = len(rest) - len(rest.lstrip(" \t"))
        # A fence can open on the line of an ordered item, as in "1. ```".
        item_end = 0
        if not bullet:
            item = _ORDERED_ITEM.match(rest[lead_len:]) or _PLUS_ITEM.match(rest[lead_len:])
            if item and (_indent_width(rest[:lead_len]) <= 3 or self.list_indent is not None):
                item_end = lead_len + item.end()
        match = _FENCE_OPEN.match(rest[item_end:])
        if match and not (match.group(2)[0] == "`" and "`" in match.group(3)):
            marker = match.group(2)
            code = rest[item_end:].replace("`", "") if marker[0] == "`" else rest[item_end:]
            if item_end:
                start = len(body) - len(rest)
                self.list_indent = _indent_width(body[: start + item_end])
                self.fence = _Fence(marker[0], len(marker), depth, _width(body[start : start + item_end]))
                self._literal(kept + rest[:item_end] + code + cr, _OTHER)
                return
            fence_column = _indent_width(body[: len(body) - len(rest)] + match.group(1))
            if self.list_indent is not None and not bullet and fence_column < self.list_indent:
                self.list_indent = None
            if _indent_width(match.group(1)) <= 3 or self.list_indent is not None:
                self.fence = _Fence(marker[0], len(marker), depth, self.list_indent or 0)
                self._literal(kept + code + cr, _OTHER)
                return

        heading = _HEADING.match(rest[lead_len:]) if _indent_width(rest[:lead_len]) <= 3 else None
        if heading:
            content = rest[lead_len + heading.end() :]
            self._literal(
                kept + rest[:lead_len] + _strip_inline(_drop_closing_hashes(content)) + cr,
                _OTHER,
            )
            return

        if item_end:
            bullet = True
            self.list_indent = _indent_width(body[: len(body) - len(rest) + item_end])

        # Emphasis and code spans can run over the lines of one paragraph,
        # but not from one list item or quote into the next.
        if bullet or (depth and depth != self.paragraph_depth):
            self.flush()
        size = len(kept) + len(rest) + len(cr)
        if self.overflow or (self.paragraph and self.paragraph_chars + size > _MAX_INLINE_CHARS):
            # The paragraph is too long to read in one piece, and a code span
            # or emphasis could cross any place it was cut. So all of it is
            # written as it is, with only its line markers removed.
            paragraph_depth = self.paragraph_depth
            self.flush(as_written=True)
            self.paragraph_depth = depth or paragraph_depth
            self.out.write(kept + rest + cr)
            self.previous = _PARAGRAPH
            return
        self.paragraph_depth = depth or self.paragraph_depth
        self.paragraph.append((kept, rest, cr))
        self.paragraph_chars += size
        self.previous = _PARAGRAPH

    def flush(self, as_written: bool = False) -> None:
        """Write the paragraph read so far. The inline pass runs over it unless ``as_written``."""
        self.overflow = as_written
        paragraph, self.paragraph = self.paragraph, []
        self.paragraph_chars = 0
        self.paragraph_depth = 0
        if not paragraph:
            return
        texts = [text for _, text, _ in paragraph]
        stripped = texts if as_written else _strip_inline("\n".join(texts)).split("\n")
        if len(stripped) != len(texts):  # the inline pass never removes a newline
            stripped = texts
        for (kept, _, cr), text in zip(paragraph, stripped):
            self.out.write(kept + text + cr)

    def _literal(self, text: str, kind: int) -> None:
        self.flush()
        self.out.write(text)
        self.previous = kind

    def _feed_fenced(self, body: str, cr: str) -> bool:
        """Handle a line while a fence is open. False means the fence ended before it."""
        fence = self.fence
        assert fence is not None
        kept, rest, depth = _strip_quote_markers(body, fence.quote_depth, fence.list_indent + 3)
        if depth < fence.quote_depth:
            # The quote the fence was in has ended, and the fence with it.
            self.fence = None
            return False
        if fence.list_indent and not depth and rest.strip() and _indent_width(rest) < fence.list_indent:
            # So has the list item it was in.
            self.fence = None
            return False
        if _closes_fence(rest, fence):
            if fence.char == "`":
                rest = rest.replace("`", "")
            self.fence = None
        self._literal(kept + rest + cr, _OTHER)
        return True

    def _strip_line_markers(self, body: str, base: int) -> tuple[str, str | None, int, bool]:
        """Remove quote markers and bullets from the start of a line.

        Returns the kept prefix, the rest of the line, the quote depth and
        whether the line is a bullet item. The rest is None for a thematic
        break, which is returned whole in the prefix.
        """
        kept: list[str] = []
        i = 0
        depth = 0
        bullet = False
        for _ in range(_MAX_LINE_MARKERS):
            j = i
            while j < len(body) and body[j] in " \t":
                j += 1
            lead = body[i:j]
            rest = body[j:]
            near = _indent_width(lead) <= (base + 3 if i == 0 else 3)
            in_list = bullet or self.list_indent is not None

            if (near or in_list) and _is_break(rest, "*"):
                kept.append(lead + rest.replace("*", ""))
                return "".join(kept), None, depth, bullet
            if (near or in_list) and _is_break(rest, "-"):
                kept.append(lead + rest)
                return "".join(kept), None, depth, bullet

            if rest.startswith(">") and (near or in_list):
                kept.append(lead)
                i = j + 1
                depth += 1
                continue
            is_dash = rest.startswith("- ")
            is_star = rest[:1] == "*" and (len(rest) == 1 or rest[1] in " \t")
            if (is_dash or is_star) and (near or in_list):
                kept.append(lead)
                i = j + (2 if is_dash else 1)
                bullet = True
                self.list_indent = _indent_width(body[:j]) + 2
                continue
            break
        return "".join(kept), body[i:], depth, bullet


def _is_break(rest: str, char: str) -> bool:
    """True for a thematic break: three or more of ``char`` and nothing else but spaces."""
    return rest.startswith(char) and not rest.strip(char + " \t") and rest.count(char) >= 3


def _raw_html_end(rest: str) -> tuple[bool, str | None]:
    """Whether ``rest`` opens an HTML block that runs to a closing tag, and the tag if it is still open."""
    opened = rest.lstrip(" \t").lower()
    if opened.startswith("<!--"):
        end, after = "-->", 4
    else:
        tag = _RAW_HTML_OPEN.match(opened)
        if tag is None:
            return False, None
        end, after = "</" + tag.group(1) + ">", tag.end()
    return True, None if end in opened[after:] else end


def _width(text: str) -> int:
    """Number of columns ``text`` takes, with tabs every four."""
    width = 0
    for char in text:
        width += 4 - width % 4 if char == "\t" else 1
    return width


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


def _strip_quote_markers(body: str, limit: int, first_indent: int = 3) -> tuple[str, str, int]:
    """Drop up to ``limit`` leading quote markers; return (kept prefix, rest, markers dropped)."""
    kept: list[str] = []
    i = 0
    depth = 0
    for _ in range(limit):
        j = i
        while j < len(body) and body[j] in " \t":
            j += 1
        allowed = first_indent if depth == 0 else 3
        if j >= len(body) or body[j] != ">" or _indent_width(body[i:j]) > allowed:
            break
        kept.append(body[i:j])
        i = j + 1
        depth += 1
    return "".join(kept), body[i:], depth


def _closes_fence(rest: str, fence: _Fence) -> bool:
    candidate = rest.strip(" \t")
    # After a quote marker the indent is counted from the marker, and one
    # space of it belongs to the marker.
    limit = 4 if fence.quote_depth else fence.list_indent + 3
    return (
        _indent_width(rest) <= limit
        and len(candidate) >= fence.length
        and candidate == fence.char * len(candidate)
    )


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


@dataclass
class _StarRun:
    piece: int  # index of this run in the list of pieces
    length: int
    left: int  # stars not yet used as emphasis
    can_open: bool
    can_close: bool


def _strip_inline(text: str) -> str:
    """Drop code-span backticks and emphasis stars; keep everything else.

    ``text`` is one paragraph and may hold several lines.
    """
    if ("*" not in text and "`" not in text) or len(text) > _MAX_INLINE_CHARS:
        return text
    pieces: list[str] = []
    runs: list[_StarRun] = []
    backtick_runs = _backtick_runs(text) if "`" in text else {}
    math_closers = _math_closers(text) if "$" in text else []
    i = 0
    n = len(text)
    while i < n:
        token = _INLINE_TOKEN.search(text, i)
        if token is None:
            pieces.append(text[i:])
            break
        start = token.start()
        if start > i:
            pieces.append(text[i:start])
        char = text[start]
        if char == "`":
            length = token.end() - start
            starts = backtick_runs.get(length, [])
            k = bisect_right(starts, start)
            if k < len(starts):
                pieces.append(text[start + length : starts[k]])
                i = starts[k] + length
            else:
                pieces.append(token.group())
                i = token.end()
        elif char == "$":
            end = _find_math_end(text, start, math_closers)
            pieces.append(text[start:end] if end != -1 else char)
            i = end if end != -1 else start + 1
        elif char == "*":
            length = token.end() - start
            before = text[start - 1] if start > 0 else " "
            after = text[token.end()] if token.end() < n else " "
            runs.append(
                _StarRun(
                    piece=len(pieces),
                    length=length,
                    left=length,
                    can_open=not before.isalnum() and before != "\\" and (after.isalnum() or after in _OPENS_BEFORE),
                    can_close=not after.isalnum() and (before.isalnum() or before in _CLOSES_AFTER),
                )
            )
            pieces.append(token.group())
            i = token.end()
        else:  # an escape, an HTML tag or a link destination, kept as written
            pieces.append(token.group())
            i = token.end()

    _match_emphasis(pieces, runs)
    return "".join(pieces)


def _match_emphasis(pieces: list[str], runs: list[_StarRun]) -> None:
    """Remove the star runs that open and close emphasis around a word."""
    if not runs:
        return
    # words_before[k] counts the pieces before k that hold a letter or digit.
    star_pieces = {run.piece for run in runs}
    words_before = [0]
    for index, piece in enumerate(pieces):
        has_word = index not in star_pieces and any(char.isalnum() for char in piece)
        words_before.append(words_before[-1] + has_word)

    openers: list[_StarRun] = []
    for run in runs:
        while run.can_close and run.left > 0 and openers:
            opener = openers[-1]
            if words_before[run.piece] == words_before[opener.piece + 1]:
                break  # nothing to emphasise between the two runs
            used = min(opener.left, run.left)
            opener.left -= used
            run.left -= used
            if opener.left == 0:
                openers.pop()
        if run.can_open and run.left == run.length:
            openers.append(run)
    for run in runs:
        pieces[run.piece] = "*" * run.left

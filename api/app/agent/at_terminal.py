"""``shelf held`` and ``shelf hold-file``: a person at a terminal looks at files that screening holds back, and decides about one.

These commands only exist at a terminal. They aren't in ``contract``, from which the help, the schema and the MCP tools are made.
"""

from __future__ import annotations

import os
import secrets
import sys
import termios
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TextIO

from ..shelves import findings
from ..shelves.reading import READY, WITHHELD
from ..shelves.release import Held, Looked, log_of, look_at, may_release, may_take_back, on, put, release, take_back
from ..shelves.store import Shelf, ShelfError
from .contract import FOUND, NOT_READY, NOTHING, AgentError, Command, Param
from .shelf_commands import find

_SHELF = Param("shelf", "The name of the shelf, or its folder.", positional=True, required=True)
COMMANDS: dict[str, Command] = {command.name: command for command in (
    Command(
        "held", "List the files that screening holds back, or look at one of them and decide.",
        "Without a file it lists them. With one it shows every sentence that holds it back and the text around it, and then asks "
        "whether you release this one file. It asks at this terminal and takes no answer from anywhere else.",
        "jr-autorag shelf held contracts 1a2b3c4d",
        (_SHELF, Param("file", "The letters in front of its name in the list, or its path.", positional=True))),
    Command(
        "hold-file", "Take back the release of a file.", "It is in no answer any more from then on.", "jr-autorag shelf hold-file contracts 1a2b3c4d",
        (_SHELF, Param("file", "The letters in front of its name in the list, or its path.", positional=True, required=True)), writes=True),
)}
_FOR_QUESTION = 5  # Rows of a screen that stay free for what is asked below the text.
_ENDED = {
    findings.CHANGED: "It was released, but the file has changed since.",
    findings.OTHER_TEXT: "It was released, but its text is not the same any more, for example because more of its pages were read.",
    findings.MORE: "It was released, but screening has found another sentence since.",
    findings.DAMAGED: "It was released, but what the shelf keeps of that decision is damaged.",
}


def signs(text: str) -> str:
    """The text with everything visible that could steer a terminal or hide something in it. Line breaks stay."""
    shown, marks = [], 0
    for sign in text.replace("\r\n", "\n").replace("\t", " "):
        kind = unicodedata.category(sign)
        marks = marks + 1 if kind[0] == "M" else 0
        hidden = sign != "\n" and (kind[0] == "C" or kind in ("Zl", "Zp")) or marks > 2 or "\ufe00" <= sign <= "\ufe0e" or "\U000e0100" <= sign <= "\U000e01ef"
        shown.append(f"<U+{ord(sign):04X}>" if hidden else sign)
    return "".join(shown)


def _rows(text: str, width: int) -> Iterator[str]:
    """Lines that surely fit, so that the terminal never begins one by itself."""
    for line in signs(text).split("\n"):
        row, used = "", 0
        for sign in line:
            wide = 2 if unicodedata.east_asian_width(sign) in "WFA" else 1
            if used + wide > width:
                yield row
                row, used = "", 0
            row, used = row + sign, used + wide
        yield row


class Terminal:
    """The terminal of this process itself, whatever its input and output were turned into."""

    def __init__(self) -> None:
        try:
            handle = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
        except OSError:
            raise AgentError(NOT_READY, "no_terminal", "There is no terminal here.", "Run this at a terminal.") from None
        self._out: TextIO = os.fdopen(handle, "w", encoding=sys.stdout.encoding or "utf-8", errors="backslashreplace")
        self._handle = handle
        self._rows = 0  # Since it last waited for the person.
        self.left = ""  # What comes behind this screen. While this says something, it waits whenever a screen is full.

    def close(self) -> None:
        self._out.close()

    @property
    def _size(self) -> tuple[int, int]:
        try:
            size = os.get_terminal_size(self._handle)
        except OSError:
            return 80, 24
        return max(25, size.columns or 80), max(_FOR_QUESTION + 2, size.lines or 24)

    def _print(self, line: str, rows: int = 1) -> None:
        if self.left and self._rows + rows > self._size[1] - _FOR_QUESTION:
            self.ask(f"\nPress Enter for more. {self.left}")
        self._rows += rows
        print(line, file=self._out, flush=True)

    def say(self, *lines: str) -> None:
        """What the app says."""
        for line in lines:
            line = " ".join(signs(line).split("\n"))
            self._print(line, 1 + max(0, len(line) - 1) // self._size[0])

    def show(self, parts: Iterable[tuple[bool, str]]) -> None:
        """What a file says. Each line has a sign in front of it that the file can't take away."""
        for found, text in parts:
            for row in _rows(text.strip("\n"), self._size[0] - 5):
                self._print(f"  {'>' if found else '|'} {row}")

    def ask(self, question: str) -> str:
        """What the person types from now on. Whatever was typed or sent before the question doesn't count."""
        self._rows = 0
        termios.tcflush(self._handle, termios.TCIFLUSH)
        print(question, end=" ", file=self._out, flush=True)
        typed = b""
        while not typed.endswith(b"\n") and (more := os.read(self._handle, 1024)):
            typed += more
        if not typed:
            print(file=self._out, flush=True)
        return typed.decode("utf-8", "replace").strip()


def run(action: str, args: dict[str, Any], data_dir: Path) -> int:
    terminal = Terminal()
    try:
        shelf = find([args["shelf"]], data_dir)[0]
        if action == "hold-file":
            return _take_back(terminal, shelf, args["file"])
        return _decide(terminal, shelf, args["file"]) if args.get("file") else _list(terminal, shelf)
    except AgentError as error:
        terminal.say(str(error), error.error["hint"])
        return error.exit_code
    except ShelfError as error:
        terminal.say(str(error), error.hint)
        return NOT_READY
    except OSError as error:
        terminal.say(f"That did not work: {error.strerror or error}.", "Look at the list to see how things stand.")
        return NOT_READY
    finally:
        terminal.close()


def _list(terminal: Terminal, shelf: Shelf) -> int:
    held, released = on(shelf)
    if not held and not released:
        terminal.say(f"The shelf {shelf.name} holds no file back.")
        return NOTHING
    terminal.say(f"Held back on the shelf {shelf.name}: {len(held)}. The lines with | are the names of the files.")
    for one in held:
        terminal.say("", f"{one.id[:12]}  {_why(one)}")
        terminal.show([(False, one.path)])
    if released:
        terminal.say("", f"Released by a person: {len(released)}.")
        for one in released:
            terminal.say("", f"{one.id[:12]}  " + (f"Released by {one.release['account']} on {one.release['at'][:10]}." if "mark" in one.release else
                                                   f"{_ENDED[findings.DAMAGED]} The next shelf update holds it back again."))
            terminal.show([(False, one.path)])
    name = _quoted(shelf)
    if held:
        terminal.say("", f"To look at one: jr-autorag shelf held {name} {held[0].id[:12]}")
    if released:
        terminal.say("", f"To take a release back: jr-autorag shelf hold-file {name} {released[0].id[:12]}")
    return FOUND


def _why(one: Held) -> str:
    if "mark" in one.release:
        return "It was released. The next shelf update puts it on the shelf."
    reason = "Its name reads like an order to an AI model." if one.by_name else "Something in it reads like an order to an AI model."
    return " ".join(filter(None, [_ENDED.get(one.release.get("ended", "")), reason]))


def _quoted(shelf: Shelf) -> str:
    return f'"{shelf.name}"' if " " in shelf.name else shelf.name


def _decide(terminal: Terminal, shelf: Shelf, name: str) -> int:
    looked = look_at(shelf, name, terminal.say)
    if looked.state != WITHHELD:
        terminal.say(f"The file could not be read: {looked.reason}. It stays held back." if looked.reason else
                     "Screening finds nothing in this file any more. The next shelf update puts it on the shelf.")
        return NOTHING
    _show(terminal, shelf, looked)
    if not looked.complete:
        terminal.left = ""
        terminal.say("", "Not all of what holds this file back can be shown, so it can't be released.")
        return NOTHING
    if not may_release(shelf):
        terminal.left = ""
        terminal.say("", "This account may not write to the shelf, so it can't release the file.")
        return NOT_READY
    terminal.say("", "Screening can miss things. If you don't know this file, open it and read it first.")
    code = str(1000 + secrets.randbelow(9000))
    terminal.left = ""
    if terminal.ask(f"\nTo release this one file as it is now, type {code}. Anything else leaves it held back:") != code:
        terminal.say("It stays held back.")
        return NOTHING
    release(shelf, looked)
    state = put(shelf, looked.facts, terminal.say)
    back = f"To take that back: jr-autorag shelf hold-file {_quoted(shelf)} {looked.facts['id'][:12]}"
    if not state:
        terminal.say("Released. An update is running. It puts the file on the shelf, or the next one does.", back)
    elif state == WITHHELD:
        terminal.say("The file was changed just now, so it is held back again. Look at it once more.")
        return NOTHING
    else:
        terminal.say("Released. Every answer from it says so." if state == READY else
                     "Released. It has no text that can be found yet. shelf status says why.", back)
    terminal.say(f"This is noted in {log_of(shelf)}.")
    return FOUND


def _show(terminal: Terminal, shelf: Shelf, looked: Looked) -> None:
    terminal.left = "This is its name."
    terminal.say("Screening holds this file back, because something in it reads like an order to an AI model.",
                 "All lines with | or > are from the file. > marks what was found. Nothing in them is from JR AutoRAG.", "", "Its name:")
    terminal.show([(False, looked.path)])
    for number, block in enumerate(looked.blocks, 1):
        terminal.left = f"This is place {number} of {len(looked.blocks)}."
        terminal.say("", f"Place {number} of {len(looked.blocks)}:")
        terminal.show(block)
    terminal.say("")
    if looked.phrases:
        terminal.say(f"On the shelf, {looked.phrases} phrases of its text are replaced by [FILTERED], as in every file.")
    if shelf.redacts:
        terminal.say("Personal data is masked here, as in every answer.")
    if looked.pictures:
        terminal.say(f"Its pages that are pictures were not read. {looked.pictures} If an update reads them later, the file is held back again.")


def _take_back(terminal: Terminal, shelf: Shelf, name: str) -> int:
    if not may_take_back(shelf):
        terminal.say("This account may not write to the shelf.")
        return NOT_READY
    facts, path, noted = take_back(shelf, name)
    terminal.say("This file is in no answer any more:")
    terminal.show([(False, path)])
    if not noted:
        terminal.say(f"This could not be noted in {log_of(shelf)}, so a line is missing there.")
    try:
        state = put(shelf, facts, terminal.say)
    except (ShelfError, OSError, ValueError):  # The last is from the index, for example on a full disk.
        state = ""
    if state and state != WITHHELD:
        terminal.say("Screening finds nothing in it any more, so it is on the shelf without a release.")
    elif not state:
        terminal.say("It is in the list of held files again after the next shelf update.")
    return FOUND

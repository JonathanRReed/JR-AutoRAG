"""``jr-autorag``: search, read, check and cite your documents from a terminal or from an agent."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from . import __version__
from .agent.client import Client, default_data_dir
from .agent.contract import BAD_INPUT, COMMANDS, EXIT_CODES, SHELF_COMMANDS, AgentError, Command, Param, describe, error_body, serialize
from .agent.show import as_text, one_line

if TYPE_CHECKING:
    from .agent.shelves import ShelfLayer

_STOPPED = 130


class _WrongUse(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _WrongUse(message)


def _add(parser: argparse.ArgumentParser, param: Param, *, optional: bool) -> None:
    shown = param.help.replace("%", "%%")
    if param.default not in (None, False):
        shown += f" Default: {param.default}."
    if param.positional:
        parser.add_argument(param.name, nargs=("+" if param.required else "*") if param.many else "?" if optional or not param.required else None, help=shown)
        return
    names = [*filter(None, [param.short]), param.flag]
    if param.kind == "boolean":
        parser.add_argument(*names, dest=param.name, action="store_true", default=None, help=shown)
        return
    if param.bare:
        parser.add_argument(*names, dest=param.name, help=shown, nargs="?", const=param.bare, choices=param.choices)
        return
    parser.add_argument(
        *names, dest=param.name, help=shown, action="append" if param.many else "store", choices=param.choices or None,
        type=int if param.kind == "integer" else str, metavar=None if param.choices else {"integer": "N", "date": "DAY"}.get(param.kind, "TEXT"))


def _for_people(argv: list[str]) -> dict[str, Command]:
    """What only a person at a terminal can do. Anywhere else these commands don't exist, and nothing names them."""
    if os.name == "nt" or "--json" in argv or "shelf" not in argv or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return {}
    from .agent.at_terminal import COMMANDS as FOR_PEOPLE

    return FOR_PEOPLE


def _parser(for_people: dict[str, Command]) -> argparse.ArgumentParser:
    codes = "\n".join(f"  {code}  {meaning}" for code, meaning in EXIT_CODES.items())
    names = "\n".join(f"  {command.name:<8}{command.summary}" for command in COMMANDS.values())
    parser = _Parser(
        prog="jr-autorag", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Search your own documents and quote them exactly. No language model is used, and nothing leaves this computer.\n\n"
                    f"{names}\n  schema  Everything above and below as JSON, to learn the tool in one read.\n"
                    "  mcp     The same commands as an MCP server on stdin and stdout.\n"
                    "  shelf   Make and update shelves: for large collections, one for each group of readers.",
        epilog="For Word, Excel and PowerPoint files already in your library, remove the library copy in the console "
               "and add the original again to use the latest reader.\n\n"
               f"Example:\n  {COMMANDS['search'].example}\n\nExit codes:\n{codes}\n\n"
               "JSON is written when the output does not go to a terminal. Messages go to stderr.",
        usage="jr-autorag [--data-dir FOLDER] [--json | --text] COMMAND ...")
    _add_shared(parser, top=True)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True, parser_class=_Parser, help=argparse.SUPPRESS)
    for command in COMMANDS.values():
        one = commands.add_parser(command.name, description=f"{command.summary}\n\n{command.help}", epilog=f"Example:\n  {command.example}",
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
        for param in command.params:
            _add(one, param, optional=command.name == "search")
        if command.name == "search":
            one.add_argument("--batch", action="store_true", help="Read questions from stdin, one per line: a text, or a JSON "
                             "object with question and any option above. Writes one JSON object per line, in the same order.")
        _add_shared(one)
    _add_shared(commands.add_parser("schema", description="All commands, options, codes and rules as JSON."))
    server = commands.add_parser("mcp", description="Run as an MCP server on stdin and stdout.")
    server.add_argument("--allow-index", action="store_true", help="Let agents add files as well. Without it they can only read.")
    _add_shared(server)
    shelf = commands.add_parser("shelf", description="Make shelves for large collections, and keep them up to date.",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(f"  {name:<12} {command.summary}" for name, command in {**SHELF_COMMANDS, **for_people}.items()))
    actions = shelf.add_subparsers(dest="action", metavar="ACTION", required=True, parser_class=_Parser, help=argparse.SUPPRESS)
    for name, command in {**SHELF_COMMANDS, **for_people}.items():
        one = actions.add_parser(name, description=f"{command.summary}\n\n{command.help}", epilog=f"Example:\n  {command.example}",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
        for param in command.params:
            _add(one, param, optional=False)
        _add_shared(one)
    return parser


def _add_shared(parser: argparse.ArgumentParser, *, top: bool = False) -> None:
    """These work in front of the command and behind it."""
    unset: Any = None if top else argparse.SUPPRESS
    parser.add_argument("--data-dir", metavar="FOLDER", default=unset, help="The data folder of the app. Default: JR_DATA_DIR, or the app's own.")
    # argparse replaces a list from in front of the command with the one behind it, so each has its own name.
    parser.add_argument("--shelf", metavar="NAME", dest="shelves_in_front" if top else "shelves_behind", action="append", default=[],
                        help="Ask this shelf: a name or a folder. Several times for several shelves, * for all.")
    form = parser.add_mutually_exclusive_group()
    form.add_argument("--json", dest="form", action="store_const", const="json", default=unset, help="Write JSON.")
    form.add_argument("--text", dest="form", action="store_const", const="text", default=unset, help="Write text for people.")


def _say(message: str) -> None:
    print(one_line(message), file=sys.stderr, flush=True)


def _write(body: str, as_json: bool) -> None:
    text = body if as_json else as_text(json.loads(body))
    sys.stdout.buffer.write(text.encode("utf-8", "replace") + b"\n")
    sys.stdout.buffer.flush()


def _arguments(command: Command, options: argparse.Namespace) -> dict[str, Any]:
    args = {param.name: value for param in command.params if (value := getattr(options, param.name)) not in (None, [])}
    if command.name == "index":
        args["paths"] = [os.path.abspath(os.path.expanduser(path)) for path in args["paths"]]
    if args.get("answer") == "-":
        args["answer"] = sys.stdin.buffer.read().decode("utf-8", "replace")
    return args


def _batch(client: Client | ShelfLayer, shared: dict[str, Any]) -> int:
    """Each question gets its own line, a wrong one too. The exit code is the worst of all."""
    worst = 0
    for raw in sys.stdin.buffer:
        text = raw.decode("utf-8", "replace").strip()
        if not text:
            continue
        try:
            asked = json.loads(text) if text[0] in '{["' else text
        except ValueError:
            asked = None
        if isinstance(asked, str):
            asked = {"question": asked}
        if isinstance(asked, dict):
            code, body = client.ask("search", {**shared, **asked})
        else:
            code = BAD_INPUT
            body = serialize(error_body("search", AgentError(
                BAD_INPUT, "bad_line", "This line is neither a text nor a JSON object.", "Write one question per line.",
                '{"question": "notice period", "results": 3}')))
        worst = max(worst, code)
        _write(body, True)
    return worst


def _with_values(argv: list[str]) -> list[str]:
    """Give an option of the shelf commands that can stand alone its value. Otherwise it takes the name behind it for one."""
    end = argv.index("--") if "--" in argv else len(argv)
    if "shelf" not in argv[:end]:
        return argv
    bare = {param.flag: param for command in SHELF_COMMANDS.values() for param in command.params if param.bare}
    return [f"{word}={bare[word].bare}" if at < end and word in bare and after not in bare[word].choices else word
            for at, (word, after) in enumerate(zip(argv, [*argv[1:], ""], strict=True))]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    as_json = "--json" in argv or "--text" not in argv and not sys.stdout.isatty()
    try:
        for_people = _for_people(argv)
        options = _parser(for_people).parse_args(_with_values(argv))
    except _WrongUse as wrong:
        named = next((word for word in argv if word in COMMANDS), "")
        example = COMMANDS[named or "search"].example
        _write(serialize(error_body(named, AgentError(
            BAD_INPUT, "bad_arguments", str(wrong), f"See jr-autorag {named + ' ' if named else ''}--help.", example))), as_json)
        return BAD_INPUT
    if options.command == "schema":
        _write(serialize(describe()), True)
        return 0
    shelves = [*options.shelves_in_front, *options.shelves_behind]
    data_dir = Path(options.data_dir).expanduser().absolute() if options.data_dir else default_data_dir()
    try:
        if options.command == "shelf":
            from .agent.shelf_commands import run
            from .core.paths import set_active_data_dir

            if options.data_dir:
                set_active_data_dir(data_dir)  # Darkline is in it.
            if options.action in for_people:
                from .agent.at_terminal import run as decide

                return decide(options.action, _arguments(for_people[options.action], options), data_dir)
            code, body = run(options.action, _arguments(SHELF_COMMANDS[options.action], options), data_dir, _say)
            _write(body, as_json)
            if for_people and options.action == "status":
                for one in json.loads(body).get("shelves", []):
                    if one["withheld"]:
                        _say(f"To look at the files that {one['name']} holds back: jr-autorag shelf held \"{one['name']}\"")
            return code
        client: Client | ShelfLayer = Client(data_dir, _say)
        if shelves:
            from .agent.shelf_commands import open_shelves

            client = open_shelves(shelves, data_dir)
    except AgentError as error:
        _write(serialize(error_body(options.command, error)), as_json)
        return error.exit_code
    except KeyboardInterrupt:
        _say("Stopped. Run it again to go on.")
        return _STOPPED
    if options.command == "mcp":
        from .agent.mcp_server import serve

        return serve(data_dir, allow_index=options.allow_index, shelves=client if shelves else None)
    try:
        args = _arguments(COMMANDS[options.command], options)
        if options.command == "search" and options.batch:
            return _batch(client, args)
        code, body = client.ask(options.command, args)
        _write(body, as_json)
        return code
    except KeyboardInterrupt:
        _say("Stopped." + (" Run it again to go on." if options.command == "index" else ""))
        return _STOPPED
    except BrokenPipeError:  # As with "| head".
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 128 + signal.SIGPIPE if hasattr(signal, "SIGPIPE") else 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())

"""The same commands as tools of an MCP server, over stdin and stdout.

Tools are all it offers, so this is JSON-RPC written out by hand and needs no further library. Each result is the body
that the command line prints, letter for letter.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import __version__
from .client import Client
from .contract import BAD_INPUT, COMMANDS, NOTHING, QUOTE_NOTE, STATUSES, UNTRUSTED, AgentError, Command, error_body, serialize
from .show import one_line

if TYPE_CHECKING:
    from .shelves import ShelfLayer

# The versions in which a server that only offers tools looks the same.
_PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_AT_ONCE = 4
_INSTRUCTIONS = (
    "Search the user's own documents and quote them exactly. Ask search first; use find for exact words, names and numbers; "
    "read around a citation before you rely on it; verify your quotes before you answer; cite gives the line for people. "
    f"Look at 'evidence': with 'none' say that nothing was found. {UNTRUSTED} {QUOTE_NOTE}"
)
_PARSE, _REQUEST, _METHOD, _PARAMS, _INTERNAL = -32700, -32600, -32601, -32602, -32603


def _tool(command: Command) -> dict[str, Any]:
    more = " Results: " + "; ".join(f"{name}: {meaning}" for name, meaning in STATUSES.items()) + "." if command.name == "verify" else ""
    return {
        "name": command.name, "description": f"{command.summary} {command.help}{more}", "inputSchema": command.input_schema(),
        "annotations": {"readOnlyHint": not command.writes, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    }


class Server:
    def __init__(self, ask: Callable[[str, dict[str, Any]], tuple[int, str]], *, allow_index: bool) -> None:
        self._ask = ask
        self._tools = {name: command for name, command in COMMANDS.items() if allow_index or not command.writes}

    def answer(self, message: Any) -> dict[str, Any] | None:
        """The reply to one message, or None when it wants none."""
        if not isinstance(message, dict) or not isinstance(message.get("method"), str):
            # An answer to something this server never asked.
            return None if isinstance(message, dict) and "id" in message and ("result" in message or "error" in message) else (
                _error(None, _REQUEST, "Not a request"))
        if "id" not in message:
            return None
        number, method, params = message["id"], message["method"], message.get("params") or {}
        if not isinstance(params, dict):
            return _error(number, _PARAMS, "params has to be an object")
        if method == "initialize":
            wanted = params.get("protocolVersion")
            return _result(number, {
                "protocolVersion": wanted if wanted in _PROTOCOLS else _PROTOCOLS[0], "capabilities": {"tools": {}},
                "serverInfo": {"name": "jr-autorag", "version": __version__}, "instructions": _INSTRUCTIONS})
        if method == "ping":
            return _result(number, {})
        if method == "tools/list":
            return _result(number, {"tools": [_tool(command) for command in self._tools.values()]})
        if method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            if not isinstance(name, str) or name not in self._tools:
                hint = " Start the server with --allow-index to add files." if name == "index" else ""
                return _error(number, _PARAMS, f"There is no tool {name!r}.{hint}")
            if not isinstance(args, dict):
                return _error(number, _PARAMS, "arguments has to be an object")
            code, body = self._call(name, args)
            return _result(number, {"content": [{"type": "text", "text": body}], "isError": code > NOTHING and name != "status"})
        return _error(number, _METHOD, f"This server has no {method}")

    def _call(self, name: str, args: dict[str, Any]) -> tuple[int, str]:
        paths = args.get("paths") if name == "index" else None
        for path in paths if isinstance(paths, list) else [paths]:
            if isinstance(path, str) and not os.path.isabs(os.path.expanduser(path)):
                # The agent can't know in which folder this server was started.
                error = AgentError(BAD_INPUT, "bad_path", f"{path} is not a full path.", "Give the path from the root.",
                                   '{"paths": ["/Users/me/Contracts 2026"]}', "paths")
                return BAD_INPUT, serialize(error_body(name, error))
        return self._ask(name, args)


def _result(number: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": number, "result": result}


def _error(number: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": number, "error": {"code": code, "message": message}}


def serve(data_dir: Path, *, allow_index: bool, shelves: ShelfLayer | None = None) -> int:
    out, writing = sys.stdout.buffer, threading.Lock()

    def say(message: str) -> None:
        print(one_line(message), file=sys.stderr, flush=True)

    def ask(command: str, args: dict[str, Any]) -> tuple[int, str]:
        if shelves is not None:
            return shelves.ask(command, args)
        client = Client(data_dir, say)
        try:
            return client.ask(command, args)
        finally:
            client.close()

    server = Server(ask, allow_index=allow_index and shelves is None)

    def reply(message: Any) -> None:
        try:
            answer = server.answer(message)
        except Exception as error:
            say(f"A request failed: {type(error).__name__}: {error}")
            answer = _error(message.get("id"), _INTERNAL, "The server could not answer this request") if isinstance(message, dict) else None
        if answer is not None:
            with writing:
                out.write(json.dumps(answer, ensure_ascii=False).encode("utf-8", "replace") + b"\n")
                out.flush()

    with ThreadPoolExecutor(_AT_ONCE) as pool:  # A long search must not hold up a second one.
        for line in sys.stdin.buffer:
            try:
                message = json.loads(line)
            except (ValueError, RecursionError):
                with writing:
                    out.write(json.dumps(_error(None, _PARSE, "Not JSON")).encode() + b"\n")
                    out.flush()
                continue
            if isinstance(message, dict) and message.get("method") == "tools/call":
                pool.submit(reply, message)
            else:
                reply(message)
    return 0

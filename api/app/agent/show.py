"""The answers as text for a person at a terminal. Agents get the JSON."""

from __future__ import annotations

import textwrap
from typing import Any


def as_text(body: dict[str, Any]) -> str:
    if error := body.get("error"):
        lines = [error["message"], error["hint"]]
        return "\n".join([*lines, *([f"Example: {error['example']}"] if error.get("example") else [])])
    lines = _SHOWN[body["command"]](body)
    lines += [f"Note: {warning}" for warning in body.get("warnings", [])]
    if body.get("hint"):
        lines.append(body["hint"])
    if body.get("next_cursor"):
        lines.append(f"More: --cursor {body['next_cursor']}")
    return "\n".join(lines)


def place_in_words(found: dict[str, Any]) -> str:
    """Such as "Lease.pdf, pages 2 to 3 (printed 11 to 12)". The section stands in when there is no page."""
    parts = [found.get("title") or ""]
    for kind in ("page", "slide", "sheet"):
        first, last = found.get(kind), found.get(f"{kind}_end")
        if first is not None:
            text = f"{kind} {first}" if last in (first, None) else f"{kind}s {first} to {last}"
            printed = [label for label in (found.get("page_label"), found.get("page_label_end")) if label]
            parts.append(text + (f" (printed {' to '.join(dict.fromkeys(printed))})" if printed and kind == "page" else ""))
    if len(parts) == 1 and found.get("section"):
        parts.append(found["section"])
    return " ".join(", ".join(filter(None, parts)).split())


def _block(text: str) -> str:
    return textwrap.indent(text.strip(), "    ")


def _search(body: dict[str, Any]) -> list[str]:
    lines = [f"Evidence: {body['evidence']['label']}", ""]
    for result in body["results"]:
        lines += [f"{result['rank']}. {place_in_words(result)}  [{result['citation']}]  {result['evidence']}", _block(result["quote"]), ""]
    return lines


def _find(body: dict[str, Any]) -> list[str]:
    lines = [f"{body['total']} places in {body['documents_with_hits']} documents", ""]
    for result in body["results"]:
        lines += [f"{place_in_words(result)}  [{result['citation']}]", _block(result["quote"]), ""]
    return lines


def _read(body: dict[str, Any]) -> list[str]:
    more = [f"Read on: --start {body['next_start']}"] if body["next_start"] is not None else []
    return [f"{place_in_words(body)}  [{body['citation']}]", "", body["text"], "", *more]


def _verify(body: dict[str, Any]) -> list[str]:
    lines = []
    for check in body["checks"]:
        lines.append(f"{check['status'].replace('_', ' ')}: {check['quote'] or check['citation']}")
        if near := check.get("nearest") or check.get("now", {}).get("nearest"):
            lines.append(_block(f"The text says: {near['text']}  [{near['citation']}]"))
        elif actual := check.get("actual") or check.get("now", {}).get("actual"):
            lines.append(_block(f"{place_in_words({**check, **check.get('now', {}), **actual})}  [{actual['citation']}]"))
    return [*lines, "", body["meaning"]]


def _cite(body: dict[str, Any]) -> list[str]:
    return [body["line"], *([] if body["link"] in body["line"] else [body["link"]])]


def _status(body: dict[str, Any]) -> list[str]:
    counts = body["documents"]
    lines = [f"Ready: {counts['ready']}  Waiting: {counts['waiting']}  Failed: {counts['failed']}  Held back: {counts['withheld']}"]
    lines += [f"{name.capitalize()} model: {model['name'] or 'none'} ({model['status']})" for name, model in body["models"].items()]
    lines += [f"{kind.capitalize()}: {document['title']}" for kind in ("waiting", "failed") for document in body[kind]]
    return [*lines, body["meaning"]]


def _index(body: dict[str, Any]) -> list[str]:
    lines = ["  ".join(f"{name.capitalize()}: {number}" for name, number in body["counts"].items())]
    lines += [f"{kind.capitalize()}: {one['path']} ({one['reason']})" for kind in ("failed", "skipped") for one in body[kind]]
    lines += [f"Gone: {path}" for path in body["gone"]]
    return [*lines, "Stopped. Run it again to go on." if body["stopped"] else body["meaning"]]


_SHOWN = {"search": _search, "find": _find, "read": _read, "verify": _verify, "cite": _cite, "status": _status, "index": _index}

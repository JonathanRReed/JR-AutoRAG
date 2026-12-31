"""The answers as text for a person at a terminal. Agents get the JSON."""

from __future__ import annotations

import re
import textwrap
from typing import Any

from .contract import LISTING, without_controls

# Signs that turn the direction of the text around, so that a line reads as something else.
_TURNING = re.compile("[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def one_line(text: Any) -> str:
    """A message or a name as one line, with nothing in it that steers a terminal."""
    return " ".join(_TURNING.sub("", without_controls(str(text))).split())


def as_text(body: dict[str, Any]) -> str:
    return _TURNING.sub("", without_controls(_as_text(body)))


def _as_text(body: dict[str, Any]) -> str:
    if error := body.get("error"):
        lines = [one_line(error["message"]), one_line(error["hint"])]
        lines += [f"The same text also stands in {one_line(one['title'])}, which is another document." for one in error.get("same_text_in", [])]
        lines += [f"Note: {one_line(warning)}" for warning in error.get("warnings", [])]
        return "\n".join([*lines, *([f"Example: {error['example']}"] if error.get("example") else [])])
    lines = [body["notice"], ""] if body.get("notice") else []
    lines += _SHOWN[body["command"].partition(" ")[0]](body)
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


def _marks(found: dict[str, Any]) -> str:
    """Said behind the place of text that a program read from the picture of a page, or that screening held back once."""
    released = "  (held back by screening, released by a person)" if found.get("released_by_person") else ""
    return released + ("  (read from a picture, hard to read)" if found.get("low_certainty") else "  (read from a picture)" if found.get("scanned") else "")


def _block(text: str) -> str:
    return textwrap.indent(text.strip(), "    ")


def _search(body: dict[str, Any]) -> list[str]:
    lines = [f"Evidence: {body['evidence']['label']}", ""]
    for result in body["results"]:
        lines += [f"{result['rank']}. {place_in_words(result)}  [{result['citation']}]  {result['evidence']}{_marks(result)}", _block(result["quote"]), ""]
    return lines


def _find(body: dict[str, Any]) -> list[str]:
    lines = [f"{body['total']} places in {body['documents_with_hits']} documents", ""]
    for result in body["results"]:
        lines += [f"{place_in_words(result)}  [{result['citation']}]{_marks(result)}", _block(result["quote"]), ""]
    return lines


def _read(body: dict[str, Any]) -> list[str]:
    more = [f"Read on: --start {body['next_start']}"] if body["next_start"] is not None else []
    return [f"{place_in_words(body)}  [{body['citation']}]{_marks(body)}", "", _block(body["text"]), "", *more]


def _verify(body: dict[str, Any]) -> list[str]:
    lines = []
    for check in body["checks"]:
        kinds = [kind.replace("_", " ") for kind in check.get("differences", [])]
        status = check["status"].replace("_", " ") + (f" ({', '.join(kinds)})" if kinds else "")
        lines.append(f"{status}: {one_line(check['quote'] or check['citation'])}")
        if near := check.get("nearest") or check.get("now", {}).get("nearest"):
            lines.append(_block(f"The text says: {near['text']}  [{near['citation']}]"))
        elif actual := check.get("actual") or check.get("now", {}).get("actual"):
            words = [actual["text"]] if actual.get("text") else []
            lines.append(_block("\n".join([f"{place_in_words({**check, **check.get('now', {}), **actual})}  [{actual['citation']}]{_marks({**check, **check.get('now', {}), **actual})}", *words])))
        lines += [_block(f"Left out: {gap['text']}" + (" [...]" if gap.get("cut") else "")) for gap in check.get("left_out", [])]
        lines += [_block(f"The same text also stands in {one_line(one['title'])}, which is another document.")
                  for one in check.get("same_text_in", [])]
    return [*lines, "", "All found." if body["all_found"] else "Not all found.", body["meaning"]]


def _cite(body: dict[str, Any]) -> list[str]:
    return [body["line"], *([] if body["link"] in body["line"] else [body["link"]])]


def _status(body: dict[str, Any]) -> list[str]:
    counts = body["documents"]
    lines = [f"Ready: {counts['ready']}  Waiting: {counts['waiting']}  Failed: {counts['failed']}  Held back: {counts['withheld']}"]
    lines += [f"{name.capitalize()} model: {model['name'] or 'none'} ({model['status']})" for name, model in body["models"].items()]
    lines += [f"{kind.capitalize()}: {one_line(document['title'])}" for kind in ("waiting", "failed") for document in body[kind]]
    return [*lines, body["meaning"]]


def _index(body: dict[str, Any]) -> list[str]:
    lines = ["  ".join(f"{name.capitalize()}: {number}" for name, number in body["counts"].items())]
    lines += [f"{kind.capitalize()}: {one_line(one['path'])} ({one_line(one['reason'])})" for kind in ("failed", "skipped") for one in body[kind]]
    lines += [f"Gone: {one_line(path)}" for path in body["gone"]]
    return [*lines, "Stopped. Run it again to go on." if body["stopped"] else body["meaning"]]


def _shelf(body: dict[str, Any]) -> list[str]:
    lines = []
    for one in body["shelves"]:
        read = one["documents"] - one["waiting"]
        lines.append(f"{one_line(one['name'])}: {read} of {one['documents']} files read, {one['ready']} with text  [{one['folder']}]")
        if one.get("search_model"):
            lines.append(f"    {one['by_meaning']} of them can also be found by meaning, {one['waiting_for_meaning']} are waiting for that")
        pictures = one["pictures"]
        minutes, quickly = pictures["minutes"], pictures["pages_tried_quickly"]
        if pictures["way"]:
            how = "carefully, with Darkline" if pictures["way"] == "careful" else f"quickly, with Tesseract in {pictures['language']}"
            lines.append(f"    scans are read {how}")
        if pictures["pages_read"]:
            lines.append(f"    {pictures['pages_read']} pages were read from their pictures"
                         + "".join(f", {count} of them in {language}" for language, count in pictures["languages"].items()))
        lines += [f"    {count} pages look like {language}, but were read in another language. Get that one for Tesseract, set JR_SCAN_LANGUAGES={language}, "
                  "then run shelf update --scans quick" for language, count in pictures["looks_like"].items()]
        if pictures["pages_waiting"]:
            lines.append(f"    {pictures['pages_waiting']} pages are pictures that are still to be read, or read again. "
                         + (f"That takes about {minutes[pictures['way']]} minutes from now" if pictures["way"] else
                            f"shelf update --scans careful takes about {minutes['careful']} minutes for them, and quick {minutes['quick']}"))
        if quickly:
            lines.append(f"    {quickly} pages were only read quickly. shelf update --scans careful reads them again, in about {minutes['careful']} minutes")
        if pictures["pages_without_words"]:
            lines.append(f"    {pictures['pages_without_words']} pages have a picture on which no words were found")
        lines += [f"    {count} pages could not be read from their pictures in three runs, because {reason}" for reason, count in pictures["pages_failed"].items()]
        if pictures.get("stopped"):
            lines.append(f"    {pictures['stopped']}")
        held = [("scans, not read", one["scan"]), ("without text", one["empty"]), ("held back by screening", one["withheld"]),
                *one["failed_because"].items(), ("read in part", one["read_in_part"]), ("pages without text in other files", one["pages_not_read"]),
                ("changed, not read again yet", one["changed"]), ("screened with older rules", one["screened_with_older_rules"]),
                ("masked with older rules, held back until shelf update", one["masked_with_older_rules"]),
                ("files of other kinds", sum(one["other_files"].values())), ("folders that could not be opened", one["folders_not_opened"])]
        if one["listing"]:
            lines.append(f"    The list of files is not complete. {LISTING}")
        lines += [f"    {count}  {what}" for what, count in held if count]
    if counts := body.get("counts"):
        lines.append("  ".join(f"{name.capitalize()}: {number}" for name, number in counts.items()))
    return [*lines, *([body["meaning"]] if body.get("meaning") else [])]


_SHOWN = {"search": _search, "find": _find, "read": _read, "verify": _verify, "cite": _cite, "status": _status, "index": _index, "shelf": _shelf}

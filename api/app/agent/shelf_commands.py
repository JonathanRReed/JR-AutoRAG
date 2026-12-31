"""``jr-autorag shelf ...``: make shelves and keep them up to date."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from ..core.pii_detector import mask_texts
from ..shelves import scanning
from ..shelves.store import ANEW, MadeAnew, Shelf, ShelfError, is_name, shelf_folders, shelves_dir
from .contract import BAD_INPUT, FOUND, NOT_READY, NOTHING, AgentError, check, envelope, error_body, serialize
from .shelves import ShelfLayer, _shown, _to_read, status_of

logger = logging.getLogger(__name__)

_GET_DARKLINE = "Get it and its models with: bun run pdf:sync --scans"
_EXAMPLE = "jr-autorag shelf status"


def find(names: list[str], data_dir: Path, left_out: list[str] | None = None) -> list[Shelf]:
    """The shelves with these names. ``*`` stands for all. Those of them that can't be read go to ``left_out`` when it is given."""
    folder = shelves_dir(data_dir)
    known = shelf_folders(folder)
    found: dict[Path, Shelf] = {}
    try:
        for name in names:
            path = Path(name).expanduser()
            places = known if name == "*" else [one for one in known if one.name == name] or ([path] if os.sep in name else [])
            # What stands beside the shelves, such as lost+found, can't be the name of one.
            there = [one for one in folder.glob("*") if (is_name(one.name) if name == "*" else name == one.name)] or places
            if shut := [one for one in there if os.path.isdir(one) and not os.access(one, os.R_OK | os.X_OK)]:
                raise AgentError(NOT_READY, "shelf_not_readable", f"This account may not open {shut[0]}.",
                                 "Only the account that made a shelf can read it. Use that account.", _EXAMPLE, "shelf")
            if not places:
                names_there = ", ".join(one.name for one in known) or "none"
                raise AgentError(BAD_INPUT, "shelf_not_found", f"There is no shelf {name!r}.", f"In {folder} there are: {names_there}.", _EXAMPLE, "shelf")
            for place in places:
                try:
                    shelf = Shelf(place)
                    if name == "*" and left_out is not None:
                        with suppress(MadeAnew):
                            shelf.snapshot()
                    found.setdefault(place.resolve(), shelf)
                except (ShelfError, OSError, ValueError, LookupError) as error:
                    if name != "*" or left_out is None:
                        raise
                    told = error if isinstance(error, ShelfError) else ShelfError("shelf_is_damaged", "It can't be read.", ANEW)
                    left_out.append(f"The shelf {place.name} was left out. {told} {told.hint}")
                    if place == places[-1] and not found:
                        raise told from None
    except ShelfError as error:
        raise _told(error) from None
    return list(found.values())


def open_shelves(names: list[str], data_dir: Path) -> ShelfLayer:
    left_out: list[str] = []
    return ShelfLayer(find(names, data_dir, left_out), left_out)


def _told(error: ShelfError) -> AgentError:
    return AgentError(NOT_READY, error.code, str(error), error.hint, _EXAMPLE)


def run(action: str, args: dict[str, Any], data_dir: Path, say: Callable[[str], None]) -> tuple[int, str]:
    command = f"shelf {action}"
    try:
        code, content = _RUN[action](check(command, args), data_dir, say)
        return code, serialize(envelope(command, code, content))
    except ShelfError as error:
        told = _told(error)
    except AgentError as error:
        told = error
    except Exception as error:
        if isinstance(error, OSError) or "os error" in str(error):  # The word index has errors of its own for this.
            told = AgentError(NOT_READY, "disk_error", f"The shelf could not be written: {getattr(error, 'strerror', None) or error}.",
                              "What was shown before is still there. Make room or connect the disk, then start it again.", _EXAMPLE)
        else:
            logger.exception("shelf %s failed", action)
            told = AgentError(NOT_READY, "failed", f"shelf {action} stopped because of an error in the app ({type(error).__name__}).",
                              "What was shown before is still there. Try again.", _EXAMPLE)
    return told.exit_code, serialize(error_body(command, told))


def _described(shelves: list[Shelf]) -> dict[str, Any]:
    told = []
    for shelf in shelves:
        seen = shelf.snapshot()
        told.append({"name": shelf.name, "id": shelf.seal.index, "folder": str(shelf.folder), "reads": str(shelf.root), "documents": _shown(seen),
                     "waiting": _to_read(seen), "complete": not (_to_read(seen) or seen.by_meaning[1] or seen.waiting_for_scans or seen.listing or seen.masked_before(shelf.masks)),
                     "passages": seen.passages, **status_of(shelf, seen)})
    return {"shelves": told}


def _scans(args: dict[str, Any]) -> str | None:
    """The way that was asked for, or an empty text for none. Nothing: as it was before."""
    if args["scans"] in (None, "off"):
        return "" if args["scans"] else None
    way = scanning.best_way() if args["scans"] == "auto" else args["scans"]
    if problem := scanning.problem(way, scanning.chosen_languages()):
        get = _GET_DARKLINE if way == scanning.CAREFUL else "Install tesseract with the data for your languages."
        raise AgentError(NOT_READY, "no_picture_reader", problem, f"{get} Or leave out --scans.", _EXAMPLE, "scans")
    return way


def _built(shelf: Shelf, args: dict[str, Any], say: Callable[[str], None]) -> tuple[int, dict[str, Any]]:
    from ..shelves.build import Builder

    with Builder(shelf, readers=args["processes"] or 0, as_you_go=args["as_you_go"], scans=_scans(args), say=say) as builder:
        counts = builder.update(reread_office=args.get("reread_office", False))
    seen = shelf.snapshot()
    chosen = args["scans"] == "auto" and seen.scans == scanning.QUICK
    hint = {"hint": f"Darkline is not installed, so Tesseract read the scans. It misreads more words and numbers. {_GET_DARKLINE}"} if chosen else {}
    stopped = {"warnings": [seen.current["run"]["stopped"]]} if seen.current["run"].get("stopped") else {}
    return FOUND, {"counts": counts, **_described([shelf]), **hint, **stopped}


def _build(args: dict[str, Any], data_dir: Path, say: Callable[[str], None]) -> tuple[int, dict[str, Any]]:
    _scans(args)
    root = Path(args["path"]).expanduser().resolve()
    if not root.is_dir():
        raise AgentError(BAD_INPUT, "bad_path", f"{root} is not a folder.", "Give the folder with the files.",
                         'jr-autorag shelf build "/srv/files/Contracts" --name contracts', "path")
    folder = shelves_dir(data_dir) / args["name"]
    if (folder / "shelf.json").exists():
        shelf = Shelf(folder)
        if shelf.root != root or shelf.redacts == args["keep_personal_data"]:
            raise AgentError(BAD_INPUT, "shelf_exists", f"There is a shelf {shelf.name} already, with other files or other rules.",
                             "Take another name, or delete its folder first.", _EXAMPLE, "name")
    else:
        shelf = Shelf.make(folder, args["name"], root, not args["keep_personal_data"])
    return _built(shelf, args, say)


def _update(args: dict[str, Any], data_dir: Path, say: Callable[[str], None]) -> tuple[int, dict[str, Any]]:
    return _built(find([args["shelf"]], data_dir)[0], args, say)


def _status(args: dict[str, Any], data_dir: Path, _say: Callable[[str], None]) -> tuple[int, dict[str, Any]]:
    left_out: list[str] = []
    content = _described(find(args["shelves"] or ["*"], data_dir, left_out) if args["shelves"] or shelf_folders(shelves_dir(data_dir)) else [])
    if left_out:
        content["warnings"] = left_out
    if not content["shelves"]:
        return NOT_READY, {**content, "meaning": "There is no shelf yet. Make one with shelf build."}
    return (FOUND if all(one["complete"] for one in content["shelves"]) and not left_out else NOT_READY), content


def _remove_file(args: dict[str, Any], data_dir: Path, _say: Callable[[str], None]) -> tuple[int, dict[str, Any]]:
    from ..shelves.build import remove_file

    shelf = find([args["shelf"]], data_dir)[0]
    files = remove_file(shelf, args["file"])
    if shelf.redacts:  # They may have been masked with older rules.
        files = [{**facts, "path": mask_texts(facts["path"])[0]} for facts in files]
    if len({facts["id"] for facts in files}) != 1:
        raise AgentError(NOTHING if not files else BAD_INPUT, "document_not_found" if not files else "several_documents",
                         f"{len(files) or 'No'} files are called {args['file']!r}. Nothing was removed.",
                         "Give the whole path below the folder of the shelf, or the document_id.", _EXAMPLE, "file",
                         documents=[{"document_id": facts["id"], "path": facts["path"]} for facts in files[:20]])
    return FOUND, {"removed": [{"document_id": facts["id"], "path": facts["path"]} for facts in files[:1]], **_described([shelf]),
                   "meaning": "It is in no answer any more. Its text is still on the disk until the next clean-up: jr-autorag shelf clean "
                              "does that now."}


def _clean(args: dict[str, Any], data_dir: Path, say: Callable[[str], None]) -> tuple[int, dict[str, Any]]:
    from ..shelves.build import Builder

    shelf = find([args["shelf"]], data_dir)[0]
    with Builder(shelf, readers=args["processes"] or 0, say=say) as builder:
        builder.clean()
    return FOUND, {**_described([shelf]), "meaning": "The text of removed, deleted and replaced files is gone from the shelf."}


_RUN = {"build": _build, "update": _update, "status": _status, "remove-file": _remove_file, "clean": _clean}

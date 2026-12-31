"""A small collection of real files, indexed the way an agent would, and the commands on it."""
from __future__ import annotations

import asyncio
import io
import json
import socket
from pathlib import Path
from typing import Any

import pytest
from docx import Document as Word
from openpyxl import Workbook
from pptx import Presentation
from test_pdf_pages import pdf
from test_places import labelled

from app.agent.layer import Layer
from app.agent.shelves import ShelfLayer
from app.core.audit import get_audit_log
from app.core.paths import set_active_data_dir
from app.core.persistence import close_disk_caches
from app.services import ServiceContainer
from app.shelves.build import Builder
from app.shelves.store import Shelf

FOLDER = "Verträge & Akten 2026"
LEASE = ("The lease begins in March.", "The tenant may end the lease with a notice period of three months. The rent is 900 euros.",
         "Dogs are allowed in the garden.")


def mistyped(citation: str) -> str:
    """Change one check character. The last character of the whole id is part of the length."""
    head, place = citation.split("-", 1)
    wrong = "z" if head[-1] != "z" else "a"
    return f"{head[:-1]}{wrong}-{place}"


def saved(thing: Any) -> bytes:
    out = io.BytesIO()
    thing.save(out)
    return out.getvalue()


def write_files(root: Path) -> Path:
    folder = root / FOLDER
    (folder / "Büro Süd").mkdir(parents=True)
    (folder / "Büro Süd" / "Mietvertrag Müller.pdf").write_bytes(labelled(pdf(*(("typed", page) for page in LEASE)), 11))
    word = Word()
    word.add_heading("Force majeure", 1)
    word.add_paragraph("Neither party is liable for a storm. Force majeure ends the duty to deliver.")
    (folder / "Delivery terms.docx").write_bytes(saved(word))
    book = Workbook()
    book.active.title = "Fees"
    for row in (["Boat", "Mooring fee"], ["Ferry", 340], ["Dinghy", 25]):
        book.active.append(row)
    (folder / "Hafen Gebühren.xlsx").write_bytes(saved(book))
    deck = Presentation()
    for title in ("Winter plan", "Kündigungsfrist und Übergabe"):
        deck.slides.add_slide(deck.slide_layouts[5]).shapes.title.text = title
    (folder / "Plan.pptx").write_bytes(saved(deck))
    (folder / "notes.txt").write_text("PETS\n\nCats are welcome.  Force\nmajeure is a term of law.\n", encoding="utf-8")
    (folder / ".hidden.txt").write_text("Not for the index.")
    (folder / "photo.heic").write_bytes(b"x")
    return folder


class Agent:
    """The commands without the way in between: the same layer that the app and the small service hold."""

    def __init__(self, data_dir: Path) -> None:
        self.container = ServiceContainer(base_path=data_dir)
        self.layer = Layer(self.container)
        self.said: list[str] = []

    def raw(self, command: str, *, user: str | None = None, **args: Any) -> tuple[int, str]:
        return asyncio.run(self.layer.answer(command, args, user, lambda line: self.said.append(line) or True))

    def ask(self, command: str, **args: Any) -> dict[str, Any]:
        code, text = self.raw(command, **args)
        body = json.loads(text)
        assert body["exit_code"] == code
        return body

    def id_of(self, path: Path) -> str:
        return next(d.id for d in self.container.document_store.list() if d.metadata.get("source_path") == str(path.resolve()))

    def document(self, name: str) -> Any:
        return next(document for document in self.container.document_store.list() if name in document.title)

    def close(self) -> None:
        self.container.close()
        self.container.document_store.close()
        close_disk_caches()
        get_audit_log()
        set_active_data_dir(None)


class ShelfAgent:
    """The same commands on shelves. Each folder that is added becomes one, and all of them are asked at once."""

    def __init__(self, shelves: Path) -> None:
        self._folder = shelves
        self.shelves: dict[Path, Shelf] = {}
        self.layer = ShelfLayer([])

    def raw(self, command: str, **args: Any) -> tuple[int, str]:
        return self.layer.ask(command, args)

    def ask(self, command: str, **args: Any) -> dict[str, Any]:
        if command == "index":
            return {"counts": [self.add(Path(path)) for path in args["paths"]]}
        code, text = self.raw(command, **args)
        body = json.loads(text)
        assert body["exit_code"] == code
        return body

    def add(self, root: Path, **how: Any) -> dict[str, int]:
        root = root.resolve()
        if root not in self.shelves:
            name = f"shelf {len(self.shelves) + 1}"
            self.shelves[root] = Shelf.make(self._folder / name, name, root, True)
        with Builder(self.shelves[root], readers=1, **how) as builder:
            counts = builder.update()
        self.layer = ShelfLayer(self.shelves.values())
        return counts

    def id_of(self, path: Path) -> str:
        path = path.resolve()
        return next(shelf.id_of(path.relative_to(root).as_posix()) for root, shelf in self.shelves.items() if path.is_relative_to(root))


@pytest.fixture
def no_network(monkeypatch):
    """Every model provider is reached over the network, the local ones too. One attempt fails the test."""
    tried: list[Any] = []
    connect = socket.socket.connect

    def refuse(self, address):
        if self.family == getattr(socket, "AF_UNIX", None):
            return connect(self, address)
        tried.append(address)
        raise ConnectionRefusedError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    yield tried
    assert tried == []


@pytest.fixture
def folder(tmp_path):
    return write_files(tmp_path)


@pytest.fixture
def agent(tmp_path, folder, no_network, monkeypatch):
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    one = Agent(tmp_path / "data")
    one.indexed = one.ask("index", paths=[str(folder)])
    yield one
    one.close()


@pytest.fixture
def shelf_agent(tmp_path, folder, no_network):
    one = ShelfAgent(tmp_path / "shelves")
    one.ask("index", paths=[str(folder)])
    return one


@pytest.fixture(params=["index", "shelf"])
def either(request):
    """The index of the app, and then the same on shelves."""
    return request.getfixturevalue("agent" if request.param == "index" else "shelf_agent")

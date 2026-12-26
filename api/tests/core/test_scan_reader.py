"""Darkline as the reader of scanned pages: only when chosen and installed, with Tesseract behind it."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image
from pypdf import PdfReader

from app.core import darkline, ocr, paths
from app.core.ingest import IngestPipeline
from app.core.ocr import OCRPage, OCRRouter
from app.core.passages import table_spans
from app.core.pdf_pages import PdfPage, is_unread, look_at_pages
from app.schemas.config import AppConfig, OCRPolicy, OCRSettings

TEXT = "The harbour opens at six and the fee is 130 euros for each night. " * 3


@pytest.fixture(autouse=True)
def own_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    paths.set_active_data_dir(None)
    darkline.reset_darkline_cache()
    yield
    paths.set_active_data_dir(None)
    darkline.reset_darkline_cache()


def scans(count: int) -> bytes:
    pictures = [Image.new("L", (850, 1100), 200 + n) for n in range(count)]
    out = io.BytesIO()
    pictures[0].save(out, "PDF", save_all=True, append_images=pictures[1:])
    return out.getvalue()


def install(monkeypatch, tmp_path, *, words=TEXT, certainty=0.99, seconds=0.0) -> Path:
    """A stand-in for darkline that notes how it was called. The second call works only in the folder of the first."""
    program, calls = tmp_path / "darkline", tmp_path / "calls.txt"
    program.write_text(f"""#!{sys.executable}
import json, os, pathlib, sys, time
open({str(calls)!r}, "a").write(" ".join(sys.argv[1:]) + "\\n")
page, left = int(sys.argv[sys.argv.index("--pages") + 1]), pathlib.Path(os.environ["HOME"], "words")
if sys.argv[1] == "ocr":
    time.sleep({seconds})
    left.write_text("read")
    print(json.dumps({{"lines": [{{"words": [{{"text": w, "confidence": {certainty}}} for w in {words!r}.split()]}}]}}))
else:
    assert left.exists()
    print(json.dumps({{"content": f"<!-- page {{page}} -->\\n\\n" + {words!r}, "pages": [page], "failed_pages": [], "pages_without_text": [], "unmapped_pages": []}}))
""")
    program.chmod(0o755)
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(program))
    folder = darkline.scan_models_folder()
    pinned = {}
    for name in darkline.SCAN_MODELS:
        (folder / name).mkdir(parents=True, exist_ok=True)
        for file in ("inference.onnx", "inference.yml"):
            (folder / name / file).write_text(name + file)
        pinned[name] = tuple(hashlib.sha256((name + file).encode()).hexdigest() for file in ("inference.onnx", "inference.yml"))
    monkeypatch.setattr(darkline, "SCAN_MODELS", pinned)
    return calls


@pytest.fixture
def tesseract(monkeypatch):
    read: list[object] = []
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda _: True)
    monkeypatch.setattr(ocr.TesseractOCRProvider, "read_page",
                        lambda _, image, **__: read.append(image) or OCRPage(TEXT, 0.9, "dedicated_ocr", "tesseract"))
    monkeypatch.setattr(ocr, "_render_page", lambda *_, **__: Image.new("L", (850, 1100)))
    return read


def read(content: bytes, **settings):
    router = OCRRouter(OCRSettings(**settings))
    return router.read(content, look_at_pages(PdfReader(io.BytesIO(content))))


def test_tesseract_reads_scans_unless_darkline_is_chosen(monkeypatch, tmp_path, tesseract):
    calls = install(monkeypatch, tmp_path)
    assert [page.engine for page in read(scans(1))] == ["tesseract"]
    assert not calls.exists()


@pytest.mark.parametrize("policy", [OCRPolicy.AUTO, OCRPolicy.DEDICATED_OCR, OCRPolicy.HYBRID])
def test_darkline_reads_every_scanned_page_when_chosen(monkeypatch, tmp_path, tesseract, policy):
    calls = install(monkeypatch, tmp_path)
    pages = read(scans(2), scan_reader="darkline", policy=policy)
    assert [(page.engine, page.state, page.text.strip()) for page in pages] == [("darkline-scan", "ocr", TEXT.strip())] * 2
    assert not tesseract and not any(map(is_unread, pages))
    assert [line.split()[0] for line in calls.read_text().splitlines()] == ["ocr", "export"] * 2


def test_ocr_switched_off_stays_off(monkeypatch, tmp_path, tesseract):
    calls = install(monkeypatch, tmp_path)
    assert [page.state for page in read(scans(1), scan_reader="darkline", policy=OCRPolicy.OFF)] == ["unread"]
    assert not calls.exists() and not tesseract


@pytest.mark.parametrize("trouble", ["no models", "changed model", "no words", "crash"])
def test_tesseract_takes_the_page_when_darkline_cannot(monkeypatch, tmp_path, tesseract, trouble):
    install(monkeypatch, tmp_path, words="" if trouble == "no words" else TEXT)
    model = darkline.scan_models_folder() / "PP-OCRv6_small_rec" / "inference.onnx"
    if trouble == "no models":
        model.unlink()
    elif trouble == "changed model":
        model.write_text("something else")
    elif trouble == "crash":
        (tmp_path / "darkline").write_text(f"#!{sys.executable}\nraise SystemExit(3)\n")
    assert [page.engine for page in read(scans(1), scan_reader="darkline")] == ["tesseract"]
    assert len(tesseract) == 1


def test_it_reads_on_when_pages_cannot_be_turned_into_pictures(monkeypatch, tmp_path, tesseract):
    install(monkeypatch, tmp_path)
    tried, real = Mock(side_effect=ocr.OCRUnavailable("poppler is missing")), ocr.read_scan_with_darkline

    def fails_once(path, page, **limits):
        if page == 1:
            raise RuntimeError("darkline failed")
        return real(path, page, **limits)

    monkeypatch.setattr(ocr, "_render_page", tried)
    monkeypatch.setattr(ocr, "read_scan_with_darkline", fails_once)
    assert [page.state for page in read(scans(3), scan_reader="darkline")] == ["unread", "ocr", "ocr"]
    tried.reset_mock()
    assert [page.state for page in read(scans(3))] == ["unread"] * 3  # Tesseract alone. It is not tried again for each page.
    assert tried.call_count == 1


def test_a_page_it_only_guessed_at_is_named_unread(monkeypatch, tmp_path, tesseract):
    install(monkeypatch, tmp_path, certainty=0.7)
    page, = read(scans(1), scan_reader="darkline")
    assert page.engine == "darkline-scan" and is_unread(page)


@pytest.mark.parametrize(("certainty", "engine"), [(0.7, "pypdf"), (0.95, "darkline-scan")])
def test_a_typed_line_gives_way_only_to_words_it_was_sure_of(monkeypatch, tmp_path, tesseract, certainty, engine):
    install(monkeypatch, tmp_path, certainty=certainty)
    typed = "Received by the harbour office on 4 May 2024 and filed there under number 118."
    page = PdfPage(1, typed, picture_pixels=850 * 1100)
    OCRRouter(OCRSettings(scan_reader="darkline")).read(scans(1), [page])
    assert page.engine == engine and (page.text == typed) == (engine == "pypdf")
    assert is_unread(page) == (engine == "pypdf")


def test_a_guess_beside_a_typed_table_is_named_unread():
    for engine, least in (("darkline,darkline-scan", 0.9), ("darkline,tesseract", 0.5)):
        assert is_unread(PdfPage(1, TEXT, state="ocr", confidence=least - 0.01, engine=engine))
        assert not is_unread(PdfPage(1, TEXT, state="ocr", confidence=least, engine=engine))


def test_tables_on_two_scanned_pages_stay_two(monkeypatch, tmp_path, tesseract):
    install(monkeypatch, tmp_path, words="| Boat | Crew |\n| --- | --- |\n| Anna | 4 |\n| Berta | 5 |")
    settings = AppConfig()
    settings.ingest.ocr.scan_reader = "darkline"
    pipeline = IngestPipeline(Mock(), Mock(), config_getter=lambda: settings)
    text, _ = pipeline._extract_pdf_with_routing(scans(2))
    assert len(table_spans(text, 0, len(text))) == 2


def test_a_file_too_long_for_its_pace_goes_on_with_tesseract(monkeypatch, tmp_path, tesseract):
    install(monkeypatch, tmp_path, seconds=0.3)
    monkeypatch.setattr(ocr, "KEPT_FOR_THE_REST_SECONDS", 0.0)
    monkeypatch.setattr(ocr, "PDF_TIMEOUT_SECONDS", 2.0)
    started = time.monotonic()
    engines = [page.engine for page in read(scans(12), scan_reader="darkline")]
    # The last pages may go to Darkline again, when there is time left for them.
    assert engines[:3] == ["darkline-scan", "tesseract", "tesseract"] and len(engines) == 12
    # The file may use its 2 seconds in full. All twelve pages with Darkline would take 3.6 or more.
    assert time.monotonic() - started < 3.0


def test_the_fetch_command_keeps_only_files_with_the_right_checksum(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[3] / "scripts" / "sync-darkline.py"
    spec = importlib.util.spec_from_file_location("sync_darkline_scans", path)
    sync = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync)
    asked: list[str] = []

    def download(url: str, target: Path) -> str:
        asked.append(url)
        target.write_text(url)
        return hashlib.sha256(url.encode()).hexdigest()

    monkeypatch.setattr(sync, "_download_with_sha256", download)
    assert sync.sync_scan_models(data_dir=tmp_path) == 1
    assert len(asked) == 1 and asked[0].startswith("https://github.com/anomalyco/darkline/releases/download/")
    assert not [file for file in tmp_path.rglob("*") if file.is_file()]

    module = sync._load_darkline_module()
    module.SCAN_MODELS = {name: tuple(hashlib.sha256(f"{module.SCAN_MODELS_BASE}{name}{ending}".encode()).hexdigest() for ending in (".onnx", ".yml"))
                          for name in module.SCAN_MODELS}
    monkeypatch.setattr(sync, "_load_darkline_module", lambda: module)
    asked.clear()
    assert sync.sync_scan_models(data_dir=tmp_path) == 0 and len(asked) == 8
    assert sync.sync_scan_models(data_dir=tmp_path) == 0 and len(asked) == 8, "files that are there were fetched again"


def test_an_old_settings_file_keeps_tesseract():
    assert OCRSettings.model_validate(json.loads('{"policy": "auto"}')).scan_reader == "tesseract"

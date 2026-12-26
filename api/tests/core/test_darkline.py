"""Tests for optional darkline PDF extraction, safety limits, and Markdown handling."""

from __future__ import annotations

import importlib.util
import io
import itertools
import json
import logging
import os
import re
import stat
import sys
import textwrap
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.core import darkline, ocr, paths
from app.core.document_parser import _blocks_from_markdown, build_preview_from_document_metadata
from app.core.chunking import get_chunker
from app.core.documents import Document, DocumentStore
from app.core.ingest import IngestPipeline
from app.core.ocr import pdf_read_session
from app.core.added_lines import STORED_AS_READ
from app.core.passages import _split_markdown_table, cut_passages, repeat_table_heads
from app.core.pdf_pages import PdfPage, needs_ocr

REAL_DARKLINE = Path.home() / ".t3/projects/jr-autorag-nextgen/tools/darkline-1.5.14/x/darkline"
REAL_SAMPLE_DIR = Path.home() / ".t3/projects/jr-autorag-nextgen/data/olmocr-dev-few"
COVER = "Annual report of the harbour office. " * 18


@pytest.fixture(autouse=True)
def _clean_darkline_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv(darkline.DARKLINE_PATH_ENV, raising=False)
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    paths.set_active_data_dir(None)
    darkline.reset_darkline_cache()
    yield
    paths.set_active_data_dir(None)
    darkline.reset_darkline_cache()


def typed_page(writer: PdfWriter, text: str) -> None:
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    stream = DecodedStreamObject()
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    lines = [escaped[i : i + 80] for i in range(0, len(escaped), 80)] or [""]
    stream.set_data(("BT /F1 11 Tf 14 TL 60 720 Td " + " ".join(f"({line}) Tj T*" for line in lines) + " ET").encode())
    page[NameObject("/Contents")] = writer._add_object(stream)


def scanned_page(writer: PdfWriter, text: str) -> None:
    image = Image.new("L", (1240, 1754), 255)
    ImageDraw.Draw(image).multiline_text((120, 200), text, fill=0, font=ImageFont.load_default(size=40), spacing=20)
    buffer = io.BytesIO()
    image.save(buffer, format="PDF", resolution=150)
    writer.append(io.BytesIO(buffer.getvalue()))


def make_pdf(*pages: tuple[str, str]) -> bytes:
    writer = PdfWriter()
    for kind, text in pages:
        if kind == "typed":
            typed_page(writer, text)
        elif kind == "scan":
            scanned_page(writer, text)
        else:
            writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def make_fake_darkline(tmp_path: Path, body: str, *, name: str = "fake_darkline") -> Path:
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body).lstrip(), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def batch_line(record: dict, number: int = 1) -> str:
    """One line of Darkline's batch output: a page of its own is read that way."""
    return json.dumps({"schema": "reader.batch/1", "id": number, "exit": 0, "ok": True, "records": [record], "ms": 1.5})


def extract_pdf(content: bytes, policy: str = "off") -> tuple[str, dict[str, str], list[PdfPage]]:
    pages: list[PdfPage] = []
    pipeline = IngestPipeline(Mock(), Mock())
    text, meta = pipeline._extract_text_with_metadata(content, {"filename": "sample.pdf", "ocr_policy": policy}, pages)
    return text, meta, pages


def test_missing_darkline_uses_builtin_reader():
    content = make_pdf(("typed", COVER))
    text, meta, pages = extract_pdf(content)
    assert "harbour office" in text
    assert meta["extraction_engine"] == "pypdf"
    assert pages[0].engine == "pypdf"


def test_wrong_checksum_refuses_to_run_and_falls_back(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    marker = tmp_path / "should_not_run.txt"
    managed = paths.data_path("tools", "darkline")
    managed.parent.mkdir(parents=True, exist_ok=True)
    managed.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    managed.chmod(0o755)

    with caplog.at_level(logging.WARNING, logger="app.core.darkline"):
        text, meta, pages = extract_pdf(make_pdf(("typed", COVER)))

    assert not marker.exists()
    assert meta["extraction_engine"] == "pypdf"
    assert pages[0].engine == "pypdf"
    assert "harbour office" in text
    assert any("checksum" in record.message.lower() for record in caplog.records)


def test_checksum_is_verified_once_per_app_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    managed = paths.data_path("tools", "darkline")
    managed.parent.mkdir(parents=True, exist_ok=True)
    managed.write_text(
        f"#!{sys.executable}\nimport json\nprint(json.dumps({{'pages': [1], 'content': '<!-- page 1 -->\\n\\n{COVER}'}}))\n",
        encoding="utf-8",
    )
    managed.chmod(0o755)
    real_hash = darkline.sha256_file(managed)
    release = darkline.DarklineRelease("test", "test.tar.gz", "0" * 64, real_hash)
    monkeypatch.setattr(darkline, "current_release", lambda **_: release)

    hash_calls = 0
    original_sha256 = darkline.sha256_file

    def counting_sha256(path: Path) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return original_sha256(path)

    monkeypatch.setattr(darkline, "sha256_file", counting_sha256)
    assert darkline.resolve_darkline_binary() == managed.resolve()
    assert darkline.resolve_darkline_binary() == managed.resolve()
    assert hash_calls == 1


def test_crash_falls_back_with_one_log_line_and_no_document_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    secret_phrase = "CONFIDENTIAL_HARBOUR_LEDGER_99182"
    fake = make_fake_darkline(
        tmp_path,
        f"""
        import sys
        sys.stderr.write("fatal crash near {secret_phrase}\\n")
        sys.exit(2)
        """,
    )
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))

    with caplog.at_level(logging.WARNING, logger="app.core.darkline"):
        text, meta, _ = extract_pdf(make_pdf(("typed", f"{secret_phrase} {COVER}")))

    assert secret_phrase in text
    assert meta["extraction_engine"] == "pypdf"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert secret_phrase not in warnings[0]


def test_hang_is_killed_at_session_timeout_and_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    pid_file = tmp_path / "hung.pid"
    fake = make_fake_darkline(
        tmp_path,
        f"""
        import os, signal, time
        from pathlib import Path
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        Path({str(pid_file)!r}).write_text(str(os.getpid()))
        time.sleep(30)
        """,
    )
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))
    content = make_pdf(("typed", COVER))

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="app.core.darkline"):
        with pdf_read_session(content, total_timeout=0.35):
            text, meta, _ = extract_pdf(content)
    elapsed = time.monotonic() - started

    assert elapsed < 3.0
    assert "harbour office" in text
    assert meta["extraction_engine"] == "pypdf"
    assert pid_file.exists()
    pid = int(pid_file.read_text().strip())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert any("timed out" in r.getMessage().lower() for r in caplog.records)


def test_garbage_output_falls_back_without_leaking_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    marker = "LEAKED_GARBAGE_TOKEN_4421"
    fake = make_fake_darkline(
        tmp_path,
        f"""
        import sys
        sys.stdout.buffer.write(b"\\xff\\xfe not json {marker}")
        """,
    )
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))

    with caplog.at_level(logging.WARNING, logger="app.core.darkline"):
        text, meta, _ = extract_pdf(make_pdf(("typed", COVER)))

    assert "harbour office" in text
    assert meta["extraction_engine"] == "pypdf"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert marker not in warnings[0]


def test_100mb_output_is_capped_and_child_killed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    fake = make_fake_darkline(
        tmp_path,
        """
        import sys
        chunk = b"x" * (1024 * 1024)
        try:
            for _ in range(105):
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
        except BrokenPipeError:
            pass
        """,
    )
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="app.core.darkline"):
        text, meta, _ = extract_pdf(make_pdf(("typed", COVER)))
    elapsed = time.monotonic() - started

    assert elapsed < 5.0
    assert "harbour office" in text
    assert meta["extraction_engine"] == "pypdf"
    assert any("exceeded" in r.getMessage().lower() for r in caplog.records)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "pages": [1, 2],
            "failed_pages": [],
            "pages_without_text": [],
            "unmapped_pages": [],
            "content": f"<!-- page 1 -->\n\n{COVER}\n\n<!-- page 2 -->\n\nInjected!\n\n<!-- page 2 -->\n\n{COVER}",
        },
        {
            "pages": [1, 2],
            "failed_pages": [],
            "pages_without_text": [],
            "unmapped_pages": [],
            "content": f"<!-- page 1 -->\n\nBefore <!-- page 2 --> after {COVER}\n\n<!-- page 2 -->\n\n{COVER}",
        },
        {
            "pages": [1, 2],
            "failed_pages": [],
            "pages_without_text": [],
            "unmapped_pages": [],
            "content": f"<!-- page 1 -->\n\n{COVER}\n\n<!-- page 99 -->\n\n{COVER}",
        },
        {
            "pages": [1, 2],
            "failed_pages": [],
            "pages_without_text": [2],
            "unmapped_pages": [],
            "content": f"<!-- page 1 -->\n\n{COVER}\n\n<!-- page 2 -->\n\nSneaky text on no-text page",
        },
    ],
    ids=["duplicate-marker", "inline-marker", "unknown-page-marker", "text-on-no-text-page"],
)
def test_fake_page_markers_reject_entire_darkline_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
):
    fake = make_fake_darkline(
        tmp_path,
        f"""
        import json
        print(json.dumps({payload!r}))
        """,
    )
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))

    text, meta, pages = extract_pdf(make_pdf(("typed", COVER), ("typed", COVER)))
    assert meta["extraction_engine"] == "pypdf"
    assert all(page.engine == "pypdf" for page in pages)
    assert "Injected!" not in text
    assert "Sneaky text" not in text


@pytest.mark.parametrize("flag_field", ["failed_pages", "unmapped_pages", "pages_without_text"])
def test_page_flagged_by_darkline_keeps_builtin_text_while_other_pages_use_darkline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag_field: str,
):
    page1_pypdf = "First page original text. " + COVER
    page2_pypdf = "Second page original text. " + COVER
    page1_dl = "# First Section\n\nFirst page darkline text. " + COVER
    if flag_field == "pages_without_text":
        marker2, body2 = "<!-- page 2: no text -->", ""
    elif flag_field == "failed_pages":
        marker2, body2 = "<!-- page 2: failed -->", f"\n\nPartial failed output. {COVER}"
    else:
        marker2, body2 = "<!-- page 2 -->", "\n\nUnmapped garbled glyphs xyzzy plugh quux corge."
    payload = {
        "pages": [1, 2],
        "failed_pages": [2] if flag_field == "failed_pages" else [],
        "pages_without_text": [2] if flag_field == "pages_without_text" else [],
        "unmapped_pages": [2] if flag_field == "unmapped_pages" else [],
        "content": f"<!-- page 1 -->\n\n{page1_dl}\n\n{marker2}{body2}",
    }
    fake = make_fake_darkline(tmp_path, f"import json\nprint(json.dumps({payload!r}))\n")
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))

    text, meta, pages = extract_pdf(make_pdf(("typed", page1_pypdf), ("typed", page2_pypdf)))
    assert pages[0].engine == "darkline"
    assert pages[1].engine == "pypdf"
    assert "First page darkline text." in pages[0].text
    assert "Second page original text." in pages[1].text
    assert meta["extraction_engine"] == "darkline,pypdf"
    assert "Second page original text." in text


def test_fewer_letters_keeps_builtin_text_while_stripped_running_head_keeps_darkline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    page1_pypdf = "Running Head Page 1. " + ("Body sentence about harbour berths and tides. " * 10)
    page2_pypdf = "Running Head Page 2. " + ("Detailed ledger entries for summer moorings. " * 10)
    # Page 1 drops only the running head (~95% kept -> accept darkline).
    # It stands on one line with the text here, so it is not a line of its own that is missing.
    page1_dl = "Body sentence about harbour berths and tides. " * 10
    # Page 2 drops over half the letters (~25% kept -> reject darkline, keep pypdf).
    page2_dl = "Detailed ledger entries for summer moorings. " * 2

    payload = {
        "pages": [1, 2],
        "failed_pages": [],
        "pages_without_text": [],
        "unmapped_pages": [],
        "content": f"<!-- page 1 -->\n\n{page1_dl}\n\n<!-- page 2 -->\n\n{page2_dl}",
    }
    fake = make_fake_darkline(tmp_path, f"import json\nprint(json.dumps({payload!r}))\n")
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))

    _, meta, pages = extract_pdf(make_pdf(("typed", page1_pypdf), ("typed", page2_pypdf)))
    assert pages[0].engine == "darkline"
    assert pages[1].engine == "pypdf"
    assert "Running Head Page 1" not in pages[0].text
    assert "Running Head Page 2" in pages[1].text
    assert meta["extraction_engine"] == "darkline,pypdf"


def test_mixed_typed_and_scanned_pdf_runs_darkline_once_and_preserves_ocr_and_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    calls_file = tmp_path / "calls.txt"
    page1_dl = "# Harbour Schedule\n\n| Dock | Fee |\n| --- | --- |\n| North | 340 |\n\n" + COVER
    payload = {
        "pages": [1, 2, 3],
        "failed_pages": [],
        "pages_without_text": [2, 3],
        "unmapped_pages": [],
        "content": f"<!-- page 1 -->\n\n{page1_dl}\n\n<!-- page 2: no text -->\n\n<!-- page 3: no text -->",
    }
    fake = make_fake_darkline(
        tmp_path,
        f"""
        import json, sys
        from pathlib import Path
        with Path({str(calls_file)!r}).open("a") as f:
            f.write(" ".join(sys.argv[1:4]) + "\\n")
        print(json.dumps({payload!r}))
        """,
    )
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))
    monkeypatch.setattr(ocr, "_render_page", lambda *args, **kwargs: Image.new("L", (100, 100)))
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(
        ocr.TesseractOCRProvider,
        "read_page",
        lambda self, image: ocr.OCRPage("Scanned mooring receipt 340 euros", 0.88, "dedicated_ocr", "tesseract"),
    )

    content = make_pdf(("typed", COVER), ("scan", "Mooring receipt"), ("blank", ""))
    text, meta, pages = extract_pdf(content, policy="auto")

    # The text is read once. The other two calls ask where the words and the tables stand.
    assert calls_file.read_text().splitlines() == ["export --to md", "words --ocr off", "export --to json"]
    assert [(p.number, p.state, p.engine) for p in pages] == [
        (1, "text", "darkline"),
        (2, "ocr", "tesseract"),
        (3, "blank", "pypdf"),
    ]
    assert meta["extraction_engine"] == "darkline,tesseract"
    assert meta["pages_ocr"] == "2"
    assert meta["pages_blank"] == "3"
    assert "pages_unread" not in meta
    assert "| North | 340 |" in text
    assert "Scanned mooring receipt 340 euros" in text


def test_darkline_child_sees_clean_env_empty_cwd_and_absolute_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    report_file = tmp_path / "env_report.json"
    fake = make_fake_darkline(
        tmp_path,
        f"""
        import json, os, sys
        from pathlib import Path
        report = Path({str(report_file)!r})
        report.exists() or report.write_text(json.dumps({{
            "env": dict(os.environ),
            "cwd": os.getcwd(),
            "cwd_entries": os.listdir(os.getcwd()),
            "argv": sys.argv,
            "jobs": [json.loads(line)["args"] for line in sys.stdin],
        }}))
        print({batch_line({"pages": [1], "content": "<!-- page 1 -->" + chr(10) * 2 + COVER})!r})
        """,
    )
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-anthropic")
    monkeypatch.setenv("AUTORAG_API_KEYS", "admin-secret-key")
    monkeypatch.setenv("HF_TOKEN", "hf-secret-token")

    _, meta, _ = extract_pdf(make_pdf(("typed", COVER)))
    assert meta["extraction_engine"] == "darkline"

    report = json.loads(report_file.read_text(encoding="utf-8"))
    child_env = report["env"]
    for secret_key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AUTORAG_API_KEYS", "HF_TOKEN"):
        assert secret_key not in child_env
    assert "sk-secret" not in json.dumps(child_env)
    assert "admin-secret-key" not in json.dumps(child_env)
    assert report["cwd_entries"] == []
    assert report["argv"][1] == "batch"
    assert all(Path(job[-1]).is_absolute() for job in report["jobs"])
    assert report["jobs"][0][:-1] == [
        "export",
        "--to",
        "md",
        "--ocr",
        "off",
        "--images",
        "none",
        "--page-markers",
        "--no-cache",
        "--json",
    ]


def test_markdown_headings_tables_and_unescaped_signs_arrive_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    rows = "\n".join(
        f"| Berth {i:02d} | {100 + i * 10} euros | Active dock slip for vessel class {i:02d} |"
        for i in range(1, 26)
    )
    darkline_md = (
        "# Harbour Rules\n\n"
        "Use `file\\_name` for people\\* and keep values \\< 500 & \\> 0 \\[see note\\]. "
        + ("Vessels entering the inner basin must register with the harbour master on arrival. " * 8)
        + "\n\n## Small Tariff\n\n"
        "| Kind | Fee |\n| --- | --- |\n| Dinghy | 80 |\n| Yacht | 340 |\n\n"
        "## Large Berth Table\n\n"
        "| Berth | Fee | Notes |\n| --- | --- | --- |\n"
        f"{rows}\n"
    )
    payload = {
        "pages": [1],
        "failed_pages": [],
        "pages_without_text": [],
        "unmapped_pages": [],
        "content": f"<!-- page 1 -->\n\n{darkline_md}",
    }
    fake = make_fake_darkline(tmp_path, f"print({batch_line(payload)!r})")
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))

    # Source PDF has matching letter count so darkline is accepted.
    pdf_bytes = make_pdf(("typed", darkline.clean_darkline_markdown(darkline_md)))
    store = DocumentStore(tmp_path / "documents.db")
    try:
        pipeline = IngestPipeline(store, Mock())
        pipeline._parser_router._prefer_docling = False
        result = pipeline.ingest_file("harbour.pdf", pdf_bytes, {"ocr_policy": "off"}, sync=True)
        doc = store.get(result.document_id)
        assert doc is not None

        # Escaped signs are unescaped before storage and search.
        assert "file_name" in doc.text
        assert "file\\_name" not in doc.text
        assert "people*" in doc.text
        assert "people\\*" not in doc.text
        assert "< 500 & > 0 [see note]" in doc.text
        assert "\\<" not in doc.text
        assert "\\[" not in doc.text

        # Headings became sections and preview blocks kept headings and tables.
        assert doc.metadata["extraction_engine"] == "darkline"
        leads = [(chunk.metadata or {}).get("lead", "") for chunk in cut_passages(doc, get_chunker("semantic"), 400)]
        assert {"Small Tariff", "Large Berth Table"} <= {line for lead in leads for line in lead.splitlines()}
        assert "Section:" not in doc.text

        preview = build_preview_from_document_metadata(doc.metadata, doc.text)
        block_types = [b["type"] for b in preview["blocks"]]
        assert "heading" in block_types
        assert "table" in block_types
        assert preview["parser_engine"] == "darkline"

        # The small table stays whole in one passage. The large one is cut between rows, and each part keeps its head.
        chunks = cut_passages(doc, get_chunker("semantic"), 400)
        [small] = [chunk for chunk in chunks if "| Dinghy | 80 |" in chunk.text]
        assert "| Kind | Fee |" in small.text and "| Yacht | 340 |" in small.text
        large = [chunk for chunk in chunks if "| Berth " in chunk.text and "Active dock slip" in chunk.text]
        assert len(large) >= 2
        for chunk in large:
            assert chunk.text.startswith("| Berth | Fee | Notes |\n| --- | --- | --- |")
            assert "Large Berth Table" in chunk.metadata["lead"]
    finally:
        store.close()


def test_a_number_without_end_in_the_output_is_a_fault_like_any_other():
    long = "9" * 5000
    for raw in (f'{{"pages": [{long}], "content": ""}}', f'{{"pages": [1], "content": "<!-- page {long} -->\\n\\nText"}}', "[" * 200_000):
        assert darkline.parse_darkline_json(raw.encode()) is None


def test_lines_that_darkline_leaves_out_are_kept_once():
    page = "Tide report 4 Feb 2026\nPage {n} of 9\nHigh water comes at noon and low water at six\nDinghy 80 Yacht 340"
    theirs = "High water comes at noon\nand low water at six\n\n| Dinghy | 80 |\n| --- | --- |\n| Yacht | 340 |"
    ours = {n: page.replace("{n}", str(n)) for n in (3, 4)}
    assert darkline.lines_left_out(ours, dict.fromkeys(ours, theirs)) == {3: ["Tide report 4 Feb 2026"]}


@pytest.mark.parametrize("head", ["2024", "DRAFT", "SECRET", "FINAL", "May", "Version 7"])
def test_a_short_running_head_is_kept_and_page_numbers_are_not(head: str):
    body = "The secretary finally drafted a plan that maybe needs the conversion 70 kit."
    ours = {n: f"{head}\n{body} Part {n}.\n{n + 11}" for n in (1, 2, 3)}
    given = {n: f"{body} Part {n}." for n in ours}
    assert darkline.lines_left_out(ours, given) == {1: [head]}


def test_a_running_head_with_the_page_number_in_it_is_kept_once():
    body = "The desk pays the fare of every member who travels."
    ours = {n: f"Page {n} of 9 Fileid: rates.pdf 4 Feb\n" + (f"Rates (2025) {n + 14}" if n % 2 else f"{n + 14} Rates (2025)") + f"\n{body}"
            for n in range(1, 9)}
    left_out = darkline.lines_left_out(ours, dict.fromkeys(ours, body))
    assert left_out == {1: ["Page 1 of 9 Fileid: rates.pdf 4 Feb", "Rates (2025) 15"]}


@pytest.mark.parametrize("line", ["1", "- 715 -", "Page 66 of 120", "66 of 120"])
def test_the_page_number_of_an_excerpt_is_not_text(line: str):
    assert darkline.lines_left_out({1: f"Rates are due in May\n{line}"}, {1: "Rates are due in May"}) == {}


def test_a_number_that_may_be_a_value_is_kept():
    assert darkline.lines_left_out({1: "Rates are due in May\nTotal due\n1250"}, {1: "Rates are due in May\nTotal due"}) == {1: ["1250"]}
    for line in ("{}", "Invoice {}", "Tax invoice number {}"):
        start = 1000 if line == "{}" else 100
        ours = {n: f"{line.format(start + n)}\nBody text {n}." for n in range(1, 6)}
        given = {n: f"Body text {n}." for n in ours}
        assert darkline.lines_left_out(ours, given) == {n: [line.format(start + n)] for n in ours}


@pytest.mark.parametrize(("first", "second"), [("2024", "2025"), ("$1", "$2"), ("$ 5", "$ 6"), ("10 \u20ac", "11 \u20ac"), ("\u20b91", "\u20b92"), ("5\u00a2", "6\u00a2"), ("Report 2024", "Report 2025"), ("5%", "6%"), ("Section 3", "Section 4")])
def test_years_and_amounts_that_go_up_with_the_page_are_not_page_numbers(first: str, second: str):
    assert darkline.lines_left_out({1: f"{first}\nBody one.", 2: f"{second}\nBody two."}, {1: "Body one.", 2: "Body two."}) == {1: [first], 2: [second]}


@pytest.mark.parametrize("value", [
    "${}", "$ {}", "$    {}", "US$ {}", "US$    {}", "{} \u20ac", "\u20b9{}", "$-{}", "\u20ac -{}", "\u20ac - {}", "$({})", "({})$", "({})",
    "USD {}", "{} USD", "CHF {}", "kr {}", "Rs. {}", "{} z\u0142", "Fr. {}", ".{}", ",{}", "0.{}", "{}.5", "{}%", "{} %", "%{}",
    "{}\u2030", "{}\uff05", "-{}", "- {}", "+{}", "\u2212{}", "{}\u00b0", "{} \u00b0C", '{}"', "{}'", "{}\u2032", "'{}", "{} kg", "{} mm", "{} MB",
    "{} miles", "{}x", "No. {}", "Vol. {}", "May {}", "{} May", "#{}", "\u00a7{}", "\u2265{}", "{}\u00b2", "Total due USD {}", "{} kg of flour",
    "+ {}", "\u2212 {}", "\u00b1 {}", "> {}", "\u2265 {}", "~ {}", "= {}", "# {}", "\u00a7 {}", ". {}", "{}   %", "%   {}", "{}   \u00b0", "{} - %",
    "${} of {}", "-{} of {}", "USD   {}", "{}   USD", "{}   kg", "EUR - {}", "{}   US$", "\u20ac {} 001", "{} 000 \u20ac", "Euro {}", "Total 5% {}",
])
@pytest.mark.parametrize("pages", [1, 2, 5])
def test_a_value_that_happens_to_match_the_page_is_never_a_page_number(value: str, pages: int):
    lines = {n: value.replace("{}", str(n)) for n in range(1, pages + 1)}
    assert darkline._without_page_numbers({n: f"{line}\nBody text." for n, line in lines.items()}) == {}
    assert darkline._without_page_numbers({n: f"Body text.\n{line}" for n, line in lines.items()}) == {}


@pytest.mark.parametrize("year", [1899, 2024, 2100])
def test_a_year_alone_at_the_top_is_not_a_page_number(year: int):
    assert darkline._without_page_numbers({n: f"{year + n}\nBody text." for n in range(1, 6)}) == {}


@pytest.mark.parametrize(("line", "rest"), [
    ("Annual Report {}", "annual report"), ("Annual Report   {}", "annual report"), ("{} Annual Report", "annual report"),
    ("{}   Annual Report", "annual report"), ("Annual Report | {}", "annual report"), ("{} | Annual Report", "annual report"),
    ("Rates (2025) {}", "rates 2025"), ("Page {} of 9 Rates", "rates"), ("{}", ""), ("- {} -", ""), ("\u2013 {} \u2013", ""), ("[{}]", ""), ("| {} |", ""), ("| {}", ""), ("Page {} of 9", ""),
])
def test_a_running_page_number_is_found_at_both_ends(line: str, rest: str):
    pages = {n: f"{line.format(n + 2)}\nBody text." for n in range(1, 5)}
    assert darkline._without_page_numbers(pages) == {(n, line.format(n + 2)): rest for n in pages}


def test_a_number_in_the_middle_of_a_page_is_not_a_page_number():
    page = "Tide table\nNorth pier\nDinghy\n{}\nWind force {}\nYacht\nSouth pier\nEnd"
    assert darkline._without_page_numbers({n: page.replace("{}", str(n)) for n in range(1, 6)}) == {}


def test_a_page_that_the_text_points_to_is_not_its_own_number():
    ours = {n: f"Fees are due in May, see page {n + 11}\nBody text." for n in (1, 2)}
    left_out = darkline.lines_left_out(ours, dict.fromkeys(ours, "Body text."))
    assert left_out == {n: [f"Fees are due in May, see page {n + 11}"] for n in ours}


@pytest.mark.parametrize("line", ["Total Budget $4,500", "Updated March 2026"])
def test_a_line_whose_number_is_missing_is_kept(line: str):
    given = "The Total Budget covers staff. It was updated March last."
    assert darkline.lines_left_out({1: f"{line}\n{given}"}, {1: given}) == {1: [line]}


def test_very_long_pages_are_compared_for_a_limited_time_and_the_rest_is_kept(monkeypatch):
    monkeypatch.setattr(darkline, "_MOST_LETTERS_SEARCHED", 100_000_000)
    ours = {n: "\n".join(f"wa{n}x{i} wb{n}x{i} wc{n}x{i} wd{n}x{i}" for i in range(6_000)) for n in (1, 2)}
    # Each pair of words needs a search through both pages: page 1 has other words, page 2 has them without spaces.
    given = {1: ours[1].replace(" wb", " zb").replace(" wd", " zd"), 2: ours[2].replace(" ", "")}
    assert darkline.lines_left_out({2: ours[2][:200]}, {2: given[2][:200]}) == {}
    began = time.monotonic()
    left_out = darkline.lines_left_out(ours, given)
    assert time.monotonic() - began < 5  # It takes well under a second, and took about 8.
    assert {n: len(lines) for n, lines in left_out.items()} == {1: 6_000, 2: 6_000}


@pytest.mark.parametrize("limit", ["_MOST_LETTERS_SEARCHED", "_MOST_WORDS_COMPARED"])
def test_a_line_that_was_not_compared_does_not_hide_another(monkeypatch, limit: str):
    monkeypatch.setattr(darkline, limit, 1)
    ours = {1: "The first page says something else", 3: "$500\nTotal: +$1,000 net", 5: "-500\nTotal: -$1,000 net"}
    left_out = darkline.lines_left_out(ours, {1: "Other words", 3: "Shown on page three", 5: "Nothing of it"})
    assert left_out[5] == ["-500", "Total: -$1,000 net"]


def test_a_long_price_list_that_was_given_whole_is_not_kept_again(monkeypatch):
    monkeypatch.setattr(darkline, "_MOST_LETTERS_SEARCHED", 1)
    pages = {n: "\n".join(f"A{n} {1000 + k}" for k in range(50)) for n in range(1, 20)}
    assert darkline.lines_left_out(pages, pages) == {}


def test_a_heading_stands_alone_and_an_escaped_sign_is_not_one():
    cleaned = darkline.clean_darkline_markdown("Lead\n## Fees\nPay \\< 5 here\n\n\\# of boats is 48")
    assert cleaned == "Lead\n\n## Fees\n\nPay < 5 here\n\n\\# of boats is 48"
    assert [b.type for b in _blocks_from_markdown(cleaned)] == ["text", "heading", "text", "text"]
    assert darkline.clean_darkline_markdown("Lead\n\n \\# of boats") == "Lead\n\n\\# of boats"


def test_signs_printed_on_the_page_stay_as_they_are():
    assert darkline.clean_darkline_markdown("| &lt;b&gt; | &nbsp; |") == "| &lt;b&gt; | &nbsp; |"


def test_splitting_a_table_neither_swells_nor_leaves_long_pieces():
    def cut(table: str) -> tuple[str, list[str]]:
        text = repeat_table_heads(table, 800)
        return text, [chunk.text for chunk in cut_passages(Document("d", "Berths", text, {STORED_AS_READ: "true"}), get_chunker("fixed"), 800)]

    wide = "| " + "a long column name " * 45 + "| Fee |\n| --- | --- |\n" + "\n".join(f"| Berth {n} | {n} euros |" for n in range(500))
    text, pieces = cut(wide)
    assert sum(map(len, pieces)) < 1.1 * len(wide) and max(map(len, pieces)) <= 800
    long_cell = "| Berth | Notes |\n| --- | --- |\n| One | " + "word " * 960 + "|"
    text, pieces = cut(long_cell)
    assert max(map(len, pieces)) <= 800 and sum(piece.count("word") for piece in pieces) == 960
    assert all(piece.startswith("| Berth | Notes |") for piece in pieces)


@pytest.mark.parametrize("sign", [" | ", "|", "\t"])
@pytest.mark.parametrize("head", [4, 90])
def test_a_split_table_keeps_its_words_and_at_most_doubles(sign: str, head: int):
    rows = [sign.join(f"cell{row}x{column}y" for column in range(24)) for row in range(12)]
    lines = [sign.join(["Name"[:head].ljust(head, "e")] + ["H"] * 3), "|".join(["---"] * 4), *rows]
    if sign != "\t":
        lines = [f"|{line}|" for line in lines]
    table = "\n".join(lines)
    parts = _split_markdown_table(table, 200)
    assert max(map(len, parts)) <= 200 and sum(map(len, parts)) <= 2 * len(table)
    assert set(re.findall(r"\w+", "\n".join(parts))) == set(re.findall(r"\w+", table))
    assert all(re.search(r"cell|Name", part) for part in parts)


def test_a_paragraph_given_to_a_page_that_is_not_used_is_not_lost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    first = "The ledger of the harbour lists every boat. " * 12
    crossing = "Nineteen dinghies were sunk by the storm of March 1911.".ljust(80)
    second = "Repairs to the quay went on until the autumn. " * 12
    payload = {"pages": [1, 2], "failed_pages": [], "pages_without_text": [], "unmapped_pages": [],
               "content": f"<!-- page 1 -->\n\n{crossing}\n\n<!-- page 2 -->\n\n{second}"}
    fake = make_fake_darkline(tmp_path, f"import json\nprint(json.dumps({payload!r}))\n")
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))
    text, _, pages = extract_pdf(make_pdf(("typed", first), ("typed", crossing + second)))
    assert [page.engine for page in pages] == ["pypdf", "darkline"]
    assert text.count("Nineteen dinghies were sunk") == 1


def test_a_comment_in_other_files_is_not_a_heading():
    code = "Run this:\nmake all\n# then wait\nmake test"
    assert [b.text for b in _blocks_from_markdown(code)] == [code]


def test_blocks_from_markdown_takes_tables_out_of_the_lines_around_them():
    md = "Lead line\n\n# Heading One\n\nIntro\n| A | B |\n| --- | --- |\n| 1 | 2 |\nAfter"
    blocks = _blocks_from_markdown(md, hash_headings=True, page=2)
    assert [(b.type, b.text, b.page, b.metadata.get("heading_path")) for b in blocks] == [
        ("text", "Lead line", 2, []),
        ("heading", "Heading One", 2, ["Heading One"]),
        ("text", "Intro", 2, ["Heading One"]),
        ("table", "| A | B |\n| --- | --- |\n| 1 | 2 |", 2, ["Heading One"]),
        ("text", "After", 2, ["Heading One"]),
    ]


def test_unmapped_page_that_keeps_body_words_uses_darkline_while_corrupted_keeps_pypdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    body = "Harbour berths and mooring schedules for commercial vessels in winter. " * 6
    page1_pypdf = "x=1 " + body
    page2_pypdf = "Second page with real harbour tariff numbers. " + body
    # Page 1 is flagged unmapped only for a stray symbol; all body words match -> accept darkline.
    page1_dl = "| Berth | Season |\n| --- | --- |\n| North | Winter |\n\n" + body
    # Page 2 is flagged unmapped and its body font decoded into wrong letters -> keep pypdf.
    page2_dl = "Qzxwvu pqrts mnkjh fdcba ytrwq lkjhg. " * 12
    payload = {
        "pages": [1, 2],
        "failed_pages": [],
        "pages_without_text": [],
        "unmapped_pages": [1, 2],
        "content": f"<!-- page 1 -->\n\n{page1_dl}\n\n<!-- page 2 -->\n\n{page2_dl}",
    }
    fake = make_fake_darkline(tmp_path, f"import json\nprint(json.dumps({payload!r}))\n")
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))

    _, meta, pages = extract_pdf(make_pdf(("typed", page1_pypdf), ("typed", page2_pypdf)))
    assert pages[0].engine == "darkline"
    assert "| North | Winter |" in pages[0].text
    assert pages[1].engine == "pypdf"
    assert "Second page with real harbour tariff numbers." in pages[1].text
    assert meta["extraction_engine"] == "darkline,pypdf"


def test_pypdf_chained_glyph_names_do_not_inflate_letter_count_or_leak_left_out_lines():
    pypdf_text = "/BY/CX/CV/D9/D6/CT /BD/BM /BT/D2 /CP/D6/CR\nTemp /C040 /C176C\nNormal harbour line"
    dl_text = "Empirical methods in harbour logistics\nTemp -40 C\nNormal harbour line"
    assert darkline.comparable_letter_count(pypdf_text, engine="pypdf") < sum(c.isalnum() for c in pypdf_text)
    assert darkline.darkline_keeps_enough_letters(dl_text, pypdf_text, our_engine="pypdf")
    assert darkline.lines_left_out({1: pypdf_text}, {1: dl_text}) == {}


def test_mixed_typed_table_and_banner_image_keeps_table_and_image_ocr_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    typed_table_plain = (
        "Harbour Specification Sheet "
        "Berth North Fee 340 euros Status Active "
        "Berth South Fee 280 euros Status Active"
    )
    dl_table = (
        "# Harbour Specification Sheet\n\n"
        "| Berth | Fee | Status |\n"
        "| --- | --- | --- |\n"
        "| North | 340 euros | Active |\n"
        "| South | 280 euros | Active |"
    )
    payload = {
        "pages": [1],
        "failed_pages": [],
        "pages_without_text": [],
        "unmapped_pages": [],
        "content": f"<!-- page 1 -->\n\n{dl_table}",
    }
    fake = make_fake_darkline(tmp_path, f"print({batch_line(payload)!r})")
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))

    # Build a 1-page PDF with typed text (<400 chars) AND a large letterhead image (>=400k px).
    writer = PdfWriter()
    typed_page(writer, typed_table_plain)
    from pypdf.generic import NumberObject

    banner = DecodedStreamObject()
    banner[NameObject("/Type")] = NameObject("/XObject")
    banner[NameObject("/Subtype")] = NameObject("/Image")
    banner[NameObject("/Width")] = NumberObject(1000)
    banner[NameObject("/Height")] = NumberObject(600)
    banner.set_data(b"\x00" * 10)
    banner_ref = writer._add_object(banner)
    writer.pages[0][NameObject("/Resources")][NameObject("/XObject")] = DictionaryObject(
        {NameObject("/Banner"): banner_ref}
    )
    contents = writer.pages[0].get_contents()
    stream = DecodedStreamObject()
    stream.set_data(contents.get_data() + b" /Banner Do")
    writer.pages[0][NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)

    ocr_text = (
        "PORT AUTHORITY LETTERHEAD\n"
        "Harbour Specification Sheet\n"
        "Berth North Fee 34O euros Status Active\n"
        "Berth South Fee 280 euros Status Active\n"
        "Head Office Dockside Road 42"
    )
    monkeypatch.setattr(ocr, "_render_page", lambda *args, **kwargs: Image.new("L", (100, 100)))
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(
        ocr.TesseractOCRProvider,
        "read_page",
        lambda self, image: ocr.OCRPage(ocr_text, 0.88, "dedicated_ocr", "tesseract"),
    )

    text, meta, pages = extract_pdf(buf.getvalue(), policy="auto")
    assert pages[0].state == "ocr"
    assert "darkline" in meta["extraction_engine"]
    assert "| North | 340 euros | Active |" in text
    assert "PORT AUTHORITY LETTERHEAD" in text
    assert "Head Office Dockside Road 42" in text


def test_typed_darkline_table_page_does_not_flip_into_needs_ocr():
    # A page with a drawn table whose Markdown border characters lower readable/visible ratio.
    table = "| A | B | C |\n| --- | --- | --- |\n" + "| 1 | 2 | 3 |\n" * 12
    page = PdfPage(1, table, drawn=True, engine="darkline")
    assert not needs_ocr(page, threshold=0.65, min_characters=80)


def test_sync_script_reports_windows_clearly(capsys: pytest.CaptureFixture[str], tmp_path: Path):
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "sync-darkline.py"
    spec = importlib.util.spec_from_file_location("test_sync_darkline", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc = mod.sync_darkline(system="Windows", machine="AMD64", data_dir=tmp_path)
    captured = capsys.readouterr()
    assert rc == 0
    assert "not on Windows yet" in captured.out


@pytest.mark.skipif(not REAL_DARKLINE.is_file(), reason="real darkline 1.5.14 binary not present")
def test_real_darkline_reads_sample_pdf(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    release = darkline.current_release()
    assert release is not None
    assert darkline.sha256_file(REAL_DARKLINE) == release.binary_sha256

    sample_pdf = REAL_SAMPLE_DIR / "027c390510b2fd3364f5a382f2bc304af018_page_3_pg1.pdf"
    if not sample_pdf.is_file():
        pytest.skip("sample PDF not present")

    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(REAL_DARKLINE))
    store = DocumentStore(tmp_path / "documents.db")
    try:
        pipeline = IngestPipeline(store, Mock())
        pipeline._parser_router._prefer_docling = False
        result = pipeline.ingest_file(sample_pdf.name, sample_pdf.read_bytes(), {"ocr_policy": "off"}, sync=True)
        doc = store.get(result.document_id)
        assert doc is not None
        assert doc.metadata["extraction_engine"] == "darkline"
        assert "\\_" not in doc.text
        assert "\\*" not in doc.text
        assert "\\<" not in doc.text
        preview = build_preview_from_document_metadata(doc.metadata, doc.text)
        assert preview["parser_engine"] == "darkline"
        assert "table" in [b["type"] for b in preview["blocks"]]
    finally:
        store.close()


SCORES = "The committee looked at twelve schools between 2019 and 2023. " * 4


def test_an_unmapped_page_with_other_numbers_keeps_our_text():
    """Its words agree. The numbers are what a font without a map gets wrong."""
    def page(*scores: int) -> str:
        return SCORES + "\n" + "\n".join(f"{name} score {n} of 9" for name, n in zip(("Reading", "Writing", "History"), scores))

    ours = page(7, 2, 5) + "\nPage 38"
    assert darkline.darkline_keeps_enough_letters(page(7, 2, 5), ours, unmapped=True)
    assert not darkline.darkline_keeps_enough_letters(page(2, 7, 5), ours, unmapped=True)
    # Digits of two scripts on one page: our text has the wrong ones.
    assert darkline.darkline_keeps_enough_letters(page(7, 2, 5), page(7, 2, 5).replace("7", "\u0d6d"), unmapped=True)


def test_tables_on_pages_that_do_not_follow_each_other_are_repaired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """darkline names the places of tables for an unbroken run of pages only."""
    table = "| Item | A B |\n| --- | --- |\n| Rope | 11 12 |\n| Sail | 21 22 |\n| Oars | 31 32 |"
    rows = [("Item", "A", "B"), ("Rope", "11", "12"), ("Sail", "21", "22"), ("Oars", "31", "32")]
    words = [
        {"text": cell, "bbox": [left, 12 * k, left + 5 * len(cell), 12 * k + 10]}
        for k, row in enumerate(rows) for left, cell in zip((0, 60, 84), row, strict=True)
    ]
    fake = make_fake_darkline(
        tmp_path,
        f"""
        import json, sys
        what, pages = sys.argv[1:4], sys.argv[-2]
        table, words = {table!r}, {words!r}
        if what == ["export", "--to", "md"]:
            texts = [table, {COVER!r}, table]
            content = "\\n\\n".join(f"<!-- page {{n}} -->\\n\\n{{text}}" for n, text in enumerate(texts, 1))
            print(json.dumps({{"pages": [1, 2, 3], "failed_pages": [], "pages_without_text": [], "unmapped_pages": [], "content": content}}))
        elif "," in pages:
            sys.exit(2)
        elif what[0] == "words":
            for page in (1, 3):
                print(json.dumps({{"page": page, "words": words}}))
        else:
            region = {{"rect": [0, 0, 94, 46]}}
            print(json.dumps({{"blocks": [{{"kind": "table", "method": "stream", "region": {{**region, "page": n}}}} for n in (1, 3)]}}))
        """,
    )
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))
    pdf = tmp_path / "three.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    pages = darkline.read_pdf_with_darkline(pdf, timeout=20)
    for number in (1, 3):
        assert pages[number].splitlines()[2:] == ["| Rope | 11 | 12 |", "| Sail | 21 | 22 |", "| Oars | 31 | 32 |"]
    assert pages[2] == COVER.strip()


def one_page_answers() -> list[str]:
    """What Darkline's batch prints for a page with one table: text, words, table areas."""
    table = "| Item | A B |\n| --- | --- |\n| Rope | 11 12 |\n| Sail | 21 22 |\n| Oars | 31 32 |"
    words = [
        {"text": cell, "bbox": [left, 12 * k, left + 5 * len(cell), 12 * k + 10]}
        for k, row in enumerate(("Item A B", "Rope 11 12", "Sail 21 22", "Oars 31 32"))
        for left, cell in zip((0, 60, 84), row.split(), strict=True)
    ]
    records = [
        {"pages": [1], "content": "<!-- page 1 -->\n" + table},
        {"page": 1, "words": words},
        {"blocks": [{"kind": "table", "method": "stream", "region": {"page": 1, "rect": [0, 0, 94, 46]}}]},
    ]
    return [batch_line(record, number) for number, record in enumerate(records, 1)]


def read_one_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, **options) -> dict[int, str]:
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(make_fake_darkline(tmp_path, body)))
    darkline.reset_darkline_cache()
    pdf = tmp_path / "one.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    return darkline.read_pdf_with_darkline(pdf, expected_page_count=1, **options)


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_one_page_reads_the_words_and_table_in_one_process_in_any_order(tmp_path, monkeypatch, order):
    answers = one_page_answers()
    pages = read_one_page(tmp_path, monkeypatch, f"""
        import json, sys
        assert sys.argv[1] == "batch"
        jobs = [json.loads(line)["args"] for line in sys.stdin]
        assert [job[:3] for job in jobs] == [["export", "--to", "md"], ["words", "--ocr", "off"], ["export", "--to", "json"]]
        for line in {[answers[i] for i in order]!r}:
            print(line, flush=True)
        """)
    assert "| Rope | 11 | 12 |" in pages[1]


def test_each_command_has_its_own_limit(tmp_path, monkeypatch):
    answers = one_page_answers()
    body = f"for line in {answers!r}: print(line)"
    # The words and areas do not use up the room of the text, as with one process for each.
    text_only = len(json.dumps(json.loads(answers[0])["records"][0]))
    assert len(answers[1]) > text_only
    assert "| Rope | 11 | 12 |" in read_one_page(tmp_path, monkeypatch, body, max_output_bytes=text_only)[1]
    # Words over their limit leave the table as it was read.
    monkeypatch.setattr(darkline, "DARKLINE_MAX_OUTPUT_BYTES", len(answers[1]) - darkline._BATCH_FRAME_BYTES - 1)
    assert "| Rope | 11 12 |" in read_one_page(tmp_path, monkeypatch, body, max_output_bytes=text_only)[1]


def test_a_text_over_its_limit_is_no_page(tmp_path, monkeypatch):
    page = {"pages": [1], "content": "<!-- page 1 -->\n" + "Harbour fees. " * 60}
    assert read_one_page(tmp_path, monkeypatch, f"print({batch_line(page)!r})", max_output_bytes=512) == {}


def test_endless_output_is_stopped_and_keeps_the_complete_page(tmp_path, monkeypatch):
    monkeypatch.setattr(darkline, "DARKLINE_MAX_OUTPUT_BYTES", 4096)
    started = time.monotonic()
    pages = read_one_page(tmp_path, monkeypatch, f"""
        print({one_page_answers()[0]!r}, flush=True)
        while True:
            print("x" * 4096)
        """, max_output_bytes=4096)
    assert "| Rope | 11 12 |" in pages[1]
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("change", [{"exit": 1}, {"ok": False}, {"records": []}, {"records": ["text"]}, {"id": True}])
def test_a_failed_command_gives_no_text(tmp_path, monkeypatch, change):
    failed = json.dumps(json.loads(one_page_answers()[0]) | change)
    assert read_one_page(tmp_path, monkeypatch, f"print({failed!r})") == {}


@pytest.mark.parametrize("code", [0, 1])
def test_a_child_left_behind_is_stopped(tmp_path, monkeypatch, code):
    noted = tmp_path / "child"
    read_one_page(tmp_path, monkeypatch, f"""
        import os, sys, time
        child = os.fork()
        if not child:
            os.close(1)
            time.sleep(30)
            os._exit(0)
        with open({str(noted)!r}, "w") as file:
            file.write(str(child))
        raise SystemExit({code})
        """)
    child, until = int(noted.read_text()), time.monotonic() + 3
    while time.monotonic() < until:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    os.kill(child, 9)
    pytest.fail("the child was still alive")


@pytest.mark.parametrize("finish", ["raise SystemExit(1)", "time.sleep(5)", "import os; os.close(1); time.sleep(5)"])
def test_a_complete_page_survives_unfinished_tables(tmp_path, monkeypatch, finish):
    fake = make_fake_darkline(
        tmp_path,
        f"""
        import json, sys, time
        page = {{"pages": [1], "content": "<!-- page 1 -->\\nHarbour fees"}}
        record = json.dumps({{"schema": "reader.batch/1", "id": 1, "ok": True, "records": [page]}})
        print(record[:30], end="", flush=True)
        time.sleep(0.02)
        print(record[30:], flush=True)
        print('{{"schema":', end="", flush=True)
        {finish}
        """,
    )
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))
    monkeypatch.setattr(darkline, "_MOST_SECONDS_FOR_TABLES", 0.15)
    started = time.monotonic()
    pages = darkline.read_pdf_with_darkline(tmp_path / "one.pdf", expected_page_count=1, timeout=3)
    assert time.monotonic() - started < 2
    assert pages == {1: "Harbour fees"}


def test_an_incomplete_batch_record_is_never_a_page(tmp_path, monkeypatch):
    fake = make_fake_darkline(
        tmp_path,
        """
        import json
        page = {"pages": [1], "content": "<!-- page 1 -->\\nHarbour fees"}
        print(json.dumps({"schema": "reader.batch/1", "id": 1, "ok": True, "records": [page]}), end="")
        raise SystemExit(1)
        """,
    )
    monkeypatch.setenv(darkline.DARKLINE_PATH_ENV, str(fake))
    assert darkline.read_pdf_with_darkline(tmp_path / "one.pdf", expected_page_count=1) == {}

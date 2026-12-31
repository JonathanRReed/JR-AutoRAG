"""The CI API job installs poppler and tesseract, so the PDF evidence, page and OCR tests run there."""
from __future__ import annotations

import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def api_job_commands() -> list[str]:
    lines = (ROOT / ".github/workflows/ci.yml").read_text().splitlines()
    start = lines.index("  api:")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() and not lines[i].startswith("    ")), len(lines))
    commands = []
    for line in lines[start:end]:
        text = line.strip()
        if text.startswith("- run:"):
            commands.append(text.removeprefix("- run:").strip())
        elif commands and line.startswith("          ") and text and not text.startswith("#"):
            commands[-1] += "\n" + text
    return commands


def installs_pdf_tools(command: str) -> bool:
    words = shlex.split(command)
    if words[:1] == ["sudo"]:
        words = words[1:]
    return words[:2] == ["apt-get", "install"] and {"poppler-utils", "tesseract-ocr"} <= set(words)


def test_the_api_job_installs_poppler_and_tesseract_before_the_tests() -> None:
    commands = api_job_commands()
    installs = [
        i for i, run in enumerate(commands)
        if any(installs_pdf_tools(part) for part in run.replace("&&", "\n").splitlines())
    ]
    tests = [i for i, run in enumerate(commands) if "pytest tests/" in run]
    assert installs, "the API job does not install poppler-utils and tesseract-ocr"
    assert tests and installs[0] < tests[0]

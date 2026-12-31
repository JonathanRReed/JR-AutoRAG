"""The CI API job runs pytest across workers, so the job stays under its time limit."""
from __future__ import annotations

import shlex
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def api_job_lines() -> list[str]:
    lines = (ROOT / ".github/workflows/ci.yml").read_text().splitlines()
    start = lines.index("  api:")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() and not lines[i].startswith("    ")), len(lines))
    return lines[start:end]


def api_job_pytest_commands() -> list[list[str]]:
    commands = []
    for line in api_job_lines():
        words = shlex.split(line.strip(), comments=True)
        if words[:4] == ["uv", "run", "pytest", "tests/"]:
            commands.append(words)
    return commands


def test_the_api_job_runs_the_suite_across_workers() -> None:
    commands = api_job_pytest_commands()
    assert len(commands) == 2, commands
    for words in commands:
        assert "-n" in words and words[words.index("-n") + 1] == "auto", words
        assert "--dist" in words and words[words.index("--dist") + 1] == "loadfile", words


def test_pytest_xdist_is_a_locked_dev_dependency() -> None:
    dev = tomllib.loads((ROOT / "api/pyproject.toml").read_text())["dependency-groups"]["dev"]
    assert any(dep.startswith("pytest-xdist") for dep in dev), dev
    locked = tomllib.loads((ROOT / "api/uv.lock").read_text())["package"]
    assert any(pkg["name"] == "pytest-xdist" for pkg in locked)

"""The API reports one version, and it matches the release files.

The ``api`` project is not installed as a package (``package = false`` in
pyproject.toml, ``--no-install-project`` in the Dockerfile), so there is no
package metadata to read at runtime. ``app.__version__`` is the one place the
running service reads its version from, and this test keeps it in step with
the files a release bumps.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from app import __version__
from app.main import app

API_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = API_DIR.parent


def test_version_matches_pyproject_package_json_and_citation() -> None:
    pyproject = tomllib.loads((API_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    package_json = json.loads((REPO_DIR / "package.json").read_text(encoding="utf-8"))
    citation = re.search(r"^version:\s*(\S+)\s*$", (REPO_DIR / "CITATION.cff").read_text(encoding="utf-8"), re.M)

    assert pyproject["project"]["version"] == __version__
    assert package_json["version"] == __version__
    assert citation is not None and citation.group(1).strip("\"'") == __version__


def test_app_reports_the_package_version() -> None:
    assert app.version == __version__

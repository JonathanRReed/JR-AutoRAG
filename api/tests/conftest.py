"""Test configuration shared across suites."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Ensure the FastAPI "app" package (api/app) is importable when pytest runs
PROJECT_API_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_API_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_API_ROOT))

# Tests run without the real search models, as they do in CI. On a computer that
# has them, every test that builds the app would load about 3 GB, and Python frees
# a dropped app only when its garbage collector runs: a full run reached 27 GB.
# Hugging Face reads these when it is imported. JR_TEST_REAL_MODELS=1 keeps the models.
if os.environ.get("JR_TEST_REAL_MODELS") != "1":
    _no_models = tempfile.TemporaryDirectory(prefix="jr-autorag-no-models-")
    os.environ.update(HF_HOME=_no_models.name, HF_HUB_CACHE=_no_models.name, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("SENTENCE_TRANSFORMERS_HOME", None)

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_rate_limit_buckets():
    """Every test starts with an unused request allowance.

    The app's rate limiter is one object for the whole run, and every test
    client sends from the same address. Without this, a test fails with 429
    because of how many requests the tests before it happened to send.
    """
    from app.core.rate_limiter import get_rate_limiter

    get_rate_limiter().reset()
    yield

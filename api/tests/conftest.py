"""Test configuration shared across suites."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the FastAPI "app" package (api/app) is importable when pytest runs
PROJECT_API_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_API_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_API_ROOT))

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

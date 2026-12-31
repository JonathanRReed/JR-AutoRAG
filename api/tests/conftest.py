"""Test configuration shared across suites."""

from __future__ import annotations

import ctypes
import gc
import os
import sys
import tempfile
import threading
import weakref
from contextlib import ExitStack
from functools import wraps
from pathlib import Path

try:
    import resource
except ImportError:  # Windows has no such module.
    resource = None

# Ensure the FastAPI "app" package (api/app) is importable when pytest runs
PROJECT_API_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_API_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_API_ROOT))

# Tests run without real models, as they do in CI. On a computer that
# has them, every test that builds the app would load about 3 GB, and Python frees
# a dropped app only when its garbage collector runs: a full run reached 27 GB.
# Hugging Face reads these when it is imported. JR_TEST_REAL_MODELS=1 keeps the models.
REAL_MODELS = os.environ.get("JR_TEST_REAL_MODELS") == "1"
if not REAL_MODELS:
    _no_models = tempfile.TemporaryDirectory(prefix="jr-autorag-no-models-")
    os.environ.update(HF_HOME=_no_models.name, HF_HUB_CACHE=_no_models.name, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      JR_MODEL_DIR=os.path.join(_no_models.name, "light"))
    os.environ.pop("SENTENCE_TRANSFORMERS_HOME", None)
    # A background task such as the graph build picks any model that Ollama or LM Studio offers
    # on this computer. A closed port keeps tests away from both.
    os.environ.update(JR_OLLAMA_URL="http://127.0.0.1:9", JR_LMSTUDIO_URL="http://127.0.0.1:9")

# Each test that starts the app opens a socket for the command line. Its path must stay short.
_run_dir = tempfile.TemporaryDirectory(prefix="jr-", dir="/tmp" if os.path.isdir("/tmp") else None)
os.environ["JR_AGENT_RUN_DIR"] = _run_dir.name

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _close_test_services():
    """Tests often build services without running the app's shutdown sequence."""
    from app import services, state
    from app.core import paths, persistence, retention
    from app.core.autotune.store import ExamStore
    from app.core.documents import DocumentStore

    def track(cls):
        init = cls.__init__

        @wraps(init)
        def open_for_test(instance, *args, **kwargs):
            init(instance, *args, **kwargs)
            if cls is services.ServiceContainer:
                # A test can drop the last reference to check that its data directory lapses.
                containers.append(weakref.ref(instance))
            else:
                stores.callback(instance.close)

        patch.setattr(cls, "__init__", open_for_test)

    containers = []
    with pytest.MonkeyPatch.context() as patch, ExitStack() as stores:
        # App shutdown stops future purges. A test calling the routes directly skips startup.
        patch.setattr(retention, "_stopping", threading.Event())
        # Keep the enclosing fixture's services in place, then restore them even if a test calls monkeypatch.undo().
        for module, name in (
            (paths, "_active_dir"), (paths, "_active_owner"), (state, "_orchestrator"),
            (services, "_container"), (persistence, "_disk_query_cache"), (persistence, "_disk_embedding_cache"),
        ):
            patch.setattr(module, name, getattr(module, name))
        for cls in (services.ServiceContainer, DocumentStore, ExamStore, persistence.DiskCacheBase):
            track(cls)
        yield
        # Closing collects garbage through every loaded library, which takes longer than most tests. Python does it now and then anyway.
        patch.setattr(gc, "collect", lambda *_: 0)
        for ref in reversed(containers):
            if (container := ref()) is not None:
                container.exam.close()
                container.close()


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


@pytest.fixture(autouse=True)
def _uploads_are_open():
    """Closing an app stops the one list of uploads in this process, and only starting an app opens it again.

    A test that calls the upload route without starting an app would otherwise get a 503 from an earlier test's app.
    """
    from app.core.uploads import uploads

    uploads._stopping = False
    yield


MEMORY_LIMIT_GB = 2.0  # The suite needs about 0.5 GB without a real model.


def _peak_memory_gb() -> float:
    """The most memory this run has held at once."""
    if sys.platform != "darwin":
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    # On a Mac a model sits in graphics memory, which ru_maxrss leaves out. The figure Activity
    # Monitor shows includes it: field 30 of rusage_info_v4 is its highest value so far.
    usage = (ctypes.c_uint64 * 64)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)) != 0:
        raise OSError("macOS did not report this process's memory")
    return usage[30] / 1024**3


def pytest_runtest_logfinish(nodeid):
    """Stop the run when a test has loaded a real model in some other way."""
    if REAL_MODELS or resource is None:
        return
    peak = _peak_memory_gb()
    if peak > MEMORY_LIMIT_GB:
        pytest.exit(
            f"Stopped after {nodeid}: this run has used {peak:.1f} GB, so a test probably loaded a real search model. "
            "Give that test a stand-in model. If it needs the real one, run it alone with JR_TEST_REAL_MODELS=1.",
            returncode=1,
        )

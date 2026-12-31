"""Downloads: agreed, resumed, checked. Served by a local web server, no internet."""
import errno
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import model_store
from app.model_store import LightModel, ModelDownloadError, ModelFile, ModelIntegrityError, ModelMissing

NETWORK, WORDS = bytes(range(256)) * 9000, b'{"words": []}'


def listed(path, data):
    return ModelFile(path, len(data), hashlib.sha256(data).hexdigest())


MODEL = LightModel("test/tiny", "r" * 40, "Tiny", "MIT", "English", listed("onnx/model.onnx", NETWORK),
                   (listed("tokenizer.json", WORDS),), pad_id=0, max_tokens=8, dimensions=4, pooling="cls")


@pytest.fixture
def site(tmp_path, monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        files = {"onnx/model.onnx": NETWORK, "tokenizer.json": WORDS}
        ranges, stop_after = [], None

        def do_GET(self):
            data = self.files[self.path.split(f"/resolve/{'r' * 40}/")[1]]
            wanted = self.headers.get("Range")
            self.ranges.append(wanted)
            start = int(wanted[6:-1]) if wanted else 0
            self.send_response(206 if wanted else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            body = data[start:]
            if self.stop_after:
                body, type(self).stop_after = body[:self.stop_after], None
                self.close_connection = True
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("JR_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setitem(model_store.LIGHT_MODELS, MODEL.model_id, MODEL)

    def split(source, folder):  # the real step needs a real network
        (folder / "model.onnx").write_bytes(source.read_bytes())

    monkeypatch.setattr(model_store, "_run_split", split)
    monkeypatch.setattr(model_store, "_runtime_available", lambda: True)
    yield Handler
    server.shutdown()


def test_fetch_checks_installs_and_then_needs_no_network(site, monkeypatch):
    seen = []
    assert not model_store.installed(MODEL.model_id)
    with pytest.raises(ModelMissing):
        model_store.load_embedder(MODEL.model_id)
    folder = model_store.fetch(MODEL.model_id, lambda done, total: seen.append((done, total)))
    assert model_store.installed(MODEL.model_id)
    assert seen[-1] == (MODEL.size, MODEL.size)
    assert not (folder / "download").exists()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert model_store.fetch(MODEL.model_id) == folder


def test_broken_download_continues_where_it_stopped(site):
    site.ranges.clear()
    site.stop_after = 1_500_000
    with pytest.raises(ModelDownloadError, match="again to continue"):
        model_store.fetch(MODEL.model_id)
    assert not model_store.installed(MODEL.model_id)
    part = model_store.model_dir(MODEL) / "download" / "onnx" / "model.onnx.part"
    have = part.stat().st_size
    assert 0 < have <= 1_500_000
    model_store.fetch(MODEL.model_id)
    assert f"bytes={have}-" in site.ranges
    assert model_store.installed(MODEL.model_id)


def test_wrong_content_is_deleted_and_not_installed(site, monkeypatch):
    monkeypatch.setitem(site.files, "onnx/model.onnx", NETWORK[:-1] + b"x")
    with pytest.raises(ModelDownloadError, match="does not match"):
        model_store.fetch(MODEL.model_id)
    assert not model_store.installed(MODEL.model_id)
    assert not list(model_store.store_dir().rglob("*.part"))
    monkeypatch.setitem(site.files, "onnx/model.onnx", NETWORK)
    model_store.fetch(MODEL.model_id)


def test_offline_setting_and_damaged_install(site, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ModelDownloadError, match="nothing was downloaded"):
        model_store.fetch(MODEL.model_id)
    assert site.ranges == [] or not model_store.installed(MODEL.model_id)
    monkeypatch.delenv("HF_HUB_OFFLINE")
    folder = model_store.fetch(MODEL.model_id)
    (folder / "model.onnx").write_bytes(b"cut")
    assert not model_store.installed(MODEL.model_id)
    (folder / "ready.json").write_text(json.dumps([]))
    assert not model_store.installed(MODEL.model_id)


def test_pins_are_complete():
    for model in model_store.LIGHT_MODELS.values():
        assert len(model.revision) == 40
        assert model.licence in {"MIT", "Apache-2.0"}
        for item in filter(None, (model.onnx, model.onnx_arm64, *model.files)):
            assert len(item.sha256) == 64 and item.size > 0


def test_ready_json_drops_pinned_files_and_code_pins_are_truth(site):
    folder = model_store.fetch(MODEL.model_id)
    state = json.loads((folder / "ready.json").read_text())
    assert set(state) == {"source", "derived"}
    assert "tokenizer.json" not in state["derived"]
    assert "model.onnx" in state["derived"]
    # Even if ready.json is untouched, removing a pinned file makes installed() False.
    (folder / "tokenizer.json").unlink()
    assert not model_store.installed(MODEL.model_id)


def test_wrong_hash_is_refused_before_load_and_repaired_by_fetch(site, tmp_path):
    folder = model_store.fetch(MODEL.model_id)
    # Same-size corruption of a pinned file (tokenizer.json)
    bad = b"X" * len(WORDS)
    (folder / "tokenizer.json").write_bytes(bad)
    with pytest.raises(ModelIntegrityError) as exc_info:
        model_store.load_embedder(MODEL.model_id)
    msg = str(exc_info.value)
    assert model_store.GET_COMMAND in msg
    assert str(tmp_path) not in msg

    # Repairing via fetch re-downloads and restores a valid install.
    model_store.fetch(MODEL.model_id)
    assert (folder / "tokenizer.json").read_bytes() == WORDS

    # Same-size corruption of a derived file (model.onnx) is also refused.
    (folder / "model.onnx").write_bytes(b"Y" * len(NETWORK))
    with pytest.raises(ModelIntegrityError) as exc_info2:
        model_store.load_embedder(MODEL.model_id)
    assert model_store.GET_COMMAND in str(exc_info2.value)
    assert str(tmp_path) not in str(exc_info2.value)


def test_hash_check_runs_once_per_process(site, monkeypatch):
    folder = model_store.fetch(MODEL.model_id)
    real_digest = model_store._digest
    calls = []

    def counting_digest(path):
        calls.append(path.name)
        return real_digest(path)

    monkeypatch.setattr(model_store, "_digest", counting_digest)
    assert model_store.verify_installed(MODEL) == folder
    first_count = len(calls)
    assert first_count == 2  # tokenizer.json and model.onnx
    assert model_store.verify_installed(MODEL) == folder
    assert len(calls) == first_count  # cached for this process

    # Same size, other content: a file that changed after its check is checked again.
    network = folder / "model.onnx"
    replacement = folder / "other"
    replacement.write_bytes(bytes(len(network.read_bytes())))
    replacement.replace(network)
    with pytest.raises(ModelIntegrityError):
        model_store.verify_installed(MODEL)


@pytest.mark.parametrize("planted", ["download", "download/onnx/model.onnx.part"])
def test_a_download_never_follows_a_link_out_of_the_model_folder(site, tmp_path, planted):
    outside = tmp_path / "outside"
    link = model_store.model_dir(MODEL) / planted
    link.parent.mkdir(parents=True)
    if planted == "download":
        outside.mkdir()
    else:
        outside.write_bytes(b"mine")
    link.symlink_to(outside)
    with pytest.raises(ModelIntegrityError):
        model_store.fetch(MODEL.model_id)
    assert list(outside.iterdir()) == [] if outside.is_dir() else outside.read_bytes() == b"mine"


def test_paths_leaving_model_folder_are_refused(site, tmp_path):
    folder = model_store.fetch(MODEL.model_id)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(WORDS)

    # Symlink escaping folder for a pinned file
    (folder / "tokenizer.json").unlink()
    (folder / "tokenizer.json").symlink_to(outside)
    assert not model_store.installed(MODEL.model_id)
    with pytest.raises(ModelIntegrityError):
        model_store.verify_installed(MODEL, remember=False)

    # Path traversal in ready.json derived map
    (folder / "tokenizer.json").unlink()
    (folder / "tokenizer.json").write_bytes(WORDS)
    state = json.loads((folder / "ready.json").read_text())
    state["derived"]["../outside.txt"] = {"size": len(WORDS), "sha256": hashlib.sha256(WORDS).hexdigest()}
    (folder / "ready.json").write_text(json.dumps(state))
    assert not model_store.installed(MODEL.model_id)
    with pytest.raises(ModelIntegrityError):
        model_store.verify_installed(MODEL, remember=False)

    # Traversal in a LightModel file spec
    bad_model = LightModel(
        "test/escape", "e" * 40, "Escape", "MIT", "English",
        listed("../escape.onnx", NETWORK), (listed("tokenizer.json", WORDS),),
        pad_id=0, max_tokens=8, dimensions=4, pooling="cls",
    )
    with pytest.raises(ModelIntegrityError):
        model_store._safe_path(folder, bad_model.onnx.path)


def test_two_processes_fetching_same_model_download_once(tmp_path):
    """Two OS processes fetch at once: the second waits on the folder lock and finds it installed."""
    requests = []
    req_lock = threading.Lock()
    first_started = threading.Event()

    class SlowHandler(BaseHTTPRequestHandler):
        files = {"onnx/model.onnx": NETWORK, "tokenizer.json": WORDS}

        def do_GET(self):
            rel = self.path.split(f"/resolve/{'r' * 40}/")[1]
            with req_lock:
                requests.append(rel)
            if rel == "onnx/model.onnx":
                first_started.set()
                time.sleep(0.4)
            data = self.files[rel]
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        script = (
            "import hashlib, sys; from pathlib import Path; "
            "from app import model_store; "
            "from app.model_store import LightModel, ModelFile; "
            "net = bytes(range(256)) * 9000; words = b'{\"words\": []}'; "
            "m = LightModel('test/tiny', 'r'*40, 'Tiny', 'MIT', 'English', "
            "ModelFile('onnx/model.onnx', len(net), hashlib.sha256(net).hexdigest()), "
            "(ModelFile('tokenizer.json', len(words), hashlib.sha256(words).hexdigest()),), "
            "pad_id=0, max_tokens=8, dimensions=4, pooling='cls'); "
            "model_store.LIGHT_MODELS[m.model_id] = m; "
            "model_store._runtime_available = lambda: True; "
            "model_store._run_split = lambda src, fld: (fld / 'model.onnx').write_bytes(src.read_bytes()); "
            "print(model_store.fetch(m.model_id))"
        )
        env = {
            **os.environ,
            "HF_ENDPOINT": f"http://127.0.0.1:{server.server_port}",
            "JR_MODEL_DIR": str(tmp_path / "models"),
        }
        env.pop("HF_HUB_OFFLINE", None)
        api_dir = str(Path(__file__).resolve().parents[2])
        p1 = subprocess.Popen([sys.executable, "-c", script], cwd=api_dir, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert first_started.wait(10)
        p2 = subprocess.Popen([sys.executable, "-c", script], cwd=api_dir, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out1, err1 = p1.communicate(timeout=15)
        out2, err2 = p2.communicate(timeout=15)
        assert p1.returncode == 0, err1
        assert p2.returncode == 0, err2
        assert out1.strip() == out2.strip()
        assert requests == ["onnx/model.onnx", "tokenizer.json"]
    finally:
        server.shutdown()


def test_unwritable_model_folder_returns_plain_message_without_host_paths(site, tmp_path, monkeypatch):
    locked_root = tmp_path / "readonly"
    locked_root.mkdir()
    locked_root.chmod(0o555)
    monkeypatch.setenv("JR_MODEL_DIR", str(locked_root / "models"))
    try:
        with pytest.raises(ModelDownloadError) as exc_info:
            model_store.fetch(MODEL.model_id)
        msg = str(exc_info.value)
        assert "not writable" in msg.lower()
        assert str(tmp_path) not in msg
        assert str(locked_root) not in msg
    finally:
        locked_root.chmod(0o755)


def test_full_disk_returns_plain_message_and_leaves_no_half_file(site, tmp_path, monkeypatch):
    real_open = Path.open
    triggered = False

    class FullDiskWriter:
        def __init__(self, inner):
            self._inner = inner

        def write(self, data):
            nonlocal triggered
            if not triggered:
                triggered = True
                self._inner.write(data[:100])
                raise OSError(errno.ENOSPC, "No space left on device", str(tmp_path / "secret.part"))
            return self._inner.write(data)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

    def fake_open(self, mode="r", *args, **kwargs):
        handle = real_open(self, mode, *args, **kwargs)
        if self.name.endswith(".part") and "b" in mode and ("w" in mode or "a" in mode):
            return FullDiskWriter(handle)
        return handle

    monkeypatch.setattr(Path, "open", fake_open)
    with pytest.raises(ModelDownloadError) as exc_info:
        model_store.fetch(MODEL.model_id)
    msg = str(exc_info.value)
    assert "disk space" in msg.lower()
    assert str(tmp_path) not in msg
    assert not list(model_store.store_dir().rglob("*.part"))
    # Next try succeeds cleanly now that space is available.
    model_store.fetch(MODEL.model_id)
    assert model_store.installed(MODEL.model_id)


def test_reply_larger_than_pinned_is_refused_and_leaves_no_part_file(site, tmp_path, monkeypatch):
    # Case 1: server declares larger Content-Length than pinned size
    monkeypatch.setitem(site.files, "onnx/model.onnx", NETWORK + b"extra-bytes")
    with pytest.raises(ModelDownloadError) as exc_info:
        model_store.fetch(MODEL.model_id)
    msg = str(exc_info.value)
    assert "more data than expected" in msg.lower()
    assert str(tmp_path) not in msg
    assert not list(model_store.store_dir().rglob("*.part"))

    # Case 2: server omits Content-Length and streams more bytes than pinned size
    class OversizedStream:
        status_code = 200
        headers: dict[str, str] = {}

        def raise_for_status(self):
            pass

        def iter_bytes(self, _size):
            yield NETWORK[:1000]
            yield NETWORK[1000:] + b"overflow"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeClient:
        def stream(self, *_args, **_kwargs):
            return OversizedStream()

    target = model_store.model_dir(MODEL) / "download" / "onnx" / "model.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ModelDownloadError) as exc_info2:
        model_store._download(FakeClient(), "http://example.invalid/model", target, MODEL.onnx, lambda _n: None)
    assert "more data than expected" in str(exc_info2.value).lower()
    assert str(tmp_path) not in str(exc_info2.value)
    assert not list(model_store.store_dir().rglob("*.part"))

    # Next try with valid data succeeds cleanly.
    monkeypatch.setitem(site.files, "onnx/model.onnx", NETWORK)
    model_store.fetch(MODEL.model_id)
    assert model_store.installed(MODEL.model_id)


@pytest.mark.parametrize(("device", "together"), [("mps:0", 1), ("cpu", 4)])
def test_models_on_an_apple_gpu_take_turns(device: str, together: int):
    """PyTorch ends the whole app when several threads use an Apple GPU at once."""
    running, most, count = 0, 0, threading.Lock()
    all_in = threading.Barrier(4)

    class Model:
        def __init__(self) -> None:
            self.device = device

        def encode(self, texts, **_options):
            nonlocal running, most
            with count:
                running += 1
                most = max(most, running)
            try:
                all_in.wait(timeout=0.05)  # Everybody meets here, unless they take turns.
            except threading.BrokenBarrierError:
                pass
            with count:
                running -= 1
            return texts

        predict = encode

    models = [model_store.shared_model((device, kind), Model) for kind in ("embedder", "reranker")]
    calls = [call for model in models for call in (model.encode, model.predict)]
    answers: list = []
    threads = [threading.Thread(target=lambda call=call: answers.append(call(["a"]))) for call in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert answers == [["a"]] * 4
    assert most == together


@pytest.mark.parametrize(("device", "gb", "expected"), [
    ("mps:0", 16, [2, 4]),
    ("mps:0", 8, [2, 3, 4]),
    ("cpu", 16, []),
    ("cuda:0", 16, []),
])
def test_release_unused_apple_gpu_memory_between_batches(monkeypatch, device, gb, expected):
    batches, releases = [], []
    driver = iter([1_100_000_000, 3_000_000_000, 2_000_000_000, 3_000_000_000])
    mps = SimpleNamespace(
        current_allocated_memory=lambda: 1_000_000_000,
        driver_allocated_memory=lambda: next(driver),
        recommended_max_memory=lambda: gb * 1_000_000_000,
        empty_cache=lambda: releases.append(len(batches)),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(mps=mps))

    class Model:
        hook = None

        def register_forward_hook(self, hook, **kwargs):
            assert self.hook is None
            self.hook = hook

        def encode(self, texts):
            for start in range(0, len(texts), 4):
                batch = texts[start:start + 4]
                batches.append(batch)
                if self.hook:
                    assert self.hook(self, (batch,), batch) is None
            return texts

        predict = encode

    model = Model()
    model.device = device
    model_store.take_turns_on_apple_gpu(model)
    model_store.take_turns_on_apple_gpu(model)
    assert model.encode(list(range(9))) == list(range(9))
    assert model.predict([10]) == [10]
    assert list(map(len, batches)) == [4, 4, 1, 1]
    assert releases == expected


def test_the_model_runtime_is_told_to_report_nothing():
    """In a new process, because the runtime looks at this when it is loaded."""
    env = {name: value for name, value in os.environ.items() if name != "ORT_DISABLE_TELEMETRY"}
    code = "import app.model_store, os; print(os.environ.get('ORT_DISABLE_TELEMETRY'))"
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.strip() == "1"

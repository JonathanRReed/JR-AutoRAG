"""Downloads: agreed, resumed, checked. Served by a local web server, no internet."""
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app import model_store
from app.model_store import LightModel, ModelDownloadError, ModelFile, ModelMissing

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
        for item in (model.onnx, *model.files):
            assert len(item.sha256) == 64 and item.size > 0

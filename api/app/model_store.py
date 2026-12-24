"""Pinned small models: what they are, where they live, and how to fetch them.

Nothing here downloads on its own. ``fetch`` runs only when someone asks: through
Settings, or ``python -m app.model_store get`` (``bun run models:get``). Each file has a
fixed revision, size and SHA-256. A broken download continues where it stopped.

After the check, the ONNX file is rewritten once so its weights sit in a separate file
that ONNX Runtime maps into memory. That halves the memory of a loaded model.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GET_COMMAND = "bun run models:get"


class ModelMissing(RuntimeError):
    """The weights are not on this computer."""


class ModelDownloadError(RuntimeError):
    """A download failed or did not match its pinned hash."""


@dataclass(frozen=True)
class ModelFile:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class LightModel:
    model_id: str
    revision: str
    label: str
    licence: str
    languages: str
    onnx: ModelFile
    files: tuple[ModelFile, ...]
    pad_id: int
    max_tokens: int
    dimensions: int = 0  # 0 for a reranker
    pooling: str = ""
    head: bool = False
    onnx_arm64: ModelFile | None = None  # same weights, faster on ARM

    @property
    def network(self) -> ModelFile:
        arm = platform.machine().lower() in {"arm64", "aarch64"}
        return self.onnx_arm64 if arm and self.onnx_arm64 else self.onnx

    @property
    def downloads(self) -> tuple[ModelFile, ...]:
        return (self.network, *self.files)

    @property
    def size(self) -> int:
        return sum(f.size for f in self.downloads)


def _ettin(size: str, revision: str, onnx: ModelFile, arm: ModelFile, *head: ModelFile) -> LightModel:
    return LightModel(
        f"cross-encoder/ettin-reranker-{size}-v1", revision, f"Ettin reranker {size.upper()}", "Apache-2.0", "English",
        onnx, (ModelFile("tokenizer.json", 3583327, "28c5e078e4c52aa37cf0e6de1a212878f3dbd58dd1c70466298efe0b6b86db35"), *head),
        pad_id=50283, max_tokens=1024, head=True, onnx_arm64=arm)


LIGHT_MODELS: dict[str, LightModel] = {model.model_id: model for model in (
    LightModel(
        "hotchpotch/bekko-embedding-v1-a8m", "c721113d59a1d91b447450324f51c4b3332c924a",
        "Bekko a8m · small and fast", "MIT", "many languages",
        ModelFile("onnx/model.onnx", 130099079, "96d8cc6199e96357b21b2fb12f6d7ffd2d4abc7b182fe94b5468fbd6dc819af7"),
        (ModelFile("tokenizer.json", 34363442, "8bd47075711f75a143d1b78e01a41cc65c1c591b00d3cfeffc23db07adce1392"),),
        pad_id=0, max_tokens=8192, dimensions=384, pooling="mean"),
    LightModel(
        "hotchpotch/bekko-embedding-v1-a25m", "44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c",
        "Bekko a25m · small", "MIT", "many languages",
        ModelFile("onnx/model.onnx", 199300251, "d676a3d4f769e63de4bf6778068761eced1721f29b1b6909e94b3f9544e2edd3"),
        (ModelFile("tokenizer.json", 34363442, "8bd47075711f75a143d1b78e01a41cc65c1c591b00d3cfeffc23db07adce1392"),),
        pad_id=0, max_tokens=8192, dimensions=384, pooling="mean"),
    LightModel(
        "ibm-granite/granite-embedding-97m-multilingual-r2", "d0638e6c9b1f30388df3fd3187951b547c422883",
        "Granite 97M · small", "Apache-2.0", "many languages",
        ModelFile("onnx/model_quint8_avx2.onnx", 98247878, "a6022dd8220ea6f6595562a1328ee216f4a94faa55362f2f4747c80f1e78772e"),
        (ModelFile("tokenizer.json", 25301672, "4f2842d568e2724370aec203652a42ac783c7937f8347a1a2cc7506d71f1582f"),),
        pad_id=179935, max_tokens=8192, dimensions=384, pooling="cls"),
    _ettin(
        "17m", "9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6",
        ModelFile("onnx/model_quint8_avx2.onnx", 17127703, "3f567dda364320baa51b274a41ec8cbbdf34f685c86d398f6b3b4df60fe0cc02"),
        ModelFile("onnx/model_qint8_arm64.onnx", 17127704, "b485f6bf9da93544a6caee44c3170d12db4d5aa35350ea21d1dfd4a8281ed903"),
        ModelFile("2_Dense/model.safetensors", 262232, "85e9596d9250a871deb159fb5db6979e910b4cf181d05c806733c49bc43d47c8"),
        ModelFile("3_LayerNorm/model.safetensors", 2200, "de99fa351fb4badb74b56e85fa70b5bbd3fcf4d0e74de79eb749dba1e9e28b4a"),
        ModelFile("4_Dense/model.safetensors", 1172, "654827171b89c76d19d663162243f38d63d1ba812ac1ec9c1b36512f1a8e9ce8")),
    _ettin(
        "32m", "b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd",
        ModelFile("onnx/model_quint8_avx2.onnx", 32416083, "7ca231b98dc591122774127865a293aae90b9a2ccb148afe8c2587d03703f8d0"),
        ModelFile("onnx/model_qint8_arm64.onnx", 32416083, "92cdd69ba25685f50b13663f83724d6e8cc77344bb7c0441a26a428564b1c2f6"),
        ModelFile("2_Dense/model.safetensors", 589912, "ae4d8431b8ed8afeda16dd51608c4cb7e0f810724a91423dbbb867c047285000"),
        ModelFile("3_LayerNorm/model.safetensors", 3224, "3e8b5ae0d2716b538d0cdd8664bef438f20a09a1b79654fc09f19560197d3274"),
        ModelFile("4_Dense/model.safetensors", 1684, "03aa39279659756a52fb02cd569b97f2d1fb0d8036ab74d45c4736f358389e01")),
)}


def model_bytes(model_id: str) -> int:
    """Download size of a light model. KeyError for any other model."""
    return LIGHT_MODELS[model_id].size


def store_dir() -> Path:
    chosen = os.environ.get("JR_MODEL_DIR")
    if chosen:
        return Path(chosen).expanduser().absolute()
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "jr-autorag" / "models"
    return Path.home() / ".cache" / "jr-autorag" / "models"


def model_dir(model: LightModel) -> Path:
    return store_dir() / model.model_id.replace("/", "--") / model.revision


def _read_state(folder: Path) -> dict:
    try:
        state = json.loads((folder / "ready.json").read_text(encoding="utf-8"))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def installed(model_id: str) -> bool:
    """True when every prepared file is there with the size it had after its check."""
    model = LIGHT_MODELS[model_id]
    folder = model_dir(model)
    state = _read_state(folder)
    if state.get("source") != model.network.sha256:
        return False
    try:
        return all((folder / name).stat().st_size == size for name, size in state["files"].items())
    except (OSError, KeyError, AttributeError):
        return False


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _download(client, url: str, target: Path, wanted: ModelFile, report: Callable[[int], None]) -> None:
    """Fetch one file to ``target``, continuing an earlier partial download."""
    import httpx

    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > wanted.size:
        part.unlink()
        have = 0
    if have < wanted.size:
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with client.stream("GET", url, headers=headers) as reply:
                reply.raise_for_status()
                if reply.status_code != 206:
                    have = 0  # The server sent the whole file again.
                with part.open("ab" if have else "wb") as stream:
                    for block in reply.iter_bytes(1 << 20):
                        have += len(block)
                        if have > wanted.size:
                            break
                        stream.write(block)
                        report(have)
        except httpx.HTTPError as error:
            raise ModelDownloadError(
                f"The download of {target.name} stopped ({type(error).__name__}). Run it again to continue.") from error
    if part.stat().st_size < wanted.size:
        raise ModelDownloadError(f"The download of {target.name} is incomplete. Run it again to continue.")
    if part.stat().st_size != wanted.size or _digest(part) != wanted.sha256:
        part.unlink()
        raise ModelDownloadError(f"{target.name} does not match its known hash, so it was deleted. Run it again.")
    os.replace(part, target)


def _split_weights(source: Path, folder: Path) -> None:
    """Write model.onnx plus weights.bin. Weights in their own file can be memory-mapped."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    options.optimized_model_filepath = str(folder / "model.onnx")
    options.add_session_config_entry("session.optimized_model_external_initializers_file_name", "weights.bin")
    options.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
    options.log_severity_level = 3
    ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])


def _run_split(source: Path, folder: Path) -> None:
    """Run _split_weights in its own process: it needs the whole model in memory for a moment."""
    result = subprocess.run(
        [sys.executable, "-c", "import sys; from pathlib import Path; from app.model_store import _split_weights; "
         "_split_weights(Path(sys.argv[1]), Path(sys.argv[2]))", str(source), str(folder)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    if result.returncode:
        raise ModelDownloadError(f"The model was downloaded but could not be prepared: {result.stderr.strip()[-300:]}")


_fetch_lock = threading.Lock()


def fetch(model_id: str, on_progress: Callable[[int, int], None] | None = None) -> Path:
    """Download, check and prepare a model. Returns its folder. Safe to call again."""
    import httpx

    model = LIGHT_MODELS[model_id]
    folder = model_dir(model)
    with _fetch_lock:
        if installed(model_id):
            return folder
        if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}:
            raise ModelDownloadError("HF_HUB_OFFLINE is set, so nothing was downloaded.")
        raw = folder / "download"
        raw.mkdir(parents=True, exist_ok=True)
        base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        done = 0
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30, read=60)) as client:
            for item in model.downloads:
                target = raw / item.path
                target.parent.mkdir(parents=True, exist_ok=True)
                if not (target.exists() and _digest(target) == item.sha256):
                    before = done
                    _download(client, f"{base}/{model.model_id}/resolve/{model.revision}/{item.path}", target, item,
                              lambda n, before=before: on_progress(before + n, model.size) if on_progress else None)
                done += item.size
                if on_progress:
                    on_progress(done, model.size)
        prepare(model_id)
        return folder


def prepare(model_id: str) -> None:
    """Turn checked downloads into the files that are loaded, then drop the originals."""
    model = LIGHT_MODELS[model_id]
    folder = model_dir(model)
    raw = folder / "download"
    _run_split(raw / model.network.path, folder)
    kept = ["model.onnx"] + (["weights.bin"] if (folder / "weights.bin").exists() else [])
    for item in model.files:
        target = folder / item.path
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(raw / item.path, target)
        kept.append(item.path)
    state = {"source": model.network.sha256, "files": {name: (folder / name).stat().st_size for name in kept}}
    temporary = folder / "ready.json.tmp"
    temporary.write_text(json.dumps(state), encoding="utf-8")
    os.replace(temporary, folder / "ready.json")
    shutil.rmtree(raw)


def remove(model_id: str) -> None:
    shutil.rmtree(model_dir(LIGHT_MODELS[model_id]).parent, ignore_errors=True)


def _folder_of(model: LightModel) -> Path:
    if not installed(model.model_id):
        raise ModelMissing(f"{model.label} is not on this computer")
    return model_dir(model)


# Sessions in use. Engines that want the same model share one.
# One model load at a time in the whole process. Loads that overlap each hold a full
# set of weights, so a few engines starting together can use up the memory.
LOAD_LOCK = threading.RLock()
# Every embedder and reranker in use, by kind, name and settings. The references are
# weak: a model leaves the memory when the last engine using it lets go.
_loaded: weakref.WeakValueDictionary[tuple, Any] = weakref.WeakValueDictionary()


def shared_model(key: tuple, load: Callable[[], Any]) -> Any:
    """The model already in use under this key, or a newly loaded one."""
    with LOAD_LOCK:
        model = _loaded.get(key)
        if model is None:
            model = load()
            try:
                _loaded[key] = model
            except TypeError:
                pass  # This object allows no weak reference, so one engine keeps it.
        return model


def can_load_again(model: Any) -> bool:
    """True for a model that came from ``shared_model``, or a wrapper around one."""
    inner = getattr(model, "model", None)
    return any(known is model or known is inner for known in list(_loaded.values()))


def models_in_use() -> list[tuple]:
    """The keys of the models that are in memory now."""
    return list(_loaded)


def load_embedder(model_id: str):
    from .light_runtime import OnnxEmbedder

    model = LIGHT_MODELS[model_id]
    folder = _folder_of(model)
    return shared_model(("embedder", model_id, folder), lambda: OnnxEmbedder(
        folder / "model.onnx", folder / "tokenizer.json", pad_id=model.pad_id, max_tokens=model.max_tokens,
        pooling=model.pooling, dimensions=model.dimensions, prepared=True))


def load_reranker(model_id: str):
    from .light_runtime import OnnxReranker

    model = LIGHT_MODELS[model_id]
    folder = _folder_of(model)
    return shared_model(("reranker", model_id, folder), lambda: OnnxReranker(
        folder / "model.onnx", folder / "tokenizer.json", pad_id=model.pad_id, max_tokens=model.max_tokens,
        head_dir=folder if model.head else None, prepared=True))


def chosen_models() -> list[str]:
    """The models the saved settings use, or the defaults on a new install."""
    from .core.config_store import ConfigStore
    from .core.paths import configured_data_dir

    path = configured_data_dir() / "config.json"
    if path.exists():
        retrieval = ConfigStore(path).read().retrieval
    else:
        from .schemas.config import RetrievalDefaults

        retrieval = RetrievalDefaults()
    return [retrieval.embedding_model] + ([retrieval.reranker_model] if retrieval.use_reranking else [])


def fetch_any(model_id: str, on_progress: Callable[[int, int], None] | None = None) -> None:
    """Fetch a light model, or any other local model through the Hugging Face cache."""
    if model_id in LIGHT_MODELS:
        fetch(model_id, on_progress)
        return
    from huggingface_hub import snapshot_download

    from .embedding_profiles import EMBEDDING_PROFILES

    profile = EMBEDDING_PROFILES.get(model_id)
    snapshot_download(repo_id=model_id, revision=profile.revision if profile else None)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m app.model_store", description="Get or list local search models.")
    parser.add_argument("action", choices=("get", "list"))
    parser.add_argument("models", nargs="*", help="model names; without any, the models your settings use")
    args = parser.parse_args(argv)
    if args.action == "list":
        for model in LIGHT_MODELS.values():
            state = "installed" if installed(model.model_id) else "not installed"
            print(f"{model.model_id}  {model.size / 1e6:.0f} MB  {model.licence}  {model.languages}  {state}")
        return 0
    for model_id in args.models or chosen_models():
        if model_id in LIGHT_MODELS and installed(model_id):
            print(f"{model_id}: already installed")
            continue
        size = f" ({LIGHT_MODELS[model_id].size / 1e6:.0f} MB)" if model_id in LIGHT_MODELS else ""
        print(f"{model_id}{size}: downloading to {store_dir() if model_id in LIGHT_MODELS else 'the Hugging Face cache'}")
        shown = -1

        def progress(done: int, total: int) -> None:
            nonlocal shown
            share = done * 100 // total
            if share != shown and (share % 5 == 0 or sys.stdout.isatty()):
                shown = share
                print(f"\r  {share:3d}%  {done / 1e6:.0f} of {total / 1e6:.0f} MB", end="", flush=True)

        try:
            fetch_any(model_id, progress)
        except Exception as error:
            print(f"\n  {error}", file=sys.stderr)
            return 1
        print(f"\r{model_id}: ready" + " " * 20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

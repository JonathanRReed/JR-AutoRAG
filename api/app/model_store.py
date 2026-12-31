"""Pinned small models: what they are, where they live, and how to fetch them.

Nothing here downloads on its own. ``fetch`` runs only when someone asks: through
Settings, or ``python -m app.model_store get`` (``bun run models:get``). Each file has a
fixed revision, size and SHA-256. A broken download continues where it stopped.

After the check, the ONNX file is rewritten once so its weights sit in a separate file
that ONNX Runtime can map into memory.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import functools
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

GET_COMMAND = "bun run models:get"
EXTRA_COMMAND = "bun run api:sync:ml"
NEEDS_EXTRA = f"This model needs the optional PyTorch packages. Install them with: {EXTRA_COMMAND}, or choose a light model."
NEEDS_RUNTIME = ("The light models need ONNX Runtime, which is not installed. Run: bun run api:sync. "
                 f"It has no version for Macs with an Intel processor; there, use another model after: {EXTRA_COMMAND}")


class ModelMissing(RuntimeError):
    """The weights are not on this computer."""


class ModelIntegrityError(RuntimeError):
    """An installed model file is missing, damaged, or unsafe."""


class ModelDownloadError(RuntimeError):
    """A download failed or did not match its pinned hash."""


@dataclasses.dataclass(frozen=True)
class ModelFile:
    path: str
    size: int
    sha256: str


@dataclasses.dataclass(frozen=True)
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
    repo: str = ""  # Where it comes from, when that isn't its name here.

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
        "Bekko a8m · smallest", "MIT", "many languages",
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
    _ettin(
        "68m", "d166fa88ddde3c42bc3ee92f7df476d941c8204a",
        ModelFile("onnx/model_quint8_avx2.onnx", 69276379, "32972293b8c229a906129aee4feb08fee3df993f9e5ed247179c94bcbbaae06a"),
        ModelFile("onnx/model_qint8_arm64.onnx", 69276379, "9bb96642058588a4bd85204ff0eadc9b673e2a0efa77ac503838ac97e76f7c8d"),
        ModelFile("2_Dense/model.safetensors", 1048664, "ee9b8a9186fffb05cea0cd73e2ccfc8a4bf641c075d8f304e5c4e4f5fe0716d0"),
        ModelFile("3_LayerNorm/model.safetensors", 4248, "3906f4be69408f4f370c7bfdc2de6ef825d4d1f4da4f01221d831336c0e3a91a"),
        ModelFile("4_Dense/model.safetensors", 2196, "1a391820f020c8fc3efb1da894e1719cfdfb8a6c73d214f34f5b1802bac8b9dd")),
)}
_SMALL = LIGHT_MODELS["cross-encoder/ettin-reranker-32m-v1"]
# For shelves. The small file rounds so much on x86 processors that it often puts other files first than on ARM.
_WHOLE = dataclasses.replace(
    _SMALL, model_id=f"{_SMALL.model_id}-full", repo=_SMALL.model_id, label=f"{_SMALL.label} · uncompressed", onnx_arm64=None,
    onnx=ModelFile("onnx/model.onnx", 127737036, "31061d9f54e8303f5d95cf3433dcf99f50d5f6de283c3b8357452be8c824142f"))
LIGHT_MODELS[_WHOLE.model_id] = _WHOLE


def store_dir() -> Path:
    chosen = os.environ.get("JR_MODEL_DIR")
    if chosen:
        return Path(chosen).expanduser().absolute()
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "jr-autorag" / "models"
    return Path.home() / ".cache" / "jr-autorag" / "models"


_DERIVED_FILES = ("model.onnx", "weights.bin")
_HEX_CHARS = frozenset("0123456789abcdef")
_verified_lock = threading.Lock()
_verified: set[tuple] = set()


def _forget_verified(model_id: str) -> None:
    with _verified_lock:
        _verified.difference_update({entry for entry in _verified if entry[0] == model_id})


def _safe_path(folder: Path, relative: str) -> Path:
    """Resolve ``relative`` inside ``folder``, refusing any path or symlink that leaves it."""
    if not isinstance(relative, str) or not relative or "\x00" in relative or "\\" in relative:
        raise ModelIntegrityError("Refused unsafe model file path.")
    rel = Path(relative)
    if rel.is_absolute() or not rel.parts or any(part in {"", ".", ".."} or ":" in part for part in rel.parts):
        raise ModelIntegrityError("Refused unsafe model file path.")
    base = folder.resolve()
    current = folder
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ModelIntegrityError("Refused symlink inside model folder.")
    target = folder / rel
    resolved = target.resolve()
    if resolved == base or not resolved.is_relative_to(base):
        raise ModelIntegrityError("Refused model file path outside its folder.")
    return target


def model_dir(model: LightModel) -> Path:
    if not model.model_id or not model.revision or ".." in model.model_id or ".." in model.revision:
        raise ModelIntegrityError("Refused unsafe model identifier.")
    return _safe_path(store_dir(), f"{model.model_id.replace('/', '--')}/{model.revision}")


def _read_state(folder: Path) -> dict:
    try:
        path = _safe_path(folder, "ready.json")
        state = json.loads(path.read_text(encoding="utf-8"))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError, ModelIntegrityError):
        return {}


def _parse_derived(model: LightModel, folder: Path) -> dict[str, tuple[int, str]] | None:
    """Return validated derived file expectations from ``ready.json``, or None if invalid."""
    state = _read_state(folder)
    if state.get("source") != model.network.sha256:
        return None
    derived = state.get("derived")
    if not isinstance(derived, dict) or "model.onnx" not in derived:
        return None
    out: dict[str, tuple[int, str]] = {}
    for name, entry in derived.items():
        if name not in _DERIVED_FILES or not isinstance(entry, dict):
            return None
        size, digest = entry.get("size"), entry.get("sha256")
        if type(size) is not int or size <= 0:
            return None
        if not isinstance(digest, str) or len(digest) != 64 or not set(digest) <= _HEX_CHARS:
            return None
        out[name] = (size, digest)
    weights = folder / "weights.bin"
    if (weights.exists() or weights.is_symlink()) and "weights.bin" not in out:
        return None
    return out


def _repair_message(model: LightModel, detail: str) -> str:
    return (
        f"{model.label} could not be verified ({detail}) and was not loaded. "
        f"Repair it by running: {GET_COMMAND} {model.model_id} (or delete and download it again in Settings)."
    )


def _files_installed(model: LightModel, folder: Path) -> bool:
    """True when every pinned and derived file is inside ``folder`` with its expected size."""
    derived = _parse_derived(model, folder)
    if derived is None:
        return False
    try:
        for item in model.files:
            path = _safe_path(folder, item.path)
            if not path.is_file() or path.stat().st_size != item.size:
                return False
        for name, (size, _) in derived.items():
            path = _safe_path(folder, name)
            if not path.is_file() or path.stat().st_size != size:
                return False
    except (OSError, ModelIntegrityError):
        return False
    return True


def _runtime_available() -> bool:
    """True when ONNX Runtime is installed so light models can run."""
    return importlib.util.find_spec("onnxruntime") is not None


def installed(model_id: str) -> bool:
    """True when every pinned and derived file is there with its expected size."""
    model = LIGHT_MODELS[model_id]
    try:
        folder = model_dir(model)
    except ModelIntegrityError:
        return False
    return _files_installed(model, folder)


def verify_installed(model: LightModel, *, remember: bool = True) -> Path:
    """Check SHA-256 of every pinned and derived file once per process before loading."""
    folder = model_dir(model)
    ready_file = folder / "ready.json"
    if not folder.exists() or (not ready_file.exists() and not ready_file.is_symlink()
                               and not (folder / "model.onnx").exists()):
        raise ModelMissing(f"{model.label} is not on this computer")

    derived = _parse_derived(model, folder)
    if derived is None:
        raise ModelIntegrityError(_repair_message(model, "ready.json is missing or invalid"))

    expected = {item.path: (item.size, item.sha256) for item in model.files} | derived

    # Taken before the check, so a file that changes later, or meanwhile, is checked again.
    stamps = []
    for name in expected:
        with contextlib.suppress(OSError):
            state = (folder / name).stat()
            stamps.append((name, state.st_ino, state.st_size, state.st_mtime_ns))
    cache_key = (model.model_id, folder.resolve(), model.network.sha256, tuple(stamps))
    if remember:
        with _verified_lock:
            if cache_key in _verified:
                return folder

    for name, (size, sha256) in expected.items():
        try:
            path = _safe_path(folder, name)
        except ModelIntegrityError as exc:
            raise ModelIntegrityError(_repair_message(model, "file path leaves the model folder")) from exc
        if not path.is_file():
            raise ModelIntegrityError(_repair_message(model, f"{name} is missing"))
        try:
            if path.stat().st_size != size or _digest(path) != sha256:
                raise ModelIntegrityError(_repair_message(model, f"{name} does not match its known hash"))
        except OSError as exc:
            raise ModelIntegrityError(_repair_message(model, f"{name} could not be read")) from exc

    if remember:
        with _verified_lock:
            _verified.add(cache_key)
    return folder


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _storage_error(error: OSError, action: str = "save the model") -> ModelDownloadError:
    """Plain message for filesystem failures without exposing paths on this computer."""
    if error.errno == errno.ENOSPC:
        return ModelDownloadError(f"Not enough free disk space to {action}. Free some space and try again.")
    if isinstance(error, PermissionError) or error.errno in {errno.EACCES, errno.EPERM, errno.EROFS}:
        return ModelDownloadError(
            f"Cannot {action} because the model folder is not writable. "
            "Check folder permissions or set JR_MODEL_DIR to a writable folder."
        )
    return ModelDownloadError(f"Could not {action} because of a storage error ({type(error).__name__}). Try again.")


def _cleanup_derived(folder: Path) -> None:
    for name in (*_DERIVED_FILES, "ready.json.tmp"):
        with contextlib.suppress(OSError):
            (folder / name).unlink(missing_ok=True)


def _download(client, url: str, target: Path, wanted: ModelFile, report: Callable[[int], None]) -> None:
    """Fetch one file to ``target``, continuing an earlier partial download."""
    import httpx

    part = _safe_path(target.parent, target.name + ".part")
    try:
        have = part.stat().st_size if part.exists() else 0
        if have > wanted.size:
            part.unlink(missing_ok=True)
            have = 0
        if have < wanted.size:
            headers = {"Range": f"bytes={have}-"} if have else {}
            oversized = False
            try:
                with client.stream("GET", url, headers=headers) as reply:
                    if reply.status_code == 416:
                        part.unlink(missing_ok=True)
                        raise ModelDownloadError(
                            f"Could not resume {target.name}, so the partial file was removed. Run it again."
                        )
                    reply.raise_for_status()
                    if reply.status_code != 206:
                        have = 0  # The server sent the whole file again.
                    declared = reply.headers.get("Content-Length")
                    if declared is not None:
                        try:
                            expected_more = int(declared)
                        except ValueError:
                            expected_more = None
                        if expected_more is not None and have + expected_more > wanted.size:
                            part.unlink(missing_ok=True)
                            raise ModelDownloadError(
                                f"The server sent more data than expected for {target.name}, "
                                "so the download was stopped. Run it again."
                            )
                    with part.open("ab" if have else "wb") as stream:
                        for block in reply.iter_bytes(1 << 20):
                            if have + len(block) > wanted.size:
                                oversized = True
                                break
                            stream.write(block)
                            have += len(block)
                            report(have)
            except httpx.HTTPError as error:
                raise ModelDownloadError(
                    f"The download of {target.name} stopped ({type(error).__name__}). Run it again to continue."
                ) from error
            if oversized:
                part.unlink(missing_ok=True)
                raise ModelDownloadError(
                    f"The server sent more data than expected for {target.name}, "
                    "so the download was stopped. Run it again."
                )
        size = part.stat().st_size
        if size < wanted.size:
            raise ModelDownloadError(f"The download of {target.name} is incomplete. Run it again to continue.")
        if size != wanted.size or _digest(part) != wanted.sha256:
            part.unlink(missing_ok=True)
            raise ModelDownloadError(f"{target.name} does not match its known hash, so it was deleted. Run it again.")
        os.replace(part, target)
    except OSError as error:
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        raise _storage_error(error, f"save {target.name}") from error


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
        _cleanup_derived(folder)
        stderr = result.stderr
        if "No space left on device" in stderr or "ENOSPC" in stderr:
            raise ModelDownloadError("Not enough free disk space to prepare the model. Free some space and try again.")
        if "Permission denied" in stderr or "Read-only file system" in stderr or "EACCES" in stderr:
            raise ModelDownloadError(
                "Cannot prepare the model because the model folder is not writable. "
                "Check folder permissions or set JR_MODEL_DIR to a writable folder."
            )
        raise ModelDownloadError("The model was downloaded but could not be prepared.")


def _clear_damaged_files(folder: Path) -> None:
    """Remove installed model files inside ``folder`` while keeping any active lock file."""
    if not folder.exists():
        return
    for child in list(folder.iterdir()):
        if child.name == ".lock":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def fetch(model_id: str, on_progress: Callable[[int, int], None] | None = None) -> Path:
    """Download, check and prepare a model. Returns its folder. Safe to call again."""
    from filelock import FileLock
    import httpx

    if not _runtime_available():
        raise ModelDownloadError(NEEDS_RUNTIME)
    model = LIGHT_MODELS[model_id]
    folder = model_dir(model)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        file_lock = FileLock(str(folder / ".lock"))
    except OSError as error:
        raise _storage_error(error) from error
    try:
        with file_lock:
            try:
                return verify_installed(model, remember=False)
            except ModelMissing:
                pass
            except ModelIntegrityError:
                _forget_verified(model_id)
                if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}:
                    raise ModelDownloadError("HF_HUB_OFFLINE is set, so nothing was downloaded.")
                _clear_damaged_files(folder)
            if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}:
                raise ModelDownloadError("HF_HUB_OFFLINE is set, so nothing was downloaded.")
            raw = _safe_path(folder, "download")
            raw.mkdir(parents=True, exist_ok=True)
            base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
            done = 0
            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30, read=60)) as client:
                for item in model.downloads:
                    target = _safe_path(raw, item.path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not (target.exists() and _digest(target) == item.sha256):
                        before = done
                        _download(client, f"{base}/{model.repo or model.model_id}/resolve/{model.revision}/{item.path}", target, item,
                                  lambda n, before=before: on_progress(before + n, model.size) if on_progress else None)
                    done += item.size
                    if on_progress:
                        on_progress(done, model.size)
            prepare(model_id)
            return folder
    except OSError as error:
        raise _storage_error(error) from error


def prepare(model_id: str) -> None:
    """Turn checked downloads into the files that are loaded, then drop the originals."""
    model = LIGHT_MODELS[model_id]
    folder = model_dir(model)
    _forget_verified(model_id)
    raw = _safe_path(folder, "download")
    temporary = folder / "ready.json.tmp"
    try:
        _run_split(_safe_path(raw, model.network.path), folder)
        derived: dict[str, dict[str, Any]] = {}
        for name in _DERIVED_FILES:
            path = _safe_path(folder, name)
            if path.exists():
                derived[name] = {"size": path.stat().st_size, "sha256": _digest(path)}
        if "model.onnx" not in derived:
            raise ModelDownloadError("The model was downloaded but could not be prepared.")
        state = {"source": model.network.sha256, "derived": derived}
        temporary.write_text(json.dumps(state), encoding="utf-8")
        for item in model.files:
            source = _safe_path(raw, item.path)
            target = _safe_path(folder, item.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
        os.replace(temporary, folder / "ready.json")
    except OSError as error:
        _cleanup_derived(folder)
        raise _storage_error(error, "prepare the model") from error
    except BaseException:
        _cleanup_derived(folder)
        raise
    shutil.rmtree(raw, ignore_errors=True)


def remove(model_id: str) -> None:
    _forget_verified(model_id)
    shutil.rmtree(model_dir(LIGHT_MODELS[model_id]).parent, ignore_errors=True)


# Sessions in use. Engines that want the same model share one.
# One model load at a time in the whole process. Loads that overlap each hold a full
# set of weights, so a few engines starting together can use up the memory.
LOAD_LOCK = threading.RLock()
# Every embedder and reranker in use, by kind, name and settings. The references are
# weak: a model leaves the memory when the last engine using it lets go.
_loaded: weakref.WeakValueDictionary[tuple, Any] = weakref.WeakValueDictionary()


_APPLE_GPU_TURN = threading.RLock()


def _release_apple_gpu_cache(model: Any, inputs: Any, output: Any) -> None:
    """Check after each batch, even when one encode call processes a whole document."""
    from torch import mps

    # Keep the weights and live tensors out of the budget. Reuse small buffers, but
    # don't keep a set of large buffers for every different passage length.
    spare = mps.driver_allocated_memory() - mps.current_allocated_memory()
    if spare > mps.recommended_max_memory() // 16:
        mps.empty_cache()


def take_turns_on_apple_gpu(model: Any) -> Any:
    """The model, with one call at a time on an Apple GPU, over all models. Other devices stay as they are.

    One question can search from several threads. PyTorch then changes the same table of GPU programs from each of
    them, and the whole app ends without a message.
    """
    if not str(getattr(model, "device", "")).startswith("mps") or getattr(model, "_takes_turns", False):
        return model

    def in_turn(call: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(call)
        def wait_then_call(*args: Any, **options: Any) -> Any:
            with _APPLE_GPU_TURN:
                return call(*args, **options)
        return wait_then_call

    if hasattr(model, "register_forward_hook"):
        model.register_forward_hook(_release_apple_gpu_cache, always_call=True)
    for name in ("encode", "predict"):
        if hasattr(model, name):
            setattr(model, name, in_turn(getattr(model, name)))
    model._takes_turns = True
    return model


def shared_model(key: tuple, load: Callable[[], Any]) -> Any:
    """The model already in use under this key, or a newly loaded one."""
    with LOAD_LOCK:
        model = _loaded.get(key)
        if model is None:
            model = take_turns_on_apple_gpu(load())
            try:
                _loaded[key] = model
            except TypeError:
                pass  # This object allows no weak reference, so one engine keeps it.
        return model


def can_load_again(model: Any) -> bool:
    """True for a model that came from ``shared_model``, or a wrapper around one."""
    inner = getattr(model, "model", None)
    return any(known is model or known is inner for known in list(_loaded.values()))


def _ready_folder(model: LightModel) -> Path:
    if not _runtime_available():
        raise RuntimeError(NEEDS_RUNTIME)
    return verify_installed(model)


def load_embedder(model_id: str):
    from .light_runtime import OnnxEmbedder

    model = LIGHT_MODELS[model_id]
    folder = _ready_folder(model)
    return shared_model(("embedder", model_id, folder), lambda: OnnxEmbedder(
        folder / "model.onnx", folder / "tokenizer.json", pad_id=model.pad_id, max_tokens=model.max_tokens,
        pooling=model.pooling, dimensions=model.dimensions, prepared=True, model_id=model_id))


def load_reranker(model_id: str):
    from .light_runtime import OnnxReranker

    model = LIGHT_MODELS[model_id]
    folder = _ready_folder(model)
    return shared_model(("reranker", model_id, folder), lambda: OnnxReranker(
        folder / "model.onnx", folder / "tokenizer.json", pad_id=model.pad_id, max_tokens=model.max_tokens,
        head_dir=folder if model.head else None, prepared=True, model_id=model_id))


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
    if importlib.util.find_spec("sentence_transformers") is None:
        raise ModelDownloadError(NEEDS_EXTRA)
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
        has_rt = _runtime_available()
        for model in LIGHT_MODELS.values():
            if not has_rt:
                state = "unavailable (onnxruntime not installed)"
            elif installed(model.model_id):
                state = "installed"
            else:
                state = "not installed"
            print(f"{model.model_id}  {model.size / 1e6:.0f} MB  {model.licence}  {model.languages}  {state}")
        return 0
    for model_id in args.models or chosen_models():
        if model_id in LIGHT_MODELS:
            if not _runtime_available():
                print(f"{model_id}: {NEEDS_RUNTIME}", file=sys.stderr)
                return 1
            try:
                verify_installed(LIGHT_MODELS[model_id], remember=False)
                print(f"{model_id}: already installed")
                continue
            except (ModelMissing, ModelIntegrityError):
                pass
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

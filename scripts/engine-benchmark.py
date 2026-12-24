"""Measure what the retrieval engine costs: start-up, indexing, memory, disk, install.

It runs one checkout of the API at a time, in fresh processes, with that checkout's
own default settings, so an old and a new version can be compared on one machine:

  python scripts/engine-benchmark.py --corpus scifact.dev.json --out results.jsonl \
      --side old=/path/to/old/api --side new=/path/to/new/api --runs 3

Sides alternate within each run. Every record carries the machine load at the time.
The corpus file is the evals format: {"documents": [{id, title, text}], "questions": [{text}]}.
Models must already be on this machine; nothing is downloaded.

Measurements (choose with --measure):
  index    passages per second for the whole corpus, then the time to add one document,
           peak memory of that process, and bytes on disk per passage
  startup  a real uvicorn start on that index: first /healthz, first answered /query,
           first moment the embedding model takes part
  search   engine latency p50 and p95 on that index, and peak memory while searching
  large    the same latency on 50,000 made-up passages with random vectors
  install  a new Python environment from the lock file, plus the default model files
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

MEASURES = ("index", "startup", "search", "large", "install")


# --- shared helpers -----------------------------------------------------------

def peak_memory(pid: int) -> dict[str, float]:
    """Highest memory of a live process so far, in MB.

    On macOS "footprint" is what Activity Monitor shows: it counts GPU buffers and
    leaves out file pages the system can drop. "rss" counts those file pages too.
    """
    out: dict[str, float] = {}
    if sys.platform == "darwin":
        class Usage(ctypes.Structure):  # struct rusage_info_v4, <sys/resource.h>
            _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(35)]

        usage = Usage()
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        if lib.proc_pid_rusage(pid, 4, ctypes.byref(usage)) == 0:
            # f0.. = user, system, pkg_idle, interrupt, pageins, wired, resident, footprint, ...
            out["rss_now"] = usage.f6 / 1e6
            out["footprint_now"] = usage.f7 / 1e6
            out["footprint_peak"] = usage.f28 / 1e6
    else:
        status = Path(f"/proc/{pid}/status")
        if status.exists():
            found = dict(re.findall(r"(VmHWM|VmRSS):\s+(\d+) kB", status.read_text()))
            out["rss_peak"] = int(found.get("VmHWM", 0)) / 1e3
            out["rss_now"] = int(found.get("VmRSS", 0)) / 1e3
    if pid == os.getpid():
        import resource

        scale = 1e6 if sys.platform == "darwin" else 1e3
        out["rss_peak"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    return {key: round(value, 1) for key, value in out.items()}


def tree_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def disk_report(data: Path, passages: int) -> dict:
    """Index bytes. The stored documents themselves are not index and are left out."""
    parts = {}
    for f in sorted(data.rglob("*")):
        if f.is_file() and ("indexes" in f.parts or f.name.startswith("embedding_cache")):
            parts[f.name] = f.stat().st_size
    total = sum(parts.values())
    return {"index_bytes": total, "bytes_per_passage": round(total / max(1, passages), 1), "files": parts}


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def load_corpus(path: Path, documents: int) -> tuple[list[dict], list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["documents"][:documents], [q["text"] for q in data["questions"]]


# --- worker side: runs inside the checkout being measured ----------------------

def wait_for_models(engine, seconds: float = 180) -> None:
    waiter = getattr(engine, "wait_for_models", None)
    if callable(waiter):
        waiter(seconds)
    if engine._embedder is None:
        raise SystemExit("The embedding model did not load, so this would not measure the default setup.")


def worker_index(args) -> dict:
    documents, _ = load_corpus(args.corpus, args.documents + 1)
    started = time.perf_counter()
    import app.main  # noqa: F401  (the API process holds all of this)
    from app.services import get_container

    container = get_container()
    engine = container.retrieval_engine
    wait_for_models(engine)
    ready = time.perf_counter() - started
    idle = peak_memory(os.getpid())
    store = container.document_store
    stored = [store.add(title=d["title"], text=d["text"]) for d in documents]
    # The last document is kept back and added on its own afterwards.
    extra = stored.pop()
    store.delete(extra.id)
    begun = time.perf_counter()
    engine.index_documents(stored)
    bulk = time.perf_counter() - begun
    passages = len(engine._chunks)
    if engine._embeddings is None or len(engine._embeddings) != passages:
        raise SystemExit("The dense index is incomplete.")
    peak = peak_memory(os.getpid())
    extra = store.add(title=extra.title, text=extra.text)
    begun = time.perf_counter()
    engine.index_documents([extra])
    one = time.perf_counter() - begun
    from app.core.persistence import close_disk_caches

    close_disk_caches()
    store.close()
    return {
        "documents": len(stored), "passages": passages, "seconds": round(bulk, 3),
        "passages_per_second": round(passages / bulk, 1), "add_one_document_seconds": round(one, 3),
        "ready_seconds": round(ready, 2), "memory_idle": idle, "memory": peak,
        "model": container.config_store.read().retrieval.embedding_model,
        **disk_report(Path(os.environ["JR_DATA_DIR"]), len(engine._chunks)),
    }


def run_queries(engine, questions: list[str], top_k: int = 5) -> list[float]:
    import asyncio

    async def go() -> list[float]:
        times = []
        for question in questions:
            begun = time.perf_counter()
            found = await engine.query(question, top_k=top_k)
            times.append((time.perf_counter() - begun) * 1000)
            if not found:
                raise SystemExit("A search returned nothing.")
        return times

    return asyncio.run(go())


def latency(times: list[float]) -> dict:
    return {"queries": len(times), "p50_ms": round(statistics.median(times), 1),
            "p95_ms": round(percentile(times, 0.95), 1)}


def worker_search(args) -> dict:
    _, questions = load_corpus(args.corpus, 1)
    import app.main  # noqa: F401
    from app.services import get_container

    engine = get_container().retrieval_engine
    wait_for_models(engine)
    run_queries(engine, questions[:5])  # warm up
    times = run_queries(engine, questions[5:5 + args.queries])
    return {"passages": len(engine._chunks), **latency(times), "memory": peak_memory(os.getpid())}


class RandomVectors:
    """Stands in for the embedder while the made-up passages are indexed."""

    supports_semantic_chunking = False

    def __init__(self, real, dimensions: int) -> None:
        import numpy as np

        self.real, self.rng, self.dimensions = real, np.random.default_rng(7), dimensions

    def encode(self, texts, **_):
        import numpy as np

        rows = self.rng.standard_normal((len(texts), self.dimensions), dtype=np.float32)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def worker_large(args) -> dict:
    documents, questions = load_corpus(args.corpus, 6000)
    from app.core.bq_hybrid_retrieval import BQHybridRetrievalEngine
    from app.core.chunking import ChunkingStrategy
    from app.core.documents import DocumentStore
    from app.schemas.config import AppConfig
    from app.services import _build_retrieval_config

    config = _build_retrieval_config(AppConfig())
    # One paragraph per passage: every passage is longer than one character.
    config.chunking_strategy, config.chunk_size = ChunkingStrategy.FIXED, 1
    store = DocumentStore(Path(os.environ["JR_DATA_DIR"]) / "large.db")
    engine = BQHybridRetrievalEngine(store, config, persist_path=None)
    if callable(getattr(engine, "start_loading", None)):
        engine.start_loading()
    wait_for_models(engine)
    dimensions = len(engine._embedder.encode(["one"], convert_to_numpy=True)[0])
    rng = random.Random(7)
    sentences = [s for d in documents for s in re.split(r"(?<=[.])\s+", d["text"]) if 40 < len(s) < 400]
    size = 500
    for part in range(args.large // size):
        text = "\n\n".join(" ".join(rng.sample(sentences, 3)) for _ in range(size))
        store.add(title=f"Made-up document {part}", text=re.sub(r"[ \t]+", " ", text))
    real = engine._embedder
    engine._embedder = RandomVectors(real, dimensions)
    engine.build()
    engine._embedder = real
    if len(engine._chunks) != len(engine._embeddings):
        raise SystemExit("The dense index is incomplete.")
    run_queries(engine, questions[:5])
    full = latency(run_queries(engine, questions[5:5 + args.queries]))
    engine._reranker, reranker = None, engine._reranker
    lookup = latency(run_queries(engine, questions[5:5 + args.queries]))  # query vectors now cached
    engine._reranker = reranker
    return {"passages": len(engine._chunks), **full, "without_models": lookup, "memory": peak_memory(os.getpid())}


def worker_models(args) -> dict:
    """Bytes of the default model files this checkout needs."""
    from app.schemas.config import RetrievalDefaults

    defaults = RetrievalDefaults()
    names = [defaults.embedding_model] + ([defaults.reranker_model] if defaults.use_reranking else [])
    sizes = {}
    for name in names:
        try:
            from app.model_store import model_bytes

            sizes[name] = model_bytes(name)
        except (ImportError, KeyError):
            from huggingface_hub import snapshot_download

            folder = Path(snapshot_download(name, local_files_only=True))
            sizes[name] = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    return {"models": sizes, "model_bytes": sum(sizes.values())}


WORKERS = {"index": worker_index, "search": worker_search, "large": worker_large, "models": worker_models}


# --- parent side ----------------------------------------------------------------

def environment(api: Path, data: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AUTORAG_", "JR_"))}
    env.update(JR_DATA_DIR=str(data), PYTHONPATH=str(api), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               AUTORAG_RATE_LIMIT_ENABLED="false", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="true")
    if os.environ.get("JR_MODEL_DIR"):
        env["JR_MODEL_DIR"] = os.environ["JR_MODEL_DIR"]
    return env


def call_worker(name: str, side: dict, data: Path, args) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json") as result:
        command = [side["python"], str(Path(__file__).resolve()), "--worker", name, "--corpus", str(args.corpus),
                   "--out", result.name, "--documents", str(args.documents), "--queries", str(args.queries),
                   "--large", str(args.large)]
        done = subprocess.run(command, env=environment(side["api"], data), cwd=data, text=True,
                              capture_output=True, timeout=900)
        if done.returncode:
            raise RuntimeError(f"{name} failed for {side['name']}:\n{done.stdout[-1500:]}\n{done.stderr[-2500:]}")
        return json.loads(Path(result.name).read_text())


def get_json(url: str, payload: dict | None = None, timeout: float = 120) -> tuple[int, dict]:
    request = urllib.request.Request(url, headers={"Content-Type": "application/json"},
                                     data=json.dumps(payload).encode() if payload is not None else None)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.status, json.load(reply)
    except urllib.error.HTTPError as error:
        return error.code, {}
    except (OSError, ValueError):
        return 0, {}


def measure_startup(side: dict, data: Path, args) -> dict:
    _, questions = load_corpus(args.corpus, 1)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log = data / "startup.log"
    out: dict = {}
    with log.open("w") as stream:
        begun = time.perf_counter()
        process = subprocess.Popen([side["python"], "-m", "uvicorn", "app.main:app", "--port", str(port)],
                                   env=environment(side["api"], data), cwd=data, stdout=stream, stderr=stream)
        try:
            def passed() -> float:
                return round(time.perf_counter() - begun, 3)

            asked = 0
            while passed() < 240 and "model_ready_seconds" not in out:
                if process.poll() is not None:
                    raise RuntimeError(f"the API stopped:\n{log.read_text()[-2500:]}")
                if "healthz_seconds" not in out:
                    if get_json(f"{url}/healthz", timeout=2)[0] != 200:
                        time.sleep(0.02)
                        continue
                    out["healthz_seconds"] = passed()
                if "first_answer_seconds" not in out:
                    status, reply = get_json(f"{url}/query", {"question": questions[asked % len(questions)]})
                    asked += 1
                    if status == 200 and reply.get("chunks"):
                        out["first_answer_seconds"] = passed()
                    else:
                        time.sleep(0.05)
                    continue
                _, state = get_json(f"{url}/readyz")
                if state.get("checks", {}).get("embedding_model", {}).get("status") == "ok":
                    out["model_ready_seconds"] = passed()
                else:
                    time.sleep(0.05)
            out["memory"] = peak_memory(process.pid)
        finally:
            process.terminate()
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    if "model_ready_seconds" not in out:
        raise RuntimeError(f"no ready API in 240 s: {out}\n{log.read_text()[-2500:]}")
    return out


def wheel_bytes(lock: Path, site: Path, python_tag: str) -> int:
    """Size of the wheels this environment was made from, read from the lock file."""
    import tomllib

    packages = {p["name"]: p for p in tomllib.loads(lock.read_text())["package"]}
    platform = {"darwin": "macosx", "win32": "win"}.get(sys.platform, "linux")
    machine = {"darwin": ("arm64", "universal2")}.get(sys.platform, (os.uname().machine,))
    total = 0
    for info in site.glob("*.dist-info"):
        name = re.sub(r"[-_.]+", "-", info.name.rsplit("-", 1)[0].removesuffix(".dist-info")).lower()
        wheels = packages.get(name, {}).get("wheels", [])

        def fits(wheel: dict) -> bool:
            file = wheel["url"].rsplit("/", 1)[-1]
            pure = file.endswith("-any.whl")
            here = platform in file and any(m in file for m in machine)
            return (pure or here) and (pure or f"-{python_tag}-" in file or "abi3" in file or "-py3-" in file)

        total += next((w.get("size", 0) for w in wheels if fits(w)), 0)
    return total


def measure_install(side: dict, data: Path, args) -> dict:
    target = data / "venv"
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(target), "UV_LINK_MODE": "copy"}
    begun = time.perf_counter()
    subprocess.run(["uv", "sync", "--frozen", "--no-dev", "--python", side["python"], "--project", str(side["api"]),
                    *side["sync"]], env=env, check=True, capture_output=True, text=True)
    seconds = time.perf_counter() - begun
    site = next(target.glob("lib/python*/site-packages"), target / "Lib" / "site-packages")
    tag = "cp" + "".join(site.parent.name.removeprefix("python").split("."))
    models = call_worker("models", side, data, args)
    installed, wheels = tree_bytes(target), wheel_bytes(side["api"] / "uv.lock", site, tag)
    shutil.rmtree(target)
    return {"environment_bytes": installed, "wheel_download_bytes": wheels, **models,
            "installed_bytes": installed + models["model_bytes"], "download_bytes": wheels + models["model_bytes"],
            "seconds_from_uv_cache": round(seconds, 1)}


def parse_side(text: str) -> dict:
    """name=/path/to/api[,extra=ml][,python=/path/to/python]"""
    name, _, rest = text.partition("=")
    path, *options = rest.split(",")
    api = Path(path).expanduser().resolve()
    side = {"name": name, "api": api, "python": str(api / ".venv/bin/python"), "sync": []}
    for option in options:
        key, _, value = option.partition("=")
        if key == "extra":
            side["sync"] += ["--extra", value]
        elif key == "python":
            side["python"] = str(Path(value).expanduser())
        else:
            raise SystemExit(f"Unknown option for a side: {key}")
    if not (api / "app/main.py").exists():
        raise SystemExit(f"No API at {api}")
    return side


def summarise(records: list[dict]) -> None:
    fields = {
        "startup": ["healthz_seconds", "first_answer_seconds", "model_ready_seconds"],
        "index": ["passages", "passages_per_second", "add_one_document_seconds", "bytes_per_passage"],
        "search": ["p50_ms", "p95_ms"], "large": ["p50_ms", "p95_ms"],
        "install": ["installed_bytes", "download_bytes"],
    }
    for measure, names in fields.items():
        for side in dict.fromkeys(r["side"] for r in records):
            rows = [r for r in records if r["measure"] == measure and r["side"] == side]
            if not rows:
                continue
            line = [f"{measure:8} {side:6} n={len(rows)}"]
            for name in names:
                values = [r[name] for r in rows]
                line.append(f"{name} {statistics.median(values):g} ({min(values):g} to {max(values):g})")
            peaks = [r["memory"].get("footprint_peak", r["memory"].get("rss_peak", 0)) for r in rows if "memory" in r]
            if peaks:
                line.append(f"peak MB {statistics.median(peaks):g} ({min(peaks):g} to {max(peaks):g})")
            print("  ".join(line))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="JSON lines file, appended to")
    parser.add_argument("--side", action="append", default=[], help="name=/path/to/api[,extra=ml][,python=...]")
    parser.add_argument("--measure", default="index,startup,search")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--documents", type=int, default=400)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--large", type=int, default=50_000)
    parser.add_argument("--worker", choices=sorted(WORKERS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.corpus, args.out = args.corpus.expanduser().resolve(), args.out.expanduser().resolve()
    if args.worker:
        sys.path.insert(0, os.environ["PYTHONPATH"])
        args.out.write_text(json.dumps(WORKERS[args.worker](args)))
        return
    measures = [m.strip() for m in args.measure.split(",") if m.strip()]
    if not args.side or set(measures) - set(MEASURES):
        parser.error(f"give at least one --side, and measurements out of {', '.join(MEASURES)}")
    sides = [parse_side(text) for text in args.side]
    records = []
    for run in range(args.runs):
        # Alternate the order, so a drift in machine load does not favour one side.
        for side in (sides if run % 2 == 0 else sides[::-1]):
            with tempfile.TemporaryDirectory(prefix="engine-benchmark-") as folder:
                data = Path(folder)
                for measure in measures:
                    record = {"side": side["name"], "measure": measure, "run": run,
                              "load": [round(x, 1) for x in os.getloadavg()], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                    if measure == "startup":
                        record.update(measure_startup(side, data, args))
                    elif measure == "install":
                        record.update(measure_install(side, data, args))
                    else:
                        record.update(call_worker(measure, side, data, args))
                    records.append(record)
                    with args.out.open("a") as stream:
                        stream.write(json.dumps(record) + "\n")
                    print(json.dumps({k: v for k, v in record.items() if k != "files"}), flush=True)
    summarise(records)


if __name__ == "__main__":
    main()

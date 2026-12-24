"""Compare retrieval quality of embedders, rerankers, pools and fusion weights.

Every arm runs the product's own engine (chunking, keyword search, fusion, reranking)
on public development questions:

  python scripts/engine-quality.py --data DIR --cache cache.db --out quality.jsonl \
      --models models.json --machine mac --sets squad2,tatqa \
      --arms "gemma2/minilm@20,bekko-a8m/none@20+plain,bekko-a8m/ettin-32m@50+plain+equal"
  python scripts/engine-quality.py --data DIR --out quality.jsonl --report "gemma2/minilm@20"

An arm is EMBEDDER/RERANKER@POOL. The embedder "keyword" searches by words only. "+equal"
replaces the per-question weights with equal ones, "+dense" searches by meaning only, and
"+plain" builds passages from sentences without asking the embedder where topics change.

Each arm and set becomes one line in --out as soon as it is scored. An arm that is already
there, scored by the same code on the same machine type, is skipped, so a stopped run
continues. Vectors and reranker scores are cached in --cache. --report compares every arm
with one baseline, question by question, and never across machine types.

DIR holds the evals files NAME.dev.json. A test split is refused. models.json says how to
load each model; see "load_embedder". "--speed gemma2,ettin-32m" instead measures those
models, one process each: seconds per question and memory. Scores per question:
  ndcg    nDCG@10, one gain for each piece of evidence the first time it is found
  recall  share of the evidence found in the first 5 passages
A set cut down by --documents keeps every document that holds an answer. It is easier
than the full set, so its rows are marked "capped" in the file and with * on screen.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import hashlib
import json
import math
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

from app.core.autotune.stats import compare  # noqa: E402
from app.embedding_profiles import EmbeddingProfile, ProfiledEmbedder  # noqa: E402


class Cache:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=20000")
        self.db.execute("CREATE TABLE IF NOT EXISTS items (space TEXT, key BLOB, value BLOB, PRIMARY KEY (space, key)) WITHOUT ROWID")

    def fill(self, space: str, texts: list[str], make, step: int = 256) -> list[np.ndarray]:
        """Values for texts, computing and storing the missing ones in steps."""
        keys = [hashlib.sha1(text.encode()).digest() for text in texts]
        found: dict[bytes, bytes] = {}
        for at in range(0, len(keys), 500):
            part = keys[at:at + 500]
            marks = ",".join("?" * len(part))
            found.update(self.db.execute(f"SELECT key, value FROM items WHERE space = ? AND key IN ({marks})", [space, *part]))
        missing = list({key: text for key, text in zip(keys, texts) if key not in found}.items())
        for at in range(0, len(missing), step):
            part = missing[at:at + step]
            values = np.asarray(make([text for _, text in part]), dtype=np.float32)
            if not np.isfinite(values).all():
                raise SystemExit(f"{space} gave values that are not numbers")
            rows = [(space, key, value.tobytes()) for (key, _), value in zip(part, values)]
            self.db.executemany("INSERT OR REPLACE INTO items VALUES (?, ?, ?)", rows)
            self.db.commit()
            found.update((key, value) for _, key, value in rows)
        return [np.frombuffer(found[key], dtype=np.float32) for key in keys]


class CachedEmbedder(ProfiledEmbedder):
    """Looks like a product embedder. Loads the real model only for unseen text."""

    def __init__(self, name: str, spec: dict, cache: Cache) -> None:
        super().__init__(None, EmbeddingProfile(name, "", name, spec["dimensions"], 8192, "", ""))
        self.name, self.spec, self.cache, self.loaded = name, spec, cache, None

    def free(self) -> None:
        self.loaded = None
        free_memory()

    def _make(self, kind: str, texts: list[str]):
        if self.loaded is None:
            self.loaded = load_embedder(self.spec)
        return self.loaded(kind, texts)

    def encode(self, texts, **_):
        single = isinstance(texts, str)
        rows = np.stack(self.cache.fill(f"{self.name}:d", [texts] if single else list(texts), lambda t: self._make("d", t)))
        return rows[0] if single else rows

    def encode_query(self, texts, **_):
        single = isinstance(texts, str)
        rows = np.stack(self.cache.fill(f"{self.name}:q", [texts] if single else list(texts), lambda t: self._make("q", t)))
        return rows[0] if single else rows


def free_memory() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_embedder(spec: dict):
    """A function (kind, texts) -> vectors. kind is "d" for passages, "q" for questions."""
    if spec["type"] == "product":  # a built-in profile of this checkout, through PyTorch
        from sentence_transformers import SentenceTransformer

        from app.embedding_profiles import load_profiled_embedder

        model = load_profiled_embedder(SentenceTransformer, spec["model"])
        return lambda kind, texts: (model.encode if kind == "d" else model.encode_query)(texts, batch_size=spec.get("batch", 16))
    if spec["type"] == "torch":  # official weights, for a machine with a graphics card
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(spec["model"], revision=spec.get("revision"), device=spec.get("device"),
                                    trust_remote_code=False, model_kwargs={"dtype": spec.get("dtype", "float32")})
        prompts = {"d": spec.get("document_prompt", ""), "q": spec.get("query_prompt", "")}
        return lambda kind, texts: model.encode(texts, prompt=prompts[kind], batch_size=spec.get("batch", 32),
                                                normalize_embeddings=True, show_progress_bar=False)
    from app.light_runtime import OnnxEmbedder

    folder = Path(spec["folder"]).expanduser()
    model = OnnxEmbedder(folder / spec["file"], folder / "tokenizer.json", pad_id=spec["pad_id"], max_tokens=8192,
                         pooling=spec["pooling"], dimensions=spec["dimensions"], output=spec.get("output"))
    prompts = {"d": spec.get("document_prompt", ""), "q": spec.get("query_prompt", "")}
    return lambda kind, texts: model.encode(texts, prompt=prompts[kind])


def load_reranker(spec: dict):
    """A function (pairs of question and passage) -> scores."""
    if spec["type"] == "torch":
        from sentence_transformers import CrossEncoder

        options = {"max_length": spec["max_tokens"]} if spec.get("max_tokens") else {}
        model = CrossEncoder(spec["model"], revision=spec.get("revision"), device=spec.get("device"), trust_remote_code=False,
                             model_kwargs={"dtype": spec.get("dtype", "float32")}, **options)
        return lambda pairs: model.predict(pairs, batch_size=spec.get("batch", 32), show_progress_bar=False)
    from app.light_runtime import OnnxReranker

    folder = Path(spec["folder"]).expanduser()
    return OnnxReranker(folder / spec["file"], folder / "tokenizer.json", pad_id=spec["pad_id"],
                        max_tokens=spec["max_tokens"], head_dir=folder if spec.get("head") else None).predict


class CachedReranker:
    def __init__(self, name: str, spec: dict, cache: Cache) -> None:
        self.name, self.spec, self.cache, self.loaded = name, spec, cache, None

    def free(self) -> None:
        self.loaded = None
        free_memory()

    def _make(self, joined: list[str]):
        if self.loaded is None:
            self.loaded = load_reranker(self.spec)
        return np.asarray(self.loaded([tuple(j.split("\0", 1)) for j in joined])).reshape(-1, 1)

    def predict(self, pairs, **_):
        return np.array([v[0] for v in self.cache.fill(f"rerank:{self.name}", [f"{q}\0{p}" for q, p in pairs], self._make)])


def score(results, question: dict, ids: dict[str, str]) -> dict[str, float]:
    """Best score over the alternative evidence sets of one question."""
    best = {"ndcg": 0.0, "recall": 0.0}
    for units in question["evidence"]:
        found: dict[int, int] = {}
        for rank, item in enumerate(results[:10], 1):
            for number, (doc, start, end) in enumerate(units):
                if ids.get(item.source_document_id) == doc and number not in found and (
                        start is None or (item.start_char < end and start < item.end_char)):
                    found[number] = rank
        gain = sum(1 / math.log2(rank + 1) for rank in found.values())
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(units)) + 1))
        best["ndcg"] = max(best["ndcg"], min(1.0, gain / ideal))
        best["recall"] = max(best["recall"], sum(rank <= 5 for rank in found.values()) / len(units))
    return best


def load_set(folder: Path, name: str, documents: int, questions: int) -> dict:
    data = json.loads((folder / f"{name}.dev.json").read_text(encoding="utf-8"))
    data["questions"] = [q for q in data["questions"] if q["answerable"] and q["evidence"]][:questions or None]
    data["capped"] = bool(documents) and len(data["documents"]) > documents
    if data["capped"]:
        # Keep every document a kept question needs, then fill up in a fixed random order.
        needed = {unit[0] for q in data["questions"] for units in q["evidence"] for unit in units}
        order = sorted(data["documents"], key=lambda d: (d["id"] not in needed, hashlib.sha1(d["id"].encode()).digest()))
        data["documents"] = order[:max(documents, len(needed))]
    return data


def parse_arm(text: str) -> dict:
    models, *flags = text.split("+")
    embedder, rest = models.split("/")
    reranker, pool = rest.split("@")
    if set(flags) - {"equal", "plain", "dense"}:
        raise SystemExit(f"Unknown option in arm {text}")
    return {"name": text, "embedder": embedder, "reranker": reranker, "pool": int(pool), "flags": flags}


async def run_arm(engine, arm: dict, data: dict, ids: dict[str, str], rerankers: dict) -> dict[str, dict]:
    engine._config.rerank_top_k = arm["pool"]
    engine._reranker = rerankers.get(arm["reranker"])
    engine._config.use_reranking = engine._reranker is not None
    back = {theirs: ours for ours, theirs in ids.items()}
    out = {}
    for question in data["questions"]:
        weights = {}
        if "equal" in arm["flags"]:
            weights = {"dense_weight": 0.5, "sparse_weight": 0.5, "literal_weight": 0.5}
        if "dense" in arm["flags"]:
            weights = {"dense_weight": 1.0, "sparse_weight": 0.0, "literal_weight": 0.0}
        scope = [back[d] for d in question["scope"]] if question["scope"] else None
        results = await engine.query(question["text"], top_k=10, document_ids=scope, routing_params=weights or None)
        out[question["id"]] = {
            **score(results, question, ids),
            "top": [f"{ids.get(r.source_document_id)}:{r.start_char}" for r in results[:10]]}
    return out


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def code_version() -> str:
    """The product code that decides a ranking, and this file."""
    digest = hashlib.sha256()
    for path in [Path(__file__), *sorted((ROOT / "api" / "app").rglob("*.py"))]:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    found = {"python": platform.python_version(), "system": f"{platform.system()} {platform.machine()}"}
    for name in ("numpy", "torch", "transformers", "sentence-transformers", "tokenizers", "onnxruntime"):
        with contextlib.suppress(PackageNotFoundError):
            found[name] = version(name)
    return found


def read_rows(path: Path) -> list[dict]:
    """Finished rows. A last line cut off by a lost machine is ignored."""
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return [row for row in rows if "arm" in row]


def append(path: Path, row: dict) -> None:
    """Add one line, on a line of its own even when the last one was cut off."""
    whole = not path.exists() or path.read_bytes()[-1:] in (b"", b"\n")
    with path.open("a") as stream:
        stream.write(("" if whole else "\n") + json.dumps(row) + "\n")


def report(args) -> None:
    rows: dict[tuple, dict[str, dict]] = {}
    for row in read_rows(args.out):
        key = (row["machine"], row["set"], row["capped"], row["documents"], row["question_set"], row["code"])
        rows.setdefault(key, {})[row["arm"]] = row
    for key, arms in sorted(rows.items(), key=str):
        machine, name, capped, documents, question_set, code = key
        data = load_set(args.data, name, documents if capped else 0, args.questions)
        ids = [q["id"] for q in data["questions"]]
        if fingerprint(ids) != question_set:
            print(f"\n{name}: other questions than in {args.data}, or another --questions; skipped")
            continue
        groups = [q["evidence"][0][0][0] for q in data["questions"]]
        print(f"\n{name}{'*' if capped else ''} on {machine}: {len(ids)} questions, {documents} documents, code {code}")
        base = arms.get(args.report)
        for row in sorted(arms.values(), key=lambda r: -r["ndcg"]):
            line = f"  {row['arm']:40} ndcg {row['ndcg']:.3f}  recall@5 {row['recall']:.3f}"
            if base is not None and row is not base:
                for metric in ("ndcg", "recall"):
                    c = compare(base["per_question"][metric], row["per_question"][metric], groups)
                    line += f"  {metric} {c.gain:+.3f} [{c.low:+.3f}, {c.high:+.3f}] +{c.wins}/-{c.losses}"
            print(line)
        if base is None:
            print(f"  no row for {args.report} here, so nothing to compare with")


def measure_speed(args, specs: dict) -> None:
    """Load one model, then time single questions as a search would ask them."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("engine_benchmark", Path(__file__).with_name("engine-benchmark.py"))
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)

    def memory() -> dict:
        found = benchmark.peak_memory(os.getpid())
        return {"now": found.get("footprint_now", found.get("rss_now")), "peak": found.get("footprint_peak", found.get("rss_peak"))}

    def seconds(call, items) -> dict:
        call(items[0])  # The first call prepares buffers.
        times = []
        for item in items[1:]:
            begun = time.perf_counter()
            call(item)
            times.append(time.perf_counter() - begun)
        return {"p50": round(float(np.median(times)), 4), "p95": round(float(np.percentile(times, 95)), 4)}

    # Real passages: what keyword search finds for each question, as split by the product.
    data = load_set(args.data, args.sets.split(",")[0], 200, 13)
    questions = [q["text"] for q in data["questions"]]
    with tempfile.TemporaryDirectory() as scratch:
        os.environ["JR_DATA_DIR"] = scratch
        from app.core.documents import DocumentStore
        from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine

        store = DocumentStore(Path(scratch) / "speed.db")
        for document in data["documents"]:
            store.add(title=document["title"], text=document["text"])
        engine = HybridRetrievalEngine(store, HybridConfig(embedding_model="", use_reranking=False), persist_path=None)
        engine.build()
        passages = [chunk.text for _, chunk in engine._chunks]
        found = {q: [r.chunk_text for r in asyncio.run(engine.query(q, top_k=50))] for q in questions}
        found = {q: (texts + passages)[:50] for q, texts in found.items()}
        del engine
    name, before, begun = args.speed, memory()["now"], time.perf_counter()
    record = {"speed": name, "load": [round(x, 1) for x in os.getloadavg()], "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "set": args.sets.split(",")[0], "passage_length": round(float(np.mean([len(p) for p in passages])))}
    if name in specs["embedders"]:
        encode = load_embedder(specs["embedders"][name])
        record["load_seconds"] = round(time.perf_counter() - begun, 2)
        record["question"] = seconds(lambda text: encode("q", [text]), questions)
        begun = time.perf_counter()
        encode("d", passages[:args.passages])
        record["passages_per_second"] = round(len(passages[:args.passages]) / (time.perf_counter() - begun), 1)
    else:
        predict = load_reranker(specs["rerankers"][name])
        record["load_seconds"] = round(time.perf_counter() - begun, 2)
        for pool in (20, 50):
            record[f"pool_{pool}"] = seconds(lambda text: predict([(text, p) for p in found[text][:pool]]), questions)  # noqa: B023
    record["memory_added_mb"] = round(memory()["peak"] - before)
    with args.out.open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("cache", "models"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--sets", default="")
    parser.add_argument("--machine", default=platform.machine(), help="machine type, stored in every row")
    parser.add_argument("--minutes", type=float, default=0, help="start no new arm after this many minutes")
    parser.add_argument("--report", metavar="ARM", help="compare the rows in --out with this arm")
    parser.add_argument("--arms", default="")
    parser.add_argument("--speed", help="models to measure for speed and memory, instead of --arms")
    parser.add_argument("--passages", type=int, default=128, help="passages to embed with --speed")
    parser.add_argument("--documents", type=int, default=1500, help="at most this many documents per set, 0 for all")
    parser.add_argument("--questions", type=int, default=250, help="at most this many questions per set, 0 for all")
    parser.add_argument("--vectors-only", action="store_true", help="fill the vector cache and stop")
    args = parser.parse_args()
    if args.report:
        report(args)
        return
    if not (args.cache and args.models):
        parser.error("--arms and --speed need --cache and --models")
    specs = json.loads(args.models.read_text())
    if args.speed and "," in args.speed:
        for name in args.speed.split(","):  # One process each, so memory is that of one model.
            subprocess.run([sys.executable, *sys.argv, "--speed", name], check=True)
        return
    if args.speed:
        measure_speed(args, specs)
        return
    if not args.arms:
        parser.error("give --arms, --speed or --report")
    raise SystemExit(run(args, specs))


def run(args, specs: dict) -> int:
    """Score the arms that have no row yet. Returns 0 when all are done, 3 when time ran out, 1 after a failure."""
    began, failed = time.time(), False
    cache, arms = Cache(args.cache), [parse_arm(a) for a in args.arms.split(",")]
    rerankers = {n: CachedReranker(n, s, cache) for n, s in specs["rerankers"].items()}
    embedders = {n: CachedEmbedder(n, s, cache) for n, s in specs["embedders"].items()}
    for arm in arms:
        if arm["embedder"] not in {"keyword", *embedders} or arm["reranker"] not in {"none", *rerankers}:
            raise SystemExit(f"Unknown model in arm {arm['name']}")
    code, software = code_version(), versions()
    with tempfile.TemporaryDirectory() as scratch:
        os.environ["JR_DATA_DIR"] = scratch
        from app.core.chunking import ChunkingStrategy
        from app.core.documents import DocumentStore
        from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine

        for name in args.sets.split(","):
            data = load_set(args.data, name, args.documents, args.questions)
            question_set = fingerprint([q["id"] for q in data["questions"]])

            def key(arm: dict, name=name, data=data, question_set=question_set) -> tuple:
                spec = [specs["embedders"].get(arm["embedder"]), specs["rerankers"].get(arm["reranker"])]
                return (args.machine, name, data["capped"], len(data["documents"]), question_set, code, arm["name"], fingerprint(spec))

            fields = ("machine", "set", "capped", "documents", "question_set", "code", "arm", "models")
            done = {tuple(row[f] for f in fields) for row in read_rows(args.out)}
            todo = [arm for arm in arms if args.vectors_only or key(arm) not in done]
            print(f"# {name}: {len(todo)} of {len(arms)} arms to score", flush=True)
            if not todo:
                continue
            store = DocumentStore(Path(scratch) / f"{name}.db")
            ids = {store.add(title=d["title"], text=d["text"]).id: d["id"] for d in data["documents"]}
            engine = engine_key = None
            # One index in memory at a time. The larger pool goes first: it scores the smaller one's passages too.
            for arm in sorted(todo, key=lambda a: (a["embedder"], "plain" in a["flags"], a["reranker"], -a["pool"])):
                if args.minutes and time.time() - began > args.minutes * 60:
                    print("# time is up; run again to continue", flush=True)
                    return 3
                started = time.time()
                try:
                    wanted = (arm["embedder"], "plain" in arm["flags"])
                    if engine_key != wanted:
                        engine = engine_key = None
                        config = HybridConfig(embedding_model="", use_reranking=False, chunking_strategy=ChunkingStrategy.SEMANTIC)
                        engine = HybridRetrievalEngine(store, config, persist_path=None)
                        # The product keeps question vectors by model name, and here every model has the
                        # same empty name. Without this, a model would search with the last one's vectors.
                        engine._cache_manager.clear_all()
                        if arm["embedder"] != "keyword":
                            engine._embedder = embedder = embedders[arm["embedder"]]
                            embedder.supports_semantic_chunking = "plain" not in arm["flags"]
                        engine.build()
                        if arm["embedder"] != "keyword":
                            if engine._embeddings is None or len(engine._embeddings) != len(engine._chunks):
                                raise RuntimeError("the index has no complete vectors")
                            embedder.encode_query([q["text"] for q in data["questions"]])
                            embedder.free()  # Everything it is asked for from here on is cached.
                        engine_key = wanted
                        print(f"# {name} {wanted}: {len(engine._chunks)} passages, built in {time.time() - started:.0f} s", flush=True)
                        started = time.time()
                    if args.vectors_only:
                        continue
                    scores = asyncio.run(run_arm(engine, arm, data, ids, rerankers))
                except Exception as error:  # One model that does not load must not cost the others their results.
                    failed = True
                    print(f"! {name} {arm['name']}: {type(error).__name__}: {str(error)[:300]}", flush=True)
                    continue
                finally:
                    if arm["reranker"] != "none":
                        rerankers[arm["reranker"]].free()
                record = dict(zip(fields, key(arm), strict=True))
                per_question = [scores[q["id"]] for q in data["questions"]]
                record.update(
                    questions=len(per_question), passages=len(engine._chunks), seconds=round(time.time() - started, 1),
                    at=time.strftime("%Y-%m-%dT%H:%M:%S"), versions=software,
                    per_question={m: [round(row[m], 4) for row in per_question] for m in ("ndcg", "recall")},
                    **{m: round(float(np.mean([row[m] for row in per_question])), 4) for m in ("ndcg", "recall")})
                append(args.out.with_suffix(".top10.jsonl"),
                       {**{f: record[f] for f in fields}, "top": [row["top"] for row in per_question]})
                append(args.out, record)
                print(f"{name + ('*' if data['capped'] else ''):8} {arm['name']:40} ndcg {record['ndcg']:.3f}  "
                      f"recall@5 {record['recall']:.3f}  {record['seconds']:.0f} s", flush=True)
    return int(failed)


if __name__ == "__main__":
    main()

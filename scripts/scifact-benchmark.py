"""Offline BEIR SciFact comparison on the full test split. Supply local files."""

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))


def score(ids, relevant):
    hits = [rank for rank, key in enumerate(ids[:10], 1) if key in relevant]
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(relevant)) + 1))
    return {
        "recall@10": len(hits) / len(relevant),
        "mrr@10": 1 / hits[0] if hits else 0,
        "ndcg@10": sum(1 / math.log2(rank + 1) for rank in hits) / ideal,
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


async def run(args, scratch):
    os.environ.update(JR_DATA_DIR=str(scratch), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from rank_bm25 import BM25Okapi
    from sklearn.feature_extraction.text import TfidfVectorizer
    from app.core.chunking import ChunkingStrategy
    from app.core.documents import DocumentStore
    from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine

    files = [args.data / name for name in ("corpus.jsonl", "queries.jsonl", "test.tsv")]
    with files[2].open() as stream:
        qrels = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            if float(row["score"]) > 0:
                qrels.setdefault(row["query-id"], set()).add(row["corpus-id"])
    queries = {str(q["_id"]): q["text"] for q in map(json.loads, files[1].read_text().splitlines())}
    corpus = {str(d["_id"]): (d["title"] + " " + d["text"]).strip()
              for d in map(json.loads, files[0].read_text().splitlines())}
    if len(corpus) != 5183 or len(qrels) != 300 or not all(ids <= corpus.keys() for ids in qrels.values()):
        raise ValueError("Expected the full SciFact corpus and 300 test questions")
    store = DocumentStore(scratch / "documents.db")
    ids = list(corpus)
    by_id = {store.add(title=key, text=body).id: key for key, body in corpus.items()}
    config = HybridConfig(embedding_model=str(args.encoder.resolve()), use_reranking=False,
                          chunking_strategy=ChunkingStrategy.FIXED, chunk_size=100000,
                          recency_weight=0, title_boost=0, heading_boost=0)
    engine = HybridRetrievalEngine(store, config, persist_path=None)
    engine.build()
    if engine._embeddings is None or len(engine._chunks) != len(ids):
        raise RuntimeError("Dense index unavailable or document units differ")
    dense_ids = [by_id[key] for key, _ in engine._chunks]
    dense = engine._embeddings
    dense = dense / np.maximum(1e-12, np.linalg.norm(dense, axis=1, keepdims=True))
    def tokens(s):
        return re.findall(r"\w+", s.casefold())
    bm25 = BM25Okapi([tokens(body) for body in corpus.values()])
    tf = TfidfVectorizer()
    sparse = tf.fit_transform(corpus.values())
    rows = []
    for key, gold in qrels.items():
        question = queries[key]
        def ranked(values, keys):
            return [keys[i] for i in np.argsort(-values, kind="stable")[:10]]
        vector = engine._embedder.encode([question], normalize_embeddings=True)[0]
        results = await engine.query(question, top_k=10)
        rows.append({"id": key,
                     "tfidf": score(ranked((sparse @ tf.transform([question]).T).toarray().ravel(), ids), gold),
                     "bm25": score(ranked(bm25.get_scores(tokens(question)), ids), gold),
                     "dense": score(ranked(dense @ vector, dense_ids), gold),
                     "hybrid": score([by_id[r.source_document_id] for r in results], gold)})
    systems = ("tfidf", "bm25", "dense", "hybrid")
    means = {name: {metric: round(statistics.mean(row[name][metric] for row in rows), 6)
                    for metric in rows[0][name]} for name in systems}
    rng = np.random.default_rng(17)
    intervals = {}
    for name in systems[:-1]:
        delta = np.array([row["hybrid"]["ndcg@10"] - row[name]["ndcg@10"] for row in rows])
        intervals[name] = np.quantile(rng.choice(delta, (5000, len(rows))).mean(axis=1), [0.025, 0.975]).round(6).tolist()
    payload = {"documents": len(corpus), "test_queries": len(rows), "means": means,
               "hybrid_minus_baseline_ndcg_paired_bootstrap_95": intervals,
               "sha256": {p.name: digest(p) for p in [*files, args.encoder / "model.safetensors",
                          ROOT / "api/app/core/hybrid_retrieval.py", Path(__file__)]}}
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(means, intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "encoder", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(run(parser.parse_args(), Path(directory)))

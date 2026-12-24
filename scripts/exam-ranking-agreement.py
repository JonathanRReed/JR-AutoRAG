"""Does the living exam rank search setups the way questions written by people do?

Loads a labelled collection into a fresh data directory, builds an exam through
POST /exam/build with a model already installed in Ollama, then scores every
setup on the exam and on the human questions.

    exam-ranking-agreement.py squad2.dev.json --model gemma4:e4b --work DIR [--documents 1000]

The collection is one JSON file: documents [{id, title, text}] and questions
[{id, text, answerable, scope, evidence}], where evidence is a list of
alternatives, each a list of [document id, start, end]. Everything is local.
Work is saved in DIR, so a stopped run goes on where it was.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"


def load(path: Path, wanted: int):
    data = json.loads(path.read_text())
    questions = [q for q in data["questions"] if q["answerable"] and not q["scope"] and len(q["evidence"][0]) == 1]
    needed = {unit[0] for q in questions for option in q["evidence"] for unit in option}
    documents = [d for d in data["documents"] if d["text"].strip()]
    if len(documents) > wanted:
        others = [d for d in documents if d["id"] not in needed]
        random.Random(0).shuffle(others)
        documents = [d for d in documents if d["id"] in needed] + others[: max(0, wanted - len(needed))]
    return documents, questions


def agreement(truth: dict[str, float], guess: dict[str, float]) -> dict:
    """How well ``guess`` orders the setups, and what trusting its first choice would cost."""
    from scipy.stats import kendalltau

    names = list(truth)
    pick = max(names, key=lambda n: guess[n])
    best = max(names, key=lambda n: truth[n])
    return {
        "kendall_tau": round(float(kendalltau([truth[n] for n in names], [guess[n] for n in names]).statistic), 3),
        "pick": pick, "best": best, "mrr_gap": round(truth[best] - truth[pick], 4),
        "gain_over_current": round(truth[pick] - truth["current"], 4),
    }


def ceiling(rows: dict[str, list[float]], size: int, draws: int = 500) -> dict:
    """How well one sample of the human questions agrees with the rest: no exam of this size can be expected to beat it."""
    from scipy.stats import kendalltau

    rng, count, taus, gaps = random.Random(0), len(next(iter(rows.values()))), [], []
    size = min(size, count // 2)
    for _ in range(draws):
        order = rng.sample(range(count), count)
        some, rest = order[:size], order[size:]
        a = [statistics.fmean(r[i] for i in some) for r in rows.values()]
        b = [statistics.fmean(r[i] for i in rest) for r in rows.values()]
        taus.append(kendalltau(a, b).statistic)
        gaps.append(max(b) - b[a.index(max(a))])
    return {"questions": size, "kendall_tau": round(statistics.fmean(taus), 3), "mrr_gap": round(statistics.fmean(gaps), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=1000)
    parser.add_argument("--questions", type=int, default=160)
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--tune", action="store_true", help="Also run a check and a comparison through the API.")
    args = parser.parse_args()
    if args.data.name.endswith(".test.json"):
        parser.error("Use a development split. Test splits are kept for the final measurement.")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.environ.update(JR_DATA_DIR=str(work), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(ROOT / "api"))

    from fastapi.testclient import TestClient

    from app.core.autotune.job import Job
    from app.core.autotune.judge import model_decider
    from app.core.autotune.scoring import pool, score
    from app.core.autotune.setups import Bench, candidates
    from app.core.autotune.store import ExamStore, Gold, Question
    from app.core.config_store import ConfigStore
    from app.core.documents import Document, DocumentStore
    from app.main import app
    from app.schemas.config import AppConfig
    from app.services import ServiceContainer, get_container

    started = time.time()
    documents, human = load(args.data, args.documents)
    # Everything is in place before the service starts, so it loads one embedding model and builds one index.
    settings = ConfigStore(work / "config.json")
    raw = settings.read().model_dump(mode="json")
    raw["provider"] = {"name": "ollama", "base_url": "http://localhost:11434", "generator_model": args.model}
    raw["retrieval"]["embedding_model"] = EMBEDDER
    config = AppConfig.model_validate(raw)
    settings.write(config)
    store = DocumentStore(work / "documents.db")
    stored = {d.id for d in store.list()}
    for d in documents:
        if d["id"] not in stored:
            title = d["title"] if store.get_by_title(d["title"]) is None else f"{d['title']} ({d['id']})"
            store.upsert(Document(id=d["id"], title=title, text=d["text"], metadata={}))
    store.close()
    container = ServiceContainer(base_path=work)
    status = container.retrieval_engine.model_status()
    if not status["dense_enabled"] or container.retrieval_engine._reranker is None:
        sys.exit(f"The embedding model or the reranker did not load: {status}")
    seconds = {"index": round(time.time() - started, 1)}

    # One exam per model over the same documents.
    container.exam.store.close()
    container.exam.store = ExamStore(work / f"exam-{args.model.replace(':', '-')}.db")
    app.dependency_overrides[get_container] = lambda: container
    api = TestClient(app)

    def run(path: str, body: dict) -> dict:
        reply = api.post(path, json=body)
        if reply.status_code != 202:
            sys.exit(f"{path}: {reply.text}")
        while (job := api.get("/exam/job").json())["status"] == "running":
            time.sleep(1)
        print(job["kind"], job["status"], job["message"], flush=True)
        return job

    # Written text only stops being "changed" once the timer is out of the way.
    container.exam.store.set("settings", {"check_on_change": False, "write_on_change": False})
    build = run("/exam/build", {"target": args.questions, "minutes": args.minutes})
    seconds["build"] = round(build["finished_at"] - build["started_at"], 1)
    exam = [q for q in container.exam.questions() if q.answerable]
    if not exam:
        sys.exit("The model wrote no usable question.")
    texts = {d.id: d.text for d in container.document_store.list()}
    people = [
        Question(id=q["id"], text=q["text"], style="human", answer="", fact_id=q["id"], split="", gold=[
            Gold(0, doc, "", "person", ((start or 0, len(texts[doc]) if end is None else end),))
            for option in q["evidence"] for doc, start, end in option if doc in texts])
        for q in human
    ]
    setups = candidates(config, dense=True)
    job = Job("rank", 3600)
    bench = Bench(container, config)
    saved = work / "human-scores.json"
    human_rows: dict[str, list[float]] = json.loads(saved.read_text()) if saved.exists() else {}
    found: dict[str, dict] = {}

    async def search_all() -> dict[str, list[float]]:
        for setup in sorted(setups, key=lambda s: s.id.endswith("chunks")):
            began = time.time()
            searcher = bench.searcher(setup, job)
            found[setup.id] = {q.id: await container.exam._search_for(searcher, q) for q in exam}
            if setup.id not in human_rows:
                human_rows[setup.id] = [score(q, await searcher.search(q.text)) for q in people]
                saved.write_text(json.dumps(human_rows))
            print(f"{setup.id}: {time.time() - began:.0f} s", flush=True)
        # What each question was written from, before the other passages that answer it are known.
        return {s.id: [score(Question(**{**vars(q), "gold": [g for g in q.gold if g.found_by == "writer"]}), found[s.id][q.id])
                       for q in exam] for s in setups}

    async def judge():
        model, why = container.exam._model(config)
        if model is None:
            sys.exit(why)
        return await pool(job, container.exam.store, exam, list(found.values()), model_decider(model), container.exam._located)

    began = time.time()
    source_only = asyncio.run(search_all())
    seconds["search"] = round(time.time() - began, 1)
    began = time.time()
    pooled = asyncio.run(judge())
    seconds["judge"] = round(time.time() - began, 1)
    exam_rows = {s.id: [score(q, found[s.id][q.id]) for q in exam] for s in setups}

    def mean(rows: dict[str, list[float]], keep=lambda i: True) -> dict[str, float]:
        return {s.id: statistics.fmean(v for i, v in enumerate(rows[s.id]) if keep(i)) for s in setups}

    truth = mean(human_rows)
    report = {
        "collection": args.data.name, "documents": len(documents), "model": args.model, "embedder": EMBEDDER,
        "human_questions": len(people), "exam_questions": len(exam), "exam_facts": len({q.fact_id for q in exam}),
        "build_model_calls": build["model_calls"], "judge_model_calls": job.model_calls,
        "passages_judged": pooled.judged, "passages_added": pooled.added, "undecided": pooled.undecided,
        "seconds": seconds, "skipped": container.exam.store.skipped_passages(),
        "mrr": {s.id: {"human": round(truth[s.id], 4), "exam": round(mean(exam_rows)[s.id], 4),
                       "source_only": round(mean(source_only)[s.id], 4)} for s in setups},
        "exam": agreement(truth, mean(exam_rows)),
        "source_only": agreement(truth, mean(source_only)),
        "by_style": {
            style: agreement(truth, mean(exam_rows, lambda i, style=style: exam[i].style == style))
            for style in sorted({q.style for q in exam})
        },
        "human_sample_against_the_rest": ceiling(human_rows, len(exam)),
    }
    name = f"{args.data.name.split('.')[0]}-{args.model.replace(':', '-')}.json"
    (work / name).write_text(json.dumps(report, indent=2))
    if args.tune:
        for kind in ("check", "tune"):
            done = run("/exam/run", {"kind": kind, "minutes": args.minutes})
            seconds[kind] = round(done["finished_at"] - done["started_at"], 1)
            report[kind] = {"status": done["status"], "model_calls": done["model_calls"], "says": done["message"]}
    (work / name).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    container.exam.close()
    container.document_store.close()


if __name__ == "__main__":
    main()

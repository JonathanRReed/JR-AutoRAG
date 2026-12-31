"""Adding a file costs what that file costs, and leaves the index a full build would make."""
from __future__ import annotations

import asyncio
import hashlib
import random
import shutil
import threading
import time
from contextlib import nullcontext
from datetime import datetime, timedelta

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from app.core import bq_hybrid_retrieval, hybrid_retrieval
from app.core.autotune.setups import live_view
from app.core.bq_hybrid_retrieval import BQHybridRetrievalEngine
from app.core.cache import CacheManager
from app.core.documents import Document, DocumentStore
from app.core.hybrid_retrieval import ChunkingStrategy, HybridConfig, HybridRetrievalEngine
from app.core.persistence import close_disk_caches
from app.core.postings import WordIndex

WORDS = ("harbour crane quay storm lamp keeper treaty bread yeast kitchen granite moss orion launch valve report "
         "summary winter river bridge engine pump signal copper glass paper garden stone").split()
QUESTIONS = ["harbour storm", "Which crane stands on the quay?", "orion launch report", "granite moss", "common",
             "common summary bread", "the pump signal of the engine", "Section river", "file 3", "copper"]


class Vectors:
    model_id = "made-up"
    supports_semantic_chunking = False

    def __init__(self) -> None:
        self.read: list[str] = []

    def encode(self, texts, **_):
        self.read += texts
        return np.stack([np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big"))
                         .standard_normal(16).astype(np.float32) for text in texts])


@pytest.fixture(autouse=True)
def one_moment(monkeypatch):
    """Newer documents score higher by their age right now, so two engines are compared at the same moment."""
    moment = datetime.now().astimezone() + timedelta(hours=1)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment.astimezone(tz)

    monkeypatch.setattr(hybrid_retrieval, "datetime", Clock)


@pytest.fixture(autouse=True)
def own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    close_disk_caches()
    yield
    close_disk_caches()


def make(store, folder=None, vectors=True, cls=BQHybridRetrievalEngine, **config):
    engine = cls(store, HybridConfig(embedding_model="", use_reranking=False, chunk_size=120, chunk_overlap=0, **config),
                 persist_path=folder, load_models=False)
    engine._cache_manager = CacheManager()
    engine._embedder = Vectors() if vectors else None
    return engine


def write(rng: random.Random) -> str:
    """A text with headings. "common" is in most passages, so its weight is the special one for frequent words."""
    parts = []
    for _ in range(rng.randint(1, 4)):
        parts.append(f"## Section {rng.choice(WORDS)}\n\ncommon " + " ".join(rng.choices(WORDS, k=rng.randint(5, 30))) + ".")
    return "\n\n".join(parts)


def found(engine, question, **options):
    return [(hit.chunk_id, hit.score, hit.chunk_text, hit.document.text, hit.retrieval_method)
            for hit in asyncio.run(engine.query(question, top_k=8, **options))]


def assert_like_a_full_build(engine, store, **config):
    again = DocumentStore(store._path)  # Read from disk, as after a restart.
    try:
        fresh = make(again, vectors=engine._embedder is not None, **config)
        fresh.build()
        assert engine.get_chunk_records() == fresh.get_chunk_records()
        for question in QUESTIONS:
            for options in ({}, {"document_ids": [doc.id for doc in again.list()[::2]]}):
                got, expected = found(engine, question, **options), found(fresh, question, **options)
                assert [hit[0] for hit in got] == [hit[0] for hit in expected], question
                assert [hit[1] for hit in got] == pytest.approx([hit[1] for hit in expected], abs=1e-11), question
                assert [hit[2:] for hit in got] == [hit[2:] for hit in expected], question
    finally:
        again.close()


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("vectors", [False, True])
@pytest.mark.parametrize("raptor", [False, True])
def test_any_mix_of_changes_finds_what_a_full_build_finds(tmp_path, seed, vectors, raptor):
    rng = random.Random(seed)
    store, folder = DocumentStore(tmp_path / "docs.db"), tmp_path / "indexes"
    engine = make(store, folder, vectors, raptor=raptor)
    number = 0
    for step in range(36):
        kind = rng.choice(["add", "add", "add", "row", "replace", "rename", "same", "delete", "restart"])
        docs = store.list()
        if kind in ("add", "row") or not docs:
            # A row: all are stored before the first of them is indexed.
            added = []
            for _ in range(3 if kind == "row" else 1):
                added.append(store.add(title=f"File {number} {rng.choice(WORDS)}", text=write(rng) if rng.random() < 0.9 else " "))
                number += 1
            for doc in rng.sample(added, len(added)):
                engine.index_documents([doc])
        elif kind in ("replace", "rename", "same"):
            old = rng.choice(docs)
            new = Document(old.id, f"File {number} new" if kind == "rename" else old.title,
                           write(rng) if kind == "replace" else old.text, dict(old.metadata))
            number += 1
            store.upsert(new)
            engine.index_documents([new])
        elif kind == "delete":
            store.delete(rng.choice(docs).id)
            engine.build()
        else:
            if rng.random() < 0.5:
                engine.close()
            engine = make(store, folder, vectors, raptor=raptor)
            if not engine.load_index():
                engine.build()
        if step % 6 == 5:
            assert_like_a_full_build(engine, store, raptor=raptor)
    assert_like_a_full_build(engine, store, raptor=raptor)


def test_the_word_index_scores_like_bm25_okapi():
    rng = random.Random(1)
    passages = [rng.choices([*WORDS, "common", "common", "common"], k=rng.randint(0, 40)) for _ in range(60)]
    index = WordIndex(passages[:20])
    for passage in passages[20:]:
        index.add([passage])
    reference = BM25Okapi(passages)
    assert index.average_length == reference.avgdl
    assert index.lengths.tolist() == reference.doc_len
    assert reference.average_idf * reference.epsilon == pytest.approx(index.weight("common"), abs=1e-12)
    for term in {*WORDS, "common"}:
        assert index.weight(term) == pytest.approx(reference.idf[term], abs=1e-12)
        rows, counts = index.get(term)
        assert dict(zip(rows.tolist(), counts.tolist(), strict=True)) == {
            row: found[term] for row, found in enumerate(reference.doc_freqs) if term in found}
    assert index.get("absent") is None and index.weight("absent") == 0.0


@pytest.mark.parametrize("vectors", [False, True])
def test_an_added_file_reads_no_other_file_again(tmp_path, monkeypatch, vectors):
    store, rng = DocumentStore(tmp_path / "docs.db"), random.Random(5)
    engine = make(store, tmp_path / "indexes", vectors)
    for number in range(40):
        store.add(title=f"File {number}", text=write(rng))
    engine.build()
    if vectors:
        engine._embedder.read.clear()
    read: list[str] = []
    for name in ("_tokenize", "compute_content_hash"):
        inner = getattr(engine, name)
        monkeypatch.setattr(engine, name, lambda text, inner=inner: read.append(text) or inner(text))
    saved = []
    monkeypatch.setattr(engine, "save_index", lambda *args: saved.append(args))
    monkeypatch.setattr(hybrid_retrieval, "WordIndex", None)  # Nothing makes a new one.

    new = store.add(title="Tram", text="The tram stops beside the market.")
    engine.index_documents([new])

    assert read and all("tram" in text.lower() for text in read)
    assert not saved, "the whole index was written for one file"
    if vectors:
        assert len(engine._embedder.read) == 1
    assert found(engine, "tram market")[0][2] == new.text


def test_a_row_of_files_is_saved_once_and_opens_without_embedding_again(tmp_path, monkeypatch):
    monkeypatch.setattr(hybrid_retrieval, "SAVE_WHEN_QUIET_FOR", 0.2)
    store, folder = DocumentStore(tmp_path / "docs.db"), tmp_path / "indexes"
    engine, saved, done = make(store, folder), [], threading.Event()
    store.add(title="First", text="The first file is saved at once.")
    engine.build()
    save = engine._save_index
    monkeypatch.setattr(engine, "_save_index", lambda name: (saved.append(save(name)), done.set())[0])
    for number in range(20):
        engine.index_documents([store.add(title=f"File {number}", text=f"Quay {number} has a crane.")])
    assert done.wait(10)
    with engine._index_write_lock:
        assert saved == [True] and engine._unsaved_since is None

    again = make(store, folder)
    assert again.load_index() and again._embedder.read == []
    assert again.get_chunk_records() == engine.get_chunk_records()


def test_a_slow_question_is_answered_while_files_keep_coming(tmp_path, monkeypatch):
    monkeypatch.setattr(hybrid_retrieval, "WAIT_FOR_QUESTIONS", 0.01)

    class SlowReranker:
        def predict(self, pairs, **_):
            time.sleep(0.2)
            return np.zeros(len(pairs))

    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, vectors=False)
    for number in range(10):
        store.add(title=f"File {number}", text=f"Quay {number} has a crane.")
    engine.build()
    engine._config.use_reranking, engine._reranker = True, SlowReranker()
    stop, added = threading.Event(), []

    def add() -> None:
        while not stop.is_set():
            added.append(store.add(title=f"Tram {len(added)}", text=f"Tram {len(added)} passes the quay."))
            engine.index_documents([added[-1]])
            time.sleep(0.005)

    adding = threading.Thread(target=add)
    adding.start()
    try:
        answers = [asyncio.run(engine.query("quay crane", top_k=5)) for _ in range(5)]
    finally:
        stop.set()
        adding.join()
    assert all(answers) and len(added) > 5
    engine._config.use_reranking, engine._reranker = False, None
    assert_like_a_full_build(engine, store)


@pytest.mark.parametrize("engine_class", [HybridRetrievalEngine, BQHybridRetrievalEngine])
def test_a_delete_and_a_cleared_cache_do_not_wait_for_a_slow_question(tmp_path, engine_class):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, vectors=False, cls=engine_class)
    store.add(title="Memo", text="The crane stands on the quay.")
    engine.build()
    tram = store.add(title="Tram", text="The tram stops beside the market.")
    engine._second_tries = 1  # A question that takes for ever.
    adding = threading.Thread(target=engine.index_documents, args=([tram],))
    adding.start()
    time.sleep(0.1)
    assert adding.is_alive()
    started = time.monotonic()
    with engine.hurry():
        engine.clear_cache()
    adding.join(10)
    assert time.monotonic() - started < 5 and not adding.is_alive()


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("engine_class, mode", [
    (HybridRetrievalEngine, "float32"), (BQHybridRetrievalEngine, "float32"),
    (BQHybridRetrievalEngine, "binary"), (BQHybridRetrievalEngine, "binary_hybrid"),
])
def test_questions_wait_for_a_build_that_another_question_started(tmp_path, monkeypatch, engine_class, mode, cancelled):
    store = DocumentStore(tmp_path / "docs.db")
    for n in range(5):
        store.add(title=f"Memo {n}", text=f"The crane number {n} stands on the quay.")
    engine = make(store, cls=engine_class)
    reads, encode = [], engine._embedder.encode

    def read_slowly(texts, **options):
        if len(texts) == 5:  # The build, half way.
            time.sleep(0.3)
            reads.append(texts)
        return encode(texts, **options)

    monkeypatch.setattr(engine._embedder, "encode", read_slowly)

    async def ask(delay: float) -> int:
        await asyncio.sleep(delay)
        return len(await engine.query("quay crane", top_k=5, routing_params={"retrieval_mode": mode}))

    async def all_of_them() -> list[int]:
        first = asyncio.create_task(ask(0))
        others = [asyncio.create_task(ask(delay)) for delay in (0, 0, 0.1, 0.2)]
        if cancelled:
            await asyncio.sleep(0.05)
            first.cancel()
        return await asyncio.gather(*others)

    assert asyncio.run(all_of_them()) == [5] * 4
    assert len(reads) == 1 and not engine._preparing


# The delete's own build starts during the question's build, right at its end, or after it.
@pytest.mark.parametrize("build_after", [0, 0.1, 0.12, 0.3])
@pytest.mark.parametrize("engine_class", [HybridRetrievalEngine, BQHybridRetrievalEngine])
def test_questions_wait_for_a_delete_that_comes_in_during_their_build(tmp_path, monkeypatch, engine_class, build_after):
    store = DocumentStore(tmp_path / "docs.db")
    docs = [store.add(title=f"Memo {n}", text=f"The crane number {n} stands on the quay.") for n in range(6)]
    engine = make(store, cls=engine_class)
    encode = engine._embedder.encode

    def read_slowly(texts, **options):
        if len(texts) > 1:
            time.sleep(0.2)
        return encode(texts, **options)

    monkeypatch.setattr(engine._embedder, "encode", read_slowly)

    def delete():
        time.sleep(0.1)
        store.delete(docs[0].id)
        engine._cache_manager = CacheManager()  # So that the rebuild takes as long as the build.
        time.sleep(build_after)
        with engine.hurry():
            engine.build()

    async def ask():
        return len(await engine.query("quay crane", top_k=5))

    async def all_of_them():
        return await asyncio.gather(asyncio.to_thread(delete), *(ask() for _ in range(4)))

    assert asyncio.run(all_of_them())[1:] == [5] * 4


def build_that_embeds_for(engine, monkeypatch, seconds):
    """Start a full build in the background, and return once it has its passages but not their vectors."""
    embedding, encode = threading.Event(), engine._embedder.encode

    def read_slowly(texts, **options):
        if len(texts) > 1:
            embedding.set()
            time.sleep(seconds)
        return encode(texts, **options)

    monkeypatch.setattr(engine._embedder, "encode", read_slowly)
    engine._cache_manager = CacheManager()
    thread = threading.Thread(target=engine.build)
    thread.start()
    assert embedding.wait(5) and engine._chunks
    return thread


@pytest.mark.parametrize("engine_class, mode", [
    (HybridRetrievalEngine, "float32"), (BQHybridRetrievalEngine, "float32"),
    (BQHybridRetrievalEngine, "binary"), (BQHybridRetrievalEngine, "binary_hybrid"),
])
def test_a_question_asked_during_a_build_waits_for_it(tmp_path, monkeypatch, engine_class, mode):
    store = DocumentStore(tmp_path / "docs.db")
    for n in range(6):
        store.add(title=f"Memo {n}", text=f"The crane number {n} stands on the quay.")
    engine = make(store, cls=engine_class)
    if mode != "float32":
        engine._bq_enabled = True
    engine.build()
    building = build_that_embeds_for(engine, monkeypatch, 0.3)
    hits = asyncio.run(engine.query("quay crane", top_k=5, routing_params={"retrieval_mode": mode}))
    building.join()
    assert len(hits) == 5


@pytest.mark.parametrize("engine_class", [HybridRetrievalEngine, BQHybridRetrievalEngine])
def test_a_question_does_not_wait_for_a_long_build_forever(tmp_path, monkeypatch, engine_class):
    monkeypatch.setattr(hybrid_retrieval, "WAIT_FOR_FILE", 0.1)
    monkeypatch.setattr(bq_hybrid_retrieval, "WAIT_FOR_FILE", 0.1)
    store = DocumentStore(tmp_path / "docs.db")
    for n in range(6):
        store.add(title=f"Memo {n}", text=f"The crane number {n} stands on the quay.")
    engine = make(store, cls=engine_class)
    engine.build()
    building = build_that_embeds_for(engine, monkeypatch, 1.0)
    started = time.monotonic()
    assert asyncio.run(engine.query("quay crane")) == []
    assert time.monotonic() - started < 0.8 and building.is_alive()
    building.join()


def test_a_library_without_passages_is_built_once_a_question(tmp_path, monkeypatch):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store)
    builds = []
    monkeypatch.setattr(engine, "build", lambda: builds.append(1))
    store.add(title="Memo", text="The crane stands on the quay.")
    assert asyncio.run(engine.query("crane")) == [] and len(builds) == 1


def test_clearing_the_caches_does_not_stop_the_app(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app.routers import cache_routes

    class Engine:
        def hurry(self):
            return nullcontext()

        def clear_cache(self, include_disk):
            time.sleep(0.3)

    monkeypatch.setattr(cache_routes, "audit_trail", SimpleNamespace(record=lambda *_: None))

    async def press() -> int:
        answering, beats = asyncio.create_task(cache_routes.clear_cache(None, False, SimpleNamespace(retrieval_engine=Engine()))), 0
        while not answering.done():
            await asyncio.sleep(0.01)
            beats += 1
        assert (await answering)["status"] == "cleared"
        return beats

    assert asyncio.run(press()) > 5


def test_a_title_in_other_letters_reaches_the_overview(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, chunking_strategy=ChunkingStrategy.RECURSIVE)
    doc = store.add(title="contract DRAFT", text="The crane stands on the quay.")
    engine.build()
    new = Document(doc.id, "Contract Draft", doc.text, {})
    store.upsert(new)
    engine.index_documents([new])
    tree = engine._trees[doc.id]
    assert tree.nodes[tree.root_id].title == "Contract Draft"


def test_overviews_of_an_earlier_save_are_made_again(tmp_path):
    store, folder = DocumentStore(tmp_path / "docs.db"), tmp_path / "indexes"
    engine = make(store, folder, chunking_strategy=ChunkingStrategy.RECURSIVE)
    store.add(title="Memo", text="The crane stands on the quay.")
    engine.build()
    engine.save_index()
    earlier = {file.name: file.read_bytes() for file in folder.glob("*_trees*")}
    assert earlier
    tram = store.add(title="Tram", text="The tram stops beside the market.")
    engine.index_documents([tram])
    engine.save_index()
    for name, content in earlier.items():  # What is left when the app is killed before the overviews are written.
        (folder / name).write_bytes(content)

    again = make(store, folder, chunking_strategy=ChunkingStrategy.RECURSIVE)
    assert again.load_index()
    assert tram.id in again._trees


def test_a_graph_of_an_earlier_save_is_left_out(tmp_path):
    from app.core.graph_rag import GraphRAG
    from app.core.persistence import IndexMetadata

    store, folder = DocumentStore(tmp_path / "docs.db"), tmp_path / "indexes"
    engine = make(store, folder, graph=True)
    store.add(title="Memo", text="The crane stands on the quay.")
    engine.build()
    engine.save_index()
    engine._get_persistence().save_graph("default", GraphRAG().to_dict(), IndexMetadata("earlier", "", 1, 0.0))

    again = make(store, folder, graph=True)
    assert again.load_index() and again._graph_rag is None


def test_a_half_written_file_goes_with_the_index(tmp_path):
    store, folder = DocumentStore(tmp_path / "docs.db"), tmp_path / "indexes"
    engine = make(store, folder)
    old = store.add(title="Memo", text="The vault is behind the lamp.")
    engine.build()
    engine.save_index()
    half = folder / ".default_chunks.json.x1_abcde.tmp"
    half.write_text("The vault is behind")
    new = Document(old.id, "Memo", "The vault has moved.", {})
    store.upsert(new)
    engine.index_documents([new])
    assert not half.exists()


def test_files_added_all_the_time_are_saved_all_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(hybrid_retrieval, "SAVE_WHEN_QUIET_FOR", 60.0)
    monkeypatch.setattr(hybrid_retrieval, "SAVE_AT_LATEST_AFTER", 0.0)
    store, done = DocumentStore(tmp_path / "docs.db"), threading.Event()
    engine = make(store, tmp_path / "indexes")
    save = engine._save_index
    monkeypatch.setattr(engine, "_save_index", lambda name: (save(name), done.set())[0])
    engine.index_documents([store.add(title="Tram", text="The tram stops beside the market.")])
    assert done.wait(10)


@pytest.mark.parametrize("stop", ["normal", "killed", "killed while writing"])
def test_nothing_is_lost_when_the_app_stops_right_after_an_upload(tmp_path, monkeypatch, stop):
    store, folder = DocumentStore(tmp_path / "docs.db"), tmp_path / "indexes"
    engine = make(store, folder)
    for number in range(5):
        store.add(title=f"File {number}", text=f"Quay {number} has a crane.")
    engine.build()
    engine.index_documents([store.add(title="Tram", text="The tram stops beside the market.")])
    if stop == "normal":
        engine.close()
    elif stop == "killed while writing":
        from app.core import persistence

        class PowerCut(BaseException):
            pass

        def cut(*_):
            raise PowerCut

        with monkeypatch.context() as patch:  # The vectors are new, the list of passages is not yet.
            patch.setattr(persistence, "_atomic_write_text", cut)
            with pytest.raises(PowerCut):
                engine.save_index()
    left = tmp_path / "left"
    shutil.copytree(folder, left)  # What a killed app leaves. The timer of this one may still run.

    again = make(store, left)
    assert again.load_index() is (stop == "normal")
    if stop != "normal":
        again.build()
    assert again._embedder.read == [], "vectors of stored passages were computed again"
    assert found(again, "tram market")[0][2] == "The tram stops beside the market."
    assert_like_a_full_build(again, store)


@pytest.mark.parametrize("vectors", [False, True])
def test_replaced_text_leaves_the_disk_at_once(tmp_path, vectors):
    store, folder = DocumentStore(tmp_path / "docs.db"), tmp_path / "indexes"
    engine = make(store, folder)
    old = store.add(title="Memo", text="## Zebracode\n\nThe vault is behind the lamp.")
    store.add(title="Other", text="The crane stands on the quay.")
    engine.build()
    on_disk = lambda: "".join(file.read_text(errors="ignore") for file in folder.iterdir())  # noqa: E731
    assert "Zebracode" in on_disk()
    if not vectors:
        engine._embedder = None

    new = Document(old.id, "Memo", "The vault has moved.", {})
    store.upsert(new)
    engine.index_documents([new])

    assert "Zebracode" not in on_disk()
    assert not any("behind the lamp" in hit[3] or "Zebracode" in hit[3] for hit in found(engine, "zebracode vault"))
    assert make(store, folder).load_index() is vectors


@pytest.mark.parametrize("cls", [HybridRetrievalEngine, BQHybridRetrievalEngine])
@pytest.mark.parametrize("vectors", [False, True])
def test_questions_are_answered_while_files_are_added(tmp_path, cls, vectors):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, tmp_path / "indexes", vectors, cls)
    for number in range(30):
        store.add(title=f"File {number}", text=f"Quay {number} has a crane. The storm bent it.")
    engine.build()
    errors: list[BaseException] = []

    def add() -> None:
        try:
            for number in range(150):
                engine.index_documents([store.add(title=f"Tram {number}", text=f"Tram {number} stops beside market {number}.")])
        except BaseException as error:  # noqa: BLE001 - shown below
            errors.append(error)

    adding = threading.Thread(target=add)
    adding.start()
    asked = 0
    while adding.is_alive():
        hits = asyncio.run(engine.query("quay crane storm", top_k=5))
        assert len(hits) == 5 and all("crane" in hit.chunk_text for hit in hits)
        asked += 1
    adding.join()
    assert not errors and asked > 3
    assert "Tram 149 stops beside market 149." in [hit[2] for hit in found(engine, "tram 149 market 149")]
    assert_like_a_full_build(engine, store)


@pytest.mark.parametrize("engine_class", [HybridRetrievalEngine, BQHybridRetrievalEngine])
def test_a_question_does_not_have_to_find_a_gap_between_two_files(tmp_path, engine_class):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, vectors=False, cls=engine_class)
    store.add(title="Memo", text="The crane stands on the quay.")
    engine.build()
    engine._taking_in, stop = True, threading.Event()

    def add_without_a_pause() -> None:
        while not stop.is_set():  # What a file does. The next one starts at once.
            time.sleep(0.01)
            with engine._questions_done:
                engine._taking_in = False
                engine._questions_done.wait_for(lambda: not engine._questions, 2)
                engine._taking_in = True
        engine._taking_in = False

    adding = threading.Thread(target=add_without_a_pause)
    adding.start()
    started = time.monotonic()
    try:
        assert len(asyncio.run(engine.query("quay crane", top_k=5))) == 1
        assert time.monotonic() - started < 2
    finally:
        stop.set()
        adding.join()


def test_a_copy_of_the_engine_keeps_its_index_while_files_are_added(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store)
    for number in range(10):
        store.add(title=f"File {number}", text=f"Quay {number} has a crane.")
    engine.build()
    engine.index_documents([store.add(title="File 10", text="Quay 10 has a crane.")])
    engine._preparing = 1  # A question is about to do some work first. The copy would never hear that it is done.
    with engine.replacing():
        view = live_view(engine, engine._config, None)
        assert engine._replacements == 1 and view._replacements == 0
    engine._preparing = 0
    rows = view._embeddings.copy()
    before = [hit[0] for hit in found(view, "quay crane")]
    for number in range(10):
        engine.index_documents([store.add(title=f"Crane {number}", text=f"Crane {number} left the quay.")])
    assert [hit[0] for hit in found(view, "quay crane")] == before and np.array_equal(view._embeddings, rows)
    assert_like_a_full_build(engine, store)

"""Light models: background loading, int8 vectors, compact files. Needs no weights."""
import asyncio
import gc
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import pytest

from app import embedding_profiles, light_runtime, model_store
from app.core import hybrid_retrieval, paths
from app.core.bq_hybrid_retrieval import BQHybridRetrievalEngine
from app.core.documents import Document, DocumentStore
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine, _ReconfigurationRejected
from app.core.persistence import IndexPersistence, close_disk_caches
from app.model_store import ModelMissing

MODELS = [m.model_id for m in model_store.LIGHT_MODELS.values() if m.dimensions]
MODEL, OTHER_MODEL = MODELS[0], MODELS[1]
TEXTS = [
    "The lighthouse keeper repaired the lamp. It burned all night over the bay.",
    "Bread rises because yeast makes gas. A warm kitchen speeds this up.",
    "The treaty ended the war. Both sides signed it in spring.",
]


def vector(text: str, salt: str = "") -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256((salt + text).encode()).digest()[:4], "big")
    row = np.random.default_rng(seed).standard_normal(384).astype(np.float32)
    return row / np.linalg.norm(row)


class FakeNetwork:
    """Stands in for OnnxEmbedder. ``gate`` lets a test hold an encode call."""

    def __init__(self, salt=""):
        self.salt, self.calls, self.gate, self.entered = salt, 0, None, threading.Event()

    def encode(self, texts, *, prompt="", **_):
        self.calls += 1
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10)
        return np.stack([vector(t, self.salt) for t in texts])


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path))
    # An app that an earlier test left alive would share its cache of vectors with this one.
    monkeypatch.setattr(paths, "_active_dir", None)
    monkeypatch.setattr(paths, "_active_owner", None)
    close_disk_caches()
    network = FakeNetwork()
    monkeypatch.setattr(embedding_profiles, "load_embedder", lambda model_id: network)
    store = DocumentStore(tmp_path / "docs.db")
    documents = [store.add(title=f"Doc {i}", text=text) for i, text in enumerate(TEXTS)]
    yield store, documents, network, monkeypatch
    store.close()
    close_disk_caches()


def make(store, tmp_path, model=MODEL, load_models=False, cls=HybridRetrievalEngine):
    return cls(store, HybridConfig(embedding_model=model, use_reranking=False),
               persist_path=tmp_path / "indexes", load_models=load_models)


def ask(engine, question, **kwargs):
    return asyncio.run(engine.query(question, **kwargs))


def assert_rows_match_passages(engine):
    """Each stored row belongs to the passage at the same place."""
    assert engine._embeddings.dtype == np.int8
    assert len(engine._embeddings) == len(engine._chunks)
    for row, (_, chunk) in zip(engine._embeddings, engine._chunks, strict=True):
        cosine = row / np.linalg.norm(row.astype(np.float32)) @ vector(chunk.text)
        assert cosine > 0.999


def test_int8_rows_keep_the_ranking_of_float_vectors():
    rows = np.stack([vector(str(i)) for i in range(5000)])
    small, question = embedding_profiles.to_int8(rows), vector("question")
    found = hybrid_retrieval._dot_rows(small, question) / hybrid_retrieval._row_norms(small)
    exact = rows @ question
    assert np.abs(found - exact).max() < 0.002
    assert len(set(np.argsort(-found)[:20]) & set(np.argsort(-exact)[:20])) >= 19


def test_search_answers_by_keywords_while_the_model_loads(world, tmp_path):
    store, _, network, monkeypatch = world
    release = threading.Event()
    monkeypatch.setattr(embedding_profiles, "load_embedder", lambda model_id: release.wait(10) and network)
    engine = make(store, tmp_path)
    changes = []
    engine.build()
    engine.start_loading(on_index_changed=lambda: changes.append(1))
    assert ask(engine, "yeast bread")[0].source_document_id == store.list()[1].id
    assert engine.get_model_status()["embedding_model"]["status"] == "loading"
    before = engine.get_corpus_version()
    release.set()
    assert engine.wait_for_models(10)
    assert_rows_match_passages(engine)
    assert changes == [1]
    assert engine.get_model_status()["embedding_model"]["status"] == "ready"
    assert engine.get_corpus_version() != before  # answers saved while loading are not reused
    assert ask(engine, "yeast bread")[0].retrieval_method == "hybrid"


def test_documents_can_change_while_vectors_are_made(world, tmp_path):
    store, documents, network, _ = world
    engine = make(store, tmp_path)
    engine.build()
    network.gate = threading.Event()
    engine.start_loading()
    assert network.entered.wait(10)
    added = store.add(title="New", text="Glaciers carve valleys. The ice moves slowly downhill.")
    engine.index_documents([added])
    assert ask(engine, "glaciers carve")[0].source_document_id == added.id
    network.gate.set()
    assert engine.wait_for_models(10)
    assert {doc_id for doc_id, _ in engine._chunks} == {d.id for d in documents} | {added.id}
    assert_rows_match_passages(engine)
    # What was saved is the new state, not the one encoding began with.
    again = make(store, tmp_path)
    assert again.load_index()
    assert len(again._chunks) == len(engine._chunks)


def test_missing_weights_say_so_and_recover_after_a_download(world, tmp_path):
    store, _, network, monkeypatch = world

    def missing(model_id):
        raise model_store.ModelMissing("not here")

    monkeypatch.setattr(embedding_profiles, "load_embedder", missing)
    engine = make(store, tmp_path)
    engine.start_loading(build=True)
    assert engine.wait_for_models(10)
    assert engine.get_model_status()["embedding_model"]["status"] == "missing"
    assert ask(engine, "treaty war")[0].source_document_id == store.list()[2].id
    monkeypatch.setattr(embedding_profiles, "load_embedder", lambda model_id: network)
    engine.start_loading(retry=True)
    assert engine.wait_for_models(10)
    assert_rows_match_passages(engine)


def test_a_new_model_never_reads_the_old_models_vectors(world, tmp_path):
    store, _, network, monkeypatch = world
    make(store, tmp_path, load_models=True).build()
    changed = make(store, tmp_path, model=OTHER_MODEL)
    assert not changed.load_index()
    monkeypatch.setattr(embedding_profiles, "load_embedder", lambda model_id: FakeNetwork("other"))
    changed.start_loading(build=True)
    assert changed.wait_for_models(10)
    row = changed._embeddings[0].astype(np.float32)
    text = changed._chunks[0][1].text
    assert row / np.linalg.norm(row) @ vector(text, "other") > 0.999


def test_a_restart_reuses_saved_vectors_without_the_model(world, tmp_path):
    store, _, network, _ = world
    engine = make(store, tmp_path, load_models=True)
    engine.build()
    calls = network.calls
    again = make(store, tmp_path)
    assert again.load_index()
    assert again._chunks == engine._chunks
    np.testing.assert_array_equal(again._embeddings, engine._embeddings)
    again.build()  # e.g. after a delete: unchanged passages come from the cache
    assert network.calls == calls


def test_saved_passages_are_places_not_text_and_reject_changed_text(world, tmp_path):
    store, documents, _, _ = world
    engine = make(store, tmp_path, load_models=True)
    engine.build()
    names = {path.name for path in (tmp_path / "indexes").iterdir()}
    assert "default_tokenized.json" not in names  # the keyword index is built, not stored
    assert b"lighthouse keeper" not in (tmp_path / "indexes" / "default_chunks.json").read_bytes()
    files = IndexPersistence(tmp_path / "indexes")
    sources = {d.id: d.text for d in documents}
    assert files.load_dense_index("default", sources)[1] == engine._chunks
    assert files.load_dense_index("default") == (None, None, None)
    sources[documents[0].id] = sources[documents[0].id].replace("lamp", "door")
    assert files.load_dense_index("default", sources) == (None, None, None)


@pytest.mark.parametrize("change", [
    lambda d: d["spans"][0].__setitem__(0, 99),
    lambda d: d["spans"][0].__setitem__(3, 10**6),
    lambda d: d["spans"].pop(),
    lambda d: d.update(documents=["x"]),
    lambda d: d.pop("text_sha256"),
])
def test_damaged_span_files_are_a_miss(world, tmp_path, change):
    store, documents, _, _ = world
    make(store, tmp_path, load_models=True).build()
    path = tmp_path / "indexes" / "default_chunks.json"
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))
    sources = {d.id: d.text for d in documents}
    assert IndexPersistence(tmp_path / "indexes").load_dense_index("default", sources) == (None, None, None)


def test_index_saved_by_an_older_version_still_loads(world, tmp_path):
    """Older versions wrote float32 rows, full passage text and the keyword index."""
    store, _, _, monkeypatch = world
    engine = make(store, tmp_path, model="")
    engine._embedder = FakeNetwork()
    engine.build()
    files = IndexPersistence(tmp_path / "indexes")
    metadata = files.load_dense_index("default", {d.id: d.text for d in store.list()})[2]
    files.save_dense_index("default", engine._embeddings, engine._chunks, metadata)
    old = make(store, tmp_path, model="")
    assert old.load_index()
    assert old._embeddings.dtype == np.float32
    assert old._chunks == engine._chunks
    assert ask(old, "yeast bread")


def test_binary_index_is_built_when_vectors_arrive_late(world, tmp_path):
    store, _, _, _ = world
    engine = BQHybridRetrievalEngine(store, HybridConfig(embedding_model=MODEL, use_reranking=False),
                                     bq_enabled=True, persist_path=None, load_models=False)
    engine.build()
    assert not engine._bq_ready
    engine.start_loading()
    assert engine.wait_for_models(10)
    assert engine._bq_ready


def test_light_fingerprints_follow_the_files():
    prints = {embedding_profiles.embedding_fingerprint(model) for model in MODELS}
    assert len(prints) == len(MODELS)
    # Saved indexes of the earlier models depend on these exact values.
    assert embedding_profiles.embedding_fingerprint("google/embeddinggemma-2").startswith("a5090e0ba23fba2a")


def test_models_never_load_side_by_side_and_discarded_engines_load_nothing(world, tmp_path):
    """Overlapping loads, one per service container, once filled the memory of a whole machine."""
    store, _, network, monkeypatch = world
    lock, first, release = threading.Lock(), threading.Event(), threading.Event()
    loads, now, most = [], 0, 0

    def load(model_id):
        nonlocal now, most
        with lock:
            now += 1
            most = max(most, now)
            loads.append(model_id)
        first.set()
        assert release.wait(10)
        with lock:
            now -= 1
        return network

    monkeypatch.setattr(embedding_profiles, "load_embedder", load)
    engines = [make(store, tmp_path) for _ in range(4)]
    engines[0].start_loading()
    assert first.wait(10)
    for engine in engines[1:]:
        engine.start_loading()
    closed, kept = engines[1], engines[2]
    closed.close(seconds=0)
    waiting = engines[3]._loader
    del engine, engines[3]
    gc.collect()
    release.set()
    waiting.join(10)
    for engine in (engines[0], closed, kept):
        assert engine.wait_for_models(10)
    assert most == 1
    assert len(loads) == 2  # the first and the kept engine, not the closed or the discarded one
    assert closed._embedder is None


def test_closing_stops_encoding(world, tmp_path):
    store, _, network, _ = world
    engine = make(store, tmp_path)
    engine.build()
    network.gate = threading.Event()
    engine.start_loading()
    assert network.entered.wait(10)
    engine.close(seconds=0)
    network.gate.set()
    began = time.monotonic()
    assert engine.wait_for_models(10)
    assert time.monotonic() - began < 5
    engine.start_loading()
    assert not engine.loading()


def test_background_loader_never_installs_stale_embedder_after_reconfigure(world, tmp_path):
    store, _, _, monkeypatch = world
    loading_a, release_a = threading.Event(), threading.Event()
    networks = {MODEL: FakeNetwork("a"), OTHER_MODEL: FakeNetwork("b")}

    def load(model_id):
        if model_id == MODEL:
            loading_a.set()
            assert release_a.wait(10)
        return networks[model_id]

    monkeypatch.setattr(embedding_profiles, "load_embedder", load)
    engine = make(store, tmp_path, model=MODEL)
    engine.start_loading(build=True)
    assert loading_a.wait(10)

    reconfig_done = threading.Event()
    reconfig_err = []

    def switch():
        try:
            engine.reconfigure(HybridConfig(embedding_model=OTHER_MODEL, use_reranking=False))
        except Exception as exc:
            reconfig_err.append(exc)
        finally:
            reconfig_done.set()

    thread = threading.Thread(target=switch)
    thread.start()
    deadline = time.monotonic() + 5
    while engine._config.embedding_model != OTHER_MODEL and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine._config.embedding_model == OTHER_MODEL
    release_a.set()
    assert reconfig_done.wait(10)
    assert not reconfig_err
    assert engine.wait_for_models(10)

    assert engine._embedder.profile.model_id == OTHER_MODEL
    row = engine._embeddings[0].astype(np.float32)
    text = engine._chunks[0][1].text
    assert row / np.linalg.norm(row) @ vector(text, "b") > 0.999
    saved = json.loads((tmp_path / "indexes" / "default_metadata.json").read_text())
    assert saved["model_name"] == OTHER_MODEL


def test_background_loader_never_installs_stale_reranker_after_reconfigure(world, tmp_path):
    store, _, _, monkeypatch = world
    rerankers = [m.model_id for m in model_store.LIGHT_MODELS.values() if not m.dimensions]
    reranker_a, reranker_b = rerankers[0], rerankers[1]
    loading_a, release_a = threading.Event(), threading.Event()
    objects = {reranker_a: type("R", (), {"model_id": reranker_a})(),
               reranker_b: type("R", (), {"model_id": reranker_b})()}

    def load_rr(model_id):
        if model_id == reranker_a:
            loading_a.set()
            assert release_a.wait(10)
        return objects[model_id]

    monkeypatch.setattr(hybrid_retrieval, "load_reranker", load_rr)
    engine = HybridRetrievalEngine(
        store,
        HybridConfig(embedding_model="", reranker_model=reranker_a, use_reranking=True),
        persist_path=None,
        load_models=False,
    )
    engine.start_loading()
    assert loading_a.wait(10)

    done = threading.Event()

    def switch():
        engine.reconfigure(HybridConfig(embedding_model="", reranker_model=reranker_b, use_reranking=True))
        done.set()

    threading.Thread(target=switch).start()
    deadline = time.monotonic() + 5
    while engine._config.reranker_model != reranker_b and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine._config.reranker_model == reranker_b
    release_a.set()
    assert done.wait(10)
    assert engine.wait_for_models(10)
    assert engine._reranker is objects[reranker_b]


def test_saved_index_records_model_id_from_embedder_object_not_settings(world, tmp_path):
    store, _, _, _ = world
    engine = make(store, tmp_path, model=OTHER_MODEL)
    engine._embedder = embedding_profiles.ProfiledEmbedder(
        FakeNetwork("a"), embedding_profiles.EMBEDDING_PROFILES[MODEL],
    )
    engine.build()
    saved = json.loads((tmp_path / "indexes" / "default_metadata.json").read_text())
    assert saved["model_name"] == MODEL
    reloaded = make(store, tmp_path, model=OTHER_MODEL)
    assert not reloaded.load_index()


def test_delete_during_complete_vectors_stops_early_and_drops_deleted_doc(world, tmp_path):
    store, documents, network, _ = world
    # Add enough docs to span more than one 512-chunk int8 batch so early stop is observable.
    for i in range(600):
        store.add(title=f"Bulk {i}", text=f"Distinct passage number {i} about harbor tides.")
    engine = make(store, tmp_path)
    engine.build()
    deleted_id = documents[0].id
    network.gate = threading.Event()
    engine.start_loading()
    assert network.entered.wait(10)
    store.delete(deleted_id)
    network.gate.set()
    assert engine.wait_for_models(10)

    # Encoding stopped after the first batch instead of encoding all 603 chunks.
    assert network.calls == 1
    assert engine._embeddings is None
    assert all(doc_id != deleted_id for doc_id, _ in engine._chunks)
    hits = ask(engine, "lighthouse keeper lamp")
    assert all(hit.source_document_id != deleted_id for hit in hits)


def _main_sparse_reference(engine, query, top_k, *, title_boost, heading_boost, proximity_weight, allowed_indices=None):
    """Exact sparse scoring algorithm from main (for parity verification)."""
    from collections import Counter

    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi(engine._tokenized_corpus)
    tokenized_corpus = engine._tokenized_corpus
    query_tokens = engine._lexical_query_tokens(query)
    query_terms = {t for t in query_tokens if len(t) > 2}
    k1, b, avgdl = float(bm25.k1), float(bm25.b), float(bm25.avgdl)
    k1_plus_1, k1_one_minus_b, k1_b_over_avgdl = k1 + 1.0, k1 * (1.0 - b), k1 * b / avgdl

    bm25_scores = {}
    for term, q_mult in Counter(query_tokens).items():
        idf = bm25.idf.get(term) or 0.0
        if idf == 0.0:
            continue
        weight = float(idf) * q_mult
        for doc_idx, freqs in enumerate(bm25.doc_freqs):
            if allowed_indices is not None and doc_idx not in allowed_indices:
                continue
            tf = freqs.get(term) or 0
            if tf:
                dl = bm25.doc_len[doc_idx]
                bm25_scores[doc_idx] = bm25_scores.get(doc_idx, 0.0) + weight * (
                    tf * k1_plus_1 / (tf + k1_one_minus_b + k1_b_over_avgdl * dl)
                )
    indices = {doc_idx for doc_idx, s in bm25_scores.items() if s > 0.0}
    if title_boost > 0 and query_terms:
        for doc_id, terms in engine._doc_title_tokens.items():
            if not query_terms.isdisjoint(terms):
                indices.update(engine._doc_chunk_indices.get(doc_id, []))
    if heading_boost > 0 and query_terms:
        for idx, terms in engine._chunk_heading_tokens.items():
            if not query_terms.isdisjoint(terms):
                indices.add(idx)
    if proximity_weight > 0 and len(query_terms) > 1:
        for idx, freqs in enumerate(bm25.doc_freqs):
            if all(freqs.get(t) for t in query_terms):
                indices.add(idx)
    if allowed_indices is not None:
        indices.intersection_update(allowed_indices)
    adjusted = []
    for idx in sorted(indices):
        title_terms = engine._doc_title_tokens.get(engine._chunks[idx][0], set())
        score = (bm25_scores.get(idx, 0.0) + len(query_terms & title_terms) * title_boost
                 + len(query_terms & engine._chunk_heading_tokens.get(idx, set())) * heading_boost)
        if proximity_weight > 0 and query_terms:
            score += proximity_weight * engine._term_proximity(query_terms, tokenized_corpus[idx])
        if score > 0:
            adjusted.append((idx, score))
    adjusted.sort(key=lambda item: (-item[1], item[0]))
    return adjusted[:top_k]


def test_sparse_search_matches_main_with_title_boost_and_negative_idf(tmp_path):
    store = DocumentStore(tmp_path / "sparse.db")
    try:
        # Most words appear in every document so BM25Okapi assigns negative IDF.
        for i in range(6):
            title = f"common report {i}" if i in {0, 1} else f"other {i}"
            body = "common report summary " * (3 if i == 0 else 1) + (f"unique{i}" if i == 5 else "")
            store.add(title=title, text=body)
        engine = HybridRetrievalEngine(
            store, HybridConfig(embedding_model="", use_reranking=False), persist_path=None, load_models=False,
        )
        engine.build()
        assert engine._bm25.weight("common") < 0
        for query in ("common report", "common", "common unique5"):
            for allowed in (None, {0, 1, 5}):
                got = engine._sparse_search(
                    query, top_k=10, title_boost=0.6, heading_boost=0.4,
                    proximity_weight=0.5, allowed_indices=allowed,
                )
                expected = _main_sparse_reference(
                    engine, query, 10, title_boost=0.6, heading_boost=0.4,
                    proximity_weight=0.5, allowed_indices=allowed,
                )
                assert [idx for idx, _ in got] == [idx for idx, _ in expected]
                for (_, gs), (_, es) in zip(got, expected, strict=True):
                    assert gs == pytest.approx(es, abs=1e-12)
        # Verify clamping happened after title_boost (score is strictly below 0.6 because BM25 was negative).
        single = engine._sparse_search("common", top_k=10, title_boost=0.6, heading_boost=0.0, proximity_weight=0.0)
        assert single and single[0][1] < 0.6
    finally:
        store.close()


@pytest.mark.parametrize("moment", ["before saving", "after saving"])
def test_a_replacement_while_vectors_are_saved_leaves_every_document_findable(world, tmp_path, moment):
    store, documents, _, monkeypatch = world
    engine = make(store, tmp_path)
    engine.build()
    save = engine.save_index
    moved = Document(documents[0].id, "Doc 0", "The harbour office moved to a new street.", {})

    def replace_around_save(*args):
        monkeypatch.setattr(engine, "save_index", save)
        if moment == "before saving":
            store.upsert(moved)
            return save(*args)
        saved = save(*args)
        store.upsert(moved)
        return saved

    monkeypatch.setattr(engine, "save_index", replace_around_save)
    engine.start_loading()
    assert engine.wait_for_models(10)
    assert "yeast" in ask(engine, "bread yeast gas")[0].document.text
    assert "new street" in ask(engine, "harbour office street")[0].document.text
    assert not any("lamp" in chunk.text for _, chunk in engine._chunks)
    assert_rows_match_passages(engine)


def test_a_missing_light_model_is_refused_before_the_first_index_is_built(world, tmp_path):
    store, _, _, monkeypatch = world
    engine = make(store, tmp_path, load_models=True)
    assert not engine._chunks

    def missing(model_id):
        raise ModelMissing(model_id)

    monkeypatch.setattr(embedding_profiles, "load_embedder", missing)
    with pytest.raises(_ReconfigurationRejected, match="bun run models:get"):
        engine.reconfigure(HybridConfig(embedding_model=OTHER_MODEL, use_reranking=False))
    assert engine._config.embedding_model == MODEL


def test_documents_stored_before_the_first_index_are_found_while_vectors_are_made(world, tmp_path):
    store, _, network, _ = world
    engine = make(store, tmp_path)
    engine.build()
    network.gate = threading.Event()
    engine.start_loading()
    assert network.entered.wait(10)
    # Two uploads in a row: both are stored before the first of them reaches the index, which then takes in both.
    first = store.add(title="Ferry", text="The ferry leaves the pier at nine.")
    store.add(title="Tram", text="The tram stops beside the market.")
    engine.index_documents([first])
    gate, network.gate = network.gate, None  # Only the first batch is held.
    answers = [ask(engine, question) for question in ("ferry pier", "tram market", "bread yeast")]
    gate.set()
    assert engine.wait_for_models(10)
    assert_rows_match_passages(engine)
    assert [hits[0].document.text.split()[1] for hits in answers] == ["ferry", "tram", "rises"]


def test_replacing_a_document_removes_the_words_an_older_version_kept_on_disk(world, tmp_path):
    store, documents, _, _ = world
    engine = make(store, tmp_path, load_models=True)
    engine.build()
    folder = tmp_path / "indexes"
    old = [folder / name for name in ("default_bm25.json", "default_tokenized.json", "default_sparse_metadata.json")]
    for file in old:
        file.write_text('[["lighthouse", "keeper"]]')
    new = Document(documents[0].id, "Doc 0", "The harbour office moved to a new street.", {})
    store.upsert(new)
    engine.index_documents([new])
    assert make(store, tmp_path).load_index()
    assert not any(file.exists() for file in old)


def test_old_sparse_and_pickle_files_are_removed_with_and_without_embedder(world, tmp_path):
    store, documents, _, _ = world
    engine = make(store, tmp_path, load_models=True)
    engine.build()
    folder = tmp_path / "indexes"
    legacy_names = (
        "default_bm25.json",
        "default_tokenized.json",
        "default_sparse_metadata.json",
        "default_chunks.pkl",
        "default_bm25.pkl",
        "default_tokenized.pkl",
    )
    bystander_names = (
        "other_bm25.json",
        "other_tokenized.json",
        "other_sparse_metadata.json",
        "other_chunks.pkl",
        "other_bm25.pkl",
        "other_tokenized.pkl",
        "notes.txt",
        "default_custom.pkl",
    )
    legacy = [folder / name for name in legacy_names]
    bystanders = [folder / name for name in bystander_names]

    def plant() -> None:
        for file in legacy:
            file.write_text("old document text")
        for file in bystanders:
            file.write_text("keep me")

    # With an embedder: replacing a document removes both JSON and .pkl legacy files.
    plant()
    replaced = Document(documents[0].id, "Doc 0", "The harbour office moved to a new street.", {})
    store.upsert(replaced)
    engine.index_documents([replaced])
    assert not any(file.exists() for file in legacy)
    assert all(file.exists() for file in bystanders)
    assert make(store, tmp_path).load_index()

    # Without an embedder: saving with no embeddings keeps the dense index but removes old sparse/pkl files.
    kw_engine = HybridRetrievalEngine(
        store,
        HybridConfig(embedding_model="", use_reranking=False),
        persist_path=folder,
        load_models=False,
    )
    plant()
    assert not kw_engine.save_index()
    assert not any(file.exists() for file in legacy)
    assert all(file.exists() for file in bystanders)
    assert make(store, tmp_path).load_index()

    # Without an embedder: replacing a document removes all old sparse/pkl files.
    plant()
    updated = Document(documents[1].id, "Doc 1", "Bakers proof dough before the oven heats.", {})
    store.upsert(updated)
    kw_engine.index_documents([updated])
    assert not any(file.exists() for file in legacy)
    assert all(file.exists() for file in bystanders)

    # Without an embedder: deleting a document makes old files out of date and load_index clears them.
    plant()
    store.delete(documents[2].id)
    assert not kw_engine.load_index()
    assert not any(file.exists() for file in legacy)
    assert all(file.exists() for file in bystanders)


def test_query_builds_while_reranker_loads_and_does_not_double_build_on_start_loading(world, tmp_path):
    store, _, _, monkeypatch = world
    reranker_id = next(m.model_id for m in model_store.LIGHT_MODELS.values() if not m.dimensions)
    loading_started, release_reranker = threading.Event(), threading.Event()

    def slow_reranker(model_id):
        loading_started.set()
        assert release_reranker.wait(10)
        return type("R", (), {"model_id": model_id, "predict": lambda self, pairs: [0.5] * len(pairs)})()

    monkeypatch.setattr(hybrid_retrieval, "load_reranker", slow_reranker)
    kw_engine = HybridRetrievalEngine(
        store,
        HybridConfig(embedding_model="", reranker_model=reranker_id, use_reranking=True),
        persist_path=None,
        load_models=False,
    )
    kw_engine.start_loading()
    assert loading_started.wait(10)
    hits = ask(kw_engine, "bread yeast")
    release_reranker.set()
    assert kw_engine.wait_for_models(10)
    assert hits and "yeast" in hits[0].document.text

    dense_engine = make(store, tmp_path, load_models=True)
    builds = 0
    build_entered, release_build = threading.Event(), threading.Event()
    real_build = dense_engine._build_index

    def slow_build(*args, **kwargs):
        nonlocal builds
        builds += 1
        build_entered.set()
        assert release_build.wait(10)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(dense_engine, "_build_index", slow_build)
    dense_engine.start_loading(build=True)
    assert build_entered.wait(10)
    query_done = threading.Event()
    query_thread = threading.Thread(target=lambda: (ask(dense_engine, "bread yeast"), query_done.set()))
    query_thread.start()
    query_done.wait(0.2)
    release_build.set()
    query_thread.join(10)
    assert not query_thread.is_alive()
    assert dense_engine.wait_for_models(10)
    assert builds == 1
    assert "yeast" in ask(dense_engine, "bread yeast")[0].document.text


def test_a_question_waits_for_the_first_document_and_finds_it(tmp_path, world):
    _, _, network, monkeypatch = world
    store = DocumentStore(tmp_path / "empty.db")
    engine = make(store, tmp_path / "empty", load_models=True)
    engine.build()
    document = store.add(title="Bread", text=TEXTS[0])
    entered, release = threading.Event(), threading.Event()
    real = type(network).encode

    def slow(self, texts, **kwargs):
        if threading.current_thread() is writer:
            entered.set()
            assert release.wait(10)
        return real(self, texts, **kwargs)

    monkeypatch.setattr(type(network), "encode", slow)
    writer = threading.Thread(target=engine.index_documents, args=([document],))
    writer.start()
    assert entered.wait(10)
    threading.Timer(0.2, release.set).start()

    async def ask_and_count():
        question = asyncio.create_task(engine.query(TEXTS[0]))
        turns = 0
        while not question.done():
            await asyncio.sleep(0.01)
            turns += not release.is_set()
        return await question, turns

    hits, turns = asyncio.run(ask_and_count())
    writer.join(10)
    store.close()
    assert hits and hits[0].document.id.startswith(document.id)
    assert turns >= 3  # Other requests go on while this one waits.


def test_a_question_gets_its_turn_while_files_are_indexed(monkeypatch):
    """One model runs many batches. Another must not wait for all of them."""
    class Session:
        def run(self, _, feed):
            time.sleep(0.02)
            rows, width = feed["input_ids"].shape
            return [np.ones((rows, width, 4), dtype=np.float32)]

    def model(kind):
        made = kind.__new__(kind)
        made.session, made.inputs, made.output, made.pad_id = Session(), {"input_ids"}, "x", 0
        return made

    indexing, question = model(light_runtime.OnnxEmbedder), model(light_runtime.OnnxReranker)
    done = threading.Event()
    rows = [[1] * 400 for _ in range(300)]
    assert len(indexing._batches([400] * 300)) > 40

    def index():
        out = indexing._run(rows, None, lambda hidden, mask: hidden[:, 0])
        assert out.shape == (300, 4)
        done.set()

    thread = threading.Thread(target=index)
    thread.start()
    time.sleep(0.05)
    question._run([[1] * 12], None, lambda hidden, mask: hidden[:, 0])
    assert not done.is_set()
    thread.join(20)
    assert done.is_set()


@pytest.mark.parametrize("cls", [HybridRetrievalEngine, BQHybridRetrievalEngine])
def test_questions_that_wait_for_the_first_document_hold_one_thread_and_can_be_cancelled(world, tmp_path, cls):
    store, _, _, _ = world
    engine = make(store, tmp_path, cls=cls)
    in_the_way, indexed = threading.Event(), threading.Event()

    def writer():
        with engine._index_write_lock:
            in_the_way.set()
            assert indexed.wait(10)

    async def many():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(2))
        questions = [asyncio.create_task(engine.query("yeast bread")) for _ in range(6)]
        await asyncio.sleep(0.05)
        # Other work still finds a thread.
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "done"), 2) == "done"
        for question in questions[:3]:
            question.cancel()
        assert all(isinstance(each, asyncio.CancelledError)
                   for each in await asyncio.gather(*questions[:3], return_exceptions=True))
        indexed.set()
        return await asyncio.wait_for(asyncio.gather(*questions[3:]), 5)

    thread = threading.Thread(target=writer)
    thread.start()
    assert in_the_way.wait(5)
    try:
        answers = asyncio.run(many())
    finally:
        indexed.set()
        thread.join(5)
    assert [found[0].source_document_id for found in answers] == [store.list()[1].id] * 3


@pytest.mark.parametrize("mode", [None, "binary"])
def test_questions_asked_while_the_app_builds_the_first_index_are_all_answered(world, tmp_path, mode):
    store, _, network, _ = world
    engine = make(store, tmp_path, cls=BQHybridRetrievalEngine, load_models=True)
    network.gate = threading.Event()
    params = {"retrieval_mode": mode} if mode else None

    async def many():
        questions = [asyncio.create_task(engine.query("yeast bread", routing_params=params))]
        assert await asyncio.to_thread(network.entered.wait, 5)  # The first question is building the index.
        questions += [asyncio.create_task(engine.query("yeast bread", routing_params=params)) for _ in range(2)]
        await asyncio.sleep(0.05)
        assert not any(question.done() for question in questions)
        network.gate.set()
        return await asyncio.wait_for(asyncio.gather(*questions), 10)

    assert [found[0].source_document_id for found in asyncio.run(many())] == [store.list()[1].id] * 3


@pytest.mark.parametrize("cls", [HybridRetrievalEngine, BQHybridRetrievalEngine])
def test_an_index_that_stays_empty_because_the_app_closes_is_no_empty_library(world, tmp_path, cls):
    store, _, _, _ = world
    engine = make(store, tmp_path, cls=cls)
    engine.close()

    async def one():
        return await engine.query("yeast bread"), engine._last_cache.get("index_changed")

    assert asyncio.run(one()) == ([], "retrieval_aborted")

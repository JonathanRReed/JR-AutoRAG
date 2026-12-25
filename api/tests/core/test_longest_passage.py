"""One text without full stops used to be one passage. The search model refused it, and the whole library lost its search by meaning."""

import re

import numpy as np
import pytest

from app.core.chunking import Chunk, ChunkingStrategy, get_chunker
from app.core.documents import Document, DocumentStore
from app.core.hybrid_retrieval import MODEL_MESSAGES, HybridConfig, HybridRetrievalEngine
from app.core.passages import cut_passages, searched_text
from app.embedding_profiles import EMBEDDING_PROFILES, ProfiledEmbedder, fits

GEMMA = EMBEDDING_PROFILES["google/embeddinggemma-2"]
TEXTS = {
    "a list": "\n".join(f"{n}) the tenant keeps door {n} in good repair" for n in range(900)),
    "no spaces": "Q29udHJhY3Q" * 4000,
    "Chinese": "港口的租约规定船只停泊费用。" * 2000,
    "Japanese": "東京都の港の契約" * 3000,
}


class Model:
    """A stand-in that counts a token per three Latin letters and one per other sign."""

    def __init__(self, limit=8192):
        self.max_seq_length = limit

    def tokenizer(self, text, **_):
        return {"input_ids": re.findall(r"[A-Za-z]{1,3}|[^A-Za-z\s]", text)}

    def encode(self, texts, **_):
        return np.array([[len(text) % 7 + 1, *[1] * (GEMMA.dimensions - 1)] for text in texts], dtype=np.float32)


def engine_with(store, limit=8192, **options):
    engine = HybridRetrievalEngine(store, HybridConfig(embedding_model="", use_reranking=False, **options), persist_path=None)
    engine._embedder = ProfiledEmbedder(Model(limit), GEMMA)
    return engine


@pytest.mark.parametrize("strategy", [ChunkingStrategy.SEMANTIC, ChunkingStrategy.FIXED, ChunkingStrategy.RECURSIVE])
@pytest.mark.parametrize("name", TEXTS)
def test_one_long_text_does_not_cost_the_library_its_search_by_meaning(tmp_path, strategy, name):
    store = DocumentStore(tmp_path / "documents.db")
    store.add(title="Harbour", text="The harbour opens at six. The fee is 130 euros.")
    engine = engine_with(store, chunking_strategy=strategy)
    engine.build()

    added = store.add(title="Long", text=TEXTS[name])
    engine._index_documents([added])

    assert engine._embeddings is not None and len(engine._embeddings) == len(engine._chunks)
    assert engine._model_state("embedding_model") == "ready"


@pytest.mark.parametrize("strategy", ["semantic", "fixed", "recursive"])
@pytest.mark.parametrize("name", TEXTS)
def test_the_limit_holds_in_the_tokens_of_the_model(strategy, name):
    """Someone may choose passages of 20,000 letters, or a model that reads only 128 tokens."""
    embedder = ProfiledEmbedder(Model(128), GEMMA)
    text = TEXTS[name]

    passages = cut_passages(Document("", "Harbour", text, {"stored_as_read": "true"}),
                            get_chunker(strategy, embedder=embedder, target_size=20_000, overlap=0), 20_000, lambda t: fits(embedder, t))

    assert all(len(embedder.model.tokenizer(searched_text(p))["input_ids"]) <= 128 for p in passages)
    assert [p.index for p in passages] == list(range(len(passages)))
    assert all(text[p.start_char:p.end_char] == p.text for p in passages)
    covered = {place for p in passages for place in range(p.start_char, p.end_char)}
    assert all(place in covered or letter.isspace() for place, letter in enumerate(text))


def test_a_title_longer_than_the_model_can_read_does_not_stand_beside_every_passage():
    embedder = ProfiledEmbedder(Model(128), GEMMA)
    doc = Document("", "東" * 5000, "\n\nThe fee is 130 euros. " * 60, {"stored_as_read": "true", "filename": "港" * 5000 + ".txt"})

    passages = cut_passages(doc, get_chunker("semantic", target_size=400), 400, lambda t: fits(embedder, t))

    assert all(fits(embedder, searched_text(p)) for p in passages)


def test_a_short_passage_keeps_a_heading_longer_than_itself():
    heading = "Emergency telephone numbers of the coast guard"
    doc = Document("", "rules", f"# Rules\n\n## {heading}\n\n| a | b |\n| - | - |\n| 1 | 2 |\n", {"stored_as_read": "true"})

    passages = cut_passages(doc, get_chunker("semantic", target_size=400), 400, lambda _: True)

    assert any(p.text.startswith("| a") and heading in p.metadata["lead"] for p in passages)


def test_an_index_with_a_passage_that_is_too_long_is_cut_again_when_it_gets_its_vectors(tmp_path):
    """The index an older version saved, without vectors because the model had refused one passage."""
    store = DocumentStore(tmp_path / "documents.db")
    document = store.add(title="Long", text=TEXTS["Chinese"])
    engine = engine_with(store)
    embedder, engine._embedder = engine._embedder, None
    engine.build()
    engine._chunks = [(document.id, Chunk(document.text, 0, 0, len(document.text)))]
    engine._embedder = embedder

    assert engine._complete_vectors()

    assert len(engine._chunks) > 1 and len(engine._embeddings) == len(engine._chunks)


@pytest.mark.parametrize("strategy", [ChunkingStrategy.SEMANTIC, ChunkingStrategy.FIXED])
def test_a_library_without_vectors_is_searched_by_words_and_not_called_ready(tmp_path, monkeypatch, strategy):
    store = DocumentStore(tmp_path / "documents.db")
    store.add(title="Harbour", text="The harbour opens at six. The fee is 130 euros. The crane stands on the quay.")
    engine = engine_with(store, chunking_strategy=strategy)
    monkeypatch.setattr(engine._embedder.model, "encode", lambda *_, **__: (_ for _ in ()).throw(RuntimeError("out of memory")))

    engine.build()

    assert engine._embeddings is None and engine._chunks
    assert engine._model_state("embedding_model") == "no_vectors"
    assert "keywords only" in MODEL_MESSAGES["embedding_model"]["no_vectors"]

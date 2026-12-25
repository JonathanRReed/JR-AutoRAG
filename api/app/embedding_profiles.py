"""Versioned, local text embedding contracts. No imports of optional ML runtimes.

Model cards and pinned configs were checked on 2026-10-21. These are practical
presets, not a claim that leaderboard quality transfers to every user corpus.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import os

import numpy as np

from .model_store import LIGHT_MODELS, load_embedder, shared_model

DEFAULT_EMBEDDING_MODEL = "google/embeddinggemma-2"
LEGACY_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"


@dataclass(frozen=True)
class EmbeddingProfile:
    model_id: str
    revision: str
    label: str
    dimensions: int
    max_tokens: int
    query_prompt: str
    document_prompt: str = ""
    text_only: bool = False
    contract_version: int = 1


EMBEDDING_PROFILES = {
    "microsoft/harrier-oss-v1-0.6b": EmbeddingProfile(
        "microsoft/harrier-oss-v1-0.6b", "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
        "Harrier 0.6B · quality alternative", 1024, 32768,
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
    ),
    "google/embeddinggemma-2": EmbeddingProfile(
        "google/embeddinggemma-2", "914f7f89142e33e77833254d9c9b90c3cef7303b",
        "EmbeddingGemma 2 · lightweight text", 768, 8192,
        "task: search result | query: ", "title: none | text: ", True,
    ),
    "Qwen/Qwen3-Embedding-4B": EmbeddingProfile(
        "Qwen/Qwen3-Embedding-4B", "5cf2132abc99cad020ac570b19d031efec650f2b",
        "Qwen3 Embedding 4B · high memory", 2560, 32768,
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
    ),
    # Small int8 models that run on ONNX Runtime, without PyTorch.
    **{
        model.model_id: EmbeddingProfile(
            model.model_id, model.revision, model.label, model.dimensions, model.max_tokens, "", "", True)
        for model in LIGHT_MODELS.values() if model.dimensions
    },
}


def stored_as_int8(model_id: str) -> bool:
    """Light models keep their vectors as int8 rows. Other models keep float32, as their saved indexes do."""
    return model_id in LIGHT_MODELS


def to_int8(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to the int8 range. Search divides by row length, so the scale drops out."""
    peak = np.abs(vectors).max(axis=1, keepdims=True)
    return np.rint(vectors * (127 / np.maximum(peak, 1e-12))).astype(np.int8)


def embedding_fingerprint(model_id: str) -> str:
    profile = EMBEDDING_PROFILES.get(model_id)
    if profile is None:
        return model_id  # Preserve existing custom and legacy index identities.
    payload = {**asdict(profile), "normalization": "l2", "dtype": "float32"}
    light = LIGHT_MODELS.get(model_id)
    if light is not None:
        # onnx, not network: this is the file embedders use on every machine.
        payload.update(dtype="int8", pooling=light.pooling, files=[light.onnx.sha256, *(f.sha256 for f in light.files)])
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def encode_query(embedder, texts, **kwargs):
    """Use explicit retrieval-query formatting, retaining legacy adapters."""
    # A new Sentence Transformers release may add prompt-aware encode_query
    # to legacy models. Do not silently change old index/query contracts.
    if isinstance(embedder, ProfiledEmbedder):
        return embedder.encode_query(texts, **kwargs)
    return embedder.encode(texts, **kwargs)


def fits(embedder, text: str) -> bool:
    """False when this search model would refuse the text, or read only its beginning.

    Counted in the model's own tokens. A light model reads a long text in windows, so everything fits it.
    """
    model = getattr(embedder, "model", embedder)
    tokenizer, limit = getattr(model, "tokenizer", None), getattr(model, "max_seq_length", None)
    if isinstance(embedder, ProfiledEmbedder):
        limit = min(embedder.profile.max_tokens, limit or embedder.profile.max_tokens)
    if not callable(tokenizer) or not limit or len(text) <= limit // 8:
        return True  # A letter is at most four bytes, and a token at least one byte. Double that for the prompt.
    prompt = embedder.profile.document_prompt if isinstance(embedder, ProfiledEmbedder) else ""
    return len(tokenizer(prompt + text, truncation=False, add_special_tokens=True)["input_ids"]) <= limit


class ProfiledEmbedder:
    """Document-default adapter shared by ingestion, chunking and RAPTOR.

Queries must call encode_query. Explicit prompts prevent model defaults from
silently changing document/query roles. Fail closed on invalid vectors instead
of caching NaNs, mixing dimensions, or silently truncating long source text.
"""

    def __init__(self, model, profile: EmbeddingProfile):
        self.model = model
        self.profile = profile

    def encode(self, texts, **kwargs):
        return self._encode(texts, self.profile.document_prompt, **kwargs)

    def encode_query(self, texts, **kwargs):
        return self._encode(texts, self.profile.query_prompt, **kwargs)

    def _encode(self, texts, prompt, **kwargs):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return np.empty((0, self.profile.dimensions), dtype=np.float32)
        tokenizer = getattr(self.model, "tokenizer", None)
        if callable(tokenizer):
            limit = min(self.profile.max_tokens, getattr(self.model, "max_seq_length", self.profile.max_tokens))
            for text in items:
                tokens = tokenizer(prompt + text, truncation=False, add_special_tokens=True)["input_ids"]
                if len(tokens) > limit:
                    raise ValueError(f"Input exceeds {limit} tokens; split the source or shorten the query")
        kwargs.pop("prompt_name", None)
        kwargs.pop("prompt", None)
        kwargs.setdefault("batch_size", 4)
        kwargs.update(prompt=prompt, normalize_embeddings=True, convert_to_numpy=True)
        vectors = np.asarray(self.model.encode(items, **kwargs), dtype=np.float32)
        if vectors.shape != (len(items), self.profile.dimensions):
            raise ValueError("Embedding dimension or batch size does not match the selected profile")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("Embedding model returned non-finite or zero vectors")
        vectors = vectors / norms
        return vectors[0] if single else vectors


def load_profiled_embedder(factory, model_id: str, **extra):
    """Load a pinned built-in model without executing remote model code.

    ``factory`` is SentenceTransformer; light models do not use it.
    """
    profile = EMBEDDING_PROFILES[model_id]
    if model_id in LIGHT_MODELS:
        embedder = ProfiledEmbedder(load_embedder(model_id), profile)
        # Passages are built from whole sentences by length. Asking the model where
        # topics change embeds every sentence once more.
        embedder.supports_semantic_chunking = False
        return embedder
    options = dict(device=os.environ.get("AUTORAG_EMBEDDING_DEVICE") or None, revision=profile.revision, trust_remote_code=False,
                   model_kwargs={"dtype": "float32"}, **extra)
    if profile.text_only:
        options["config_kwargs"] = {"vision_config": None, "audio_config": None}
    key = ("embedder", model_id, factory, profile.revision, options["device"])
    return ProfiledEmbedder(shared_model(key, lambda: factory(model_id, **options)), profile)

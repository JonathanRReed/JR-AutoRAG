"""Advanced integration tests for SOTA RAG features.

Tests for:
- FLARE uncertainty triggering and retrieval
- GraphRAG entity extraction and graph queries
- Hallucination firewall edge cases
- Cache invalidation scenarios
- Orchestrator E2E flow with mock LLM
"""

from __future__ import annotations

import threading

import pytest
from types import SimpleNamespace

from app.core.cache import LRUCache, QueryCache
from app.core.flare import FLAREConfig, FLAREGenerator
from app.core.gatherer import EvidenceChunk
from app.core.graph_rag import Community, Entity, EntityType, GraphRAG, Relationship
from app.core.orchestrator import Orchestrator
from app.core.documents import Document, DocumentStore, content_sha256
from app.core.source_screening import SourceScreener
from app.core.hallucination_firewall import HallucinationFirewall


def _plain_store(tmp_path):
    """A store holding the 'allowed' and 'secret' documents, neither of which addresses the assistant."""
    store = DocumentStore(tmp_path / "documents.db")
    store.upsert(Document(id="allowed", title="Allowed", text="allowed public content", metadata={}))
    store.upsert(Document(id="secret", title="Secret", text="secret confidential content", metadata={}))
    return store


@pytest.fixture
def sample_chunks():
    """Create sample evidence chunks for testing."""
    return [
        EvidenceChunk(
            id="chunk_1",
            title="Financial Report Q3",
            snippet="Revenue increased by 25% year-over-year, reaching $10.5 billion in Q3 2025.",
            score=0.95,
        ),
        EvidenceChunk(
            id="chunk_2",
            title="Market Analysis",
            snippet="The company expanded into European markets, opening offices in London and Berlin.",
            score=0.88,
        ),
        EvidenceChunk(
            id="chunk_3",
            title="Strategy Overview",
            snippet="Management outlined a five-year growth strategy focusing on AI and cloud services.",
            score=0.82,
        ),
    ]


@pytest.fixture
def conflicting_chunks():
    """Chunks with contradictory information."""
    return [
        EvidenceChunk(
            id="chunk_a",
            title="Report A",
            snippet="The project was completed on time and under budget.",
            score=0.9,
        ),
        EvidenceChunk(
            id="chunk_b",
            title="Report B",
            snippet="The project was not completed on time and exceeded the budget.",
            score=0.85,
        ),
    ]


class TestFLAREIntegration:
    """Tests for FLARE active retrieval triggering."""

    def test_confidence_estimation(self):
        """Test that uncertainty patterns lower confidence scores."""
        config = FLAREConfig(confidence_threshold=0.5)
        generator = FLAREGenerator(config=config)

        confident = "The revenue was $10.5 billion in Q3 2025."
        confident_signal = generator._estimate_confidence(confident)

        uncertain = "I'm not sure, but perhaps the revenue might have been around $10 billion."
        uncertain_signal = generator._estimate_confidence(uncertain)

        assert confident_signal.aggregate > uncertain_signal.aggregate, \
            f"Confident ({confident_signal.aggregate}) should > Uncertain ({uncertain_signal.aggregate})"


    def test_sentence_splitting(self):
        """Test proper sentence segmentation for FLARE."""
        generator = FLAREGenerator()

        text = "First sentence. Second sentence! Third sentence?"
        sentences = generator._split_sentences(text)

        assert len(sentences) == 3
        assert "First sentence" in sentences[0]
        assert "Second sentence" in sentences[1]
        assert "Third sentence" in sentences[2]


class TestGraphRAGIntegration:
    """Tests for GraphRAG entity extraction and graph queries."""

    def test_entity_normalization(self):
        """Test entity name normalization for consistent matching."""
        graph = GraphRAG()

        name1 = graph._normalize_name("John Smith")
        name2 = graph._normalize_name("JOHN SMITH")
        name3 = graph._normalize_name("john smith")

        assert name1 == name2 == name3

    def test_simple_query_entities(self):
        """Test entity matching against simple queries."""
        graph = GraphRAG()

        graph.entities["apple"] = Entity(name="Apple", type=EntityType.ORGANIZATION)
        graph.entities["microsoft"] = Entity(name="Microsoft", type=EntityType.ORGANIZATION)
        graph.entities["ai"] = Entity(name="AI", type=EntityType.CONCEPT)

        matches = graph.query_entities("Apple and Microsoft are competing in AI", top_k=3)

        assert len(matches) > 0


    def test_graph_serialization_preserves_chunk_document_scope(self):
        """Graph serialization preserves chunk-to-document ownership for scoped retrieval."""
        graph = GraphRAG()
        graph.entities["apple"] = Entity(
            name="Apple",
            type=EntityType.ORGANIZATION,
            mentions=["allowed-0"],
        )
        graph.chunk_documents["allowed-0"] = "allowed"

        restored = GraphRAG.from_dict(graph.to_dict())

        assert restored.chunk_documents == {"allowed-0": "allowed"}

    @pytest.mark.asyncio
    async def test_orchestrator_graph_build_only_uses_scoped_documents(self, tmp_path):
        """Scoped GraphRAG builds must not send out-of-scope chunks to the LLM provider."""

        class RecordingProvider:
            def __init__(self):
                self.prompts = []

            async def chat(self, messages):
                self.prompts.append("\n".join(message["content"] for message in messages))
                return '{"entities": [{"name": "Allowed", "type": "CONCEPT", "description": "allowed"}], "relationships": []}'

        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator._source_screener = SourceScreener(_plain_store(tmp_path))
        orchestrator._config = SimpleNamespace(retrieval=SimpleNamespace(graph=True))
        orchestrator._provider = RecordingProvider()
        orchestrator._chunk_records = [
            ("allowed", SimpleNamespace(index=0, text="allowed public content")),
            ("secret", SimpleNamespace(index=0, text="secret confidential content")),
        ]
        # Digests of the source text when the records were taken.
        orchestrator._artifact_source_digests = {
            "allowed": content_sha256("allowed public content"),
            "secret": content_sha256("secret confidential content"),
        }
        orchestrator._document_trees = {}
        orchestrator._graph_rag = None
        orchestrator._graph_ready = False
        orchestrator._graph_scope_document_ids = None
        orchestrator._derived_lock = threading.Lock()
        orchestrator._derived_generation = 0

        await orchestrator._ensure_graph_context(document_ids=["allowed"])

        prompt_text = "\n".join(orchestrator._provider.prompts)
        assert "allowed public content" in prompt_text
        assert "secret confidential content" not in prompt_text
        assert orchestrator._graph_scope_document_ids == ("allowed",)

    def test_a_list_of_every_document_shares_the_graph_of_no_list(self):
        """A key that may read everything must not rebuild the owner's graph, nor the owner that key's."""
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator._chunk_records = [("one", None), ("two", None)]
        orchestrator._graph_scope_document_ids = None
        assert orchestrator._graph_scope_matches(None)
        assert orchestrator._graph_scope_matches(["two", "one"])
        assert not orchestrator._graph_scope_matches(["one"])

        # A document indexed after the list was made is not in it.
        orchestrator._chunk_records.append(("private", None))
        assert orchestrator._graph_scope_matches(None)
        assert not orchestrator._graph_scope_matches(["two", "one"])

    @pytest.mark.asyncio
    async def test_a_summary_from_a_document_outside_the_list_is_never_used(self, tmp_path):
        """Also when the graph was rebuilt with a new document after its scope was checked."""
        graph = GraphRAG()
        graph._graph = object()
        graph.entities["allowed"] = Entity(
            name="Allowed", type=EntityType.CONCEPT, description="", mentions=["allowed-0", "secret-0"],
        )
        graph.chunk_documents = {"allowed-0": "allowed", "secret-0": "secret"}
        graph.communities = [Community(id=1, entities=["allowed"], summary="a summary with the secret in it")]
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator._source_screener = SourceScreener(_plain_store(tmp_path))
        orchestrator._graph_rag = graph
        orchestrator._graph_scope_document_ids = ("allowed",)
        orchestrator._artifact_source_digests = {
            "allowed": content_sha256("allowed public content"),
            "secret": content_sha256("secret confidential content"),
        }
        assert await orchestrator._retrieve_with_graph("allowed project", ["allowed"]) == []

    @pytest.mark.asyncio
    async def test_orchestrator_graph_retrieval_respects_scope_and_entity_api(self, tmp_path):
        """Graph retrieval should use Entity objects and omit out-of-scope communities."""
        graph = GraphRAG()
        graph._graph = object()
        graph.entities["allowed"] = Entity(
            name="Allowed",
            type=EntityType.CONCEPT,
            description="allowed project",
            mentions=["allowed-0"],
        )
        graph.entities["secret"] = Entity(
            name="Secret",
            type=EntityType.CONCEPT,
            description="secret project",
            mentions=["secret-0"],
        )
        graph.chunk_documents = {"allowed-0": "allowed", "secret-0": "secret"}
        graph.communities = [
            Community(id=1, entities=["allowed"], summary="allowed summary"),
            Community(id=2, entities=["secret"], summary="secret summary"),
        ]

        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator._source_screener = SourceScreener(_plain_store(tmp_path))
        orchestrator._graph_rag = graph
        orchestrator._graph_scope_document_ids = ("allowed",)
        # Provenance recorded when the graph was built.
        orchestrator._artifact_source_digests = {
            "allowed": content_sha256("allowed public content"),
            "secret": content_sha256("secret confidential content"),
        }

        chunks = await orchestrator._retrieve_with_graph("allowed secret project", ["allowed"])

        assert [chunk.snippet for chunk in chunks] == ["allowed summary"]

    def test_graph_serialization(self):
        """Test graph to_dict and from_dict roundtrip."""
        graph = GraphRAG()
        graph.entities["test"] = Entity(name="Test", type=EntityType.CONCEPT)
        graph.relationships.append(
            Relationship(source="A", target="B", relation="related_to")
        )

        data = graph.to_dict()

        restored = GraphRAG.from_dict(data)

        assert "test" in restored.entities
        assert len(restored.relationships) == 1


class TestHallucinationFirewallIntegration:
    """Tests for hallucination detection edge cases."""

    def test_detects_citations(self, sample_chunks):
        """Test citation detection patterns."""
        firewall = HallucinationFirewall()

        assert firewall._has_citation("Revenue was $10B [1].")
        assert firewall._has_citation("As stated (Source: Report).")
        assert firewall._has_citation("According to ChunkID:123.")

        assert not firewall._has_citation("Revenue was $10B.")

    def test_meta_sentence_filtering(self):
        """Test that metadata sentences are not counted as claims."""
        firewall = HallucinationFirewall()

        assert firewall._is_meta_sentence("## Summary")
        assert firewall._is_meta_sentence("**Note:**")
        assert firewall._is_meta_sentence("Sources:")
        assert firewall._is_meta_sentence("N/A")
        assert firewall._is_meta_sentence("Hi")

        assert not firewall._is_meta_sentence("The company grew by 25% in Q3.")

    def test_term_overlap_scoring(self, sample_chunks):
        """Test term overlap calculation."""
        firewall = HallucinationFirewall()

        high_overlap = (
            "Revenue increased by 25% to reach $10.5 billion. "
            "The company expanded into European markets including London."
        )

        result = firewall.verify(high_overlap, sample_chunks, "What happened?")
        assert result.pass_rate > 0.5

    def test_strict_mode_marks_unverified(self, sample_chunks):
        """Test strict mode adds warning markers."""
        firewall = HallucinationFirewall(strict_mode=True, min_overlap=0.9)

        answer = "Revenue was $10B [1]. Also, aliens visited the CEO."

        result = firewall.verify(answer, sample_chunks, "What happened?")

        if result.flagged_claims:
            assert "[UNVERIFIED]" in result.cleaned_answer

    def test_pass_rate_calculation(self, sample_chunks):
        """Test pass rate is calculated correctly."""
        firewall = HallucinationFirewall()

        answer = "Revenue increased. The company expanded to Europe."

        result = firewall.verify(answer, sample_chunks, "What happened?")

        assert 0.0 <= result.pass_rate <= 1.0
        assert result.verified_claims + len(result.flagged_claims) == result.total_claims


class TestCacheInvalidation:
    """Tests for cache key generation and invalidation."""

    def test_config_hash_changes_key(self):
        """Different config hashes should produce different cache keys."""
        cache = QueryCache()

        key1 = cache._make_key("test", config_hash="abc123")
        key2 = cache._make_key("test", config_hash="xyz789")

        assert key1 != key2

    def test_lru_eviction_order(self):
        """Test LRU eviction works correctly."""
        cache: LRUCache[str] = LRUCache(max_size=2)

        cache.set("a", "value_a")
        cache.set("b", "value_b")

        # Access 'a' to make it recently used
        cache.get("a")

        # Add 'c' - should evict 'b' (least recently used)
        cache.set("c", "value_c")

        assert cache.get("a") == "value_a"
        assert cache.get("b") is None
        assert cache.get("c") == "value_c"


class TestEmbeddingModelPresets:
    """Tests for new embedding model preset system."""

    def test_config_preset_override(self):
        """Test that model_preset overrides embedding_model."""
        from app.core.hybrid_retrieval import EmbeddingModelPreset, HybridConfig

        config = HybridConfig(model_preset=EmbeddingModelPreset.BGE_M3)

        # __post_init__ should set embedding_model from preset
        assert config.embedding_model == "BAAI/bge-m3"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

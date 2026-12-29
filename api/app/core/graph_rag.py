"""GraphRAG: Knowledge graph construction and graph-guided retrieval.

This module provides:
- Entity extraction from documents using LLM
- Relationship extraction between entities
- Knowledge graph construction via NetworkX
- Community detection for thematic clustering
- Graph-guided retrieval for multi-hop reasoning

Based on: From Local to Global: A GraphRAG Approach to Query-Focused Summarization
Paper: https://arxiv.org/abs/2404.16130
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

from . import model_queue
from .evidence_framing import evidence_rule, new_boundary, render_evidence_block
from .pii_detector import clip_text

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk
    from .providers import LLMProvider


_JSON_WHITESPACE = " \t\n\r"


def _strip_trailing_commas(text: str) -> str:
    """Drop commas outside JSON strings whose next non-whitespace character is } or ]."""
    out: list[str] = []
    in_string = False
    escaped = False
    end = len(text)
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == ",":
            j = i + 1
            while j < end and text[j] in _JSON_WHITESPACE:
                j += 1
            if j < end and text[j] in "}]":
                continue
        out.append(ch)
    return "".join(out)


def _parse_llm_json(text: str) -> dict[str, Any] | None:
    """Parse strict JSON, then retry once after structural trailing-comma repair."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            data = json.loads(_strip_trailing_commas(text))
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


class EntityType(str, Enum):
    """Standard entity types for knowledge graphs."""
    PERSON = "person"
    ORGANIZATION = "organization"
    LOCATION = "location"
    CONCEPT = "concept"
    EVENT = "event"
    PRODUCT = "product"
    TECHNOLOGY = "technology"
    OTHER = "other"


@dataclass
class Entity:
    """An entity extracted from documents."""
    name: str
    type: EntityType
    description: str = ""
    mentions: list[str] = field(default_factory=list)  # chunk_ids where mentioned
    embedding: list[float] | None = None

    def __hash__(self) -> int:
        return hash(self.name.lower())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Entity):
            return False
        return self.name.lower() == other.name.lower()


@dataclass
class Relationship:
    """A relationship between two entities."""
    source: str  # entity name
    target: str  # entity name
    relation: str  # e.g., "works_for", "related_to", "part_of"
    weight: float = 1.0
    chunk_ids: list[str] = field(default_factory=list)  # evidence chunks
    description: str = ""


@dataclass
class Community:
    """A thematic community of related entities."""
    id: int
    entities: list[str]  # entity names
    summary: str = ""
    level: int = 0  # Hierarchy level (for Leiden algorithm)


class GraphRAG:
    """Knowledge graph construction and graph-guided retrieval.

    Implements the GraphRAG approach:
    1. Extract entities and relationships from chunks
    2. Build a knowledge graph
    3. Detect communities for thematic clustering
    4. Generate community summaries
    5. Use graph structure for multi-hop reasoning
    """

    KNOWLEDGE_EXTRACTION_PROMPT = """Extract a knowledge graph from the following text.
Identify all high-value entities and the relationships between them.

Entity types: PERSON, ORGANIZATION, LOCATION, CONCEPT, EVENT, PRODUCT, TECHNOLOGY, OTHER

Text:
{text}

Respond in VALID JSON format with this structure:
{{
  "entities": [
    {{"name": "Entity Name", "type": "TYPE", "description": "concise description"}}
  ],
  "relationships": [
    {{"source": "Entity Name", "target": "Entity Name", "relation": "type_of_link", "description": "how they are linked"}}
  ]
}}

STRICT FORMATTING RULES:
1. Return ONLY the JSON object.
2. Do NOT use markdown code blocks (```json).
3. Do NOT add preamble or explanation.
4. Escape quotes within strings.
"""

    def __init__(self) -> None:
        self.entities: dict[str, Entity] = {}
        self.relationships: list[Relationship] = []
        self.communities: list[Community] = []
        self.chunk_documents: dict[str, str] = {}
        self.build_id: str | None = None
        self.memory_only = False
        self.failures = 0
        self._incomplete: set[str] = set()
        self._graph: Any = None  # NetworkX graph

    @property
    def graph(self) -> Any:
        """Public accessor for the NetworkX graph."""
        return self._graph

    def _normalize_name(self, name: str) -> str:
        """Normalize entity name for consistent matching."""
        return name.strip().lower()

    async def extract_knowledge_from_chunk(
        self,
        chunk_text: str,
        chunk_id: str,
        provider: LLMProvider,
        should_continue: Callable[[], bool] | None = None,
        *, single_attempt: bool = False,
    ) -> tuple[list[Entity], list[Relationship]]:
        """Extract both entities and relationships in a single pass with retries.

        ``should_continue`` is checked before every attempt, so a retry does
        not send the chunk again once it returns False.
        """
        import re

        boundary = new_boundary()
        prompt = self.KNOWLEDGE_EXTRACTION_PROMPT.format(
            text=render_evidence_block(
                [{"number": 1, "chunk_id": chunk_id, "title": "", "trust_level": "unverified", "body": chunk_text[:2500]}],
                boundary,
            )
        )

        # Retry loop for reliability with local models
        for attempt in range(3):
            if should_continue is not None and not should_continue():
                return [], []
            try:
                response = await model_queue.background_chat(provider, [
                    {
                        "role": "system",
                        "content": "You are a precise knowledge graph extractor. Always respond in valid JSON. "
                        "No Markdown. " + evidence_rule(boundary),
                    },
                    {"role": "user", "content": prompt},
                ], 1024, should_continue)
                if response is None:
                    return [], []

                clean_response = response.strip()

                # Robust JSON extraction: Handle markdown code blocks common in local models
                # Try to find content inside ```json ... ``` or just { ... }
                json_block_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', clean_response, re.IGNORECASE)
                if json_block_match:
                    clean_response = json_block_match.group(1)
                else:
                    json_match = re.search(r'(\{[\s\S]*\})', clean_response)
                    if json_match:
                        clean_response = json_match.group(1)

                data = _parse_llm_json(clean_response)
                if data is None:
                    if not single_attempt and attempt < 2:
                        continue
                    raise ValueError(f"Failed to parse JSON: {clean_response[:100]}...")

                if not all(isinstance(data.get(key), list) for key in ("entities", "relationships")):
                    if not single_attempt:
                        # Hosted providers used to accept this reply. Do not send another request.
                        self._incomplete.add(chunk_id)
                        self.failures += 1
                        return [], []
                    raise ValueError("Incomplete extraction")
                entities = []
                for e_data in data.get("entities", []):
                    name = e_data.get("name", "").strip()
                    if not name:
                        continue

                    type_str = e_data.get("type", "OTHER").upper()
                    try:
                        entity_type = EntityType(type_str.lower())
                    except ValueError:
                        entity_type = EntityType.OTHER

                    entities.append(Entity(
                        name=name,
                        type=entity_type,
                        description=e_data.get("description", ""),
                        mentions=[chunk_id],
                    ))

                relationships = []
                for r_data in data.get("relationships", []):
                    source = r_data.get("source", "").strip()
                    target = r_data.get("target", "").strip()
                    relation = r_data.get("relation", "").strip()
                    if not (source and target and relation):
                        continue

                    relationships.append(Relationship(
                        source=source,
                        target=target,
                        relation=relation,
                        chunk_ids=[chunk_id],
                        description=r_data.get("description", ""),
                    ))

                return entities, relationships

            except Exception as e:
                if single_attempt:
                    raise
                await asyncio.sleep(0.5 * (attempt + 1))
                if attempt == 2:
                    # Provide more descriptive error details for debugging
                    # The message can quote model output about the chunk's
                    # text, so only the exception type is logged.
                    error_msg = str(e) or "Empty error message"
                    if "Provider request failed" in error_msg:
                        print(f"GraphRAG Error: LLM Provider failed to process chunk {chunk_id} after 3 retries. Error: {type(e).__name__}")
                    else:
                        print(f"GraphRAG Warning: Failed to parse extraction JSON for chunk {chunk_id}: {type(e).__name__}")

        return [], []

    async def extract_entities_from_chunk(
        self,
        chunk_text: str,
        chunk_id: str,
        provider: LLMProvider,
    ) -> list[Entity]:
        """Deprecated: Use extract_knowledge_from_chunk for better performance."""
        entities, _ = await self.extract_knowledge_from_chunk(chunk_text, chunk_id, provider)
        return entities

    async def extract_relationships_from_chunk(
        self,
        chunk_text: str,
        chunk_id: str,
        entities: list[Entity],
        provider: LLMProvider,
    ) -> list[Relationship]:
        """Deprecated: Use extract_knowledge_from_chunk for better performance."""
        # This is now effectively a no-op if called after extraction,
        # but kept for interface compatibility.
        return []

    async def build_from_chunks(
        self,
        chunks: list[EvidenceChunk],
        provider: LLMProvider,
        on_progress: Callable[[str, int, int, str | None], None] | None = None,
        should_continue: Callable[[], bool] | None = None,
        passages: dict | None = None,
    ) -> None:
        """Build knowledge graph from document chunks.

        This is the main entry point for graph construction.
        Extracts entities and relationships from all chunks.
        ``should_continue`` is checked before each chunk is sent to the
        model; once it returns False no further chunk is sent.
        """

        local = model_queue.local(provider)
        semaphore = asyncio.Semaphore(1 if local else 3)
        total_chunks = len(chunks)
        processed_chunks = 0
        results = [([], []) for _ in chunks]
        if not local:
            passages = None
        model = (type(provider), getattr(provider, "base_url", None), getattr(provider, "default_model", None))
        keys = [
            (model, c.doc_id, c.id, hashlib.sha256(c.snippet.encode()).digest()) for c in chunks
        ] if passages is not None else []

        async def process_chunk(index: int) -> int | None:
            nonlocal processed_chunks
            chunk = chunks[index]
            chunk_id = getattr(chunk, "id", str(id(chunk)))
            if (doc_id := getattr(chunk, "doc_id", None)) is not None:
                self.chunk_documents[chunk_id] = doc_id
            text = getattr(chunk, "snippet", "") or getattr(chunk, "text", "")
            async with semaphore:
                if should_continue and not should_continue():
                    return None
                saved = passages.get(keys[index]) if passages is not None else None
                if saved is not None:
                    results[index] = copy.deepcopy(saved)
                elif text:
                    try:
                        results[index] = await self.extract_knowledge_from_chunk(
                            text, chunk_id, provider, should_continue, single_attempt=local,
                        )
                    except Exception:
                        return index
                if should_continue and not should_continue():
                    return None
                if chunk_id in self._incomplete:
                    return None
                if saved is None and passages is not None:
                    passages[keys[index]] = copy.deepcopy(results[index])
                processed_chunks += 1
                if on_progress:
                    entities, relations = results[index]
                    detail = f"Found {len(entities)} entities, {len(relations)} relations"
                    on_progress("extracting_graph", processed_chunks, total_chunks, "reused" if saved else detail)
                return None

        if on_progress:
            on_progress("extracting_graph", 0, total_chunks)

        # Put failed calls at the back. Merge in passage order even when a retry finishes last.
        pending = list(range(total_chunks))
        if passages is not None:
            pending.sort(key=lambda i: keys[i] not in passages)
        for attempt in range(2):
            if not pending or (should_continue and not should_continue()):
                break
            if attempt:
                await asyncio.sleep(0.5)
            if local:
                outcomes = []
                for i in pending:
                    if should_continue and not should_continue():
                        return
                    outcomes.append(await process_chunk(i))
            else:
                outcomes = await asyncio.gather(*(process_chunk(i) for i in pending))
            pending = [i for i in outcomes if i is not None]
        self.failures += len(pending)
        all_entities = [entity for entities, _ in results for entity in entities]
        all_relationships = [rel for _, relationships in results for rel in relationships]

        for entity in all_entities:
            norm_name = self._normalize_name(entity.name)
            if norm_name in self.entities:
                self.entities[norm_name].mentions.extend(entity.mentions)
            else:
                self.entities[norm_name] = entity

        self.relationships.extend(all_relationships)

        self._build_networkx_graph()

    def _build_networkx_graph(self) -> None:
        """Construct NetworkX graph from entities and relationships."""
        try:
            import networkx as nx

            self._graph = nx.Graph()

            for name, entity in self.entities.items():
                self._graph.add_node(
                    name,
                    type=entity.type.value,
                    description=entity.description,
                    mentions=len(entity.mentions),
                )

            for rel in self.relationships:
                source_norm = self._normalize_name(rel.source)
                target_norm = self._normalize_name(rel.target)

                if source_norm in self.entities and target_norm in self.entities:
                    if self._graph.has_edge(source_norm, target_norm):
                        self._graph[source_norm][target_norm]['weight'] += rel.weight
                    else:
                        self._graph.add_edge(
                            source_norm,
                            target_norm,
                            relation=rel.relation,
                            weight=rel.weight,
                            description=rel.description,
                        )
        except ImportError:
            self._graph = None

    def detect_communities(self) -> list[Community]:
        """Detect communities in the knowledge graph.

        Uses Louvain algorithm for community detection.
        Falls back to connected components if not available.
        """
        if self._graph is None:
            return []

        try:
            import networkx as nx

            try:
                from networkx.algorithms.community import louvain_communities
                communities_set = louvain_communities(self._graph, seed=42)
            except (ImportError, AttributeError):
                communities_set = list(nx.connected_components(self._graph))

            self.communities = []
            for i, members in enumerate(sorted(sorted(group) for group in communities_set)):
                community = Community(
                    id=i,
                    entities=members,
                )
                self.communities.append(community)

            return self.communities
        except Exception:
            return []

    async def summarize_communities(
        self,
        provider: LLMProvider,
        on_progress: Callable[[str, int, int, str | None], None] | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> dict[int, str]:
        """Generate summaries for each community.

        ``should_continue`` is checked before each summary is requested.
        """
        summaries = {}

        total_communities = len(self.communities)
        processed_communities = 0
        semaphore = asyncio.Semaphore(1 if model_queue.local(provider) else 5)

        async def summarize_community(community: Community, retry=False) -> None:
            nonlocal processed_communities

            if not community.entities:
                summary = "Empty community"
                community.summary = summary
                summaries[community.id] = summary
                processed_communities += 1
                if on_progress:
                    on_progress("summarizing_communities", processed_communities, total_communities)
                return
            if len(community.entities) < 2:
                summary = f"Single entity: {community.entities[0]}"
                community.summary = summary
                summaries[community.id] = summary
                processed_communities += 1
                if on_progress:
                    on_progress("summarizing_communities", processed_communities, total_communities)
                return

            entity_info = []
            for name in community.entities[:10]:  # Limit to 10 entities
                if name in self.entities:
                    entity = self.entities[name]
                    entity_info.append(f"- {entity.name} ({entity.type.value}): {entity.description}")

            community_rels = []
            community_set = {self._normalize_name(e) for e in community.entities}
            for rel in self.relationships:
                src_norm = self._normalize_name(rel.source)
                tgt_norm = self._normalize_name(rel.target)
                if src_norm in community_set and tgt_norm in community_set:
                    community_rels.append(f"- {rel.source} {rel.relation} {rel.target}")
                    if len(community_rels) >= 20:
                        break

            prompt = f"""Summarize this thematic cluster of entities and their relationships.

Entities:
{chr(10).join(entity_info)}

Relationships:
{chr(10).join(community_rels) if community_rels else '(No explicit relationships)'}

Write a 1-2 sentence summary describing the main theme or topic of this cluster."""

            try:
                async with semaphore:
                    if should_continue is not None and not should_continue():
                        return
                    response = await model_queue.background_chat(provider, [
                        {"role": "system", "content": "You are a knowledge graph summarizer."},
                        {"role": "user", "content": prompt},
                    ], 192, should_continue)
                    if response is None:
                        return
                    if not response.strip():
                        raise ValueError("Empty summary")
                # A cut inside an email address or phone number would leave a
                # piece that redaction no longer recognises.
                community.summary = clip_text(response.strip(), 300)
                summaries[community.id] = community.summary
            except Exception:
                if not retry and model_queue.local(provider):
                    failed.append(community)
                    return
                if retry:
                    self.failures += 1
                community.summary = f"Cluster of {len(community.entities)} related entities"
                summaries[community.id] = community.summary

            processed_communities += 1
            if on_progress:
                on_progress("summarizing_communities", processed_communities, total_communities)

        if on_progress:
            on_progress("summarizing_communities", 0, total_communities)

        failed = []
        if model_queue.local(provider):
            for community in self.communities:
                if should_continue and not should_continue():
                    return summaries
                await summarize_community(community)
        else:
            await asyncio.gather(*(summarize_community(c) for c in self.communities))
        if failed and (not should_continue or should_continue()):
            await asyncio.sleep(0.5)
            for community in failed:
                if should_continue and not should_continue():
                    return summaries
                await summarize_community(community, retry=True)
        return summaries

    def query_entities(self, query: str, top_k: int = 5) -> list[Entity]:
        """Find entities relevant to a query via simple matching."""
        query_terms = set(re.findall(r'\b[a-z]{3,}\b', query.lower()))

        scored_entities = []
        for name, entity in self.entities.items():
            entity_terms = set(re.findall(r'\b[a-z]{3,}\b', name.lower()))
            entity_terms.update(re.findall(r'\b[a-z]{3,}\b', entity.description.lower()))

            overlap = len(query_terms & entity_terms)
            if overlap > 0:
                scored_entities.append((entity, overlap))

        scored_entities.sort(key=lambda x: (-x[1], self._normalize_name(x[0].name)))
        return [e for e, _ in scored_entities[:top_k]]

    def multi_hop_query(
        self,
        query: str,
        hops: int = 2,
        top_k: int = 5,
    ) -> list[str]:
        """Follow relationships for multi-hop reasoning.

        Returns chunk_ids that may contain relevant information
        based on graph traversal.
        """
        if self._graph is None:
            return []

        try:

            start_entities = self.query_entities(query, top_k=3)
            if not start_entities:
                return []

            visited_chunks: dict[str, None] = {}
            visited_entities: set[str] = set()

            queue = [(self._normalize_name(e.name), 0) for e in start_entities]

            while queue:
                entity_name, depth = queue.pop(0)

                if entity_name in visited_entities:
                    continue
                visited_entities.add(entity_name)

                if entity_name in self.entities:
                    visited_chunks.update(dict.fromkeys(self.entities[entity_name].mentions))

                if depth < hops and entity_name in self._graph:
                    for neighbor in sorted(self._graph.neighbors(entity_name)):
                        if neighbor not in visited_entities:
                            queue.append((neighbor, depth + 1))

            return list(visited_chunks)[:top_k * hops]
        except Exception:
            return []

    def ppr_retrieve(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.15,
        max_iter: int = 30,
        tol: float = 1e-6,
        seed_entities: list[str] | None = None,
        allowed_doc_ids: set[str] | list[str] | None = None,
        strict_provenance: bool = True,
        indexed_chunks: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Deterministic Personalized PageRank over the entity-chunk bipartite graph.

        Implements HippoRAG 2-style multi-hop passage ranking:
            r_{t+1} = alpha * s + (1 - alpha) * P^T r_t
        using sparse NumPy edge arrays (O(E) memory and time) with zero external
        graph dependencies.
        """
        if top_k <= 0 or not self.entities:
            return []

        allowed_set = set(allowed_doc_ids) if allowed_doc_ids is not None else None

        def chunk_allowed(chunk_id: str) -> bool:
            if allowed_set is None:
                return True
            doc_id = self.chunk_documents.get(chunk_id)
            if doc_id is not None:
                return doc_id in allowed_set
            if strict_provenance:
                return False
            if "-" in chunk_id:
                return chunk_id.rsplit("-", 1)[0] in allowed_set
            return False

        entity_names = sorted(self.entities.keys())
        entity_index = {name: i for i, name in enumerate(entity_names)}

        mentions: dict[str, None] = {}
        for name in entity_names:
            for cid in self.entities[name].mentions:
                if chunk_allowed(cid):
                    mentions[cid] = None
        for rel in self.relationships:
            for cid in rel.chunk_ids:
                if chunk_allowed(cid):
                    mentions[cid] = None

        if not mentions:
            return []

        # Use the live index order when available, otherwise first mention.
        chunk_ids = list(mentions) if indexed_chunks is None else [cid for cid in indexed_chunks if cid in mentions]
        num_entities = len(entity_names)
        chunk_index = {cid: num_entities + i for i, cid in enumerate(chunk_ids)}
        num_nodes = num_entities + len(chunk_ids)

        # Build personalization vector over seed entities.
        seed_weights: dict[int, float] = {}
        if seed_entities is not None:
            for raw_name in seed_entities:
                norm = self._normalize_name(raw_name)
                if norm in entity_index:
                    idx = entity_index[norm]
                    seed_weights[idx] = seed_weights.get(idx, 0.0) + 1.0
        else:
            query_lower = query.strip().lower()
            query_terms = set(re.findall(r"\b[a-z0-9]{2,}\b", query_lower))
            for norm, entity in self.entities.items():
                score = 0.0
                if norm and norm in query_lower:
                    prefix = r"\b" if norm[0].isalnum() else r"(?<!\w)"
                    suffix = r"\b" if norm[-1].isalnum() else r"(?!\w)"
                    if re.search(prefix + re.escape(norm) + suffix, query_lower):
                        score += 2.0
                name_terms = set(re.findall(r"\b[a-z0-9]{2,}\b", norm))
                desc_terms = set(
                    re.findall(r"\b[a-z0-9]{2,}\b", entity.description.lower())
                )
                score += 1.5 * len(query_terms & name_terms)
                score += 0.5 * len(query_terms & desc_terms)
                if score > 0.0:
                    seed_weights[entity_index[norm]] = score

        if not seed_weights:
            return []

        # Build undirected sparse edge weights over (entities + allowed chunks) in O(E).
        edge_weights: dict[tuple[int, int], float] = {}

        def add_undirected(u: int, v: int, w: float) -> None:
            edge_weights[(u, v)] = edge_weights.get((u, v), 0.0) + w
            edge_weights[(v, u)] = edge_weights.get((v, u), 0.0) + w

        for norm, entity in self.entities.items():
            e_idx = entity_index[norm]
            for cid in entity.mentions:
                c_idx = chunk_index.get(cid)
                if c_idx is not None:
                    add_undirected(e_idx, c_idx, 1.0)

        for rel in self.relationships:
            src_node = entity_index.get(self._normalize_name(rel.source))
            tgt_node = entity_index.get(self._normalize_name(rel.target))
            if src_node is None or tgt_node is None or src_node == tgt_node:
                continue
            if allowed_set is not None:
                if not rel.chunk_ids:
                    if strict_provenance:
                        continue
                elif not any(cid in chunk_index for cid in rel.chunk_ids):
                    continue
            weight = max(float(rel.weight), 0.0)
            if weight <= 0.0:
                continue
            add_undirected(src_node, tgt_node, weight)
            for cid in rel.chunk_ids:
                c_idx = chunk_index.get(cid)
                if c_idx is not None:
                    add_undirected(src_node, c_idx, 0.5)
                    add_undirected(tgt_node, c_idx, 0.5)

        row_sums = np.zeros(num_nodes, dtype=np.float64)
        if edge_weights:
            sorted_edges = sorted(edge_weights.items())
            edge_count = len(sorted_edges)
            src_idx = np.fromiter(
                (u for (u, _), _ in sorted_edges), dtype=np.intp, count=edge_count
            )
            dst_idx = np.fromiter(
                (v for (_, v), _ in sorted_edges), dtype=np.intp, count=edge_count
            )
            raw_weights = np.fromiter(
                (w for _, w in sorted_edges), dtype=np.float64, count=edge_count
            )
            np.add.at(row_sums, src_idx, raw_weights)
            norm_weights = raw_weights / row_sums[src_idx]
        else:
            src_idx = np.empty(0, dtype=np.intp)
            dst_idx = np.empty(0, dtype=np.intp)
            norm_weights = np.empty(0, dtype=np.float64)

        dangling_mask = row_sums <= 0.0
        has_dangling = bool(np.any(dangling_mask))

        s = np.zeros(num_nodes, dtype=np.float64)
        for idx, weight in seed_weights.items():
            s[idx] = weight
        s_sum = float(s.sum())
        if s_sum <= 0.0:
            return []
        s /= s_sum

        damping = min(max(float(alpha), 1e-6), 1.0)
        r = s.copy()
        for _ in range(max(1, int(max_iter))):
            dangling_mass = float(r[dangling_mask].sum()) if has_dangling else 0.0
            propagated = np.zeros(num_nodes, dtype=np.float64)
            if len(src_idx):
                np.add.at(propagated, dst_idx, r[src_idx] * norm_weights)
            r_next = (
                (damping + (1.0 - damping) * dangling_mass) * s
                + (1.0 - damping) * propagated
            )
            if float(np.abs(r_next - r).sum()) < tol:
                r = r_next
                break
            r = r_next

        ranked_chunks = [
            (cid, float(r[chunk_index[cid]]))
            for cid in chunk_ids
            if r[chunk_index[cid]] > 0.0
        ]
        ranked_chunks.sort(key=lambda item: -item[1])
        return ranked_chunks[:top_k]

    def get_entity_context(self, entity_name: str) -> dict[str, Any]:
        """Get full context for an entity including neighbors and relationships."""
        norm_name = self._normalize_name(entity_name)

        if norm_name not in self.entities:
            return {}

        entity = self.entities[norm_name]

        context = {
            "entity": {
                "name": entity.name,
                "type": entity.type.value,
                "description": entity.description,
                "mentions": entity.mentions,
            },
            "relationships": [],
            "neighbors": [],
        }

        for rel in self.relationships:
            src_norm = self._normalize_name(rel.source)
            tgt_norm = self._normalize_name(rel.target)

            if src_norm == norm_name or tgt_norm == norm_name:
                context["relationships"].append({
                    "source": rel.source,
                    "relation": rel.relation,
                    "target": rel.target,
                    "description": rel.description,
                })

        if self._graph and norm_name in self._graph:
            for neighbor in self._graph.neighbors(norm_name):
                if neighbor in self.entities:
                    context["neighbors"].append({
                        "name": self.entities[neighbor].name,
                        "type": self.entities[neighbor].type.value,
                    })

        return context

    def to_dict(self) -> dict[str, Any]:
        """Serialize graph to dictionary."""
        return {
            "entities": {
                name: {
                    "name": e.name,
                    "type": e.type.value,
                    "description": e.description,
                    "mentions": e.mentions,
                }
                for name, e in self.entities.items()
            },
            "relationships": [
                {
                    "source": r.source,
                    "target": r.target,
                    "relation": r.relation,
                    "weight": r.weight,
                    "chunk_ids": r.chunk_ids,
                    "description": r.description,
                }
                for r in self.relationships
            ],
            "chunk_documents": self.chunk_documents,
            "communities": [
                {
                    "id": c.id,
                    "entities": c.entities,
                    "summary": c.summary,
                }
                for c in self.communities
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphRAG:
        """Deserialize graph from dictionary."""
        graph = cls()

        for name, e_data in data.get("entities", {}).items():
            entity = Entity(
                name=e_data["name"],
                type=EntityType(e_data["type"]),
                description=e_data.get("description", ""),
                mentions=e_data.get("mentions", []),
            )
            graph.entities[name] = entity

        graph.chunk_documents = data.get("chunk_documents", {})

        for r_data in data.get("relationships", []):
            relationship = Relationship(
                source=r_data["source"],
                target=r_data["target"],
                relation=r_data["relation"],
                weight=r_data.get("weight", 1.0),
                chunk_ids=r_data.get("chunk_ids", []),
                description=r_data.get("description", ""),
            )
            graph.relationships.append(relationship)

        for c_data in data.get("communities", []):
            community = Community(
                id=c_data["id"],
                entities=c_data["entities"],
                summary=c_data.get("summary", ""),
            )
            graph.communities.append(community)

        graph._build_networkx_graph()
        return graph


__all__ = [
    "EntityType",
    "Entity",
    "Relationship",
    "Community",
    "GraphRAG",
]

"""Background artifact builder for GraphRAG and RAPTOR.

Implements Workstream A2: Async GraphRAG and RAPTOR builds with status tracking.

Key capabilities:
- Decouples basic retrieval availability from deep artifact readiness
- Build graph/hierarchy in background tasks with persistence
- Status tracking: NotBuilt, Building, Ready, Failed
- Graceful degradation: queries work without artifacts
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import model_queue
from .paths import bind_to_data_dir, data_path, is_stale

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk
    from .graph_rag import GraphRAG
    from .hierarchy import DocumentTree
    from .providers import LLMProvider
    from .source_screening import SourceScreener


class _Superseded(Exception):
    """A reset happened after this build took its input; its result is discarded."""


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise


class ArtifactStatus(str, Enum):
    """Status of an artifact build."""
    NOT_BUILT = "not_built"
    BUILDING = "building"
    READY = "ready"
    FAILED = "failed"


@dataclass
class ArtifactState:
    """State of a single artifact type (graph or hierarchy)."""
    status: ArtifactStatus = ArtifactStatus.NOT_BUILT
    progress: float = 0.0  # Percentage 0-100
    started_at: float | None = None
    completed_at: float | None = None
    error: str | None = None
    corpus_version: str = ""
    item_count: int = 0  # entities/nodes count
    passages_done: int = 0
    passages_total: int = 0
    remaining_seconds: int | None = None

    reused: int = 0
    summaries_done: int = 0
    summaries_total: int = 0
    _summary_start: float | None = None

    def advance(self, stage, done, total, detail=None):
        if not total:
            return
        if stage == "extracting_graph":
            self.passages_done, self.passages_total = done, total
            if not done:
                self.reused = 0
                self.remaining_seconds = None
            if detail == "reused":
                self.reused += 1
            self.progress = 80 * done / total
            fresh = done - self.reused
            if self.started_at is not None and fresh >= 3:
                per_call = (time.time() - self.started_at) / fresh
                # Until clustering, reserve one summary per four passages.
                self.remaining_seconds = round(per_call * (total - done + (total + 3) // 4))
        elif stage == "summarizing_communities":
            self.summaries_done, self.summaries_total = done, total
            if self._summary_start is None:
                self._summary_start = time.time()
            fresh = self.passages_done - self.reused
            if done:
                per_call = (time.time() - self._summary_start) / done
            elif self.started_at is not None and fresh >= 3:
                per_call = (self._summary_start - self.started_at) / fresh
            else:
                per_call = 90
            self.remaining_seconds = round(per_call * (total - done))
            self.progress = min(99.9, 80 + 20 * done / total)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "progress": self.progress,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
            "corpus_version": self.corpus_version,
            "item_count": self.item_count,
            "passages_done": self.passages_done,
            "passages_total": self.passages_total,
            "remaining_seconds": self.remaining_seconds,
            "summaries_done": self.summaries_done,
            "summaries_total": self.summaries_total,
            "duration_seconds": (
                self.completed_at - self.started_at
                if self.started_at and self.completed_at
                else None
            ),
        }


@dataclass
class BuildProgress:
    """Progress of all artifact builds."""
    graph_rag: ArtifactState = field(default_factory=ArtifactState)
    raptor: ArtifactState = field(default_factory=ArtifactState)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_rag": self.graph_rag.to_dict(),
            "raptor": self.raptor.to_dict(),
        }

    def is_any_building(self) -> bool:
        """Check if any artifact is currently building."""
        return (
            self.graph_rag.status == ArtifactStatus.BUILDING or
            self.raptor.status == ArtifactStatus.BUILDING
        )

    def all_ready(self) -> bool:
        """Check if all artifacts are ready."""
        return (
            self.graph_rag.status == ArtifactStatus.READY and
            self.raptor.status == ArtifactStatus.READY
        )


class ArtifactBuilder:
    """Manages background building of GraphRAG and RAPTOR artifacts.

    Implements G4: Async artifacts with graceful fallback.

    Usage:
        builder = ArtifactBuilder()

        # Start background build (non-blocking)
        await builder.build_all_async(chunks, provider, corpus_version)

        # Check status
        if builder.is_graph_ready():
            graph = builder.get_graph()
    """

    def __init__(
        self,
        persist_path: Path | str | None = None,
        on_progress: Callable[[BuildProgress], None] | None = None,
    ) -> None:
        """Initialize artifact builder.

        Args:
            persist_path: Directory for saving built artifacts. Defaults to
                <data dir>/artifacts.
            on_progress: Optional callback for progress updates
        """
        self._persist_path = Path(persist_path) if persist_path is not None else data_path("artifacts")
        self._persist_path.mkdir(parents=True, exist_ok=True)
        self._progress = BuildProgress()
        self._on_progress = on_progress
        self._build_task: asyncio.Task | None = None

        # Cached built artifacts
        self.passages: dict = {}
        self._graph: GraphRAG | None = None
        self._trees: dict[str, DocumentTree] = {}
        # Screens chunks before graph extraction sends them to a model.
        self._source_screener: SourceScreener | None = None
        # reset() runs in a delete's worker thread while builds run on the
        # event loop. A build publishes only if the generation it took its
        # input under is still current, checked and published under the lock.
        self._lock = threading.Lock()
        self._generation = 0

    def set_source_screener(self, source_screener: SourceScreener | None) -> None:
        self._source_screener = source_screener
        store = getattr(source_screener, "_store", None)
        if hasattr(store, "register_graph_listener"):
            store.register_graph_listener(self)

    @property
    def generation(self) -> int:
        """Moves on every reset. Read it before taking a build's input."""
        return self._generation

    @property
    def progress(self) -> BuildProgress:
        """Get current build progress."""
        return self._progress

    def is_graph_ready(self) -> bool:
        """Check if GraphRAG artifact is ready for use."""
        return self._progress.graph_rag.status == ArtifactStatus.READY

    def is_raptor_ready(self) -> bool:
        """Check if RAPTOR hierarchy is ready for use."""
        return self._progress.raptor.status == ArtifactStatus.READY

    def is_graph_building(self) -> bool:
        """Check if GraphRAG is currently building."""
        return self._progress.graph_rag.status == ArtifactStatus.BUILDING

    def is_raptor_building(self) -> bool:
        """Check if RAPTOR is currently building."""
        return self._progress.raptor.status == ArtifactStatus.BUILDING

    def get_graph(self) -> GraphRAG | None:
        """Get built graph if ready."""
        if self.is_graph_ready():
            return self._graph
        return None

    def get_trees(self) -> dict[str, DocumentTree]:
        """Get built hierarchies if ready."""
        if self.is_raptor_ready():
            return self._trees
        return {}

    def set_status(self, artifact_type: str, status: ArtifactStatus, corpus_version: str = "") -> None:
        """Manually set artifact status (e.g. when loaded from external cache)."""
        if artifact_type == "graph_rag":
            self._progress.graph_rag.status = status
            self._progress.graph_rag.corpus_version = corpus_version
            if status == ArtifactStatus.READY:
                self._progress.graph_rag.completed_at = time.time()
                self._progress.graph_rag.progress = 100.0
        elif artifact_type == "raptor":
            self._progress.raptor.status = status
            self._progress.raptor.corpus_version = corpus_version
            if status == ArtifactStatus.READY:
                self._progress.raptor.completed_at = time.time()
                self._progress.raptor.progress = 100.0
        self._notify_progress()

    def set_items(self, artifact_type: str, count: int) -> None:
        """Set item count for an artifact."""
        if artifact_type == "graph_rag":
            self._progress.graph_rag.item_count = count
        elif artifact_type == "raptor":
            self._progress.raptor.item_count = count
        self._notify_progress()

    async def build_all_async(
        self,
        chunks: list[EvidenceChunk],
        provider: LLMProvider | None,
        corpus_version: str,
        force_rebuild: bool = False,
        generation: int | None = None,
        screening: tuple[int | None, str] | None = None,
        hierarchy_only: bool = False,
    ) -> None:
        """Trigger background builds for all artifacts.

        Args:
            chunks: Document chunks to build artifacts from
            provider: LLM provider for extraction
            corpus_version: Current corpus version for tracking
            force_rebuild: If True, rebuild even if already built
            generation: ``self.generation`` as read before ``chunks`` were
                taken. A reset since then discards the build.
            screening: the screening revision and policy as read before
                ``chunks`` were taken. If either moves, the graph build stops.
        """
        if generation is None:
            generation = self._generation
        if not force_rebuild and (self.is_graph_ready() and
            self._progress.graph_rag.corpus_version == corpus_version):
            return

        if self._build_task and not self._build_task.done():
            self._build_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._build_task

        self._build_task = asyncio.create_task(
            self._build_hierarchy_async(chunks, provider, corpus_version, generation) if hierarchy_only
            else self._run_builds(chunks, provider, corpus_version, generation, screening)
        )

    async def stop(self) -> None:
        """Cancel any active background artifact build cleanly."""
        task = self._build_task
        self._build_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _run_builds(
        self,
        chunks: list[EvidenceChunk],
        provider: LLMProvider | None,
        corpus_version: str,
        generation: int | None = None,
        screening: tuple[int | None, str] | None = None,
    ) -> None:
        """Run both builds in parallel."""
        await asyncio.gather(
            self._build_graph_async(chunks, provider, corpus_version, generation, screening),
            self._build_hierarchy_async(chunks, provider, corpus_version, generation),
            return_exceptions=True,  # Don't fail both if one fails
        )

    def _is_current(self, generation: int) -> bool:
        return generation == self._generation

    def stop_graph(self):
        """Invalidate queued calls without waiting for the running one."""
        with self._lock:
            self._generation += 1
            self.invalidate_graph(keep_passages=True)
            if self._progress.raptor.status == ArtifactStatus.BUILDING:
                self._progress.raptor = ArtifactState()
        self._notify_progress()

    def invalidate_graph(self, *, keep_passages=False):
        self._graph = None
        self._progress.graph_rag = ArtifactState()
        if not keep_passages:
            self.passages.clear()
            self.passages = {}

    async def _build_graph_async(
        self,
        chunks: list[EvidenceChunk],
        provider: LLMProvider | None,
        corpus_version: str,
        generation: int | None = None,
        screening: tuple[int | None, str] | None = None,
    ) -> None:
        """Build GraphRAG artifact in background."""
        if generation is None:
            generation = self._generation
        screener = self._source_screener
        if screening is None and screener is not None:
            screening = (screener.screening_revision(), screener.policy())
        with self._lock:
            if not self._is_current(generation):
                return
            state = ArtifactState(status=ArtifactStatus.BUILDING, started_at=time.time(), corpus_version=corpus_version)
            self._progress.graph_rag = state
        self._notify_progress()

        def on_graph_progress(stage, cur, total, msg=None):
            state.advance(stage, cur, total, msg)
            self._notify_progress()

        # Checked before every model call. The progress callback cannot stop
        # the build: it runs after a call, and the chunks still queued behind
        # the semaphore would make their calls anyway. A delete moves the
        # generation; a trust or policy change moves the screening.
        def should_continue() -> bool:
            if not self._is_current(generation) or self._progress.graph_rag is not state:
                return False
            return screener is None or screening is None or not screener.screening_moved(*screening)

        try:
            if provider is None:
                raise RuntimeError("No LLM provider configured for GraphRAG build")
            from .graph_rag import GraphRAG

            graph = GraphRAG()

            if self._source_screener is not None:
                # Withheld or unidentified documents never reach graph extraction.
                from .source_screening import outside_request_report

                with outside_request_report():
                    chunks = self._source_screener.screen_chunks(list(chunks))

            await graph.build_from_chunks(
                chunks, provider, on_progress=on_graph_progress, should_continue=should_continue,
                passages=self.passages,
            )
            if not should_continue():
                raise _Superseded

            graph.detect_communities()
            await graph.summarize_communities(
                provider, on_progress=on_graph_progress, should_continue=should_continue,
            )

            if not should_continue():
                raise _Superseded
            if graph.failures:
                raise RuntimeError(f"{graph.failures} graph requests failed twice.")
            graph_path = self._persist_path / f"graph_{corpus_version}.json"
            graph_data = None if model_queue.local(provider) else json.dumps(graph.to_dict(), indent=2)
            # Check, persist and publish in one step, so a reset either sees
            # the file and removes it or the build sees the reset and stops.
            with self._lock:
                if not should_continue():
                    raise _Superseded
                if graph_data is not None:
                    _atomic_write_text(graph_path, graph_data)
                self._graph = graph
                self._progress.graph_rag.status = ArtifactStatus.READY
                self._progress.graph_rag.completed_at = time.time()
                self._progress.graph_rag.progress = 100.0
                self._progress.graph_rag.item_count = len(graph.entities)

        except _Superseded:
            with self._lock:
                # Stopped by a screening change: no graph, and the status a
                # delete would leave, so the next request builds again.
                if not self._is_current(generation) or self._progress.graph_rag is not state:
                    return
                self._progress.graph_rag = ArtifactState()
            self._notify_progress()
            return
        except Exception as e:
            with self._lock:
                # A superseded build leaves the status the reset set.
                if not self._is_current(generation) or self._progress.graph_rag is not state:
                    return
                self._progress.graph_rag.status = ArtifactStatus.FAILED
                self._progress.graph_rag.error = str(e)
                self._progress.graph_rag.completed_at = time.time()

        self._notify_progress()

    async def _build_hierarchy_async(
        self,
        chunks: list[EvidenceChunk],
        provider: LLMProvider | None,
        corpus_version: str,
        generation: int | None = None,
    ) -> None:
        """Build RAPTOR hierarchy in background."""
        if generation is None:
            generation = self._generation
        with self._lock:
            if not self._is_current(generation):
                return
            self._progress.raptor.status = ArtifactStatus.BUILDING
            self._progress.raptor.started_at = time.time()
            self._progress.raptor.corpus_version = corpus_version
            self._progress.raptor.error = None
            self._progress.raptor.progress = 0.0
        self._notify_progress()

        try:
            from .hierarchy import HierarchyBuilder

            builder = HierarchyBuilder()

            doc_chunks: dict[str, list] = {}
            for chunk in chunks:
                doc_id = getattr(chunk, 'doc_id', 'default')
                if doc_id not in doc_chunks:
                    doc_chunks[doc_id] = []
                doc_chunks[doc_id].append(chunk)

            trees: dict[str, Any] = {}
            total_docs = len(doc_chunks)
            for completed, (doc_id, doc_chunk_list) in enumerate(
                doc_chunks.items(), start=1
            ):
                if not self._is_current(generation):
                    raise _Superseded
                text = "\n\n".join(
                    getattr(c, 'snippet', str(c)) for c in doc_chunk_list
                )
                tree = await asyncio.to_thread(
                    builder.build, text, doc_id, doc_id
                )
                trees[doc_id] = tree
                if total_docs:
                    with self._lock:
                        if not self._is_current(generation):
                            raise _Superseded
                        self._progress.raptor.progress = min(99.9, (completed / total_docs) * 100.0)
                    self._notify_progress()

            hierarchy_path = self._persist_path / f"hierarchy_{corpus_version}.json"
            # Serialize trees (simplified - actual impl may vary)
            tree_data = {
                doc_id: {"doc_id": doc_id, "node_count": len(getattr(tree, 'nodes', {}))}
                for doc_id, tree in trees.items()
            }
            # Check, persist and publish in one step, as for the graph.
            with self._lock:
                if not self._is_current(generation):
                    raise _Superseded
                _atomic_write_text(hierarchy_path, json.dumps(tree_data, indent=2))
                self._trees = trees
                self._progress.raptor.status = ArtifactStatus.READY
                self._progress.raptor.completed_at = time.time()
                self._progress.raptor.progress = 100.0
                self._progress.raptor.item_count = sum(
                    len(getattr(t, 'nodes', {})) for t in trees.values()
                )

        except _Superseded:
            return
        except Exception as e:
            with self._lock:
                if not self._is_current(generation):
                    return
                self._progress.raptor.status = ArtifactStatus.FAILED
                self._progress.raptor.error = str(e)
                self._progress.raptor.completed_at = time.time()

        self._notify_progress()

    def _notify_progress(self) -> None:
        """Notify progress callback if set."""
        if self._on_progress:
            with contextlib.suppress(Exception):
                self._on_progress(self._progress)

    def load_from_disk(self, corpus_version: str) -> bool:
        """Try to load artifacts from disk.

        Returns True if artifacts were loaded successfully.
        Only marks an artifact READY when its in-memory representation was
        actually deserialized.
        """
        graph_path = self._persist_path / f"graph_{corpus_version}.json"
        loaded_any = False

        if graph_path.exists():
            try:
                from .graph_rag import GraphRAG
                data = json.loads(graph_path.read_text(encoding="utf-8"))
                graph = GraphRAG.from_dict(data)
                with self._lock:
                    self._graph = graph
                    self._progress.graph_rag.status = ArtifactStatus.READY
                    self._progress.graph_rag.corpus_version = corpus_version
                    self._progress.graph_rag.progress = 100.0
                    self._progress.graph_rag.item_count = len(graph.entities)
                loaded_any = True
            except Exception:
                pass

        # Note: hierarchy_{corpus_version}.json only stores summary counts, not
        # full DocumentTree nodes. Never mark RAPTOR READY unless self._trees is
        # actually reconstructed.
        return loaded_any

    def reset(self) -> None:
        """Forget every built artifact, in memory and on disk.

        Called when documents are deleted, from a worker thread. A build that
        is running is not cancelled from here (its task belongs to the event
        loop); the generation moves, so it publishes nothing and stops before
        its next model call.
        """
        failed: OSError | None = None
        with self._lock:
            self._generation += 1
            self._progress = BuildProgress()
            self.invalidate_graph()
            self._trees = {}
            # Files from every corpus version: each was written from text that
            # may since have been deleted.
            for pattern in ("graph_*.json", "hierarchy_*.json"):
                for path in self._persist_path.glob(pattern):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError as exc:
                        failed = failed or exc
        self._notify_progress()
        if failed is not None:
            raise failed


_builder: ArtifactBuilder | None = None


def get_artifact_builder(persist_path: str | None = None) -> ArtifactBuilder:
    """Get or create the global artifact builder."""
    global _builder
    if _builder is None or (persist_path is None and is_stale(_builder)):
        _builder = ArtifactBuilder(persist_path)
        if persist_path is None:
            bind_to_data_dir(_builder)
    return _builder


__all__ = [
    "ArtifactStatus",
    "ArtifactState",
    "BuildProgress",
    "ArtifactBuilder",
    "get_artifact_builder",
]

"""Read what leaves for a model, including local models. Every value is made up."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from test_search_on_masked_text import ONE, Reader, _library, _open, keys  # noqa: F401

from app.agent.layer import Layer
from app.core import evidence_framing, hybrid_retrieval, ocr, ollama_context, pipeline_trials, semantic_evidence
from app.core.adaptive_gate import AdaptiveGate
from app.core.autotune.job import Job
from app.core.autotune.judge import model_decider
from app.core.autotune.setups import Bench, Setup
from app.core.autotune.writer import replies_about
from app.core.bq_retrieval import BQRetrievalService
from app.core.chunking import SemanticChunker
from app.core.citation_verifier import CitationVerifier
from app.core.experiments import compare_rankings
from app.core.flare import FLAREGenerator
from app.core.folder_watcher import FolderWatcher, FolderWatcherConfig
from app.core.golden_eval import GoldenSetEvaluator, GoldenTestCase
from app.core.graph_rag import Community, GraphRAG
from app.core.hierarchy import HierarchyBuilder
from app.core.hyde import HyDEGenerator
from app.core.ingest import _LANGEXTRACT_SYNTHETIC_BEGIN, _LANGEXTRACT_SYNTHETIC_END
from app.core.model_roles import Role, RoleHealthChecker
from app.core.retrieval_evaluator import RetrievalEvaluator
from app.core.self_rag import SelfRAGCritic
from app.core.smart_planner import SmartPlanner
from app.core.pdf_pages import PdfPage
from app.core.providers import OpenRouterProvider
from app.main import app
from app.services import get_container
from app.schemas.config import ProviderConfig
from app.schemas.experiments import PipelineExperiment

URL = "http://127.0.0.1:9"
QUESTION = "Who handles payroll questions?"
DATE = "1977-02-19"
OLD = "retired-fact-word"


class Models(Reader):
    def __init__(self, patch):
        self.calls = []
        self.stage = "index"
        self.hosts = set()

        async def send_async(transport, request):
            return self.send(request)

        patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send_async)
        patch.setattr(httpx.HTTPTransport, "handle_request", lambda transport, request: self.send(request))
        patch.setattr(hybrid_retrieval, "_get_sentence_transformer", lambda: None)
        patch.setattr(hybrid_retrieval, "_get_cross_encoder", lambda: None)
        patch.setattr(OpenRouterProvider, "OPENROUTER_BASE_URL", URL)
        patch.setattr(ocr, "_render_page", lambda *a, **kw: SimpleNamespace(
            save=lambda stream, format: stream.write(b"page"), close=lambda: None))
        patch.setattr(ollama_context, "_windows", {})
        patch.setattr(evidence_framing, "secrets", SimpleNamespace(token_hex=lambda size: "ab" * size))
        patch.setattr(pipeline_trials, "_cached_encoder", lambda model: self)
        for name in ("langextract", "langextract.data", "langextract.factory"):
            patch.setitem(sys.modules, name, SimpleNamespace(
                extract=self.extract, ExampleData=dict, Extraction=dict, ModelConfig=dict))

    def record(self, kind, value):
        self.calls.append((self.stage, kind, value if isinstance(value, bytes) else json.dumps(value).encode()))

    def send(self, request):
        self.hosts.add(request.url.host)
        assert request.url.host == "127.0.0.1"
        path = request.url.path
        self.record(path, request.content)
        data = json.loads(request.content or b"{}")
        answer = "The payroll office handles questions [1]."
        if "format" in data:
            answer = '{"supports":[]}'
        if "graph extractor" in str(data):
            answer = '{"entities":[],"relationships":[]}'
        return httpx.Response(200, json={
            "models": [{"name": "test"}], "message": {"content": answer}, "response": answer,
            "data": [{"index": i, "embedding": [1.0]} for i in range(len(data.get("input", [])))],
            "choices": [{"message": {"content": answer}}], "done": True,
        })

    def extract(self, **kwargs):
        self.record("extract", kwargs)
        return SimpleNamespace(extractions=[])

    def encode(self, texts, **kwargs):
        self.record("encode", texts)
        return super().encode(texts, **kwargs)

    def predict(self, pairs, **kwargs):
        self.record("predict", pairs)
        return super().predict(pairs, **kwargs)

    def colbert(self, text):
        self.record("colbert", text)
        return [1.0]

    def entailment(self, pairs):
        self.record("entailment", pairs)
        return ["neutral"] * len(pairs)


async def _exercise(container, models, folder):
    engine, exam, orchestrator = container.retrieval_engine, container.exam, container.orchestrator
    config = container.config_store.read()
    config.provider = ProviderConfig(name="ollama", base_url=URL, generator_model="test", gatherer_model="test")
    config.retrieval.langextract_enabled = True
    container.config_store.write(config)
    orchestrator.rebuild(config)
    provider = orchestrator._provider
    engine._embedder = engine._reranker = models
    engine.build()
    orchestrator.sync_derived_from_retriever()
    letter = engine.searched_documents.get("letter")
    remote = hybrid_retrieval.RemoteEmbeddingClient("test", "made-up", URL)
    try:
        remote.encode([letter.title, letter.text, letter.metadata["filename"]])
    finally:
        remote.close()

    models.stage = "ranking"
    SemanticChunker(models).chunk(letter.text)
    results = [SimpleNamespace(text=c.text, metadata=c.metadata, chunk_id=str(c.index))
               for key, c in engine.get_chunk_records() if key == "letter"]
    engine._rerank_binary(QUESTION, results)
    binary = BQRetrievalService(float32_engine=engine)
    binary._rerank_results(QUESTION, results, 3)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hybrid_retrieval, "_ensure_torch_loaded", lambda: (None, None))
        patch.setattr(engine, "_ensure_colbert_ready", lambda force: True)
        patch.setattr(engine, "_encode_colbert", models.colbert)
        patch.setattr(engine, "_colbert_similarity", lambda a, b: 1.0)
        engine._apply_colbert_rerank(QUESTION, [(i, 1.0) for i in range(len(results))], 3, enabled=True)

    models.stage = "exam"
    job = Job("build", 30)
    model = exam._model(config)
    source = exam.sources()["letter"]
    await replies_about(job, model, source, ("letter", 0, len(source.text)))
    hits = exam._passages([("letter", 0, 350)])
    await model_decider(model)(job, QUESTION, "", hits)
    searcher = Bench(container, config).searcher(Setup("small", "", {"chunk_size": 300}), job)
    await model_decider(model)(job, QUESTION, "", await exam._look_everywhere(searcher, QUESTION, None))

    models.stage = "answer"
    await orchestrator.answer(QUESTION + " " + ONE["email"])
    await orchestrator.answer("Where is the payroll list?", on_token=lambda token: None)
    models.stage = "evaluation"
    cases = [GoldenTestCase("Which office opens on weekdays? " + ONE["phone"], ["letter"])]
    await GoldenSetEvaluator(golden_store=SimpleNamespace(get_set=lambda name: cases)).run_batch(orchestrator, "made-up")
    models.stage = "agent"
    code, result = await Layer(container).answer("search", {"question": "Payroll " + ONE["ssn"], "profile": "best"},
                                                 None, lambda message: None)
    assert code in (0, 1), result
    models.stage = "trials"
    trial = PipelineExperiment(examples=[
        {"question": f"Payroll {i} {ONE['email']}", "document_id": "letter", "validation": i >= 2} for i in range(4)])
    await compare_rankings(trial, config, "test", container.gatherer, "owner", dense_enabled=True)
    await pipeline_trials.compare_pipelines(trial, container)

    models.stage = "planning"
    await AdaptiveGate().gate_llm(QUESTION, provider)
    await SmartPlanner(config, provider).analyze_query_llm(QUESTION)
    await HyDEGenerator().generate(QUESTION, provider)
    bundle = await container.gatherer.gather(QUESTION, top_k=5)
    assert any(c.doc_id == "letter" for c in bundle.chunks)
    models.stage = "second look"
    await RetrievalEvaluator().evaluate_llm(QUESTION, bundle.chunks, provider)
    await SelfRAGCritic()._critique_llm(QUESTION, "Payroll [1].", bundle.chunks, provider)
    await CitationVerifier().verify_and_repair("Payroll [99].", bundle.chunks, provider)
    await orchestrator._build_thinking_outline(query=QUESTION, context_text=letter.text, provider=provider, citations_count=1)
    await FLAREGenerator().generate_with_flare(QUESTION, letter.text, provider, engine)
    semantic_evidence.verify_claims([{"claim": "Payroll", "status": "supported", "cited_source_ids": [bundle.chunks[0].id]}],
                                    bundle.chunks, predictor=models.entailment)
    models.stage = "graph"
    graph = GraphRAG()
    await graph.extract_knowledge_from_chunk(letter.text, "letter-0", provider)
    graph.communities = [Community(0, ["office", "payroll"])]
    await graph.summarize_communities(provider)
    models.stage = "trees"
    chunks = [chunk for key, chunk in engine.get_chunk_records() if key == "letter"]
    await HierarchyBuilder().build_raptor(chunks, "letter", models, provider)
    models.stage = "connection"
    await RoleHealthChecker().run_all(provider, Role.GENERATOR, "test")

    app.dependency_overrides[get_container] = lambda: container
    reply = TestClient(app).post("/providers/openrouter/test", headers={"X-API-Key": "owner", "x_openrouter_key": "made-up"},
                                 json={"model": "test", "prompt": "Please repeat " + ONE["phone"]})
    assert reply.status_code == 200 and reply.json()["success"], reply.text
    models.stage = "scan"
    container.ingest._extract_pdf_pages = lambda *a, **kw: [PdfPage(1, failed=True)]
    container.ingest._extract_pdf_with_routing(b"made-up", {"ocr_policy": "vision_model"})
    models.stage = "facts"
    container.ingest.ingest_text("Office", f"Write to {ONE['email']}. The list is dated {DATE}.",
                                 {"note": "born " + DATE}, sync=True, langextract_prompt_override="Find " + ONE["ssn"])
    models.stage = "watcher"
    folder.mkdir()
    (folder / (ONE["email"] + ".txt")).write_text("New office phone " + ONE["phone"])
    watcher = FolderWatcher(container, FolderWatcherConfig(watch_dirs=(folder,), stability_seconds=0))
    await watcher.scan_once(force=True)


def _pieces(data):
    decoded = json.loads(data) if data else ""

    def strings(item):
        if isinstance(item, dict):
            for key, value in item.items():
                yield key
                yield from strings(value)
        elif isinstance(item, list):
            for value in item:
                yield from strings(value)
        elif isinstance(item, str):
            yield item

    text = "".join(strings(decoded))
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text)
    return re.sub(r"\\[nrt]|[\s^]", "", text).casefold()


@pytest.mark.asyncio
@pytest.mark.parametrize("masked", [True, False])
async def test_model_inputs(tmp_path, monkeypatch, masked):
    monkeypatch.chdir(tmp_path)
    models = Models(monkeypatch)
    docs = _library(ONE)
    docs[0].text += f"\nRecord date {DATE}.\n{_LANGEXTRACT_SYNTHETIC_BEGIN}\n{OLD}\n{_LANGEXTRACT_SYNTHETIC_END}\n"
    docs[0].metadata.update(note="born " + DATE, langextract_status="ok", langextract_claims_count="1")
    container = _open(tmp_path, docs, masked=masked, embedding_model="test", reranker_model="test", use_reranking=True)
    try:
        await _exercise(container, models, tmp_path / "incoming")
    finally:
        container.exam.close()
        container.close()

    assert models.hosts == {"127.0.0.1"}
    stages = {(stage, kind) for stage, kind, _ in models.calls}
    assert {("index", "/embeddings"), ("ranking", "colbert"), ("exam", "/api/chat"), ("answer", "/api/chat"), ("agent", "encode"),
            ("evaluation", "/api/chat"), ("trials", "/api/generate"), ("planning", "/api/chat"),
            ("second look", "entailment"), ("graph", "/api/chat"), ("trees", "/api/chat"),
            ("connection", "/api/chat"), ("facts", "extract"), ("watcher", "extract")} <= stages, stages
    assert sum(kind == "predict" and stage == "ranking" for stage, kind, _ in models.calls) == 2
    assert sum(kind == "/api/chat" and stage == "exam" for stage, kind, _ in models.calls) >= 3
    assert ("connection", "/chat/completions") in stages
    assert ("scan", "/api/chat") in stages or masked
    assert any(b'"stream":true' in data for _, _, data in models.calls)
    if masked:
        needles = [*ONE.values(), DATE, OLD, "whitfield", "555-0142", "45-6789", "11111111", "192.0.2.", "1984-03"]
        recorded = [(stage, kind, _pieces(data)) for stage, kind, data in models.calls]
        found = {(stage, kind, value) for stage, kind, text in recorded for value in needles if value.replace(" ", "") in text}
        assert not found, sorted(found)
        assert not any(stage == "scan" for stage, _ in stages)
    else:
        question = QUESTION + " " + ONE["email"]
        chats = [json.loads(body)["messages"] for stage, kind, body in models.calls
                 if stage == "answer" and kind == "/api/chat"]
        assert any(question in message["content"] for messages in chats for message in messages)
        embedded = next(json.loads(body)["input"] for _, kind, body in models.calls if kind == "/embeddings")
        assert embedded == [docs[0].title, docs[0].text, docs[0].metadata["filename"]]
        extraction = next(json.loads(body) for stage, kind, body in models.calls if stage == "facts" and kind == "extract")
        assert extraction["text_or_documents"] == f"Write to {ONE['email']}. The list is dated {DATE}."
        assert extraction["prompt_description"] == "Find " + ONE["ssn"]


def test_exam_questions_follow_the_view(tmp_path):
    container = _open(tmp_path, _library(ONE), masked=False)
    try:
        exam = container.exam
        line = _library(ONE)[0].text.splitlines()[2]
        mine = exam.add_question("Who handles payroll?", ONE["email"], "letter", line, True)
        for shows in (False, True):
            cfg = container.config_store.read()
            cfg.data_policy.show_original_pages = shows
            container.apply_config(cfg, persist=lambda cfg=cfg: container.config_store.write(cfg))
            assert container.retrieval_engine.wait_for_models(10)
            exam = container.exam.keep_in_step()
            if shows:
                assert exam.store.question(mine.id).answer == ONE["email"]
                continue
            assert not exam.questions(status=None)
            q = exam.add_question(QUESTION, ONE["email"], "letter", line, True)
            shown = container.retrieval_engine.searched_documents.get("letter")
            assert q.gold[0].quote == shown.text[slice(*q.gold[0].spans[0])]
            assert "█" in q.gold[0].quote and "@" not in q.answer
            assert exam.store.question(q.id).answer == ONE["email"]
            edited = exam.edit_question(q.id, text=f"Who calls {ONE['phone']}?")
            assert ONE["phone"] not in edited.text
        container.document_store.delete("letter")
        assert container.exam.forget_deleted() == 2
    finally:
        container.exam.close()
        container.close()


def test_facts_keep_the_places_in_the_document_view(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTORAG_PII_REDACT", "true")
    container = _open(tmp_path, [], masked=False, langextract_enabled=True)
    try:
        sent = []

        def extract(**kwargs):
            sent.append(kwargs["text"])
            return {"status": "ok", "synthetic_sections": ["## LangExtract Claims\nOffice opens."]}

        monkeypatch.setattr(container.ingest._langextract, "extract", extract)
        text = f"Payroll {DATE} opens in May."
        result = container.ingest.ingest_text("Born " + DATE, text, sync=True)
        stored = container.document_store.get(result.document_id)
        shown = container.retrieval_engine.searched_documents.get(stored.id)
        assert DATE not in sent[0] and sent == [shown.text[:len(text)]]
        assert text in stored.text and "Office opens." in shown.text
        assert sent[0].index("May") == text.index("May")
    finally:
        container.exam.close()
        container.close()


def _calls(root):
    """Review new calls even on branches our fake models never take."""
    calls = {}
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            method = name.rsplit(".", 1)[-1]
            if method == "encode":
                if not node.args or isinstance(node.args[0], ast.Constant) and node.args[0].value in {
                    "utf-8", "utf8", "ascii", "utf-16-le", "utf-16le", "utf-16-be", "latin-1"
                }:
                    continue
            elif method in {"get", "post", "stream", "request", "send"}:
                if not name.startswith(("client.", "httpx.", "self._client.")):
                    continue
            elif not (name in {"self.session.run", "model.ask", "converter.convert", "self._colbert_model"} or name.endswith("completions.create") or method in {
                "chat", "complete", "chat_stream", "complete_stream", "embed", "embed_query", "embed_documents",
                "predict", "rerank", "encode_query", "generate", "invoke", "extract", "predictor", "model",
                "create_completion", "create_chat_completion", "_graph_chat", "_post",
            }):
                continue
            module = path.relative_to(root).with_suffix("").as_posix()
            calls.setdefault(module, []).append(method)
    return {module: dict(Counter(names)) for module, names in calls.items()}


def test_every_model_call_is_accounted_for():
    assert _calls(Path(__file__).resolve().parents[2] / "app") == {
        "agent/shelves": {"encode": 1},
        "bekko": {"encode": 3},
        "core/adaptive_gate": {"chat": 1},
        "core/autotune/judge": {"ask": 1},
        "core/autotune/model": {"chat": 1},
        "core/autotune/writer": {"ask": 5},
        "core/bq_hybrid_retrieval": {"predict": 1},
        "core/bq_retrieval": {"encode_query": 1, "predict": 1},
        "core/chunking": {"encode": 1},
        "core/citation_verifier": {"chat": 1},
        "core/document_parser": {"convert": 1},
        "core/flare": {"chat": 2},
        "core/graph_rag": {"_graph_chat": 2, "chat": 2},
        "core/hierarchy": {"chat": 1, "encode": 1},
        "core/hybrid_retrieval": {"_colbert_model": 2, "encode": 4, "encode_query": 1, "post": 1, "predict": 1},
        "core/hyde": {"chat": 1, "generate": 3},
        "core/ingest": {"extract": 1},
        "core/langextract_enricher": {"extract": 1},
        "core/model_roles": {"chat": 3},
        "core/ocr": {"post": 2},
        "core/ollama_context": {"get": 4, "post": 2},
        "core/orchestrator": {"chat": 6, "chat_stream": 2, "generate": 1},
        "core/page_search": {"model": 1},
        "core/pipeline_trials": {"encode": 1, "encode_query": 1, "get": 1, "post": 1},
        "core/providers": {"_post": 8, "chat": 1, "get": 13, "post": 4, "stream": 2},
        "core/retrieval_evaluator": {"chat": 2},
        "core/self_rag": {"chat": 1},
        "core/semantic_evidence": {"model": 1, "predictor": 1},
        "core/smart_planner": {"chat": 2},
        "embedding_profiles": {"encode": 2, "encode_query": 1},
        "light_runtime": {"encode": 1, "run": 1},
        "model_store": {"stream": 1},
        "plugins/__init__": {"embed": 1},
        "routers/providers": {"chat": 1},
        "shelves/encode": {"encode": 1},
        "shelves/search": {"predict": 1},
    }


@pytest.mark.asyncio
async def test_previous_turns_follow_the_view(tmp_path, monkeypatch):
    models = Models(monkeypatch)
    container = _open(tmp_path, _library(ONE), masked=False)
    try:
        config = container.config_store.read()
        config.provider = ProviderConfig(name="ollama", base_url=URL, generator_model="test")
        config.data_policy.show_original_pages = False
        container.memory.forget_if_screening_moved(container.document_store.get_screening_revision())
        container.memory.add_turn("library", "user", "Earlier payroll question " + ONE["email"])
        container.apply_config(config, persist=lambda: container.config_store.write(config))
        assert container.retrieval_engine.wait_for_models(10)
        await container.orchestrator.answer(QUESTION, conversation_id="library",
            history=[{"role": "user", "content": "Call " + ONE["phone"]}])
        chat = [data for _, kind, data in models.calls if kind == "/api/chat"]
        assert chat and all(ONE["email"] not in _pieces(body) and ONE["phone"] not in _pieces(body) for body in chat)
    finally:
        container.exam.close()
        container.close()


def _switch(container, *, masked):
    config = container.config_store.read()
    config.data_policy.show_original_pages = not masked
    container.apply_config(config, persist=lambda: container.config_store.write(config))
    assert container.retrieval_engine.wait_for_models(15)


def test_new_rules_keep_the_exam_and_check_changed_quotes(tmp_path, monkeypatch):
    from app.core import document_view

    docs = _library(ONE)
    docs[0].text += "\nThe payroll clerk is Tamarind."
    container = _open(tmp_path, docs)
    try:
        q = container.exam.add_question("Which payroll clerk?", "Tamarind", "letter", "The payroll clerk is Tamarind.", True)
        good = container.exam.add_question("When does the office open?", "weekdays", "letter", "The office opens on weekdays.", True)
        original = document_view.mask_texts
        monkeypatch.setattr(document_view, "masking_rules", lambda: "new rules")
        monkeypatch.setattr(document_view, "mask_texts", lambda *args, **kwargs: [
            text.replace("Tamarind", "█" * 8) for text in original(*args, **kwargs)])
        _switch(container, masked=True)
        exam = container.exam.keep_in_step()
        assert [item.id for item in exam.questions()] == [good.id]
        waiting = exam.questions(status="needs_checking")
        assert [item.id for item in waiting] == [q.id]
        assert not waiting[0].gold[0].spans and "Tamarind" not in repr(waiting)
        assert exam.store.question(q.id).answer == "Tamarind"
        assert len(list(container.data_dir.glob("exam*.db"))) == 1
    finally:
        container.exam.close()
        container.close()


def test_exam_status_counts_questions_in_the_other_view(tmp_path):
    container = _open(tmp_path, _library(ONE), masked=False)
    try:
        app.dependency_overrides[get_container] = lambda: container
        client = TestClient(app)
        for masked in (True, False):
            container.exam.add_question("Tamarind payment?", "", None, "", False)
            _switch(container, masked=masked)
            reply = client.get("/exam", headers={"X-API-Key": "owner"})
            assert reply.status_code == 200 and "Tamarind" not in reply.text
            note = reply.json()["masking_note"]
            assert "1 exam question" in note and ("masking off" if masked else "masking on") in note
    finally:
        container.exam.close()
        container.close()


def test_only_facts_added_by_the_app_are_left_out(tmp_path, monkeypatch):
    own = f"Notes\n{_LANGEXTRACT_SYNTHETIC_BEGIN}\nMy own example\n{_LANGEXTRACT_SYNTHETIC_END}\n"
    container = _open(tmp_path, [], masked=False, langextract_enabled=True)
    try:
        plain = container.ingest.ingest_text("Original", own, sync=True, with_model=False)
        monkeypatch.setattr(container.ingest._langextract, "extract", lambda **kw: {
            "status": "ok", "claims_count": 1, "synthetic_sections": ["## LangExtract Claims\n- CLAIM: Extra fact"]})
        extra = container.ingest.ingest_text("With facts", "Start\n" + own, sync=True)
        _switch(container, masked=True)
        store = container.retrieval_engine.searched_documents
        assert store.get(plain.document_id).text == own
        text = store.get(extra.document_id).text
        assert text.startswith("Start\n" + own) and "Extra fact" not in text
        assert len(text) == len(container.document_store.get(extra.document_id).text)
    finally:
        container.exam.close()
        container.close()


@pytest.mark.parametrize(("feature", "pause"), [
    ("answer", "/api/chat"), ("ranking", "encode"), ("pipeline", "/api/show"),
    ("exam", "/api/chat"), ("folder", "/api/chat"), ("folder facts", "extract"),
    ("stream", "/api/chat"), ("estimate", "encode"),
])
def test_calls_after_a_change_of_view(tmp_path, monkeypatch, feature, pause):
    from app.schemas.config import OCRPolicy

    models = Models(monkeypatch)
    docs = _library(ONE)
    docs[1].text = "The city council completed the new library in 1986. The garden opened in April. " * 10
    docs[1].title = "Library " + ONE["email"]
    container = _open(tmp_path, docs, masked=False, embedding_model="test", reranker_model="test", use_reranking=True)
    engine = container.retrieval_engine
    stopped, release = threading.Event(), threading.Event()
    record = models.record

    def pause_once(kind, value):
        record(kind, value)
        if kind == pause and not stopped.is_set():
            stopped.set()
            assert release.wait(20)

    async def work():
        query = QUESTION + " " + ONE["email"]
        if feature == "estimate":
            return engine.rebuild_seconds()
        if feature in ("answer", "stream"):
            sink = (lambda token: None) if feature == "stream" else None
            return (await container.orchestrator.answer(query, on_token=sink))["answer"]
        if feature.startswith("folder"):
            folder = tmp_path / "incoming"
            folder.mkdir()
            if feature == "folder":
                (folder / (ONE["email"] + ".pdf")).write_bytes(b"%PDF-1.4\nmade-up")
            else:
                (folder / "office.txt").write_text("Send to " + ONE["email"])
            watcher = FolderWatcher(container, FolderWatcherConfig(watch_dirs=(folder,), stability_seconds=0))
            return await watcher.scan_once(force=True)
        if feature == "exam":
            job = container.exam.build(8)
            for _ in range(1200):
                if not job.running:
                    return job.message
                await asyncio.sleep(0.02)
            pytest.fail("exam did not finish")
        cases = PipelineExperiment(examples=[
            {"question": f"{query} {i}", "document_id": "letter", "validation": i >= 2} for i in range(4)])
        try:
            if feature == "ranking":
                return await compare_rankings(cases, config, "revision", container.gatherer, "owner", dense_enabled=True)
            return await pipeline_trials.compare_pipelines(cases, container)
        except (ValueError, RuntimeError) as exc:
            return str(exc)

    try:
        config = container.config_store.read()
        config.provider = ProviderConfig(name="ollama", base_url=URL, generator_model="test", gatherer_model="test")
        config.retrieval.langextract_enabled = feature == "folder facts"
        config.ingest.ocr.policy = OCRPolicy.VISION_MODEL
        config.data_policy.pii_redaction_required = False
        container.config_store.write(config)
        container.orchestrator.rebuild(config)
        engine._embedder = engine._reranker = models
        engine.build()
        container.orchestrator.sync_derived_from_retriever()
        monkeypatch.setattr(container.ingest._parser_router._docling, "available", lambda: False)
        monkeypatch.setattr(container.ingest, "_extract_pdf_pages", lambda *a, **kw: [
            PdfPage(1, failed=True), PdfPage(2, failed=True)])
        models.stage = feature
        models.record = pause_once
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(asyncio.run, work())
            try:
                if not stopped.wait(8):
                    pytest.fail(f"{feature} never reached {pause}: {result.result(timeout=2)}")
                after = config.model_copy(deep=True)
                after.data_policy.pii_redaction_required = True
                after.data_policy.show_original_pages = False
                saved = []

                def persist():
                    container.config_store.write(after)
                    saved.append(len(models.calls))

                container.apply_config(after, persist=persist)
                if feature in ("answer", "stream"):
                    assert engine.wait_for_models(15)
                later, = saved
            finally:
                release.set()
            message = result.result(timeout=15)
        assert engine.wait_for_models(15)
        sent = models.calls[later:]
        assert not [(kind, _pieces(data)[:80]) for _, kind, data in sent
                    if any(value.replace(" ", "") in _pieces(data) for value in ONE.values()) or b'"images"' in data]
        if feature == "estimate":
            assert message is None
        elif feature.startswith("folder"):  # The file goes in without what the model would have added.
            stored = [d.text.strip() for d in container.document_store.list() if d.metadata.get("watch_source")]
            assert stored == [("Send to " + ONE["email"]) if feature == "folder facts" else "The payroll office handles questions [1]."], message
        else:
            assert "masking" in str(message).lower(), str(message)[:200]
    finally:
        release.set()
        container.exam.close()
        container.close()

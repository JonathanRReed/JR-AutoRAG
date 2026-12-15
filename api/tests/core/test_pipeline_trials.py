from types import SimpleNamespace

import numpy as np
import pytest

from app.core.documents import DocumentStore
from app.core.pipeline_trials import PipelineTrialError, TrialIndex, compare_pipelines
from app.schemas.config import AppConfig
from app.schemas.experiments import PipelineExperiment


def make_trial(tmp_path):
    store = DocumentStore(tmp_path / "fixture.db")
    cfg = AppConfig()
    cfg.retrieval.embedding_model = ""
    cfg.provider = None
    container = SimpleNamespace(
        config_store=SimpleNamespace(read=lambda: cfg),
        document_store=store,
        orchestrator=SimpleNamespace(redact_for_policy=lambda text: text),
    )
    docs = [
        store.add(title=name, text=text)
        for name, text in [
            ("A", "Orion renews annually. Orion gives 45 days notice."),
            ("B", "Lunar renews weekly. Lunar gives 14 days notice."),
        ]
    ]
    examples = [
        dict(
            question=q,
            document_id=docs[i % 2].id,
            validation=i >= 2,
            expected_answer_points=["Orion" if i % 2 == 0 else "Lunar"],
        )
        for i, q in enumerate(
            ["Orion annual", "Lunar weekly", "Orion notice", "Lunar notice"]
        )
    ]
    return container, PipelineExperiment(examples=examples)


@pytest.mark.asyncio
async def test_isolated_pipeline_preserves_live_settings_and_withholds_validation(
    tmp_path,
):
    service, payload = make_trial(tmp_path)
    revision = service.document_store.get_revision()
    cfg = service.config_store.read().model_copy(deep=True)
    result = await compare_pipelines(payload, service)
    assert result.mode == "isolated_cpu_extractive"
    assert (
        result.candidates[0].validation_mrr
        == result.candidates[0].validation_answer_score
        == 1
    )
    assert len(result.candidates) == 3 and result.recommendation is None
    assert all(c.validation_mrr is None for c in result.candidates[1:])
    assert (
        cfg == service.config_store.read()
        and revision == service.document_store.get_revision()
    )


@pytest.mark.asyncio
async def test_reject_unavailable_reference(tmp_path):
    service, payload = make_trial(tmp_path)
    payload.examples[0].document_id = "absent"
    with pytest.raises(PipelineTrialError):
        await compare_pipelines(payload, service)


def test_absent_lexical_hits_do_not_reward_insert_order():
    class Encoder:
        def encode(self, items, **kwargs):
            return (
                np.asarray([[1.0, 0.0], [0.0, 1.0]])
                if len(items) == 2
                else np.asarray([[0.0, 1.0]])
            )

    index = TrialIndex.build(
        [("first", "Orion"), ("second", "Lunar")], 100, 10, Encoder()
    )
    hits = index.retrieve(
        "moon", {"dense_weight": 0.25, "reranking": "none", "context_depth": 1}
    )
    assert hits[0][0] == "second"

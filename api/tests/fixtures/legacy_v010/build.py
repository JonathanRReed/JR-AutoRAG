"""Rebuild documents.json by running the real version 0.1.0 ingest path.

documents.json holds the rows a 0.1.0 install stored for the documents under
corpus/. It is built by the 0.1.0 code itself, not a copy of it, so the tests
see the same ``[FILTERED]`` markers, chunk headers and overlap as an upgraded
install. To rebuild it, from the repository root::

    git worktree add /tmp/autorag-v010 v0.1.0
    (cd /tmp/autorag-v010/api && uv sync --locked)
    uv run --project /tmp/autorag-v010/api --no-sync \
        python api/tests/fixtures/legacy_v010/build.py /tmp/autorag-v010/api
    git worktree remove /tmp/autorag-v010

What runs: ``IngestPipeline.ingest_text`` from the 0.1.0 checkout, with that
version's ``ConfigStore`` defaults (chunk size 400, LangExtract off),
``sync=True`` and no client metadata, as ``POST /documents/text`` did. The
rows are read back from that version's ``DocumentStore``. Indexing is
replaced by a no-op: it does not change the stored text.

Ids and dates are random or today's, so a rebuild changes them.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def main(v010_api: Path) -> None:
    sys.path.insert(0, str(v010_api))
    from app.core.config_store import ConfigStore
    from app.core.documents import DocumentStore
    from app.core.ingest import IngestPipeline

    assert "app.core.prompt_guard" in sys.modules
    assert Path(sys.modules["app.core.ingest"].__file__).resolve().is_relative_to(v010_api.resolve())

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)
        store = DocumentStore(data / "documents.db")
        config = ConfigStore(data / "config.json")
        pipeline = IngestPipeline(
            store,
            SimpleNamespace(index_documents=lambda docs: None),
            config_getter=config.read,
            data_dir=data,
        )
        for path in sorted((HERE / "corpus").glob("*/*.md")):
            kind = path.parent.name
            title = f"{kind}/{path.stem}"
            result = pipeline.ingest_text(title=title, text=path.read_text(), sync=True)
            doc = store.get(result.document_id)
            rows.append({
                "kind": kind,
                "source": f"corpus/{kind}/{path.name}",
                "id": doc.id,
                "title": doc.title,
                "text": doc.text,
                "metadata": doc.metadata,
            })
    out = HERE / "documents.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

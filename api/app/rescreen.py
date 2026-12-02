"""List documents stored by version 0.1.0 and whether screening holds them.

Run from ``api/``::

    uv run python -m app.rescreen [--data-dir DIR]

The data directory defaults to ``JR_DATA_DIR``, else ``./data``. One line per
legacy document, tab separated: id, title, ``held`` or ``clear``, the number
of ``[FILTERED]`` markers, why it is held, and the text around markers that
could not be explained. The command opens ``documents.db`` read-only and
changes nothing. To release a held document, mark it verified
(``PUT /documents/{id}/trust``) or delete it and ingest the original again.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .core.audit import AuditAction, AuditEntry
from .core.legacy_filter import LegacyFilterCheck, check_legacy_document
from .core.paths import configured_data_dir

logger = logging.getLogger(__name__)


def legacy_inventory(rows: Iterable[tuple[str, str, str, Mapping[str, Any]]]) -> list[tuple[str, str, LegacyFilterCheck]]:
    """(id, title, check) for every legacy document among (id, title, text, metadata) rows."""
    found = []
    for doc_id, title, text, metadata in rows:
        check = check_legacy_document(text, metadata)
        if check.legacy:
            found.append((doc_id, title, check))
    return found


def report_legacy_documents(store: Any, audit_log: Any) -> list[str]:
    """At startup: log how many legacy documents there are and how many are held.

    Writes one ``system`` audit entry naming the held ones, only when there
    are any. Held means the legacy rule holds it; one an operator verified is
    still counted here, though it is not withheld. Returns the held ids.
    """
    inventory = legacy_inventory((doc.id, doc.title, doc.text, doc.metadata) for doc in store.list())
    held = [doc_id for doc_id, _, check in inventory if check.held]
    logger.info(
        "Documents stored by 0.1.0 with filtered phrases: %d, held by screening: %d%s",
        len(inventory),
        len(held),
        " (list them with: python -m app.rescreen)" if held else "",
    )
    if held:
        audit_log.log(AuditEntry(
            timestamp=datetime.now(UTC),
            action=AuditAction.SYSTEM,
            details={"event": "legacy_filtered_documents_held", "legacy_documents": len(inventory), "held": held},
        ))
    return held


def _read_rows(db_path: Path) -> list[tuple[str, str, str, dict[str, Any]]]:
    # Read-only, and creates nothing. A read-only open of a WAL database still
    # creates its -wal and -shm files, so when there is no -wal file (no
    # writer, clean shutdown) the file is opened as immutable instead. With a
    # running service the files exist already and a plain read-only open sees
    # its latest commits.
    wal = db_path.with_name(db_path.name + "-wal")
    mode = "mode=ro" if wal.exists() else "mode=ro&immutable=1"
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?{mode}", uri=True)
    try:
        rows = conn.execute("SELECT id, title, text, metadata_json FROM documents ORDER BY title").fetchall()
    finally:
        conn.close()
    result = []
    for doc_id, title, text, metadata_json in rows:
        try:
            metadata = json.loads(metadata_json) if metadata_json else {}
        except ValueError:
            metadata = {}
        result.append((doc_id, title, text, metadata if isinstance(metadata, dict) else {}))
    return result


def _one_line(value: str) -> str:
    return " ".join(str(value).split())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.rescreen", description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=None, help="data directory (default: JR_DATA_DIR or ./data)")
    args = parser.parse_args(argv)
    data_dir = args.data_dir or configured_data_dir()
    db_path = data_dir / "documents.db"
    if not db_path.is_file():
        print(f"No document store at {db_path}", file=sys.stderr)
        return 1

    rows = _read_rows(db_path)
    inventory = legacy_inventory(rows)
    for doc_id, title, check in inventory:
        print("\t".join([
            doc_id,
            _one_line(title),
            "held" if check.held else "clear",
            f"{check.marker_count} marker{'' if check.marker_count == 1 else 's'}",
            "; ".join(check.reasons),
            " | ".join(check.excerpts),
        ]))
    held = sum(1 for _, _, check in inventory if check.held)
    print(f"{len(rows)} documents, {len(inventory)} legacy documents, {held} held")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

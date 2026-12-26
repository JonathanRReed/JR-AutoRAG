"""An upload is answered first and indexed afterwards. A test that then reads the index has to wait for that."""
from __future__ import annotations

import time
from typing import Any


def wait_until_ready(container: Any, *document_ids: str, seconds: float = 30) -> None:
    """Wait until these documents are indexed and read by the search model."""
    until = time.monotonic() + seconds
    for document_id in document_ids:
        while (status := container.document_store.get(document_id).metadata["processing_status"]) != "ready":
            assert status != "error" and time.monotonic() < until, f"{document_id} is still {status}"
            time.sleep(0.005)

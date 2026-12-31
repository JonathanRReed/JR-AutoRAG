"""Serialize settings changes from the first read through persistence."""

from collections.abc import Callable
from contextlib import contextmanager, nullcontext

from fastapi import HTTPException

from ..services import ServiceContainer


@contextmanager
def settings_write(container: ServiceContainer, other_texts: Callable[[], bool] | None = None):
    """``other_texts`` says whether search reads masked instead of stored texts after the change, or the other way round.

    Such a change isn't refused because of work on the old index. The work ends.
    """
    engine = getattr(container, "retrieval_engine", None)
    slot = getattr(engine, "settings_slot", None)
    with (slot(other_texts) if other_texts else slot()) if slot else nullcontext(True) as ready:
        if not ready:
            raise HTTPException(409, "Search is updating. Your settings weren't saved. Try again when the update finishes.")
        yield

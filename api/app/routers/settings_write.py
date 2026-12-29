"""Serialize settings changes from the first read through persistence."""

from contextlib import contextmanager, nullcontext

from fastapi import HTTPException

from ..services import ServiceContainer


@contextmanager
def settings_write(container: ServiceContainer):
    engine = getattr(container, "retrieval_engine", None)
    slot = getattr(engine, "settings_slot", None)
    with slot() if slot else nullcontext(True) as ready:
        if not ready:
            raise HTTPException(409, "Search is updating. Your settings weren't saved. Try again when the update finishes.")
        yield

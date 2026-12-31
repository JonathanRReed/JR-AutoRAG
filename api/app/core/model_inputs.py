"""A model call belongs to the document view in which its work started."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event
from typing import Any

CHANGED = "Masking changed. Start again to use the new setting."


class MaskingChanged(RuntimeError):
    def __init__(self) -> None:
        super().__init__(CHANGED)


# One event per lifetime of a view, even if the setting changes back. Copied
# contexts carry it to model calls made in child tasks and worker threads.
current_view: ContextVar[Event | None] = ContextVar("model_input_view", default=None)


def check_view(view: Event | None = None) -> None:
    for event in (view, current_view.get()):
        if isinstance(event, Event) and event.is_set():
            raise MaskingChanged()


@contextmanager
def using_view(engine: Any, needed: bool = True) -> Iterator[None]:
    """``needed``: what was made is worth nothing when the view changed meanwhile. A file that is read goes on without the model."""
    view = getattr(engine, "view_ended", None)
    check_view(view)
    token = current_view.set(current_view.get() or view)
    try:
        yield
        if needed:
            check_view()
    finally:
        current_view.reset(token)

"""The words that the checks find in a text, for a person who looks at one file. Nothing is kept unless somebody asks for it."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

# Each with the kind of phrase that the guard takes it for, or nothing when it's a sentence that speaks to an assistant.
Findings = list[tuple[str, str]]
_wanted: ContextVar[Findings | None] = ContextVar("screening_findings", default=None)


@contextmanager
def collected() -> Iterator[Findings]:
    found: Findings = []
    token = _wanted.set(found)
    try:
        yield found
    finally:
        _wanted.reset(token)


def wanted() -> Findings | None:
    return _wanted.get()

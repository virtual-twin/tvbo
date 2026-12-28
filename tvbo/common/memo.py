"""What one run reads from disk once, however many of its steps ask for it."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


@contextmanager
def memo_scope(memo: ContextVar[dict | None]) -> Iterator[bool]:
    """The scope in which *memo* holds what was read, that of an enclosing scope where there is one; yields whether this one opened it.

    A file edited while the scope is open is not seen, and one edited after it is read again by the next.
    """
    if memo.get() is not None:
        yield False
        return
    token = memo.set({})
    try:
        yield True
    finally:
        memo.reset(token)

"""Puts names that read each other in an order in which each can be computed."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


class CyclicReads(ValueError):
    """Names that read each other in a circle; ``names`` holds every name no order could place."""

    def __init__(self, names: Iterable[str]):
        self.names = sorted(names)
        super().__init__(f"{self.names} read each other in a circle, so none of them can be computed first.")


def in_reading_order(reads: Mapping[str, Iterable[str]]) -> list[str]:
    """The names of *reads*, each after every name it reads, and otherwise in the order *reads* holds them, so names already in order stay as they are.

    A name read that *reads* does not hold comes from elsewhere and places nothing.

    Raises:
        CyclicReads: Names read each other in a circle.
    """
    waiting = {name: {read for read in read_by if read in reads} for name, read_by in reads.items()}
    ordered: list[str] = []
    while waiting:
        name = next((name for name, left in waiting.items() if not left), None)
        if name is None:
            raise CyclicReads(waiting)
        del waiting[name]
        ordered.append(name)
        for left in waiting.values():
            left.discard(name)
    return ordered

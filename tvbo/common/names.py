"""Reads the names a run, a kit or a figure is asked for by: a comma-separated text, several of them, or both."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping


def listed_names(given: str | int | Iterable[str | int] | None) -> list[str]:
    """The names in *given*, each once and in the order given: ``"a,b"``, ``["a", "b"]`` and ``["a,b"]`` are the same two, and ``None`` is none."""
    texts = given if isinstance(given, Iterable) and not isinstance(given, str) else [given] if given is not None else ()
    return list(dict.fromkeys(name for text in texts for part in str(text).split(",") if (name := part.strip())))


def known_names(
    given: str | int | Iterable[str | int] | None,
    known: Iterable[str] | Mapping[str, object],
    what: str,
    error: Callable[[str], Exception] = LookupError,
) -> list[str]:
    """:func:`listed_names` of *given*, every one of them among *known*; none for ``None`` and for an empty list.

    *known* maps each spelling to what it names where one thing answers to several, and the refusal lists what they name. *what* is the kind the refusal calls them, such as ``experiment``.

    Raises:
        error: A name is not among *known*, or *given* is a text that holds no name.
    """
    names = listed_names(given)
    if not names:
        if given is None or not isinstance(given, str) and not list(given):
            return []
        raise error(f"No {what} is named.")
    missing = [name for name in names if name not in known]
    if missing:
        named = known.values() if isinstance(known, Mapping) else known
        there = ", ".join(dict.fromkeys(map(str, named))) or "none"
        raise error(f"There is no {what} named {', '.join(map(repr, missing))}. Known: {there}.")
    return names

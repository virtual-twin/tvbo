"""A figure record's values as plain Python ones."""

from __future__ import annotations

from enum import Enum
from pathlib import Path


def enum_value(value):
    """The plain string behind a schema enum member, or *value* unchanged when it is already one (or None).

    A value the template embeds by ``repr()`` must be collapsed here first — ``repr()`` of an enum member is its whole constructor call, which lands in the emitted script as a ``NameError``.
    """
    if value is None:
        return None
    return str(value.value) if isinstance(value, Enum) else str(value)


def resolve_path(p, base_dir):
    """Resolve a spec-relative file reference against *base_dir* (the study dir) — public API.

    A file a figure points at (an ``image`` panel's path, a study .mplstyle) is written relative to the spec that declares it, so the spec stays portable; the emitted plot.py runs from an arbitrary cwd and needs an absolute one. An absolute path is passed through untouched. Returns *p* unchanged when it is empty.

    A ``custom`` panel resolving its own study-relative input (``ctx["opts"]`` naming a tvbo Network yaml, say) should call this with ``ctx["base_dir"]`` so it follows the same rule as the rest of the spec rather than re-implementing the join.
    """
    if not p:
        return p
    p = str(p)
    return p if Path(p).is_absolute() else str((Path(base_dir) / p).resolve())


def as_plain(value):
    """*value* as plain Python: an enum member as its text, a record as the mapping of its public attributes.

    The emitted script embeds opts by ``repr``, so anything that is not already a builtin becomes a NameError at render time rather than a value. One conversion at the boundary, so no consumer has to unwrap the datamodel's representation itself.
    """
    if isinstance(value, (str, bytes)) or value is None:
        return value
    if isinstance(value, Enum):
        return enum_value(value)
    if isinstance(value, dict):
        return {k: as_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_plain(v) for v in value]
    if hasattr(value, "__dict__") and not isinstance(value, (int, float, bool)):
        return {k: as_plain(v) for k, v in vars(value).items() if not k.startswith("_")}
    return value


def arg_dict(coll) -> dict:
    """Resolve an Argument collection (dict or list-of-Argument) into ``{name: value}``."""
    if not coll:
        return {}
    items = coll.items() if isinstance(coll, dict) else [(a.name, a) for a in coll]
    return {key: as_plain(getattr(arg, "value", arg)) for key, arg in items}


def plain_items(coll):
    """Yield ``(key, value)`` from a keyed dict or a list of keyed objects."""
    if coll is None:
        return []
    if isinstance(coll, dict):
        return list(coll.items())
    return [(getattr(v, "panel_key", None) or getattr(v, "name", i), v) for i, v in enumerate(coll)]

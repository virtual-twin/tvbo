"""What a declared analysis states of itself: its name, its arguments and every reference it reads."""

from __future__ import annotations

from typing import Any

from tvbo.specify.records import as_list, keyed_items, slot_of
from tvbo.specify.sources.selection import with_label_references


def analysis_name(analysis) -> str:
    """The analysis's declared name — its container key and its identity in a ``used:``."""
    name = slot_of(analysis, "name")
    if not name:
        raise ValueError(
            "A study `analyses:` entry needs a `name:` — it keys the analysis's result "
            "container and is how a figure or another analysis references it."
        )
    return str(name)


def arg_items(arguments, kind: str = "arguments") -> list[tuple[str, Any]]:
    """``(name, Argument)`` pairs of an argument collection in either spelling (:func:`tvbo.specify.records.keyed_items`), each name a plain ``str`` so it can key a call and a YAML record alike."""
    return [(str(key), arg) for key, arg in keyed_items(arguments, kind)]


def argument_refs(arg) -> list:
    """Every DataRef one argument reads: its ``used``, or the ``used`` of each entry of its ``stack``."""
    used = slot_of(arg, "used")
    return ([used] if used is not None else []) + [
        slot_of(item, "used") for item in as_list(slot_of(slot_of(arg, "stack"), "entries"))
    ]


def analysis_refs(analysis, targets=None) -> list:
    """Every DataRef the analysis reads, its arguments' (:func:`argument_refs`) in argument order, each reading a target quantity among *targets*, the study's ``targets:``, followed by the reference that quantity's published side reads (:func:`tvbo.specify.sources.quantities.quantity_readings`), then those labelling its table's axes (``TableIndex.labels``), each followed by those a ``sel`` of it reads its labels from (:func:`tvbo.specify.sources.selection.with_label_references`): what its dependencies, its cohorts, the networks it reads and its provenance are taken from."""
    from tvbo.specify.sources.quantities import quantity_readings

    labels = [ref for _, _, by in table_indexes(slot_of(analysis, "table")) if (ref := slot_of(by, "labels")) is not None]
    refs = [ref for _, arg in arg_items(slot_of(analysis, "arguments")) for ref in argument_refs(arg)]
    return with_label_references(quantity_readings(refs, targets) + labels)


def table_indexes(table):
    """``(variable, dim, entry)`` for each ``index`` entry of each variable of *table*, in declaration order."""
    for _, var in keyed_items(slot_of(table, "variables"), "variables"):
        for dim, by in arg_items(slot_of(var, "index"), "index"):
            yield var, str(dim), by


def is_persisted(analysis) -> bool:
    """Whether the analysis keeps its container under the study (``persist``, true unless declared false)."""
    return bool(slot_of(analysis, "persist", True))


def study_analyses(study) -> list:
    """A study's declared analyses as a list, whatever spelling the loader produced."""
    return as_list(slot_of(study, "analyses"))

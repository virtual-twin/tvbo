"""A table of a publisher's file as the arrays a study reads."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from tvbo.run.analysis.arguments import reference_context
from tvbo.run.analysis.digests import table_digest, table_path
from tvbo.specify.elaboration.analyses import analysis_name, table_indexes
from tvbo.specify.records import keyed_items, slot_of
from tvbo.specify.sources import dataref as _dref
from tvbo.specify.sources.arguments import _resolved

TABLE_VARIABLE_SLOTS = ("name", "sheet", "range", "column", "dims", "dtype", "unit", "description", "locus")
"""The slots of a ``TableVariable`` the importer reads beside its ``index``."""


TABLE_INDEX_SLOTS = ("column", "sheet", "range", "positional", "unit")
"""The slots of a ``TableIndex`` the importer reads."""


def convert_table(analysis, source_dir=None, sha256: str | None = None, refs: dict | None = None):
    """The arrays an analysis's ``table`` declares, read from its file by the importer its ``format`` names, or its suffix names (:mod:`tvbo.generate.formats`); *sha256* is the file's checksum when the caller has taken it already. A dim whose ``index`` gives ``labels`` takes the labels the reference carries (:func:`_index_labels`), read against *refs*, the context its arguments are read against (:func:`reference_context`), that of *source_dir* alone where none is given.

    Refused, naming the analysis: a file whose checksum differs from a ``digest`` the table declares.
    """
    from tvbo.generate import formats as export

    name, table = analysis_name(analysis), slot_of(analysis, "table")
    for algorithm, declared in keyed_items(slot_of(table, "digest"), "digest"):
        expected = str(getattr(declared, "value", declared))
        found = sha256 if sha256 and algorithm == "SHA-256" else table_digest(table, source_dir, algorithm)
        if found.lower() != expected.lower():
            raise ValueError(
                f"analysis {name!r}: {table_path(table, source_dir)} has {algorithm} {found}, and its table declares {expected}: the file is not the one the declaration was written for."
            )
    path = table_path(table, source_dir)
    key = slot_of(table, "format")
    fmt = export.resolve(key) if key else export.resolve_by_extension(path.suffix)
    if fmt.importer is None:
        raise ValueError(f"analysis {name!r}: format {fmt.key!r} has no importer to read {path.name}.")
    refs = reference_context(source_dir=source_dir) if refs is None else refs
    read: dict[str, Any] = {}
    index: dict[int, dict] = defaultdict(dict)
    for var, dim, by in table_indexes(table):
        index[id(var)][dim] = {
            **{slot: slot_of(by, slot) for slot in TABLE_INDEX_SLOTS},
            "labels": _index_labels(slot_of(by, "labels"), dim, f"analysis {name!r}, `index` of {dim!r}", refs, read),
        }
    variables = [
        {**{slot: slot_of(var, slot) for slot in TABLE_VARIABLE_SLOTS}, "index": index[id(var)]}
        for _, var in keyed_items(slot_of(table, "variables"), "variables")
    ]
    return export.load(fmt.key, path, variables=variables)


def _index_labels(ref, dim: str, where: str, refs: dict, read: dict):
    """The labels the reference *ref* carries for *dim*: the array's coordinate along *dim*, or along ``<dim>_i`` and ``<dim>_j`` where it has no *dim* and they agree, as a network layer's do, each axis found as a ``sel`` finds it (:func:`tvbo.specify.sources.dataref.resolve_dim`); ``None`` without a reference. The array is read for its labels alone (``labels``), so no mark a gather keeps of the values of its cells applies, against *refs* once per reference and kept in *read*, keyed by the reference's dump, for the other dims it labels. Refused, naming the array's axes: a reference with none of these axes, and one whose axis carries no coordinate or whose two axes are labelled differently, since the sheet would otherwise be labelled by position."""
    import numpy as np

    if ref is None:
        return None
    key = ref.model_dump_json()
    if key not in read:
        read[key] = _resolved(ref, where, labels=True, **refs)
    array = read[key]
    found = [_dref.resolve_dim(array, axis) for axis in (dim, f"{dim}_i", f"{dim}_j")]
    axes = found[:1] if found[0] in array.dims else [axis for axis in found[1:] if axis in array.dims]
    if not axes:
        raise ValueError(
            f"{where}: the reference carries no axis {dim!r} and has {array.ndim} axes {list(array.dims)}, so it gives no labels for {dim!r}; name an array that carries {dim!r}, or {dim}_i and {dim}_j."
        )
    bare = [axis for axis in axes if axis not in array.coords]
    if bare:
        raise ValueError(
            f"{where}: the reference's axis {bare[0]!r} carries no labels, so the sheet would be labelled by position; name an array whose {bare[0]!r} carries a coordinate."
        )
    labels = [array[axis].values for axis in axes]
    if any(not np.array_equal(labels[0], other) for other in labels[1:]):
        raise ValueError(
            f"{where}: the reference labels {axes[0]!r} and {axes[1]!r} differently, so it gives no one list of labels for {dim!r}."
        )
    return labels[0]

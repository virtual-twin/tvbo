"""The axes of a gathered array and what names its cells."""

from __future__ import annotations

from collections.abc import Mapping


def is_numeric(value) -> bool:
    """Whether *value*, or every entry of it, is a number."""
    vals = value if isinstance(value, (list, tuple)) else [value]
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)


def resolve_dim(da, dim: str) -> str:
    """The axis *dim* names on *da*, seeing through the container's per-variable prefix.

    A saved ``ExperimentResult`` renames an axis to ``<variable>__<axis>`` whenever two of its variables carry same-named axes at different sizes (a Dataset cannot hold both). That prefix is a storage detail: a spec says ``sel: {node: PFC}`` about the quantity, and must keep saying it whether or not a sibling observation happened to force the rename.

    Searches dims AND non-dimension coordinates, because :func:`select_labeled` selects on either: a branch-point array is dimmed by ``branch_point`` with ``K`` a 1-D coordinate along it, and the container prefixes that coordinate by the same collision rule it applies to axes. Resolves only when exactly one name carries the suffix; two would make the reference ambiguous, and guessing between them is how a selection silently reads the wrong axis. The stored spelling ``<variable>__<axis>`` names the same axis on an array :func:`declared_axes` handed back under its declared names. Returns *dim* unchanged when it is already an axis or coordinate, or when nothing matches, so the caller's own error still reports the real dims.
    """
    dims = [str(d) for d in getattr(da, "dims", ())]
    coords = [str(c) for c in getattr(da, "coords", {})]
    if dim in dims or dim in coords:
        return dim
    declared = dim.removeprefix(f"{getattr(da, 'name', None)}__")
    if declared in dims or declared in coords:
        return declared
    suffix = f"__{dim}"
    hits = list(dict.fromkeys(d for d in dims + coords if d.endswith(suffix)))
    if len(hits) == 1:
        return str(hits[0])
    if hits:
        raise KeyError(
            f"selection key {dim!r} matches more than one axis of the sourced array "
            f"({sorted(str(h) for h in hits)}); name the one you mean."
        )
    return dim


def index_bare_axes(da, sel: Mapping[str, object] | None):
    """*da* with a ``0 .. n-1`` coordinate on every axis *sel* selects that carries none.

    A container written without labels on an axis (a sweep's ``point``, a node axis of a network that named no regions) still has to be selectable by name, and an unlabelled axis's only labels are its positions, which is what xarray itself numbers it by. An axis that has a coordinate keeps it, so a labelled selection is never read positionally.
    """
    import numpy as np

    bare = {
        d: np.arange(da.sizes[d])
        for d in (resolve_dim(da, str(k)) for k in (sel or {}))
        if d in da.dims and d not in da.coords
    }
    return da.assign_coords(bare) if bare else da


WHOLE_RUN_AXIS = "each_cell"
"""Attribute, set to ``run``, of each axis of a container gathered from the cells of an exploration whose every cell is a whole run (:func:`tvbo.run.results.shards.reassemble_experiment_results`), whose cells a selection matches by exact value."""


HOLDS = "cell_holds__"
"""Prefix of the coordinate a container whose cells were padded onto one grid, a gather of whole-run cells or an analysis sweep (:func:`tvbo.run.results.padding.recorded_extents`), keeps for an axis its cells hold at different extents: ``cell_holds__<axis>``, over the gathered axes and that axis, true where the cell holds the label."""


CELL_DTYPE = "cell_dtype"
"""Attribute naming the integer or boolean type the cells stored a variable in, which the NaN padding of a container whose cells were padded onto one grid widened to float."""


CELLS_WITHOUT = "cells_without"
"""Attribute of a variable some cells of a container padded onto one grid never wrote: the labels of each of those cells on the axes they were joined along, as a JSON list of ``{coordinate: label}``."""


CELL_MACHINE = "cell_machine__"
"""Prefix of the coordinates that name, over the axes some cells were joined along, the machine each cell's timing record names where the cells name more than one class (:func:`machines_apart`), as a gather of pinned cells (:func:`tvbo.run.results.shards.reassemble_experiment_results`) and a read of a per-subject cohort (:func:`resolve_dataref`) keep them: ``cell_machine__<field>`` for each field of the machine (:func:`tvbo.run.timing.machine`), empty where a cell names none. Each variable of that record carries :data:`MACHINE_PER_CELL` in place of a machine of its own; :func:`trim_to_cell` reads them."""


MACHINE_PER_CELL = "machine_per_cell"
"""Attribute, set to 1, of each variable of a timing record whose cells name their machines in the ``cell_machine__`` coordinates (:data:`CELL_MACHINE`), which also lie along the variables of those cells that are no timing record."""


def cell_label(point: Mapping[str, object]) -> str:
    """The cell *point* as a message names it."""
    return ", ".join(f"{axis} = {value}" for axis, value in point.items())


def span(labels) -> str:
    """How many *labels* there are, and the first and the last, as a message names them."""
    return f"{len(labels)} labels ({labels[0]} to {labels[-1]})" if len(labels) else "no label"


def cell_labels(grid, where: Mapping[str, int]) -> dict:
    """The labels of the cell at *where* (``{axis: index}``) on *grid*: each axis's own label, or the labels its one-dimensional coordinates give that entry where the axis has none, as a zip of an analysis's axes lays them on ``point``."""
    labels = {}
    for dim, i in where.items():
        coords = [dim] if dim in grid.indexes else [str(n) for n, c in grid.coords.items() if c.dims == (dim,)]
        labels.update({name: grid[name][i].item() for name in coords})
    return labels

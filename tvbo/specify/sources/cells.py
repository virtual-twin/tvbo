"""The cells of a gathered sweep: their padding, their order and the values never written."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from tvbo.specify.sources.labelled import (
    CELL_DTYPE,
    CELL_MACHINE,
    CELLS_WITHOUT,
    HOLDS,
    MACHINE_PER_CELL,
    cell_label,
    index_bare_axes,
    resolve_dim,
    span,
)
from tvbo.specify.sources.machines import on_one_machine


def carries_padding(da) -> bool:
    """Whether *da* still carries the marks of cells padded onto one grid or timed on different machine classes (:func:`trim_to_cell`)."""
    return CELLS_WITHOUT in da.attrs or MACHINE_PER_CELL in da.attrs or any(str(name).startswith(HOLDS) for name in da.coords)


def trim_to_cell(da, cells: Collection[str] = (), skipped: Collection[str] = (), values: bool = True):
    """*da*, read from a container whose cells were padded onto one grid (:func:`tvbo.run.results.padding.recorded_extents`), with the padding taken off, or a refusal where the read would reach that padding.

    Along an axis the cells hold at different labels, an array of one cell (every gathered axis selected) keeps only the labels its cell holds, so it reads back label by label what the cell wrote, and a variable the padding widened to float is returned in its stored integer or boolean type once it holds no NaN. An array across several cells passes only where every cell holds every label it reads; one that reaches labels some cells do not hold is refused, naming each cell's extent and the extent all of them share, since the padding there would pass for data and shrink every statistic over the cells without saying so. So is a read of a variable some of the cells it reads never wrote. A timing record whose cells name their machines (:data:`CELL_MACHINE`) is read as the record of the one machine class the cells it reads were timed on, and refused across two (:func:`on_one_machine`); those coordinates are dropped from every other variable. The ``cell_holds__`` and ``cell_machine__`` coordinates and the ``cell_dtype``, ``cells_without`` and ``machine_per_cell`` attributes are dropped, so none reaches what is derived from the array; an array from any other container comes back unchanged.

    *cells* names axes along which the reader takes the cells one at a time and trims each itself, as an analysis mapped over them does (:func:`tvbo.specify.sources.arguments.argument_value`): a mark over cells the array still holds along those axes alone is neither applied nor refused here, nor are the machines a timing record names where any axis they lie along is one of those, since that reader reads the machines of each cell it takes along the rest, and every mark is kept for that reader. *skipped* names axes along which the reader takes the cells one at a time and skips their padding itself, as a function that declares them in ``skips_padding_along`` does: a mark over cells the array holds along those axes alone is taken off with the labels the gather gave an axis no cell labels, the padding left as NaN where a cell did not write, and one over those and *cells* is deferred as a mark over *cells* is. The machines a timing record names along *skipped* alone are read here, as along an axis the reader does not take cell by cell, since that function reads the record of every cell along them at once.

    A read of no *values*, as a ``coordinate`` read alone is (:func:`reads_values`), takes no timing, so the machines its cells name are neither applied nor refused, and the ``cell_machine__`` coordinates are kept for it to read which machine each cell was timed on.

    Raises:
        ValueError: The read reaches padding: labels some of its cells do not hold, or a variable some of its cells never wrote, naming besides each axis of *skipped* the array carries as neither an axis nor a coordinate, such as a misspelt one; or it reads a timing record across cells timed on different machine classes.
    """
    from itertools import product

    import numpy as np

    reached, either = never_written(da), [*cells, *skipped]
    refused = [point for point, axes in reached if not deferred(axes, either)]
    if refused:
        raise _padding_refused(
            da,
            skipped,
            f"{da.name!r} was never written by the cell at {'; '.join(map(cell_label, refused))}, so the read would return padding for it. Read the cells that wrote it with `sel`.",
        )
    kept = any(not deferred(axes, skipped) for _, axes in reached)
    for name in [name for name in da.coords if str(name).startswith(HOLDS)]:
        mask, dim = da.coords[name], str(name)[len(HOLDS) :]
        gathered = [d for d in mask.dims if d != dim]
        if deferred(gathered, skipped):
            da = da.drop_vars([name, dim] if mask.attrs.get("positional") and dim in da.dims else name)
            continue
        if deferred(gathered, either):
            kept = True
            continue
        if not gathered and dim in da.dims:
            da = da.isel({dim: mask.values.astype(bool)})
            if mask.attrs.get("positional"):
                da = da.drop_vars(dim)
        elif not bool(mask.all()):
            points = [dict(zip(gathered, p, strict=True)) for p in product(*(mask[d].values.tolist() for d in gathered))]
            if dim not in mask.dims:
                short = [p for p in points if not bool(mask.sel(p))]
                raise _padding_refused(
                    da,
                    skipped,
                    f"the read takes {dim!r} at {mask[dim].item()}, which the cell at {'; '.join(map(cell_label, short))} does not hold, so it would return padding there. Select a label every cell holds, or read one cell with `sel` on {', '.join(gathered)}.",
                )
            labels = mask[dim].values
            extents = "; ".join(f"{cell_label(p)}: {span(labels[mask.sel(p).values])}" for p in points)
            shared = labels[mask.values.all(axis=tuple(mask.dims.index(d) for d in gathered))]
            raise _padding_refused(
                da,
                skipped,
                f"the cells read hold {dim!r} at different extents ({extents}), and every cell holds {span(shared)}, so a read across them would return padding beyond that. Select within the shared extent (`sel` on {dim}), or read one cell with `sel` on {', '.join(gathered)}.",
            )
        da = da.drop_vars(name)
    machines = [name for name in da.coords if str(name).startswith(CELL_MACHINE)] if values else []
    if machines and MACHINE_PER_CELL not in da.attrs:
        da = da.drop_vars(machines)
    elif machines and set(da.coords[machines[0]].dims) & set(cells):
        kept = True
    elif machines:
        da = on_one_machine(da, machines)
    if kept:
        return da
    dtype = da.attrs.get(CELL_DTYPE)
    if dtype is None and CELLS_WITHOUT not in da.attrs:
        return da
    da = da.copy(deep=False)
    da.attrs.pop(CELLS_WITHOUT, None)
    da.attrs.pop(CELL_DTYPE, None)
    return da if dtype is None or np.isnan(da.values).any() else da.astype(dtype)


def uncarried(axes: Collection[str], *values) -> tuple[list[str], list[str]]:
    """The entries of *axes* that none of *values* carries as an axis or a coordinate, and, sorted, the axes and coordinates they carry, the marks a gather keeps of its cells (:data:`HOLDS`, :data:`CELL_MACHINE`) aside; a value that is no array carries none."""
    carried = {
        str(name)
        for value in values
        for name in (*getattr(value, "dims", ()), *getattr(value, "coords", ()))
        if not str(name).startswith((HOLDS, CELL_MACHINE))
    }
    return [axis for axis in axes if axis not in carried], sorted(carried)


def _padding_refused(da, skipped: Collection[str], reason: str) -> ValueError:
    """The refusal of a read of *da* that would return padding for *reason* (:func:`trim_to_cell`), naming besides each axis of *skipped*, along which its reader skips padding itself, that *da* carries as neither an axis nor a coordinate, such as a misspelt one (:func:`uncarried`)."""
    unknown, carried = uncarried(skipped, da)
    named = (
        f" Of the axes its reader skips the padding along (`skips_padding_along`), {', '.join(map(repr, unknown))} {'is' if len(unknown) == 1 else 'are'} neither an axis nor a coordinate of {da.name!r}, which carries {carried}."
        if unknown
        else ""
    )
    return ValueError(f"cross-experiment sourcing: {reason}{named}")


def never_written(da) -> list[tuple[dict, set]]:
    """``(point, axes)`` for each cell *da* reaches that never wrote it: its labels on the axes its cells were joined along (:data:`CELLS_WITHOUT`), and the axes *da* still holds it along, none where *da* holds that cell alone (:func:`deferred`).

    The labels of one cell are matched together: those of coordinates along one axis at one entry of it, as a zip sweep labels each entry of ``point`` with a value of each of its axes, and an axis without labels at its positions, its labels as a selection reads them (:func:`index_bare_axes`). Each coordinate is read once for every recorded cell.
    """
    import json

    import numpy as np

    points = json.loads(da.attrs.get(CELLS_WITHOUT, "[]"))
    names = {name for point in points for name in point}
    labelled = index_bare_axes(da, dict.fromkeys(names))
    coords = {name: (labelled[name].dims, np.asarray(labelled[name].values)) for name in names if name in labelled.coords}
    reached = []
    for point in points:
        if any(name not in coords for name in point):
            continue
        along: dict[tuple, np.ndarray] = {}
        for name, label in point.items():
            dims, values = coords[name]
            along[dims] = along.get(dims, True) & (values == label)
        if all(np.any(hit) for hit in along.values()):
            reached.append((point, {d for dims in along for d in dims}))
    return reached


def deferred(axes, cells: Collection[str]) -> bool:
    """Whether a mark over cells along *axes* is left to a reader that takes the cells along *cells* one at a time, as an analysis mapped over them does (:func:`trim_to_cell`)."""
    return bool(axes) and set(axes) <= set(cells)


def refuse_padding(da, sel: Mapping[str, object] | None = None) -> None:
    """Raise where *da*, whole as a transform receives it, reaches the padding of a container whose cells were padded onto one grid or sets timing records of different machine classes side by side (:func:`trim_to_cell`): the check a reader runs before a layer's transform reads the array, since what the transform derives no longer carries the marks of what it read, and the selection *sel* made after it does not narrow what it read.

    The refusal names the reference's own ``transform``, which reads what *sel* selected, where every entry of *sel* names an axis or coordinate of *da*; an entry that names one the transform makes cannot be read before it, so the refusal then names an analysis that reads the cells *sel* would select and computes the transform, from whose output the layer picks that entry.
    """
    if not carries_padding(da):
        return
    try:
        trim_to_cell(da)
    except ValueError as e:
        made = ", ".join(repr(key) for key in sel or {} if resolve_dim(da, key) not in {*da.dims, *da.coords})
        route = (
            f"the reference's own `transform` would read after that `sel`, and its `sel` on {made} picks from what the transform makes, so compute the transform in an analysis whose argument reads the cells with `sel`, and draw that analysis's output with the `sel` on {made}."
            if made
            else "declare it as the reference's own `transform`, which reads what that `sel` selected."
        )
        raise ValueError(f"{e} A layer's `transform` reads the array whole, before the reference's `sel`; {route}") from e

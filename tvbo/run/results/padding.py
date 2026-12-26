"""Cells of different lengths joined on one grid, and the marks of what each of them held."""

import dataclasses
import json

import numpy as np
import xarray as xr


@dataclasses.dataclass(frozen=True)
class CellExtents:
    """What each of several cells holds, read off them before they are padded onto one grid (:func:`cell_extents`), for the grid to record (:func:`recorded_extents`), with what a cell that is itself a grid of padded cells records of its own cells."""

    labels: dict
    """``{axis: [labels]}``, for each axis the cells do not all hold alike, the labels of each cell along it, its positions where no cell labels it, none where it lacks the axis."""
    positional: frozenset
    """The axes among those that no cell labels."""
    written: list
    """The names of the variables each cell holds."""
    dtypes: dict
    """``{variable: dtype}``, the one type every cell holding the variable stored it in, the one its ``cell_dtype`` names where its own padding widened it."""
    holds: list
    """Each cell's own ``cell_holds__<axis>`` records, ``{axis: mask}``."""
    without: list
    """Each cell's own ``cells_without`` records, ``{variable: [cell labels]}``."""


def cell_extents(cells: list) -> tuple[list, CellExtents]:
    """*cells*, datasets about to be padded onto one grid, with the records of their own padding taken off, so that the join neither pads nor drops them, and what each holds (:class:`CellExtents`), those records included."""
    from tvbo.specify.sources.labelled import CELL_DTYPE, CELLS_WITHOUT, HOLDS

    holds = [
        {str(n)[len(HOLDS) :]: cell.coords[n].reset_coords(drop=True) for n in cell.coords if str(n).startswith(HOLDS)}
        for cell in cells
    ]
    without = [
        {str(n): json.loads(v.attrs[CELLS_WITHOUT]) for n, v in cell.data_vars.items() if CELLS_WITHOUT in v.attrs}
        for cell in cells
    ]
    stored: dict[str, set] = {}
    for cell in cells:
        for name, variable in cell.data_vars.items():
            stored.setdefault(str(name), set()).add(np.dtype(variable.attrs.get(CELL_DTYPE, variable.dtype)))
    cells = [cell.drop_vars([f"{HOLDS}{axis}" for axis in own]).copy() for cell, own in zip(cells, holds, strict=True)]
    for cell in cells:
        for variable in cell.data_vars.values():
            variable.attrs.pop(CELL_DTYPE, None)
            variable.attrs.pop(CELLS_WITHOUT, None)
    labels = {}
    for dim in sorted({str(d) for cell in cells for d in cell.dims}):
        each = [np.asarray(cell.indexes[dim]) if dim in cell.indexes else np.arange(cell.sizes.get(dim, 0)) for cell in cells]
        if any(len(e) != len(each[0]) or not np.array_equal(e, each[0]) for e in each):
            labels[dim] = each
    return cells, CellExtents(
        labels=labels,
        positional=frozenset(dim for dim in labels if not any(dim in cell.indexes for cell in cells)),
        written=[frozenset(map(str, cell.data_vars)) for cell in cells],
        dtypes={name: dtypes.pop() for name, dtypes in stored.items() if len(dtypes) == 1},
        holds=holds,
        without=without,
    )


def recorded_extents(grid, extents: CellExtents, at: list[dict]):
    """*grid*, the cells *extents* was read from (:func:`cell_extents`) padded and joined into one, each at its position *at* (``{axis: index}``) on the axes they were joined along, with what each cell holds recorded where the join padded it or the cell recorded its own padding.

    For each axis some cell holds only part of, the coordinate ``cell_holds__<axis>`` (:data:`tvbo.specify.sources.labelled.HOLDS`) over the joined axes and that axis is true where the cell holds the label, its ``positional`` attribute 1 where the join labelled the axis by its positions; a cell that records what its own cells hold carries that record over the axes it lies on into the grid's, which then lies over the joined axes and those too. An integer or boolean variable the padding widened to float records its stored type as ``cell_dtype`` (:data:`tvbo.specify.sources.labelled.CELL_DTYPE`); a variable some cells never wrote names them by their labels on the joined axes in ``cells_without`` (:data:`tvbo.specify.sources.labelled.CELLS_WITHOUT`), and a cell's own cells that never wrote it by those labels and their own. :func:`tvbo.specify.sources.cells.trim_to_cell` reads them.
    """
    from tvbo.specify.sources.labelled import CELL_DTYPE, CELLS_WITHOUT, HOLDS, cell_labels

    joined = list(at[0])
    for dim in sorted({*extents.labels, *(d for own in extents.holds for d in own)}):
        held = grid[dim].values if dim in grid.coords else np.arange(grid.sizes[dim])
        inner = list(dict.fromkeys(d for own in extents.holds if dim in own for d in own[dim].dims if d != dim))
        mask = np.zeros((*(grid.sizes[d] for d in (*joined, *inner)), held.size), dtype=bool)
        for i, (where, own) in enumerate(zip(at, extents.holds, strict=True)):
            row = np.isin(held, extents.labels[dim][i]) if dim in extents.labels else True
            if dim in own:
                nested = _on_grid(own[dim], grid) & xr.DataArray(np.broadcast_to(row, held.shape), dims=dim)
                row = (
                    nested.expand_dims({d: grid.sizes[d] for d in inner if d not in nested.dims}).transpose(*inner, dim).values
                )
            mask[tuple(where[d] for d in joined)] = row
        if not mask.all():
            attrs = {"positional": int(dim in extents.positional and dim in grid.coords)}
            grid = grid.assign_coords({f"{HOLDS}{dim}": xr.DataArray(mask, dims=(*joined, *inner, dim), attrs=attrs)})
    cells = sorted(zip(at, extents.written, extents.without, strict=True), key=lambda cell: [cell[0][d] for d in joined])
    for name in grid.data_vars:
        dtype = extents.dtypes.get(str(name))
        if dtype is not None and dtype.kind in "iub" and dtype != grid[name].dtype:
            grid[name].attrs[CELL_DTYPE] = str(dtype)
        without = [
            cell_labels(grid, where) | point
            for where, written, own in cells
            for point in ([{}] if name not in written else own.get(str(name), []))
        ]
        if without:
            grid[name].attrs[CELLS_WITHOUT] = json.dumps(without)
    return grid


def _on_grid(mask, grid):
    """*mask*, a cell's own record of what its cells hold, on the axes of *grid* the cell was joined into: by label along an axis both label, by position along any other, false where the join padded the cell."""
    for d in mask.dims:
        if d in mask.indexes and d in grid.indexes:
            mask = mask.reindex({d: grid.indexes[d]}, fill_value=False)
        else:
            mask = mask.pad({d: (0, grid.sizes[d] - mask.sizes[d])}, constant_values=False)
    return mask

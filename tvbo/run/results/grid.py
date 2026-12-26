"""The cells of a sweep as a labelled grid."""

import numpy as np
import xarray as xr

from tvbo.run.results.labels import _axis_labels, _node_array_dims
from tvbo.specify.elaboration.outputs import placeholder_dims


def _axis_size(ax) -> int | None:
    """An axis's declared cell count, however the producer shaped it.

    Handles both axis shapes the module accepts (dict or attribute) and falls back to ``len(explored_values)`` for an axis carrying values but no ``n``. Returns ``None`` when neither is available, which callers must distinguish from a real size: an unknown size makes grid completeness undecidable rather than zero.
    """
    n = ax.get("n") if isinstance(ax, dict) else getattr(ax, "n", None)
    if n is not None:
        return int(n)
    vals = ax.get("explored_values") if isinstance(ax, dict) else getattr(ax, "explored_values", None)
    return None if vals is None else int(np.asarray(vals).size)


def _is_partial_shard(expl) -> bool:
    """Whether *expl* holds one HPC array task's slice rather than a whole sweep.

    Prefers the producer's own answer: the generated script has ``kwargs['shard']`` in hand and records it as ``is_shard``. Nothing downstream can re-derive that as reliably, so a declared value always wins.

    The count-based fallback exists for results built before that slot, and asks whether the cells present are fewer than the Cartesian product of the axes. It is genuinely partial — it cannot see a *branch* shard, whose axis ``n`` is taken from the already-sliced index so the slice looks complete — which is exactly why the declared value is preferred rather than merely consulted.

    What it must never do is read ``cell_coords`` as the marker: that field is present on EVERY keyed sweep, sharded or not (see :func:`label_cells`), and reading it that way silently cost every local sweep its provenance sidecar.

    Undecidable cases count as *not* a shard. One redundant sidecar beside a shard is recoverable; dropping the sidecar of a full run breaks the self-describing contract ``save`` advertises, and does so without a word.
    """
    declared = getattr(expl, "is_shard", None)
    if declared is not None:
        return bool(declared)
    cell_coords = getattr(expl, "cell_coords", None)
    if not cell_coords:
        return False
    sizes = [_axis_size(ax) for ax in (getattr(expl, "axes", None) or [])]
    if not sizes or any(s is None or s <= 0 for s in sizes):
        return False
    counts = [int(np.asarray(v).shape[0]) for v in cell_coords.values() if np.asarray(v).ndim]
    return bool(counts) and max(counts) < int(np.prod(sizes))


def _axis_points_are_arrays(a) -> bool:
    """Whether an axis's POINTS are arrays rather than scalars.

    Keyed on an element, not on the container's dtype: a string axis is object-dtype too, and treating its points as arrays would try to read floats out of "heun". Asks about the point's EXTENT rather than its type, which is why :func:`tvbo.specify.elaboration.values.is_array_valued` does not answer this one: a 0-d array is a container but not an axis of matrices.
    """
    if a.ndim > 1:
        return True
    return a.dtype == object and a.size > 0 and np.asarray(a.flat[0]).ndim > 0


def _nearest_index(cell, grid):
    """Index of the grid point nearest each cell value, in O(cells x log points) time and O(cells) memory; a dense cells-by-points distance matrix is 21 GB for a 2.6-million-cell sweep over a 1000-seed axis."""
    if len(grid) == 1:
        return np.zeros(len(cell), dtype=int)
    order = np.argsort(grid, kind="stable")
    ordered = grid[order]
    right = np.clip(np.searchsorted(ordered, cell), 1, len(ordered) - 1)
    left = right - 1
    take_left = np.abs(cell - ordered[left]) <= np.abs(ordered[right] - cell)
    return order[np.where(take_left, left, right)]


def _axis_positions(cell_vals, grid_vals, axis, name):
    """Index of each cell along one grid axis, matched by value.

    A numeric axis matches by nearest value, because a swept float that has round-tripped through a file need not compare equal to the one the grid declares — but only within a round-trip-sized tolerance (relative ``1e-6``, an order above float32 precision). A value farther from every declared point than storage error can explain means the column is paired with the wrong axis or the grid changed under the cells, and snapping it silently would relabel the surface, so it raises instead. Anything else matches exactly: a string axis (``integration.method`` over "heun"/"euler") cannot be subtracted at all, and placing it by position would be the scrambling this whole path exists to prevent.

    ARRAY-VALUED points are REFUSED rather than matched. An axis whose points are whole matrices declares one point INDEX per point as its coordinate, because an xarray coordinate is an index of scalars, so cells carrying the matrices themselves are in a different currency. The producer reads each cell's point index off the sweep's own enumeration (:func:`tvbo.generate.backends.tvboptim.callbacks.cell_coordinates`); matching the matrices here would key the surface on a coordinate the cells do not share.
    """
    cell = np.asarray(cell_vals)
    grid = np.asarray(grid_vals)
    if _axis_points_are_arrays(cell) or _axis_points_are_arrays(grid):
        raise ValueError(
            f"cell_coords for observation {name!r} carry ARRAY-valued points on axis {axis!r}, "
            f"but a grid coordinate holds scalars, so these are in different currencies. The "
            f"producer hands each cell's point index over instead (callbacks.cell_coordinates); the points "
            f"themselves never reach the container."
        )
    if np.issubdtype(cell.dtype, np.number) and np.issubdtype(grid.dtype, np.number):
        pos = _nearest_index(cell, grid)
        snapped = grid[pos]
        err = np.abs(np.asarray(cell, dtype=float) - np.asarray(snapped, dtype=float))
        tol = 1e-6 * np.maximum(np.abs(cell), np.abs(snapped))
        if np.any(err > tol):
            i = int(np.argmax(err - tol))
            raise ValueError(
                f"cell_coords for observation {name!r} carry value {cell[i]!r} on axis {axis!r}, "
                f"too far from every declared grid point (nearest: {snapped[i]!r}) to be a storage "
                f"round-trip. The column is paired with the wrong axis, or the grid changed under "
                f"the cells; snapping it silently would relabel the surface."
            )
        return pos
    index = {v: i for i, v in enumerate(grid.tolist())}
    absent = sorted({v for v in cell.tolist() if v not in index}, key=repr)
    if absent:
        raise ValueError(
            f"cell_coords for observation {name!r} put value(s) {absent} on axis {axis!r}, "
            f"which the grid does not declare (it has {grid.tolist()})."
        )
    return np.asarray([index[v] for v in cell.tolist()])


def _axis_points_dataarray(name, points):
    """The materialised points of an ARRAY-valued axis, keyed by its point index.

    An axis of whole arrays coordinates its grid dimension on the point INDEX (an xarray coordinate is a 1-D index of scalars), and that index is meaningless once the run ends unless the points ride along — recovering WHICH matrix a cell used otherwise needs the builder that produced them. The leading dim takes the axis's own name with ``arange(n)`` coords, so it aligns with the grid dimension when merged into a result Dataset and a cell's coordinate value selects its point directly. Inner dims follow the node-array convention (``node`` for per-node vectors, ``node_i``/``node_j`` for per-edge matrices).
    """
    a = np.asarray(points)
    inner = _node_array_dims(a.shape[1:]) or list(placeholder_dims(name, a.ndim - 1))
    return xr.DataArray(a, dims=[name, *inner], coords={name: np.arange(a.shape[0])}, name=name)


def _axis_field(axis, field: str):
    """*field* of an exploration axis, a ``Bunch`` or a plain dict, or None."""
    return axis.get(field) if isinstance(axis, dict) else getattr(axis, field, None)


def _spans_grid(n_cells: int, axes) -> bool:
    """Whether *n_cells* cells are the whole Cartesian product of *axes*."""
    sizes = [_axis_size(ax) for ax in axes]
    return bool(sizes) and None not in sizes and n_cells == int(np.prod(sizes))


def label_cells(
    values, axes=(), cell_coords=None, *, name=None, dims=None, times=None, variables=None, nodes=None, n_trials=1
):
    """*values*, one entry per cell of a sweep over *axes*, as a ``DataArray`` that states every axis.

    The first axis is ``point``, the cells, with each cell's value on every swept axis as a coordinate. Those values are *cell_coords*, ``{axis: one value per cell}`` in the order the cells ran, each set to the declared value it names (:func:`_axis_positions`). Without them the cells are taken in the axes' own order, the first slowest, and those of one axis are that axis, a value it holds twice included. Without axes or *cell_coords*, *values* is one cell's own.

    *values* may be a solution object: its array is ``ys``, and its ``ts``, the same in every cell, and ``variable_names`` label it.

    Then comes ``trial`` for an ensemble of *n_trials*, and then *dims*, the axes the cell's value is declared to have, labelled by *times*, *variables* and *nodes* as an unswept result is. A value without declared axes gets placeholder ones, ``<name>_d<i>``: a length is no evidence of what an axis is.

    Raises:
        ValueError: The cells carry no value for a swept axis, the ensemble's axis is missing, or *dims* names another number of axes than the value has.
    """
    times = getattr(values, "ts", None) if times is None else times
    variables = getattr(values, "variable_names", None) if variables is None else variables
    if np.ndim(times) > 1:
        times = np.asarray(times).reshape(-1, np.shape(times)[-1])[0]
    values = getattr(values, "ys", values)
    values = values if hasattr(values, "ndim") else np.asarray(values)
    what = f"observation {name or '<unnamed>'!r}"
    lead, coords, shape = [], {}, values.shape
    if axes or cell_coords:
        points = {_axis_field(ax, "name"): _axis_field(ax, "explored_values") for ax in axes}
        whole = _spans_grid(shape[0], axes) and all(p is not None for p in points.values())
        lead = ["point"] if cell_coords is not None or not whole or len(points) > 1 else [next(iter(points))]
        if whole and cell_coords is None:
            mesh = np.meshgrid(*(np.asarray(p) for p in points.values()), indexing="ij")
            cell_coords = {axis: at.ravel() for axis, at in zip(points, mesh, strict=True)}
        elif whole:
            if missing := [axis for axis in points if axis not in cell_coords]:
                raise ValueError(
                    f"{what}: no per-cell values for the swept axes {missing} (cell_coords has {sorted(cell_coords)})."
                )
            cell_coords = {
                axis: np.asarray(p)[_axis_positions(cell_coords[axis], p, axis, name)] for axis, p in points.items()
            }
        coords = {k: (lead, np.asarray(v)) for k, v in (cell_coords or {}).items() if np.shape(v) == shape[:1]}
        shape = shape[1:]
    if n_trials > 1:
        if shape[:1] != (n_trials,):
            raise ValueError(f"{what}: an ensemble of {n_trials} trials, but one cell's value has shape {tuple(shape)}.")
        lead, shape = [*lead, "trial"], shape[1:]
        coords["trial"] = np.arange(n_trials)
    if dims and shape and len(dims) != len(shape):
        raise ValueError(
            f"{what} declares {len(dims)} axis/axes {tuple(dims)} but one swept cell's value has {len(shape)} with shape {tuple(shape)}. Correct its `dims:` to the shape it actually has."
        )
    inner = [str(d) for d in dims or placeholder_dims(name or "dim", len(shape))] if shape else []
    coords |= _axis_labels(inner, shape, times, variables, nodes)
    return xr.DataArray(values, dims=[*lead, *inner], coords=coords, name=name)


def cells_to_grid(cells: xr.DataArray, axes) -> xr.DataArray:
    """*cells* of :func:`label_cells` with one dimension per swept axis, each cell placed by the values it carries. A subset of the grid, such as one array task's share, stays as it is."""
    if cells.dims[:1] != ("point",) or not _spans_grid(cells.sizes["point"], axes):
        return cells
    points = {_axis_field(ax, "name"): _axis_field(ax, "explored_values") for ax in axes}
    return point_grid(cells.copy(data=np.asarray(cells.data)), list(points), points, f"observation {cells.name!r}")


def point_grid(cells, grid_dims, grid_coords, what: str):
    """*cells*, laid on a flat ``point`` dim and each carrying its value on every axis of *grid_dims* as a coordinate there, as the grid keyed by value: one dim per axis in *grid_dims* order, each holding *grid_coords* in its declared order.

    The layout an experiment's swept observation and a swept analysis share, so a cell is found by the value it was computed at, never by position.

    Raises:
        ValueError: Two cells of *what* sit at one grid point, so the per-cell values do not identify every cell.
    """
    try:
        if len(grid_dims) > 1:
            grid = cells.set_index(point=list(grid_dims)).unstack("point")
        else:
            grid = cells.swap_dims({"point": grid_dims[0]})
        grid = grid.reindex({n: grid_coords[n] for n in grid_dims}, copy=False)
    except ValueError as e:
        raise ValueError(
            f"the cells of {what} map {cells.sizes['point']} cells onto fewer distinct grid cells — the per-cell values do not identify every cell uniquely."
        ) from e
    return grid.transpose(*grid_dims, ...)

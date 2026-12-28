"""Optima, minima and agreement of quantities laid out on a grid."""

from __future__ import annotations

import numpy as np

from tvbo.run.analysis.statistics.axes import along_dim, carry_same_labels, entry, kept_coords
from tvbo.run.analysis.statistics.correlations import agreement

DIRECTIONS = ("max", "min", "median")
"""Where a score's optimum lies: at the largest score, at the smallest, or at the lower median."""


def _ranked_cells(scores: np.ndarray, labels: dict, keep: np.ndarray) -> list:
    """The cells of *scores* where *keep* holds, as ``(score, cell)`` pairs ordered by score and then by the cell's coordinates, compared dimension by dimension in the sorted order of the dimensions' names, so that neither the order of the dimensions nor that of the labels along them changes the order.

    *labels* maps each dimension, in the order of the axes of *scores*, to its coordinates; a cell maps each dimension to its coordinate there.
    """
    order = sorted(labels)
    found = [(scores[tuple(at)], {d: labels[d][i] for d, i in zip(labels, at, strict=True)}) for at in np.argwhere(keep)]
    return sorted(found, key=lambda pair: (pair[0], tuple(pair[1][d] for d in order)))


def at_optimum(score, value, direction: str) -> dict:
    """The entry of *value* at the cell where *score* is largest (``max``), smallest (``min``) or at its lower median (``median``), with the score there and the cell's coordinates.

    The optimum is searched over every dimension of *score*. *value* carries each of them with the same labels, in any order, and keeps its other dimensions; a dimension without labels is labelled by position, as a reference's ``sel`` reads it (:func:`tvbo.specify.sources.labelled.index_bare_axes`). NaN scores are ignored, and a score that is NaN in every cell is refused, naming it. Of several cells with the optimal score the one with the smallest coordinates is taken, compared dimension by dimension in the sorted order of the dimensions' names, so neither the order of the dimensions nor that of the labels along them changes the cell; on a score without NaN whose dimensions are in that order and whose labels ascend, it is the cell :func:`numpy.argmax` or :func:`numpy.argmin` finds first. ``median`` orders the n cells whose score is not NaN, an infinite one included, by score, ties by their coordinates in the same way, and takes the cell at position ``(n - 1) // 2`` from the smallest, so of an even number of cells the lower of the two middle ones, and the cell a stable :func:`numpy.argsort` of the scores puts there when the cells are listed in ascending order of their coordinates.

    Returns:
        ``value`` at the optimum, on *value*'s other dimensions; ``score``, the optimal score; and one output per dimension of *score*, named by the dimension, holding its coordinate at the optimum.
    """
    import xarray as xr

    from tvbo.specify.sources.labelled import index_bare_axes

    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}.")
    for key, array in (("score", score), ("value", value)):
        if not isinstance(array, xr.DataArray):
            raise ValueError(
                f"`{key}` is a bare array; only a labelled array names the dimensions an optimum is searched over."
            )
    taken = [d for d in score.dims if d in ("value", "score")]
    if taken:
        raise ValueError(f"`score` runs along {taken}, the name of another output; rename that dimension.")
    for d in score.dims:
        along_dim(score, d, "score")
        along_dim(value, d, "value")
    searched = dict.fromkeys(score.dims)
    score, value = index_bare_axes(score, searched), index_bare_axes(value, searched)
    for d in searched:
        carry_same_labels(score, value, d, ("score", "value"))
    scores = np.asarray(score.values, dtype=float)
    if np.isnan(scores).all():
        named = f" ({score.name})" if score.name else ""
        raise ValueError(f"`score`{named} has no cell that is not NaN, so it has no optimum.")
    labels = {d: score.indexes[d] for d in score.dims}
    if direction == "median":
        ranked = _ranked_cells(scores, labels, ~np.isnan(scores))
        at = ranked[(len(ranked) - 1) // 2][1]
    else:
        best = np.nanmax(scores) if direction == "max" else np.nanmin(scores)
        at = _ranked_cells(scores, labels, scores == best)[0][1]
    return {"value": value.sel(at), "score": score.sel(at), **at}


def _grid_steps(a: float, b: float, grid: np.ndarray) -> float:
    """How many steps of the sorted coordinates *grid* lie between its coordinates *a* and *b*: the difference of their positions in *grid*, a whole number, where *grid* is evenly spaced, the coordinates ``linspace`` gives over its span to the tolerance within which two labels of its dtype name one entry (:func:`tvbo.specify.elaboration.axis_labels.same_labels`), so a grid whose spacings differ by roundoff, in float64 or float32, counts as even; the distance between them in its mean spacing otherwise."""
    from tvbo.specify.elaboration.axis_labels import same_labels

    if same_labels(grid, np.linspace(grid[0], grid[-1], grid.size)):
        return float(abs(int(np.searchsorted(grid, a)) - int(np.searchsorted(grid, b))))
    return abs(a - b) / float(np.diff(grid).mean())


def _labelled_grid(key: str, grid) -> None:
    """Refuse the argument *key*, *grid*, unless it is a labelled array carrying coordinates along every axis, naming the axes without."""
    import xarray as xr

    if not isinstance(grid, xr.DataArray):
        raise ValueError(f"`{key}` is a bare array; only a labelled grid says which axis is which.")
    bare = [d for d in grid.dims if d not in grid.indexes]
    if bare:
        raise ValueError(f"`{key}` carries no coordinates along {bare}; a grid is read at coordinates.")


def grid_agreement(values, reference) -> dict:
    """How well a grid of *values* follows a *reference* grid over the same axes, read at the reference's cells: the Spearman and Pearson correlations, the root mean square difference, and how far apart the two minima lie.

    Both are labelled over the same dimensions, each axis carrying its coordinates; the reference's cells are its finite entries, so a table pivoted onto the grid of its axis columns, NaN where it lists no cell, is a reference. *values* is interpolated linearly along every axis to the reference's coordinates (:meth:`xarray.DataArray.interp`), and a cell outside its grid drops out and is counted. ``argmin_steps`` is the larger over the axes of how many steps apart the cell where the interpolated values are smallest and the cell where the reference is lie (:func:`_grid_steps`): along an axis whose coordinates over the cells that enter are evenly spaced, to the floating-point tolerance of their dtype, the whole-number difference of the two cells' positions among them, and along any other the distance between the two in the axis's mean spacing; 0 along an axis where both cells share the coordinate; of tied minima the one with the smallest coordinates counts, compared as :func:`at_optimum` compares them, so neither the order of the axes nor that of the coordinates along them changes it. A reference without a finite cell, and one none of whose cells *values* reaches, is refused.

    Returns:
        ``spearman``, ``pearson``, ``rms`` and ``argmin_steps`` over the cells that enter, ``n``, their number, and ``n_outside``, the reference's cells *values* does not reach.
    """
    for key, grid in (("values", values), ("reference", reference)):
        _labelled_grid(key, grid)
    if set(values.dims) != set(reference.dims):
        raise ValueError(
            f"`values` runs along {list(values.dims)} and `reference` along {list(reference.dims)}; the two grids span the same axes."
        )
    axes = list(reference.dims)
    labels = {d: np.asarray(reference.indexes[d], dtype=float) for d in axes}
    mine = np.asarray(values.interp(labels).transpose(*axes).values, dtype=float)
    theirs = np.asarray(reference.values, dtype=float)
    cells = np.isfinite(theirs)
    if not cells.any():
        raise ValueError("`reference` has no finite cell, so there is nothing to read the grid at.")
    keep = cells & np.isfinite(mine)
    if not keep.any():
        raise ValueError(
            f"`values` reaches none of the reference's {int(cells.sum())} cells; its grid lies beside the reference's."
        )
    lowest = [_ranked_cells(grid, labels, keep & (grid == grid[keep].min()))[0][1] for grid in (mine, theirs)]
    entered = dict(zip(axes, np.nonzero(keep), strict=True))
    steps = [_grid_steps(lowest[0][d], lowest[1][d], np.unique(reference[d].values[entered[d]])) for d in axes]
    mine, theirs = mine[keep], theirs[keep]
    return {
        **agreement(mine, theirs),
        "argmin_steps": float(np.nanmax(steps)),
        "n": int(keep.sum()),
        "n_outside": int((cells & ~keep).sum()),
    }


def shared_grid_median(values, times, dim: str, across: str, n_points: int) -> dict:
    """The median over the series along *across* of *values*, each series its entries along *dim* recorded at its *times*, on one grid of *n_points* times that every series covers.

    A series is its finite records, the entries along *dim* where both its value and its time are finite, so a repetition that recorded fewer points, NaN behind its last record as a gather of whole-run cells pads it, is read at its own length. The grid runs, equally spaced, from the latest first time to the earliest last time over the series, where every series has a value; each series is interpolated linearly onto it (:func:`numpy.interp`) and the median is taken across the series. *times* runs along *dim* and *across* as *values* does, and every further axis of either, such as a fitting method, is kept with its labels, with a grid of its own for each of its entries. Refused, naming the series: one of fewer than two finite records, one whose times do not increase, and series that share no stretch of time.

    Returns:
        ``median`` and ``times``, its grid, on the other axes and a last axis ``point``.
    """
    import xarray as xr

    values, times = (along_dim(along_dim(a, dim, key), across, key) for a, key in ((values, "values"), (times, "times")))
    values, times = xr.broadcast(values, times)
    others = [d for d in values.dims if d not in (dim, across)]
    order = [*others, across, dim]
    v, t = (np.asarray(a.transpose(*order).values, dtype=float) for a in (values, times))
    n = int(n_points)
    median, grid = np.empty((*v.shape[:-2], n)), np.empty((*v.shape[:-2], n))
    for at in np.ndindex(*v.shape[:-2]):
        series = []
        for s in range(v.shape[-2]):
            keep = np.isfinite(v[at + (s,)]) & np.isfinite(t[at + (s,)])
            ts, vs = t[at + (s,)][keep], v[at + (s,)][keep]
            if ts.size < 2:
                raise ValueError(
                    f"the series at {entry(values, [*others, across], (*at, s))} holds {ts.size} finite record(s) along {dim!r}; a series to interpolate needs two or more."
                )
            if np.any(np.diff(ts) <= 0):
                raise ValueError(
                    f"the times of the series at {entry(values, [*others, across], (*at, s))} do not increase along {dim!r}, so it cannot be interpolated onto a grid of times."
                )
            series.append((ts, vs))
        start, stop = max(ts[0] for ts, _ in series), min(ts[-1] for ts, _ in series)
        if start >= stop:
            raise ValueError(
                f"the series at {entry(values, others, at)} share no stretch of time: the latest first time {start!r} is not before the earliest last time {stop!r}."
            )
        grid[at] = np.linspace(start, stop, n)
        median[at] = np.median([np.interp(grid[at], ts, vs) for ts, vs in series], axis=0)
    coords = kept_coords(values, others)
    return {
        "median": xr.DataArray(median, dims=[*others, "point"], coords=coords),
        "times": xr.DataArray(grid, dims=[*others, "point"], coords=coords),
    }


def grid_local_minima(values, corners: bool = False) -> dict:
    """The strict local minima of a grid of *values* over its labelled axes, two or more, each with numbers as coordinates.

    A cell is a minimum where it is lower than each of its neighbours: the cells one step away along one axis, sharing a face with it, and, with *corners*, every other cell within one step along each axis. A NaN cell is never a minimum and is never compared with, and a cell on the edge of the grid has the neighbours it has, so a plateau of equal cells holds none. The minima are ordered by value, the lowest first, ties by their coordinates, axis by axis in the grid's order.

    Returns:
        ``count``, the number of minima; ``coordinates``, the coordinate of each minimum on each axis, on ``(minimum, axis)``, the axis labelled by the grid's axis names; and ``value``, the value at each, on ``minimum``.
    """
    import itertools

    import xarray as xr

    _labelled_grid("values", values)
    axes = list(values.dims)
    if len(axes) < 2:
        raise ValueError(f"`values` runs along {axes}; a grid has two or more axes.")
    for d in axes:
        if values.indexes[d].dtype.kind not in "iuf":
            raise ValueError(f"`values` carries no numbers as coordinates along {d!r}; a minimum is placed by them.")
    grid = np.asarray(values.values, dtype=float)
    padded = np.pad(grid, 1, constant_values=np.nan)
    lowest = np.isfinite(grid)
    for offset in itertools.product((-1, 0, 1), repeat=grid.ndim):
        if any(offset) and (corners or sum(map(abs, offset)) == 1):
            neighbour = padded[tuple(slice(1 + o, 1 + o + n) for o, n in zip(offset, grid.shape, strict=True))]
            lowest &= ~(neighbour <= grid)
    cells = np.argwhere(lowest)
    found = np.array([[values.indexes[d][i] for d, i in zip(axes, cell, strict=True)] for cell in cells], dtype=float).reshape(
        -1, len(axes)
    )
    at = grid[tuple(cells.T)]
    order = np.lexsort((*found.T[::-1], at))
    return {
        "count": int(cells.shape[0]),
        "coordinates": xr.DataArray(found[order], dims=["minimum", "axis"], coords={"axis": axes}),
        "value": xr.DataArray(at[order], dims=["minimum"]),
    }

"""Reduces an axis to a number or to a band."""

from __future__ import annotations

import numpy as np

from tvbo.run.analysis.statistics.axes import along_dim, flat_pair, quiet_nan_slices

STATISTICS = ("mean_sd", "median_iqr")
"""What a spread band draws: the mean with one standard deviation either side, or the median with the 25th and 75th percentiles."""


REDUCE_STATISTICS = ("mean", "median", "min", "first", "none")
"""How :func:`reduce_along` reads values along a dimension: their mean, median or minimum, NaN left out, the first entry, or every entry."""


def spread_band(values, dim: str, statistic: str, ddof=None) -> dict:
    """The centre of *values* along *dim* and a band around it, the pair a ``band`` or ``errorbar`` layer draws.

    ``mean_sd`` is the mean with the band from one standard deviation below it to one above, the squared deviations divided by ``n - ddof`` for the *n* values counted. *ddof* is required with it, since both forms are in use: 0 is the population form :func:`numpy.nanstd` computes by default, 1 the sample form of pandas and seaborn. ``median_iqr`` is the median with the band from the 25th to the 75th percentile, each read at rank ``p (n - 1)`` of the sorted values and interpolated linearly between its two neighbours, numpy's default ``method="linear"``; it refuses a *ddof*. NaN entries are left out, as :func:`numpy.nanmean`, :func:`numpy.nanstd`, :func:`numpy.nanmedian` and :func:`numpy.nanpercentile` leave them out, and a slice with no other entry gives NaN. A bare 1-D *values* runs along *dim*; a labelled one keeps every other dimension with its labels.

    Returns:
        ``center`` on the other dimensions of *values*, and ``band`` on them and a last dimension ``bound`` labelled ``lower`` and ``upper``, the order in which the ``band`` and ``errorbar`` marks read the two edges.
    """
    import xarray as xr

    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}, got {statistic!r}.")
    if statistic == "mean_sd" and ddof is None:
        raise ValueError(
            "`mean_sd` needs `ddof`: 0 divides the squared deviations by n, as numpy does, and 1 by n - 1, as pandas and seaborn do."
        )
    if statistic == "median_iqr" and ddof is not None:
        raise ValueError(f"`median_iqr` takes no `ddof`, got {ddof!r}; a percentile has no degrees of freedom.")
    values = along_dim(values, dim, "values")
    with quiet_nan_slices():
        if statistic == "mean_sd":
            center = values.reduce(np.nanmean, dim)
            sd = values.reduce(np.nanstd, dim, ddof=ddof)
            edges = [center - sd, center + sd]
        else:
            center = values.reduce(np.nanmedian, dim)
            edges = [values.reduce(np.nanpercentile, dim, q=q) for q in (25, 75)]
    band = xr.concat(edges, dim="bound").assign_coords(bound=["lower", "upper"]).transpose(..., "bound")
    return {"center": center, "band": band}


def reduce_along(values, dim: str, statistic: str):
    """*values* reduced along *dim* by *statistic* (:data:`REDUCE_STATISTICS`): ``mean``, ``median`` and ``min`` leave out NaN entries, as :func:`numpy.nanmean`, :func:`numpy.nanmedian` and :func:`numpy.nanmin` do, a slice of nothing but NaN giving NaN, the reductions a target's ``reduce`` reads (:data:`tvbo.specify.sources.quantities.REDUCTIONS`); ``first`` is the first entry along *dim* in its stored order; ``none`` keeps every entry.

    *dim* stays, as one unlabelled axis of one entry for a reduction and of every entry for ``none``, so the results of all statistics have the same dimensions and coordinates and a ``space`` over *statistic* stacks them, padding the shorter with NaN as it pads every axis that carries no labels: every coordinate along *dim*, its labels and any other, is dropped. Every other dimension keeps its labels; a bare 1-D *values* runs along *dim*.
    """
    from tvbo.specify.sources.quantities import REDUCTIONS

    if statistic not in REDUCE_STATISTICS:
        raise ValueError(f"statistic must be one of {REDUCE_STATISTICS}, got {statistic!r}.")
    values = along_dim(values, dim, "values")
    with quiet_nan_slices():
        if statistic in REDUCTIONS:
            values = values.reduce(REDUCTIONS[statistic], dim, keepdims=True)
        elif statistic == "first":
            values = values.isel({dim: [0]})
    return values.drop_vars([c for c in values.coords if dim in values[c].dims])


def array_difference(a, b) -> dict:
    """How far the entries of *a* lie from those of *b*: the largest absolute difference, the root mean square difference, and the largest absolute difference of the two sets of values each sorted.

    The entries are paired as :func:`flat_pair` pairs them, so an array of repetitions in front of the axes of *b* sets every repetition beside *b*. A pair enters where both entries are finite. The sorted difference compares the values without their positions: two arrays holding the same values in another order have a positional difference and a sorted difference of 0, so a permuted node order shows as the first large and the second zero. No pair with both entries finite is refused.

    Returns:
        ``max_abs``, ``rms`` and ``max_abs_sorted``, and ``n``, the number of pairs they were computed from.
    """
    first, second = flat_pair(a, b)
    keep = np.isfinite(first) & np.isfinite(second)
    if not keep.any():
        raise ValueError("`a` and `b` have no pair of entries where both are finite.")
    first, second = first[keep], second[keep]
    difference = first - second
    return {
        "max_abs": float(np.abs(difference).max()),
        "rms": float(np.sqrt(np.mean(difference**2))),
        "max_abs_sorted": float(np.abs(np.sort(first) - np.sort(second)).max()),
        "n": int(keep.sum()),
    }


def table_to_array(table, fields: list, value: str):
    """The column *value* of a long *table* as an array over its key columns *fields*, one dimension per field, labelled by the field's values in sorted order, NaN where the table has no row for a combination.

    *table* is a :class:`pandas.DataFrame`, as a reference to an analysis that returned one reads it back. Text labels stay text. A combination of the key columns that occurs in more than one row is refused, since it would hold two values.
    """
    missing = [c for c in [*fields, value] if c not in table.columns]
    if missing:
        raise ValueError(f"`table` has no column {missing}; it has {list(table.columns)}.")
    repeated = table[table.duplicated(list(fields), keep=False)]
    if len(repeated):
        raise ValueError(
            f"`table` lists {len(repeated)} rows under {len(repeated.drop_duplicates(list(fields)))} combinations of {list(fields)}, such as {repeated[list(fields)].iloc[0].tolist()}; each combination is one cell."
        )
    cube = table.set_index(list(fields))[value].astype(float).sort_index().to_xarray()
    return cube.assign_coords({f: cube[f].astype(str) for f in fields if cube[f].dtype == object})


def bootstrap_weights(n_runs: int, dim: str, resamples: int = 2000, seed: int = 0):
    """The weight of every run in each of *resamples* bootstrap samples: how often the run is drawn when *n_runs* runs are drawn from the *n_runs* there are with replacement, over their number.

    A mean over the runs becomes its bootstrap distribution when it is written as the sum of the values times these weights along *dim*, and so does every number computed from such a mean, whose percentiles over ``resample`` are its confidence bounds. The draws depend on *seed* and *n_runs* only, so quantities of one set of runs are resampled together. Fewer than two runs are refused.

    Returns:
        The weights over ``resample`` and *dim*, without labels, since every run is drawn alike; each row sums to 1.
    """
    import xarray as xr

    if n_runs < 2:
        raise ValueError(f"the spread between runs needs two of them, got n_runs={n_runs}.")
    counts = np.random.default_rng(seed).multinomial(n_runs, np.full(n_runs, 1 / n_runs), size=resamples)
    return xr.DataArray(counts / n_runs, dims=["resample", dim])

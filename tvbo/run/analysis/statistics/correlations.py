"""Correlations of labelled arrays, over one axis, between groups and between grids."""

from __future__ import annotations

import numpy as np

from tvbo.run.analysis.statistics.axes import MIN_POINTS, along_dim, kept_coords, paired_along
from tvbo.specify.sources.cohort import GROUPINGS, group_index

CORRELATIONS = ("pearson", "spearman")
"""The correlation coefficients: Pearson's over the values, and Spearman's, which is Pearson's over their ranks."""


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """The 1-based rank of each of the 1-D *values*, tied values given the mean of the ranks they span, as :func:`scipy.stats.rankdata` ranks by default (``method="average"``)."""
    order = np.argsort(values)
    ordered = values[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    ends = np.r_[starts[1:], values.size]
    ranks = np.empty(values.size)
    ranks[order] = np.repeat((starts + 1 + ends) / 2, ends - starts)
    return ranks


def _coefficient(a: np.ndarray, b: np.ndarray, method: str) -> tuple:
    """``(r, n)`` of the 1-D *a* and *b* over the *n* pairs where both are finite: Pearson's r of the values, or of their average ranks for ``spearman``, NaN where :func:`_correlates` finds no correlation defined."""
    kept = np.isfinite(a) & np.isfinite(b)
    a, b = a[kept], b[kept]
    if not _correlates(a, b):
        return np.nan, a.size
    if method == "spearman":
        a, b = _average_ranks(a), _average_ranks(b)
    da, db = a - a.mean(), b - b.mean()
    return np.sum(da * db) / np.sqrt(np.sum(da**2) * np.sum(db**2)), a.size


def correlation(x, y, dim: str, method: str) -> dict:
    """Pearson's or Spearman's correlation coefficient of *x* and *y* over the units of *dim*.

    ``pearson`` correlates the values and ``spearman`` their ranks, tied values given the mean of the ranks they span, so ``spearman`` is the coefficient :func:`scipy.stats.spearmanr` returns, ties included. A unit enters where both *x* and *y* are finite: a NaN on either side drops that pair only, and the ranks are taken over the pairs that enter, where :func:`scipy.stats.spearmanr` and :func:`scipy.stats.pearsonr` at their defaults return NaN for a slice holding any NaN. Labelled inputs are paired on the labels of *dim*, which occur once each and which both carry (:func:`paired_along`); bare 1-D inputs are paired by position. Every other dimension an input carries is kept, with one coefficient per element of it, computed from that element's own pairs; one that both carry is aligned by xarray's exact join, which refuses labels that differ in content or order. A coefficient is NaN with fewer than :data:`MIN_POINTS` pairs or a constant side, as for every correlation here (:func:`_correlates`), and carries none of the inputs' attributes, such as their units.

    Returns:
        ``r``, the coefficient, and ``n``, the number of pairs it was computed from, both labelled on the inputs' other dimensions.
    """
    import xarray as xr

    if method not in CORRELATIONS:
        raise ValueError(f"method must be one of {CORRELATIONS}, got {method!r}.")
    x, y = paired_along(x, y, dim, ("x", "y"))
    r, n = xr.apply_ufunc(
        _coefficient,
        x,
        y,
        kwargs={"method": method},
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[], []],
        vectorize=True,
        output_dtypes=[float, int],
        keep_attrs=False,
    )
    return {"r": r, "n": n}


def matrix_correlation(x, y, method: str = "pearson") -> dict:
    """Pearson's or Spearman's correlation between the off-diagonal upper triangles of two square matrices, one coefficient per element of every further dimension.

    Each input holds its matrix on its last two dimensions, whatever they are named, and the two matrices are paired entry by entry in that order, so they list the same nodes in the same order, and two matrices whose node labels differ in content or order are refused; a labelled input's further dimensions keep their labels and are broadcast against the other's by name. The diagonal is left out because every connectivity matrix carries the same one, and the lower triangle because it mirrors the upper. A pair enters where both entries are finite, as in :func:`correlation`.

    Returns:
        ``r``, the coefficient, and ``n``, the number of pairs it was computed from, both on the inputs' further dimensions.
    """
    import xarray as xr

    matrices = [value if isinstance(value, xr.DataArray) else xr.DataArray(np.asarray(value)) for value in (x, y)]
    for name, value in zip(("x", "y"), matrices, strict=True):
        if value.ndim < 2 or value.shape[-1] != value.shape[-2]:
            raise ValueError(f"{name} must hold a square matrix on its last two dimensions, got shape {value.shape}.")
    if matrices[0].shape[-1] != matrices[1].shape[-1]:
        raise ValueError(
            f"x and y must be matrices of one size, got {matrices[0].shape[-1]} and {matrices[1].shape[-1]} nodes."
        )
    for dx, dy in zip(matrices[0].dims[-2:], matrices[1].dims[-2:], strict=True):
        if (
            dx in matrices[0].coords
            and dy in matrices[1].coords
            and not np.array_equal(matrices[0].coords[dx].values, matrices[1].coords[dy].values)
        ):
            raise ValueError(
                f"x and y label their matrices with different nodes or in a different order on {dx!r} and {dy!r}; pair them by label first."
            )
    rows, cols = np.triu_indices(matrices[0].shape[-1], k=1)
    pairs = [
        xr.DataArray(
            value.values[..., rows, cols],
            dims=(*value.dims[:-2], "pair"),
            coords={d: value.coords[d] for d in value.dims[:-2] if d in value.coords},
        )
        for value in matrices
    ]
    return correlation(*pairs, "pair", method)


def _correlates(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether a correlation of the paired *a* and *b* is defined: at least :data:`MIN_POINTS` points and neither side constant."""
    return a.size >= MIN_POINTS and np.ptp(a) > 0 and np.ptp(b) > 0


def grouped_correlation(x, y, n_groups: int, dim: str, by=None, grouping: str = "equal_width") -> dict:
    """The correlation of *x* with *y* over group means, the units of *dim* cut into *n_groups* groups, beside the same correlation over single units.

    The units are grouped by *by*, or by *x* when no *by* is given (:func:`group_index`), and each group contributes the mean of its members' *x* and of their *y*. A unit enters where *x*, *y* and *by* are all finite; labelled inputs are paired on the labels of *dim*, each of which names one unit, and only units every input has are kept; bare 1-D inputs are paired by position. Any other dimension an input carries is kept: the statistic is computed once per element of those dimensions, each from its own finite units, so *y* on ``(subject, question)`` gives one result per question, and a *by* that carries ``question`` groups each question by its own slice.

    A correlation, its p-value and the line are NaN where they are undefined: fewer than :data:`MIN_POINTS` groups with members (or units, for the unit-level pair), or a constant *x* or *y*. More groups than units is no error: ``equal_count`` then gives each unit a group of its own and leaves the last groups empty.

    Returns:
        On ``group``, one entry per group in the order of the grouping variable, NaN for a group without members: ``x_mean``, ``y_mean``, ``y_sd`` (sample standard deviation of the members' *y*, NaN for a single member), ``y_se`` (``y_sd`` over the square root of the group's size) and ``size``. Over the group means: ``slope`` and ``intercept`` of the least-squares line of ``y_mean`` on ``x_mean``, its Pearson ``r`` and two-sided ``p``, and the line at the smallest and the largest ``x_mean`` as ``fit_x`` and ``fit_y`` on ``end``. Over single units: ``r_unit`` and ``p_unit``. Counts: ``n_nonempty_groups``, ``n_units`` (units entering) and ``n_units_total`` (units entering at least one element of the other dimensions, a scalar).
    """
    import xarray as xr
    from scipy import stats

    n_groups = int(n_groups)
    if n_groups < 1:
        raise ValueError(f"n_groups must be at least 1, got {n_groups}.")
    if grouping not in GROUPINGS:
        raise ValueError(f"grouping must be one of {GROUPINGS}, got {grouping!r}.")
    given = {"x": x, "y": y} if by is None else {"x": x, "y": y, "by": by}
    arrays = xr.broadcast(*xr.align(*(along_dim(value, dim, key) for key, value in given.items()), join="inner"))
    others = [d for d in arrays[0].dims if d != dim]
    xs, ys, *rest = (np.asarray(a.transpose(*others, dim).values, dtype=float) for a in arrays)
    bs = rest[0] if rest else xs
    finite = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(bs)
    shape = xs.shape[:-1]
    group = {key: np.full((*shape, n_groups), np.nan) for key in ("x_mean", "y_mean", "y_sd", "y_se")}
    size = np.zeros((*shape, n_groups), dtype=int)
    line = {key: np.full((*shape, 2), np.nan) for key in ("fit_x", "fit_y")}
    scalar = {key: np.full(shape, np.nan) for key in ("slope", "intercept", "r", "p", "r_unit", "p_unit")}

    for at in np.ndindex(*shape):
        ok = finite[at]
        if not ok.any():
            continue
        ux, uy = xs[at][ok], ys[at][ok]
        index = group_index(bs[at][ok], n_groups, grouping)
        for k in range(n_groups):
            members = np.flatnonzero(index == k)
            if not members.size:
                continue
            sd = uy[members].std(ddof=1) if members.size > 1 else np.nan
            size[at][k] = members.size
            group["x_mean"][at][k], group["y_mean"][at][k] = ux[members].mean(), uy[members].mean()
            group["y_sd"][at][k], group["y_se"][at][k] = sd, sd / np.sqrt(members.size)
        if not _correlates(ux, uy):
            continue
        scalar["r_unit"][at], scalar["p_unit"][at] = stats.pearsonr(ux, uy)
        gx, gy = group["x_mean"][at][size[at] > 0], group["y_mean"][at][size[at] > 0]
        if _correlates(gx, gy):
            slope, intercept, r, p, _ = stats.linregress(gx, gy)
            ends = np.array([gx.min(), gx.max()])
            line["fit_x"][at], line["fit_y"][at] = ends, intercept + slope * ends
            scalar["slope"][at], scalar["intercept"][at], scalar["r"][at], scalar["p"][at] = slope, intercept, r, p

    coords = {name: c for a in arrays for name, c in kept_coords(a, others).items()}

    def labelled(values, *extra):
        return xr.DataArray(values, dims=[*others, *extra], coords=coords)

    return {
        **{key: labelled(values, "group") for key, values in group.items()},
        "size": labelled(size, "group"),
        **{key: labelled(values, "end") for key, values in line.items()},
        **{key: labelled(values) for key, values in scalar.items()},
        "n_nonempty_groups": labelled((size > 0).sum(axis=-1)),
        "n_units": labelled(finite.sum(axis=-1)),
        "n_units_total": int(finite.reshape(-1, finite.shape[-1]).any(axis=0).sum()),
    }


def concordance_correlation(x, y, dim: str):
    """Lin's concordance correlation coefficient of *x* and *y* over the units of *dim* (Lin 1989, doi:10.2307/2532051).

    It is ``2 cov(x, y) / (var(x) + var(y) + (mean(x) - mean(y))**2)`` with population moments, numpy's default (``ddof=0``): the Pearson correlation scaled down by how far the two differ in mean and spread, so it is 1 only where *y* equals *x* unit for unit and -1 where *y* is *x* reflected about their common mean. Labelled inputs are paired on the labels of *dim*, which occur once each and which both carry; bare 1-D inputs are paired by position. Every other dimension an input carries is kept, with one coefficient per element of it. A NaN unit makes the coefficient NaN, as it makes numpy's moments NaN.

    Returns:
        The coefficient, labelled on the inputs' other dimensions.
    """
    x, y = paired_along(x, y, dim, ("x", "y"))
    mean_x, mean_y = x.mean(dim, skipna=False), y.mean(dim, skipna=False)
    covariance = ((x - mean_x) * (y - mean_y)).mean(dim, skipna=False)
    spread = x.var(dim, skipna=False) + y.var(dim, skipna=False) + (mean_x - mean_y) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * covariance / spread


def _median_of_finite(values) -> float:
    """The median of the finite entries of *values*, NaN where there is none."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else np.nan


def agreement(mine: np.ndarray, theirs: np.ndarray) -> dict:
    """The Spearman and Pearson correlation and the root mean square difference of two paired, finite value lists."""
    return {
        "spearman": float(_coefficient(mine, theirs, "spearman")[0]),
        "pearson": float(_coefficient(mine, theirs, "pearson")[0]),
        "rms": float(np.sqrt(np.mean((mine - theirs) ** 2))),
    }


def paired_agreement(x, y, dim: str) -> dict:
    """How well the values of *x* follow a reference *y* over the same units of *dim*: their Spearman and Pearson correlations, the root mean square difference and the ratio of their summed magnitudes.

    *y* runs along *dim* alone; *x* runs along *dim* and may carry further dimensions, such as repetitions of a fit, every slice of which is set beside *y*. The pooled numbers take every slice's pairs together; ``spearman_median`` and ``pearson_median`` are the medians over the slices of each slice's own correlation, a slice whose correlation is NaN left out and NaN only where every slice's is, and with no further dimension equal the pooled ones. Labelled inputs are paired on the labels of *dim*, which occur once each and which both carry; bare 1-D inputs are paired by position. A pair enters where both values are finite, and the ranks are taken over the pairs that enter, as :func:`correlation` takes them; a correlation is NaN with fewer than :data:`MIN_POINTS` pairs or a constant side.

    Returns:
        ``spearman``, ``pearson``, ``rms``, ``magnitude_ratio`` (the summed absolute values of *x* over those of *y*) and ``n`` over the pooled pairs, and ``spearman_median`` and ``pearson_median`` over the slices.
    """
    x, y = paired_along(x, y, dim, ("x", "y"))
    if y.dims != (dim,):
        raise ValueError(f"`y` runs along {list(y.dims)}; a reference runs along {dim!r} alone.")
    rows = np.asarray(x.transpose(..., dim).values, dtype=float).reshape(-1, y.sizes[dim])
    reference = np.asarray(y.values, dtype=float)
    each = {method: [_coefficient(row, reference, method)[0] for row in rows] for method in CORRELATIONS}
    mine, theirs = rows.ravel(), np.broadcast_to(reference, rows.shape).ravel()
    keep = np.isfinite(mine) & np.isfinite(theirs)
    mine, theirs = mine[keep], theirs[keep]
    return {
        **agreement(mine, theirs),
        "spearman_median": _median_of_finite(each["spearman"]),
        "pearson_median": _median_of_finite(each["pearson"]),
        "magnitude_ratio": float(np.abs(mine).sum() / np.abs(theirs).sum()),
        "n": int(keep.sum()),
    }


def pairwise_correlation(x, dim: str, along: str, method: str) -> dict:
    """The correlation over *dim* of every two slices of *x* along *along*, such as how alike repeated fits order the regions.

    *x* runs along *dim* and *along* and nothing else. The slices are taken in the sorted order of their labels along *along*, in their order where it carries none, and the pairs are listed in the order of :func:`numpy.triu_indices`: the first slice with every later one, then the second, and so on, so the order the slices are stored in does not change the list. Each coefficient is :func:`correlation`'s over the units where both slices are finite, Spearman's over their average ranks or Pearson's over the values, NaN with fewer than :data:`MIN_POINTS` units or a constant slice.

    Returns:
        ``r`` and ``n``, the number of units each coefficient was computed from, on ``pair``, with the two slices' labels along *along* (their positions when it carries none) as the coordinates ``first`` and ``second``.
    """
    import xarray as xr

    if method not in CORRELATIONS:
        raise ValueError(f"method must be one of {CORRELATIONS}, got {method!r}.")
    x = along_dim(along_dim(x, dim, "x"), along, "x")
    extra = [d for d in x.dims if d not in (dim, along)]
    if extra:
        raise ValueError(f"`x` runs along {extra} besides {dim!r} and {along!r}; select or stack them first.")
    if along in x.indexes:
        x = x.sortby(along)
    slices = np.asarray(x.transpose(along, dim).values, dtype=float)
    first, second = np.triu_indices(len(slices), 1)
    r, n = (
        zip(*(_coefficient(slices[i], slices[j], method) for i, j in zip(first, second, strict=True)), strict=True)
        if first.size
        else ((), ())
    )
    labels = np.asarray(x.indexes[along]) if along in x.indexes else np.arange(len(slices))
    coords = {"first": ("pair", labels[first]), "second": ("pair", labels[second])}
    return {
        "r": xr.DataArray(np.array(r, dtype=float), dims=["pair"], coords=coords),
        "n": xr.DataArray(np.array(n, dtype=int), dims=["pair"], coords=coords),
    }


def rank(score) -> dict:
    """The rank of every entry of *score* among the finite ones, 1 for the smallest, tied entries given the lowest rank they span (:func:`scipy.stats.rankdata` with ``method="min"``), and which entries rank first.

    The ranks run over every entry, whatever the dimensions, and a NaN score takes no rank. A labelled *score* keeps its dimensions and labels.

    Returns:
        ``rank``, NaN where the score is, and ``best``, true where the rank is 1.
    """
    import xarray as xr
    from scipy import stats

    scores = np.asarray(score, dtype=float)
    keep = np.isfinite(scores)
    ranks = np.full(scores.shape, np.nan)
    ranks[keep] = stats.rankdata(scores[keep], method="min")
    best = ranks == 1
    if isinstance(score, xr.DataArray):
        return {"rank": score.copy(data=ranks), "best": score.copy(data=best)}
    return {"rank": ranks, "best": best}

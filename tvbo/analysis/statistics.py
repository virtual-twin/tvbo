"""Statistics over stored, labelled arrays: the implementations behind the software-based curated functions.

Each function here is named by a record in ``tvbo/database/functions/`` (``SpreadBand``, ``Correlation``, ``GroupedCorrelation``, ``ConcordanceCorrelation``, ``FalseDiscoveryControl``, ``Histogram``, ``PhaseLockingValue``, ``PhaseLagIndex``, ``AtOptimum``, ``HierarchicalClustering``, ``ArrayDifference``, ``PairedAgreement``, ``PairwiseCorrelation``, ``TwoSampleKS``, ``ChiSquareQuantile``, ``GridAgreement``, ``KernelDensity``, ``TableToArray``, ``Rank``, ``Reduce``, ``SharedGridMedian``, ``DipTest``, ``GridLocalMinima``) and returns a labelled array or a mapping of them, which a study-level analysis stores under its own name or one variable per key. The correlations, the counts and the false discovery control run along one named dimension and keep every other one, so a statistic per question, region or pair is one call on the whole array rather than a loop in the study; the phase-synchrony measures pair the nodes of the one other, the value at an optimum is searched over every dimension of its score, and the agreement measures set a reproduced array beside a reference one.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np

GROUPINGS = ("equal_width", "equal_count")
"""How units are cut into groups: bins of equal width over the grouping variable's range, or runs of equal size along its order."""

CORRELATIONS = ("pearson", "spearman")
"""The correlation coefficients: Pearson's over the values, and Spearman's, which is Pearson's over their ranks."""

MIN_POINTS = 3
"""The fewest points a correlation is stated for; two points always correlate perfectly, so their r and p say nothing."""

STATISTICS = ("mean_sd", "median_iqr")
"""What a spread band draws: the mean with one standard deviation either side, or the median with the 25th and 75th percentiles."""

METHODS = ("bh", "by")
"""The false-discovery procedures: Benjamini-Hochberg, and Benjamini-Yekutieli for tests of arbitrary dependence."""

DIRECTIONS = ("max", "min", "median")
"""Where a score's optimum lies: at the largest score, at the smallest, or at the lower median."""

REDUCE_STATISTICS = ("mean", "median", "min", "first", "none")
"""How :func:`reduce_along` reads values along a dimension: their mean, median or minimum, NaN left out, the first entry, or every entry."""


def _quiet_nan_slices():
    """A context in which a slice of nothing but NaN gives NaN without a ``RuntimeWarning``, as the NaN-skipping reductions of numpy return it."""
    return warnings.catch_warnings(action="ignore", category=RuntimeWarning)


def group_index(values, n_groups: int, grouping: str = "equal_width") -> np.ndarray:
    """The group, ``0 .. n_groups - 1``, of each entry of the finite 1-D *values*.

    ``equal_width`` cuts the range from the smallest to the largest value into *n_groups* bins of equal width, each closed below and open above and the last closed on both sides; a bin no value falls in stays empty. ``equal_count`` orders the values, ties in order of appearance, and cuts that order into *n_groups* consecutive runs whose sizes differ by at most one, the longer runs first, as :func:`numpy.array_split` does; equal values can then land in neighbouring groups.
    """
    values = np.asarray(values, dtype=float)
    if grouping == "equal_width":
        edges = np.linspace(values.min(), values.max(), n_groups + 1)
        return np.clip(np.digitize(values, edges[1:-1], right=False), 0, n_groups - 1)
    if grouping == "equal_count":
        index = np.empty(values.size, dtype=int)
        for k, members in enumerate(np.array_split(np.argsort(values, kind="stable"), n_groups)):
            index[members] = k
        return index
    raise ValueError(f"grouping must be one of {GROUPINGS}, got {grouping!r}.")


def _clusters(tree: np.ndarray, order: np.ndarray, cut: float) -> np.ndarray:
    """The cluster of each leaf of the linkage matrix *tree*, in the dendrogram order *order*, the tree cut at *cut* times its highest merge.

    A cluster is the subtree under a merge that lies below the cut where the merge above it, if there is one, does not, as :func:`scipy.cluster.hierarchy.dendrogram` colours the links below its ``color_threshold``; a merge at the cut is not below it. Clusters are numbered 1, 2, ... in the order their leaves come in the dendrogram from the left, the order in which scipy gives them the colours ``C1``, ``C2``, ..., and a leaf that no merge below the cut joins to another is 0, scipy's ``C0``. The numbers do not wrap round after nine as scipy's colours do.
    """
    n = len(order)
    threshold = cut * tree[:, 2].max()
    top = np.full(2 * n - 1, -1)  # each node's highest ancestor or self below the threshold, -1 for none
    for merge in range(n - 2, -1, -1):
        node = n + merge
        if top[node] < 0 and tree[merge, 2] < threshold:
            top[node] = node
        top[tree[merge, :2].astype(int)] = top[node]
    tops = top[order].tolist()
    number = {node: k for k, node in enumerate(dict.fromkeys(t for t in tops if t >= 0), start=1)}
    return np.array([number.get(t, 0) for t in tops])


def _led_by(tree: np.ndarray, leaf: int, cut: float) -> np.ndarray:
    """The linkage matrix *tree* with the branch holding *leaf* put first at every merge on its way to the top that lies at or above *cut* times the highest merge, the merges :func:`_clusters` leaves outside every cluster.

    Swapping the two branches of a merge reorders the leaves of a dendrogram and changes no merge, no height and no cluster's members; it only moves *leaf*'s cluster to the left of every cluster it is not merged with below the cut.
    """
    n = len(tree) + 1
    threshold = cut * tree[:, 2].max()
    led, path = tree.copy(), {leaf}
    for merge in range(n - 1):
        first, second = led[merge, :2].astype(int)
        if path & {first, second}:
            path.add(n + merge)
            if second in path and led[merge, 2] >= threshold:
                led[merge, :2] = second, first
    return led


def hierarchical_clustering(features, dim: str, cut: float, lead=None) -> dict:
    """Ward hierarchical clustering of the units of *dim* by their correlation profiles, the tree cut at *cut* times its highest merge.

    *features* holds one row per unit of *dim* and one column per feature along its one other dimension. The rows are correlated over the features (Pearson's r, :func:`numpy.corrcoef`), each unit is described by its row of that correlation matrix, and Ward's linkage on the Euclidean distances between those rows builds the tree: :func:`scipy.cluster.hierarchy.linkage` with ``method="ward"`` on the correlation matrix, as Koller et al. (2024, doi:10.1038/s41467-024-47860-x) cluster the components of their NMF fits (released ``scripts/results/48_results.ipynb``, cells 40 and 47). The rows are put in the order of their labels along *dim* before anything is computed, positions 0, 1, ... standing in for labels where *dim* has none, so the result, a tie between two merges included, depends on the labels and never on the order the rows come in. The clusters are cut from the tree as :func:`_clusters` states; 0.7 is the multiple below which :func:`scipy.cluster.hierarchy.dendrogram` colours by default, and the one Koller et al.'s two clusters come from (cell 49).

    A dendrogram orders its leaves only up to swapping the two branches of a merge, so which cluster scipy puts first says nothing about the units in it. *lead*, a label of *dim*, puts the cluster that holds it first, numbered 1, by swapping the branches of the merges above the cut on its way to the top where they hold it second (:func:`_led_by`); the clusters, their members and every height stay as they are, and without *lead* the order is scipy's.

    A row that is constant or holds a value that is not finite has no correlation and is refused by its label, as are fewer than two units, fewer than :data:`MIN_POINTS` features, a dimension beyond the two, a *cut* that is not one finite number above 0, and a *lead* that is not a label of *dim*.

    Returns:
        ``correlation`` on *dim* and *dim* with ``_j`` appended, both labelled and in dendrogram order, so that a heatmap of it shows the clustered matrix; ``linkage``, scipy's linkage matrix of the label-sorted rows on ``merge`` and ``field`` (``first``, ``second``, ``height``, ``size``), whose leaf ids are positions among the sorted labels and whose merge k forms the id n + k, its branches in the order the dendrogram draws them; ``leaf_order``, each unit's position in the dendrogram from the left; and ``cluster``, each unit's cluster (:func:`_clusters`). The last two run along *dim* in dendrogram order.
    """
    import xarray as xr
    from scipy.cluster.hierarchy import leaves_list, linkage

    level = np.asarray(cut)
    if level.ndim or level.dtype.kind not in "fiu" or not 0 < float(level) < np.inf:
        raise ValueError(
            f"`cut` is the height the tree is cut at as a multiple of its highest merge, one finite number above 0, got {cut!r}."
        )
    features = _along(features, dim, "features")
    if features.ndim != 2:
        raise ValueError(
            f"`features` holds one row per unit of {dim!r} and one column per feature, two dimensions; its dimensions are {list(features.dims)}."
        )
    if dim not in features.indexes:
        features = features.assign_coords({dim: np.arange(features.sizes[dim])})
    rows = features.sortby(dim).transpose(dim, ...)
    labels, values = rows.indexes[dim], np.asarray(rows.values, dtype=float)
    if values.shape[0] < 2 or values.shape[1] < MIN_POINTS:
        raise ValueError(
            f"`features` needs at least two units along {dim!r} and {MIN_POINTS} features to correlate them over; it has {values.shape[0]} and {values.shape[1]}."
        )
    defined = np.isfinite(values).all(axis=1) & (values.max(axis=1) > values.min(axis=1))
    if not defined.all():
        raise ValueError(
            f"`features` has no correlation for {_some(labels[~defined])} along {dim!r}: a row that is constant or holds a value that is not finite correlates with nothing."
        )
    correlation = np.corrcoef(values)
    tree = linkage(correlation, method="ward")
    if lead is not None:
        lead = np.asarray(lead).item()
        if lead not in labels:
            raise ValueError(f"`lead` is a unit of {dim!r} whose cluster comes first; {lead!r} is not one of {_some(labels)}.")
        tree = _led_by(tree, labels.get_loc(lead), float(level))
    order = leaves_list(tree)
    leaves = labels.values[order]
    return {
        "correlation": xr.DataArray(
            correlation[np.ix_(order, order)], dims=[dim, f"{dim}_j"], coords={dim: leaves, f"{dim}_j": leaves}
        ),
        "linkage": xr.DataArray(tree, dims=["merge", "field"], coords={"field": ["first", "second", "height", "size"]}),
        "leaf_order": xr.DataArray(np.arange(len(order)), dims=[dim], coords={dim: leaves}),
        "cluster": xr.DataArray(_clusters(tree, order, float(level)), dims=[dim], coords={dim: leaves}),
    }


def _some(labels, limit: int = 5) -> str:
    """The first *limit* of *labels* as text, with how many more there are."""
    shown = ", ".join(repr(label) for label in list(labels)[:limit])
    return shown if len(labels) <= limit else f"{shown} and {len(labels) - limit} more"


def _along(value, dim: str, key: str):
    """*value* as a labelled array running along *dim*: a labelled one as it is, a bare 1-D one with *dim* as its only axis.

    The labels of *dim* name the units and inputs are paired on them, so a labelled array that carries one of them twice is refused.
    """
    import xarray as xr

    if isinstance(value, xr.DataArray):
        if dim not in value.dims:
            raise ValueError(f"`{key}` does not run along {dim!r}; its dimensions are {list(value.dims)}.")
        labels = value.indexes.get(dim)
        if labels is not None and not labels.is_unique:
            raise ValueError(
                f"`{key}` carries {_some(labels[labels.duplicated()].unique())} more than once along {dim!r}; its labels name the units, so each occurs once."
            )
        return value
    array = np.asarray(value, dtype=float)
    if array.ndim != 1:
        raise ValueError(
            f"`{key}` is a bare array of rank {array.ndim}; only a labelled array can say which of its axes is {dim!r}."
        )
    return xr.DataArray(array, dims=[dim])


def _paired_along(first, second, dim: str, names: tuple[str, str]) -> tuple:
    """*first* and *second*, called *names* in a refusal, as labelled arrays along *dim* (:func:`_along`), entry for entry.

    Where both label *dim*, *second* is put in the order of *first*'s labels, and a label only one of them carries is refused (:func:`_same_labels`); otherwise the two are paired by position.
    """
    first, second = _along(first, dim, names[0]), _along(second, dim, names[1])
    if dim in first.indexes and dim in second.indexes:
        _same_labels(first, second, dim, names)
        second = second.reindex({dim: first.indexes[dim]})
    return first, second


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

    ``pearson`` correlates the values and ``spearman`` their ranks, tied values given the mean of the ranks they span, so ``spearman`` is the coefficient :func:`scipy.stats.spearmanr` returns, ties included. A unit enters where both *x* and *y* are finite: a NaN on either side drops that pair only, and the ranks are taken over the pairs that enter, where :func:`scipy.stats.spearmanr` and :func:`scipy.stats.pearsonr` at their defaults return NaN for a slice holding any NaN. Labelled inputs are paired on the labels of *dim*, which occur once each and which both carry (:func:`_paired_along`); bare 1-D inputs are paired by position. Every other dimension an input carries is kept, with one coefficient per element of it, computed from that element's own pairs; one that both carry is aligned by xarray's exact join, which refuses labels that differ in content or order. A coefficient is NaN with fewer than :data:`MIN_POINTS` pairs or a constant side, as for every correlation here (:func:`_correlates`), and carries none of the inputs' attributes, such as their units.

    Returns:
        ``r``, the coefficient, and ``n``, the number of pairs it was computed from, both labelled on the inputs' other dimensions.
    """
    import xarray as xr

    if method not in CORRELATIONS:
        raise ValueError(f"method must be one of {CORRELATIONS}, got {method!r}.")
    x, y = _paired_along(x, y, dim, ("x", "y"))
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
    values = _along(values, dim, "values")
    with _quiet_nan_slices():
        if statistic == "mean_sd":
            center = values.reduce(np.nanmean, dim)
            sd = values.reduce(np.nanstd, dim, ddof=ddof)
            edges = [center - sd, center + sd]
        else:
            center = values.reduce(np.nanmedian, dim)
            edges = [values.reduce(np.nanpercentile, dim, q=q) for q in (25, 75)]
    band = xr.concat(edges, dim="bound").assign_coords(bound=["lower", "upper"]).transpose(..., "bound")
    return {"center": center, "band": band}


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
    arrays = xr.broadcast(*xr.align(*(_along(value, dim, key) for key, value in given.items()), join="inner"))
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

    coords = {name: c for a in arrays for name, c in _kept_coords(a, others).items()}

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
    x, y = _paired_along(x, y, dim, ("x", "y"))
    mean_x, mean_y = x.mean(dim, skipna=False), y.mean(dim, skipna=False)
    covariance = ((x - mean_x) * (y - mean_y)).mean(dim, skipna=False)
    spread = x.var(dim, skipna=False) + y.var(dim, skipna=False) + (mean_x - mean_y) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * covariance / spread


def _ranked_cells(scores: np.ndarray, labels: dict, keep: np.ndarray) -> list:
    """The cells of *scores* where *keep* holds, as ``(score, cell)`` pairs ordered by score and then by the cell's coordinates, compared dimension by dimension in the sorted order of the dimensions' names, so that neither the order of the dimensions nor that of the labels along them changes the order.

    *labels* maps each dimension, in the order of the axes of *scores*, to its coordinates; a cell maps each dimension to its coordinate there.
    """
    order = sorted(labels)
    found = [(scores[tuple(at)], {d: labels[d][i] for d, i in zip(labels, at, strict=True)}) for at in np.argwhere(keep)]
    return sorted(found, key=lambda pair: (pair[0], tuple(pair[1][d] for d in order)))


def reduce_along(values, dim: str, statistic: str):
    """*values* reduced along *dim* by *statistic* (:data:`REDUCE_STATISTICS`): ``mean``, ``median`` and ``min`` leave out NaN entries, as :func:`numpy.nanmean`, :func:`numpy.nanmedian` and :func:`numpy.nanmin` do, a slice of nothing but NaN giving NaN, the reductions a target's ``reduce`` reads (:data:`tvbo.analysis.targets._REDUCTIONS`); ``first`` is the first entry along *dim* in its stored order; ``none`` keeps every entry.

    *dim* stays, as one unlabelled axis of one entry for a reduction and of every entry for ``none``, so the results of all statistics have the same dimensions and coordinates and a ``space`` over *statistic* stacks them, padding the shorter with NaN as it pads every axis that carries no labels: every coordinate along *dim*, its labels and any other, is dropped. Every other dimension keeps its labels; a bare 1-D *values* runs along *dim*.
    """
    from tvbo.analysis.targets import _REDUCTIONS

    if statistic not in REDUCE_STATISTICS:
        raise ValueError(f"statistic must be one of {REDUCE_STATISTICS}, got {statistic!r}.")
    values = _along(values, dim, "values")
    with _quiet_nan_slices():
        if statistic in _REDUCTIONS:
            values = values.reduce(_REDUCTIONS[statistic], dim, keepdims=True)
        elif statistic == "first":
            values = values.isel({dim: [0]})
    return values.drop_vars([c for c in values.coords if dim in values[c].dims])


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


def at_optimum(score, value, direction: str) -> dict:
    """The entry of *value* at the cell where *score* is largest (``max``), smallest (``min``) or at its lower median (``median``), with the score there and the cell's coordinates.

    The optimum is searched over every dimension of *score*. *value* carries each of them with the same labels, in any order, and keeps its other dimensions; a dimension without labels is labelled by position, as a reference's ``sel`` reads it (:func:`tvbo.data.dataref.index_bare_axes`). NaN scores are ignored, and a score that is NaN in every cell is refused, naming it. Of several cells with the optimal score the one with the smallest coordinates is taken, compared dimension by dimension in the sorted order of the dimensions' names, so neither the order of the dimensions nor that of the labels along them changes the cell; on a score without NaN whose dimensions are in that order and whose labels ascend, it is the cell :func:`numpy.argmax` or :func:`numpy.argmin` finds first. ``median`` orders the n cells whose score is not NaN, an infinite one included, by score, ties by their coordinates in the same way, and takes the cell at position ``(n - 1) // 2`` from the smallest, so of an even number of cells the lower of the two middle ones, and the cell a stable :func:`numpy.argsort` of the scores puts there when the cells are listed in ascending order of their coordinates.

    Returns:
        ``value`` at the optimum, on *value*'s other dimensions; ``score``, the optimal score; and one output per dimension of *score*, named by the dimension, holding its coordinate at the optimum.
    """
    import xarray as xr

    from tvbo.data.dataref import index_bare_axes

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
        _along(score, d, "score")
        _along(value, d, "value")
    searched = dict.fromkeys(score.dims)
    score, value = index_bare_axes(score, searched), index_bare_axes(value, searched)
    for d in searched:
        _same_labels(score, value, d, ("score", "value"))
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


def _rate(q) -> float | None:
    """The false discovery rate *q* as a number, or ``None`` when none is given.

    A rate is one number above 0 and below 1, both ends excluded. At 1 the bound holds for any selection, so nothing is controlled, and the Benjamini-Hochberg rule then keeps every test, as it would for any larger value; at 0 only a p-value of exactly 0 could be kept. NaN, a boolean, text and an array of any length, one entry included, are refused with the two ends and everything beyond them.
    """
    if q is None:
        return None
    value = np.asarray(q)
    number = value.ndim == 0 and value.dtype.kind in "fiu"
    if number and 0.0 < float(value) < 1.0:
        return float(value)
    given = repr(float(value)) if number else f"an array of shape {value.shape}" if value.ndim else repr(q)
    raise ValueError(f"`q` is the rate false discoveries are held to, one number above 0 and below 1, got {given}.")


def _control_family(p: np.ndarray, q, method: str) -> tuple[np.ndarray, np.ndarray]:
    """``(adjusted, selected)`` for one family of p-values, its finite entries the tests and a NaN neither adjusted nor selected."""
    adjusted, selected = np.full(p.shape, np.nan), np.zeros(p.shape, dtype=bool)
    tests = np.flatnonzero(np.isfinite(p))
    if not tests.size:
        return adjusted, selected
    order = tests[np.argsort(p[tests])]
    rank = np.arange(1, tests.size + 1)
    penalty = np.sum(1 / rank) if method == "by" else 1.0
    adjusted[order] = np.clip(np.minimum.accumulate((p[order] * (tests.size / rank) * penalty)[::-1])[::-1], 0.0, 1.0)
    if q is not None:
        below = np.flatnonzero(p[order] <= q * rank / tests.size / penalty)
        selected[order[: below.max() + 1 if below.size else 0]] = True
    return adjusted, selected


def false_discovery_control(p, q=None, method: str = "bh", dim=None) -> dict:
    """The p-values *p* adjusted to control the false discovery rate, and the tests kept at rate *q*.

    The entries of a family that are not NaN are its tests; a NaN is no test, stays NaN, is never selected and is not counted, which is how a test that could not be made is passed in. Any other entry is a probability, and one outside 0 to 1, an infinite one included, is refused. The rate *q* is one number above 0 and below 1 (:func:`_rate`): at 1 nothing would be controlled and at 0 nothing could be kept, so both ends are refused with every value beyond them. A family is all of *p*, or, with *dim*, each run along that dimension, one family per element of the others. ``bh`` is the Benjamini-Hochberg step-up procedure, valid for independent or positively dependent tests, and ``by`` the Benjamini-Yekutieli one, valid under any dependence.

    Returns:
        ``p_adjusted``, shaped and labelled as *p*: the smallest rate at which each test is selected, as :func:`scipy.stats.false_discovery_control` gives it. ``n_tests``, the size of each family. With *q*, ``selected``, true for every test up to the largest p-value that lies at or below ``q`` times its rank over the number of tests, and ``n_selected``, their count per family.
    """
    import xarray as xr

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}.")
    q = _rate(q)
    labelled = p if isinstance(p, xr.DataArray) else xr.DataArray(np.asarray(p, dtype=float))
    if dim is not None and dim not in labelled.dims:
        raise ValueError(f"`p` does not run along {dim!r}; its dimensions are {list(labelled.dims)}.")
    values = np.asarray(labelled.values, dtype=float)
    invalid = ~np.isnan(values) & ~((values >= 0) & (values <= 1))
    if invalid.any():
        first = tuple(int(i) for i in np.argwhere(invalid)[0])
        place = ", ".join(
            f"{d}={labelled.indexes[d][i : i + 1].tolist()[0]!r}" if d in labelled.indexes else f"{d}[{i}]"
            for d, i in zip(labelled.dims, first, strict=True)
        )
        raise ValueError(
            f"`p` holds {int(invalid.sum())} value(s) outside 0 to 1, the first {float(values[first])!r} at {place}; a p-value is a probability, and a test that was not made is NaN."
        )
    last = values.reshape(-1) if dim is None else np.moveaxis(values, labelled.get_axis_num(dim), -1)
    adjusted, selected = np.empty(last.shape), np.empty(last.shape, dtype=bool)
    for at in np.ndindex(*last.shape[:-1]):
        adjusted[at], selected[at] = _control_family(last[at], q, method)

    def back(array):
        """A per-test result as an array shaped and labelled like *p*."""
        return labelled.copy(
            data=array.reshape(values.shape) if dim is None else np.moveaxis(array, -1, labelled.get_axis_num(dim))
        )

    out = {"p_adjusted": back(adjusted), "n_tests": np.isfinite(labelled).sum(dim)}
    if q is not None:
        out |= {"selected": back(selected), "n_selected": back(selected).sum(dim)}
    return out


def _same_labels(first, second, dim: str, names: tuple[str, str]) -> None:
    """Refuse the labelled *first* and *second*, called *names* in the message, unless they carry the same labels along *dim*, in any order."""
    unpaired = first.indexes[dim].symmetric_difference(second.indexes[dim])
    if len(unpaired):
        raise ValueError(
            f"`{names[0]}` and `{names[1]}` do not carry the same labels along {dim!r}: {_some(unpaired)} {'is' if len(unpaired) == 1 else 'are'} in only one of them."
        )


def _paired(values, where) -> tuple:
    """The labelled *values* and the labelled mask *where*, entry for entry.

    Along a dimension both label, the two carry the same labels, in any order, and *where* is put in the order of *values*; a label only one of them has is refused, since a mask says for every entry whether it counts. A dimension only one of them labels is paired by position. *where* may lack a dimension of *values*, and then marks every entry along it; a dimension of its own, which no entry of *values* answers to, is refused.
    """
    import xarray as xr

    own = [d for d in where.dims if d not in values.dims]
    if own:
        raise ValueError(f"`where` runs along {own}, which `values` does not; a mask marks entries of `values`.")
    for d in where.dims:
        if d in values.indexes and d in where.indexes:
            _same_labels(values, where, d, ("values", "where"))
    return xr.broadcast(values, where.reindex_like(values))


def histogram(values, n_bins: int, lower: float, upper: float, where=None) -> dict:
    """How many of *values* fall in each of *n_bins* equal-width bins from *lower* to *upper*.

    Every finite entry of *values* is counted, whatever its dimensions; with *where*, only the entries whose *where* is true or non-zero. Two labelled arrays are paired by label: along a dimension both label they carry the same labels, in any order, and a label only one of them has is refused; *where* may lack a dimension of *values*, and then marks every entry along it. Two bare arrays, or a labelled and a bare one, are paired by position. A bin is closed below and open above and the last is closed on both sides, as :func:`numpy.histogram` cuts them; a value outside the range is not counted.

    Returns:
        ``count`` and ``center`` on ``bin``, the bins' ``edge`` on ``bin_edge``, their common ``width``, and ``n``, the number of values counted.
    """
    import xarray as xr

    if where is not None and isinstance(values, xr.DataArray) and isinstance(where, xr.DataArray):
        values, where = _paired(values, where)
    entries = np.asarray(values, dtype=float)
    keep = np.isfinite(entries)
    if where is not None:
        keep &= np.nan_to_num(np.broadcast_to(np.asarray(where, dtype=float), entries.shape)) != 0
    edges = np.linspace(float(lower), float(upper), int(n_bins) + 1)
    count = np.histogram(entries[keep], bins=edges)[0]
    return {
        "count": xr.DataArray(count, dims=["bin"]),
        "center": xr.DataArray(0.5 * (edges[1:] + edges[:-1]), dims=["bin"]),
        "edge": xr.DataArray(edges, dims=["bin_edge"]),
        "width": float(edges[1] - edges[0]),
        "n": int(count.sum()),
    }


def _phase_series(phase, dim: str):
    """*phase* as a labelled array along *dim* and one node dimension, in that order; a bare 2-D array runs along *dim* first and ``node`` second."""
    import xarray as xr

    if not isinstance(phase, xr.DataArray):
        array = np.asarray(phase, dtype=float)
        if array.ndim != 2:
            raise ValueError(
                f"`phase` is a bare array of rank {array.ndim}; a bare phase is 2-D, along {dim!r} first and its nodes second."
            )
        phase = xr.DataArray(array, dims=[dim, "node"])
    nodes = [d for d in phase.dims if d != dim]
    if dim not in phase.dims or len(nodes) != 1:
        raise ValueError(f"`phase` runs along {list(phase.dims)}; it must run along {dim!r} and one node dimension.")
    return phase.transpose(dim, nodes[0])


def _node_pairs(value, phase):
    """*value*, one entry per two nodes of the ``(dim, node)`` *phase*, on the two axes :func:`tvbo.codegen.dims.pair_dims` names for the node dimension, both labelled as *phase*'s nodes are: ``(node_i, node_j)``, the network's edge axes, for nodes along ``node``."""
    import xarray as xr

    from tvbo.codegen.dims import pair_dims

    node = phase.dims[1]
    labels = phase.indexes.get(node)
    pair = pair_dims(node)
    return xr.DataArray(value, dims=pair, coords={} if labels is None else dict.fromkeys(pair, labels.values))


def phase_locking_value(phase, dim: str = "time"):
    """The phase locking value of every two nodes: the modulus of the mean over *dim* of ``exp(i (phase_j - phase_k))``.

    It is 1 for two nodes whose phase difference stays constant, near 0 for one spread evenly over the circle, and 1 on the diagonal. *phase* is in radians, along *dim* and one node dimension; a bare 2-D array is read with *dim* first. Folded over a run, the same quantity is the ``phase_locking_value`` reducer recipe.

    Returns:
        The node-by-node matrix, labelled as :func:`_node_pairs` labels it.
    """
    phase = _phase_series(phase, dim)
    unit = np.exp(1j * phase.values)
    return _node_pairs(np.abs(unit.T @ unit.conj()) / unit.shape[0], phase)


def phase_lag_index(phase, dim: str = "time"):
    """The phase lag index of every two nodes: the modulus of the mean over *dim* of ``sign(sin(phase_j - phase_k))``.

    It is 1 for two nodes whose phase difference stays strictly inside (0, pi) or strictly inside (-pi, 0), 0 for a zero difference and on the diagonal, and near 0 for a difference spread evenly over the circle. *phase* is read as :func:`phase_locking_value` reads it. One node's row is formed at a time, so the memory is one array of the phase's size rather than one per pair of nodes. Folded over a run, the same quantity is the ``phase_lag_index`` reducer recipe.

    Returns:
        The node-by-node matrix, labelled as :func:`_node_pairs` labels it.
    """
    phase = _phase_series(phase, dim)
    angles = phase.values
    rows = [np.abs(np.mean(np.sign(np.sin(angles[:, [j]] - angles)), axis=0)) for j in range(angles.shape[1])]
    return _node_pairs(np.stack(rows), phase)


def _flat_pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    """*a* and *b* entry for entry, flattened: two labelled arrays aligned by dimension name, each label carried by both and in the same order (xarray's exact join), and broadcast over the dimensions only one of them has; otherwise the values broadcast by position, numpy's rule.

    Two labelled arrays that share no dimension are refused, since broadcasting them would pair every entry of one with every entry of the other.
    """
    import xarray as xr

    if isinstance(a, xr.DataArray) and isinstance(b, xr.DataArray):
        if a.ndim and b.ndim and not set(a.dims) & set(b.dims):
            raise ValueError(
                f"`a` runs along {list(a.dims)} and `b` along {list(b.dims)}; labelled arrays are paired along the dimensions they share, and these share none."
            )
        a, b = xr.broadcast(*xr.align(a, b, join="exact"))
        b = b.transpose(*a.dims)
    first, second = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return first.ravel(), second.ravel()


def array_difference(a, b) -> dict:
    """How far the entries of *a* lie from those of *b*: the largest absolute difference, the root mean square difference, and the largest absolute difference of the two sets of values each sorted.

    The entries are paired as :func:`_flat_pair` pairs them, so an array of repetitions in front of the axes of *b* sets every repetition beside *b*. A pair enters where both entries are finite. The sorted difference compares the values without their positions: two arrays holding the same values in another order have a positional difference and a sorted difference of 0, so a permuted node order shows as the first large and the second zero. No pair with both entries finite is refused.

    Returns:
        ``max_abs``, ``rms`` and ``max_abs_sorted``, and ``n``, the number of pairs they were computed from.
    """
    first, second = _flat_pair(a, b)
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


def _median_of_finite(values) -> float:
    """The median of the finite entries of *values*, NaN where there is none."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else np.nan


def _agreement(mine: np.ndarray, theirs: np.ndarray) -> dict:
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
    x, y = _paired_along(x, y, dim, ("x", "y"))
    if y.dims != (dim,):
        raise ValueError(f"`y` runs along {list(y.dims)}; a reference runs along {dim!r} alone.")
    rows = np.asarray(x.transpose(..., dim).values, dtype=float).reshape(-1, y.sizes[dim])
    reference = np.asarray(y.values, dtype=float)
    each = {method: [_coefficient(row, reference, method)[0] for row in rows] for method in CORRELATIONS}
    mine, theirs = rows.ravel(), np.broadcast_to(reference, rows.shape).ravel()
    keep = np.isfinite(mine) & np.isfinite(theirs)
    mine, theirs = mine[keep], theirs[keep]
    return {
        **_agreement(mine, theirs),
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
    x = _along(_along(x, dim, "x"), along, "x")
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


def two_sample_ks(x, y, alpha: float = 0.05) -> dict:
    """The two-sample Kolmogorov-Smirnov test of whether *x* and *y* are drawn from one distribution, with the statistic's critical value at level *alpha*.

    Every finite entry of each input is one draw, whatever its dimensions. The statistic is the largest distance between the two empirical distribution functions and the p value is :func:`scipy.stats.ks_2samp`'s two-sided one at its defaults, exact for small samples. The critical value is the asymptotic one, ``sqrt(-ln(alpha / 2) / 2) * sqrt((n + m) / (n m))`` for samples of n and m draws, which a statistic above rejects the hypothesis at level *alpha*; it treats the draws of a sample as independent. A sample without a finite entry is refused.

    Returns:
        ``statistic``, ``p`` and ``critical``, and the sample sizes ``n`` (of *x*) and ``m`` (of *y*).
    """
    from scipy import stats

    first, second = (np.asarray(sample, dtype=float).ravel() for sample in (x, y))
    first, second = first[np.isfinite(first)], second[np.isfinite(second)]
    for key, sample in (("x", first), ("y", second)):
        if not sample.size:
            raise ValueError(f"`{key}` has no finite entry, so it is no sample.")
    test = stats.ks_2samp(first, second)
    n, m = first.size, second.size
    return {
        "statistic": float(test.statistic),
        "p": float(test.pvalue),
        "critical": float(np.sqrt(-0.5 * np.log(alpha / 2)) * np.sqrt((n + m) / (n * m))),
        "n": int(n),
        "m": int(m),
    }


def chi_square_quantile(p, dof):
    """The value below which a chi-square variable of *dof* degrees of freedom falls with probability *p*, :func:`scipy.stats.chi2.ppf`, labelled as its inputs are."""
    import xarray as xr
    from scipy import stats

    return xr.apply_ufunc(stats.chi2.ppf, p, dof)


def _grid_steps(a: float, b: float, grid: np.ndarray) -> float:
    """How many steps of the sorted coordinates *grid* lie between its coordinates *a* and *b*: the difference of their positions in *grid*, a whole number, where *grid* is evenly spaced, the coordinates ``linspace`` gives over its span to the tolerance within which two labels of its dtype name one entry (:func:`tvbo.codegen.dims.same_labels`), so a grid whose spacings differ by roundoff, in float64 or float32, counts as even; the distance between them in its mean spacing otherwise."""
    from tvbo.codegen.dims import same_labels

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
        **_agreement(mine, theirs),
        "argmin_steps": float(np.nanmax(steps)),
        "n": int(keep.sum()),
        "n_outside": int((cells & ~keep).sum()),
    }


def kernel_density(values, dim: str, n_points: int, cut: float, bandwidth="scott"):
    """The Gaussian kernel density of the finite values along *dim*, one per element of every other dimension, all on one shared axis.

    Each density is :class:`scipy.stats.gaussian_kde` of its own sample with the bandwidth rule *bandwidth* as that class reads it (``scott``, ``silverman`` or a number), and has unit area. The axis has *n_points* equally spaced values and reaches *cut* times the widest kernel's standard deviation beyond the smallest and the largest value of any sample, so samples of different spread and size, ragged ones padded with NaN, share it. A sample of fewer than two distinct finite values has no kernel estimate and is refused.

    Returns:
        The densities on the other dimensions of *values* and a last dimension ``grid``, whose coordinate holds the axis values.
    """
    import xarray as xr
    from scipy import stats

    values = _along(values, dim, "values")
    others = [d for d in values.dims if d != dim]
    rows = np.asarray(values.transpose(*others, dim).values, dtype=float)
    samples = [row[np.isfinite(row)] for row in rows.reshape(-1, rows.shape[-1])]
    for at, sample in zip(np.ndindex(*rows.shape[:-1]), samples, strict=True):
        if np.unique(sample).size < 2:
            raise ValueError(
                f"`values` at {dict(zip(others, at, strict=True))} holds {np.unique(sample).size} distinct finite values along {dim!r}; a kernel density needs two or more."
            )
    kernels = [stats.gaussian_kde(sample, bw_method=bandwidth) for sample in samples]
    reach = float(cut) * max(float(np.sqrt(k.covariance[0, 0])) for k in kernels)
    pooled = np.concatenate(samples)
    grid = np.linspace(pooled.min() - reach, pooled.max() + reach, int(n_points))
    density = np.stack([k(grid) for k in kernels]).reshape(*rows.shape[:-1], grid.size)
    return xr.DataArray(density, dims=[*others, "grid"], coords={**_kept_coords(values, others), "grid": grid})


def _kept_coords(values, others: list) -> dict:
    """The coordinates of *values* that lie on its axes *others* alone, which an output kept on those axes carries."""
    return {name: c for name, c in values.coords.items() if c.dims and set(c.dims) <= set(others)}


def _entry(values, dims: list, at: tuple) -> dict:
    """The entry *at*, positions along *dims* of *values*, by the label each axis gives it, or by position along an axis without labels, as a refusal names it."""
    return {d: values[d].values[i].item() if d in values.indexes else i for d, i in zip(dims, at, strict=True)}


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


def shared_grid_median(values, times, dim: str, across: str, n_points: int) -> dict:
    """The median over the series along *across* of *values*, each series its entries along *dim* recorded at its *times*, on one grid of *n_points* times that every series covers.

    A series is its finite records, the entries along *dim* where both its value and its time are finite, so a repetition that recorded fewer points, NaN behind its last record as a gather of whole-run cells pads it, is read at its own length. The grid runs, equally spaced, from the latest first time to the earliest last time over the series, where every series has a value; each series is interpolated linearly onto it (:func:`numpy.interp`) and the median is taken across the series. *times* runs along *dim* and *across* as *values* does, and every further axis of either, such as a fitting method, is kept with its labels, with a grid of its own for each of its entries. Refused, naming the series: one of fewer than two finite records, one whose times do not increase, and series that share no stretch of time.

    Returns:
        ``median`` and ``times``, its grid, on the other axes and a last axis ``point``.
    """
    import xarray as xr

    values, times = (_along(_along(a, dim, key), across, key) for a, key in ((values, "values"), (times, "times")))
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
                    f"the series at {_entry(values, [*others, across], (*at, s))} holds {ts.size} finite record(s) along {dim!r}; a series to interpolate needs two or more."
                )
            if np.any(np.diff(ts) <= 0):
                raise ValueError(
                    f"the times of the series at {_entry(values, [*others, across], (*at, s))} do not increase along {dim!r}, so it cannot be interpolated onto a grid of times."
                )
            series.append((ts, vs))
        start, stop = max(ts[0] for ts, _ in series), min(ts[-1] for ts, _ in series)
        if start >= stop:
            raise ValueError(
                f"the series at {_entry(values, others, at)} share no stretch of time: the latest first time {start!r} is not before the earliest last time {stop!r}."
            )
        grid[at] = np.linspace(start, stop, n)
        median[at] = np.median([np.interp(grid[at], ts, vs) for ts, vs in series], axis=0)
    coords = _kept_coords(values, others)
    return {
        "median": xr.DataArray(median, dims=[*others, "point"], coords=coords),
        "times": xr.DataArray(grid, dims=[*others, "point"], coords=coords),
    }


def _hull_breaks(x: np.ndarray, start: int, stop: int, step: int) -> list:
    """For each index ``j`` from *start* to *stop* by *step* of the sorted sample *x*, 1-based, the index ``m[j]`` back towards *start* that ``j`` joins on the convex minorant (``step`` 1) or the concave majorant (``step`` -1) of the empirical distribution function, as Hartigan and Hartigan (1985) build them; index 0 is unused."""
    m = [0] * (x.size + 1)
    m[start] = start
    for j in range(start + step, stop + step, step):
        m[j] = j - step
        while m[j] != start and (x[j] - x[m[j]]) * (m[j] - m[m[j]]) >= (x[m[j]] - x[m[m[j]]]) * (j - m[j]):
            m[j] = m[m[j]]
    return m


def _dip(sample: np.ndarray) -> float:
    """Hartigan's dip of the sorted *sample*: the largest distance between its empirical distribution function and the unimodal distribution function closest to it, computed by alternating the greatest convex minorant and the least concave majorant of the empirical distribution function over a shrinking modal interval, as Hartigan and Hartigan (1985) define it, and at least ``1 / (2 n)``."""
    n = sample.size
    if n < 2 or sample[0] == sample[-1]:
        return 0.5 / n
    x = np.concatenate([[np.nan], sample])
    mn, mj = _hull_breaks(x, 1, n, 1), _hull_breaks(x, n, 1, -1)
    low, high, dip = 1, n, 1.0
    while True:
        gcm, lcm = [high], [low]
        while gcm[-1] > low:
            gcm.append(mn[gcm[-1]])
        while lcm[-1] < high:
            lcm.append(mj[lcm[-1]])
        gcm, lcm = [0, *gcm], [0, *lcm]
        ig, ih = l_gcm, l_lcm = len(gcm) - 1, len(lcm) - 1
        ix, iv, d = ig - 1, 2, 0.0
        if l_gcm != 2 or l_lcm != 2:
            while True:
                gx, lv = gcm[ix], lcm[iv]
                if gx > lv:
                    g1 = gcm[ix + 1]
                    dx = (lv - g1 + 1) - (x[lv] - x[g1]) * (gx - g1) / (x[gx] - x[g1])
                    iv += 1
                    if dx >= d:
                        d, ig, ih = dx, ix + 1, iv - 1
                else:
                    l1 = lcm[iv - 1]
                    dx = (x[gx] - x[l1]) * (lv - l1) / (x[lv] - x[l1]) - (gx - l1 - 1)
                    ix -= 1
                    if dx >= d:
                        d, ig, ih = dx, ix + 1, iv
                ix, iv = max(ix, 1), min(iv, l_lcm)
                if gcm[ix] == lcm[iv]:
                    break
        else:
            d = 1.0
        if d < dip:
            break
        dip = max(dip, _side_dip(x, gcm, ig, l_gcm, below=True), _side_dip(x, lcm, ih, l_lcm, below=False))
        if low == gcm[ig] and high == lcm[ih]:
            break
        low, high = gcm[ig], lcm[ih]
    return dip / (2 * n)


def _side_dip(x: np.ndarray, hull: list, first: int, last: int, below: bool) -> float:
    """The largest distance, in counts and at least 1, between the empirical distribution function of the sorted sample *x* and the stretch of its convex minorant (*below*) or concave majorant from break *first* to break *last* of *hull*, as :func:`_dip` reads it."""
    largest = 0.0
    for j in range(first, last):
        lo, hi = (hull[j + 1], hull[j]) if below else (hull[j], hull[j + 1])
        widest = 1.0
        if hi - lo > 1 and x[hi] != x[lo]:
            k = np.arange(lo, hi + 1)
            rise = (x[lo : hi + 1] - x[lo]) * (hi - lo) / (x[hi] - x[lo])
            widest = max(widest, float(np.max((k - lo + 1) - rise if below else rise - (k - lo - 1))))
        largest = max(largest, widest)
    return largest


@functools.lru_cache
def _null_dips(n: int, n_draws: int, seed: int) -> np.ndarray:
    """The dips (:func:`_dip`) of *n_draws* samples of *n* values drawn uniformly on [0, 1) with :func:`numpy.random.default_rng` seeded by *seed*, the null :func:`dip_test` reads a p value from: computed once per *n*, *n_draws* and *seed*, and read-only, since every call shares it."""
    draws = np.sort(np.random.default_rng(seed).random((n_draws, n)), axis=1)
    null = np.array([_dip(draw) for draw in draws])
    null.flags.writeable = False
    return null


def dip_test(values, dim: str, n_draws: int = 2000, seed: int = 0) -> dict:
    """Hartigan's dip test of unimodality of the finite values along *dim* (Hartigan & Hartigan 1985, The Annals of Statistics 13, 70-84), one per entry of every other dimension.

    The dip is the largest distance between the empirical distribution function of a sample and the unimodal distribution function closest to it, at least ``1 / (2 n)`` for a sample of n values (:func:`_dip`). The p value is that of the uniform distribution, the least favourable unimodal one: the share of *n_draws* samples of n values drawn uniformly on [0, 1) with the generator :func:`numpy.random.default_rng` seeded by *seed*, the same draws for every sample of n values, whose dip is at least the sample's. A sample without a finite value is refused, naming it.

    Returns:
        ``dip`` and ``p_value`` on the other dimensions of *values*.
    """
    import xarray as xr

    values = _along(values, dim, "values")
    others = [d for d in values.dims if d != dim]
    rows = np.asarray(values.transpose(*others, dim).values, dtype=float)
    dips, p_values = np.empty(rows.shape[:-1]), np.empty(rows.shape[:-1])
    for at in np.ndindex(*rows.shape[:-1]):
        sample = np.sort(rows[at][np.isfinite(rows[at])])
        if not sample.size:
            raise ValueError(
                f"`values` at {_entry(values, others, at)} holds no finite value along {dim!r}, so it is no sample."
            )
        dips[at] = _dip(sample)
        p_values[at] = float(np.mean(_null_dips(sample.size, int(n_draws), int(seed)) >= dips[at]))
    coords = _kept_coords(values, others)
    return {
        "dip": xr.DataArray(dips, dims=others, coords=coords),
        "p_value": xr.DataArray(p_values, dims=others, coords=coords),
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

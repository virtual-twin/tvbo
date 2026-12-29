"""Histograms, densities and tests of how values are distributed."""

from __future__ import annotations

import functools

import numpy as np

from tvbo.run.analysis.statistics.axes import along_dim, entry, kept_coords, paired


def histogram(values, n_bins: int, lower: float | None = None, upper: float | None = None, where=None) -> dict:
    """How many of *values* fall in each of *n_bins* equal-width bins from *lower* to *upper*, by default the least and the greatest value counted.

    Every finite entry of *values* is counted, whatever its dimensions; with *where*, only the entries whose *where* is true or non-zero. Two labelled arrays are paired by label: along a dimension both label they carry the same labels, in any order, and a label only one of them has is refused; *where* may lack a dimension of *values*, and then marks every entry along it. Two bare arrays, or a labelled and a bare one, are paired by position. A bin is closed below and open above and the last is closed on both sides, as :func:`numpy.histogram` cuts them; a value outside the range is not counted.

    Returns:
        ``count`` on ``bin``, labelled by the centre of each bin, ``center`` on ``bin``, the bins' ``edge`` on ``bin_edge``, their common ``width``, and ``n``, the number of values counted.
    """
    import xarray as xr

    if where is not None and isinstance(values, xr.DataArray) and isinstance(where, xr.DataArray):
        values, where = paired(values, where)
    entries = np.asarray(values, dtype=float)
    keep = np.isfinite(entries)
    if where is not None:
        keep &= np.nan_to_num(np.broadcast_to(np.asarray(where, dtype=float), entries.shape)) != 0
    entries = entries[keep]
    edges = np.linspace(
        float(entries.min() if lower is None else lower), float(entries.max() if upper is None else upper), int(n_bins) + 1
    )
    count, center = np.histogram(entries, bins=edges)[0], 0.5 * (edges[1:] + edges[:-1])
    return {
        "count": xr.DataArray(count, dims=["bin"], coords={"bin": center}),
        "center": xr.DataArray(center, dims=["bin"]),
        "edge": xr.DataArray(edges, dims=["bin_edge"]),
        "width": float(edges[1] - edges[0]),
        "n": int(count.sum()),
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


def kernel_density(values, dim: str, n_points: int, cut: float, bandwidth="scott"):
    """The Gaussian kernel density of the finite values along *dim*, one per element of every other dimension, all on one shared axis.

    Each density is :class:`scipy.stats.gaussian_kde` of its own sample with the bandwidth rule *bandwidth* as that class reads it (``scott``, ``silverman`` or a number), and has unit area. The axis has *n_points* equally spaced values and reaches *cut* times the widest kernel's standard deviation beyond the smallest and the largest value of any sample, so samples of different spread and size, ragged ones padded with NaN, share it. A sample of fewer than two distinct finite values has no kernel estimate and is refused.

    Returns:
        The densities on the other dimensions of *values* and a last dimension ``grid``, whose coordinate holds the axis values.
    """
    import xarray as xr
    from scipy import stats

    values = along_dim(values, dim, "values")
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
    return xr.DataArray(density, dims=[*others, "grid"], coords={**kept_coords(values, others), "grid": grid})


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

    values = along_dim(values, dim, "values")
    others = [d for d in values.dims if d != dim]
    rows = np.asarray(values.transpose(*others, dim).values, dtype=float)
    dips, p_values = np.empty(rows.shape[:-1]), np.empty(rows.shape[:-1])
    for at in np.ndindex(*rows.shape[:-1]):
        sample = np.sort(rows[at][np.isfinite(rows[at])])
        if not sample.size:
            raise ValueError(
                f"`values` at {entry(values, others, at)} holds no finite value along {dim!r}, so it is no sample."
            )
        dips[at] = _dip(sample)
        p_values[at] = float(np.mean(_null_dips(sample.size, int(n_draws), int(seed)) >= dips[at]))
    coords = kept_coords(values, others)
    return {
        "dip": xr.DataArray(dips, dims=others, coords=coords),
        "p_value": xr.DataArray(p_values, dims=others, coords=coords),
    }

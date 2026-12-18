"""Functional connectivity dynamics: the implementations behind the curated functions ``FCDMatrix``, ``FCDDistribution`` and ``LagProfile``.

``FCDMatrix`` and ``FCDDistribution`` are written in ``jax.numpy`` and trace under ``jax.jit`` and ``jax.grad``, since a fit evaluates them inside a differentiated loss. Every integer argument sets the shape of the result, so it is a Python integer fixed before tracing, never a traced value. ``LagProfile`` reads a stored FCD matrix after a run, in NumPy.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def fcd_matrix(bold, window: int, step: int, skip_t: int = 0):
    """The FCD matrix of *bold*, a ``[time, regions]`` series, a labelled one read as its array: the Pearson correlation between the FC of every pair of windows.

    The leading *skip_t* samples are left out, as tvboptim's ``compute_fcd`` and the curated ``FCMatrix`` leave them out. Windows of *window* samples start at the first sample kept and every *step* samples after it while a whole window fits, so a trailing remainder is dropped. Each window's FC is the Pearson correlation matrix of its regions, and is compared through its off-diagonal upper triangle, row by row. The result is ``[n_windows, n_windows]`` with a unit diagonal. A region constant within a window gives that window NaN correlations, which make its whole row and column of the result NaN, and with them a density, a distance and a gradient computed from it; nothing is masked. A series that holds fewer than three windows, which leave no distribution of FCD values to estimate, is refused from its shape, so the check holds under ``jax.jit`` and ``jax.grad``.
    """
    bold = jnp.asarray(bold)[skip_t:]
    n_samples, n_regions = bold.shape
    starts = jnp.arange(0, n_samples - window + 1, step)
    if starts.shape[0] < 3:
        raise ValueError(
            f"{n_samples} samples hold {starts.shape[0]} windows of {window} samples every {step}; an FCD needs at least 3, so give a longer series, a shorter window or a smaller step."
        )
    upper = jnp.triu_indices(n_regions, k=1)

    def window_fc(start):
        return jnp.corrcoef(jax.lax.dynamic_slice_in_dim(bold, start, window, axis=0), rowvar=False)[upper]

    return jnp.corrcoef(jax.vmap(window_fc)(starts))


def fcd_distribution(fcd, lower: float = -0.99, upper: float = 0.99, n_points: int = 100, n_diag: int = 1):
    """The density of the FCD values *n_diag* or more places above the diagonal of *fcd*, a Gaussian kernel density estimate with Scott's bandwidth evaluated at *n_points* equally spaced points from *lower* to *upper* inclusive, rescaled so that its sum times the point spacing is 1. *n_diag* 1 leaves out the diagonal, 2 also the pairs of neighbouring windows."""
    grid = jnp.linspace(lower, upper, n_points)
    values = fcd[jnp.triu_indices(fcd.shape[0], k=n_diag)]
    density = jax.scipy.stats.gaussian_kde(values).evaluate(grid)
    return density / (jnp.sum(density) * (grid[1] - grid[0]))


def lag_profile(fcd, max_lag: int, baseline_fraction: float = 0.0) -> dict:
    """The mean FCD value at each lag between windows, with its standard error, and the baseline the profile settles to at long lags.

    The values at lag k are the finite entries of the k-th diagonal above the main one of *fcd*, a square windows-by-windows matrix, for k from 1 to one less than the number of windows; a window whose row holds no finite value, as that of a region constant within it, is one of them. The standard error is their sample standard deviation (one degree of freedom removed) over the square root of their number, which treats the entries of one diagonal as independent, and is NaN for a diagonal of fewer than two values. The baseline is the mean over the lags above the larger of *max_lag* and *baseline_fraction* times the number of windows, rounded down, that hold at least half as many values as there are windows, each lag weighted by its number of values; a matrix with no such lag is refused.

    Returns:
        ``mean``, ``sem`` and ``n``, the number of values, on ``lag``, whose coordinate holds the lags, ``baseline``, and ``n_windows``, the number of windows.
    """
    import xarray as xr

    matrix = np.asarray(fcd, dtype=float)
    windows = matrix.shape[0]
    lags = np.arange(1, windows)
    diagonals = [d[np.isfinite(d)] for d in (np.diagonal(matrix, lag) for lag in lags)]
    n = np.array([d.size for d in diagonals])
    mean = np.array([d.mean() if d.size else np.nan for d in diagonals])
    sem = np.array([d.std(ddof=1) / np.sqrt(d.size) if d.size > 1 else np.nan for d in diagonals])
    start = max(max_lag, int(baseline_fraction * windows))
    far = (lags > start) & (n >= windows // 2)
    if not far.any():
        raise ValueError(
            f"an FCD matrix of {windows} windows has no lag above {start} holding {windows // 2} or more values, so it has no baseline; give a smaller `max_lag` or `baseline_fraction`."
        )
    coords = {"lag": lags}
    return {
        "mean": xr.DataArray(mean, dims=["lag"], coords=coords),
        "sem": xr.DataArray(sem, dims=["lag"], coords=coords),
        "n": xr.DataArray(n, dims=["lag"], coords=coords),
        "baseline": float(np.average(mean[far], weights=n[far])),
        "n_windows": windows,
    }

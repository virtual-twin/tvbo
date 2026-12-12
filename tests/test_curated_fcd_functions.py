"""The curated functions a fit to functional connectivity dynamics needs, checked against tvboptim's ``tvboptim.observations.observation``.

``FCDMatrix``, ``FCDDistribution``, ``CDFDistance``, ``KolmogorovSmirnovDistance`` and ``FullMatrixFCCorrelation`` are loaded through ``tvbo:functions/<name>`` and evaluated in float64 on random inputs. Each value equals tvboptim's to 1e-12, and so does its gradient under ``jax.grad``, since these are evaluated inside differentiated losses; ``CDFDistance`` is the paper's Eq. 11, the mean over the grid, which is tvboptim's ``wasserstein_1d`` divided by the number of points times the grid spacing.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("tvboptim")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from tvboptim.observations.observation import (  # noqa: E402
    compute_fc,
    compute_fcd,
    fc_corr,
    fcd_distribution,
    ks_distance,
    wasserstein_1d,
)

from tvbo import Function  # noqa: E402

pytestmark = pytest.mark.usefixtures("jax_float64")

TOL = 1e-12
WINDOW, STEP = 30, 4
GRID = np.linspace(-0.99, 0.99, 100)


def _curated(name, fmt="jax"):
    """The recorded callable of ``tvbo:functions/<name>``, or its equation rendered for *fmt*."""
    function = Function.from_string(f"iri: tvbo:functions/{name}")
    return function.resolved_callable or function.to_callable(format=fmt)


@pytest.fixture(scope="module")
def bold(jax_float64):
    """A BOLD-like series, 240 samples of 12 regions, half of them sharing a slow common drive so the windows' FC varies."""
    rng = np.random.default_rng(7)
    drive = np.cumsum(rng.standard_normal(240)) / 10
    x = rng.standard_normal((240, 12))
    x[:, :6] += drive[:, None] * np.sin(np.linspace(0, 6, 240))[:, None]
    return jnp.asarray(x)


@pytest.fixture(scope="module")
def densities(jax_float64):
    rng = np.random.default_rng(3)
    return jnp.asarray(rng.random(100)), jnp.asarray(rng.random(100) ** 3)


def _close(got, want):
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=TOL, atol=TOL)


def test_fcd_matrix_is_tvboptims_compute_fcd(bold):
    got = _curated("FCDMatrix")(bold, WINDOW, STEP)
    _close(got, compute_fcd(bold, WINDOW, STEP)[0])
    assert got.shape == (len(range(0, 240 - WINDOW + 1, STEP)),) * 2


@pytest.mark.parametrize(
    ("n_samples", "n_windows"), [(WINDOW - 1, 0), (WINDOW, 1), (WINDOW + STEP, 2)], ids=["shorter", "one", "two"]
)
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_fcd_matrix_refuses_fewer_than_three_windows(n_samples, n_windows, jit):
    """Fewer than three windows leave no FCD value distribution to estimate, so the series is refused by its shape, under ``jax.jit`` too."""
    fcd_matrix = _curated("FCDMatrix")
    if jit:
        fcd_matrix = jax.jit(fcd_matrix, static_argnums=(1, 2))
    said = f"{n_samples} samples hold {n_windows} windows of {WINDOW} samples every {STEP}; an FCD needs at least 3"
    with pytest.raises(ValueError, match=said):
        fcd_matrix(jnp.ones((n_samples, 4)), WINDOW, STEP)


@pytest.mark.parametrize("skip_t", [0, 17])
def test_fcd_matrix_leaves_out_the_leading_samples_as_tvboptims_skip_t(bold, skip_t):
    """`skip_t` drops the series' leading samples before the first window, as `compute_fcd`'s does; 0, its default, drops none."""
    _close(_curated("FCDMatrix")(bold, WINDOW, STEP, skip_t=skip_t), compute_fcd(bold, WINDOW, STEP, skip_t=skip_t)[0])


def test_three_windows_are_an_fcd(bold):
    assert _curated("FCDMatrix")(bold[: WINDOW + 2 * STEP], WINDOW, STEP).shape == (3, 3)


def test_fcd_distribution_is_tvboptims_default_kde(bold):
    """The default grid of tvboptim is built when its module is imported, at float32 unless float64 was enabled before, so it is passed here as the float64 grid it stands for."""
    fcd = compute_fcd(bold, WINDOW, STEP)[0]
    got = _curated("FCDDistribution")(fcd, -0.99, 0.99, 100)
    _close(got, fcd_distribution(fcd, midpoints=GRID))
    assert abs(float(jnp.sum(got) * (GRID[1] - GRID[0])) - 1.0) < TOL


def test_fcd_distribution_on_another_grid_is_tvboptims_on_that_grid(bold):
    fcd = compute_fcd(bold, WINDOW, STEP)[0]
    _close(_curated("FCDDistribution")(fcd, -0.5, 0.9, 57), fcd_distribution(fcd, midpoints=jnp.linspace(-0.5, 0.9, 57)))


def test_fcd_distribution_leaves_out_the_band_n_diag_wide(bold):
    """With ``n_diag=2`` the values one window apart are left out with the diagonal, as Pille et al. (2026) Source Data 4m does; the density is Scott's Gaussian kernel estimate written out in numpy, and tvboptim's with the same ``n_diag``."""
    fcd = compute_fcd(bold, WINDOW, STEP)[0]
    grid = np.linspace(-1.0, 1.0, 100)
    values = np.asarray(fcd)[np.triu_indices(fcd.shape[0], k=2)]
    variance = np.var(values, ddof=1) * values.size ** (-2 / 5)
    kernel = np.exp(-((grid[:, None] - values[None, :]) ** 2) / (2 * variance)) / np.sqrt(2 * np.pi * variance)
    want = kernel.mean(axis=1)
    want /= want.sum() * (grid[1] - grid[0])
    got = _curated("FCDDistribution")(fcd, -1.0, 1.0, 100, 2)
    _close(got, want)
    _close(got, fcd_distribution(fcd, midpoints=jnp.asarray(grid), n_diag=2))
    assert np.abs(np.asarray(got) - np.asarray(_curated("FCDDistribution")(fcd, -1.0, 1.0, 100))).max() > 1e-3


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
def test_cdf_distance_is_eq_11_and_tvboptims_wasserstein_over_n_dx(fmt, densities):
    p, q = densities
    got = float(_curated("CDFDistance", fmt)(np.asarray(p), np.asarray(q)))
    p_cdf, q_cdf = np.cumsum(p) / np.sum(p), np.cumsum(q) / np.sum(q)
    assert abs(got - np.mean(np.abs(p_cdf - q_cdf))) < TOL
    assert abs(got * GRID.size * float(GRID[1] - GRID[0]) - float(wasserstein_1d(p, q, GRID))) < TOL


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
def test_kolmogorov_smirnov_distance_is_tvboptims_ks_distance(fmt, densities):
    p, q = densities
    assert (
        abs(float(_curated("KolmogorovSmirnovDistance", fmt)(np.asarray(p), np.asarray(q))) - float(ks_distance(p, q))) < TOL
    )


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
def test_full_matrix_fc_correlation_is_tvboptims_fc_corr_on_compute_fc(fmt, bold):
    """Both matrices carry their unit diagonal; the function zeroes it, as ``compute_fc`` does before ``fc_corr`` flattens the whole matrix."""
    other = bold[:, ::-1] + 0.5 * jnp.roll(bold, 3, axis=0)
    fc1, fc2 = np.corrcoef(np.asarray(bold).T), np.corrcoef(np.asarray(other).T)
    got = float(_curated("FullMatrixFCCorrelation", fmt)(fc1, fc2))
    assert abs(got - float(fc_corr(compute_fc(bold), compute_fc(other)))) < TOL
    upper = np.triu_indices(12, 1)
    assert abs(got - np.corrcoef(fc1[upper], fc2[upper])[0, 1]) > 1e-3, "the full matrix is not the upper triangle"


def test_fcd_loss_gradient_is_tvboptims(bold, densities):
    """Eq. 11 between the KDE of a simulated FCD and a target, differentiated with respect to the BOLD series through all three functions."""
    target = densities[1]
    fcd_matrix, distribution, distance = _curated("FCDMatrix"), _curated("FCDDistribution"), _curated("CDFDistance")

    def ours(x):
        return distance(distribution(fcd_matrix(x, WINDOW, STEP), -0.99, 0.99, 100), target)

    def theirs(x):
        loss = wasserstein_1d(fcd_distribution(compute_fcd(x, WINDOW, STEP)[0], midpoints=GRID), target, GRID)
        return loss / (GRID.size * (GRID[1] - GRID[0]))

    got = jax.grad(ours)(bold)
    assert np.all(np.isfinite(np.asarray(got))) and float(jnp.max(jnp.abs(got))) > 0
    _close(got, jax.grad(theirs)(bold))


def test_ks_distance_gradient_is_tvboptims(densities):
    p, q = densities
    got = jax.grad(_curated("KolmogorovSmirnovDistance"))(p, q)
    _close(got, jax.grad(ks_distance)(p, q))


def test_fc_correlation_gradient_is_tvboptims(bold):
    target = compute_fc(bold[:, ::-1])
    got = jax.grad(lambda x: _curated("FullMatrixFCCorrelation")(jnp.corrcoef(x, rowvar=False), target))(bold)
    _close(got, jax.grad(lambda x: fc_corr(compute_fc(x), target))(bold))

"""``SharedGridMedian``, ``DipTest`` and ``GridLocalMinima``, reached through their records in ``tvbo/explore/database/functions/``.

The median of ragged series is taken on the one grid of times every series covers, each series read at its own length; the dip is exact where it is known in closed form, small with a large p value on a uniform sample and large with a small one on two separated modes, and equal to R's diptest, its p value within sampling error; the local minima of a grid are found by its face neighbours, or its corner ones too, with NaN cells never minima and never compared.
"""

import numpy as np
import pytest
import xarray as xr

from tvbo import Function


def _curated(name):
    """The callable ``tvbo:functions/<name>`` records."""
    return Function.from_string(f"iri: tvbo:functions/{name}").resolved_callable


SEED = "execution.random_seed"


def _ragged():
    """Two methods, three seeds each, recorded at 4, 6 and 5 steps of their own times, NaN behind the last record."""
    lengths = [4, 6, 5]
    values = np.full((2, 3, 6), np.nan)
    times = np.full((2, 3, 6), np.nan)
    for m in range(2):
        for s, n in enumerate(lengths):
            times[m, s, :n] = (s + 1) * 0.5 + np.arange(n) * (1.0 + 0.25 * s)
            values[m, s, :n] = (m + 1) * 10.0 - times[m, s, :n] + s
    coords = {"method": ["gradient", "fic"], SEED: [0, 1, 2]}
    dims = ["method", SEED, "step"]
    return xr.DataArray(values, dims=dims, coords=coords), xr.DataArray(times, dims=dims, coords=coords)


def test_the_median_of_ragged_series_is_taken_on_the_grid_every_series_covers():
    values, times = _ragged()
    out = _curated("SharedGridMedian")(values, times, "step", SEED, 7)
    assert out["median"].dims == out["times"].dims == ("method", "point")
    assert out["median"]["method"].values.tolist() == ["gradient", "fic"]
    for m in range(2):
        t, v = times.isel(method=m).values, values.isel(method=m).values
        series = [(row_t[np.isfinite(row_t)], row_v[np.isfinite(row_v)]) for row_t, row_v in zip(t, v, strict=True)]
        grid = np.linspace(max(s[0][0] for s in series), min(s[0][-1] for s in series), 7)
        np.testing.assert_allclose(out["times"].isel(method=m).values, grid)
        want = np.median([np.interp(grid, st, sv) for st, sv in series], axis=0)
        np.testing.assert_allclose(out["median"].isel(method=m).values, want)


@pytest.mark.parametrize(
    "spoil, said",
    [
        (
            lambda v, t: v.__setitem__((0, 1, slice(1, None)), np.nan),
            r"series at \{'method': 'gradient', 'execution.random_seed': 1\} holds 1 finite record",
        ),
        (
            lambda v, t: t.__setitem__((1, 2, 3), 0.0),
            r"times of the series at \{'method': 'fic', 'execution.random_seed': 2\} do not increase",
        ),
        (
            lambda v, t: t.__setitem__((0, 0, slice(None)), t[0, 0] + 100.0),
            r"series at \{'method': 'gradient'\} share no stretch of time",
        ),
    ],
    ids=["one-record", "not-increasing", "disjoint"],
)
def test_a_series_that_gives_no_median_is_refused_naming_it(spoil, said):
    values, times = _ragged()
    v, t = values.values.copy(), times.values.copy()
    spoil(v, t)
    with pytest.raises(ValueError, match=said):
        _curated("SharedGridMedian")(values.copy(data=v), times.copy(data=t), "step", SEED, 7)


@pytest.mark.parametrize("n", [1, 5, 20, 101])
def test_the_dip_of_evenly_spaced_values_is_its_least_value(n):
    """Evenly spaced values are a uniform sample as closely as n values can be, at 1 / (2 n) from the uniform distribution function."""
    out = _curated("DipTest")(np.linspace(0.0, 1.0, n), "draw", n_draws=50)
    assert float(out["dip"]) == pytest.approx(0.5 / n, rel=1e-12)


def test_the_dip_of_two_equal_point_masses_is_one_quarter_the_largest_dip():
    out = _curated("DipTest")(np.r_[np.zeros(10), np.ones(10)], "draw", n_draws=50)
    assert float(out["dip"]) == pytest.approx(0.25, rel=1e-12)


def test_a_uniform_sample_has_a_small_dip_and_two_separated_modes_a_large_one():
    rng = np.random.default_rng(7)
    samples = xr.DataArray(
        np.stack([rng.random(100), np.r_[rng.normal(0.0, 1.0, 50), rng.normal(6.0, 1.0, 50)]]),
        dims=["kind", "draw"],
        coords={"kind": ["uniform", "bimodal"]},
    )
    out = _curated("DipTest")(samples, "draw", n_draws=500, seed=3)
    assert out["dip"].dims == ("kind",) and out["dip"]["kind"].values.tolist() == ["uniform", "bimodal"]
    assert out["dip"].sel(kind="uniform") < 0.05 and out["p_value"].sel(kind="uniform") > 0.5
    assert out["dip"].sel(kind="bimodal") > 0.08 and out["p_value"].sel(kind="bimodal") < 0.05
    again = _curated("DipTest")(samples, "draw", n_draws=500, seed=3)
    xr.testing.assert_identical(out["p_value"], again["p_value"])


GOLDEN_RATIO_CONJUGATE = 0.6180339887498949
N_DRAWS, R_DRAWS = 2000, 100_000
R_DIPTEST = {
    "four": ([0.0, 0.1, 0.9, 1.0], 0.22222222222222221, 0.02152),
    "seven": ([0.0, 0.05, 0.1, 0.5, 0.9, 0.95, 1.0], 0.18253968253968253, 0.0119),
    "golden_12": ((np.arange(12) + 1) * GOLDEN_RATIO_CONJUGATE % 1, 0.053824836145801837, 0.99686),
    "sine_40": (np.sin(np.arange(40) * 1.7), 0.062782261106367282, 0.24807),
    "ties_50": (np.round(np.sin(np.arange(50) * 0.9) * 4), 0.096666666666666665, 0.00063),
    "two_modes_60": (np.r_[np.sqrt(np.arange(30)), 7 + np.sqrt(np.arange(30))], 0.095865589417797589, 9e-05),
    "three_modes_99": (
        np.r_[np.cos(np.arange(33)), 4 + np.cos(np.arange(33)), 8 + np.cos(np.arange(33))],
        0.083334965566875002,
        1e-05,
    ),
    "skewed_101": (np.exp(2 * np.sin(np.arange(101) * 2.3)), 0.032688498670789663, 0.64282),
    "heavy_tails_500": (np.tan(((np.arange(500) + 1) * GOLDEN_RATIO_CONJUGATE % 1 - 0.5) * 3.0), 0.0021208675194157702, 1.0),
}
"""Each sample, its dip and its p value by R's diptest 0.77.2, as ``tests/reference_data/diptest_references.R`` prints them: the sample rounded to 12 decimals, so that no platform's last bit of ``sin`` or ``tan`` reaches the dip, then ``dip(x)`` and ``dip.test(x, simulate.p.value = TRUE, B = 100000)$p.value``, the share of R_DRAWS uniform samples whose dip is at least the sample's, as ``DipTest`` counts it."""


@pytest.mark.parametrize("name", list(R_DIPTEST))
def test_the_dip_and_its_p_value_match_r_diptest(name):
    """The dip to rounding, and the p value of N_DRAWS draws within four standard errors of the two shares' difference, plus one draw's share, of R's from R_DRAWS."""
    sample, dip, p_value = R_DIPTEST[name]
    out = _curated("DipTest")(np.round(sample, 12), "draw", n_draws=N_DRAWS)
    assert float(out["dip"]) == pytest.approx(dip, rel=1e-12)
    spread = 4 * np.sqrt(p_value * (1 - p_value) * (1 / N_DRAWS + 1 / R_DRAWS)) + 1 / N_DRAWS
    assert float(out["p_value"]) == pytest.approx(p_value, abs=spread)


def test_a_sample_without_a_finite_value_is_refused_naming_it():
    samples = xr.DataArray([[1.0, 2.0], [np.nan, np.nan]], dims=["fit", "draw"], coords={"fit": ["a", "b"]})
    with pytest.raises(ValueError, match=r"`values` at \{'fit': 'b'\} holds no finite value along 'draw'"):
        _curated("DipTest")(samples, "draw", n_draws=10)


def _grid(values, g=None, w=None):
    g = np.arange(values.shape[0], dtype=float) if g is None else g
    w = np.arange(values.shape[1], dtype=float) if w is None else w
    return xr.DataArray(values, dims=["G", "w"], coords={"G": g, "w": w})


def test_a_paraboloid_has_one_minimum_at_its_vertex():
    g, w = np.linspace(-1.0, 1.0, 11), np.linspace(0.0, 2.0, 9)
    out = _curated("GridLocalMinima")(_grid((g[:, None] - 0.4) ** 2 + (w[None, :] - 1.25) ** 2, g, w))
    assert out["count"] == 1
    np.testing.assert_allclose(out["coordinates"].values, [[0.4, 1.25]])
    assert out["coordinates"]["axis"].values.tolist() == ["G", "w"]


def test_two_separated_wells_have_a_minimum_at_each_bottom_the_lower_first():
    g, w = np.arange(12.0), np.arange(8.0)
    wells = np.minimum((g[:, None] - 2) ** 2 + (w[None, :] - 2) ** 2, 1.0 + (g[:, None] - 9) ** 2 + (w[None, :] - 5) ** 2)
    out = _curated("GridLocalMinima")(_grid(wells, g, w))
    assert out["count"] == 2
    np.testing.assert_array_equal(out["coordinates"].values, [[2.0, 2.0], [9.0, 5.0]])
    np.testing.assert_array_equal(out["value"].values, [0.0, 1.0])


def test_a_plateau_of_equal_cells_holds_no_minimum():
    out = _curated("GridLocalMinima")(_grid(np.full((4, 5), 3.0)))
    assert out["count"] == 0 and out["coordinates"].shape == (0, 2) and out["value"].shape == (0,)


def test_a_diagonal_neighbour_counts_only_with_corners():
    grid = np.full((3, 3), 5.0)
    grid[0, 0], grid[1, 1] = 1.0, 2.0
    assert _curated("GridLocalMinima")(_grid(grid))["count"] == 2
    out = _curated("GridLocalMinima")(_grid(grid), corners=True)
    assert out["count"] == 1 and out["coordinates"].values.tolist() == [[0.0, 0.0]]


def test_a_nan_cell_is_never_a_minimum_nor_compared_with():
    grid = np.full((3, 3), 5.0)
    grid[1, 1], grid[1, 2] = np.nan, 4.0
    out = _curated("GridLocalMinima")(_grid(grid))
    assert out["count"] == 1 and out["coordinates"].values.tolist() == [[1.0, 2.0]]


def test_a_grid_of_one_axis_or_without_numeric_coordinates_is_refused():
    with pytest.raises(ValueError, match=r"a grid has two or more axes"):
        _curated("GridLocalMinima")(xr.DataArray([1.0, 0.0, 1.0], dims=["G"], coords={"G": [0.0, 1.0, 2.0]}))
    with pytest.raises(ValueError, match=r"no numbers as coordinates along 'w'"):
        _curated("GridLocalMinima")(xr.DataArray(np.zeros((2, 2)), dims=["G", "w"], coords={"G": [0.0, 1.0], "w": ["a", "b"]}))

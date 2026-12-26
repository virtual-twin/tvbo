"""The curated functions that set a reproduced array beside a reference one, and the selections and summaries a replication reads them through, each reached through its record as a study reaches it.

``ArrayDifference``, ``PairedAgreement``, ``PairwiseCorrelation``, ``TwoSampleKS``, ``ChiSquareQuantile``, ``GridAgreement``, ``KernelDensity``, ``TableToArray``, ``Rank``, ``LagProfile``, ``AtOptimum`` under ``direction: median``, the equations ``LogLogSlope`` and ``Wasserstein1D``, and the eight candidate FCD losses (``CDFDistance``, ``CDFSumDistance``, ``Wasserstein1D``, ``KolmogorovSmirnovDistance``, ``CumulativeSumDistance``, ``AbsoluteDistance``, ``SquaredDistance``, ``RootMeanSquareDistance``) are each checked on the inputs of the study tests they were taken from (the Pille2026 replication's ``code/tests``) and against an independent reference: scipy, numpy, or a case worked by hand.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.interpolate
import scipy.stats
import xarray as xr

from tvbo import Function
from tvbo.run.analysis import analysis_io
from tvbo.specify.datamodel import Analysis

from .test_curated_functions import FORMATS
from .test_curated_functions import _curated as _rendered
from .test_curated_statistics import _curated, _seed


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ------------------------------------------------------------------ the difference of two arrays


def test_array_difference_reports_the_positional_and_the_sorted_difference():
    ours = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=["node_i", "node_j"])
    same = _curated("ArrayDifference")(ours, ours.copy())
    assert same == {"max_abs": 0.0, "rms": 0.0, "max_abs_sorted": 0.0, "n": 6}
    permuted = _curated("ArrayDifference")(ours, ours.copy(data=ours.values[::-1]))
    assert permuted["max_abs"] == 3.0 and permuted["max_abs_sorted"] == 0.0 and permuted["rms"] == pytest.approx(3.0)


def test_array_difference_sets_every_repetition_beside_the_reference_and_skips_non_finite_pairs():
    """The diagonal a weight decay leaves, read on two repetitions: max_abs 1e-3 over 8 pairs; and a hand-worked case with one NaN, whose kept values 1, 2, 4 and 4.5, 2, 1 differ by 3.5 at most in place and by 0.5 at most sorted."""
    matrix = np.full((4, 4), 0.3) + np.eye(4) * 0.69
    stacked = xr.DataArray(np.stack([np.diag(matrix), np.diag(matrix) + 1e-3]), dims=["repetition", "node"])
    out = _curated("ArrayDifference")(stacked, xr.DataArray(np.diag(matrix), dims=["node"]))
    assert out["n"] == 8 and out["max_abs"] == pytest.approx(1e-3) and out["rms"] == pytest.approx(1e-3 / np.sqrt(2))
    worked = _curated("ArrayDifference")(np.array([1.0, 2.0, np.nan, 4.0]), np.array([4.5, 2.0, 3.0, 1.0]))
    assert worked == {"max_abs": 3.5, "rms": pytest.approx(np.sqrt((3.5**2 + 3.0**2) / 3)), "max_abs_sorted": 0.5, "n": 3}


def test_array_difference_refuses_labelled_arrays_that_share_no_dimension_or_labels():
    fn = _curated("ArrayDifference")
    with pytest.raises(ValueError, match="share none"):
        fn(xr.DataArray(np.ones(3), dims=["node"]), xr.DataArray(np.ones(3), dims=["region"]))
    with pytest.raises(ValueError, match="cannot align"):
        fn(
            xr.DataArray(np.ones(2), dims=["node"], coords={"node": ["a", "b"]}),
            xr.DataArray(np.ones(2), dims=["node"], coords={"node": ["b", "a"]}),
        )
    with pytest.raises(ValueError, match="no pair"):
        fn(np.array([np.nan]), np.array([1.0]))


# ------------------------------------------------------------------ agreement with a reference over the same units


def test_paired_agreement_pairs_every_repetition_with_the_reference():
    f = np.linspace(7, 11, 30)
    stacked = xr.DataArray(np.stack([f + 0.1, f - 0.1]), dims=["repetition", "node"])
    out = _curated("PairedAgreement")(stacked, xr.DataArray(f, dims=["node"]), dim="node")
    assert out["n"] == 60 and out["rms"] == pytest.approx(0.1) and out["pearson"] > 0.99


def test_paired_agreement_pools_the_repetitions_and_reports_the_median_of_each(rng):
    f = np.linspace(7, 11, 40)
    runs = np.stack([f, f[::-1], f + rng.normal(0, 0.01, f.size)])
    out = _curated("PairedAgreement")(xr.DataArray(runs, dims=["repetition", "node"]), f, dim="node")
    assert out["n"] == 120 and out["spearman_median"] > 0.99 and out["spearman"] < 0.5
    pooled, reference = runs.ravel(), np.tile(f, 3)
    assert out["spearman"] == pytest.approx(scipy.stats.spearmanr(pooled, reference).statistic, abs=1e-12)
    assert out["pearson"] == pytest.approx(scipy.stats.pearsonr(pooled, reference).statistic, abs=1e-12)
    assert out["pearson_median"] == pytest.approx(np.median([scipy.stats.pearsonr(r, f).statistic for r in runs]), abs=1e-12)
    assert out["magnitude_ratio"] == pytest.approx(np.abs(pooled).sum() / np.abs(reference).sum())


def test_paired_agreement_pairs_labelled_units_by_label_and_drops_a_non_finite_pair(rng):
    nodes = [f"r{k}" for k in range(12)]
    x = xr.DataArray(rng.normal(size=12), dims=["node"], coords={"node": nodes})
    y = xr.DataArray(x.values + rng.normal(0, 0.1, 12), dims=["node"], coords={"node": nodes})
    shuffled = y.isel(node=rng.permutation(12))
    x[3] = np.nan
    out = _curated("PairedAgreement")(x, shuffled, dim="node")
    keep = np.isfinite(x.values)
    assert out["n"] == 11 and out["spearman"] == pytest.approx(
        scipy.stats.spearmanr(x.values[keep], y.values[keep]).statistic, abs=1e-12
    )
    assert out["spearman_median"] == out["spearman"]


def test_paired_agreement_medians_pass_over_a_degenerate_slice(rng):
    """Three repetitions, the second constant: its correlations are NaN, and the medians are those of the other two; with every slice constant they are NaN."""
    x = xr.DataArray(rng.standard_normal((3, 8)), dims=["repetition", "node"])
    y = xr.DataArray(rng.standard_normal(8), dims=["node"])
    x[1] = 1.0
    out = _curated("PairedAgreement")(x, y, dim="node")
    others = x.values[[0, 2]]
    assert out["spearman_median"] == pytest.approx(np.median([scipy.stats.spearmanr(r, y.values).statistic for r in others]))
    assert out["pearson_median"] == pytest.approx(np.median([scipy.stats.pearsonr(r, y.values).statistic for r in others]))
    flat = _curated("PairedAgreement")(xr.ones_like(x), y, dim="node")
    assert np.isnan(flat["spearman_median"]) and np.isnan(flat["pearson_median"])


def test_pairwise_correlation_is_one_for_runs_that_order_the_regions_alike(rng):
    base = np.arange(20.0)
    alike = xr.DataArray(np.stack([base * (k + 1) + 5 for k in range(4)]), dims=["repetition", "node"])
    out = _curated("PairwiseCorrelation")(alike, dim="node", along="repetition", method="spearman")
    assert out["r"].dims == ("pair",) and out["r"].size == 6 and np.allclose(out["r"].values, 1.0)
    assert out["r"]["first"].values.tolist() == [0, 0, 0, 1, 1, 2]
    band = _curated("SpreadBand")(out["r"], dim="pair", statistic="median_iqr")
    assert float(band["center"]) == pytest.approx(1.0) and float(np.diff(band["band"].values)[0]) == pytest.approx(0.0)
    unlike = rng.standard_normal((4, 20))
    reference = np.corrcoef(scipy.stats.rankdata(unlike, axis=1))[np.triu_indices(4, 1)]
    got = _curated("PairwiseCorrelation")(
        xr.DataArray(unlike, dims=["run", "node"], coords={"run": list("abcd")}), dim="node", along="run", method="spearman"
    )
    np.testing.assert_allclose(got["r"].values, reference, atol=1e-12)
    assert got["r"]["second"].values.tolist() == ["b", "c", "d", "c", "d", "d"] and got["n"].values.tolist() == [20] * 6


def test_pairwise_correlation_lists_the_pairs_in_label_order(rng):
    """Slices labelled c, a, b give the pairs (a, b), (a, c), (b, c), each with the coefficient the slices sorted by label give."""
    runs = xr.DataArray(rng.standard_normal((3, 10)), dims=["run", "node"], coords={"run": ["c", "a", "b"]})
    out = _curated("PairwiseCorrelation")(runs, dim="node", along="run", method="spearman")
    pairs = list(zip(out["r"]["first"].values.tolist(), out["r"]["second"].values.tolist(), strict=True))
    assert pairs == [("a", "b"), ("a", "c"), ("b", "c")]
    by_label = {k: runs.sel(run=k).values for k in "abc"}
    np.testing.assert_allclose(
        out["r"].values, [scipy.stats.spearmanr(by_label[i], by_label[j]).statistic for i, j in pairs], atol=1e-12
    )


# ------------------------------------------------------------------ two samples


def _ks_statistic(x, y):
    """The two-sample KS statistic by a sorted merge, written without scipy: the largest gap between the two empirical distribution functions over the pooled values."""
    pooled = np.sort(np.concatenate([x, y]))
    return np.abs(
        np.searchsorted(np.sort(x), pooled, side="right") / x.size - np.searchsorted(np.sort(y), pooled, side="right") / y.size
    ).max()


def test_two_sample_ks_separates_a_shifted_sample(rng):
    published = rng.normal(0.7, 0.05, 100)
    same = _curated("TwoSampleKS")(rng.normal(0.7, 0.05, 100), published)
    shifted = _curated("TwoSampleKS")(rng.normal(0.9, 0.05, 100), published)
    assert same["statistic"] <= same["critical"] < shifted["statistic"]
    assert same["critical"] == pytest.approx(np.sqrt(-0.5 * np.log(0.025)) * np.sqrt(2 / 100))


def test_two_sample_ks_is_scipys_over_the_finite_entries_of_any_shape(rng):
    x = rng.normal(size=(3, 20))
    x[0, :4] = np.nan
    y = xr.DataArray(rng.normal(0.3, 1.0, 45), dims=["draw"])
    out = _curated("TwoSampleKS")(xr.DataArray(x, dims=["repetition", "edge"]), y)
    kept = x[np.isfinite(x)]
    reference = scipy.stats.ks_2samp(kept, y.values)
    assert (out["n"], out["m"]) == (56, 45)
    assert (
        out["statistic"]
        == pytest.approx(_ks_statistic(kept, y.values), abs=1e-15)
        == pytest.approx(reference.statistic, abs=1e-15)
    )
    assert out["p"] == reference.pvalue


def test_two_sample_ks_rejects_clipped_weights_against_unclipped_ones(rng):
    """Weights clipped at zero, read off the diagonal of three repetitions, against positive published weights: half the clipped weights are zero, so the statistic passes the critical value."""
    off = ~np.eye(20, dtype=bool)
    published = np.abs(rng.standard_normal((20, 20)))[off]
    clipped = np.clip(rng.standard_normal((3, 20, 20)), 0.0, None)[:, off]
    out = _curated("TwoSampleKS")(clipped, published)
    assert out["n"] == 3 * 380 and out["statistic"] > out["critical"]


def test_chi_square_quantile_is_the_closed_form_at_two_degrees_of_freedom():
    p = xr.DataArray([0.5, 0.95], dims=["level"])
    out = _curated("ChiSquareQuantile")(p, 2)
    assert out.dims == ("level",) and np.allclose(out.values, -2 * np.log(1 - p.values))
    assert float(_curated("ChiSquareQuantile")(0.95, 3)) == pytest.approx(7.814727903251178)


# ------------------------------------------------------------------ a grid beside a reference grid


def _pivot(cells, value):
    """A long table of cells on the grid of its axis columns ``G`` and ``w``, NaN where it lists no cell, as a reference to a column of a sheet reads it."""
    return cells.set_index(["G", "w"])[value].to_xarray()


def test_grid_agreement_reads_the_grid_at_the_reference_cells():
    g, w = np.linspace(0, 1, 21), np.linspace(0, 1, 21)
    ours = xr.DataArray((g[:, None] - 0.3) ** 2 + (w[None, :] - 0.6) ** 2, dims=["G", "w"], coords={"G": g, "w": w})
    cells = pd.DataFrame([(a, b, (a - 0.3) ** 2 + (b - 0.6) ** 2) for a in g[::2] for b in w[::2]], columns=["G", "w", "L"])
    out = _curated("GridAgreement")(ours, _pivot(cells, "L"))
    assert (
        out["spearman"] == pytest.approx(1.0) and out["argmin_steps"] == 0 and out["n"] == len(cells) and out["n_outside"] == 0
    )
    outside = pd.concat([cells, pd.DataFrame({"G": [1.5], "w": [0.5], "L": [1.0]})])
    assert _curated("GridAgreement")(ours, _pivot(outside, "L"))["n_outside"] == 1


def test_grid_agreement_reports_pearson_and_rms_beside_the_rank_correlation():
    g, w = np.linspace(0, 1, 9), np.linspace(0, 1, 9)
    grid = xr.DataArray(np.add.outer(g, 2 * w), dims=["G", "w"], coords={"G": g, "w": w})
    cells = pd.DataFrame({"G": np.repeat(g, 9), "w": np.tile(w, 9)})
    cells["z"] = cells["G"] + 2 * cells["w"] + 0.5
    out = _curated("GridAgreement")(grid, _pivot(cells, "z"))
    assert out["pearson"] == pytest.approx(1.0) and out["rms"] == pytest.approx(0.5) and out["argmin_steps"] == 0.0


def test_grid_agreement_is_scipys_linear_interpolation_and_rank_correlation(rng):
    g, w = np.linspace(0, 1, 11), np.linspace(-1, 1, 7)
    grid = xr.DataArray(rng.normal(size=(11, 7)), dims=["G", "w"], coords={"G": g, "w": w})
    at_g, at_w = np.array([0.05, 0.33, 0.71, 0.9]), np.array([-0.8, 0.1, 0.65])
    reference = xr.DataArray(rng.normal(size=(3, 4)), dims=["w", "G"], coords={"w": at_w, "G": at_g})
    reference[1, 2] = np.nan
    out = _curated("GridAgreement")(grid, reference)
    interpolate = scipy.interpolate.RegularGridInterpolator((g, w), grid.values)
    mesh = np.meshgrid(at_w, at_g, indexing="ij")
    mine = interpolate(np.column_stack([mesh[1].ravel(), mesh[0].ravel()]))
    theirs = reference.values.ravel()
    keep = np.isfinite(theirs)
    assert out["n"] == 11 and out["n_outside"] == 0
    assert out["spearman"] == pytest.approx(scipy.stats.spearmanr(mine[keep], theirs[keep]).statistic, abs=1e-12)
    assert out["rms"] == pytest.approx(np.sqrt(np.mean((mine[keep] - theirs[keep]) ** 2)), abs=1e-12)


def _squared_grid():
    """(p + q)^2 over p = 0 to 3 and q = 0 to 4, smallest at (0, 0)."""
    axes = {"p": np.arange(4.0), "q": np.arange(5.0)}
    return xr.DataArray(np.add.outer(axes["p"], axes["q"]) ** 2, dims=["p", "q"], coords=axes)


def test_grid_agreement_breaks_tied_reference_minima_by_coordinate():
    """A reference with two minima, at (0, 0) and (3, 4): the one with the smaller coordinates counts, where the grid's own minimum lies, whatever the reference's order."""
    grid = _squared_grid()
    tied = xr.ones_like(grid)
    tied[0, 0] = tied[3, 4] = 0.0
    for reference in (tied, tied.transpose("q", "p"), tied.isel(p=slice(None, None, -1), q=slice(None, None, -1))):
        assert _curated("GridAgreement")(grid, reference)["argmin_steps"] == 0.0


def test_grid_agreement_counts_no_steps_along_an_axis_the_reference_does_not_span():
    """A reference on the row p = 1 alone, smallest at q = 4, while the grid on that row is smallest at q = 0: 4 steps along q and none along p, in either order of the axes."""
    grid = _squared_grid()
    row = xr.full_like(grid, np.nan)
    row[1, :] = np.arange(5.0)[::-1]
    assert _curated("GridAgreement")(grid, row)["argmin_steps"] == 4.0
    assert _curated("GridAgreement")(grid, row.transpose("q", "p"))["argmin_steps"] == 4.0


def test_grid_agreement_counts_the_steps_of_a_uniform_grid_as_an_integer():
    """Two minima two cells apart on a 32 x 32 grid built with `linspace`, where the distance over the mean spacing is 2.0000000000000004: the step count is the difference of their positions, 2 exactly; on a grid whose spacing is not uniform it stays the distance over the mean spacing."""
    g, w = np.linspace(0.0, 1.0, 32), np.linspace(0.3, 0.9, 32)
    assert abs(g[9] - g[7]) / np.diff(g).mean() != 2
    grid = xr.DataArray(np.add.outer((g - g[7]) ** 2, (w - w[4]) ** 2), dims=["G", "w"], coords={"G": g, "w": w})
    reference = grid.copy(data=np.add.outer((g - g[9]) ** 2, (w - w[4]) ** 2))
    steps = _curated("GridAgreement")(grid, reference)["argmin_steps"]
    assert steps == 2.0 and type(steps) is float
    uneven = np.array([0.0, 1.0, 3.0, 6.0])
    grid = xr.DataArray(np.add.outer((uneven - 0.0) ** 2, np.zeros(2)), dims=["G", "w"], coords={"G": uneven, "w": [0.0, 1.0]})
    reference = grid.copy(data=np.add.outer((uneven - 3.0) ** 2, np.zeros(2)))
    assert _curated("GridAgreement")(grid, reference)["argmin_steps"] == pytest.approx(3.0 / 2.0)


def test_grid_agreement_counts_the_steps_of_a_float32_grid_as_a_whole_number():
    """A grid stored in float32 on `linspace` axes, whose spacings differ by float32 roundoff and where the distance over the mean spacing is 1.9999999403953552: the axes are evenly spaced to float32's tolerance, so the step count is 2.0 exactly."""
    g, w = np.linspace(0.0, 1.0, 32, dtype=np.float32), np.linspace(0.3, 0.9, 32, dtype=np.float32)
    assert abs(float(g[9]) - float(g[7])) / np.diff(g.astype(float)).mean() != 2
    grid = xr.DataArray(np.add.outer((g - g[7]) ** 2, (w - w[4]) ** 2), dims=["G", "w"], coords={"G": g, "w": w})
    reference = grid.copy(data=np.add.outer((g - g[9]) ** 2, (w - w[4]) ** 2))
    steps = _curated("GridAgreement")(grid, reference)["argmin_steps"]
    assert steps == 2.0 and type(steps) is float


def test_grid_agreement_refuses_a_reference_without_a_cell():
    grid = _squared_grid()
    with pytest.raises(ValueError, match="no finite cell"):
        _curated("GridAgreement")(grid, xr.full_like(grid, np.nan))


# ------------------------------------------------------------------ kernel densities on one axis


def test_kernel_density_integrates_to_one_on_a_shared_axis():
    """The final losses of three strategies, ragged and padded with NaN: the lowest 3 % of a 10 by 10 landscape, two guided starts reduced by their mean, and five random starts."""
    samples = {"exploration": [0.5, 0.51, 0.52], "random": [1.0, 1.2, 2.0, 2.1, 2.2], "refine": [0.5, 0.8]}
    padded = np.full((3, 5), np.nan)
    for row, sample in zip(padded, samples.values(), strict=True):
        row[: len(sample)] = sample
    losses = xr.DataArray(padded, dims=["strategy", "draw"], coords={"strategy": list(samples)})
    density = _curated("KernelDensity")(losses, dim="draw", n_points=400, cut=3.0, bandwidth="scott")
    assert density.dims == ("strategy", "grid") and list(density["strategy"].values) == list(samples)
    assert np.allclose(np.trapezoid(density.values, density["grid"].values, axis=1), 1.0, atol=5e-3)


def test_kernel_density_is_the_sum_of_gaussians_of_scotts_width(rng):
    sample = rng.normal(size=25)
    density = _curated("KernelDensity")(sample, dim="draw", n_points=50, cut=2.0)
    width = sample.std(ddof=1) * sample.size ** (-1 / 5)
    grid = np.linspace(sample.min() - 2 * width, sample.max() + 2 * width, 50)
    by_hand = np.exp(-0.5 * ((grid[:, None] - sample[None, :]) / width) ** 2).sum(1) / (
        sample.size * width * np.sqrt(2 * np.pi)
    )
    np.testing.assert_allclose(density["grid"].values, grid, atol=1e-12)
    np.testing.assert_allclose(density.values, by_hand, rtol=1e-10)
    with pytest.raises(ValueError, match="two or more"):
        _curated("KernelDensity")(np.array([1.0, 1.0, np.nan]), dim="draw", n_points=10, cut=1.0)


# ------------------------------------------------------------------ tables, ranks and the median cell


def test_table_to_array_lays_a_long_table_on_its_key_columns():
    table = pd.DataFrame(
        {
            "model": ["b", "a", "a", "b", "a"],
            "delay": ["with", "with", "without", "without", "none"],
            "ratio": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    cube = _curated("TableToArray")(table, fields=["model", "delay"], value="ratio")
    assert (
        cube.dims == ("model", "delay")
        and cube["model"].values.tolist() == ["a", "b"]
        and cube["delay"].values.tolist() == ["none", "with", "without"]
    )
    np.testing.assert_array_equal(cube.values, [[5.0, 2.0, 3.0], [np.nan, 1.0, 4.0]])
    with pytest.raises(ValueError, match="each combination is one cell"):
        _curated("TableToArray")(pd.concat([table, table.iloc[:1]]), fields=["model", "delay"], value="ratio")


def test_table_to_array_sorts_the_labels_of_one_key():
    for keys in (["b", "a", "c"], [3, 1, 2]):
        table = pd.DataFrame({"k": keys, "v": [0.0, 1.0, 2.0]})
        cube = _curated("TableToArray")(table, fields=["k"], value="v")
        assert cube["k"].values.tolist() == sorted(keys)
        assert cube.values.tolist() == [float(keys.index(k)) for k in sorted(keys)]


def test_rank_gives_ties_the_lowest_rank_and_marks_the_first():
    score = xr.DataArray([0.3, 0.1, 0.3, np.nan, 0.2], dims=["reading"], coords={"reading": list("abcde")})
    out = _curated("Rank")(score)
    assert out["rank"].dims == ("reading",) and np.array_equal(
        out["rank"].values, [3.0, 1.0, 3.0, np.nan, 2.0], equal_nan=True
    )
    assert out["best"].values.tolist() == [False, True, False, False, False]
    np.testing.assert_array_equal(out["rank"].values[[0, 1, 2, 4]], scipy.stats.rankdata([0.3, 0.1, 0.3, 0.2], method="min"))


def test_at_optimum_median_takes_the_lower_middle_of_the_scores():
    """Four repetitions whose final losses are 0.4, 0.1, 0.3 and 0.2: the lower median is 0.2, Exp 33, and the minimum Exp 31."""
    ids = [30, 31, 32, 33]
    losses = xr.DataArray([0.4, 0.1, 0.3, 0.2], dims=["experiment"], coords={"experiment": ids})
    fc = xr.DataArray(
        np.stack([np.full((2, 2), float(i)) for i in ids]), dims=["experiment", "node_i", "node_j"], coords={"experiment": ids}
    )
    out = _curated("AtOptimum")(losses, fc, direction="median")
    assert (
        out["experiment"] == 33
        and float(out["score"]) == 0.2
        and out["value"].dims == ("node_i", "node_j")
        and float(out["value"][0, 0]) == 33.0
    )
    assert _curated("AtOptimum")(losses, fc, direction="min")["experiment"] == 31
    assert ids[np.argsort(losses.values, kind="stable")[(len(ids) - 1) // 2]] == 33


def test_at_optimum_median_orders_ties_by_coordinate_and_ignores_nan():
    """The finite scores in order are 0.2 at k = 3, then 0.5 at k = 1, 2 and 4: of four the lower middle is the second, k = 1, however the cells are listed."""
    score = xr.DataArray([0.5, np.nan, 0.2, 0.5, 0.5], dims=["k"], coords={"k": [4, 0, 3, 1, 2]})
    out = _curated("AtOptimum")(score, score, direction="median")
    assert out["k"] == 1 and float(out["score"]) == 0.5
    reversed_ = score.isel(k=slice(None, None, -1))
    assert _curated("AtOptimum")(reversed_, reversed_, direction="median")["k"] == 1


def test_at_optimum_median_counts_a_diverged_fit():
    """Losses 1, 2, 3 and two diverged to infinity: of the five the lower median is 3, at rep 2, as the maximum is an infinite one."""
    score = xr.DataArray([1.0, 2.0, 3.0, np.inf, np.inf], dims=["rep"], coords={"rep": [0, 1, 2, 3, 4]})
    assert _curated("AtOptimum")(score, score, direction="median")["rep"] == 2
    assert _curated("AtOptimum")(score, score, direction="max")["rep"] == 3


# ------------------------------------------------------------------ the lag profile of an FCD matrix


def test_lag_profile_reads_each_diagonal_and_weights_the_baseline_by_its_count():
    fcd = np.array([[1.0, 0.8, 0.2, 0.1], [0.8, 1.0, 0.6, 0.3], [0.2, 0.6, 1.0, np.nan], [0.1, 0.3, np.nan, 1.0]])
    out = _curated("LagProfile")(xr.DataArray(fcd, dims=["window", "window_j"]), max_lag=1)
    assert out["mean"]["lag"].values.tolist() == [1, 2, 3]
    np.testing.assert_allclose(out["mean"].values, [0.7, 0.25, 0.1])
    assert out["n"].values.tolist() == [2, 2, 1]
    np.testing.assert_allclose(
        out["sem"].values[:2], [np.std([0.8, 0.6], ddof=1) / np.sqrt(2), np.std([0.2, 0.3], ddof=1) / np.sqrt(2)]
    )
    assert np.isnan(out["sem"].values[2])
    assert out["baseline"] == pytest.approx(0.25)
    assert out["n_windows"] == 4
    with pytest.raises(ValueError, match="no baseline"):
        _curated("LagProfile")(fcd, max_lag=3)


def _fcd(rng, windows):
    """A symmetric windows-by-windows matrix of values in [-1, 1] with a unit diagonal."""
    upper = np.triu(rng.uniform(-1.0, 1.0, (windows, windows)), 1)
    return upper + upper.T + np.eye(windows)


def test_lag_profile_keeps_a_last_window_whose_row_holds_no_value(rng):
    """A region constant within the last window makes that window's row and column NaN; it is one of the matrix's windows, not padding, so the profile keeps it, its lags counting no value from it."""
    fcd = _fcd(rng, 10)
    fcd[9, :] = fcd[:, 9] = np.nan
    out = _curated("LagProfile")(fcd, max_lag=2)
    assert out["n_windows"] == 10 and out["mean"]["lag"].values.tolist() == list(range(1, 10))
    assert out["n"].values.tolist() == [8, 7, 6, 5, 4, 3, 2, 1, 0]


def test_lag_profile_counts_a_window_whose_row_holds_no_value_before_the_last(rng):
    """An FCD whose main diagonal and first lag are left out, and one whose window of a constant region made its row and column NaN, still hold every window."""
    fcd = _fcd(rng, 10)
    for k in (-1, 0, 1):
        fcd[np.eye(10, k=k, dtype=bool)] = np.nan
    assert _curated("LagProfile")(fcd, max_lag=2)["n_windows"] == 10
    fcd = _fcd(rng, 10)
    fcd[4, :] = fcd[:, 4] = np.nan
    out = _curated("LagProfile")(fcd, max_lag=2)
    assert out["n_windows"] == 10 and out["n"].sel(lag=1) == 7


def test_lag_profile_baseline_starts_at_a_fraction_of_the_windows_of_the_matrix(rng):
    """The baseline takes the lags above the larger of max_lag and the fraction of the windows rounded down: on 16 windows a quarter is lag 4, and the lags 5 to 8 hold 8 or more values."""
    fcd = _fcd(rng, 16)
    mean, n = np.array([np.diagonal(fcd, k).mean() for k in range(1, 16)]), 16 - np.arange(1, 16)
    out = _curated("LagProfile")(fcd, max_lag=2, baseline_fraction=0.25)
    assert out["baseline"] == pytest.approx(np.average(mean[4:8], weights=n[4:8]), abs=1e-15)
    late = _curated("LagProfile")(fcd, max_lag=6, baseline_fraction=0.25)["baseline"]
    assert late == pytest.approx(np.average(mean[6:8], weights=n[6:8]), abs=1e-15)
    alone = _curated("LagProfile")(fcd, max_lag=2)["baseline"]
    assert alone == pytest.approx(np.average(mean[2:8], weights=n[2:8]), abs=1e-15)


# ------------------------------------------------------------------ the two equations


@pytest.mark.parametrize("fmt", FORMATS)
def test_log_log_slope_is_numpys_polyfit_of_the_logarithms(fmt, rng):
    x = np.array([10.0, 100.0, 200.0, 400.0])
    assert float(_rendered("LogLogSlope", fmt)(x=x, y=3.0 * x**2)) == pytest.approx(2.0, abs=1e-12)
    y = rng.uniform(0.1, 5.0, 4)
    assert float(_rendered("LogLogSlope", fmt)(x=x, y=y)) == pytest.approx(np.polyfit(np.log(x), np.log(y), 1)[0], abs=1e-12)


@pytest.mark.parametrize("fmt", FORMATS)
def test_wasserstein_1d_is_scipys_distance_and_vanishes_for_equal_densities(fmt, rng):
    n, dx = 100, 0.02
    grid = -0.99 + dx * np.arange(n)
    p, q = rng.uniform(0.0, 1.0, n), rng.uniform(0.0, 1.0, n)
    fn = _rendered("Wasserstein1D", fmt)
    assert float(fn(p=p, q=q, dx=dx)) == pytest.approx(scipy.stats.wasserstein_distance(grid, grid, p, q), abs=1e-12)
    assert float(fn(p=p, q=p, dx=dx)) == 0.0
    first, last = np.zeros(n), np.zeros(n)
    first[0], last[-1] = 1 / dx, 1 / dx
    assert float(fn(p=first, q=last, dx=dx)) <= n * dx + 1e-9
    assert float(fn(p=p, q=q, dx=dx)) == pytest.approx(float(_rendered("CDFDistance", fmt)(p=p, q=q)) * n * dx, abs=1e-12)


FCD_LOSSES = {
    "CDFDistance": (lambda p, q, dx: np.abs(np.cumsum(p) / p.sum() - np.cumsum(q) / q.sum()).mean(), lambda n, dx: 1.0),
    "CDFSumDistance": (lambda p, q, dx: np.abs(np.cumsum(p) / p.sum() - np.cumsum(q) / q.sum()).sum(), lambda n, dx: float(n)),
    "Wasserstein1D": (
        lambda p, q, dx: np.abs(np.cumsum(p) / p.sum() - np.cumsum(q) / q.sum()).sum() * dx,
        lambda n, dx: n * dx,
    ),
    "KolmogorovSmirnovDistance": (
        lambda p, q, dx: np.abs(np.cumsum(p) / p.sum() - np.cumsum(q) / q.sum()).max(),
        lambda n, dx: 1.0,
    ),
    "CumulativeSumDistance": (lambda p, q, dx: np.abs(np.cumsum(p) - np.cumsum(q)).mean(), lambda n, dx: 1.0 / dx),
    "AbsoluteDistance": (lambda p, q, dx: np.abs(p - q).sum(), lambda n, dx: 2.0 / dx),
    "SquaredDistance": (lambda p, q, dx: ((p - q) ** 2).sum(), lambda n, dx: 2.0 / dx**2),
    "RootMeanSquareDistance": (lambda p, q, dx: np.sqrt(((p - q) ** 2).mean()), lambda n, dx: np.sqrt(2.0 / n) / dx),
}
"""The eight candidate FCD losses of the Pille2026 replication (``FCD_LOSSES`` in its ``code/pille2026_analysis.py``) under the record each is, as (value for two densities on a grid of spacing dx, largest value for two unit-area densities on n points)."""


def _densities(rng, n, dx):
    """Two unit-area densities on n points of spacing dx, and the two farthest apart: all mass on the first point and all on the last."""
    p, q = rng.uniform(0.0, 1.0, n), rng.uniform(0.0, 1.0, n)
    first, last = np.zeros(n), np.zeros(n)
    first[0], last[-1] = 1 / dx, 1 / dx
    return p / (p.sum() * dx), q / (q.sum() * dx), first, last


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("name", sorted(FCD_LOSSES))
def test_each_fcd_loss_is_the_studys_definition_vanishes_for_equal_densities_and_keeps_its_bound(name, fmt, rng):
    n, dx = 100, 0.02
    p, q, first, last = _densities(rng, n, dx)
    value, bound = FCD_LOSSES[name]
    fn = _rendered(name, fmt)
    kwargs = {"dx": dx} if name == "Wasserstein1D" else {}
    assert float(fn(p=p, q=q, **kwargs)) == pytest.approx(value(p, q, dx), rel=1e-12)
    assert float(fn(p=p, q=p, **kwargs)) == 0.0
    assert float(fn(p=first, q=last, **kwargs)) <= bound(n, dx) * (1 + 1e-12)


def test_the_fcd_losses_relate_as_their_records_state(rng):
    """CDFSumDistance is CDFDistance times n and Wasserstein1D over dx; CumulativeSumDistance is CDFDistance over dx for unit-area densities; RootMeanSquareDistance is the square root of SquaredDistance over n. Worked by hand on four points of spacing 0.5: all mass on the first point against all on the second, (2, 0, 0, 0) against (0, 2, 0, 0), differ by 2 / dx = 4 in AbsoluteDistance and 2 / dx^2 = 8 in SquaredDistance."""
    n, dx = 100, 0.02
    p, q, _, _ = _densities(rng, n, dx)
    loss = {
        name: float(_rendered(name, "numpy")(p=p, q=q, **({"dx": dx} if name == "Wasserstein1D" else {})))
        for name in FCD_LOSSES
    }
    assert loss["CDFSumDistance"] == pytest.approx(loss["CDFDistance"] * n, rel=1e-12)
    assert loss["CDFSumDistance"] == pytest.approx(loss["Wasserstein1D"] / dx, rel=1e-12)
    assert loss["CumulativeSumDistance"] == pytest.approx(loss["CDFDistance"] / dx, rel=1e-12)
    assert loss["RootMeanSquareDistance"] == pytest.approx(np.sqrt(loss["SquaredDistance"] / n), rel=1e-12)
    a, b = np.array([1.0, 0, 0, 0]) / 0.5, np.array([0, 1.0, 0, 0]) / 0.5
    assert float(_rendered("AbsoluteDistance", "numpy")(p=a, q=b)) == pytest.approx(4.0)
    assert float(_rendered("SquaredDistance", "numpy")(p=a, q=b)) == pytest.approx(8.0)


# ------------------------------------------------------------------ reached from an analysis


def test_an_analysis_names_the_difference_and_the_median_selection_by_iri(tmp_path, rng):
    ours = xr.DataArray(rng.normal(size=(5, 5)), dims=["node_i", "node_j"])
    _seed(tmp_path, "ours", ours)
    _seed(tmp_path, "theirs", ours + 0.25)
    arguments = {
        "a": {"used": {"analysis": "ours", "output": "ours"}},
        "b": {"used": {"analysis": "theirs", "output": "theirs"}},
    }
    analysis_io.run_analysis(Analysis(name="identity", iri="tvbo:functions/ArrayDifference", arguments=arguments), tmp_path)
    with xr.open_dataset(analysis_io.container_path("identity", tmp_path), engine="h5netcdf") as stored:
        assert float(stored["observation__max_abs"]) == pytest.approx(0.25) and int(stored["observation__n"]) == 25

    losses = xr.DataArray([0.4, 0.1, 0.3, 0.2], dims=["repetition"], coords={"repetition": [1, 2, 3, 4]})
    _seed(tmp_path, "losses", losses)
    picked = {
        "score": {"used": {"analysis": "losses", "output": "losses"}},
        "value": {"used": {"analysis": "losses", "output": "losses"}},
        "direction": "median",
    }
    analysis_io.run_analysis(Analysis(name="drawn", iri="tvbo:functions/AtOptimum", arguments=picked), tmp_path)
    with xr.open_dataset(analysis_io.container_path("drawn", tmp_path), engine="h5netcdf") as stored:
        assert int(stored["observation__repetition"]) == 4 and float(stored["observation__score"]) == 0.2


def test_every_fcd_loss_runs_as_an_analysis_on_the_same_three_arguments(tmp_path, rng):
    """A search over the eight FCD losses hands each the two densities, and the grid spacing to the losses whose record declares it."""
    n, dx = 50, 0.04
    p, q, _, _ = _densities(rng, n, dx)
    _seed(tmp_path, "ours", xr.DataArray(p, dims=["rho"]))
    _seed(tmp_path, "target", xr.DataArray(q, dims=["rho"]))
    densities = {
        "p": {"used": {"analysis": "ours", "output": "ours"}},
        "q": {"used": {"analysis": "target", "output": "target"}},
    }
    for name, (value, _) in FCD_LOSSES.items():
        declared = Function.from_string(f"iri: tvbo:functions/{name}").arguments
        analysis = Analysis(
            name=name.lower(),
            iri=f"tvbo:functions/{name}",
            execution={"backend": "tvboptim", "precision": "float64"},
            arguments=densities | ({"dx": {"value": dx}} if "dx" in declared else {}),
        )
        analysis_io.run_analysis(analysis, tmp_path)
        with xr.open_dataset(analysis_io.container_path(name.lower(), tmp_path), engine="h5netcdf") as stored:
            assert float(stored[f"observation__{name.lower()}"]) == pytest.approx(value(p, q, dx), rel=1e-12)


def test_an_equation_analysis_names_the_log_log_slope_by_iri(tmp_path):
    n = xr.DataArray([10.0, 100.0, 1000.0], dims=["size"])
    _seed(tmp_path, "size", n)
    _seed(tmp_path, "seconds", 0.5 * n**1.5)
    arguments = {
        "x": {"used": {"analysis": "size", "output": "size"}},
        "y": {"used": {"analysis": "seconds", "output": "seconds"}},
    }
    analysis = Analysis(
        name="slope",
        iri="tvbo:functions/LogLogSlope",
        execution={"backend": "tvboptim", "precision": "float64"},
        arguments=arguments,
    )
    analysis_io.run_analysis(analysis, tmp_path)
    with xr.open_dataset(analysis_io.container_path("slope", tmp_path), engine="h5netcdf") as stored:
        assert float(stored["observation__slope"]) == pytest.approx(1.5, abs=1e-12)

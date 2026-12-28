"""The curated functions over curves and scans in ``tvbo/run/analysis/curves.py``, each reached through its record as a study reaches it.

``CurveDistance``, ``HysteresisScan``, ``ScanAgreement``, ``SpecialPoints``, ``BranchByStability`` and ``ZeroCrossing`` are each checked on the inputs of the study tests they were taken from (the Pille2026 replication's ``code/tests``) and against a case worked by hand.
"""

import numpy as np
import pytest
import xarray as xr

from .test_curated_statistics import _curated


def scan(jump_up, jump_down, n=40, noise=0.0, seed=0):
    """An up-and-down scan over n grid points whose up leg jumps at index *jump_up* and whose down leg falls at *jump_down*."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 0.75, n)
    up = np.where(np.arange(n) >= jump_up, 0.6, 0.04) + 0.1 * x
    down = np.where(np.arange(n) > jump_down, 0.6, 0.04) + 0.1 * x
    values = np.concatenate([up, down[::-1][1:]])
    return np.concatenate([x, x[::-1][1:]]), values + noise * rng.standard_normal(len(values))


# ------------------------------------------------------------------ a reference curve beside a polyline


def test_curve_distance_separates_the_same_curve_from_a_shifted_one():
    """On an evenly sampled parabola the reference points of the curve itself lie within the chord sag, and shifted ones beyond it."""
    t = np.linspace(0, 1, 400)
    on_curve = _curated("CurveDistance")(t, t**2, t[::7], t[::7] ** 2)
    assert on_curve["max_distance"] <= on_curve["chord_sag"]
    shifted = _curated("CurveDistance")(t, t**2, t[::7], t[::7] ** 2 + 0.05)
    assert shifted["max_distance"] > shifted["chord_sag"] and shifted["max_dy"] <= 0.05 + 1e-9


def test_curve_distance_on_a_hand_worked_polyline():
    """The polyline (0, 0), (1, 0), (1, 1) and three reference points spanning one unit on each axis, so the scaled plane is the plane itself: (0.5, 0.5) lies 0.5 from both segments, (0, 1) lies 1 from both ends and is nearest to (0, 0) on the first segment, and (1, 0) is a vertex; a point with a NaN coordinate is left out. The chord sag is the corner's distance from the chord through its neighbours, sqrt(2) / 2."""
    out = _curated("CurveDistance")(
        np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]), np.array([0.5, 0.0, 1.0, np.nan]), np.array([0.5, 1.0, 0.0, 2.0])
    )
    assert (
        out["n"] == 3 and out["max_distance"] == pytest.approx(1.0) and out["rms"] == pytest.approx(np.sqrt((0.25 + 1.0) / 3))
    )
    assert (out["max_dx"], out["max_dy"]) == (pytest.approx(0.0), pytest.approx(1.0))
    assert out["chord_sag"] == pytest.approx(np.sqrt(2) / 2)


def test_curve_distance_chord_sag_is_no_bound_under_uneven_sampling():
    """A unit circle sampled at 0, 0.01 and 1 rad, against reference points on the arc: the middle vertex lies almost on the chord of its neighbours, so the chord sag is small while the arc bulges 0.21 beyond the long segment."""
    theta, ref = np.array([0.0, 0.01, 1.0]), np.linspace(0.0, 1.0, 41)
    out = _curated("CurveDistance")(np.cos(theta), np.sin(theta), np.cos(ref), np.sin(ref))
    scale = np.ptp(np.column_stack([np.cos(ref), np.sin(ref)]), axis=0)
    a, b, c = (np.array([np.cos(t), np.sin(t)]) / scale for t in theta)
    along = np.clip(np.dot(b - a, c - a) / np.dot(c - a, c - a), 0.0, 1.0)
    assert out["chord_sag"] == pytest.approx(np.linalg.norm(b - (a + along * (c - a))))
    assert out["max_distance"] == pytest.approx(0.21, abs=0.01) and out["max_distance"] > 10 * out["chord_sag"]


def test_curve_distance_on_one_segment():
    """The segment (0, 0) to (1, 1) and the reference points (0.2, 0.1) and (0.8, 0.9): scaled by the reference's ranges 0.6 and 0.8, the segment runs along (0.8, 0.6) and both points lie 0.1 from it; one segment has no vertex to bend at."""
    out = _curated("CurveDistance")([0.0, 1.0], [0.0, 1.0], [0.2, 0.8], [0.1, 0.9])
    assert out["max_distance"] == pytest.approx(0.1) and out["rms"] == pytest.approx(0.1) and out["chord_sag"] == 0.0


@pytest.mark.parametrize(
    "x, y, ref_x, ref_y, match",
    [
        ([0, 1, 2], [0, 1, 0], [0.5, 1.5], [0.5, 0.5], "spans no range along y"),
        ([0, 1, 2], [0, 1, 0], [1.0, 1.0], [0.5, 1.0], "spans no range along x"),
        ([0, 1, 2], [0, 1, 0], [0.5, np.nan], [0.5, 1.0], "reference has fewer than two finite points"),
        ([0], [0], [0.5, 1.5], [0.5, 1.0], "curve has fewer than two finite points"),
    ],
)
def test_curve_distance_refuses_a_degenerate_curve_or_reference(x, y, ref_x, ref_y, match):
    with pytest.raises(ValueError, match=match):
        _curated("CurveDistance")(x, y, ref_x, ref_y)


# ------------------------------------------------------------------ an up-and-down scan


def test_hysteresis_scan_puts_the_turning_point_on_the_up_leg():
    x, y = scan(10, 4, n=8)
    legs = _curated("HysteresisScan")(y, x)["legs"]
    assert legs.sizes == {"leg": 2, "x": 8}
    assert np.isfinite(legs.sel(leg="up")).all()
    assert np.isnan(legs.sel(leg="down").values[-1]) and np.isfinite(legs.sel(leg="down").values[:-1]).all()


def test_hysteresis_scan_reads_the_scanned_values_from_the_coordinate():
    x, y = scan(10, 4, n=8)
    stored = xr.DataArray(y, dims=["G"], coords={"G": x})
    xr.testing.assert_identical(_curated("HysteresisScan")(stored)["legs"], _curated("HysteresisScan")(y, x)["legs"])
    with pytest.raises(ValueError, match="`x` is not given"):
        _curated("HysteresisScan")(y)


def test_hysteresis_scan_finds_the_jumps_and_the_interval_between_them():
    x, y = scan(jump_up=30, jump_down=10)
    found = _curated("HysteresisScan")(y, x)
    grid = np.round(np.linspace(0.0, 0.75, 40), 6)
    assert found["jump_up"] == grid[30] and found["jump_down"] == grid[10]
    assert found["hysteresis_lo"] == grid[11] and found["hysteresis_hi"] == grid[29] and found["hysteresis_points"] == 19
    assert found["start_ratio"] == pytest.approx(1.0) and found["roughness"] == pytest.approx(0.0, abs=1e-12)


def _step_scan():
    """The scan of the review: 0 up to 0.6 and 1 from 0.7 on the way up over 0 to 1 in steps of 0.1, and 1 down to 0.4 and 0 from 0.3 on the way back."""
    up = np.linspace(0.0, 1.0, 11)
    down = up[::-1][1:]
    return np.r_[up, down], np.r_[np.where(up < 0.65, 0.0, 1.0), np.where(down > 0.35, 1.0, 0.0)]


def test_hysteresis_scan_finds_a_jump_where_the_branch_drops():
    """The scan turned upside down, 3 - y, drops at 0.7 on the way up and rises at 0.3 on the way back: the jumps are where they are for the scan itself."""
    x, y = _step_scan()
    for values in (y, 3.0 - y):
        found = _curated("HysteresisScan")(values, x)
        assert (found["jump_up"], found["jump_down"]) == (pytest.approx(0.7), pytest.approx(0.3))


def test_hysteresis_scan_reads_each_leg_on_its_own_points():
    """The way back run on a grid 0.05 below the way up, so the legs share no scanned value: the up leg still jumps at 0.7, the down leg at 0.25, the last point below the drop."""
    x, y = _step_scan()
    x = np.r_[x[:11], x[11:] - 0.05]
    found = _curated("HysteresisScan")(y, x)
    assert (found["jump_up"], found["jump_down"]) == (pytest.approx(0.7), pytest.approx(0.25))
    assert found["roughness"] == 0.0


def test_scan_agreement_counts_a_one_step_offset_and_an_early_jump():
    x, y = scan(30, 10, noise=0.002, seed=1)

    def against(jump_up, jump_down, seed):
        sx, sy = scan(jump_up, jump_down, noise=0.002, seed=seed)
        return _curated("ScanAgreement")(xr.DataArray(sy, dims=["G"], coords={"G": sx}), y, ref_x=x)

    near, early = against(31, 10, 2), against(22, 10, 3)
    assert near["jump_up_steps"] == 1 and near["jump_down_steps"] == 0 and near["hysteresis_overlap"]
    assert early["jump_up_steps"] == -8 and near["rms"] < early["rms"] and near["n"] == 79


def test_scan_agreement_roughness_ratio_follows_the_noise():
    x, y = scan(30, 10, noise=0.002, seed=1)
    ratios = []
    for noise in (0.002, 0.02):
        sx, sy = scan(30, 10, noise=noise, seed=5)
        ratios.append(_curated("ScanAgreement")(sy, y, x=sx, ref_x=x)["roughness_ratio"])
    assert 0.5 < ratios[0] < 2 and ratios[1] > 5


def test_scan_agreement_of_a_scan_with_itself_is_exact():
    x, y = scan(30, 10, noise=0.002, seed=1)
    same = _curated("ScanAgreement")(y, y, x=x, ref_x=x)
    assert (same["rms"], same["max_abs"], same["jump_up_steps"], same["jump_down_steps"], same["roughness_ratio"]) == (
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )


def test_scan_agreement_roughness_ratio_of_noise_free_scans():
    """A noise-free step scan has no roughness: beside itself the ratio is 1, and a noisy scan beside it has an infinite ratio."""
    x, y = _step_scan()
    assert _curated("ScanAgreement")(y, y, x=x, ref_x=x)["roughness_ratio"] == 1.0
    noisy = y + 0.01 * np.random.default_rng(0).standard_normal(y.size)
    assert _curated("ScanAgreement")(noisy, y, x=x, ref_x=x)["roughness_ratio"] == np.inf


# ------------------------------------------------------------------ a continuation branch


def test_special_points_keep_one_kind_in_branch_order_and_count_it():
    labels = xr.DataArray(np.array(["endpoint", "fold", "", "FOLD, hopf", "endpoint"]), dims=["step"])
    x, y = xr.DataArray(np.arange(5.0), dims=["step"]), xr.DataArray(10.0 + np.arange(5.0), dims=["step"])
    out = _curated("SpecialPoints")(x, y, labels, "fold")
    assert out["points"].dims == ("point",) and out["count"] == 2
    assert list(out["points"].values) == [11.0, 13.0] and list(out["points"]["x"].values) == [1.0, 3.0]
    assert (
        _curated("SpecialPoints")(x, y, labels, "hopf")["count"] == 1
        and _curated("SpecialPoints")(x[:1], y[:1], labels[:1], "fold")["count"] == 0
    )


def test_branch_by_stability_splits_the_branch_and_joins_the_two_parts():
    stable = xr.DataArray(np.array([1, 1, 0, 0, 1, 1], dtype=np.int8), dims=["step"])
    x, y = xr.DataArray(np.arange(6.0), dims=["step"]), xr.DataArray(np.arange(6.0) ** 2, dims=["step"])
    parts = _curated("BranchByStability")(x, y, stable)
    assert parts.dims == ("stability", "step") and list(parts["x"].values) == list(x.values)
    assert list(np.isfinite(parts.sel(stability="stable").values)) == [True, True, False, False, True, True]
    assert list(np.isfinite(parts.sel(stability="unstable").values)) == [False, True, True, True, True, False]
    assert np.nanmax(np.abs(parts.sel(stability="unstable").values[1:5] - y.values[1:5])) == 0.0


def test_branch_by_stability_leaves_a_step_without_a_flag_out_of_both_rows():
    """A NaN flag says neither stable nor unstable: the step is in neither row, and the unstable row does not reach into it."""
    x, y = np.arange(4.0), 10.0 + np.arange(4.0)
    parts = _curated("BranchByStability")(x, y, np.array([1.0, np.nan, 0.0, 1.0]))
    assert list(np.isfinite(parts.sel(stability="stable").values)) == [True, False, False, True]
    assert list(np.isfinite(parts.sel(stability="unstable").values)) == [False, False, True, True]
    assert np.isnan(_curated("BranchByStability")(x[:3], y[:3], np.array([1.0, np.nan, 1.0])).sel(stability="unstable")).all()


# ------------------------------------------------------------------ a zero crossing


def test_zero_crossing_interpolates_on_the_logarithm():
    """Forward minus reverse memory at 1, 10, 100 and 1000 parameters is -3, -1, 1, 5: the sign changes between 10 and 100, halfway in log, at sqrt(10 * 100)."""
    n, gap = np.array([100.0, 1.0, 1000.0, 10.0, np.nan]), np.array([1.0, -3.0, 5.0, -1.0, 2.0])
    log = _curated("ZeroCrossing")(n, gap, scale="log")
    assert log["crossing"] == pytest.approx(np.sqrt(1000.0)) and log["n"] == 4
    assert _curated("ZeroCrossing")(n, gap)["crossing"] == pytest.approx(55.0)


def test_zero_crossing_is_nan_without_a_rise_from_below():
    assert np.isnan(_curated("ZeroCrossing")([1.0, 2.0], [-1.0, -0.5])["crossing"])
    assert np.isnan(_curated("ZeroCrossing")([1.0, 2.0, 3.0], [0.0, -1.0, 1.0])["crossing"])
    with pytest.raises(ValueError, match="scale must be"):
        _curated("ZeroCrossing")([1.0, 2.0], [-1.0, 1.0], scale="ln")

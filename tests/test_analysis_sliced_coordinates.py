"""A `tvboptim` equation analysis labels each axis of its result with the coordinate values the expression kept along it.

An expression that slices a labelled axis, `slice_from(bold, 0, shape(bold, 0) - 50)` for the last 50 samples, keeps the time stamps of those samples; an axis whose entries left their places (`sort`) keeps none; an elementwise combination keeps a label only where its operands agree on it. The reference is xarray's own selection on the labelled input (`isel`, `diff`).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp
import xarray as xr

pytest.importorskip("jax")

from tvbo.run.analysis.renderers import render_tvboptim
from tvbo.specify.datamodel import Analysis
from tvbo.specify.elaboration.axis_labels import STAND_IN, Unlabelled
from tvbo.specify.elaboration.axis_rules import expression_axes

FLOAT64 = SimpleNamespace(precision="float64", accelerator="auto")


def _analysis(rhs, **slots):
    return SimpleNamespace(
        **{
            "name": "sliced",
            "equation": SimpleNamespace(rhs=rhs),
            "apply_on_dimension": None,
            "aggregate": None,
            "dims": None,
            "callable": None,
            "class_call": None,
            "function": None,
            "procedure": None,
            "execution": FLOAT64,
            **slots,
        }
    )


@pytest.fixture
def bold():
    data = np.random.default_rng(0).random((12, 3))
    return xr.DataArray(data, dims=["time", "node"], coords={"time": 0.72 * np.arange(12), "node": ["L.V1", "R.V1", "L.FG"]})


@pytest.fixture
def w(bold):
    return xr.DataArray(np.array([0.5, 2.0, 3.0]), dims=["node"], coords={"node": bold["node"].values})


def render(rhs, kwargs, **slots):
    return render_tvboptim(_analysis(rhs, **slots), kwargs)


def _assert_labelled_like(got, want):
    assert got.dims == want.dims
    np.testing.assert_allclose(got.values, want.values, rtol=1e-15, atol=1e-15)
    for d in want.dims:
        assert (d in got.coords) == (d in want.coords), d
        if d in want.coords:
            np.testing.assert_array_equal(got[d].values, want[d].values)


@pytest.mark.parametrize(
    ("rhs", "select"),
    [
        ("slice_from(bold, 0, shape(bold, 0) - n)", {"time": slice(-5, None)}),
        ("slice_from(bold, 0, n)", {"time": slice(5, None)}),
        ("bold[-3:]", {"time": slice(-3, None)}),
        ("bold[2:-1, 1:]", {"time": slice(2, -1), "node": slice(1, None)}),
        ("subsample(bold, -5, 2)", {"time": slice(-5, None, 2)}),
        ("slice_axis(bold, 0, 2, 11, 3)", {"time": slice(2, 11, 3)}),
        ("slice_axis(bold, 1, 1, 3)", {"node": slice(1, 3)}),
        ("subsample(bold, 4)", {"time": slice(3, None, 4)}),
        ("subsample(bold, 1, n)", {"time": slice(1, None, 5)}),
        ("abs(slice_from(bold, 0, n))", {"time": slice(5, None)}),
        ("normalize(slice_from(bold, 0, n), 0)", {"time": slice(5, None)}),
    ],
)
def test_a_slice_keeps_the_time_stamps_it_kept(bold, rhs, select):
    got = render(rhs, {"bold": bold, "n": 5})
    assert got.dims == ("time", "node")
    for d in got.dims:
        np.testing.assert_array_equal(got[d].values, bold.isel(select)[d].values)


def test_the_last_samples_of_each_node_keep_their_time_stamps(bold):
    got = render("slice_from(bold, 0, shape(bold, 0) - n)", {"bold": bold, "n": 5}, apply_on_dimension="node")
    xr.testing.assert_identical(got, bold.isel(time=slice(-5, None)).transpose("node", "time"))


@pytest.mark.parametrize(
    ("rhs", "n", "dim"), [("diff(bold, 1, 0)", 1, "time"), ("diff(bold, 2, 0)", 2, "time"), ("diff(bold)", 1, "node")]
)
def test_a_difference_is_labelled_by_the_later_sample_as_xarray_labels_it(bold, rhs, n, dim):
    _assert_labelled_like(render(rhs, {"bold": bold}), bold.diff(dim, n=n))


@pytest.mark.parametrize(
    ("rhs", "dims", "reference"),
    [
        ("sum_axis(slice_from(bold, 0, n), 0)", ["node"], lambda b: b.isel(time=slice(5, None)).sum("time")),
        ("median(slice_from(bold, 0, n), 1)", ["time"], lambda b: b.isel(time=slice(5, None)).median("node")),
        ("median(slice_from(bold, 0, n), time)", ["node"], lambda b: b.isel(time=slice(5, None)).median("time")),
        ("diff(bold, 1, node)", None, lambda b: b.diff("node")),
        ("cumsum(bold, time)", None, lambda b: b.cumsum("time").assign_coords(time=b["time"])),
        ("cumsum(bold, node)", None, lambda b: b.cumsum("node").assign_coords(node=b["node"])),
        ("cumsum(bold[:, 1])", None, lambda b: b[:, 1].cumsum("time").assign_coords(time=b["time"])),
        ("sum_axis(expm1(bold), 0)", None, lambda b: np.expm1(b).sum("time")),
        ("sum_axis(where(isnan(bold), 0, bold), 0)", None, lambda b: b.fillna(0).sum("time")),
    ],
)
def test_a_reduction_drops_its_axis_and_an_axis_may_be_named(bold, rhs, dims, reference):
    _assert_labelled_like(render(rhs, {"bold": bold, "n": 5}, dims=dims), reference(bold))


def test_an_aggregate_keeps_the_sliced_time(bold):
    got = render("slice_from(bold, 0, n)", {"bold": bold, "n": 5}, aggregate=SimpleNamespace(over="node", type="mean"))
    _assert_labelled_like(got, bold.isel(time=slice(5, None)).mean("node"))


def test_a_length_one_time_axis_keeps_its_own_stamp_against_a_node_vector(bold, w):
    b1 = bold.isel(time=[3])
    _assert_labelled_like(render("b1 * w", {"b1": b1, "w": w}), b1 * w)


@pytest.mark.parametrize("rhs", ["bold - b1", "b1 - bold"])
def test_a_length_one_labelled_time_axis_beside_the_full_series_is_refused(bold, rhs):
    """The one stamp labels one sample, which xarray would pair it with; broadcasting it over every stamp would pair it by position."""
    with pytest.raises(ValueError, match=r"the operands label `time` differently"):
        render(rhs, {"bold": bold, "b1": bold.isel(time=[3])})


@pytest.mark.parametrize("rhs", ["bold - squeeze(b1, time)", "squeeze(b1, time) - bold"])
def test_a_sample_squeezed_off_its_time_axis_broadcasts_onto_the_full_series_stamps(bold, rhs):
    b1 = bold.isel(time=[3])
    sign = 1.0 if rhs.startswith("bold") else -1.0
    want = sign * (bold - b1.isel(time=0, drop=True)).transpose("time", "node")
    _assert_labelled_like(render(rhs, {"bold": bold, "b1": b1}), want)


@pytest.mark.parametrize("rhs", ["sort(bold, 0)", "abs(sort(bold, 0))", "clip(sort(bold, 0), 0, 1)", "sort(bold, 0) - bold"])
def test_a_sorted_axis_keeps_no_coordinate_whatever_wraps_it(bold, rhs):
    got = render(rhs, {"bold": bold})
    assert "time" not in got.coords
    np.testing.assert_array_equal(got["node"].values, bold["node"].values)


def test_a_sorted_step_of_a_procedure_does_not_borrow_another_arguments_labels(bold):
    analysis = Analysis(
        name="sorted_gap",
        execution={"backend": "tvboptim", "precision": "float64"},
        procedure={
            "steps": {"s": {"equation": {"rhs": "sort(bold, 0)"}}},
            "output": {"gap": {"equation": {"rhs": "s - bold"}}},
        },
    )
    gap = render_tvboptim(analysis, {"bold": bold})["gap"]
    np.testing.assert_allclose(gap.values, np.sort(bold.values, axis=0) - bold.values, rtol=0, atol=1e-15)
    assert "time" not in gap.coords


def test_an_argument_axis_without_a_coordinate_does_not_take_another_arguments_labels(bold):
    bare = xr.DataArray(bold.values, dims=["time", "node"])
    got = render("bold + bare", {"bold": bold, "bare": bare})
    assert "time" not in got.coords and "node" not in got.coords


def test_an_unfollowed_primitive_after_a_slice_leaves_the_sliced_axis_unlabelled(bold):
    got = render(
        "strided_convolve(slice_from(bold, 0, n), k, 2)", {"bold": bold, "k": np.ones(3) / 3, "n": 2}, dims=["time", "node"]
    )
    assert "time" not in got.coords


def test_the_correlation_of_the_nodes_is_labelled_by_the_nodes_on_both_axes(bold):
    got = render("corrcoef(transpose(bold))", {"bold": bold}, dims=["node_i", "node_j"])
    np.testing.assert_allclose(got.values, np.corrcoef(bold.values, rowvar=False), rtol=1e-14)
    for d in ("node_i", "node_j"):
        np.testing.assert_array_equal(got[d].values, bold["node"].values)


def test_a_spectrum_is_taken_over_time_wherever_that_axis_stands(bold):
    spectrum = "welch(x, hann(8), 1.0, 4, 8, 1)"
    first = render(spectrum, {"x": bold})
    last = render(spectrum, {"x": bold.transpose("node", "time")})
    beside = render(spectrum, {"x": bold.expand_dims(variable=["r_E"], axis=0).transpose("variable", "node", "time")})
    assert first.dims == last.dims == ("frequency", "node")
    assert beside.dims == ("frequency", "variable", "node")
    np.testing.assert_allclose(last.values, first.values, rtol=1e-13)
    np.testing.assert_allclose(beside.values[:, 0], first.values, rtol=1e-13)


@pytest.mark.parametrize(
    ("rhs", "message"),
    [
        ("corrcoef(transpose(x))", r"corrcoef\(M\): the operand lies on \['node', 'variable', 'time'\]"),
        ("matmul(x, transpose(w))", r"matmul\(a, b\): sums over 'node'.*'variable', 'node'.*hold 3 and 2 entries"),
    ],
)
def test_a_matrix_function_names_the_axes_of_an_operand_it_cannot_take(bold, rhs, message):
    x = bold.expand_dims(variable=["r_E"], axis=1)
    w = xr.DataArray(np.ones((3, 2)), dims=["region", "mode"])
    with pytest.raises(ValueError, match=message):
        render(rhs, {"x": x, "w": w})


@pytest.mark.parametrize(
    ("rhs", "bound"),
    [
        ("slice_from(bold, 0, -13)", "start -13"),
        ("slice_axis(bold, 0, 2, 20)", "stop 20"),
        ("subsample(bold, -13, 2)", "start -13"),
        ("subsample(bold, 0, 0)", "step 0"),
        ("slice_from(bold, 0, shape(bold, 0) - 15)", "- 15 is -3"),
    ],
)
def test_a_bound_outside_the_axis_is_refused_naming_it(bold, rhs, bound):
    with pytest.raises(ValueError, match=bound):
        render(rhs, {"bold": bold})


@pytest.mark.parametrize(
    ("rhs", "select"),
    [("transpose(sq)", {"time": slice(0, 3)}), ("transpose(slice_from(bold, 0, 9))", {"time": slice(9, None)})],
)
def test_axes_the_expression_reorders_are_named_and_labelled_in_their_new_order(bold, rhs, select):
    """The output axes are followed by name through the expression, so a transpose lies on its operand's axes reversed, each keeping its coordinate."""
    sq = bold.isel(time=slice(0, 3))
    _assert_labelled_like(render(rhs, {"bold": bold, "sq": sq}), bold.isel(select).transpose())


def test_an_elementwise_expression_keeps_every_coordinate(bold, w):
    _assert_labelled_like(render("2.0 * bold + w", {"bold": bold, "w": w}), 2.0 * bold + w)


def test_the_axes_follow_the_coordinate_values_through_a_shape_bound():
    t = np.arange(10) * 0.5
    env = {"x": (("time", t), ("node", Unlabelled(3)))}
    expr = sp.sympify(
        "slice_from(x, 0, shape(x, 0) - 3)",
        locals={"slice_from": sp.Function("slice_from"), "shape": sp.Function("shape"), "x": sp.Symbol("x")},
    )
    (time, labels), (node, unlabelled) = expression_axes(expr, env)
    assert (time, node) == ("time", "node")
    np.testing.assert_array_equal(labels, t[7:])
    assert unlabelled == Unlabelled(3)


def test_a_stand_in_axis_takes_the_other_operands_labels():
    t, n = np.array([1.0, 2.0]), np.array(["a", "b", "c"])
    env = {"a": (("time", t), ("node", STAND_IN)), "b": (("time", STAND_IN), ("node", n))}
    (_, time), (_, node) = expression_axes(sp.Symbol("a") * sp.Symbol("b"), env)
    np.testing.assert_array_equal(time, t)
    np.testing.assert_array_equal(node, n)


NEIGHBOURS = "slice_from(bold, 0, 1) - slice_axis(bold, 0, 0, 11)"
"""Each sample less the one before it, two slices of one time axis whose labels are offset by one sample."""


@pytest.mark.parametrize(
    "rhs",
    [
        NEIGHBOURS,
        f"sum({NEIGHBOURS})",
        f"min({NEIGHBOURS})",
        f"mean({NEIGHBOURS}, node)",
        f"shape({NEIGHBOURS}, 0)",
        f"diag({NEIGHBOURS})",
        f"sum(abs({NEIGHBOURS}))",
    ],
    ids=["bare", "sum", "min", "named-axis", "scalar-rule", "no-rule", "nested"],
)
def test_differently_labelled_operands_are_refused_whatever_call_encloses_them(bold, rhs):
    """The labels are checked in every sub-expression, so a reduction or a function without an axis rule around the combination does not hide it; offset by one sample, the refusal names the neighbour difference."""
    with pytest.raises(ValueError, match=r"the operands label `time` differently.*`diff\(x, 1, time\)`, later minus earlier"):
        render(rhs, {"bold": bold})


def test_differently_labelled_operands_that_are_no_neighbours_are_refused_without_the_neighbour_hint(bold):
    with pytest.raises(ValueError, match=r"the operands label `time` differently") as refused:
        render("sum(slice_from(bold, 0, 2) - slice_axis(bold, 0, 0, 10))", {"bold": bold})
    assert "diff(" not in str(refused.value)


def test_float_labels_that_differ_by_roundoff_are_the_same_labels(bold):
    """Stamps computed two ways (1.44 and 1.4400000000000002) name the same samples; the result keeps the first operand's."""
    other = bold.assign_coords(time=bold["time"].values * (1 + 4e-16))
    assert not np.array_equal(other["time"].values, bold["time"].values)
    _assert_labelled_like(render("bold - other", {"bold": bold, "other": other}), bold - bold)


def test_float_labels_that_differ_beyond_roundoff_are_refused(bold):
    other = bold.assign_coords(time=bold["time"].values + 1e-6)
    with pytest.raises(ValueError, match=r"the operands label `time` differently"):
        render("bold - other", {"bold": bold, "other": other})


def test_single_precision_stamps_beside_the_same_double_precision_stamps_are_the_same_labels(bold):
    """A stamp stored in float32 lies within a few of its epsilons of the same stamp in float64, so the two name the same samples."""
    single = bold.assign_coords(time=bold["time"].values.astype(np.float32))
    assert not np.allclose(single["time"].values, bold["time"].values, rtol=1e-12, atol=0.0)
    _assert_labelled_like(render("bold - other", {"bold": bold, "other": single}), bold - bold)


def test_single_precision_stamps_that_differ_beyond_their_precision_are_refused(bold):
    single = bold.assign_coords(time=(bold["time"].values + 1e-4).astype(np.float32))
    with pytest.raises(ValueError, match=r"the operands label `time` differently"):
        render("bold - other", {"bold": bold, "other": single})


def test_labels_that_are_no_floats_are_compared_exactly(bold):
    other = bold.assign_coords(node=["L.V1", "R.V1", "L.FG "])
    with pytest.raises(ValueError, match=r"the operands label `node` differently"):
        render("bold - other", {"bold": bold, "other": other})


def test_date_stamps_beside_float_stamps_are_refused_by_name(bold):
    """Stamps of two kinds share no roundoff, so they are compared as labels and refused by the named refusal, not by numpy's type promotion."""
    other = bold.assign_coords(time=np.datetime64("2026-01-01") + np.arange(bold.sizes["time"]).astype("timedelta64[s]"))
    with pytest.raises(ValueError, match=r"the operands label `time` differently"):
        render("bold - other", {"bold": bold, "other": other})

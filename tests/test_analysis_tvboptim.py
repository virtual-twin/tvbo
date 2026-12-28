"""Tests for the declarative ``equation:`` analysis form and its tvboptim renderer.

Locks in the contract that makes an analysis metadata-native rather than a pointer at arbitrary ``code/`` Python: the expression lowers to JAX, ``apply_on_dimension`` becomes a vmap over that axis, ``aggregate`` reduces a named one, and the output's axis names are DERIVED from that declaration and cross-checked against the result — never read off its shape. An expression that reshapes through a primitive naming the axes it keeps (``welch``) is labelled by them; any other must say so with ``dims:``. An integer literal argument is bound into the program, since it may set the result's shape.

The sharding tests read the device count from ``conftest`` rather than requesting their own. Appending a second ``--xla_force_host_platform_device_count`` here used to override it, but only when this module was imported before JAX — so the suite saw 4 devices alone and 8 alongside other tests, and an assertion that held at 4 failed at 8.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import scipy.signal
import xarray as xr

from tests.test_equation_step_dims import _bins
from tvbo.run.analysis.container import as_dataset
from tvbo.run.analysis.execute import run_analysis
from tvbo.run.analysis.mapping import padded_cells
from tvbo.run.analysis.renderers import RENDERERS, render_tvboptim
from tvbo.specify.datamodel import Analysis
from tvbo.specify.sources.selection import select_labeled


class _Agg:
    def __init__(self, over, type_="mean"):
        self.over, self.type = over, type_


class _Eq:
    def __init__(self, rhs):
        self.rhs = rhs


class _Analysis:
    """Minimal stand-in carrying only the slots the renderer reads."""

    def __init__(
        self,
        name="a",
        rhs=None,
        apply_on_dimension=None,
        aggregate=None,
        dims=None,
        callable_=None,
        empty_equation=False,
        execution=None,
    ):
        self.name = name
        self.equation = _Eq(rhs) if rhs is not None or empty_equation else None
        self.apply_on_dimension = apply_on_dimension
        self.aggregate = aggregate
        self.dims = dims
        self.callable = callable_
        self.class_call = None
        self.function = None
        self.execution = execution


def _da(values, dims, coords=None):
    return xr.DataArray(np.asarray(values, dtype=float), dims=dims, coords=coords or {})


def test_registered_under_tvboptim():
    assert RENDERERS["tvboptim"] is render_tvboptim


def test_elementwise_expression_over_two_labelled_inputs():
    a = _da([[1.0, 2.0], [3.0, 4.0]], ["subject", "mode"], {"subject": [10, 11], "mode": [1, 2]})
    b = _da([1.0, 1.0], ["mode"], {"mode": [1, 2]})
    out = render_tvboptim(_Analysis(rhs="a - b", apply_on_dimension="subject"), {"a": a, "b": b})
    assert out.dims == ("subject", "mode")
    np.testing.assert_allclose(out.values, [[0.0, 1.0], [2.0, 3.0]])
    np.testing.assert_array_equal(out.coords["subject"].values, [10, 11])


def test_unmapped_argument_is_broadcast_not_indexed():
    """An argument without the mapped axis must reach every element whole."""
    a = _da([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], ["subject", "mode"])
    b = _da([1.0, 2.0, 3.0], ["mode"])
    out = render_tvboptim(_Analysis(rhs="a * b", apply_on_dimension="subject"), {"a": a, "b": b})
    np.testing.assert_allclose(out.values, [[1.0, 4.0, 9.0], [4.0, 10.0, 18.0]])


def test_aggregate_reduces_the_named_axis():
    a = _da([[1.0, 3.0], [5.0, 9.0]], ["subject", "mode"], {"subject": [1, 2]})
    out = render_tvboptim(_Analysis(rhs="a", apply_on_dimension="subject", aggregate=_Agg("mode")), {"a": a})
    assert out.dims == ("subject",)
    np.testing.assert_allclose(out.values, [2.0, 7.0])


def test_aggregate_sum_and_none():
    a = _da([[1.0, 3.0]], ["subject", "mode"])
    total = render_tvboptim(_Analysis(rhs="a", apply_on_dimension="subject", aggregate=_Agg("mode", "sum")), {"a": a})
    np.testing.assert_allclose(total.values, [4.0])
    kept = render_tvboptim(_Analysis(rhs="a", apply_on_dimension="subject", aggregate=_Agg("mode", "none")), {"a": a})
    assert kept.dims == ("subject", "mode")


def test_a_declared_analysis_aggregates_over_the_trial_axis():
    """A trials exploration writes its repetitions along `trial`, so a declared `aggregate: {over: trial}` loads and averages that axis."""
    analysis = Analysis(name="trial_mean", equation={"rhs": "x"}, aggregate={"over": "trial", "type": "mean"})
    x = _da([[1.0, 2.0], [3.0, 6.0]], ["trial", "node"], {"node": ["A", "B"]})
    out = render_tvboptim(analysis, {"x": x})
    assert out.dims == ("node",)
    np.testing.assert_allclose(out.values, [2.0, 4.0])
    np.testing.assert_array_equal(out.coords["node"].values, ["A", "B"])


def test_scalar_argument_is_not_treated_as_an_axis():
    a = _da([[1.0, 2.0]], ["subject", "mode"])
    out = render_tvboptim(_Analysis(rhs="a * k", apply_on_dimension="subject"), {"a": a, "k": 3.0})
    assert out.dims == ("subject", "mode")
    np.testing.assert_allclose(out.values, [[3.0, 6.0]])


def test_a_dimension_less_container_observation_is_a_scalar_argument():
    """A 0-d DataArray read from a container (`used: {analysis: …, output: n}`) reaches JAX as a number, not as the DataArray."""
    out = render_tvboptim(_Analysis(rhs="n * 2"), {"n": xr.DataArray(643.0)})
    assert out.ndim == 0
    assert float(out) == 1286.0


def test_result_without_mapping_keeps_input_axes():
    a = _da([1.0, 2.0, 3.0], ["mode"], {"mode": [1, 2, 3]})
    out = render_tvboptim(_Analysis(rhs="a ** 2"), {"a": a})
    assert out.dims == ("mode",)
    np.testing.assert_allclose(out.values, [1.0, 4.0, 9.0])


# ------------------------------------------------ arguments are keyed, never positional


def test_two_inputs_carrying_the_same_axes_in_different_orders_agree():
    """The containers are keyed, so (node, time) and (time, node) are the same data."""
    values = np.arange(6.0).reshape(2, 3)
    a = _da(values, ["node", "time"])
    b = _da(values.T, ["time", "node"])
    out = render_tvboptim(_Analysis(rhs="a - b"), {"a": a, "b": b})
    assert out.dims == ("node", "time")
    np.testing.assert_allclose(out.values, np.zeros((2, 3)))


def test_a_square_result_is_not_silently_transposed():
    """Equal axis lengths are exactly when a positional pairing goes unnoticed."""
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    a = _da(values, ["node", "time"])
    b = _da(values.T, ["time", "node"])
    out = render_tvboptim(_Analysis(rhs="a * b"), {"a": a, "b": b})
    np.testing.assert_allclose(out.values, values * values)


def test_an_axis_an_argument_lacks_becomes_a_length_one_axis_in_place():
    """Right-alignment would land a per-node vector on the time axis of a (node, time)."""
    a = _da(np.ones((3, 2)), ["node", "time"])
    b = _da([1.0, 2.0, 3.0], ["node"])
    out = render_tvboptim(_Analysis(rhs="a * b"), {"a": a, "b": b})
    assert out.dims == ("node", "time")
    np.testing.assert_allclose(out.values, [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])


def test_ordering_holds_under_a_mapped_axis_too():
    a = _da(np.arange(12.0).reshape(2, 2, 3), ["subject", "node", "time"])
    b = _da(np.arange(12.0).reshape(2, 2, 3).transpose(0, 2, 1), ["subject", "time", "node"])
    out = render_tvboptim(_Analysis(rhs="a - b", apply_on_dimension="subject"), {"a": a, "b": b})
    assert out.dims == ("subject", "node", "time")
    np.testing.assert_allclose(out.values, np.zeros((2, 2, 3)))


# ------------------------------------------------ axes are declared, never inferred


def test_reducing_expression_is_named_by_the_axes_it_leaves():
    """A reduction is followed through the expression: summing every axis of a mapped lane leaves the mapped axis alone, named from the declaration and never from the result's shape."""
    a = _da([[1.0, 2.0], [3.0, 4.0]], ["subject", "mode"], {"subject": [7, 8]})
    out = render_tvboptim(_Analysis(rhs="sum(a)", apply_on_dimension="subject"), {"a": a})
    assert out.dims == ("subject",)
    np.testing.assert_allclose(out.values, [3.0, 7.0])


def test_explicit_dims_are_honoured_for_a_reducing_expression():
    a = _da([[1.0, 2.0], [3.0, 4.0]], ["subject", "mode"], {"subject": [7, 8]})
    out = render_tvboptim(_Analysis(rhs="sum(a)", apply_on_dimension="subject", dims=["subject"]), {"a": a})
    assert out.dims == ("subject",)
    np.testing.assert_allclose(out.values, [3.0, 7.0])
    np.testing.assert_array_equal(out.coords["subject"].values, [7, 8])


def test_mapped_axis_absent_from_every_input_is_refused():
    a = _da([1.0, 2.0], ["mode"])
    with pytest.raises(ValueError, match="names an axis no argument carries"):
        render_tvboptim(_Analysis(rhs="a", apply_on_dimension="subject"), {"a": a})


def test_a_grid_axis_named_by_its_parameter_path_is_mapped_under_that_name():
    """An exploration names its axis by the parameter it sweeps, so `apply_on_dimension: KuramotoCoupling.a` maps over that axis and keeps its name and values; it is not looked up as `a`."""
    x = _da([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], ["KuramotoCoupling.a", "node"], {"KuramotoCoupling.a": [0.1, 0.2]})
    analysis = _Analysis(rhs="sum(x)", apply_on_dimension="KuramotoCoupling.a", dims=["KuramotoCoupling.a"])
    out = render_tvboptim(analysis, {"x": x})
    assert out.dims == ("KuramotoCoupling.a",)
    np.testing.assert_allclose(out.values, [6.0, 15.0])
    np.testing.assert_array_equal(out.coords["KuramotoCoupling.a"].values, [0.1, 0.2])


def test_aggregate_over_an_axis_the_expression_lacks_is_refused():
    a = _da([[1.0, 2.0]], ["subject", "mode"])
    with pytest.raises(ValueError, match="does not produce"):
        render_tvboptim(_Analysis(rhs="a", apply_on_dimension="subject", aggregate=_Agg("time")), {"a": a})


def test_callable_analysis_is_refused_rather_than_traced():
    with pytest.raises(ValueError, match="will not trace"):
        render_tvboptim(_Analysis(callable_=object()), {})


def test_equation_without_rhs_is_refused():
    with pytest.raises(ValueError, match="needs an `rhs`"):
        render_tvboptim(_Analysis(empty_equation=True), {})


def test_every_cell_of_a_sweep_runs_the_one_compiled_kernel():
    """A sweep calls the renderer once per cell with a new value of a literal argument; the expression lowers to one function and one jitted kernel, so the cells share one compiled executable instead of tracing and compiling the analysis each."""
    from tvbo.generate.printing.expressions import lowered
    from tvbo.run.analysis.mapping import _jitted

    a = _da([1.0, 2.0, 3.0], ["node"], {"node": [0, 1, 2]})
    analysis = _Analysis(rhs="a * scale_swept_once")
    for scale in (0.5, 1.0, 2.0):
        out = render_tvboptim(analysis, {"a": a, "scale_swept_once": np.asarray(scale)})
        np.testing.assert_allclose(out.values, [scale, 2 * scale, 3 * scale])
    dims = (("a", ("node",)), ("scale_swept_once", ()))
    fn = lowered("a * scale_swept_once", ("a", "scale_swept_once"), "jax", (), dims)[0]
    assert _jitted(fn, ())._cache_size() == 1


# ------------------------------------------- an integer literal is a constant of the program


def _signal():
    """A 9 Hz and a 21 Hz tone in noise on two labelled nodes, sampled at 100 Hz, the signal the curated WelchPSD is checked against scipy on."""
    rng = np.random.default_rng(0)
    t = np.arange(4000) / 100.0
    x = np.stack([np.sin(2 * np.pi * 9 * t), np.cos(2 * np.pi * 21 * t)], axis=1) + 0.4 * rng.standard_normal((4000, 2))
    return _da(x, ["time", "node"], {"time": 1000.0 * t, "node": ["L", "R"]})


def _spectrum(explorations=None, **arguments):
    """The curated WelchPSD as a study declares it, over the ``signal`` container sampled at 100 Hz."""
    return Analysis(
        name="spectrum",
        iri="tvbo:functions/WelchPSD",
        execution={"backend": "tvboptim"},
        arguments={"x": {"used": {"analysis": "signal", "output": "signal"}}, "fs": 100.0, **arguments},
        explorations=explorations,
    )


def _swept(argument, values, mode="product"):
    """An exploration sweeping WelchPSD's *argument* over *values*, laid out as *mode* lays its cells."""
    return {
        "lengths": {
            "mode": mode,
            "space": {f"arguments.{argument}": {"parameter": f"arguments.{argument}", "explored_values": values}},
        }
    }


NPERSEG_SWEPT = _swept("nperseg", [128, 256])
"""An exploration sweeping WelchPSD's segment length."""


def _computed(analysis, tmp_path, signal=None):
    """*analysis* run over *signal*, :func:`_signal` unless given, seeded as the ``signal`` container: the spectrum its container holds."""
    _seed_container(tmp_path, "signal", _signal() if signal is None else signal)
    with xr.open_dataset(run_analysis(analysis, tmp_path), engine="h5netcdf") as ds:
        return ds["observation__spectrum"].load()


def _welch(**arguments):
    """The Welch spectrum `scipy.signal.welch` takes of :func:`_signal`."""
    return scipy.signal.welch(_signal().values, fs=100.0, axis=0, **arguments)[1]


def _network():
    """:func:`_signal` and twice it on `(time, variable, node)`, as a network observation records it."""
    signal = _signal()
    return xr.concat([signal, 2 * signal], dim=xr.DataArray(["y1", "y2"], dims="variable")).transpose(
        "time", "variable", "node"
    )


@pytest.mark.parametrize(
    "signal,lengths",
    [(_signal, {"nperseg": 512, "noverlap": 256, "nfft": 2048}), (_network, {"nperseg": 256, "noverlap": 128, "nfft": 512})],
    ids=["node", "variable-node"],
)
def test_welch_psd_named_by_iri_is_scipys_welch_on_a_frequency_axis(signal, lengths, tmp_path):
    """The segment and FFT lengths set the shape of the result, so they are bound into the program rather than traced, and the spectrum lies on `frequency` in place of time, keeping every trailing axis of the signal with its labels. The `frequency` axis carries bin k at k * fs / nfft exactly rounded, so the 9 Hz tone on L and the 21 Hz tone on R are found by value."""
    signal = signal()
    got = _computed(_spectrum(**lengths), tmp_path, signal)
    assert got.dims == ("frequency", *signal.dims[1:])
    for axis in signal.dims[1:]:
        assert list(got.coords[axis].values) == list(signal.coords[axis].values)
    np.testing.assert_allclose(
        got.values, scipy.signal.welch(signal.values, fs=100.0, axis=0, **lengths)[1], rtol=1e-10, atol=1e-14
    )
    np.testing.assert_array_equal(got.coords["frequency"].values, _bins(lengths["nfft"], 100.0))
    for node, tone in (("L", 9.0), ("R", 21.0)):
        np.testing.assert_allclose(got.idxmax("frequency").sel(node=node).values, tone, atol=100.0 / lengths["nfft"])


@pytest.mark.parametrize(
    "argument,values,nfft,fs,mode",
    [
        ("nfft", [100, 300], 100, 300.0, "product"),
        ("fs", [100.0, 200.0], 256, 100.0, "product"),
        ("nfft", [100, 300], 100, 300.0, "zip"),
    ],
    ids=["nfft", "fs", "nfft-zip"],
)
def test_a_sweep_whose_cells_lie_on_different_frequencies_keeps_each_cells_frequencies(
    argument, values, nfft, fs, mode, tmp_path
):
    """The cells of a sweep over the FFT length or the sampling rate lie on different frequencies, so the bins are laid out by position on `frequency_index`, padded with NaN at its end to the longest cell, and `frequency` stays the coordinate along it on the swept axis: a cell read back by its swept value holds its own spectrum, bit for bit, at its own frequencies, a selection on `frequency` in that cell reads them in Hz, and the sweep holds the cells' bins, never the union of their frequencies."""
    lengths = {"nperseg": 64, "noverlap": 32, "nfft": nfft, "fs": fs}
    got = _computed(_spectrum(_swept(argument, values, mode), **lengths), tmp_path / "swept")
    if mode == "zip":
        got = got.swap_dims(point=argument)
    grids = [_bins(**{"nfft": nfft, "fs": fs, argument: v}) for v in values]
    assert "frequency" not in got.dims and got.sizes["frequency_index"] == max(len(g) for g in grids)
    assert set(got.coords["frequency"].dims) == {argument, "frequency_index"}
    for value, grid in zip(values, grids, strict=True):
        own = _computed(_spectrum(**{**lengths, argument: value}), tmp_path / f"alone-{value}").transpose("frequency", "node")
        cell = got.sel({argument: value}).transpose("frequency_index", "node")
        np.testing.assert_array_equal(cell.coords["frequency"].values[: len(grid)], grid)
        np.testing.assert_array_equal(cell.values[: len(grid)], own.values)
        assert cell[len(grid) :].isnull().all() and np.isnan(cell.coords["frequency"].values[len(grid) :]).all()
        by_hz = cell.dropna("frequency_index", how="all").swap_dims(frequency_index="frequency")
        np.testing.assert_array_equal(by_hz.sel(frequency=grid).values, own.values)
        tone = grid[len(grid) // 3]
        np.testing.assert_array_equal(
            select_labeled(got, {argument: value, "frequency": tone}).transpose("node").values, own.sel(frequency=tone).values
        )
    with pytest.raises(ValueError, match="'frequency' with 2 dimensions"):
        select_labeled(got, {"frequency": grids[0][1]})


def test_a_sweep_over_the_sampling_rate_holds_its_cells_bins_not_their_union(tmp_path):
    """Twenty sampling rates share few frequencies, so laid out on their union the sweep would hold about twenty times the bins of its cells; laid out by bin it holds exactly the cells' bins."""
    lengths = {"nperseg": 64, "noverlap": 32, "nfft": 256}
    rates = [100.0 + 7.0 * k for k in range(20)]
    got = _computed(_spectrum(_swept("fs", rates), fs=100.0, **lengths), tmp_path)
    assert got.sizes["frequency_index"] == 256 // 2 + 1
    assert got.sizes["fs"] == 20
    assert not got.isnull().any()


@pytest.mark.parametrize(
    "labels",
    [([1.0, 2.0, 3.0], [3.0, 1.0, 2.0]), ([0, 1, 2], [0, 2]), ([1.0, np.nan], [1.0, np.nan])],
    ids=["same-floats-reordered", "integer-ids", "nan-alike"],
)
def test_cells_whose_labels_are_one_set_or_not_floats_are_joined_by_label(labels):
    """Only a floating-point grid whose values differ as a set between cells is laid out by position; cells holding the same labels in another order, integer labels such as node ids, and labels alike up to NaN keep their coordinate and are joined by label."""
    cells = [xr.Dataset({"v": xr.DataArray(np.arange(len(v), dtype=float), dims="k", coords={"k": v})}) for v in labels]
    out, _, _ = padded_cells(cells, ["s"], [(0,), (1,)], "test")
    assert all("k" in o.indexes and "k_index" not in o.dims for o in out)


def test_a_cell_already_holding_the_index_axis_name_is_refused():
    """The position axis `<axis>_index` must not overwrite an axis or coordinate a cell already holds."""
    cells = [
        xr.Dataset(
            {"v": xr.DataArray(np.zeros(n), dims="k", coords={"k": np.linspace(0, 1, n), "k_index": ("k", np.arange(n))})}
        )
        for n in (3, 4)
    ]
    with pytest.raises(ValueError, match="'k_index', a name a cell already holds"):
        padded_cells(cells, ["s"], [(0,), (1,)], "test")


def test_a_sweep_whose_cells_label_an_axis_only_in_part_is_refused(tmp_path):
    """A spectrum at a sampling rate of 0 has no frequencies, so a sweep over `fs` that holds 0 would put that cell on another cell's frequencies; it is refused naming the axis and the cell."""
    lengths = {"nperseg": 128, "noverlap": 64, "nfft": 256}
    with pytest.raises(ValueError, match=r"'frequency' carries a coordinate on some entries and not on those at fs=0\.0,"):
        _computed(_spectrum(_swept("fs", [0.0, 100.0]), fs=100.0, **lengths), tmp_path)


PADDED = xr.DataArray(
    [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, np.nan, np.nan]],
    dims=["cell", "lag"],
    coords={"cell": [10, 20], "cell_holds__lag": (("cell", "lag"), [[True] * 4, [True, True, False, False]])},
)
"""Two cells holding four and two lags padded onto one array, as an argument reads them from their container."""


@pytest.mark.parametrize(
    "slots",
    [{"dims": ["cell"]}, {"aggregate": _Agg("cell", "sum")}, {"aggregate": _Agg("cell", "none")}],
    ids=["dims", "aggregate", "aggregate-none"],
)
def test_an_equation_over_padded_cells_gives_what_the_vectorised_evaluation_gives(slots):
    """An equation mapped over cells padded onto one array is evaluated one cell at a time, and its declared `dims` and an `aggregate` over the mapped axis shape the result as the vectorised evaluation shapes it where the cells need no padding, here by zeros in place of the padding, which a sum does not see."""
    out = render_tvboptim(_Analysis(rhs="sum(n)", apply_on_dimension="cell", **slots), {"n": PADDED})
    unpadded = PADDED.drop_vars("cell_holds__lag").fillna(0.0)
    want = render_tvboptim(_Analysis(rhs="sum(n)", apply_on_dimension="cell", **slots), {"n": unpadded})
    xr.testing.assert_allclose(as_dataset("a", out), as_dataset("a", want))


@pytest.mark.parametrize("nperseg", [np.asarray(256), xr.DataArray(256)], ids=["array", "labelled"])
def test_a_zero_d_integer_array_is_bound_into_the_program_as_a_literal_is(nperseg):
    """A 0-d integer array, as a ``used:`` reads a stored index, sets the shape of the result as the literal does, so it is bound in rather than traced."""
    welch = Analysis(name="spectrum", iri="tvbo:functions/WelchPSD", execution={"backend": "tvboptim"})
    got = render_tvboptim(welch, {"x": _signal(), "fs": 100.0, "nperseg": nperseg, "noverlap": 128, "nfft": 256})
    np.testing.assert_allclose(got.values, _welch(nperseg=256, noverlap=128, nfft=256), rtol=1e-10, atol=1e-14)


def test_a_sweep_over_an_integer_argument_generates_each_cell_with_its_value(tmp_path):
    """Every cell of a sweep over the segment length lies on the one FFT length's frequencies, which the grid carries."""
    got = _computed(_spectrum(NPERSEG_SWEPT, nperseg=128, noverlap=64, nfft=512), tmp_path)
    assert set(got.dims) == {"nperseg", "frequency", "node"}
    np.testing.assert_array_equal(got.coords["frequency"].values, _bins(512, 100.0))
    assert not got.isnull().any()
    for nperseg in (128, 256):
        cell = got.sel(nperseg=nperseg).transpose("frequency", "node")
        np.testing.assert_allclose(cell.values, _welch(nperseg=nperseg, noverlap=64, nfft=512), rtol=1e-10, atol=1e-14)


def test_a_cell_pinned_at_a_whole_float_binds_the_integer_argument_at_that_value(tmp_path):
    """A workflow rule pins its cell at the axis's value as its job names it, `256.0`, and the argument declared as an integer is bound in at 256."""
    from tvbo.run.study.pins import pin_analysis_cell

    analysis = _spectrum(NPERSEG_SWEPT, nperseg=128, noverlap=64, nfft=512)
    pin_analysis_cell(analysis, [("arguments.nperseg", 256.0)])
    got = _computed(analysis, tmp_path)
    np.testing.assert_allclose(got.values, _welch(nperseg=256, noverlap=64, nfft=512), rtol=1e-10, atol=1e-14)


def test_welch_mapped_over_nodes_keeps_the_mapped_axis_first():
    lengths = {"nperseg": 128, "noverlap": 64, "nfft": 256}
    analysis = _Analysis(rhs="welch(x, hann(nperseg), fs, noverlap, nfft, 1)", apply_on_dimension="node")
    out = render_tvboptim(analysis, {"x": _signal(), "fs": 100.0, **lengths})
    assert out.dims == ("node", "frequency")
    np.testing.assert_array_equal(out.coords["frequency"].values, _bins(256, 100.0))
    np.testing.assert_allclose(out.values, _welch(**lengths).T, rtol=1e-4, atol=1e-7)


def test_a_sampling_rate_given_as_a_zero_dimensional_array_places_the_frequencies():
    """A sourced parameter arrives as a 0-d `DataArray` rather than a float, and is read as the number it holds."""
    analysis = _Analysis(rhs="welch(x, hann(128), fs, 64, 256, 1)")
    out = render_tvboptim(analysis, {"x": _signal(), "fs": xr.DataArray(100.0, name="fs")})
    np.testing.assert_array_equal(out.coords["frequency"].values, _bins(256, 100.0))


def test_rfftfreq_at_the_inverse_sampling_rate_lies_on_the_frequencies_of_the_spectrum():
    """The sampling rate is read as its exact value, so `1 / fs` is exact and `rfftfreq(nfft, 1 / fs)` lies on the frequencies `welch` does at `fs`: their product keeps them, bin 1 at 300 Hz and 100 points being 3.0 in both."""
    analysis = _Analysis(rhs="rfftfreq(nfft, 1 / fs) * welch(x, hann(64), fs, 32, nfft, 1)", apply_on_dimension="node")
    out = render_tvboptim(analysis, {"x": _signal(), "fs": 300.0, "nfft": 100})
    assert out.dims == ("node", "frequency")
    np.testing.assert_array_equal(out.coords["frequency"].values, _bins(100, 300.0))


# ------------------------------------------------------------ vmap is real parallelism


def test_mapped_and_serial_results_agree():
    """Vmap over the declared axis must not change the answer."""
    rng = np.random.default_rng(0)
    a = _da(rng.normal(size=(6, 4)), ["subject", "mode"])
    b = _da(rng.normal(size=(4,)), ["mode"])
    mapped = render_tvboptim(
        _Analysis(rhs="(a - b) ** 2", apply_on_dimension="subject", aggregate=_Agg("mode")), {"a": a, "b": b}
    )
    serial = ((a.values - b.values) ** 2).mean(axis=1)
    np.testing.assert_allclose(mapped.values, serial, rtol=1e-6)


# ---------------------------------------------------- the declared dispatch, end to end


class _Execution:
    def __init__(self, backend=None, n_workers=1, batch_size=None, accelerator="auto"):
        self.backend = backend
        self.n_workers = n_workers
        self.batch_size = batch_size
        self.accelerator = accelerator


class _Arg:
    def __init__(self, name, value=None, used=None):
        self.name, self.value, self.used = name, value, used


class _Used:
    """A `used:` DataRef naming another analysis's container, as a recipe writes it."""

    def __init__(self, analysis, output):
        self.analysis, self.output = analysis, output
        self.experiment = self.iri = self.sel = self.reconcile = self.transform = None


def _seed_container(tmp_path, name, array):
    """Persist *array* as an analysis container so a `used:` ref can resolve it."""
    import xarray as xr

    from tvbo.run.analysis.container import container_path

    path = container_path(name, tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({f"observation__{name}": array}).to_netcdf(path, engine="h5netcdf")
    return path


def test_execution_backend_routes_through_the_registry_and_writes_a_container(tmp_path):
    """`execution.backend: tvboptim` must reach this renderer and persist labelled axes."""
    import xarray as xr

    from tvbo.run.analysis.container import container_path
    from tvbo.run.analysis.execute import run_analysis

    _seed_container(tmp_path, "raw", _da([[1.0, 2.0], [3.0, 4.0]], ["subject", "mode"]))

    analysis = _Analysis(name="scored", rhs="a * 2", apply_on_dimension="subject")
    analysis.execution = _Execution("tvboptim")
    analysis.arguments = [_Arg("a", used=_Used("raw", "raw"))]

    path = run_analysis(analysis, tmp_path)
    assert path == container_path("scored", tmp_path)

    ds = xr.open_dataset(path, engine="h5netcdf")
    try:
        got = ds["observation__scored"]
        assert got.dims == ("subject", "mode")
        np.testing.assert_allclose(got.values, [[2.0, 4.0], [6.0, 8.0]])
    finally:
        ds.close()


def test_unknown_backend_still_raises_rather_than_falling_back(tmp_path):
    from tvbo.run.analysis.execute import run_analysis

    _seed_container(tmp_path, "raw", _da([1.0], ["mode"]))
    analysis = _Analysis(name="x", rhs="a")
    analysis.execution = _Execution("definitely-not-a-backend")
    analysis.arguments = [_Arg("a", used=_Used("raw", "raw"))]
    with pytest.raises(NotImplementedError, match="no analysis renderer"):
        run_analysis(analysis, tmp_path)


# ------------------------------------------- sharding the declared axis across devices


def _device_count():
    import jax

    return jax.local_device_count()


COHORT_SIZE = 7
"""Subjects in :func:`_cohort` — deliberately not a multiple of any device count."""


def _shard_count(workers):
    """Shards the renderer will use: ``min(workers, devices, items)``.

    The clamp is three-way, so the shard count is NOT the device count whenever the cohort is smaller than the machine — 8 devices and 7 subjects shard 7 ways. Asserting against the device count instead passed only on hosts with at most 7 usable devices.
    """
    return min(workers, _device_count(), COHORT_SIZE)


def _cohort(n=COHORT_SIZE, m=3, seed=0):
    """A ragged cohort — 7 subjects, never evenly divisible — so padding and trimming are always exercised."""
    rng = np.random.default_rng(seed)
    a = _da(rng.normal(size=(n, m)), ["subject", "mode"], {"subject": np.arange(n)})
    b = _da(rng.normal(size=(m,)), ["mode"])
    return {"a": a, "b": b}


def _rendered(execution=None, **extra):
    return render_tvboptim(
        _Analysis(rhs="(a - b) ** 2", apply_on_dimension="subject", execution=execution, **extra),
        _cohort(),
    )


@pytest.mark.parametrize(
    "execution",
    [
        pytest.param(_Execution(batch_size=3), id="chunked-one-device"),
        pytest.param(_Execution(n_workers=4), id="sharded-auto-width"),
        pytest.param(_Execution(n_workers=4, batch_size=2), id="sharded-explicit-width"),
        pytest.param(_Execution(n_workers=99), id="more-shards-than-devices"),
    ],
)
def test_sharded_result_is_identical_to_the_single_device_map(execution):
    """Spreading the axis must change only where the work runs, never the numbers."""
    if execution.n_workers > 1 and _device_count() < 2:
        pytest.skip("multi-device sharding needs >1 local device")
    np.testing.assert_array_equal(_rendered(execution).values, _rendered().values)


def test_sharded_output_keeps_declared_axes_and_coords():
    """The shard reshape is undone before the result is labelled, padding trimmed."""
    if _device_count() < 2:
        pytest.skip("multi-device sharding needs >1 local device")
    out = _rendered(_Execution(n_workers=4))
    assert out.dims == ("subject", "mode")
    assert out.shape == (7, 3)
    np.testing.assert_array_equal(out.coords["subject"].values, np.arange(7))


def test_aggregate_reduces_after_the_shards_are_trimmed():
    """A reduction must not see the pad lanes: it runs on the reassembled result."""
    if _device_count() < 2:
        pytest.skip("multi-device sharding needs >1 local device")
    kwargs = _cohort()
    sharded = render_tvboptim(
        _Analysis(rhs="(a - b) ** 2", apply_on_dimension="subject", aggregate=_Agg("mode"), execution=_Execution(n_workers=4)),
        kwargs,
    )
    serial = ((kwargs["a"].values - kwargs["b"].values) ** 2).mean(axis=1)
    assert sharded.dims == ("subject",)
    np.testing.assert_allclose(sharded.values, serial, rtol=1e-6)


def test_more_shards_than_devices_is_logged_not_silently_clamped(caplog):
    """An unmeetable n_workers must be reported with the width actually used."""
    if _device_count() < 2:
        pytest.skip("multi-device sharding needs >1 local device")
    with caplog.at_level("WARNING", logger="tvbo.run"):
        _rendered(_Execution(n_workers=99))
    assert "n_workers=99" in caplog.text
    assert f"axis {_shard_count(99)} ways" in caplog.text


def test_workers_without_a_mapped_axis_warns_and_still_computes(caplog):
    a = _da([1.0, 2.0, 3.0], ["mode"])
    with caplog.at_level("WARNING", logger="tvbo.run"):
        out = render_tvboptim(_Analysis(rhs="a ** 2", execution=_Execution(n_workers=4)), {"a": a})
    np.testing.assert_allclose(out.values, [1.0, 4.0, 9.0])
    assert "no `apply_on_dimension:`" in caplog.text


def test_parallelism_is_declared_never_inferred(monkeypatch):
    """With no `execution:`, the renderer must not reach for the device machinery."""
    import tvboptim.execution as tvboptim_execution

    def _fail(*args, **kwargs):
        raise AssertionError("undeclared analysis must not use ParallelExecution")

    monkeypatch.setattr(tvboptim_execution, "ParallelExecution", _fail)
    assert _rendered().shape == (7, 3)
    assert _rendered(_Execution(backend="tvboptim")).shape == (7, 3)


def test_device_plan_honours_declared_width_and_clamps_to_the_shard():
    from tvbo.run.analysis.mapping import _device_plan

    analysis = _Analysis(apply_on_dimension="subject", execution=_Execution(batch_size=3))
    assert _device_plan(analysis, 12, None) == (1, 3)

    wide = _Analysis(apply_on_dimension="subject", execution=_Execution(batch_size=999))
    assert _device_plan(wide, 5, None) == (1, 5)


def test_device_plan_shards_no_finer_than_the_item_count():
    from tvbo.run.analysis.mapping import _device_plan

    analysis = _Analysis(apply_on_dimension="subject", execution=_Execution(n_workers=4))
    n_pmap, _ = _device_plan(analysis, 2, None)
    assert n_pmap == min(2, _device_count())


def test_auto_width_is_bounded_by_the_per_lane_memory_budget(monkeypatch):
    """`batch_size` unset resolves through the same budget an exploration's auto uses."""
    from tvbo.generate.backends.tvboptim import callbacks
    from tvbo.run.analysis.mapping import _device_plan

    monkeypatch.setattr(callbacks, "auto_nvmap_budget_bytes", lambda: 1024)
    analysis = _Analysis(apply_on_dimension="subject", execution=_Execution(n_workers=1))
    _, n_vmap = _device_plan(analysis, 64, 512)
    assert n_vmap == max(1, 1024 // (512 * callbacks.shared_ram_device_count()))


class _FakeDevice:
    """Stand-in for a JAX device, carrying only the platform the resolvers read."""

    def __init__(self, platform):
        self.platform = platform


def _patch_devices(monkeypatch, platform, count):
    from tvbo.generate.backends.tvboptim import callbacks

    monkeypatch.setattr(callbacks, "_devices", lambda: tuple(_FakeDevice(platform) for _ in range(count)))


def test_cpu_replicas_stop_at_the_cores_the_process_may_use(monkeypatch):
    """`xla_force_host_platform_device_count` slices one machine, so replicas past its cores contend rather than compute."""
    from tvbo.generate.backends.tvboptim import callbacks

    _patch_devices(monkeypatch, "cpu", 8)
    monkeypatch.setattr(callbacks, "usable_cpu_count", lambda: 2)
    assert callbacks.resolve_exploration_n_pmap(1024, 1) == 2
    assert callbacks.shared_ram_device_count() == 8


def test_cpu_slices_within_the_core_budget_still_fan_out(monkeypatch):
    """One cell's integration rarely saturates a large node, so the slices below the core bound are real parallelism."""
    from tvbo.generate.backends.tvboptim import callbacks

    _patch_devices(monkeypatch, "cpu", 64)
    monkeypatch.setattr(callbacks, "usable_cpu_count", lambda: 64)
    assert callbacks.resolve_exploration_n_pmap(1024, 1) == 64


def test_accelerators_keep_their_count(monkeypatch):
    """Each GPU is its own hardware, so a grid wide enough to use them all fans out across them."""
    from tvbo.generate.backends.tvboptim import callbacks

    _patch_devices(monkeypatch, "gpu", 4)
    assert callbacks.resolve_exploration_n_pmap(1024, 1) == 4
    assert callbacks.shared_ram_device_count() == 1


@pytest.mark.parametrize("grid_n,n_vmap,expected", [(4, 1, 4), (4, 2, 2), (4, 4, 1), (1, 1, 1)])
def test_no_more_replicas_than_the_grid_has_chunks(monkeypatch, grid_n, n_vmap, expected):
    """Replicas past `ceil(grid_n / n_vmap)` would only pad the batch with cells nobody asked for."""
    from tvbo.generate.backends.tvboptim import callbacks

    _patch_devices(monkeypatch, "gpu", 8)
    assert callbacks.resolve_exploration_n_pmap(grid_n, n_vmap) == expected


def test_a_cpuset_narrower_than_the_machine_bounds_the_fan_out(monkeypatch):
    """A container or Slurm allocation gives the process a subset of the host's CPUs; sizing by the host would oversubscribe it."""
    from tvbo.generate.backends.tvboptim import callbacks

    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2}, raising=False)
    monkeypatch.delattr(os, "process_cpu_count", raising=False)
    assert callbacks.usable_cpu_count() == 3


def test_a_missing_device_list_still_resolves(monkeypatch):
    """JAX absent or refusing to enumerate leaves one replica, not a crash mid-run."""
    from tvbo.generate.backends.tvboptim import callbacks

    monkeypatch.setattr(callbacks, "_devices", lambda: ())
    assert callbacks.resolve_exploration_n_pmap(1024, 1) == 1


# ------------------------------------------------------- accelerator is declared too


@pytest.mark.parametrize(
    "accelerator,expected",
    [
        ("auto", None),
        ("cpu", "cpu"),
        ("gpu", "cuda,cpu"),
        ("tpu", "tpu,cpu"),
        ("GPU", "cuda,cpu"),
        (None, None),
        ("", None),
    ],
)
def test_accelerator_maps_to_the_jax_platform_name(accelerator, expected):
    from tvbo.generate.backends.tvboptim.device import jax_platform

    assert jax_platform(accelerator) == expected


def test_accelerator_that_cannot_be_applied_is_reported(caplog):
    """JAX is already up in this process, so a foreign platform must warn, not pass."""
    import jax  # noqa: F401  (ensures the already-initialised branch)

    with caplog.at_level("WARNING", logger="tvbo.run"):
        render_tvboptim(_Analysis(rhs="a * 2", execution=_Execution(accelerator="tpu")), {"a": _da([1.0], ["mode"])})
    assert "cannot be applied" in caplog.text and "JAX_PLATFORMS=tpu,cpu " in caplog.text


# -------------------------- what an observer's chain prints, the host analysis prints too


def test_a_comparison_times_a_mask_is_the_elementwise_masked_indicator():
    p = _da([0.01, 0.2, 0.04, 0.5], ["node"])
    mask = _da([1.0, 1.0, 0.0, 1.0], ["node"])
    out = render_tvboptim(_Analysis(rhs="(p <= alpha) * mask"), {"p": p, "alpha": 0.05, "mask": mask})
    np.testing.assert_array_equal(out.values, [1.0, 0.0, 0.0, 0.0])


def test_a_masked_rank_correlation_per_subject_is_scipys_over_the_kept_nodes():
    """`spearman` lowers to the one expansion the observer printers emit, so a host correlation and an in-loop one cannot differ."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(4)
    x = rng.integers(0, 5, (3, 12)).astype(float)
    y = x + rng.integers(0, 3, (3, 12))
    keep = rng.random((3, 12)) < 0.75
    args = {name: _da(v, ["subject", "node"]) for name, v in (("x", x), ("y", y), ("keep", keep))}
    out = render_tvboptim(_Analysis(rhs="spearman(x, y, keep)", apply_on_dimension="subject", dims=["subject"]), args)
    expected = [spearmanr(x[s][keep[s]], y[s][keep[s]]).statistic for s in range(3)]
    np.testing.assert_allclose(out.values, expected, atol=1e-6)

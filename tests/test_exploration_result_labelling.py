"""Tests for the ``ExplorationResult`` labelling contract.

Every results payload carries named dims, whatever the producer handed over, so consumers select by key rather than by position. Labelling does not reshape: the payload keeps the shape the backend emitted, and ``as_grid()`` is what expands the flat run axis into one dim per exploration axis. A cell's axes are the ones its producer declares: a length is never read as evidence of what an axis is.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from tvbo.run.results.exploration import ExplorationResult
from tvbo.run.results.grid import cells_to_grid, is_partial_shard, label_cells
from tvbo.specify.pytree import Bunch

C_VALS = np.array([0.1, 0.2, 0.3])
W_VALS = np.array([1.0, 2.0])


def _axis(name, values):
    return Bunch(name=name, n=len(values), explored_values=np.asarray(values))


def test_single_axis_timeseries_is_labelled_by_parameter():
    """The leading run axis takes the swept parameter's name and values."""
    data = np.zeros((len(C_VALS), 50, 2, 1))
    r = ExplorationResult(
        name="sweep",
        results=data,
        axes=[_axis("model.c", C_VALS)],
        dt=0.1,
        output_names=["x", "y"],
        dims=("time", "variable", "node"),
    )
    assert isinstance(r.results, xr.DataArray)
    assert r.results.dims == ("model.c", "time", "variable", "node")
    np.testing.assert_allclose(r.results.coords["model.c"].values, C_VALS)
    assert list(r.results.coords["variable"].values) == ["x", "y"]


def test_labelling_preserves_shape():
    """Labels are added without reshaping, so positional consumers still work."""
    data = np.zeros((len(C_VALS), 50, 2, 1))
    r = ExplorationResult(
        name="sweep",
        results=data,
        axes=[_axis("model.c", C_VALS)],
        dt=0.1,
        output_names=["x", "y"],
        dims=("time", "variable", "node"),
    )
    assert r.results.shape == data.shape
    assert np.asarray(r.results).shape == data.shape


def test_multi_axis_results_flat_and_grid_expands():
    """A multi-axis payload stays flat under ``point``; ``as_grid`` expands it."""
    n_grid = len(C_VALS) * len(W_VALS)
    data = np.zeros((n_grid, 50, 2, 1))
    r = ExplorationResult(
        name="sweep2",
        results=data,
        axes=[_axis("model.c", C_VALS), _axis("model.w", W_VALS)],
        dt=0.1,
        output_names=["x", "y"],
        dims=("time", "variable", "node"),
    )
    assert r.results.dims == ("point", "time", "variable", "node")
    grid = r.as_grid()
    assert grid.dims == ("model.c", "model.w", "time", "variable", "node")
    np.testing.assert_allclose(grid.coords["model.w"].values, W_VALS)


def test_trials_only_results_are_labelled():
    """A trials-only ensemble has no swept axis but is still labelled."""
    data = np.zeros((4, 50, 2, 1))
    r = ExplorationResult(
        name="ICs",
        results=data,
        axes=[],
        dt=0.1,
        output_names=["x", "y"],
        dims=("time", "variable", "node"),
        n_trials=4,
    )
    assert r.results.dims == ("trial", "time", "variable", "node")
    assert r.as_grid().dims == ("trial", "time", "variable", "node")


def test_scalar_results_are_labelled():
    """Scalar-per-point results are labelled too, and keep ``optimal`` tracking."""
    r = ExplorationResult(
        name="loss",
        results=np.array([3.0, 1.0, 2.0]),
        axes=[_axis("model.c", C_VALS)],
    )
    assert isinstance(r.results, xr.DataArray)
    assert r.results.dims == ("model.c",)
    assert r.optimal.flat_index == 1
    assert r.optimal.value == pytest.approx(1.0)


def test_only_a_swept_cell_is_optimal():
    """One number without axes is its own optimum; of an ensemble's trials none is, since they differ by their draws alone."""
    alone = ExplorationResult(name="s", results=np.asarray(2.5), observable="loss")
    assert (alone.optimal.flat_index, alone.optimal.value) == (0, 2.5)
    assert not ExplorationResult(name="s", results=np.asarray([3.0, 1.0]), n_trials=2, dims=()).optimal


@pytest.mark.parametrize("overlay", [False, True])
def test_a_course_without_swept_axes_is_plotted(overlay):
    alone = ExplorationResult(name="s", results=np.zeros((5, 1, 2)), dims=("time", "variable", "node"), dt=0.1)
    assert len(alone.plot(overlay=overlay).axes[0].lines) == 2


def test_as_grid_never_returns_a_bare_array():
    """A payload that cannot be reshaped into the grid is still labelled.

    The grid shape here disagrees with the payload's leading dim, so the reshape is skipped — previously that fell back to the raw array, handing consumers positional data with no indication anything had gone wrong.
    """
    data = np.zeros((7, 50, 2, 1))  # 7 does not match the 3-point axis
    r = ExplorationResult(
        name="mismatch",
        results=data,
        axes=[_axis("model.c", C_VALS)],
        dt=0.1,
        output_names=["x", "y"],
        dims=("time", "variable", "node"),
    )
    grid = r.as_grid()
    assert isinstance(grid, xr.DataArray)
    assert grid.dims[0] == "point"


def test_none_results_stay_none():
    r = ExplorationResult(name="empty", results=None, axes=[])
    assert r.results is None
    assert r.as_grid() is None


# ── Declared observation axes ───────────────────────────────────────────────────────────


def _grid(values, axes, cell_coords=None, **labels):
    """*values* as a sweep over *axes* lays them out."""
    return cells_to_grid(label_cells(values, axes, cell_coords, name="obs", **labels), axes)


def _stacked(shape, dims=None, ts=None, cell_coords=None):
    return _grid(np.zeros(shape), [_axis("model.c", C_VALS)], cell_coords, dims=dims, times=ts)


def test_declared_dims_name_a_swept_observation():
    """A streamed observation's axes come from what it DECLARED, not from a template.

    `(time, node)` and the positional `(node, mode)` fallback have the same rank, so nothing raises when the guess is wrong — a 1,338-frame BOLD time axis simply comes back named `node`, and every downstream `.sel` is then keyed on the wrong axis.
    """
    da = _stacked((len(C_VALS), 1338, 200), dims=("time", "node"))
    assert da.dims == ("model.c", "time", "node")


def test_declared_dims_win_over_a_matching_time_vector():
    da = _stacked((len(C_VALS), 4, 4), dims=("node_i", "node_j"), ts=np.arange(4.0))
    assert da.dims == ("model.c", "node_i", "node_j")
    assert "time" not in da.coords


@pytest.mark.parametrize("ts", [None, np.arange(40.0)])
def test_an_undeclared_payload_gets_placeholder_axes(ts):
    """Neither a length nor a matching time vector says what an axis is, so a value nothing declares carries no axis name that could be wrong."""
    assert _stacked((len(C_VALS), 40, 3), ts=ts).dims == ("model.c", "obs_d0", "obs_d1")


def test_declared_dims_apply_on_the_sharded_point_path():
    da = _stacked((2, 1338, 200), dims=("time", "node"), cell_coords={"model.c": np.array([0.1, 0.3])})
    assert da.dims == ("point", "time", "node")
    assert list(da.coords["model.c"].values) == [0.1, 0.3]


def test_a_declared_shape_that_does_not_fit_raises():
    """A rank that contradicts the declaration is refused by name, as an unswept observation's is: the positional fallback would name its axes from its shape."""
    with pytest.raises(ValueError, match=r"'obs' declares 1 axis/axes \('time',\)"):
        _stacked((len(C_VALS), 50, 2), dims=("time",), ts=np.arange(50.0))


def test_a_payload_with_no_axes_is_not_a_contradiction():
    """A reduction that collapsed every axis leaves nothing to name."""
    da = _stacked((len(C_VALS),), dims=("node",))
    assert da.dims == ("model.c",)


def test_a_declared_singleton_axis_is_not_squeezed_away():
    """A one-node observation still has a node axis — it declared one."""
    da = _stacked((len(C_VALS), 40, 1), dims=("time", "node"), ts=np.arange(40.0))
    assert da.dims == ("model.c", "time", "node")


def test_full_grid_is_keyed_by_value_when_space_order_differs_from_declared():
    """A full product whose cells arrive in Space (pytree-leaf) order is keyed into the grid BY VALUE, never by a positional reshape.

    When swept axes live on different state sub-objects (dynamics / coupling / graph), Space emits cells in pytree-leaf order, which differs from the declared ``axes_info`` order. A bare ``reshape(grid_sizes)`` then scrambles the surface (each cell reads another cell's value). ``cell_coords`` — the per-cell parameter values in the grid's own order — lets the assembler place each cell at the index its values map to.
    """
    OM, K, V = [10.0, 20.0], [1e-6, 1e-5], [1.0, 10.0]
    axes = [_axis("Osc.omega", OM), _axis("Cpl.a", K), _axis("network.v", V)]
    # Space order = (K, omega, v): K slowest, v fastest — differs from the declared order.
    space_cells = [(o, k, v) for k in K for o in OM for v in V]

    def enc(o, k, v):
        return o * 1000.0 + (6 + np.log10(k)) * 100.0 + v  # unique per (omega, K, v)

    stacked = np.array([enc(o, k, v) for (o, k, v) in space_cells])
    cell_coords = {
        "Osc.omega": [o for (o, k, v) in space_cells],
        "Cpl.a": [k for (o, k, v) in space_cells],
        "network.v": [v for (o, k, v) in space_cells],
    }
    da = _grid(stacked, axes, cell_coords=cell_coords)
    assert da.dims == ("Osc.omega", "Cpl.a", "network.v")
    for o in OM:
        for k in K:
            for v in V:
                got = float(da.sel({"Osc.omega": o, "Cpl.a": k, "network.v": v}).values)
                assert got == pytest.approx(enc(o, k, v)), (o, k, v, got)

    # Without cell_coords the same Space-order data is reshaped positionally and scrambles, so at least one label reads the wrong cell — this is exactly the bug cell_coords fixes.
    bare = _grid(stacked, axes)
    mism = sum(
        float(bare.sel({"Osc.omega": o, "Cpl.a": k, "network.v": v}).values) != enc(o, k, v) for o in OM for k in K for v in V
    )
    assert mism > 0


def test_full_grid_coords_follow_the_declared_order_not_sorted():
    """A descending sweep keeps its DECLARED coordinate order.

    The unstack pivot sorts its index ascending, so the grid is reindexed back onto the declared values — an annealing-style descending axis must not come back sorted.
    """
    C, W = [0.3, 0.1, 0.2], [2.0, 1.0]
    cells = [(c, w) for w in W for c in C]  # arrival order differs from the declared axis order
    stacked = np.array([10 * c + w for (c, w) in cells])
    da = _grid(
        stacked,
        [_axis("model.c", C), _axis("model.w", W)],
        cell_coords={"model.c": [c for c, _ in cells], "model.w": [w for _, w in cells]},
    )
    assert list(da.dims) == ["model.c", "model.w"]
    assert list(da.coords["model.c"].values) == C
    assert list(da.coords["model.w"].values) == W
    assert float(da.sel({"model.c": 0.1, "model.w": 2.0}).values) == pytest.approx(3.0)


def test_single_axis_full_grid_places_scrambled_cells_by_value():
    """One swept axis pivots without a MultiIndex (unstack needs one); placement is still by value."""
    C = [0.3, 0.1, 0.2]
    da = _grid(
        np.array([1.0, 2.0, 3.0]),
        [_axis("model.c", C)],
        cell_coords={"model.c": [0.1, 0.2, 0.3]},
    )
    assert list(da.coords["model.c"].values) == C
    assert float(da.sel({"model.c": 0.1}).values) == 1.0


def test_full_grid_with_incomplete_cell_coords_raises():
    """Placement by value needs every declared axis in ``cell_coords`` — a missing one means the caller's coordinate readback failed (e.g. a seed axis whose grid column is the ``dynamics._noise_seed`` state leaf, not the declared label). Falling back to a positional reshape here is what once wrote a seed-major (seed, r_s) fan into an (r_s, seed)-labelled container, so the mismatch raises instead."""
    axes = [_axis("model.c", [0.1, 0.2]), _axis("execution.random_seed", [0, 1, 2])]
    cell_coords = {
        "model.c": [0.1, 0.1, 0.1, 0.2, 0.2, 0.2],
        "dynamics._noise_seed": [0, 1, 2, 0, 1, 2],
    }
    with pytest.raises(ValueError, match="execution.random_seed"):
        _grid(np.arange(6.0), axes, cell_coords=cell_coords)


def test_full_grid_with_colliding_cell_coords_raises():
    """Per-cell values that do not identify cells uniquely cannot place the grid."""
    with pytest.raises(ValueError, match="uniquely"):
        _grid(
            np.zeros(2),
            [_axis("model.c", [0.1, 0.2])],
            cell_coords={"model.c": [0.1, 0.1]},
        )


def _expl(cell_counts, axis_sizes, **kw):
    """An ExplorationResult carrying *cell_counts* cells over axes of *axis_sizes*."""
    axes = [Bunch(name=f"ax{i}", explored_values=np.arange(n, dtype=float), n=n) for i, n in enumerate(axis_sizes)]
    coords = {f"ax{i}": np.zeros(cell_counts) for i in range(len(axis_sizes))}
    return ExplorationResult(name="sweep", axes=axes, cell_coords=coords, **kw)


def test_a_whole_sweep_is_not_mistaken_for_an_hpc_shard():
    """`cell_coords` is set for every keyed sweep, so presence alone must not mean "shard".

    Reading it as a shard marker made `save()` skip the YAML provenance sidecar for every local sweep — silently, since the write is best-effort. The run then claimed to be self-describing while shipping only the .h5.
    """
    assert is_partial_shard(_expl(6, [2, 3])) is False


def test_a_partial_slice_is_a_shard():
    """Fewer cells than the Cartesian product is what actually makes a run one task's slice."""
    assert is_partial_shard(_expl(2, [2, 3])) is True


def test_an_undecidable_exploration_defaults_to_writing_provenance():
    """No axes means the cell count proves nothing; a redundant sidecar beats a missing one."""
    assert is_partial_shard(ExplorationResult(name="sweep", cell_coords={"ax0": np.zeros(3)})) is False
    assert is_partial_shard(ExplorationResult(name="sweep")) is False


def test_the_producer_declaration_beats_the_cell_count():
    """A branch shard's axis `n` comes from the already-sliced index, so counting says "whole run".

    Only the generated script knows — it holds `kwargs['shard']` — so a declared `is_shard` wins over the fallback in both directions.
    """
    assert is_partial_shard(_expl(6, [2, 3], is_shard=True)) is True
    assert is_partial_shard(_expl(2, [2, 3], is_shard=False)) is False


def test_scalar_cell_coords_do_not_take_the_run_down_with_them():
    """`is_shard` is computed before anything is written, so raising here discards the results."""
    scalar = ExplorationResult(name="sweep", axes=[Bunch(name="g", n=3)], cell_coords={"g": 0.5})
    assert is_partial_shard(scalar) is False


def test_an_axis_is_read_however_the_producer_shaped_it():
    """Dict axes and values-only axes are both legal here, as they are everywhere else in the module."""
    as_dict = ExplorationResult(name="sweep", axes=[{"name": "g", "n": 20}], cell_coords={"g": np.zeros(5)})
    values_only = ExplorationResult(
        name="sweep", axes=[Bunch(name="g", explored_values=np.arange(20.0))], cell_coords={"g": np.zeros(5)}
    )
    assert is_partial_shard(as_dict) is True
    assert is_partial_shard(values_only) is True


def test_a_non_numeric_axis_still_labels_rather_than_raising():
    """Placement subtracts coordinates, which strings cannot do.

    Newly reachable: `cell_coords` is now set for every sweep, so a full grid over `integration.method` reaches the by-value placement it used to skip. The TypeError escaped `as_grid` entirely rather than falling back to the positional reshape.
    """
    axes = [Bunch(name="integration.method", explored_values=np.array(["heun", "euler"], dtype=object), n=2)]
    coords = {"integration.method": np.array(["heun", "euler"], dtype=object)}
    da = _grid(np.zeros((2, 5)), axes, cell_coords=coords)
    assert da is not None and da.dims[0] == "integration.method"


def test_axis_points_ride_along_keyed_by_point_index():
    """An array-valued axis's materialised points ride along, keyed by point index.

    The grid coordinate is that same index, and alone it dies with the builder that made it. Scalar axes carry nothing extra, so the producer may hand over its whole axis table.
    """
    mats = np.stack([np.full((2, 2), 10.0), np.full((2, 2), 20.0)])
    r = ExplorationResult(
        name="sweep",
        axes=[_axis("net.length", [0, 1])],
        axis_points={"net.length": mats, "model.c": np.array([0.1, 0.2])},
    )
    assert set(r.axis_points) == {"net.length"}
    pts = r.axis_points["net.length"]
    assert pts.dims == ("net.length", "node_i", "node_j")
    assert list(pts.coords["net.length"].values) == [0, 1]
    np.testing.assert_allclose(pts.sel({"net.length": 1}).values, np.full((2, 2), 20.0))

    vec = ExplorationResult(name="s", axis_points={"ctrl": np.zeros((3, 5))})
    assert vec.axis_points["ctrl"].dims == ("ctrl", "node")


MATS = np.stack([np.full((2, 2), 10.0), np.full((2, 2), 20.0)])


def _matrix_sweep_result(cells, is_shard):
    """An ExperimentResult holding *cells* of a 2-point matrix-valued sweep."""
    from types import SimpleNamespace

    from tvbo.run.results.experiment import ExperimentResult

    expl = ExplorationResult(
        name="sweep",
        results=np.zeros((len(cells), 5)),
        axes=[_axis("net.length", [0, 1])],
        dt=0.1,
        cell_coords={"net.length": np.asarray(cells)},
        axis_points={"net.length": MATS},
        is_shard=is_shard,
    )
    src = SimpleNamespace(network=SimpleNamespace(node_labels=["r0", "r1"]))
    return ExperimentResult(explorations={"sweep": expl}, source=src)


def test_save_writes_the_labelled_axis_points_sidecar(tmp_path):
    """The sidecar lands beside the grid, aligned with its dim and labelled by region."""
    written = _matrix_sweep_result([0, 1], is_shard=False).save(str(tmp_path), compress=False, record_only=False)
    h5 = [p for p in written if p.endswith(".h5")]
    assert h5, f"expected an .h5 result, got {written}"
    ds = xr.open_dataset(h5[0], engine="h5netcdf")
    try:
        pts = ds["axis_points__net.length"]
        assert pts.dims == ("net.length", "node_i", "node_j")
        np.testing.assert_allclose(pts.values, MATS)
        assert list(pts.coords["node_i"].values) == ["r0", "r1"]
        assert list(pts.coords["node_j"].values) == ["r0", "r1"]
    finally:
        ds.close()


def test_shards_carry_the_sidecar_through_the_gather_pass(tmp_path):
    """Each shard writes the sweep-wide axis table, and reassembly carries it to the grid.

    The gather pass lifts the table past its point-concat (tiling it per shard would be nonsense) and re-attaches it to the pivoted grid, so the gathered artifact recovers WHICH matrix a cell used exactly like a local run's.
    """
    from tvbo.run.results.shards import reassemble_experiment_results

    for i, cell in enumerate([0, 1]):
        _matrix_sweep_result([cell], is_shard=True).save(str(tmp_path / f"shard{i}"), compress=False, record_only=False)

    written = reassemble_experiment_results(str(tmp_path), str(tmp_path / "gathered"), pattern="**/result.h5", compress=False)
    ds = xr.open_dataset(written[0], engine="h5netcdf")
    try:
        pts = ds["axis_points__net.length"]
        assert pts.dims == ("net.length", "node_i", "node_j")
        np.testing.assert_allclose(pts.values, MATS)
        assert "net.length" in ds["results"].dims
    finally:
        ds.close()


def _paired_matrix_result(cells, is_shard):
    """An ExperimentResult holding *cells* of a sweep that pairs three matrices with three gains, the first matrix twice."""
    from types import SimpleNamespace

    from tvbo.run.results.experiment import ExperimentResult

    cells = np.asarray(cells)
    expl = ExplorationResult(
        name="sweep",
        results=cells[:, None] * np.ones((1, 5)),
        axes=[_axis("net.length", [0, 1, 2]), _axis("M.g", [0.5, 0.1, 0.3])],
        dt=0.1,
        cell_coords={"net.length": cells, "M.g": np.asarray([0.5, 0.1, 0.3])[cells]},
        axis_points={"net.length": np.stack([MATS[0], MATS[1], MATS[0]])},
        is_shard=is_shard,
    )
    src = SimpleNamespace(network=SimpleNamespace(node_labels=["r0", "r1"]))
    return ExperimentResult(explorations={"sweep": expl}, source=src)


@pytest.mark.parametrize("gathered", [False, True], ids=["whole-run", "gathered"])
def test_each_point_of_a_paired_sweep_names_the_matrix_it_ran_with(tmp_path, gathered):
    """Its points stay flat, so the axis is a coordinate on them, which the table of matrices must not displace."""
    from tvbo.run.results.shards import reassemble_experiment_results

    if gathered:
        for i in range(3):
            for path in _paired_matrix_result([i], is_shard=True).save(
                str(tmp_path / f"part{2 - i}"), compress=False, record_only=False
            ):
                if path.endswith(".h5"):
                    record = {"provenance": {"activities": [{"command": f"tvbo run r.yaml --shard {i}/3"}]}}
                    Path(path).with_suffix(".yaml").write_text(yaml.safe_dump(record))
        out = str(tmp_path / "gathered")
        written = reassemble_experiment_results(str(tmp_path), out, pattern="**/result.h5", compress=False, paired=True)
    else:
        written = _paired_matrix_result([0, 1, 2], is_shard=False).save(str(tmp_path), compress=False, record_only=False)
    with xr.open_dataset(next(p for p in written if p.endswith(".h5")), engine="h5netcdf") as ds:
        assert ds["net.length"].dims == ds["M.g"].dims == ("point",)
        assert ds["net.length"].values.tolist() == [0, 1, 2] and ds["M.g"].values.tolist() == [0.5, 0.1, 0.3]
        assert ds["axis_points__net.length"].dims == ("net.length__point", "node_i", "node_j")
        np.testing.assert_allclose(ds["results"].values[:, 0], [0, 1, 2])


def _object_array(values):
    """An object-dtype array holding *values* — how a matrix-valued axis's points arrive."""
    out = np.empty(len(values), dtype=object)
    out[:] = list(values)
    return out


@pytest.mark.parametrize(
    "cells,grid",
    [
        (_object_array([np.full((2, 2), c) for c in (0.1, 0.2)]), np.arange(2)),
        (_object_array([np.zeros((2, 2))]), _object_array([np.zeros((2, 2)), np.ones((2, 2))])),
        (_object_array([np.zeros((3, 3))]), _object_array([np.zeros((2, 2)), np.ones((2, 2))])),
    ],
    ids=["index-declared-grid", "matrices-both-sides", "mismatched-width"],
)
def test_array_valued_points_are_refused_and_name_the_upstream_conversion(cells, grid):
    """A grid coordinate holds scalars, so array-valued points cannot be placed here at all.

    An axis of whole matrices coordinates on the point INDEX, and only the generated script holds the materialised points to convert against — so the container refuses and names that conversion. Matching the matrices here instead would place the cells against a coordinate they do not share, and the surface would come out keyed on something no reader can select by.
    """
    from tvbo.run.results.grid import _axis_positions

    with pytest.raises(ValueError, match="different currencies"):
        _axis_positions(cells, grid, "network.edges.length", "theta")


def test_a_value_far_from_every_grid_point_refuses_to_snap():
    """Nearest-match is a round-trip canonicalization, not a fallback.

    A value no storage round-trip could produce means the column is mispaired with its axis (or the grid changed under the cells); snapping it would relabel the surface silently. A genuine float32 round-trip of a declared float64 value stays inside the tolerance and places normally.
    """
    from tvbo.run.results.grid import _axis_positions

    with pytest.raises(ValueError, match="round-trip"):
        _axis_positions(np.array([0.1, 0.25]), np.array([0.1, 0.2]), "model.c", "obs")

    roundtripped = np.array([0.1, 0.2], dtype=np.float32).astype(float)
    assert list(_axis_positions(roundtripped, np.array([0.1, 0.2]), "model.c", "obs")) == [0, 1]


def test_point_indices_are_placed_through_the_ordinary_numeric_path():
    """Converted upstream, a matrix axis is just an integer axis, placed by value like any other.

    Fed a scrambled cell order, the placement recovers the declared order rather than the arrival order — the property the whole by-value rule exists for.
    """
    from tvbo.run.results.grid import _axis_positions

    order = [2, 0, 4, 1, 3]
    assert list(_axis_positions(np.asarray(order), np.arange(5), "network.edges.length", "theta")) == order


def test_axis_positions_matches_nearest_without_a_dense_distance_matrix():
    """Nearest-value matching must agree with the brute-force argmin on an unsorted grid, and must scale to a sweep whose cells-by-points distance matrix would not fit in memory."""
    from tvbo.run.results.grid import _axis_positions

    grid = np.array([0.3, -1.0, 2.5, 0.0, 7.0])
    cells = np.array([0.3, 7.0, -1.0, 0.0, 2.5, 0.0])
    brute = np.abs(cells[:, None] - grid[None, :]).argmin(axis=1)
    assert list(_axis_positions(cells, grid, "model.c", "obs")) == list(brute)
    assert list(_axis_positions(np.array([4.0, 4.0]), np.array([4.0]), "model.c", "obs")) == [0, 0]
    seeds = np.arange(1000, dtype=float)
    big = np.tile(seeds, 3000)  # 3e6 cells: a dense matrix would be 24 GB
    assert np.array_equal(_axis_positions(big, seeds, "execution.random_seed", "obs"), big.astype(int))

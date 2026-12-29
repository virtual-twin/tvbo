"""An array-valued sweep axis whose declared points repeat keeps every cell, run on tvboptim.

A control-mask sweep declares one per-node vector per (strategy, count), and strategies that select the same nodes declare the same vector more than once: every strategy's zero-count mask is the uncontrolled run. A cell's coordinate on such an axis is the index of the point it was built from, read off the sweep's own enumeration, so the cells of a repeated point stay apart instead of all landing on its first copy and colliding there.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ZERO, ONE, TWO = np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0])
POINTS = np.stack([ZERO, ONE, ZERO, TWO, ZERO])
DRIVES = [0.0, 0.2]


def _sweep(mode="product", **axes):
    """A sweep state over *axes* (an array-valued one in a group of its own, as codegen binds it), its ``Space`` and the label each axis was declared as."""
    pytest.importorskip("tvboptim")
    from tvboptim.types import DataAxis, Space

    state = {name: DataAxis(values, group=name if np.ndim(values) > 1 else None) for name, values in axes.items()}
    return state, Space(dict(state), mode=mode), {id(axis): name for name, axis in state.items()}


def _coordinates(state, mode, labels, cells=slice(None)):
    from tvbo.generate.backends.tvboptim.callbacks import cell_coordinates

    return cell_coordinates(state, mode, cells, labels)


@pytest.mark.backend_tvboptim
def test_every_cell_is_indexed_by_the_point_it_was_built_from():
    """Five masks, three of them equal, times two drives: the ten cells take the ten (mask index, drive) pairs, and each index names the mask its cell holds."""
    state, space, labels = _sweep(k=POINTS, c=DRIVES)
    coords = _coordinates(state, "product", labels)
    assert sorted(zip(coords["k"].tolist(), np.round(coords["c"], 6).tolist(), strict=True)) == [
        (k, c) for k in range(5) for c in DRIVES
    ]
    for cell, k, c in zip(space, coords["k"], coords["c"], strict=True):
        np.testing.assert_array_equal(np.asarray(cell["k"]), POINTS[k])
        assert float(cell["c"]) == pytest.approx(c)


@pytest.mark.backend_tvboptim
def test_two_axes_with_repeated_points_keep_their_cells_apart():
    """Two crossed mask axes, each declaring the zero mask twice: the four cells take the four index pairs."""
    state, _, labels = _sweep(a=np.stack([ZERO, ZERO]), b=np.stack([ZERO, ZERO]))
    coords = _coordinates(state, "product", labels)
    assert sorted(zip(coords["a"].tolist(), coords["b"].tolist(), strict=True)) == [(0, 0), (0, 1), (1, 0), (1, 1)]


@pytest.mark.backend_tvboptim
def test_paired_axes_index_their_points_in_declared_order():
    state, _, labels = _sweep("zip", k=POINTS, c=[0.0, 0.1, 0.2, 0.3, 0.4])
    coords = _coordinates(state, "zip", labels)
    assert coords["k"].tolist() == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(coords["c"], [0.0, 0.1, 0.2, 0.3, 0.4])


@pytest.mark.backend_tvboptim
def test_a_shard_reads_its_own_cells_of_the_same_index():
    """A shard's coordinates are its slice of the whole sweep's, so three shards name every cell once."""
    state, _, labels = _sweep(k=POINTS, c=DRIVES)
    whole = _coordinates(state, "product", labels)
    for shard in range(3):
        cells = slice(shard, None, 3)
        part = _coordinates(state, "product", labels, cells)
        for name in ("k", "c"):
            np.testing.assert_array_equal(part[name], whole[name][cells])


xr = pytest.importorskip("xarray")

SPEC = """
id: 1
label: Per-node rate masks
dynamics:
  name: MaskDecay
  parameters:
    k: {value: 0.0, heterogeneous: true, shape: "(n_nodes,)"}
    c: {value: 0.0}
  state_variables:
    x: {equation: {rhs: "-k*x + c"}, initial_value: 0.7}
network:
  label: Trio
  number_of_nodes: 3
integration: {method: euler, step_size: 0.5, duration: 4.0, unit: ms}
observations:
  x_last:
    label: Final x
    source: [x]
    aggregation: last
explorations:
  masks:
    label: Rate mask x drive
    mode: product
    space:
      - parameter: MaskDecay.k
        builder:
          callable: {name: masks, module: mask_builder}
      - parameter: MaskDecay.c
        explored_values: [0.0, 0.2]
"""


def _final_x(k: np.ndarray, c: float) -> np.ndarray:
    """The state after the eight Euler steps of the run, per node."""
    x = np.full_like(k, 0.7)
    for _ in range(8):
        x = x + 0.5 * (-k * x + c)
    return x


def _run(tmp_path, monkeypatch, **options) -> list[Path]:
    """Run the mask sweep on tvboptim under *options* and return the containers it has written so far."""
    pytest.importorskip("jax")
    pytest.importorskip("tvboptim")
    from tvbo import SimulationExperiment
    from tvbo.run.study.experiment import run_experiment
    from tvbo.run.study.options import RunOptions, results_root

    (tmp_path / "mask_builder.py").write_text(
        "import numpy as np\n\ndef masks():\n    return np.array(" + repr((0.5 * POINTS).tolist()) + ")\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "mask_builder", raising=False)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(SPEC, encoding="utf-8")
    run_options = RunOptions(backend="tvboptim", **options)
    run_experiment(SimulationExperiment.from_string(SPEC), str(recipe), tmp_path / "results", options=run_options)
    return sorted(Path(results_root(str(recipe), tmp_path / "results")).glob("*_result.h5"))


@pytest.mark.backend_tvboptim
def test_a_mask_sweep_with_repeated_masks_runs_every_cell(tmp_path, monkeypatch):
    """Five masks, three of them all-zero, times two drives: the container holds all ten cells, each at its own mask's final state."""
    (container,) = _run(tmp_path, monkeypatch)
    with xr.open_dataset(container, engine="h5netcdf") as ds:
        final = ds["x_last"].load().squeeze()
    assert dict(final.sizes) == {"MaskDecay.k": 5, "MaskDecay.c": 2, "node": 3}, dict(final.sizes)
    for i, mask in enumerate(0.5 * POINTS):
        for c in (0.0, 0.2):
            np.testing.assert_allclose(final.isel({"MaskDecay.k": i}).sel({"MaskDecay.c": c}), _final_x(mask, c), rtol=1e-5)


@pytest.mark.backend_tvboptim
def test_the_shards_of_a_mask_sweep_name_every_cell_once(tmp_path, monkeypatch):
    """Three shards of the ten cells: each shard reads its own cells of the one index, so together they name the ten (mask, drive) cells once each."""
    named = []
    for i in range(3):
        containers = _run(tmp_path, monkeypatch, shard=(i, 3))
    for container in containers:
        with xr.open_dataset(container, engine="h5netcdf") as ds:
            named += zip(ds["MaskDecay.k"].values.tolist(), ds["MaskDecay.c"].values.round(6).tolist(), strict=True)
    assert sorted(named) == [(k, c) for k in range(5) for c in (0.0, 0.2)]

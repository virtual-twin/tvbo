"""A cell of a sweep is the run of the experiment at that cell's values, on every backend that sweeps: the same axes, labels, sampling times and values, for one variable or several and one node or several, so what reads a run reads a cell."""

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.run.integrate import record_explorations

RATES = (0.5, 1.0, 2.0)
WEIGHTS = ((0.0, 0.6, 0.2), (0.1, 0.0, 0.9), (0.4, 0.3, 0.0))


OBSERVATIONS = {
    "subsampled": {"iri": "tvbo:observation_models/SubSample", "source": ["x"], "period": 0.5},
    "averaged": {"iri": "tvbo:observation_models/temporal_average_tvboptim", "source": ["x"], "period": 0.5},
    "over_nodes": {"iri": "tvbo:observation_models/GlobalAverage", "source": ["x"], "period": 0.5},
    "mean": {"source": ["x"], "aggregation": "mean"},
}


def _experiment(n_variables, n_nodes, a=1.0, observations=None, **explorations):
    """*n_nodes* coupled relaxations at rate *a*, each followed by *n_variables* - 1 further states."""
    states = {"x": {"equation": {"rhs": "b - a * x + c"}, "initial_value": 0.5, "coupling_variable": True}}
    states |= {f"y{k}": {"equation": {"rhs": f"x - {k} * y{k}"}, "initial_value": 0.1 * k} for k in range(1, n_variables)}
    network = {
        "nodes": [{"id": i, "label": f"n{i}", "state": {"x": {"value": float(i)}}} for i in range(n_nodes)],
        "edges": [
            {"source": j, "target": i, "directed": True, "parameters": {"weight": WEIGHTS[i][j]}}
            for i in range(n_nodes)
            for j in range(n_nodes)
            if i != j
        ],
        "coupling": {"c": {"iri": "tvbo:coupling_functions/Linear"}},
    }
    return SimulationExperiment(
        dynamics={
            "name": "M",
            "parameters": {"a": {"value": a}, "b": {"value": 2.0}},
            "state_variables": states,
            "coupling_inputs": {"c": {}},
        },
        network=network,
        integration={"method": "Heun", "step_size": 0.1, "duration": 2.0, "transient_time": 0.5},
        execution={"precision": "float64"},
        observations=observations or {},
        explorations=explorations,
    )


def _assert_same(cell, alone):
    """*cell* has the axes, the labels and the values of *alone*."""
    assert cell.dims == alone.dims
    for axis in alone.dims:
        assert (axis in cell.coords) == (axis in alone.coords), axis
        if axis in alone.coords:
            assert cell.coords[axis].values.tolist() == pytest.approx(alone.coords[axis].values.tolist())
    np.testing.assert_allclose(cell.values, alone.values, rtol=1e-12, atol=1e-12)


def _axis(name, values):
    return {name: {"parameter": name, "explored_values": list(values)}}


@pytest.fixture(params=["tvboptim", "pyrates"])
def backend(request):
    pytest.importorskip(request.param)
    return request.param


@pytest.mark.parametrize(("n_variables", "n_nodes"), [(1, 3), (3, 3), (2, 3), (1, 1), (3, 1)])
def test_a_cell_is_the_run_at_its_values(backend, n_variables, n_nodes):
    sweep = {"space": _axis("M.a", RATES)}
    grid = _experiment(n_variables, n_nodes, sweep=sweep).run(backend).explorations["sweep"].as_grid()
    for a in RATES:
        alone = _experiment(n_variables, n_nodes, a=a).run(backend).integration.data
        cell = grid.sel({"M.a": a})
        assert alone.dims == ("time", "variable", "node")
        _assert_same(cell, alone)


def test_every_cell_of_a_grid_stands_at_its_values(backend):
    """The uncoupled relaxation ends at ``b/a + (x0 - b/a) exp(-a t)``, whichever axis the backend runs through first."""
    sweep = {"space": _axis("M.a", RATES) | _axis("M.b", (3.0, 4.0))}
    grid = _experiment(1, 1, sweep=sweep).run(backend).explorations["sweep"].as_grid()
    assert grid.dims[:2] == ("M.a", "M.b")
    for a in RATES:
        for b in (3.0, 4.0):
            end = grid.sel({"M.a": a, "M.b": b, "variable": "x"}).isel(time=-1).item()
            assert end == pytest.approx(b / a - b / a * np.exp(-a * 2.5), abs=5e-3)


def test_a_cell_of_a_sweep_beside_a_continuation_is_the_run_at_its_values():
    """The Python integrator runs the explorations of an experiment whose continuations another program computes."""
    grid = record_explorations(_experiment(3, 1, sweep={"space": _axis("M.a", RATES)}))["sweep"].as_grid()
    for a in RATES:
        alone = _experiment(3, 1, a=a).run("python").integration.data.sel(variable=["x"])
        _assert_same(grid.sel({"M.a": a}), alone)


@pytest.mark.parametrize("name", OBSERVATIONS)
@pytest.mark.parametrize("asked", ["observable", "record"])
def test_a_swept_observation_is_the_one_of_the_run(name, asked):
    """Its sampling times and its variable's name included, whether the exploration is scored by it or records it."""
    pytest.importorskip("tvboptim")
    observations = {name: OBSERVATIONS[name]}
    wanted = {"observable": {"function": name}} if asked == "observable" else {"record": [name]}
    sweep = _experiment(2, 3, observations=observations, sweep={"space": _axis("M.a", RATES)} | wanted)
    swept = sweep.run("tvboptim").explorations["sweep"]
    grid = swept.as_grid() if asked == "observable" else swept.observations[name]
    for a in RATES:
        alone = _experiment(2, 3, a=a, observations=observations).run("tvboptim").integration.observations[name]
        _assert_same(grid.sel({"M.a": a}), getattr(alone, "ys", alone))


def test_a_recorded_variable_is_its_column_of_the_run():
    pytest.importorskip("tvboptim")
    sweep = {"space": _axis("M.a", RATES), "record": ["y1"]}
    grid = _experiment(2, 3, sweep=sweep).run("tvboptim").explorations["sweep"].observations["y1"]
    for a in RATES:
        alone = _experiment(2, 3, a=a).run("tvboptim").integration.data.sel(variable="y1")
        _assert_same(grid.sel({"M.a": a}), alone)

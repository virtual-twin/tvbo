"""A cell of a sweep is the run of the experiment at that cell's values, on every backend that sweeps: the same axes, labels, sampling times and values, for one variable or several and one node or several, so what reads a run reads a cell."""

import numpy as np
import pytest

from tvbo import SimulationExperiment

RATES = (0.5, 1.0, 2.0)
WEIGHTS = ((0.0, 0.6, 0.2), (0.1, 0.0, 0.9), (0.4, 0.3, 0.0))


def _experiment(n_variables, n_nodes, a=1.0, **explorations):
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
        explorations=explorations,
    )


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
        assert cell.dims == alone.dims == ("time", "variable", "node")
        for axis in alone.dims:
            assert cell.coords[axis].values.tolist() == pytest.approx(alone.coords[axis].values.tolist())
        np.testing.assert_allclose(cell.values, alone.values, rtol=1e-12, atol=1e-12)


def test_every_cell_of_a_grid_stands_at_its_values(backend):
    """The uncoupled relaxation ends at ``b/a + (x0 - b/a) exp(-a t)``, whichever axis the backend runs through first."""
    sweep = {"space": _axis("M.a", RATES) | _axis("M.b", (3.0, 4.0))}
    grid = _experiment(1, 1, sweep=sweep).run(backend).explorations["sweep"].as_grid()
    assert grid.dims[:2] == ("M.a", "M.b")
    for a in RATES:
        for b in (3.0, 4.0):
            end = grid.sel({"M.a": a, "M.b": b, "variable": "x"}).isel(time=-1).item()
            assert end == pytest.approx(b / a - b / a * np.exp(-a * 2.5), abs=5e-3)

"""A network whose connections are in a matrix and not in a list of edges is integrated coupled by the Python backend, which builds a graph from it.

The generator returns labels beside the matrices, so the network lists its nodes and no edge. The matrix is asymmetric, so a transposed connectome does not pass.
"""

import numpy as np
import pytest
import xarray as xr

from tvbo import Network, SimulationExperiment

WEIGHTS = np.array([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.5, 0.0]])
LENGTHS = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 3.0, 0.0]])


def chain(delayed=1.0, **_):
    """Node 0 drives node 1, which drives node 2; rows receive."""
    return {"weights": WEIGHTS, "lengths": LENGTHS * delayed, "node_labels": ["first", "second", "third"]}


def _run(backend, delayed):
    experiment = SimulationExperiment(
        dynamics={
            "name": "Relaxation",
            "parameters": {"drive": {"value": 1.0}},
            "coupling_inputs": {"c": {}},
            "state_variables": {"v": {"initial_value": 0.0, "coupling_variable": True, "equation": {"rhs": "drive + c - v"}}},
        },
        network={
            "number_of_nodes": 3,
            "parameters": {"conduction_speed": {"value": 3.0, "unit": "mm_per_ms"}},
            "coupling": {
                "Linear": {"name": "Linear", "delayed": delayed, "parameters": {"a": {"value": 0.7}, "b": {"value": 0.0}}}
            },
            "graph_generator": {
                "name": "chain",
                "builder": {"name": "chain", "module": __name__},
                "parameters": {"delayed": {"value": float(delayed)}},
            },
        },
        integration={"method": "euler", "step_size": 0.005, "duration": 5.0},
    )
    result = experiment.run(backend)
    data = next(d for d in (getattr(result.integration, "data", None), result.integration) if isinstance(d, xr.DataArray))
    return np.asarray(data).reshape(data.shape[0], -1)[-1]


@pytest.mark.parametrize("delayed", [False, True])
def test_a_generated_network_is_integrated_coupled(delayed):
    expected, state = _run("tvboptim", delayed), _run("python", delayed)
    assert expected[1] > expected[0] + 0.3
    np.testing.assert_allclose(state, expected, rtol=1e-6)


def test_nodes_that_nothing_connects_make_a_graph_without_a_matrix(monkeypatch):
    """A mesh lists its nodes and no connection, and a matrix of all their pairs would not fit in memory."""
    network = Network(nodes=[{"id": 0, "label": "a"}, {"id": 1, "label": "b"}])
    monkeypatch.setattr(
        type(network),
        "matrix",
        lambda _, name, **__: pytest.fail("the graph allocated a matrix") if name == "weight" else None,
    )
    graph = network.create_graph()
    assert dict(graph.nodes(data="label")) == {0: "a", 1: "b"} and not graph.edges

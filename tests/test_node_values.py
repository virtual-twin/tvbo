"""What a node sets for itself reaches every backend that lists `NodeValues`, and a network of different dynamics runs only where `MixedDynamics` is listed."""

import numpy as np
import pytest

from tvbo import SimulationExperiment

from .refusals import refuses

BACKENDS = ["python", "jax", "tvb", "pyrates"]


def _network(rhs="-a*x + c", name="a", values=(0.5, 1.0, 2.0), labels=("n0", "n1", "n2"), others=None, **model):
    """Three nodes in a ring, each with its own opening and its own *name*; *others* are the dynamics of the last node."""
    nodes = [
        {"id": row, "label": label, "parameters": {name: {"value": value}}, "state": {"x": {"value": 1.0 - row}}}
        for row, (label, value) in enumerate(zip(labels, values, strict=True))
    ]
    leak = {
        "name": "Leak",
        "parameters": {"a": {"value": 1.0}},
        "state_variables": {"x": {"equation": {"rhs": rhs}, "initial_value": 0.5, "coupling_variable": True}},
        "coupling_inputs": {"c": {}},
        **model,
    }
    network = {
        "nodes": nodes,
        "edges": [
            {"source": row, "target": (row + 1) % 3, "directed": True, "parameters": {"weight": 0.5}} for row in range(3)
        ],
        "coupling": {"Linear": {"iri": "tvbo:Linear", "delayed": False}},
    }
    if others:
        network["dynamics"] = {"Leak": leak, others["name"]: {**leak, **others}}
        for node, runs in zip(nodes, ("Leak", "Leak", others["name"]), strict=True):
            node["dynamics"] = runs
    return SimulationExperiment(
        **({} if others else {"dynamics": leak}),
        network=network,
        integration={"method": "Heun", "step_size": 0.1, "duration": 1.0},
        execution={"precision": "float64"},
    )


def _states(experiment, backend):
    return np.asarray(experiment.run(backend).integration.data, dtype=float).reshape(10, 3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "declared",
    [
        {"labels": ("a.b", "op", "n2")},
        {"rhs": "-a*x + c + b", "name": "b", "values": (10.0, 20.0, 30.0), "parameters": {"a": {"value": 1.0}, "b": {}}},
        {"rhs": "-k*x + c", "derived_parameters": {"k": {"equation": {"rhs": "2*a"}}}},
    ],
    ids=["labels a template cannot have", "a parameter only the nodes give a value", "a parameter derived from the node's"],
)
def test_a_backend_gives_each_node_its_own_values(backend, declared):
    for package in ("tvboptim", {"tvb": "tvb.simulator"}.get(backend, backend)):
        if package != "python":
            pytest.importorskip(package)
    np.testing.assert_allclose(_states(_network(**declared), backend), _states(_network(**declared), "tvboptim"), atol=1e-12)


CUBIC = {"name": "Cubic", "state_variables": {"x": {"equation": {"rhs": "-a*x**3 + c"}, "coupling_variable": True}}}


def test_a_network_of_different_dynamics_keeps_the_values_of_each_node():
    pytest.importorskip("tvboptim")
    pytest.importorskip("pyrates")
    ours, reference = (_states(_network(others=CUBIC), backend) for backend in ("tvboptim", "pyrates"))
    np.testing.assert_allclose(ours, reference, atol=1e-12)
    assert abs(ours - _states(_network(others=CUBIC, values=(1.0, 1.0, 1.0)), "tvboptim")).max() > 0.01


@pytest.mark.parametrize("backend", ["python", "jax", "tvb"])
def test_a_backend_of_one_dynamics_refuses_a_network_of_several(backend):
    refuses(lambda: _network(others=CUBIC), backend, "MixedDynamics", "the nodes that run Cubic beside Leak")


def test_networkdynamics_reads_an_indexed_local_state_named_x():
    from tvbo.generate.backends.networkdynamics.adapter import node_expression
    from tvbo.specify.datamodel import Coupling, Dynamics

    model = Dynamics(name="Two", state_variables={name: {"equation": {"rhs": "0"}} for name in ("x", "y")})
    coupling = Coupling(name="c", incoming_states=["x", "y"], post_expression={"rhs": "gx - x_i[0]*x_i[1]"})
    expression, read = node_expression("gx - x_i[0]*x_i[1]", coupling, model)
    assert expression.replace(" ", "") == "gx-x_i*y_i"
    assert read == ["x", "y"]

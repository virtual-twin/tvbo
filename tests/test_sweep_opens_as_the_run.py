"""A sweep that carries its settled state on opens as the experiment's own run does: at the declared start, with the parameters another run or an analysis hands over.

tvboptim's scan prepares the network itself, so whatever a run writes on its prepared state has to be on the network the scan is given. The model is bistable (dx/dt = a + b (x - x^3)), so a scan that opens at the model's default start settles on the other branch, near +1 instead of -1.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment

BISTABLE = {
    "id": 1,
    "dynamics": {
        "name": "Bistable",
        "parameters": {"a": {"value": 0.0}, "b": {"value": 1.0}},
        "state_variables": {"x": {"equation": {"rhs": "a + b * (x - x**3)"}, "initial_value": 0.1}},
    },
    "integration": {"method": "Heun", "step_size": 0.01, "duration": 10.0, "transient_time": 0.0},
    "observations": {
        "x_mean": {"source": ["x"], "pipeline": [{"name": "mean", "callable": {"name": "mean", "module": "jax.numpy"}}]},
        "lam": {
            "analysis": {
                "type": "lyapunov",
                "parameters": {"segment_time": {"value": 1.0}, "n": {"value": 10}, "k": {"value": 1}},
            }
        },
    },
}

AXIS = [{"parameter": "Bistable.a", "domain": {"lo": 0.0, "hi": 0.01, "n": 2}}]

NODES = {"number_of_nodes": 2, "nodes": [{"id": i, "state": {"x": {"value": -0.5}}} for i in range(2)]}


def _experiment(**declared):
    """The bistable model with *declared* laid over its record."""
    return SimulationExperiment(**{**copy.deepcopy(BISTABLE), **copy.deepcopy(declared)})


def _carried_on(record):
    return {
        "scan": {"name": "scan", "sweep_seeding": "from_previous", "sweep_direction": "up", "record": [record], "space": AXIS}
    }


def _first_point(experiment, record, **handed):
    """What the scan records at its first value, which is the value the run integrates at."""
    return np.asarray(experiment.run("tvboptim", **handed).explorations["scan"].observations[record])[0]


def _drawn():
    """The model with its start drawn below zero."""
    dynamics = copy.deepcopy(BISTABLE["dynamics"])
    dynamics["state_variables"]["x"]["distribution"] = {"name": "Uniform", "domain": {"lo": -0.6, "hi": -0.5}, "seed": 1}
    return {"dynamics": dynamics}


def _delayed():
    """The two nodes sending x to each other after a delay of 1, so the first unit of time reads the history alone."""
    dynamics = copy.deepcopy(BISTABLE["dynamics"])
    dynamics["coupling_inputs"] = {"c": {"name": "c"}}
    dynamics["state_variables"]["x"]["equation"]["rhs"] += " + c"
    dynamics["state_variables"]["x"]["coupling_variable"] = True
    coupling = {
        "delayed": True,
        "parameters": {"g": {"value": 0.5}},
        "pre_expression": {"rhs": "x_j"},
        "post_expression": {"rhs": "g * gx"},
        "incoming_states": ["x"],
        "local_states": ["x"],
    }
    edges = [
        {"source": i, "target": 1 - i, "directed": True, "parameters": {"weight": {"value": 1.0}, "length": {"value": 1.0}}}
        for i in range(2)
    ]
    return {
        "dynamics": dynamics,
        "network": {
            **NODES,
            "edges": edges,
            "parameters": {"conduction_speed": {"value": 1.0}},
            "coupling": {"Linear": coupling},
        },
    }


@pytest.mark.parametrize("declared", [{"network": NODES}, _drawn(), _delayed()], ids=["per-node", "drawn", "delayed"])
def test_a_carried_on_sweep_opens_at_the_declared_start(declared):
    """The scan's first point is the run at the same value, on the branch the declared start leads to."""
    run = _experiment(**declared).run("tvboptim", mode="simulation").observations.x_mean
    scan = _first_point(_experiment(**declared, explorations=_carried_on("x_mean")), "x_mean")
    np.testing.assert_allclose(scan, np.asarray(getattr(run, "data", run)), rtol=1e-6)
    assert np.all(scan < 0)


def test_a_carried_on_sweep_and_its_lyapunov_pass_take_the_parameters_handed_over():
    """At x = 1 the exponent is -2 b, so a dropped b = 3 shows as -2 in place of -6."""
    assert _first_point(
        _experiment(explorations=_carried_on("lam")), "lam", seed_params={"b": np.array([3.0])}
    ) == pytest.approx(-6.0, abs=0.3)


def test_a_restart_along_a_branch_takes_the_parameters_handed_over():
    """The restart prepares the network itself too, and declares no other sweep."""
    restart = {"scan": {"name": "scan", "record": ["lam"], "space": [{"parameter": "Bistable.a"}]}}
    experiment = _experiment(
        explorations=restart, initial_state={"method": "from_experiment", "source_experiment": 7, "source_point": "branch"}
    )
    branch = {"axis_values": np.array([0.0, 0.01]), "seeds": {"x": np.ones((2, 1))}}
    result = experiment.execute("tvboptim").run_experiment(
        np.zeros((1, 1)), branch_seed=branch, seed_params={"b": np.array([3.0])}
    )
    assert np.asarray(result.explorations["scan"].observations["lam"])[0] == pytest.approx(-6.0, abs=0.3)


def test_the_ramp_to_a_working_point_opens_at_the_declared_start():
    """The run opens where the ramp settled, on the branch the declared start leads to."""
    ramp = {"parameter": "Bistable.a", "domain": {"lo": 0.0, "hi": 0.01, "n": 2}}
    experiment = _experiment(network=NODES, initial_state={"method": "from_working_point", "ramp": ramp})
    run = experiment.run("tvboptim", mode="simulation").observations.x_mean
    assert np.all(np.asarray(getattr(run, "data", run)) < 0)


def test_the_ramp_to_a_working_point_draws_its_noise_under_the_run_seed():
    """The ramp's endpoint is where the run opens, so two seeds passed to the run open it at two states, and one seed at one."""
    dynamics = copy.deepcopy(BISTABLE["dynamics"])
    dynamics["state_variables"]["x"]["noise"] = {"parameters": {"sigma": {"value": 0.05}}}
    ramp = {"parameter": "Bistable.a", "domain": {"lo": 0.0, "hi": 0.01, "n": 2}}
    module = _experiment(dynamics=dynamics, initial_state={"method": "from_working_point", "ramp": ramp}).execute("tvboptim")

    def _opening(seed):
        run = module.run_experiment(np.zeros((1, 1)), mode="simulation", random_seed=seed)
        return np.asarray(run.state.initial_state.dynamics)

    assert not np.allclose(_opening(1), _opening(2))
    np.testing.assert_array_equal(_opening(1), _opening(1))


def _mean_over_time(series="x", dims=("node",), **arguments):
    """The mean over time alone of the argument value *series*, with *arguments* beside it and the axis."""
    call = {"name": "mean", "callable": {"name": "mean", "module": "jax.numpy"}}
    declared = {"a": {"value": series}, "axis": {"value": 0}, **arguments}
    return {"source": ["x"], "dims": list(dims), "pipeline": [{**call, "arguments": declared}]}


@pytest.mark.parametrize(
    ("series", "dims"), [("x", ("node",)), ("data", ("variable", "node"))], ids=["a-variable", "the-window"]
)
def test_a_carried_on_sweep_records_with_the_arguments_its_callable_declares(series, dims):
    """`axis: 0` leaves one mean per node in the sweep as in the run, where the bare function would return one number over both nodes."""
    observations = {"x_node": _mean_over_time(series, dims)}
    run = _experiment(network=NODES, observations=observations).run("tvboptim", mode="simulation").observations.x_node
    recorded = _experiment(network=NODES, observations=observations, explorations=_carried_on("x_node"))
    scan = recorded.run("tvboptim").explorations["scan"].observations["x_node"]
    assert scan.dims == ("Bistable.a", *dims)
    np.testing.assert_allclose(scan.values[0], np.asarray(getattr(run, "data", run)), rtol=1e-6)


def test_a_carried_on_sweep_refuses_an_argument_it_does_not_hold():
    """The sweep holds the settled rollout alone, so an argument that reads the network stops with its name rather than being dropped."""
    observations = {"x_node": _mean_over_time(where={"value": "network.weight"})}
    with pytest.raises(ValueError, match="argument 'where' reads network.weight"):
        _experiment(network=NODES, observations=observations, explorations=_carried_on("x_node")).render_code("tvboptim")

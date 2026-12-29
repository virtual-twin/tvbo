"""The solve inside a fit's loss records the states and the derived variables its observations read, and no other; the runs a fit reports record what every observation reads, and no number of either depends on it."""

import copy

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.generate.backends.tvboptim.program import functions
from tvbo.specify.elaboration import outputs

W = np.array([[0.0, 1.0, 0.0, 2.0], [0.5, 0.0, 2.0, 0.0], [3.0, 0.0, 0.0, 1.0], [0.0, 1.5, 0.0, 0.0]]) / 4.0
"""Source-by-target: ``W[i, j]`` is the weight of the edge ``i → j``."""

SPEC = {
    "id": 1,
    "dynamics": {
        "name": "Relax",
        "parameters": {"k": {"value": 0.8}, "drive": {"value": 0.6}},
        "coupling_inputs": {"c": {"dimension": 1}},
        "derived_variables": {
            "power": {"equation": {"rhs": "k * x**2"}},
            "rate": {"equation": {"rhs": "tanh(x + c)"}},
        },
        "state_variables": {
            "x": {"initial_value": 0.2, "equation": {"rhs": "drive + 0.3 * rate - k * x - 0.1 * y"}},
            "y": {"initial_value": 0.1, "equation": {"rhs": "0.5 * (x - y)"}},
        },
        "output": ["x", "y"],
    },
    "network": {
        "number_of_nodes": 4,
        "nodes": [{"id": i} for i in range(4)],
        "edges": [
            {
                "source": i,
                "target": j,
                "directed": True,
                "parameters": {"weight": {"value": float(W[i, j])}, "length": {"value": 1.0}},
            }
            for i in range(4)
            for j in range(4)
            if W[i, j]
        ],
        "coupling": {"Linear": {"name": "Linear", "iri": "tvbo:Linear", "delayed": True, "incoming_states": ["x"]}},
        "parameters": {"conduction_speed": {"value": 2.0}},
    },
    "integration": {"method": "Heun", "step_size": 0.1, "duration": 4.0, "transient_time": 1.0},
    "execution": {"precision": "float64"},
    "functions": {
        "distance": {"equation": {"rhs": "mean((seen - goal)**2)"}, "arguments": {"seen": {}, "goal": {"value": 0.4}}},
        "above": {"equation": {"rhs": "level - floor"}, "arguments": {"level": {}, "floor": {"value": 0.1}}},
    },
    "observations": {
        "mean_power": {"source": ["power"], "aggregation": "mean"},
        "mean_x": {"source": ["x"], "aggregation": "mean"},
        "mean_rate": {"source": ["rate"], "aggregation": "mean"},
        "rate_series": {
            "source": ["rate"],
            "class_reference": {
                "name": "TemporalAverage",
                "module": "tvb.simulator.monitors",
                "constructor_args": [{"name": "period", "value": 0.2}],
                "warmup": 0.4,
            },
        },
        "x_above": {
            "source": ["mean_x"],
            "pipeline": [{"function": "above", "arguments": {"level": {"value": "observations.mean_x"}}}],
        },
        "rate_above": {
            "source": ["mean_rate"],
            "pipeline": [{"function": "above", "arguments": {"level": {"value": "mean_rate"}}}],
        },
        "x_against_rate": {
            "source": ["mean_x"],
            "pipeline": [
                {
                    "function": "above",
                    "arguments": {"level": {"value": "mean_x"}, "floor": {"value": "observations.mean_rate"}},
                }
            ],
        },
    },
}


def _experiment(read, mode=None, fit=None, **observations):
    """`SPEC` with *observations* added, fitted for two steps to the observation *read*, differentiated in *mode*, by the integration *fit* states."""
    spec = copy.deepcopy(SPEC)
    spec["observations"].update(observations)
    if mode:
        spec["integration"]["differentiation"] = {"mode": mode}
    spec["optimizations"] = {
        "fit": {
            "loss": {"function": "distance", "arguments": {"seen": {"value": f"observations.{read}.data"}}},
            "free_parameters": [{"parameter": "Relax.k"}, {"parameter": "Relax.drive"}],
            "learning_rate": 0.05,
            "max_iterations": 2,
            **({"integration": fit} if fit else {}),
        }
    }
    return SimulationExperiment(**spec)


def _recorded(experiment):
    """The variable names of the trajectories *experiment*'s generated module observes while it fits, as ``(those the loss observes, those the reported runs observe)``."""
    module = experiment.execute("tvboptim")
    scope = module.run_experiment.__globals__
    observe, in_loss, reported = scope["compute_all_observations"], set(), set()

    def spy(result, state, only=None, **kwargs):
        (reported if only is None else in_loss).add(result.variable_names)
        assert result.ys.shape[1] == len(result.variable_names)
        return observe(result, state, only=only, **kwargs)

    scope["compute_all_observations"] = spy
    network = experiment.network
    module.run_experiment(network.matrix("weight", format="dense"), distances=network.lengths_matrix, mode="all", quiet=True)
    return in_loss, reported


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize(
    "read, derived, fit",
    [
        ("mean_x", (), None),
        ("x_above", (), {"duration": 2.0}),
        ("mean_rate", ("rate",), {"duration": 2.0}),
        ("rate_above", ("rate",), None),
        ("x_against_rate", ("rate",), None),
    ],
)
def test_the_loss_solve_records_the_derived_variables_its_observations_read(read, derived, fit):
    pytest.importorskip("tvboptim")
    in_loss, reported = _recorded(_experiment(read, fit=fit))

    assert in_loss == {("x", "y", *derived)}
    assert {frozenset(names) for names in reported} == {frozenset(("x", "y", "power", "rate"))}


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize(
    "read, mode, fit",
    [
        ("x_above", "forward", None),
        ("rate_above", "forward", None),
        ("x_above", "reverse", None),
        ("rate_above", "reverse", {"duration": 2.0}),
        ("rate_series", "reverse", None),
    ],
)
def test_no_number_of_the_fit_depends_on_what_the_loss_records(read, mode, fit, monkeypatch):
    pytest.importorskip("tvboptim")

    def numbers():
        result = _experiment(read, mode, fit).run("tvboptim", quiet=True)
        fitted = result.optimizations["fit"]
        observed = {name: getattr(fitted.simulation.observations, name) for name in SPEC["observations"]}
        values = {name: np.asarray(getattr(value, "ys", value)) for name, value in observed.items()}
        values |= {name: fitted.simulation.data.sel(variable=name).values for name in ("x", "y", "power", "rate")}
        return values | {
            "loss": np.asarray(fitted.loss_trajectory),
            **{name: np.asarray(getattr(fitted.state.dynamics, name).value) for name in ("k", "drive")},
        }

    narrow = numbers()
    for module in (outputs, functions):
        monkeypatch.setattr(module, "loss_derived_variables", lambda experiment, recorded: list(recorded))
    whole = numbers()

    assert narrow["loss"].ravel()[0] > narrow["loss"].ravel()[-1]
    assert narrow.keys() == whole.keys()
    for name, value in whole.items():
        np.testing.assert_allclose(narrow[name], value, rtol=1e-12, atol=1e-14, err_msg=name)


def _loss_reads(experiment, recorded=("power", "rate")):
    return outputs.loss_derived_variables(experiment, list(recorded))


def test_a_step_argument_that_names_a_derived_variable_reads_it():
    gap = {
        "source": ["x"],
        "pipeline": [{"function": "above", "arguments": {"level": {"value": "x"}, "floor": {"value": "rate"}}}],
    }

    assert _loss_reads(_experiment("gap", gap=gap)) == ["rate"]


@pytest.mark.parametrize("names", [{"function": "above"}, {"name": "above"}])
def test_the_default_of_the_function_a_step_names_or_is_named_after_reads_the_derived_variable_it_names(names):
    experiment = _experiment("gap", gap={"source": ["x"], "pipeline": [{**names, "arguments": {"level": {"value": "x"}}}]})
    experiment.functions["above"].arguments["floor"].value = "rate"

    assert _loss_reads(experiment) == ["rate"]


def test_an_observation_that_reads_by_position_keeps_the_layout():
    """One without a source reads every recorded variable, so the loss records all where it reads one, and leaves none out where that would move a variable another reads."""
    whole = {"pipeline": [{"function": "above", "arguments": {"level": {"value": "integration.main.data"}}}]}

    assert _loss_reads(_experiment("whole", whole=whole)) == ["power", "rate"]
    assert _loss_reads(_experiment("mean_rate", whole=whole)) == ["power", "rate"]
    assert _loss_reads(_experiment("mean_power", whole=whole)) == ["power"]
    assert _loss_reads(_experiment("mean_x", whole=whole)) == []


def test_a_monitor_class_that_is_handed_no_positions_keeps_the_layout():
    """A monitor class other than the TVB ones the backend translates receives every recorded variable whatever its source, so the loss records all where it reads one, and leaves none out where that would move a variable such a class receives."""
    reference = {
        "name": "SubSampling",
        "module": "tvboptim.observations.tvb_monitors",
        "constructor_args": [{"name": "period", "value": 0.2}],
    }
    sampled = {"source": ["x"], "class_reference": reference}

    assert _loss_reads(_experiment("sampled", sampled=sampled)) == ["power", "rate"]
    assert _loss_reads(_experiment("mean_rate", sampled=sampled)) == ["power", "rate"]
    assert _loss_reads(_experiment("mean_power", sampled=sampled)) == ["power"]


def test_without_a_loss_no_solve_leaves_a_variable_out():
    experiment = SimulationExperiment(**copy.deepcopy(SPEC))

    assert outputs.get_recorded_variable_names(experiment.dynamics, experiment)[2] == ["x", "y", "power", "rate"]
    assert "_recording(" not in experiment.render("tvboptim")

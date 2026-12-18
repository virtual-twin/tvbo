"""An observation over several state variables reads every one of them: its ``equation`` is evaluated over them, and without one each is recorded under its own name.

The tvboptim monitor read only the first source and never read the observation's ``equation``, so ``eeg: {source: [y1, y2], equation: {rhs: y1 - y2}}`` stored ``y1`` under the name ``eeg``, and a second source was dropped without a word. Each reference below is independent of the monitor: the full recorded state of the same run or of the same swept cell, or the one-column shortcut a tuning loop takes for a one-source mean. A backend or monitor that cannot evaluate the equation refuses it by name.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment

COLUMN = """
dynamics: {iri: tvbo:models/JansenRit}
network: {number_of_nodes: 1}
integration: {method: Heun, step_size: 0.5, duration: 100.0}
observations:
"""
"""A single Jansen-Rit column, whose EEG proxy is the pyramidal potential ``y1 - y2``; each test appends its observations."""

EEG = "  eeg: {source: [y1, y2], equation: {rhs: y1 - y2}}\n"
PAIR = "  pair: {source: [y2, y1]}\n"
TWICE = "  twice: {source: [y2], equation: {rhs: 2 * X}}\n"
"""An equation over one source, which reads it by the generic input name ``X``."""

TUNING = """
  eeg_mean: {source: [y1, y2], equation: {rhs: y1 - y2}, aggregation: mean}
  y1_mean: {source: [y1], aggregation: mean}
  y2_mean: {source: [y2], aggregation: mean}
algorithms:
  tune:
    objective: {type: activity_target, target_variable: y1, target_value: 0.5}
    observations: [eeg_mean, y1_mean, y2_mean]
    update_rules:
      - {name: mu_update, target_parameter: {name: mu}, equation: {rhs: mu + eta * eeg_mean}}
    hyperparameters: [{name: eta, value: 0.0}]
    n_iterations: 2
    simulation_period: 20.0
"""
"""A loop that reads ``eeg_mean`` through its monitor and ``y1_mean``, ``y2_mean`` through the one-column shortcut."""

REFUSED = {
    "tvboptim-reducer": (
        "{source: [y1, y2], aggregation: mean, reduce: streaming}",
        "tvboptim",
        ValueError,
        "a streamed reducer",
    ),
    "tvboptim-class-reference": (
        "{source: [y1, y2], equation: {rhs: y1 - y2}, class_reference: {name: TemporalAverage, module: tvboptim.observations}}",
        "tvboptim",
        ValueError,
        "its class_reference",
    ),
    "tvboptim-generic-name-over-several-sources": (
        "{source: [y1, y2], equation: {rhs: 2 * X}}",
        "tvboptim",
        ValueError,
        r"\['X'\] left unresolved",
    ),
    "jax": ("{source: [y1, y2], equation: {rhs: y1 - y2}}", "jax", ValueError, "an equation over"),
    "tvb": ("{source: [y1, y2], equation: {rhs: y1 - y2}}", "tvb", NotImplementedError, "the equation y1 - y2"),
}
"""Per case: an observation, the backend that cannot compute it as declared (read every source it lists, evaluate its equation, or tell which source a generic input name means), and how it refuses."""

KS = (-0.5, -0.1)
"""The swept values of ``Probe.k``, the declared one last."""

PROBE = {
    "label": "two-node probe",
    "dynamics": {
        "name": "Probe",
        "parameters": {"k": {"value": KS[1]}},
        "coupling_inputs": {"c": {"name": "c"}},
        "state_variables": {
            "x": {"equation": {"rhs": "k * x"}, "initial_value": 1.0, "coupling_variable": True},
            "y": {"equation": {"rhs": "c - y"}, "initial_value": 0.0},
        },
    },
    "network": {
        "number_of_nodes": 2,
        "nodes": [{"id": 0, "label": "r0"}, {"id": 1, "label": "r1"}],
        "edges": [
            {"source": 0, "target": 1, "parameters": {"weight": {"value": 0.5}}},
            {"source": 1, "target": 0, "parameters": {"weight": {"value": 0.25}}},
        ],
        "coupling": {
            "LinearCoupling": {
                "parameters": {"a": {"value": 1.0}},
                "pre_expression": {"rhs": "x_j"},
                "post_expression": {"rhs": "a * gx"},
                "incoming_states": ["x"],
                "local_states": ["x"],
            }
        },
    },
    "observations": {
        "diff": {"source": ["x", "y"], "equation": {"rhs": "x - y"}},
        "both": {"source": ["y", "x"]},
    },
    "execution": {"random_seed": 0, "precision": "float64"},
    "integration": {"method": "Euler", "step_size": 1.0, "duration": 5.0, "transient_time": 0.0},
}
"""Two coupled nodes whose states both move. ``diff`` names ``x``, which an equation also reads as its generic input, so the source must win that name."""

SWEEP = {
    "e": {
        "name": "e",
        "mode": "product",
        "record": ["diff", "both", "x", "y"],
        "space": [{"parameter": "Probe.k", "explored_values": list(KS)}],
    }
}
"""A sweep over ``Probe.k`` recording both observations beside the ``x`` and ``y`` they read."""


def _columns(result, *names):
    """The recorded trajectories of state variables *names* in *result*'s integration, stacked on a variable axis after time."""
    states = [str(s) for s in result.integration.state_names]
    return np.stack([np.asarray(result.integration.data)[:, states.index(name)] for name in names], axis=1)


@pytest.mark.backend_tvboptim
def test_an_equation_over_two_sources_is_evaluated_on_a_single_column():
    result = SimulationExperiment.from_string(COLUMN + EEG + PAIR + TWICE).run("tvboptim")
    eeg, pair, twice = (result.integration.observations[name] for name in ("eeg", "pair", "twice"))
    assert eeg.variable_names == ("eeg",) and pair.variable_names == ("y2", "y1") and twice.variable_names == ("twice",)
    y1, y2 = _columns(result, "y1", "y2").T
    np.testing.assert_array_equal(np.asarray(eeg.ys)[:, 0, 0], y1 - y2)
    np.testing.assert_array_equal(np.asarray(pair.ys)[:, :, 0], _columns(result, "y2", "y1"))
    np.testing.assert_array_equal(np.asarray(twice.ys)[:, 0, 0], 2 * y2)


@pytest.mark.backend_tvboptim
def test_every_source_is_read_on_a_network():
    result = SimulationExperiment(**copy.deepcopy(PROBE)).run("tvboptim")
    diff, both = result.integration.observations["diff"], result.integration.observations["both"]
    assert diff.variable_names == ("diff",) and both.variable_names == ("y", "x")
    np.testing.assert_array_equal(np.asarray(diff.ys), _columns(result, "x") - _columns(result, "y"))
    np.testing.assert_array_equal(np.asarray(both.ys), _columns(result, "y", "x"))


@pytest.mark.backend_tvboptim
def test_each_swept_cell_reads_every_source():
    run = SimulationExperiment(**copy.deepcopy(PROBE), explorations=copy.deepcopy(SWEEP)).run("tvboptim")
    grid = run.explorations["e"].observations
    for k in KS:
        diff, both, x, y = (np.asarray(grid[name].sel({"Probe.k": k})) for name in ("diff", "both", "x", "y"))
        np.testing.assert_array_equal(diff[:, 0, :], x - y, err_msg=f"k={k}")
        np.testing.assert_array_equal(both, np.stack([y, x], axis=1), err_msg=f"k={k}")


@pytest.mark.backend_tvboptim
def test_a_tuning_loop_evaluates_the_equation_rather_than_reading_the_first_source():
    history = SimulationExperiment.from_string(COLUMN + TUNING).run("tvboptim").algorithms["tune"].history
    eeg, y1, y2 = (np.asarray(history[name]).ravel() for name in ("eeg_mean", "y1_mean", "y2_mean"))
    np.testing.assert_allclose(eeg, y1 - y2, rtol=1e-9)


def test_a_tuning_window_across_periods_that_the_monitor_cannot_carry_is_refused():
    experiment = SimulationExperiment.from_string(COLUMN + TUNING)
    experiment.observations["eeg_mean"].tail_duration = 60.0
    with pytest.raises(ValueError, match="averages over 3 simulation periods, but its monitor"):
        experiment.render_code("tvboptim")


@pytest.mark.parametrize(("observation", "backend", "error", "match"), REFUSED.values(), ids=REFUSED.keys())
def test_a_computation_that_cannot_read_every_source_is_refused(observation, backend, error, match):
    with pytest.raises(error, match=match):
        SimulationExperiment.from_string(f"{COLUMN}  m: {observation}\n").render_code(backend)


@pytest.mark.backend_jax
def test_the_jax_backend_selects_every_source():
    pair = "  pair: {source: [y2, y1], pipeline: [{name: raw, output: raw, equation: {rhs: X}, apply_on_dimension: time}]}\n"
    result = SimulationExperiment.from_string(COLUMN + pair).run("jax")
    observed = result.integration.observations["pair"]
    assert [str(s) for s in observed.state_names] == ["y2", "y1"]
    np.testing.assert_array_equal(np.asarray(observed.data).reshape(len(observed.data), 2), _columns(result, "y2", "y1"))

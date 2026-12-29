"""A search experiment stores what it computed: the front of an `nsga2` exploration and every fit of the refinement that starts from it.

The front is stored as an exploration's cells are, one variable per objective on a `point` dimension with each decision parameter's value as a coordinate, and the hypervolume of each generation beside it. The refinement is stored as a multi-start fit is, every fit on a `start` and a `repetition` dimension, with the fit of the lowest final loss simulated after and its observations stored.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from tvbo import SimulationExperiment
from tvbo.specify.sources import dataref

pytestmark = pytest.mark.backend_tvboptim

GENERATIONS = 2

PROBE = {
    "id": 11,
    "label": "search probe",
    "dynamics": {
        "name": "Probe",
        "system_type": "continuous",
        "output": ["x"],
        "parameters": {"p": {"value": 0.5}, "q": {"value": 1.0}},
        "coupling_inputs": {"c": {}},
        "state_variables": {"x": {"equation": {"rhs": "p - q * x + c"}, "initial_value": 0.0, "coupling_variable": True}},
    },
    "network": {
        "number_of_nodes": 2,
        "edges": [{"source": 0, "target": 1, "weight": 0.5}, {"source": 1, "target": 0, "weight": 0.25}],
        "coupling": {
            "c": {"delayed": False, "local_states": ["x"], "pre_expression": {"rhs": "x"}, "post_expression": {"rhs": "gx"}}
        },
    },
    "functions": {
        "mean_x": {"source_code": "jnp.mean(data[:, 0, :])", "arguments": {"data": {}}},
        "minus_mean_x": {"source_code": "-jnp.mean(data[:, 0, :])", "arguments": {"data": {}}},
        "last_x": {"source_code": "data[-1, 0, :]", "arguments": {"data": {}}},
        "combined_loss_fn": {"source_code": "fc_level ** 2 + freq_level", "arguments": {"fc_level": {}, "freq_level": {}}},
    },
    "observations": {
        name: {
            "source": ["x"],
            "pipeline": [{"output": name, "function": fn, "arguments": {"data": {"value": "integration.result"}}}],
        }
        for name, fn in (("fc_level", "mean_x"), ("freq_level", "minus_mean_x"), ("x_last", "last_x"))
    },
    "explorations": {
        "ga": {
            "name": "ga",
            "strategy": "nsga2",
            "objectives": ["fc_level", "freq_level"],
            "space": [
                {"parameter": "Probe.p", "domain": {"lo": 0.0, "hi": 2.0}},
                {"parameter": "Probe.q", "domain": {"lo": 0.0, "hi": 0.5}, "transform": "log10"},
            ],
            "parameters": {
                "population_size": {"value": 4},
                "num_generations": {"value": GENERATIONS},
                "seed": {"value": 42},
                "reference_point": {"value": [3.0, 1.0]},
            },
        }
    },
    "optimizations": {
        "refine": {
            "name": "refine",
            "depends_on": "ga",
            "loss": {
                "function": "combined_loss_fn",
                "arguments": {name: {"value": f"observations.{name}.data"} for name in ("fc_level", "freq_level")},
            },
            "free_parameters": [{"parameter": "Probe.p"}],
            "algorithm": "adam",
            "learning_rate": 0.01,
            "max_iterations": 3,
        }
    },
    "integration": {"method": "Heun", "step_size": 1.0, "duration": 20.0, "transient_time": 0.0},
    "execution": {"n_workers": 4, "precision": "float64", "random_seed": 0},
}
"""Two undelayed coupled nodes relaxing towards ``p / q`` plus what the other sends. The two objectives are the mean of ``x`` and its negative, so every distinct individual is on the front. The search decides ``p`` and, on a decadic logarithm, ``q``; the refinement fits ``p`` alone, so each fit keeps the ``q`` of its seed."""


@pytest.fixture(scope="module")
def search(tmp_path_factory):
    """The probe run once: its result, the folder its container is in, and the container."""
    pytest.importorskip("tvboptim")
    pytest.importorskip("pymoo")
    result = SimulationExperiment(**copy.deepcopy(PROBE)).run("tvboptim", mode="all")
    root = tmp_path_factory.mktemp("search")
    container = next(path for path in result.save(str(root), compress=False) if path.endswith(".h5"))
    return SimpleNamespace(result=result, root=root, stored=xr.load_dataset(container, engine="h5netcdf"))


def _front(search):
    ga = search.result.explorations.ga
    return np.atleast_2d(np.asarray(ga.pareto_X)), np.atleast_2d(np.asarray(ga.pareto_F))


def _per_seed(search, field):
    return np.array([np.asarray(getattr(seed, field), dtype=float) for seed in search.result.optimizations.refine.seeds])


def test_each_objective_of_the_front_is_stored_on_a_point_dimension_with_the_decision_values_as_coordinates(search):
    decisions, objectives = _front(search)
    assert len(decisions) > 1, "the probe's front holds more than one individual"
    for column, objective in enumerate(("fc_level", "freq_level")):
        stored = search.stored[objective]
        assert stored.dims == ("point",)
        np.testing.assert_array_equal(stored.values, objectives[:, column])
        np.testing.assert_array_equal(stored.coords["Probe.p"].values, decisions[:, 0])
        np.testing.assert_array_equal(stored.coords["Probe.q"].values, 10.0 ** decisions[:, 1])
        assert stored.coords["Probe.p"].dims == stored.coords["Probe.q"].dims == ("point",)


def test_the_hypervolume_of_each_generation_is_stored_on_a_generation_dimension(search):
    stored = search.stored["hypervolume"]
    assert stored.dims == ("generation",) and stored.sizes["generation"] == GENERATIONS
    np.testing.assert_array_equal(stored.values, np.asarray(search.result.explorations.ga.hv_per_gen))
    np.testing.assert_array_equal(stored.coords["generation"].values, np.arange(GENERATIONS))


def test_every_fit_of_the_refinement_is_stored_on_a_start_and_a_repetition_dimension(search):
    decisions, _ = _front(search)
    seeds = len(decisions)
    lanes = {"start": seeds, "repetition": 1}
    for name, field in (
        ("final_loss", "final_loss"),
        ("fitted__dynamics__p", "p_final"),
        ("final__fc_level", "final_fc_level"),
        ("final__freq_level", "final_freq_level"),
    ):
        stored = search.stored[f"optimization__refine__{name}"]
        assert dict(stored.sizes) == lanes, name
        np.testing.assert_array_equal(stored.values[:, 0], _per_seed(search, field), err_msg=name)


def test_the_point_each_fit_started_from_is_stored_per_start(search):
    decisions, _ = _front(search)
    for path, values in (("dynamics.p", decisions[:, 0]), ("dynamics.q", 10.0 ** decisions[:, 1])):
        stored = search.stored[f"optimization__refine__start__{path}"]
        assert stored.dims == ("start",)
        np.testing.assert_array_equal(stored.values, values)


def test_the_fit_of_the_lowest_final_loss_is_selected_and_simulated_with_what_it_fitted_and_what_its_seed_decided(search):
    selected = int(search.stored["optimization__refine__selected_start"])
    assert selected == int(np.argmin(_per_seed(search, "final_loss")))
    assert int(search.stored["optimization__refine__selected_repetition"]) == 0
    for observation in ("fc_level", "freq_level"):
        evaluated = float(search.stored[f"optimization__refine__observation__{observation}"])
        np.testing.assert_allclose(evaluated, _per_seed(search, f"final_{observation}")[selected], rtol=1e-9, atol=1e-12)
    assert search.stored["optimization__refine__observation__x_last"].dims == search.stored["observation__x_last"].dims, (
        "labelled as the base run's copy is"
    )
    fitted = search.result.optimizations.refine.fitted_params.dynamics
    np.testing.assert_array_equal(np.asarray(fitted.p), _per_seed(search, "p_final")[selected])
    np.testing.assert_array_equal(np.asarray(fitted.q), 10.0 ** _front(search)[0][selected, 1])


def test_the_selected_fit_is_stored_on_its_own_beside_every_fit(search):
    selected = int(search.stored["optimization__refine__selected_start"])
    stored = search.stored["optimization__refine__selected__dynamics__p"]
    assert stored.dims == ()
    np.testing.assert_array_equal(
        stored.values, search.stored["optimization__refine__fitted__dynamics__p"].values[selected, 0]
    )


CONSUMER = """
id: 12
dynamics:
  name: Drift
  parameters:
    p: {value: 99.0, used: {experiment: 11, output: optimization__refine__selected__dynamics__p}}
  coupling_inputs:
    c: {}
  state_variables:
    x:
      equation: {rhs: p + c}
      initial_value: 0.0
      coupling_variable: true
network:
  number_of_nodes: 2
  edges:
    - {source: 0, target: 1, weight: 1.0}
  coupling:
    c:
      parameters:
        G: {value: 0.0}
      pre_expression: {rhs: x_j}
      post_expression: {rhs: G * gx}
      incoming_states: [x]
      local_states: [x]
integration: {method: Euler, duration: 5.0, step_size: 1.0}
observations:
  x_trace: {source: [x], aggregation: none, record: true}
"""
"""A forward run that takes ``p`` from the selected fit of the probe's refinement: with no coupling, ``x`` rises by ``p`` every step."""


def test_a_forward_run_binds_a_parameter_to_the_selected_fit(search):
    spec = search.root / "consumer.yaml"
    spec.write_text(CONSUMER)
    result = SimulationExperiment.from_file(str(spec)).run(format="tvboptim", results_root=str(search.root))
    trace = np.asarray(getattr(result.observations.x_trace, "data", result.observations.x_trace))
    slope = np.diff(trace.reshape(trace.shape[0], -1), axis=0)
    p = float(search.stored["optimization__refine__selected__dynamics__p"])
    assert p != 99.0
    np.testing.assert_allclose(slope, p, rtol=1e-12)


def test_a_used_reference_reads_the_front_and_the_refinement(search):
    def read(output):
        ref = SimpleNamespace(experiment=PROBE["id"], iri=None, output=output, reconcile=None, sel=None)
        return dataref.resolve_dataref(ref, results_root=search.root)

    for output in (
        "fc_level",
        "hypervolume",
        "optimization__refine__final_loss",
        "optimization__refine__selected__dynamics__p",
        "optimization__refine__observation__x_last",
    ):
        np.testing.assert_array_equal(np.asarray(read(output)), search.stored[output].values, err_msg=output)


def test_the_result_keeps_the_front_and_the_fits_it_held_before(search):
    ga, refine = search.result.explorations.ga, search.result.optimizations.refine
    decisions, objectives = _front(search)
    assert decisions.shape == (len(refine.seeds), 2) and objectives.shape == (len(refine.seeds), 2)
    assert ga.pareto_objectives == ["fc_level", "freq_level"] and len(ga.all_evals) >= len(decisions)
    np.testing.assert_array_equal(np.atleast_2d(np.asarray(refine.pareto_X)), decisions)
    assert refine.pareto is ga


def test_an_objective_named_as_the_stored_hypervolume_is_refused_when_the_experiment_loads():
    """An objective is an observation, and an observation may not take the name the search stores its hypervolume under."""
    spec = copy.deepcopy(PROBE)
    spec["observations"]["hypervolume"] = spec["observations"].pop("freq_level")
    spec["observations"]["hypervolume"]["pipeline"][0]["output"] = "hypervolume"
    spec["explorations"]["ga"]["objectives"] = ["fc_level", "hypervolume"]
    spec["optimizations"]["refine"]["loss"]["arguments"] = {
        "fc_level": {"value": "observations.fc_level.data"},
        "freq_level": {"value": "observations.hypervolume.data"},
    }
    with pytest.raises(ValueError, match=r"observations 'hypervolume' .* take a name the result already uses"):
        SimulationExperiment(**spec)

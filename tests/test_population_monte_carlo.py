"""`Inference.sampler: population_monte_carlo`, a posterior drawn from distances instead of a likelihood.

The sampler is held to a posterior known in closed form, and the generated module to a linear network whose stationary correlation is known, so both the statistics and the wiring have an answer that does not come from tvbo.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("tvboptim")
pytest.importorskip("numpyro")

import jax
import jax.numpy as jnp
import numpyro.distributions as dist

from tvbo import SimulationExperiment
from tvbo.generate.backends.tvboptim.population_monte_carlo import population_monte_carlo

DATUM, NOISE = 1.0, 0.5


def _noisy_distance(theta, key):
    """How far a recording of `theta` under normal noise lies from the datum."""
    return jnp.abs(theta[0] + NOISE * jax.random.normal(key) - DATUM)


@pytest.fixture(scope="module")
def conjugate():
    """A normal mean with a standard normal prior, whose posterior given one datum is normal with mean 0.8 and variance 0.2."""
    return population_monte_carlo(
        _noisy_distance, {"mu": dist.Normal(0.0, 1.0)}, num_samples=2000, seed=3, max_generations=5, threshold_quantile=0.4
    )


def test_the_sample_follows_the_posterior_known_in_closed_form(conjugate):
    mu, weights = conjugate["posterior"]["mu"], conjugate["weights"]
    mean = weights @ mu
    assert mean == pytest.approx(0.8, abs=0.05)
    assert weights @ (mu - mean) ** 2 == pytest.approx(0.2, abs=0.03)


def test_every_draw_lies_below_the_last_threshold_and_thresholds_fall(conjugate):
    history = conjugate["history"]
    assert {len(record) for record in history.values()} == {5}
    assert history["threshold"][0] == np.inf and np.all(np.diff(history["threshold"][1:]) < 0)
    assert conjugate["distance"].max() < history["threshold"][-1]
    assert conjugate["weights"].sum() == pytest.approx(1.0)
    assert history["effective_sample_size"][-1] == pytest.approx(1.0 / np.sum(conjugate["weights"] ** 2))


def test_the_sample_does_not_depend_on_how_many_proposals_run_at_once():
    runs = [
        population_monte_carlo(
            _noisy_distance, {"mu": dist.Normal(0.0, 1.0)}, num_samples=60, seed=1, max_generations=3, n_parallel=width
        )
        for width in (1, 7, 64)
    ]
    for other in runs[1:]:
        np.testing.assert_allclose(other["posterior"]["mu"], runs[0]["posterior"]["mu"], rtol=1e-6)
        np.testing.assert_array_equal(other["history"]["evaluations"], runs[0]["history"]["evaluations"])


def test_a_draw_outside_the_prior_is_never_evaluated_or_kept():
    """The nearest values lie on the edge of the prior, so half of every step leaves it; an evaluation there would return the lowest distance and be kept."""
    result = population_monte_carlo(
        lambda theta, key: theta[0], {"x": dist.Uniform(0.0, 1.0)}, num_samples=200, seed=0, max_generations=4
    )
    assert result["posterior"]["x"].min() >= 0.0
    assert result["history"]["evaluations"][-1] < 200 / result["history"]["acceptance_rate"][-1]


def test_an_unstable_parameter_set_is_a_rejection():
    result = population_monte_carlo(
        lambda theta, key: jnp.where(theta[0] > 0.5, jnp.nan, 1.0 - theta[0]),
        {"x": dist.Uniform(0.0, 1.0)},
        num_samples=200,
        seed=0,
        max_generations=3,
    )
    assert result["posterior"]["x"].max() <= 0.5
    assert np.isfinite(result["distance"]).all()


def test_parameters_that_trade_off_exactly_keep_a_proposal_density():
    """A distance that sees only the sum of two parameters leaves the population on a line, where a covariance without a floor has no inverse."""
    result = population_monte_carlo(
        lambda theta, key: jnp.abs(theta.sum() - 1.0),
        {"a": dist.Uniform(0.0, 1.0), "b": dist.Uniform(0.0, 1.0)},
        num_samples=200,
        seed=0,
        max_generations=12,
        threshold_quantile=0.2,
        min_acceptance_rate=0.02,
    )
    np.testing.assert_allclose(result["posterior"]["a"] + result["posterior"]["b"], 1.0, atol=0.05)
    assert np.isfinite(result["weights"]).all() and np.ptp(result["posterior"]["a"]) > 0.7


def test_a_generation_below_the_acceptance_rate_is_dropped():
    """The distance has a floor every draw shares, so once the threshold reaches it no proposal passes and the generation before stands."""
    result = population_monte_carlo(
        lambda theta, key: jnp.maximum(jnp.abs(theta[0]), 0.5),
        {"x": dist.Uniform(-1.0, 1.0)},
        num_samples=100,
        seed=0,
        max_generations=50,
        threshold_quantile=0.5,
        min_acceptance_rate=0.1,
    )
    assert 1 <= len(result["history"]["threshold"]) < 50
    assert (result["history"]["acceptance_rate"] >= 0.1).all()


def test_a_first_generation_that_cannot_be_filled_says_so():
    with pytest.raises(ValueError, match="initial threshold 0.5"):
        population_monte_carlo(
            lambda theta, key: theta[0] + 1.0, {"x": dist.Uniform(0.0, 1.0)}, num_samples=20, seed=0, initial_threshold=0.5
        )


@pytest.mark.parametrize(
    "setting", [{"threshold_quantile": 0.0}, {"min_acceptance_rate": 2.0}, {"kernel_scale": 0.0}, {"max_generations": 0}]
)
def test_a_setting_out_of_its_range_is_refused(setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        population_monte_carlo(_noisy_distance, {"x": dist.Normal(0.0, 1.0)}, num_samples=20, seed=0, **setting)


SPEC = {
    "label": "Two coupled linear nodes",
    "dynamics": {
        "name": "Leaky",
        "parameters": {"g": {"value": 0.2}},
        "coupling_inputs": {"c_glob": {}},
        "state_variables": {
            "x": {
                "equation": {"rhs": "-x + g * c_glob"},
                "initial_value": 0.0,
                "coupling_variable": True,
                "noise": {"additive": True, "parameters": {"sigma": {"value": 0.02}}},
            }
        },
    },
    "network": {
        "number_of_nodes": 2,
        "edges": [
            {"source": 0, "target": 1, "parameters": {"weight": {"value": 1.0}}},
            {"source": 1, "target": 0, "parameters": {"weight": {"value": 1.0}}},
        ],
        "coupling": {"c_glob": {"iri": "tvbo:coupling_functions/Linear", "delayed": False, "incoming_states": ["x"]}},
    },
    "integration": {"method": "Heun", "step_size": 0.1, "duration": 5.0},
    "functions": {"off_target": {"source_code": "jnp.abs(fc[0, 1] - target)", "arguments": {"fc": {}, "target": {}}}},
    "observations": {
        "fc_linear": {"analysis": {"type": "covariance", "parameters": {"return": {"value": "correlation"}}}},
        "fc_distance": {
            "source": ["fc_linear"],
            "pipeline": [{"function": "off_target", "arguments": {"target": {"value": 0.5}}}],
        },
    },
    "inferences": {
        "abc": {
            "sampler": "population_monte_carlo",
            "distance": "fc_distance",
            "priors": {"Leaky.g": {"distribution": {"name": "Uniform", "domain": {"lo": 0.0, "hi": 0.9}}}},
            "num_samples": 50,
            "parameters": {"initial_threshold": {"value": 0.45}, "max_generations": {"value": 6}},
        }
    },
}
"""Two nodes coupled at strength g have the stationary correlation g, so a target correlation of 0.5 is met at g = 0.5."""


TUNE = {
    "observations": ["mean_x"],
    "update_rules": [{"name": "step", "target_parameter": {"name": "g"}, "equation": {"rhs": "g + 0.05"}}],
    "n_iterations": 2,
    "simulation_period": 1.0,
}
"""An algorithm that raises g from 0.2 to 0.3."""


def _delay(spec, length, speed):
    """Give every edge of *spec* the *length* and its coupling the delay that the conduction *speed* makes of it."""
    spec["network"]["parameters"] = {"conduction_speed": {"value": speed}}
    for edge in spec["network"]["edges"]:
        edge["parameters"]["length"] = {"value": length}
    spec["network"]["coupling"]["c_glob"]["delayed"] = True


def _spec(**inference):
    spec = copy.deepcopy(SPEC)
    spec["inferences"]["abc"].update(inference)
    return spec


@pytest.fixture(scope="module")
def run():
    return SimulationExperiment(**_spec()).run("tvboptim")


def test_a_derived_observation_reads_the_analysis_it_sources(run):
    assert float(np.asarray(run.integration.observations.fc_linear)[0, 1]) == pytest.approx(0.2, abs=1e-6)
    assert float(np.asarray(run.integration.observations.fc_distance)) == pytest.approx(0.3, abs=1e-6)


def test_an_inference_recovers_the_coupling_that_gives_the_target_correlation(run):
    posterior = run.inferences["abc"]
    assert posterior.mean()["Leaky.g"] == pytest.approx(0.5, abs=0.02)
    assert posterior.distance.max() < posterior.history["threshold"][-1]
    assert posterior.history["threshold"][0] == pytest.approx(0.45)


def test_weights_distances_and_history_reach_the_container(run, tmp_path):
    xr = pytest.importorskip("xarray")
    written = run.save(str(tmp_path), compress=False, record_only=False)
    with xr.open_dataset(next(p for p in written if p.endswith(".h5")), engine="h5netcdf") as ds:
        for quantity in ("weights", "distance", "posterior__Leaky.g"):
            assert ds[f"inference__abc__{quantity}"].dims == ("draw",)
        for quantity in ("threshold", "acceptance_rate", "evaluations", "effective_sample_size"):
            assert ds[f"inference__abc__history__{quantity}"].dims == ("generation",)


def test_the_initial_threshold_can_be_an_observation():
    result = SimulationExperiment(
        **_spec(parameters={"initial_threshold": {"value": "fc_distance"}, "max_generations": {"value": 1}})
    ).run("tvboptim")
    assert result.inferences["abc"].history["threshold"][0] == pytest.approx(0.3, abs=1e-6)


def _reading_spec(**sections):
    """`SPEC` without its inference and with a scalar loss that reads no analysis, beside the observation that does."""
    spec = _spec()
    del spec["inferences"]
    spec["functions"]["excess"] = {"source_code": "jnp.mean(x ** 2)", "arguments": {"x": {}}}
    spec["functions"]["scaled"] = {"source_code": "2.0 * distance", "arguments": {"distance": {}}, "output_dims": {}}
    spec["observations"]["mean_x"] = {"source": ["x"], "aggregation": "mean"}
    spec["observations"]["excess_x"] = {
        "source": ["mean_x"],
        "pipeline": [{"function": "excess", "arguments": {"x": {"value": "mean_x"}}}],
    }
    for section, value in sections.items():
        spec[section] = {**spec.get(section, {}), **value}
    return spec


def _fit(target):
    loss = {"function": "excess", "arguments": {"x": {"value": f"observations.{target}"}}}
    return {
        "fit": {
            "loss": loss,
            "free_parameters": [{"parameter": "Leaky.g"}],
            "algorithm": "adam",
            "learning_rate": 0.1,
            "max_iterations": 2,
        }
    }


SWEPT = {"space": [{"parameter": "Leaky.g", "explored_values": [0.1, 0.5, 0.7]}]}


@pytest.mark.parametrize("settle", [0.0, 5.0], ids=["no-settle", "own-settle"])
@pytest.mark.parametrize(
    ("declared", "scale"),
    [
        ({"record": ["fc_distance"]}, 1.0),
        ({"record": ["fc_distance", "fc_linear"]}, 1.0),
        ({}, 1.0),
        ({"observable": {"function": "scaled", "arguments": {"distance": {"value": "fc_distance"}}}}, 2.0),
    ],
    ids=["recorded", "recorded-with-its-analysis", "bundled", "function"],
)
def test_every_kind_of_sweep_evaluates_the_analysis_at_its_cells(declared, scale, settle):
    spec = _reading_spec(integration={"transient_time": settle}, explorations={"coupling": {**SWEPT, **declared}})
    swept = SimulationExperiment(**spec).run("tvboptim").explorations["coupling"]
    values = swept.observations["fc_distance"] if swept.observations else swept.results
    np.testing.assert_allclose(np.asarray(values).ravel(), scale * np.array([0.4, 0.0, 0.2]), atol=1e-6)


@pytest.mark.parametrize("kind", ["gradient", "finite_difference"])
def test_a_gradient_of_another_observation_leaves_the_analysis_alone(kind):
    spec = _reading_spec(observations={"slope": {"analysis": {"type": kind, "target": "excess_x", "wrt": ["Leaky.g"]}}})
    observations = SimulationExperiment(**spec).run("tvboptim").integration.observations
    assert np.isfinite(float(np.asarray(observations.slope)))
    assert float(np.asarray(observations.fc_distance)) == pytest.approx(0.3, abs=1e-6)


def test_a_fit_reports_the_observation_at_the_fitted_parameters():
    fit = SimulationExperiment(**_reading_spec(optimizations=_fit("mean_x"))).run("tvboptim").optimizations["fit"]
    fitted = float(np.asarray(fit.state.dynamics.g))
    assert fitted != pytest.approx(0.2)
    assert float(np.asarray(fit.simulation.observations.fc_distance)) == pytest.approx(abs(fitted - 0.5), abs=1e-6)


def test_a_loss_that_reads_an_analysis_is_refused_by_name():
    with pytest.raises(ValueError, match="'fc_linear'.*'fc_distance'.*evaluated on the network"):
        SimulationExperiment(**_reading_spec(optimizations=_fit("fc_distance"))).run("tvboptim")


def test_after_tuning_the_observation_is_taken_at_the_tuned_parameters():
    result = SimulationExperiment(**_reading_spec(algorithms={"tune": TUNE})).run("tvboptim", mode="all")
    tuned = float(np.asarray(result.algorithms["tune"].state.dynamics.g))
    assert tuned == pytest.approx(0.3)
    for observations in (result.integration.observations, result.algorithms["tune"].post_tuning.observations):
        assert float(np.asarray(observations["fc_distance"])) == pytest.approx(abs(tuned - 0.5), abs=1e-6)


def test_a_swept_connection_weight_reaches_the_analysis():
    """The correlation of the two nodes is the gain times their connection weight."""
    axis = {"space": [{"parameter": "network.weight", "explored_values": [0.5, 1.0, 2.0]}], "record": ["fc_distance"]}
    swept = SimulationExperiment(**_reading_spec(explorations={"weight": axis})).run("tvboptim").explorations["weight"]
    np.testing.assert_allclose(np.asarray(swept.observations["fc_distance"]).ravel(), [0.4, 0.3, 0.1], atol=1e-6)


def test_varying_what_the_linear_response_does_not_read_is_refused():
    prior = {"c_glob.a": {"distribution": {"name": "Uniform", "domain": {"lo": 0.0, "hi": 4.0}}}}
    axis = {"space": [{"parameter": "c_glob.a", "explored_values": [0.5, 1.0]}], "record": ["fc_distance"]}
    for spec in (_spec(priors=prior), _reading_spec(explorations={"gain": axis})):
        with pytest.raises(ValueError, match=r"varies \['.*a'\], which the linear response behind \['fc_linear'\]"):
            SimulationExperiment(**spec).render("tvboptim")


@pytest.mark.parametrize(
    "section",
    [
        {"optimizations": {"fit": {**_fit("mean_x")["fit"], "free_parameters": [{"parameter": "c_glob.a"}]}}},
        {
            "algorithms": {
                "tune": {
                    "observations": ["mean_x"],
                    "update_rules": [{"name": "step", "target_parameter": {"name": "a"}, "equation": {"rhs": "a + 0.5"}}],
                    "n_iterations": 1,
                    "simulation_period": 1.0,
                }
            }
        },
    ],
    ids=["fit", "tuning"],
)
def test_a_fit_or_tuning_of_what_the_linear_response_does_not_read_is_refused(section):
    """The observation computed from the analysis would be reported at the fitted parameters with the value of the declared ones."""
    with pytest.raises(ValueError, match=r"varies \['.*a'\], which the linear response behind \['fc_linear'\]"):
        SimulationExperiment(**_reading_spec(**section)).render("tvboptim")


@pytest.mark.parametrize(
    ("parameter", "domain", "delay"),
    [
        ("network.weight", {"lo": 0.1, "hi": 0.8}, {}),
        ("network.conduction_speed", {"lo": 2.5, "hi": 9.0}, {"length": 10.0, "speed": 10.0}),
    ],
    ids=["weight", "slower than declared"],
)
def test_a_prior_on_the_network_gives_each_draw_what_a_sweep_gives_it(parameter, domain, delay):
    """Weights are written across the edges, and the history buffer holds the longest delay the prior allows, not only the declared one."""
    spec = _reading_spec()
    del spec["observations"]["fc_linear"], spec["observations"]["fc_distance"]
    spec["dynamics"]["parameters"]["g"]["value"] = 40.0
    spec["dynamics"]["state_variables"]["x"] = {
        "equation": {"rhs": "-0.2 * x + g * c_glob"},
        "initial_value": 1.0,
        "coupling_variable": True,
    }
    if delay:
        _delay(spec, **delay)
    prior = {parameter: {"distribution": {"name": "Uniform", "domain": domain}}}
    settings = {"max_generations": {"value": 1}}
    inference = {"distance": "excess_x", "priors": prior, "num_samples": 4, "parameters": settings}
    sampled = {**spec, "inferences": {"abc": {**copy.deepcopy(SPEC["inferences"]["abc"]), **inference}}}
    posterior = SimulationExperiment(**copy.deepcopy(sampled)).run("tvboptim").inferences["abc"]
    draws = [float(x) for x in posterior.posterior[parameter]]
    spec["explorations"] = {"same": {"space": [{"parameter": parameter, "explored_values": draws}], "record": ["excess_x"]}}
    swept = np.asarray(SimulationExperiment(**spec).run("tvboptim").explorations["same"].observations["excess_x"]).ravel()
    assert np.ptp(swept) > 1e-4
    np.testing.assert_allclose(posterior.distance, swept, rtol=1e-5)


def test_a_prior_on_a_parameter_per_node_gives_every_node_the_draw():
    spec = _spec(parameters={"max_generations": {"value": 1}}, num_samples=4)
    spec["dynamics"]["parameters"]["g"] = {"value": 0.2, "heterogeneous": True, "shape": "(n_nodes,)"}
    posterior = SimulationExperiment(**spec).run("tvboptim").inferences["abc"]
    np.testing.assert_allclose(posterior.distance, np.abs(posterior.posterior["Leaky.g"] - 0.5), atol=1e-6)


def test_a_prior_on_the_speed_needs_a_slowest_one():
    prior = {"network.conduction_speed": {"distribution": {"name": "Normal", "parameters": {"mean": {"value": 5.0}}}}}
    spec = _spec(priors=prior, distance="mean_x")
    spec["observations"]["mean_x"] = {"source": ["x"], "aggregation": "mean"}
    _delay(spec, length=10.0, speed=10.0)
    with pytest.raises(ValueError, match="conduction_speed.*positive `lo`"):
        SimulationExperiment(**spec).render("tvboptim")


def test_after_tuning_an_observation_joins_the_analysis_with_the_tuned_simulation():
    """`joined` reads the mean of the simulation and the analysis, so the main result holds it from the evaluation after tuning and never from two operating points."""
    spec = _reading_spec(algorithms={"tune": TUNE}, integration={"transient_time": 5.0})
    spec["dynamics"]["state_variables"]["x"]["equation"]["rhs"] = "1.0 - x + g * c_glob"
    spec["functions"]["join"] = {"source_code": "jnp.mean(x) + fc[0, 1]", "arguments": {"x": {}, "fc": {}}}
    arguments = {"x": {"value": "observations.mean_x"}, "fc": {"value": "fc_linear"}}
    spec["observations"]["joined"] = {"source": ["fc_linear"], "pipeline": [{"function": "join", "arguments": arguments}]}
    result = SimulationExperiment(**spec).run("tvboptim", mode="all")
    tuned = result.algorithms["tune"].post_tuning.observations
    expected = np.mean(np.asarray(tuned["mean_x"])) + np.asarray(tuned["fc_linear"])[0, 1]
    for observations in (tuned, result.integration.observations):
        assert float(np.asarray(observations["joined"])) == pytest.approx(expected, abs=1e-6)


def test_without_an_evaluation_after_tuning_the_analysis_stays_and_what_reads_it_is_left_out():
    experiment = SimulationExperiment(**_reading_spec(algorithms={"tune": {**TUNE, "evaluate": False}}))
    observations = experiment.run("tvboptim", mode="all").integration.observations
    assert float(np.asarray(observations["fc_linear"])[0, 1]) == pytest.approx(0.3, abs=1e-6)
    assert "fc_distance" not in observations


def test_a_proposal_settles_under_its_own_values_as_a_swept_cell_does():
    """The state relaxes over about ten time units from its opening at 0 to `I`, so a window measured from another value's settle has another mean."""
    spec = _reading_spec(integration={"transient_time": 5.0})
    spec["dynamics"]["parameters"] = {"I": {"value": 3.0}, "g": {"value": 0.0}}
    spec["dynamics"]["state_variables"]["x"] = {
        "equation": {"rhs": "(I - x + g * c_glob) / 10"},
        "initial_value": 0.0,
        "coupling_variable": True,
    }
    del spec["observations"]["fc_linear"], spec["observations"]["fc_distance"]
    spec["inferences"] = {
        "abc": {
            "sampler": "population_monte_carlo",
            "distance": "excess_x",
            "priors": {"Leaky.I": {"distribution": {"name": "Uniform", "domain": {"lo": 0.0, "hi": 2.0}}}},
            "num_samples": 5,
            "parameters": {"max_generations": {"value": 1}, "initial_threshold": {"value": float("inf")}},
        }
    }
    posterior = SimulationExperiment(**copy.deepcopy(spec)).run("tvboptim").inferences["abc"]
    del spec["inferences"]
    draws = [float(x) for x in posterior.posterior["Leaky.I"]]
    spec["explorations"] = {"same": {"space": [{"parameter": "Leaky.I", "explored_values": draws}], "record": ["excess_x"]}}
    swept = SimulationExperiment(**spec).run("tvboptim").explorations["same"]
    np.testing.assert_allclose(posterior.distance, np.asarray(swept.observations["excess_x"]).ravel(), rtol=1e-5)


def test_the_distance_can_be_an_analysis_itself():
    spec = _spec(distance="leading", parameters={"max_generations": {"value": 1}})
    spec["observations"]["leading"] = {"analysis": {"type": "stability"}}
    posterior = SimulationExperiment(**spec).run("tvboptim").inferences["abc"]
    np.testing.assert_allclose(posterior.distance, 1000 * (posterior.posterior["Leaky.g"] - 1.0), rtol=1e-5)


def test_inferences_of_different_length_keep_each_draw_beside_its_weight(tmp_path):
    xr = pytest.importorskip("xarray")
    spec = _spec(parameters={"max_generations": {"value": 2}})
    spec["inferences"]["short"] = {**copy.deepcopy(spec["inferences"]["abc"]), "num_samples": 20}
    result = SimulationExperiment(**spec).run("tvboptim")
    written = result.save(str(tmp_path), compress=False, record_only=False)
    with xr.open_dataset(next(p for p in written if p.endswith(".h5")), engine="h5netcdf") as ds:
        for name in ("abc", "short"):
            mean = (ds[f"inference__{name}__weights"] * ds[f"inference__{name}__posterior__Leaky.g"]).sum()
            assert float(mean) == pytest.approx(result.inferences[name].mean()["Leaky.g"])
            assert ds[f"inference__{name}__history__threshold"].dims == ("generation",)


@pytest.mark.parametrize(
    ("inference", "message"),
    [
        ({"distance": None}, "no `distance`"),
        ({"distance": "fc_nowhere"}, "'fc_nowhere', which the experiment does not declare"),
        ({"likelihood": {"source": ["fc_distance"], "sigma": 1.0}}, "a `likelihood`"),
        ({"parameters": {"quantile": {"value": 0.5}}}, r"the parameters \['quantile'\]"),
        ({"sampler": "nuts", "distance": None, "parameters": {}}, "no `likelihood`"),
        ({"sampler": "nuts", "likelihood": {"source": ["fc_distance"], "sigma": 1.0}}, "a `distance` or `parameters`"),
        ({"sampler": "gibbs"}, "'gibbs'"),
    ],
)
def test_a_declaration_the_sampler_cannot_use_is_refused_by_name(inference, message):
    with pytest.raises(ValueError, match=message):
        SimulationExperiment(**_spec(**inference)).render("tvboptim")

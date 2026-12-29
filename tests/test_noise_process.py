"""A noise is the process its declaration states, wherever it is declared, and a backend that would draw another one refuses it."""

import numpy as np
import pytest

from tvbo import SimulationExperiment

PLACES = ["state", "integration"]
CORRELATED = {"covariance": {"name": "covariance", "value": [[1.0, 0.5], [0.5, 1.0]]}, "correlated_over": "node"}
PROCESSES = {
    "MultiplicativeNoise": {"additive": False},
    "ColouredNoise": {"noise_type": "ou", "parameters": {"sigma": {"value": 0.2}, "ntau": {"value": 5.0}}},
    "CorrelatedNoise": CORRELATED,
    "DefinedNoise": {"distribution": {"name": "Uniform", "domain": {"lo": -1, "hi": 1}}},
}
SUPPORTED = {("tvb", "MultiplicativeNoise"), ("tvb", "ColouredNoise"), ("tvboptim", "CorrelatedNoise")}


def _experiment(place, noise=None, opening=0.1, duration=1.0):
    noise = {"parameters": {"sigma": {"value": 0.2}}, **(noise or {})}
    states = {name: {"initial_value": opening, "equation": {"rhs": f"-{name}"}} for name in ("x", "y")}
    integration = {"method": "heun", "step_size": 0.1, "duration": duration}
    if place == "integration":
        integration["noise"] = noise
    else:
        states = {name: {**state, "noise": noise} for name, state in states.items()}
    return SimulationExperiment(
        label="noisy",
        dynamics={"name": "Decay", "state_variables": states},
        network={"number_of_nodes": 2},
        integration=integration,
    )


@pytest.mark.parametrize("backend", ["tvboptim", "jax", "tvb", "networkdynamics"])
@pytest.mark.parametrize("process", PROCESSES)
def test_a_declared_process_reaches_the_code_from_both_places_or_is_refused(process, backend):
    noisy = [_experiment(place, PROCESSES[process]) for place in PLACES]
    if (backend, process) not in SUPPORTED:
        for experiment in noisy:
            with pytest.raises(NotImplementedError, match=f"does not support {process}"):
                experiment.render_code(backend)
        return
    on_state, on_integration = (experiment.render_code(backend) for experiment in noisy)
    assert on_state == on_integration != _experiment("state").render_code(backend)


@pytest.mark.parametrize("process", PROCESSES)
def test_a_tvboptim_network_object_refuses_the_noise_it_would_draw_otherwise(process):
    """The object holds independent white noise added to the state, and is built without the check of an experiment."""
    pytest.importorskip("tvboptim")
    from tvbo.adapters.tvboptim import _extract_noise

    assert _extract_noise(_experiment("state").dynamics) is not None
    with pytest.raises(NotImplementedError, match="'Decay' declares .* on x"):
        _extract_noise(_experiment("state", PROCESSES[process]).dynamics)


@pytest.mark.backend_tvb
@pytest.mark.parametrize("place", PLACES)
def test_tvb_scales_a_multiplicative_noise_by_the_state(place):
    """A decay that opens at 0 stays there under a noise the state multiplies, and leaves it under an additive one."""
    pytest.importorskip("tvb")
    assert not np.any(_experiment(place, PROCESSES["MultiplicativeNoise"], opening=0.0).run("tvb").integration.data.values)
    assert np.any(_experiment(place, opening=0.0).run("tvb").integration.data.values)


@pytest.mark.backend_tvb
@pytest.mark.parametrize("place", PLACES)
def test_tvb_correlates_an_ornstein_uhlenbeck_noise_over_its_time(place):
    """The decay follows a noise correlated over many steps, so its increments are correlated where white noise makes them independent."""
    pytest.importorskip("tvb")

    def correlation(noise):
        x = np.diff(
            _experiment(place, noise, duration=400.0).run("tvb").integration.data.sel(variable="x").values.reshape(4000, 2),
            axis=0,
        )
        return np.corrcoef(x[1:, 0], x[:-1, 0])[0, 1]

    assert abs(correlation(None)) < 0.15
    assert correlation(PROCESSES["ColouredNoise"]) > 0.5


def test_an_ornstein_uhlenbeck_noise_states_its_time():
    with pytest.raises(ValueError, match="declare the parameter `ntau`"):
        _experiment("state", {"noise_type": "ou"}).render_code("tvb")


@pytest.mark.parametrize("process", [{"additive": False}, PROCESSES["ColouredNoise"]])
def test_a_state_variable_overrides_only_what_it_states(process):
    """An amplitude of its own leaves the integration's process and seeds as they are, also after a round trip through a file, which spells the defaults of the state variable's noise out."""
    shared = {**process, "settle_seed": 7}
    experiment = _experiment("integration", shared)
    expected = experiment.render_code("tvb")
    for state in experiment.dynamics.state_variables.values():
        state.noise = {"parameters": {"nsig": {"value": 0.02}}}
    for read in (experiment, SimulationExperiment.from_string(experiment.to_yaml())):
        assert read.run_noise.settle_seed == 7
        assert read.render_code("tvb") == expected


def test_a_process_stated_without_an_amplitude_takes_the_integrations():
    experiment = _experiment("integration")
    for state in experiment.dynamics.state_variables.values():
        state.noise = {"additive": False}
    assert experiment.render_code("tvb") == _experiment("integration", {"additive": False}).render_code("tvb")


def test_a_run_draws_one_process():
    experiment = _experiment("integration")
    experiment.dynamics.state_variables["x"].noise = {"additive": False}
    with pytest.raises(NotImplementedError, match="x, y are driven by noises of different kinds"):
        experiment.render_code("tvb")

"""A fit that states an ``integration`` is simulated by it, and takes every slot it leaves out from the experiment."""

from __future__ import annotations

import numpy as np
import pytest

from tvbo import SimulationExperiment

pytest.importorskip("tvboptim")

pytestmark = pytest.mark.backend_tvboptim

STEP, STEPS = 0.5, 4
DECAY = {"Euler": 1 - STEP, "Heun": 1 - STEP + STEP**2 / 2, "Dopri5": np.exp(-STEP)}
"""What one step of each method multiplies the state of ``x' = -k x`` at ``k = 1`` by."""


def _spec(fit=None, method="Euler", **run) -> dict:
    """A decay from one, fitted to the mean of its square over the window, by the integration *fit* states."""
    return {
        "id": 1,
        "dynamics": {
            "name": "Decay",
            "parameters": {"k": {"value": 1.0}},
            "state_variables": {"x": {"initial_value": 1.0, "equation": {"rhs": "-k * x"}}},
            "output": ["x"],
        },
        "network": {"number_of_nodes": 1, "nodes": [{"id": 0, "label": "r0"}], "edges": []},
        "integration": {"method": method, "step_size": STEP, "duration": 2 * STEP * STEPS, **run},
        "functions": {"mean_square": {"source_code": "jnp.mean(x ** 2)", "arguments": {"x": {}}}},
        "observations": {"trace": {"source": ["x"]}},
        "optimizations": {
            "fit": {
                "loss": {"function": "mean_square", "arguments": {"x": {"value": "observations.trace.data"}}},
                "free_parameters": [{"parameter": "Decay.k"}],
                "learning_rate": 0.01,
                "max_iterations": 1,
                **({"integration": fit} if fit else {}),
            }
        },
    }


def _loss(experiment) -> float:
    """The loss at the declared start of the fit."""
    result = experiment.run("tvboptim", mode="optimization", quiet=True)
    return float(np.asarray(result.optimizations["fit"].loss_trajectory).ravel()[0])


def _expected(method: str, steps: int) -> float:
    return float(np.mean(DECAY[method] ** (2.0 * np.arange(1, steps + 1))))


@pytest.mark.parametrize(
    "fit, method, steps",
    [
        (None, "Euler", 2 * STEPS),
        ({"duration": STEP * STEPS}, "Euler", STEPS),
        ({"method": "Heun"}, "Heun", 2 * STEPS),
        ({"method": "heun", "step_size": STEP, "duration": STEP * STEPS}, "Heun", STEPS),
        ({"method": "Dopri5"}, "Dopri5", 2 * STEPS),
    ],
    ids=["none", "duration", "method", "method-step-duration", "adaptive"],
)
def test_a_fit_is_simulated_by_the_integration_it_states(fit, method, steps):
    assert _loss(SimulationExperiment(**_spec(fit))) == pytest.approx(_expected(method, steps), rel=1e-5)


def test_the_simulation_a_fit_returns_is_run_by_its_integration():
    result = SimulationExperiment(**_spec({"method": "Heun", "duration": STEP * STEPS})).run("tvboptim", quiet=True)
    fitted = result.optimizations["fit"]
    data = fitted.simulation.data.values.squeeze()
    k = float(fitted.state.dynamics.k.value)
    assert data.shape == (STEPS,)
    np.testing.assert_allclose(data[1:] / data[:-1], 1 - k * STEP + (k * STEP) ** 2 / 2, rtol=1e-5)


@pytest.mark.parametrize("saved", [False, True], ids=["as-written", "saved-and-reloaded"])
def test_a_fit_follows_the_experiments_integration_changed_after_loading(saved):
    """A saved fit holds only the slots it states, so it still takes the others from the experiment."""
    experiment = SimulationExperiment(**_spec({"duration": STEP * STEPS}))
    if saved:
        experiment = SimulationExperiment.from_string(experiment.to_yaml())
        assert experiment.optimizations["fit"].integration.model_fields_set == {"duration"}
    experiment.integration.method = "Heun"
    assert _loss(experiment) == pytest.approx(_expected("Heun", STEPS), rel=1e-5)


def test_a_record_saved_with_every_slot_takes_the_settle_from_the_experiment_with_a_warning():
    """An earlier tvbo wrote a fit's unstated slots at the schema's defaults, which a record does not tell from a statement."""
    spelled_out = {"method": "Euler", "duration": STEP * STEPS, "step_size": STEP, "transient_time": 0.0, "block_size": 1000}
    experiment = SimulationExperiment(**_spec(spelled_out, transient_time=STEP))
    with pytest.warns(UserWarning, match="takes transient_time from the experiment's integration"):
        assert experiment.fit_integration(experiment.optimizations["fit"]).transient_time == STEP


def test_a_fit_keeps_the_gradient_window_of_the_experiment():
    stated = SimulationExperiment(**_spec({"method": "Heun"}, differentiation={"truncation_window": 2 * STEP}))
    code = "".join(stated.render_code("tvboptim").split())
    assert "solver_kwargs=dict(grad_horizon=2),solver_class=Heun" in code


@pytest.mark.parametrize(
    "slot, value", [("transient_time", 1.0), ("block_size", 7), ("step_size", 0.25), ("noise_draw", "blocked")]
)
def test_a_fit_that_states_what_it_takes_from_the_run_is_refused(slot, value):
    with pytest.raises(NotImplementedError, match=f"optimization 'fit' states its own {slot}"):
        SimulationExperiment(**_spec({slot: value})).render_code("tvboptim")


@pytest.mark.parametrize("slot", ["duration", "method", "step_size"])
def test_a_slot_a_fit_writes_as_null_is_not_stated(slot):
    stated = {"method": "Heun", "duration": STEP * STEPS, slot: None}
    experiment = SimulationExperiment(**_spec(stated))
    integration = experiment.fit_integration(experiment.optimizations["fit"])
    assert getattr(integration, slot) == getattr(experiment.integration, slot)
    experiment.render_code("tvboptim")


def test_a_step_the_experiment_writes_as_null_is_the_schema_s_default():
    experiment = SimulationExperiment(**_spec({"method": "Heun"}))
    experiment.integration.step_size = None
    default = type(experiment.integration)().step_size
    assert experiment.fit_integration(experiment.optimizations["fit"]).step_size == default


def test_a_clock_stated_as_the_default_the_experiment_leaves_out_is_the_same_clock(recwarn):
    experiment = SimulationExperiment(**_spec({"method": "Heun", "time_unit": "ms"}))
    assert experiment.fit_integration(experiment.optimizations["fit"]).time_unit == "ms"
    assert not [warning for warning in recwarn if "optimization 'fit'" in str(warning.message)]


def test_a_record_saved_with_every_slot_names_the_defaults_it_integrates_by():
    """Euler and the experiment's tolerances would be overridden by the Heun and the 1e-10 a saved fit holds unasked, so they are named."""
    spelled_out = {"method": "Heun", "abs_tol": 1e-10, "rel_tol": 1e-10, "transient_time": 0.0, "block_size": 1000}
    experiment = SimulationExperiment(**_spec(spelled_out, abs_tol=1e-6))
    with pytest.warns(UserWarning, match="integrates by the schema's default for method, abs_tol, which its record holds"):
        assert experiment.fit_integration(experiment.optimizations["fit"]).method == "Heun"


def test_a_default_a_fit_states_by_itself_raises_no_warning(recwarn):
    experiment = SimulationExperiment(**_spec({"method": "heun"}))
    experiment.fit_integration(experiment.optimizations["fit"])
    assert not [warning for warning in recwarn if "optimization 'fit'" in str(warning.message)]

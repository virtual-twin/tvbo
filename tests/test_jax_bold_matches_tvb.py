"""The BOLD of the jax backend is what TVB's own ``Bold`` monitor records of the same trajectory."""

import numpy as np
import pytest

pytest.importorskip("tvb")

from tvb.datatypes.equations import FirstOrderVolterra, Gamma
from tvb.simulator.monitors import Bold

from tvbo import SimulationExperiment

pytestmark = [pytest.mark.backend_jax, pytest.mark.backend_tvb]

DT, PERIOD, DURATION = 0.1, 500.0, 2000.0


def _run(**observations):
    return SimulationExperiment(
        dynamics={"iri": "tvbo:models/Generic2dOscillator"},
        integration={"method": "Heun", "step_size": DT, "duration": DURATION},
        observations=observations,
    ).run("jax")


@pytest.mark.parametrize(("declared", "kernel"), [("bold_tvb", FirstOrderVolterra), ("bold_gamma", Gamma)])
def test_the_bold_of_jax_is_tvbs(declared, kernel):
    result = _run(BOLD={"iri": f"tvbo:observation_models/{declared}", "period": PERIOD})
    states = np.asarray(_run().integration.data, dtype=float)
    monitor = Bold(period=PERIOD, hrf_kernel=kernel())
    monitor.voi, monitor.dt, monitor.istep = np.arange(states.shape[1]), DT, round(PERIOD / DT)
    monitor.compute_hrf()
    sample = (states.shape[1], 1, 1)
    monitor._interim_stock = np.zeros((monitor._interim_istep, *sample))
    monitor._stock = np.zeros((monitor._stock_steps, *sample))
    recorded = [monitor.sample(step, state.reshape(sample)) for step, state in enumerate(states, start=1)]
    expected = np.array([sampled[1].ravel() for sampled in recorded if sampled is not None])
    np.testing.assert_allclose(np.asarray(result.observations["BOLD"].data).reshape(expected.shape), expected, rtol=1e-6)


@pytest.mark.parametrize("order", [("tvb", "double_exponential"), ("double_exponential", "tvb")])
def test_two_monitors_whose_steps_share_a_name_keep_their_own(order):
    declared = {name: {"iri": f"tvbo:observation_models/bold_{name}", "period": PERIOD} for name in order}
    together = _run(**declared)
    for name in order:
        alone = _run(**{name: declared[name]})
        np.testing.assert_array_equal(together.observations[name].data, alone.observations[name].data)

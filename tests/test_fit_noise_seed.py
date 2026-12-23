"""A fit integrates the noise of the run's seed, whether or not the run integrates its base simulation first.

`run_experiment` integrates the base simulation only where the mode asks for it: a fit run alone (``mode="optimization"``), and every mode but ``simulation`` of an experiment that declares an algorithm, prepare the base state without integrating it, and the fit's loss integrates that state. The state carries the noise key of the ``random_seed`` passed to the run, so the fit draws that seed's noise, the noise the base simulation draws at it.
"""

from __future__ import annotations

import numpy as np
import pytest

from tvbo import SimulationExperiment

pytest.importorskip("tvboptim")

pytestmark = pytest.mark.backend_tvboptim

SPEC = """
id: 1
dynamics:
  name: Leak
  parameters:
    k: {value: 1.0}
    tau: {value: 5.0, heterogeneous: true, shape: "(n_nodes,)"}
  state_variables:
    x: {initial_value: 0.0, equation: {rhs: "(k - x) / tau"}}
  output: [x]
network:
  number_of_nodes: 1
  nodes: [{id: 0, label: r0}]
  edges: []
integration:
  method: heun
  step_size: 0.1
  duration: 4.0
  unit: ms
  noise: {parameters: {sigma: {value: 0.1}}}
execution: {random_seed: 1}
functions:
  squared_mean: {source_code: "jnp.mean(x ** 2)", arguments: {x: {}}}
observations:
  mean_x: {source: [x], aggregation: mean}
optimizations:
  fit:
    loss: {function: squared_mean, arguments: {x: {value: observations.mean_x.data}}}
    free_parameters: [{parameter: Leak.k}]
    algorithm: adam
    learning_rate: 0.01
    max_iterations: 2
"""

ALGORITHM = """
algorithms:
  tune:
    objective: {type: activity_target, target_variable: x, target_value: 0.5}
    observations: [mean_x]
    update_rules:
      - name: tau_update
        target_parameter: {name: tau}
        equation: {rhs: "tau + 0.1 * (mean_x - 0.5)"}
    n_iterations: 2
    simulation_period: 4.0
"""


def _losses(spec: str, mode: str, seed: int) -> np.ndarray:
    """The fit's loss at each step, run in *mode* with *seed* passed to the run."""
    result = SimulationExperiment.from_string(spec).run("tvboptim", mode=mode, random_seed=seed, quiet=True)
    return np.asarray(result.optimizations["fit"].loss_trajectory, dtype=float)


@pytest.mark.parametrize(
    "spec, mode", [(SPEC, "optimization"), (SPEC + ALGORITHM, "all")], ids=["fit-alone", "after-an-algorithm"]
)
def test_two_seeds_of_a_fit_run_without_its_base_simulation_draw_different_noise(spec, mode):
    one, again, two = (_losses(spec, mode, seed) for seed in (1, 1, 2))
    np.testing.assert_array_equal(one, again, err_msg="one seed, two realisations")
    assert not np.allclose(one, two), f"seeds 1 and 2 fit against the same noise: {one}"


def test_a_fit_run_alone_draws_the_noise_its_base_simulation_draws_at_that_seed():
    """The loss at the declared start is the loss of the base simulation run with the same seed."""
    base = SimulationExperiment.from_string(SPEC).run("tvboptim", mode="simulation", random_seed=2, quiet=True)
    mean_x = np.asarray(base.observations["mean_x"], dtype=float)
    np.testing.assert_allclose(_losses(SPEC, "optimization", 2)[0], np.mean(mean_x**2), rtol=1e-6)

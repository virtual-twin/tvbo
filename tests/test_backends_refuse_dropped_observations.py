"""A backend that emits no observation refuses an experiment that declares one, instead of returning the raw trajectory as if it had computed it.

The refusal is the capability `Observations`, which such a backend's record does not list; `require_observations` checks a result all the same, for a backend whose record claims more than its runner returns.
"""

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.generate.backends.base import require_observations
from tvbo.run.results.experiment import ExperimentResult
from tvbo.run.results.exploration import ExplorationResult
from tvbo.run.results.simulation import SimulationResult
from tvbo.specify.elaboration.features import refuse_unsupported

DYNAMICS = """
label: Dropped observation
dynamics:
  name: Relax
  parameters: {k: {value: 0.5}}
  state_variables:
    x: {equation: {rhs: "k - x"}, initial_value: 0.0}
integration: {method: euler, step_size: 1.0, duration: 10.0}
"""
OBSERVED = DYNAMICS + "observations:\n  m: {source: [x], aggregation: mean}\n"


def test_the_python_backend_refuses_a_declared_observation():
    with pytest.raises(NotImplementedError, match="python backend does not support Observations, needed by observation 'm'"):
        SimulationExperiment.from_string(OBSERVED).run("python")


def test_an_experiment_without_observations_still_runs_on_python():
    assert SimulationExperiment.from_string(DYNAMICS).run("python").integration.data is not None


def test_the_refusal_names_every_declared_observation():
    experiment = SimulationExperiment.from_string(OBSERVED + "  s: {source: [x], aggregation: std}\n")
    with pytest.raises(
        NotImplementedError, match="julia backend does not support Observations, needed by observation 'm'; observation 's'"
    ):
        refuse_unsupported(experiment, "julia")


def test_a_result_without_any_observation_is_refused():
    experiment = SimulationExperiment.from_string(OBSERVED)
    with pytest.raises(
        NotImplementedError, match=r"pyrates backend returned the trajectory alone and none of the observations .*\(m\)"
    ):
        require_observations(experiment, ExperimentResult(integration=SimulationResult(observations={})), "pyrates")
    unobserved_grid = ExperimentResult(
        integration=SimulationResult(observations={}), explorations={"grid": ExplorationResult(name="grid")}
    )
    with pytest.raises(
        NotImplementedError, match=r"pyrates backend returned the trajectory alone and none of the observations .*\(m\)"
    ):
        require_observations(experiment, unobserved_grid, "pyrates")


def test_a_result_carrying_observations_or_no_trajectory_passes():
    experiment = SimulationExperiment.from_string(OBSERVED)
    require_observations(experiment, ExperimentResult(integration=SimulationResult(observations={"m": 1.0})), "tvb")
    require_observations(experiment, ExperimentResult(), "bifurcationkit")
    require_observations(
        experiment,
        ExperimentResult(
            integration=SimulationResult(observations={}),
            explorations={"grid": ExplorationResult(name="grid", observations={"m": np.zeros(3)})},
        ),
        "tvboptim",
    )


@pytest.mark.backend_pyrates
def test_the_dispatcher_refuses_a_backend_that_never_reads_observations():
    pytest.importorskip("pyrates")
    with pytest.raises(NotImplementedError, match="pyrates backend does not support Observations, needed by observation 'm'"):
        SimulationExperiment.from_string(OBSERVED).run("pyrates")

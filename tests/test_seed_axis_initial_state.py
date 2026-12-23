"""An initial state drawn under the run's seed is drawn again for every cell of a seed axis.

A `StateVariable.distribution` without a seed of its own follows `execution.random_seed`, so a cell of an `execution.random_seed` axis, which is the experiment at that seed, opens from the state that seed draws, with or without a settle before the measured window. A distribution with its own seed keeps its one draw in every cell and gives the axis nothing to read.
"""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("tvboptim")
import jax.numpy as jnp  # noqa: E402

from tvbo import SimulationExperiment  # noqa: E402

pytestmark = pytest.mark.backend_tvboptim

DRAWN = "distribution: {name: Uniform, domain: {lo: 0.5, hi: 2.0}}"
OWN = "distribution: {name: Uniform, domain: {lo: 0.5, hi: 2.0}, seed: 11}"

DECAY = """
id: 1
label: Two uncoupled decays from drawn starts
dynamics:
  name: Decay
  parameters:
    k: {{value: 0.1}}
  state_variables:
    x: {{equation: {{rhs: "-k*x"}}, initial_value: 1.0, {x}}}
    y: {{equation: {{rhs: "-k*y"}}, initial_value: 1.0, {y}}}
network:
  label: Five
  number_of_nodes: 5
integration: {{method: euler, step_size: 0.5, duration: 2.0, transient_time: {settle}, unit: ms}}
execution: {{random_seed: {seed}}}
observations:
  x_last: {{label: Final x, source: [x], aggregation: last}}
  y_last: {{label: Final y, source: [y], aggregation: last}}
"""

SEED_AXIS = """
explorations:
  seeds:
    space:
      execution.random_seed: {explored_values: [1, 2, 3]}
"""


def _decay(x=DRAWN, y=DRAWN, seed=7, settle=0.0):
    return DECAY.format(x=x, y=y, seed=seed, settle=settle)


def _cells(spec, name):
    cells = (
        SimulationExperiment.from_string(spec + SEED_AXIS).run("tvboptim", quiet=True).explorations["seeds"].observations[name]
    )
    assert cells.dims[0] == "execution.random_seed"
    return np.asarray(cells).reshape(3, 5)


def _alone(spec, name):
    return np.asarray(
        SimulationExperiment.from_string(spec).run("tvboptim", quiet=True).integration.observations[name].data
    ).reshape(5)


@pytest.mark.parametrize("settle", [0.0, 1.0])
def test_every_cell_of_a_seed_axis_opens_where_a_run_at_that_seed_opens(settle):
    cells = _cells(_decay(settle=settle), "x_last")
    assert np.unique(cells.round(9), axis=0).shape[0] == 3
    for row, seed in zip(cells, (1, 2, 3), strict=True):
        np.testing.assert_allclose(row, _alone(_decay(seed=seed, settle=settle), "x_last"), rtol=1e-12)


def _trials(spec):
    axis = SEED_AXIS.replace("seeds:\n", "seeds:\n    n_trials: 4\n").replace("[1, 2, 3]", "[1, 2]")
    run = SimulationExperiment.from_string(spec + axis).run("tvboptim", quiet=True)
    return np.asarray(run.explorations["seeds"].observations["x_last"]).reshape(2, 4, 5)


def test_every_trial_of_a_seed_cell_draws_its_own_initial_state():
    """The cell's seed keys the trials' draws and does not replace them, so the trials differ within a cell and between cells."""
    assert np.unique(_trials(_decay()).reshape(8, 5).round(9), axis=0).shape[0] == 8


def test_a_swept_initial_condition_stands_in_every_cell_of_a_seed_axis():
    """A node declares a start for the swept variable, which the sweep replaces as it does without a seed axis."""
    spec = _decay(y="domain: {lo: 0, hi: 10}").replace("number_of_nodes: 5", "nodes: [{id: 0, state: {y: 3.0}}, {id: 1}]")
    axes = SEED_AXIS + "      initial_conditions.y: {explored_values: [5.0, 9.0]}\n"
    run = SimulationExperiment.from_string(spec + axes).run("tvboptim", quiet=True).explorations["seeds"]
    cells = np.asarray(run.observations["y_last"]).reshape(3, 2, 2)
    np.testing.assert_allclose(cells[:, 1], cells[:, 0] * 9 / 5, rtol=1e-9)
    np.testing.assert_allclose(cells[..., 0], cells[..., 1], rtol=1e-9)


def test_a_distribution_with_its_own_seed_keeps_its_draw_in_every_cell():
    spec = _decay(y=OWN)
    drawn, kept = _cells(spec, "x_last"), _cells(spec, "y_last")
    assert np.unique(drawn.round(9), axis=0).shape[0] == 3
    assert np.unique(kept.round(9), axis=0).shape[0] == 1
    np.testing.assert_allclose(kept[0], _alone(spec, "y_last"), rtol=1e-12)


def test_a_seed_axis_with_only_self_seeded_initial_states_has_no_consumer():
    with pytest.raises(ValueError, match="has no consumer"):
        SimulationExperiment.from_string(_decay(x=OWN, y=OWN) + SEED_AXIS).render_code("tvboptim")


def test_a_seed_passed_at_run_time_keys_the_initial_state_as_the_declared_one_does():
    def opening(spec, **run):
        experiment = SimulationExperiment.from_string(spec)
        module = experiment.execute("tvboptim")
        weights = np.asarray(experiment.network.matrix("weight", format="dense", apply_transforms=False), dtype=float)
        return np.asarray(module.run_simulation(module.create_network(jnp.asarray(weights)), run_main=False, **run).opening)

    np.testing.assert_array_equal(opening(_decay(seed=1), random_seed=2), opening(_decay(seed=2)))

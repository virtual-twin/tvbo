"""A sweep that declares ``sweep_seeding: redrawn`` opens every point from an initial state of its own.

The draw of a point follows the run's seed and the point's number in the sweep, so it is the draw the trial of that number opens from, a second run repeats it, and a shard draws what the whole sweep draws at its points.
"""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment  # noqa: E402

pytestmark = pytest.mark.backend_tvboptim

SPEC = """
id: 1
label: Uncoupled decays from drawn starts
dynamics:
  name: Decay
  parameters:
    k: {{value: 0.1}}
    c: {{value: 0.0}}
  state_variables:
    x: {{equation: {{rhs: "-(k + c)*x"}}, initial_value: 1.0, {x}}}
network:
  label: Five
  number_of_nodes: 5
integration: {{method: euler, step_size: 0.5, duration: 2.0, transient_time: {settle}, unit: ms}}
execution: {{random_seed: {seed}}}
observations:
  x_last: {{label: Final x, source: [x], aggregation: last}}
explorations:
  sweep:
{sweep}
"""
DRAWN = "distribution: {name: Uniform, domain: {lo: 0.5, hi: 2.0}}"
OWN = "distribution: {name: Uniform, domain: {lo: 0.5, hi: 2.0}, seed: 11}"
AXES = """    space:
      Decay.c: {explored_values: [0.0, 0.5]}
      Decay.k: {explored_values: [0.1, 0.2, 0.3]}
"""
RATES = np.add.outer([0.0, 0.5], [0.1, 0.2, 0.3])
"""The decay rate of every point of the sweep, by its two axes in the order the grid numbers its points in."""
REDRAWN = "    sweep_seeding: redrawn\n"


def _spec(sweep, x=DRAWN, seed=7, settle=0.0):
    return SPEC.format(sweep=sweep, x=x, seed=seed, settle=settle)


def _openings(sweep, rates, settle=0.0, run=None, **spec):
    """The state every point opened from, one row of nodes each, its recorded end divided by the decay over the run at *rates*; *run* holds what the run is passed."""
    result = SimulationExperiment.from_string(_spec(sweep, settle=settle, **spec)).run("tvboptim", quiet=True, **(run or {}))
    ends = np.asarray(result.explorations["sweep"].observations["x_last"]).reshape(np.size(rates), 5)
    return ends / (1 - 0.5 * np.ravel(rates)[:, None]) ** round((2.0 + settle) / 0.5)


def _drawn(values):
    return np.unique(values.reshape(-1, 5).round(9), axis=0).shape[0]


@pytest.mark.parametrize("settle", [0.0, 1.0])
def test_each_point_opens_where_the_trial_of_its_number_opens(settle):
    trials = _openings("    n_trials: 6\n", np.full(6, 0.1), settle=settle)
    points = _openings(REDRAWN + AXES, RATES, settle=settle)
    assert _drawn(points) == 6
    np.testing.assert_allclose(points, trials, rtol=1e-12)


def test_an_independent_sweep_keeps_one_start_for_every_point():
    assert _drawn(_openings(AXES, RATES)) == 1


def test_another_seed_draws_other_starts():
    assert _drawn(np.concatenate([_openings(REDRAWN + AXES, RATES, seed=seed) for seed in (7, 8)])) == 12


@pytest.mark.parametrize("trials", [1, 3])
def test_a_seed_passed_at_run_time_draws_as_the_declared_one_does(trials):
    sweep, rates = REDRAWN + f"    n_trials: {trials}\n" + AXES, np.repeat(RATES, trials)
    np.testing.assert_array_equal(_openings(sweep, rates, run={"random_seed": 8}), _openings(sweep, rates, seed=8))


def test_a_distribution_with_its_own_seed_is_redrawn_under_it():
    points = _openings(REDRAWN + AXES, RATES, x=OWN)
    assert _drawn(points) == 6
    np.testing.assert_array_equal(points, _openings(REDRAWN + AXES, RATES, x=OWN, seed=8))


def test_the_trials_of_every_point_are_drawn_anew():
    assert _drawn(_openings(REDRAWN + "    n_trials: 3\n" + AXES, np.repeat(RATES, 3))) == 18


def test_a_seed_axis_beside_it_seeds_the_draws():
    axes = AXES.replace("Decay.c: {explored_values: [0.0, 0.5]}", "execution.random_seed: {explored_values: [1, 2]}")
    assert _drawn(_openings(REDRAWN + axes, np.tile([0.1, 0.2, 0.3], 2))) == 6


def test_a_paired_sweep_redraws_every_pair():
    axes = AXES.replace("[0.0, 0.5]", "[0.0, 0.5, 1.0]")
    assert _drawn(_openings(REDRAWN + "    mode: zip\n" + axes, [0.1, 0.7, 1.3])) == 3


@pytest.mark.parametrize("shard", [0, 1])
def test_a_shard_draws_what_the_whole_sweep_draws_at_its_points(shard):
    part = _openings(REDRAWN + AXES, RATES.ravel()[shard::2], run={"shard": (shard, 2)})
    np.testing.assert_allclose(part, _openings(REDRAWN + AXES, RATES)[shard::2], rtol=1e-12)


def test_jobs_fanned_over_an_axis_are_refused_where_shards_are_not():
    from tvbo.run.workflow.planner import plan

    def planned(**distribute):
        experiment = SimulationExperiment.from_string(_spec(REDRAWN + AXES))
        return plan(
            study_key="s",
            experiment=experiment,
            backend="tvboptim",
            engine="snakemake",
            workflow_spec={"distribute": distribute},
        )

    assert planned(chunk=2).n_array_tasks == 2
    with pytest.raises(ValueError, match="Decay.k.*redrawn"):
        planned(workflow=["Decay.k"])


def test_a_pin_on_an_axis_of_the_sweep_is_refused():
    from tvbo.run.study.errors import StudyRunError
    from tvbo.run.study.pins import apply_axis_pins

    with pytest.raises(StudyRunError, match="Decay.k.*redrawn"):
        apply_axis_pins(SimulationExperiment.from_string(_spec(REDRAWN + AXES)), [("Decay.k", 0.1)])


@pytest.mark.parametrize(
    "sweep, x, said",
    [
        (REDRAWN + AXES, "domain: {lo: 0, hi: 10}", "no state variable declares a `distribution`"),
        (REDRAWN + "    n_trials: 3\n", DRAWN, "sweeps no axis"),
    ],
)
def test_a_sweep_with_nothing_to_redraw_is_refused(sweep, x, said):
    with pytest.raises(ValueError, match=f"redrawn.*{said}"):
        SimulationExperiment.from_string(_spec(sweep, x=x)).render("tvboptim")


def test_a_sweep_that_opens_from_another_experiments_state_is_refused():
    spec = _spec(REDRAWN + AXES) + "initial_state: {method: from_experiment, source_experiment: 2}\n"
    with pytest.raises(ValueError, match="redrawn.*from_experiment"):
        SimulationExperiment.from_string(spec).render("tvboptim")


def test_pyrates_refuses_to_redraw():
    pytest.importorskip("pyrates")
    one_node = _spec(REDRAWN + AXES).replace("number_of_nodes: 5", "number_of_nodes: 1")
    experiment = SimulationExperiment.from_string(one_node)
    experiment.observations = {}
    with pytest.raises(NotImplementedError, match="redrawn.*tvboptim"):
        experiment.run("pyrates")


@pytest.mark.parametrize("sweep", ["    n_trials: 3\n", REDRAWN + "    n_trials: 3\n" + AXES], ids=["ensemble", "redrawn"])
def test_the_nodes_own_states_stand_in_every_trial(sweep):
    """A node that states its opening value opens there in every trial, and every other node from the draw it has without it."""

    def ends(spec):
        outputs = SimulationExperiment.from_string(spec).run("tvboptim", quiet=True).explorations["sweep"].observations
        return outputs["x_last"].drop_vars("node").squeeze("variable")

    drawn = _spec(sweep)
    stated = drawn.replace("nodes: 5\n", "nodes: 5\n  nodes: [{id: 0, state: {x: 5.0}}, {id: 1}, {id: 2}, {id: 3}, {id: 4}]\n")
    fixed = ends(_spec(sweep, x="distribution: {name: Uniform, domain: {lo: 5.0, hi: 5.0}}"))
    np.testing.assert_allclose(ends(stated).isel(node=0), fixed.isel(node=0))
    np.testing.assert_array_equal(ends(stated).isel(node=slice(1, None)), ends(drawn).isel(node=slice(1, None)))


def test_an_algorithm_tunes_a_point_from_the_start_of_its_first_trial():
    """The trials of point ``p`` are the draws ``p * n_trials + i``, so its tuning opens from the draw ``p * n_trials``, never from a trial of another point."""
    tuned = """  x_mean: {label: Mean x, source: [x], aggregation: mean}
algorithms:
  tune:
    observations: [x_mean]
    update_rules: [{name: hold, target_parameter: {name: k}, equation: {rhs: "k + 0*x_mean"}}]
    n_iterations: 1
    simulation_period: 1.0
explorations:
  sweep:
    algorithms: [tune]
"""
    spec = _spec(REDRAWN + "    n_trials: 3\n    space: {Decay.c: {explored_values: [0.0, 0.5]}}\n")
    spec = spec.replace("explorations:\n  sweep:\n", tuned)
    code = "".join(SimulationExperiment.from_string(spec).render_code("tvboptim").split()).replace('"', "'")
    assert "_sample_initial_conditions(s,kwargs.get('random_seed'),s.dynamics._cell*3)" in code

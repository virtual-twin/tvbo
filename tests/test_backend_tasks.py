"""A run or a kit on a backend that would leave out what the experiment declares beside its simulation, a sweep, a fit, a tuning or an inference, stops and names the backends that run it."""

from __future__ import annotations

import pytest

from tvbo import SimulationExperiment
from tvbo.run.workflow.planner import plan
from tvbo.specify.datamodel import Backend
from tvbo.specify.elaboration.features import TASKS, refuse_unperformed, refuse_unsupported

pytestmark = pytest.mark.backend_core

DECLARED = {
    "explorations": {"rates": {"space": [{"parameter": "Decay.k", "explored_values": [1.0, 2.0]}]}},
    "optimizations": {"rates": {}},
    "algorithms": {"rates": {}},
    "inferences": {"rates": {}},
}


def _decay(**declared) -> SimulationExperiment:
    """``x' = -k x`` by Euler, with what *declared* adds beside its simulation."""
    model = {
        "name": "Decay",
        "parameters": {"k": {"value": 1.0}},
        "state_variables": {"x": {"equation": {"rhs": "-k * x"}, "initial_value": 1.0}},
    }
    return SimulationExperiment(
        label="Decay", dynamics=model, integration={"method": "Euler", "step_size": 0.1, "duration": 1.0}, **declared
    )


def _swept(**exploration) -> SimulationExperiment:
    return _decay(explorations={"rates": {**DECLARED["explorations"]["rates"], **exploration}})


@pytest.mark.parametrize("owner", TASKS)
@pytest.mark.parametrize("backend", ["jax", "tvb", "nd", "mtk", "julia", "lems", "brian2", "cuda", "gillespie"])
def test_a_run_that_would_leave_a_declaration_out_stops(backend, owner):
    with pytest.raises(NotImplementedError, match=rf"runs no {owner} in-process, and 'Decay' declares rates.*tvboptim"):
        refuse_unperformed(_decay(**{owner: DECLARED[owner]}), backend)


@pytest.mark.parametrize("owner", TASKS)
def test_the_run_itself_refuses_what_it_would_leave_out(owner):
    with pytest.raises(NotImplementedError, match=f"the jax backend runs no {owner} in-process"):
        _decay(**{owner: DECLARED[owner]}).run("jax")


@pytest.mark.parametrize("owner", [owner for owner in TASKS if owner != "explorations"])
def test_a_kit_is_refused_when_it_is_planned_unless_its_cells_are_the_sweep(owner):
    with pytest.raises(NotImplementedError, match=f"the jax backend runs no {owner} in-process"):
        plan(study_key="s", experiment=_decay(**{owner: DECLARED[owner]}), backend="jax", engine="snakemake")
    assert plan(study_key="s", experiment=_swept(), backend="jax", engine="snakemake").n_workflow_cells == 2


@pytest.mark.parametrize("backend", ["tvboptim", "pyrates", "python", "bifurcationkit", "numcont", "pycobi"])
def test_a_sweep_passes_where_the_run_does_it(backend):
    refuse_unperformed(_swept(), backend)


def test_a_sweep_is_sent_to_a_kit_only_where_one_can_be_written():
    with pytest.raises(NotImplementedError, match="--backend tvb`"):
        refuse_unperformed(_swept(), "tvb")
    with pytest.raises(NotImplementedError) as refused:
        refuse_unperformed(_swept(), "no-such-backend")
    assert "workflow kit" not in str(refused.value)


@pytest.mark.parametrize(
    ("strategy", "able"), [("continuation", "brian2"), ("nsga2", "tvboptim"), ("adiabatic_scan", "tvboptim")]
)
def test_a_sweep_that_is_no_grid_runs_only_where_its_strategy_does(strategy, able):
    experiment = _swept(strategy=strategy)
    for backend in ("python", "pyrates", "jax", "tvboptim", "brian2"):
        if backend == able:
            refuse_unsupported(experiment, backend)
            continue
        with pytest.raises(NotImplementedError, match=rf"exploration 'rates', whose strategy is {strategy}.*{able}"):
            refuse_unsupported(experiment, backend)


def test_only_a_backend_that_sweeps_batches_an_axis():
    """The planner leaves a batched axis to the run, so a backend whose run refuses a sweep batches none."""
    continues = {"NumericalContinuation", "ParameterExploration"}
    assert {b.key for b in Backend.every() if b.vectorizes} == {"tvboptim", "pyrates", "bifurcationkit"}
    assert all(continues & {*b.performs} for b in Backend.every() if b.vectorizes)


def test_a_continuation_left_out_of_a_run_is_named(caplog):
    result = _decay(continuations={"branch": {}}).run("python")
    assert "follows no branch" in caplog.text and "branch" in caplog.text and "bifurcationkit" in caplog.text
    assert not result.continuations

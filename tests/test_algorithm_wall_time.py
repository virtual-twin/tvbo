"""An online tuning algorithm that declares a wall-time budget records the wall-clock time of its recorded iterations, and stops once the budget is used up.

The time is the seconds since the algorithm's first stage began, read inside the tuning loop at every recorded iteration once its update has been computed. A budget stops the loop after the first recorded iteration that ends past it: no later iteration updates the parameters, no later stage runs, the stopping iteration is recorded as `stopped_at`, the history ends with it, and the tuned model is evaluated as after the last stage. Absent a budget the rendered loop carries neither a clock nor stopping machinery and the result holds no wall time. A budget on an algorithm its caller traces, a nested include, an exploration's cells or a cohort on device, is refused when the experiment is loaded or configured.
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment, database_path
from tvbo.datamodel import AlgorithmStage, Exploration, Parameter, StateSelection

_EXP = database_path / "experiments" / "EI_Tuning_FIC_EIB_Optimization.yaml"
_CLOCK_TOKENS = ("_halted", "stopped_at", "WallClock", "io_callback", "wall_clock", "wall_time", "_wall_dtype")
_USED_UP = 1e-9  # seconds: used up by the first recorded iteration


def _fic(n_iter=6, budget=None):
    """FIC alone, on a short trajectory without a settle and without its post-tuning evaluation."""
    exp = SimulationExperiment.from_file(str(_EXP))
    exp.integration.duration = 1440.0
    exp.integration.transient_time = 0.0
    fic = exp.algorithms["fic"]
    fic.n_iterations = n_iter
    fic.evaluate = False
    fic.wall_time_budget = budget
    exp.algorithms = {"fic": fic}
    exp.optimizations = None
    exp.explorations = None
    return exp


def test_absent_a_budget_the_loop_renders_neither_a_clock_nor_stopping_machinery():
    code = _fic().render_code("tvboptim")
    for token in _CLOCK_TOKENS:
        assert token not in code, token


def test_a_declared_budget_renders_the_stop():
    code = _fic(budget=900.0).render_code("tvboptim")
    assert "_halted" in code and "900.0" in code


def test_the_report_prints_a_declared_budget():
    assert "| Wall-time budget | 900.0 s |" in _fic(budget=900.0).render("markdown")
    assert "Wall-time budget" not in _fic().render("markdown")


def test_the_stopping_iteration_is_read_off_the_loop_carry():
    code = _fic(budget=900.0).render_code("tvboptim")
    after_scan = code[code.index("_fic_tuning_core(") : code.index("def _fic_tuning_core_impl(")]
    assert '_ls_final["_halted_at"]' in after_scan
    assert ">= 900.0" not in after_scan


@pytest.mark.parametrize("budget", [0.0, -5.0])
def test_a_budget_that_is_not_positive_is_refused_at_load(budget):
    with pytest.raises(ValueError, match=r"algorithm 'fic'.*wall_time_budget.*positive"):
        _fic(budget=budget).elaborate()


def test_a_budget_on_an_algorithm_run_as_a_nested_include_is_refused_at_load():
    exp = SimulationExperiment.from_file(str(_EXP))
    exp.algorithms["fic"].wall_time_budget = 60.0
    exp.algorithms["fic_eib"].includes[0].mode = "nested"
    with pytest.raises(ValueError, match=r"algorithm 'fic'.*wall_time_budget.*nested.*'fic_eib'"):
        exp = exp.elaborate()


def test_a_budget_on_an_algorithm_tuning_a_cohort_on_device_is_refused():
    from tvbo.classes.optimization import refuse_budget_under_a_trace

    algorithms = {"fic": SimpleNamespace(wall_time_budget=60.0, includes=[])}
    refuse_budget_under_a_trace(algorithms, {}, cohort_on_device=False)
    with pytest.raises(ValueError, match=r"algorithm 'fic'.*wall_time_budget.*cohort on device"):
        refuse_budget_under_a_trace(algorithms, {}, cohort_on_device=True)


@pytest.mark.backend_tvboptim
def test_the_recorded_iterations_of_a_budgeted_algorithm_carry_their_wall_time():
    algo = _fic(budget=900.0).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    wall = np.asarray(algo.history["wall_time"])
    assert wall.shape == np.asarray(algo.history["J_i"]).shape[:1]
    assert np.all(wall > 0) and np.all(np.diff(wall) >= 0)
    assert algo.stopped_at is None


@pytest.mark.backend_tvboptim
def test_a_used_up_budget_stops_the_loop_after_its_first_iteration():
    unlimited = _fic().run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    stopped = _fic(budget=_USED_UP).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    assert "wall_time" not in unlimited.history and unlimited.get("stopped_at") is None
    assert stopped.stopped_at == 0
    assert np.asarray(stopped.history["wall_time"]).shape == (1,)
    assert np.asarray(stopped.history["J_i"]).shape[0] == 1
    np.testing.assert_allclose(np.asarray(stopped.history["J_i"])[0], np.asarray(unlimited.history["J_i"])[0])


def _staged(exp, n_iter=3):
    """*exp* with FIC tuned in two stages of *n_iter* iterations each."""
    exp.algorithms["fic"].stages = [
        AlgorithmStage(n_iterations=n_iter, arguments=[Parameter(name="eta", value=eta)]) for eta in (0.10, 0.05)
    ]
    return exp


@pytest.mark.backend_tvboptim
def test_a_budget_used_up_in_the_first_stage_runs_no_later_stage():
    algo = _staged(_fic(budget=_USED_UP)).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    assert algo.stopped_at == 0
    assert len(algo.stage_conv) == 1
    assert np.asarray(algo.history["J_i"]).shape[0] == 1


def _fic_eib_in_stages(etas, n_iter=3, budget=None):
    """FIC-EIB tuned in one stage per learning rate of *etas*, *n_iter* iterations each, keeping the iterate of greatest `fc_rmse`."""
    exp = SimulationExperiment.from_file(str(_EXP))
    fe = exp.algorithms["fic_eib"]
    fe.stages = [
        AlgorithmStage(
            n_iterations=n_iter, arguments=[Parameter(name="eta", value=eta), Parameter(name="window_size", value=4)]
        )
        for eta in etas
    ]
    fe.n_iterations, exp.algorithms["fic"].n_iterations = n_iter, 3
    fe.selection = StateSelection(criterion="fc_rmse", mode="max")
    fe.wall_time_budget = budget
    return exp


@pytest.mark.backend_tvboptim
def test_a_budget_stop_in_an_earlier_stage_restores_the_selected_iterate():
    """The stored tuned state is the iterate the selection chose, as `selected_iteration` says, even when the budget stops the run before its last stage."""
    exp = _fic_eib_in_stages((0.10, 0.05), budget=_USED_UP)
    exp.algorithms["fic_eib"].evaluate = False
    algo = exp.run("tvboptim", mode="algorithms", quiet=True).algorithms["fic_eib"]
    assert algo.stopped_at == 0 and int(algo.selected_iteration) == 0
    np.testing.assert_allclose(np.asarray(algo.state.dynamics.J_i), np.asarray(algo.history["J_i"])[0], rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(algo.state.coupling.EIBLinearCoupling.wLRE), np.asarray(algo.history["wLRE"])[0], rtol=1e-12
    )


@pytest.mark.backend_tvboptim
def test_a_budget_stop_in_an_earlier_stage_still_evaluates_the_tuned_model():
    exp = _staged(_fic(budget=_USED_UP))
    exp.algorithms["fic"].evaluate = True
    algo = exp.run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    assert algo.stopped_at == 0 and len(algo.stage_conv) == 1
    assert algo.post_tuning is not None and algo.post_tuning.observations


@pytest.mark.backend_tvboptim
def test_the_evaluation_after_a_budget_stop_is_at_the_restored_iterate():
    """A run stopped in its first stage evaluates the selected iterate it restores, the first one, as a one-stage run of one iteration evaluates its tuned model."""
    stopped = (
        _fic_eib_in_stages((0.10, 0.05), budget=_USED_UP).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic_eib"]
    )
    first = _fic_eib_in_stages((0.10,), n_iter=1).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic_eib"]
    assert stopped.stopped_at == 0 and int(stopped.selected_iteration) == 0
    np.testing.assert_allclose(np.asarray(stopped.state.dynamics.J_i), np.asarray(first.state.dynamics.J_i), rtol=1e-10)
    assert stopped.post_tuning.observations.keys() == first.post_tuning.observations.keys()
    for name, want in first.post_tuning.observations.items():
        got = stopped.post_tuning.observations[name]
        np.testing.assert_allclose(
            np.asarray(getattr(got, "data", got)), np.asarray(getattr(want, "data", want)), rtol=1e-8, err_msg=name
        )


def test_a_budget_on_an_algorithm_inside_an_exploration_is_refused_at_load():
    exp = SimulationExperiment.from_file(str(_EXP))
    exp.algorithms["fic"].wall_time_budget = 60.0
    exp.explorations = {
        "grid": Exploration(
            name="grid",
            space={"ReducedWongWangEIB.a_e": {"parameter": "ReducedWongWangEIB.a_e", "explored_values": [300.0, 310.0]}},
            algorithms=["fic"],
        )
    }
    with pytest.raises(ValueError, match=r"algorithm 'fic'.*wall_time_budget.*exploration 'grid'"):
        exp = exp.elaborate()

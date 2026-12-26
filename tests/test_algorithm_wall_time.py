"""An online tuning algorithm records the wall-clock time of its recorded iterations in its history, and one that declares a wall-time budget stops once the budget is used up.

The time is the seconds since the algorithm's first stage began, less the compilation and run of the diagnostic simulation each stage runs of its starting point, read inside the tuning loop at every recorded iteration once the iteration's simulation, every update target and every recorded value have been computed, and kept as the history track `wall_time`; a loop its caller batches (`raw`) keeps no such track, and the track is left out of the convergence summary. A budget stops the loop after the first recorded iteration that ends past it: no later iteration updates the parameters, no later stage runs, the stopping iteration is recorded as `stopped_at`, the history ends with it, and the tuned model is evaluated as after the last stage. Absent a budget the rendered loop carries no stopping machinery. A budget on an algorithm its caller traces, a nested include, an exploration's cells or a cohort on device, is refused when the experiment is loaded or configured.
"""

import re
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment, database_path
from tvbo.generate.backends.tvboptim.callbacks import WallClock
from tvbo.run.results.types import AlgorithmResult
from tvbo.specify.datamodel import (
    AlgorithmStage,
    Argument,
    Equation,
    Exploration,
    Function,
    FunctionCall,
    Parameter,
    StateSelection,
)
from tvbo.specify.pytree import Bunch

_EXP = database_path / "experiments" / "EI_Tuning_FIC_EIB_Optimization.yaml"
_STOP_TOKENS = ("_halted", "stopped_at", "evaluate_on_stop", "_budgeted_step")
_USED_UP = 1e-9  # seconds: used up by the first recorded iteration


def _fic(n_iter=6, budget=None, save_every=None):
    """FIC alone, on a short trajectory without a settle and without its post-tuning evaluation, recording at *save_every*."""
    exp = SimulationExperiment.from_file(str(_EXP))
    exp.integration.duration = 1440.0
    exp.integration.transient_time = 0.0
    fic = exp.algorithms["fic"]
    fic.n_iterations = n_iter
    fic.evaluate = False
    fic.wall_time_budget = budget
    fic.save_every = save_every
    exp.algorithms = {"fic": fic}
    exp.optimizations = None
    exp.explorations = None
    return exp


def test_absent_a_budget_the_loop_renders_no_stopping_machinery():
    code = _fic().render_code("tvboptim")
    for token in _STOP_TOKENS:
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


def _run_function(code, algorithm):
    """The generated `run_<algorithm>` of *code*, up to the next top-level definition."""
    start = code.index(f"def run_{algorithm}(")
    return code[start : code.index("\ndef ", start + 1)]


def test_the_clock_reads_after_the_simulation_and_every_update_target_and_recorded_value():
    """FIC-EIB updates `wLRE` and `wFFI` and, through its included FIC, `J_i`: the read of the clock takes the sum of the iteration's simulation output, of each of them and of every recorded value, so it follows all of them."""
    code = SimulationExperiment.from_file(str(_EXP)).render_code("tvboptim")
    core = code[code.index("def _fic_eib_tuning_core_impl(") :]
    listed = core[core.index("_computed = [") + len("_computed = [") : core.index("]", core.index("_computed = ["))]
    assert [x.strip() for x in listed.split(",") if x.strip()] == [
        "result.data",
        "state.dynamics.J_i",
        "state.coupling.EIBLinearCoupling.wLRE",
        "state.coupling.EIBLinearCoupling.wFFI",
        "*_recorded",
    ]
    read = core[core.index("io_callback(") : core.index("ordered=True", core.index("io_callback("))]
    assert "sum(jnp.sum(_x) for _x in jax.tree_util.tree_leaves(_computed))" in read


def test_a_paused_clock_leaves_the_paused_seconds_out(monkeypatch):
    readings = iter([10.0, 12.0, 15.0, 16.5])
    monkeypatch.setattr("tvbo.generate.backends.tvboptim.callbacks.time", SimpleNamespace(perf_counter=lambda: next(readings)))
    clock = WallClock()
    with clock.paused():
        pass
    assert clock.elapsed() == 3.5


def test_the_clock_is_paused_around_the_diagnostic_simulation_of_each_stage_once_it_is_traced():
    """The paused call compiles and runs the simulation the line before it traced, the tracing counted as the algorithm's work."""
    lines = [line.strip() for line in _run_function(_fic().render_code("tvboptim"), "fic").splitlines()]
    paused = next(i for i, line in enumerate(lines) if line.startswith("with _fic_clock.paused():"))
    assert lines[paused - 1] == "model_fn.trace(state)"
    assert lines[paused + 1] == "pre_tuning = jax.block_until_ready(model_fn(state))"


def test_a_loop_its_caller_batches_keeps_no_wall_time_track():
    run = _run_function(_fic().render_code("tvboptim"), "fic")
    assert run.count('result_history["wall_time"]') == 1
    assert re.search(r"if not raw:\n\s+result_history\[\"wall_time\"\] = ", run)


def test_the_convergence_summary_leaves_out_the_tracks_the_history_keeps_for_itself():
    history = Bunch(J_i=np.array([1.0, 2.0, 4.0]), wall_time=np.array([0.5, 1.0, 1.5]), stage=np.array([0, 0, 1]))
    assert set(AlgorithmResult(name="fic", history=history, n_iterations=3).convergence) == {"J_i_final", "J_i_delta"}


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
    from tvbo.specify.elaboration.optimization import refuse_budget_under_a_trace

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
def test_an_algorithm_without_a_budget_stores_the_wall_time_of_each_record(tmp_path):
    xr = pytest.importorskip("xarray")
    result = _fic(save_every=2).run("tvboptim", mode="algorithms", quiet=True)
    algo = result.algorithms["fic"]
    wall = np.asarray(algo.history["wall_time"])
    assert list(algo.iterations) == [0, 1, 3, 5] and wall.shape == (4,)
    assert np.all(wall > 0) and np.all(np.diff(wall) > 0)
    written = result.save(str(tmp_path), compress=False, record_only=False)
    with xr.open_dataset(next(p for p in written if p.endswith(".h5")), engine="h5netcdf") as ds:
        track = ds["algorithm__fic__history__wall_time"]
        assert list(track["iteration"].values) == [0, 1, 3, 5]
        np.testing.assert_array_equal(track.values, wall)


@pytest.mark.backend_tvboptim
def test_a_recorded_value_without_elements_is_recorded_beside_the_wall_time():
    """The progress log prints function values as numbers, so the run logs no iteration."""
    exp = _fic()
    exp.functions["nothing"] = Function(name="nothing", equation=Equation(rhs="x[:0]"), arguments={"x": Argument(name="x")})
    exp.algorithms["fic"].functions = [
        FunctionCall(function="nothing", arguments={"x": Argument(name="x", value="state.dynamics.J_i")})
    ]
    algo = exp.run("tvboptim", mode="algorithms", quiet=True, print_every=100).algorithms["fic"]
    assert np.asarray(algo.history["nothing"]).shape == (6, 0)
    wall = np.asarray(algo.history["wall_time"])
    assert wall.shape == (6,) and np.all(np.diff(wall) > 0)


@pytest.mark.backend_tvboptim
def test_a_used_up_budget_stops_the_loop_after_its_first_iteration():
    unlimited = _fic().run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    stopped = _fic(budget=_USED_UP).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    assert unlimited.get("stopped_at") is None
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
def test_no_stage_reports_the_convergence_of_its_wall_time():
    algo = _staged(_fic()).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    assert len(algo.stage_conv) == 2
    for summary in (algo.convergence, *algo.stage_conv):
        assert "J_i_final" in summary and not any(key.startswith("wall_time") for key in summary)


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

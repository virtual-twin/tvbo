"""`Algorithm.history` chooses which stages of a schedule a tuning algorithm's history holds.

Absent or `last_stage`, the history holds the records of the last stage the run reached, and the generated script is the one rendered without the slot. `all_stages` keeps the records of every stage the run reached, joined along `iteration` in stage order, beside a `stage` track that names each record's stage, counted from zero as the `stage` axis of a per-stage selection is. The iteration numbers count on across the stages, each stage's after the iterations of the stages before it, so every record has a label of its own. The slot is refused at load on an algorithm without stages and wherever no history is kept.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tvbo import SimulationExperiment, database_path
from tvbo.run.results.experiment import ExperimentResult
from tvbo.run.results.tuning import AlgorithmResult
from tvbo.specify.datamodel import AlgorithmStage, Exploration, FunctionCall, Parameter, StateSelection
from tvbo.specify.pytree import Bunch

_EI = database_path / "experiments" / "EI_Tuning_FIC_EIB_Optimization.yaml"
_SOURCE = SimpleNamespace(network=SimpleNamespace(node_labels=["n0"]), dynamics=None, coupling=None, observations={})


def _fic(history=None, save_every=None, stages=(0.10, 0.05), budget=None):
    """FIC alone on a short trajectory without a settle or a post-tuning evaluation, in one stage of twelve iterations per learning rate in *stages*, declaring *history*."""
    exp = SimulationExperiment.from_file(str(_EI))
    exp.integration.duration = 1440.0
    exp.integration.transient_time = 0.0
    fic = exp.algorithms["fic"]
    fic.evaluate = False
    fic.save_every = save_every
    fic.wall_time_budget = budget
    fic.history = history
    fic.stages = [AlgorithmStage(n_iterations=12, arguments=[Parameter(name="eta", value=eta)]) for eta in stages]
    exp.algorithms = {"fic": fic}
    exp.optimizations = None
    exp.explorations = None
    return exp


def _fic_eib(history=None):
    """FIC + FIC_EIB, the EIB loop in two stages of three iterations, keeping the iteration with the largest in-loop FC error."""
    exp = SimulationExperiment.from_file(str(_EI))
    fe, fic = exp.algorithms["fic_eib"], exp.algorithms["fic"]
    fe.stages = [
        AlgorithmStage(n_iterations=3, arguments=[Parameter(name="eta", value=eta), Parameter(name="window_size", value=w)])
        for eta, w in ((0.10, 4), (0.05, 8))
    ]
    fe.n_iterations, fic.n_iterations = 3, 3
    fe.selection = StateSelection(criterion="fc_rmse", mode="max")
    fe.history = history
    return exp


def _container(result, tmp_path):
    xr = pytest.importorskip("xarray")
    written = result.save(str(tmp_path), compress=False, record_only=False)
    return xr.open_dataset([p for p in written if p.endswith(".h5")][0], engine="h5netcdf")


def _stage(values, iterations, n_iterations=12):
    """One stage's record as the staged driver keeps it: its history, the iteration numbers of its records and its number of iterations."""
    return Bunch(history=Bunch(x=np.asarray(values)), iterations=np.asarray(iterations), n_iterations=n_iterations)


def test_last_stage_renders_exactly_like_an_absent_slot():
    absent = _fic().render("tvboptim")
    assert _fic(history="last_stage").render("tvboptim") == absent
    assert "join_stages" not in absent and "_stage_records" not in absent


def test_all_stages_joins_the_records_of_every_stage_after_the_loop():
    code = _fic(history="all_stages").render("tvboptim")
    loop = code[code.index("for _si, _sd in enumerate(_stage_defs):") :]
    body, after = loop[: loop.index("algo_result._extras[")], loop[loop.index("algo_result._extras[") :]
    assert "_stage_records.append(" in body
    assert (
        "algo_result.join_stages(_stage_records)" in after[: after.index("algorithms_results[algorithm_name] = algo_result")]
    )


def test_join_stages_joins_the_records_in_stage_order_beside_a_stage_track():
    first, last = _stage([1.0, 2.0, 3.0], [0, 4, 9]), _stage([4.0, 5.0], [0, 4])
    result = AlgorithmResult(name="fic", history=last.history, n_iterations=12, iterations=last.iterations)
    result.join_stages([first, last])
    np.testing.assert_array_equal(result.history.x, [1.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_array_equal(result.history.stage, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(result.iterations, [0, 4, 9, 12, 16])
    assert result.n_iterations == 24
    assert result.convergence.x_final == 5.0 and result.convergence.x_delta == 4.0


def test_join_stages_leaves_records_without_iteration_numbers_numbered_by_position():
    first, last = _stage([1.0], [0]), _stage([2.0], [0])
    first.iterations = last.iterations = None
    result = AlgorithmResult(name="fic", history=last.history, n_iterations=12)
    result.join_stages([first, last])
    assert result.get("iterations") is None
    np.testing.assert_array_equal(result.history.stage, [0, 1])


@pytest.mark.parametrize("track", ["stage", "wall_time"])
def test_a_tracked_quantity_named_as_a_track_of_the_history_is_refused_at_load(track):
    exp = _fic()
    exp.algorithms["fic"].functions = [FunctionCall(function=track)]
    with pytest.raises(ValueError, match=rf"algorithm 'fic' tracks a quantity named '{track}'"):
        exp.elaborate()


def test_the_joined_history_is_stored_beside_a_per_stage_selection(tmp_path):
    first, last = _stage([1.0, 2.0, 3.0], [0, 4, 9]), _stage([4.0, 5.0], [0, 4])
    algo = AlgorithmResult(
        name="fic",
        history=last.history,
        n_iterations=12,
        iterations=last.iterations,
        selected_iteration=np.array([4, 16]),
        selected_value=np.array([0.5, 0.4]),
    )
    algo.join_stages([first, last])
    with _container(ExperimentResult(algorithms={"fic": algo}, source=_SOURCE), tmp_path) as ds:
        stage = ds["algorithm__fic__history__stage"]
        assert stage.dims == ds["algorithm__fic__history__x"].dims == ("iteration",)
        assert list(stage.values) == [0, 0, 0, 1, 1]
        assert list(stage["iteration"].values) == [0, 4, 9, 12, 16]
        assert ds["algorithm__fic__selected_iteration"].dims == ("stage",)


def test_the_report_prints_a_declared_stage_history():
    assert "| History | all stages |" in _fic(history="all_stages").render("markdown")
    assert "| History |" not in _fic().render("markdown")


def test_a_stage_history_on_an_algorithm_without_stages_is_refused_at_load():
    exp = _fic(history="all_stages", stages=())
    with pytest.raises(ValueError, match=r"algorithm 'fic' declares history 'all_stages' and runs no stages"):
        exp = exp.elaborate()


def test_a_stage_history_on_an_algorithm_run_as_a_nested_include_is_refused_at_load():
    exp = SimulationExperiment.from_file(str(_EI))
    exp.algorithms["fic"].stages = [AlgorithmStage(n_iterations=3), AlgorithmStage(n_iterations=3)]
    exp.algorithms["fic"].history = "last_stage"
    exp.algorithms["fic_eib"].includes[0].mode = "nested"
    with pytest.raises(ValueError, match=r"algorithm 'fic' declares history.*nested.*'fic_eib'.*none of its history"):
        exp = exp.elaborate()


def test_a_stage_history_on_an_algorithm_inside_an_exploration_is_refused_at_load():
    exp = _fic(history="all_stages")
    exp.explorations = {
        "grid": Exploration(
            name="grid",
            space={"ReducedWongWangEIB.a_e": {"parameter": "ReducedWongWangEIB.a_e", "explored_values": [300.0, 310.0]}},
            algorithms=["fic"],
        )
    }
    with pytest.raises(ValueError, match=r"algorithm 'fic' declares history.*exploration 'grid'.*none of its history"):
        exp = exp.elaborate()


def test_a_stage_history_on_an_algorithm_tuning_a_cohort_on_device_is_refused():
    from tvbo.specify.elaboration.optimization import refuse_unkept_history

    algorithms = {"fic": SimpleNamespace(history="all_stages", stages=[1, 2], includes=[])}
    refuse_unkept_history(algorithms, {}, cohort_on_device=False)
    with pytest.raises(ValueError, match=r"algorithm 'fic' declares history.*cohort on device.*none of its history"):
        refuse_unkept_history(algorithms, {}, cohort_on_device=True)


@pytest.mark.backend_tvboptim
def test_all_stages_keeps_every_stage_at_the_declared_interval(tmp_path):
    pytest.importorskip("tvboptim")
    result = _fic(history="all_stages", save_every=5).run("tvboptim", mode="algorithms", quiet=True)
    joined = result.algorithms["fic"]
    last = _fic(save_every=5).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    first = _fic(save_every=5, stages=(0.10,)).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    assert list(joined.iterations) == [0, 4, 9, 12, 16, 21]
    assert list(joined.history.stage) == [0, 0, 0, 1, 1, 1]
    assert joined.n_iterations == 24 and last.n_iterations == 12
    for track in ("J_i", "mean_S_e"):
        np.testing.assert_array_equal(np.asarray(joined.history[track])[:3], np.asarray(first.history[track]), err_msg=track)
        np.testing.assert_array_equal(np.asarray(joined.history[track])[3:], np.asarray(last.history[track]), err_msg=track)
    assert joined.convergence.J_i_delta == pytest.approx(
        np.asarray(joined.history.J_i)[-1] - np.asarray(joined.history.J_i)[0]
    )
    np.testing.assert_array_equal(np.asarray(joined.state.dynamics.J_i), np.asarray(last.state.dynamics.J_i))
    with _container(result, tmp_path) as ds:
        assert ds["algorithm__fic__history__J_i"].dims[0] == "iteration"
        assert list(ds["algorithm__fic__history__stage"].values) == [0, 0, 0, 1, 1, 1]
        assert list(ds["algorithm__fic__history__stage"]["iteration"].values) == [0, 4, 9, 12, 16, 21]


@pytest.mark.backend_tvboptim
def test_a_budget_stop_ends_the_joined_history_in_the_stage_it_stopped():
    pytest.importorskip("tvboptim")
    algo = (
        _fic(history="all_stages", save_every=1, budget=1e-9).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    )
    assert algo.stopped_at == 0 and list(algo.iterations) == [0] and list(algo.history.stage) == [0]
    assert np.asarray(algo.history["J_i"]).shape[0] == np.asarray(algo.history["wall_time"]).shape[0] == 1


@pytest.mark.backend_tvboptim
def test_the_selected_iteration_names_a_record_of_the_joined_history():
    """Every iteration of a stage of three is recorded, so the record at the position `selected_iteration` counts across stages holds the tuned values."""
    pytest.importorskip("tvboptim")
    algo = _fic_eib(history="all_stages").run("tvboptim", mode="algorithms", quiet=True).algorithms["fic_eib"]
    assert list(algo.history.stage) == [0, 0, 0, 1, 1, 1]
    k = int(algo.selected_iteration)
    assert np.asarray(algo.history.fc_rmse)[k] == pytest.approx(float(algo.selected_value))
    np.testing.assert_array_equal(np.asarray(algo.state.dynamics.J_i), np.asarray(algo.history.J_i)[k])

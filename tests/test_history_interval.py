"""`save_every` declares how many iterations lie between the records of a history, on an optimization stage and on an algorithm.

A fit stores the steps whose number is a multiple of it, a multi-start fit among them, and an algorithm its first iteration and every `save_every`-th one. The stored `step` and `iteration` coordinates hold the numbers of the recorded steps and iterations. Absent, the interval follows the number of iterations and the rendered script names none. A declaration on a run that keeps no history is refused when the experiment is loaded or configured.
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tvboptim")

import jax.numpy as jnp
import optax
from tvboptim.optim.callbacks import MultiCallback, SavingLossCallback, SavingParametersCallback
from tvboptim.optim.optax import OptaxOptimizer
from tvboptim.types.parameter import Parameter as FitParameter

from tvbo import SimulationExperiment, database_path
from tvbo.generate.backends.tvboptim.callbacks import WallTimeCallback
from tvbo.run.results.experiment import ExperimentResult
from tvbo.run.results.optimization import OptimizationResult
from tvbo.specify.datamodel import AlgorithmStage, Exploration, OptimizationStarts, Parameter

_RWW = database_path / "experiments" / "RWW_BOLD_FC_Optimization.yaml"
_EI = database_path / "experiments" / "EI_Tuning_FIC_EIB_Optimization.yaml"
_SOURCE = SimpleNamespace(network=SimpleNamespace(node_labels=["n0"]), dynamics=None, coupling=None)


def _rww(save_every=None, max_iterations=12, stages=1, starts=None):
    """The curated RWW fit cut to its first *stages* stages of *max_iterations* steps on a minute of BOLD without a settle, each stage declaring *save_every*."""
    exp = SimulationExperiment.from_file(str(_RWW))
    exp.integration.duration = 60000.0
    exp.integration.transient_time = 0.0
    exp.explorations = None
    opt = exp.optimizations["fc_fitting"]
    kept = opt.stages[:stages]
    for stage in kept:
        stage.max_iterations = max_iterations
        stage.save_every = save_every
    opt.stages = kept
    opt.starts = OptimizationStarts(**starts) if starts is not None else None
    return exp


def _fic(save_every=None, n_iter=12, budget=None):
    """FIC alone, on a short trajectory without a settle and without its post-tuning evaluation, declaring *save_every*."""
    exp = SimulationExperiment.from_file(str(_EI))
    exp.integration.duration = 1440.0
    exp.integration.transient_time = 0.0
    fic = exp.algorithms["fic"]
    fic.n_iterations = n_iter
    fic.evaluate = False
    fic.save_every = save_every
    fic.wall_time_budget = budget
    exp.algorithms = {"fic": fic}
    exp.optimizations = None
    exp.explorations = None
    return exp


def _container(result, tmp_path):
    xr = pytest.importorskip("xarray")
    written = result.save(str(tmp_path), compress=False, record_only=False)
    return xr.open_dataset([p for p in written if p.endswith(".h5")][0], engine="h5netcdf")


def test_a_declared_interval_reaches_a_single_stage_fit():
    code = _rww(save_every=3).render("tvboptim")
    call = code[code.index("fitted_params, fitting_data = run_optimization(") :]
    assert "save_every=3," in call[: call.index(")\n")]


def test_a_declared_interval_reaches_every_stage_of_a_staged_fit():
    exp = _rww(stages=2)
    first, second = exp.optimizations["fc_fitting"].stages
    first.save_every, second.save_every = 3, None
    code = exp.render("tvboptim")
    stage_fn = {name: code[code.index(f"def run_stage_{name}(") :].split("\ndef ")[0] for name in (first.name, second.name)}
    assert "save_every=3," in stage_fn[first.name]
    assert "save_every" not in stage_fn[second.name]


def test_a_declared_interval_reaches_a_multi_start_fit():
    declared = _rww(save_every=3, starts={"repetitions": 2}).render("tvboptim")
    absent = _rww(starts={"repetitions": 2}).render("tvboptim")
    assert "save_every=3," in declared and "save_every=_smart_interval(_max_steps)," not in declared
    assert "save_every=_smart_interval(_max_steps)," in absent


def test_a_declared_interval_is_the_default_of_the_algorithms_run_time_keyword():
    declared = _fic(save_every=5).render("tvboptim")
    absent = _fic().render("tvboptim")
    assert 'kwargs.get("save_every", 5)' in declared and "iterations=_iterations" in declared
    assert 'kwargs.get("save_every", None)' in absent and "iterations=_iterations" not in absent


def _staged(exp):
    """*exp* with FIC tuned in two stages of twelve iterations each."""
    exp.algorithms["fic"].stages = [
        AlgorithmStage(n_iterations=12, arguments=[Parameter(name="eta", value=eta)]) for eta in (0.10, 0.05)
    ]
    return exp


def test_a_declared_interval_reaches_every_stage_of_a_staged_algorithm():
    code = _staged(_fic(save_every=5)).render("tvboptim")
    staged = code[code.index("for _si, _sd in enumerate(_stage_defs):") :]
    assert 'kwargs.get("save_every", 5)' in staged[: staged.index("_stage_state = algo_result.state")]
    absent = _staged(_fic()).render("tvboptim")
    staged = absent[absent.index("for _si, _sd in enumerate(_stage_defs):") :]
    assert "save_every" not in staged[: staged.index("_stage_state = algo_result.state")]


def test_the_report_prints_a_declared_interval():
    assert "| History interval | 3 steps |" in _rww(save_every=3).render("markdown")
    assert "| History interval | 5 iterations |" in _fic(save_every=5).render("markdown")
    assert "History interval" not in _rww().render("markdown") + _fic().render("markdown")


def test_an_interval_below_one_is_refused():
    for declare in (_rww, _fic):
        with pytest.raises(ValueError, match=r"save_every\s+Input should be greater than or equal to 1"):
            declare(save_every=0)


def test_an_interval_on_an_optimization_that_fits_in_stages_is_refused_at_load():
    exp = _rww(stages=2)
    exp.optimizations["fc_fitting"].save_every = 3
    with pytest.raises(ValueError, match=r"optimization 'fc_fitting' declares save_every on itself and fits in stages"):
        exp = exp.elaborate()


def test_an_interval_on_a_fit_refining_an_exploration_front_is_refused_at_load():
    exp = SimulationExperiment.from_file(str(database_path / "experiments" / "Hopf_Pareto_ParallelOpt.yaml"))
    exp.optimizations["refine"].save_every = 3
    with pytest.raises(ValueError, match=r"optimization 'refine' refines the front of exploration 'ga_presearch'.*save_every"):
        exp = exp.elaborate()


def test_an_interval_on_an_algorithm_run_as_a_nested_include_is_refused_at_load():
    exp = SimulationExperiment.from_file(str(_EI))
    exp.algorithms["fic"].save_every = 3
    exp.algorithms["fic_eib"].includes[0].mode = "nested"
    with pytest.raises(ValueError, match=r"algorithm 'fic' declares save_every.*nested.*'fic_eib'.*none of its history"):
        exp = exp.elaborate()


def test_an_interval_on_an_algorithm_inside_an_exploration_is_refused_at_load():
    exp = SimulationExperiment.from_file(str(_EI))
    exp.algorithms["fic"].save_every = 3
    exp.explorations = {
        "grid": Exploration(
            name="grid",
            space={"ReducedWongWangEIB.a_e": {"parameter": "ReducedWongWangEIB.a_e", "explored_values": [300.0, 310.0]}},
            algorithms=["fic"],
        )
    }
    with pytest.raises(ValueError, match=r"algorithm 'fic' declares save_every.*exploration 'grid'.*none of its history"):
        exp = exp.elaborate()


def test_an_interval_on_an_algorithm_tuning_a_cohort_on_device_is_refused():
    from tvbo.specify.elaboration.optimization import refuse_unkept_history

    algorithms = {"fic": SimpleNamespace(save_every=3, includes=[])}
    refuse_unkept_history(algorithms, {}, cohort_on_device=False)
    with pytest.raises(ValueError, match=r"algorithm 'fic' declares save_every.*cohort on device.*none of its history"):
        refuse_unkept_history(algorithms, {}, cohort_on_device=True)


def _loss(state):
    return jnp.sum((state["x"] - 3.0) ** 2)


def _fit(max_steps, save_every, budget=None, stop_at=None):
    """A fit saved every *save_every* steps as the generated script saves it, its budget used up at step *stop_at* when one is given."""
    savers = (SavingLossCallback(every=save_every), SavingParametersCallback(every=save_every))
    clock = WallTimeCallback(save_every, budget=budget, savers=savers)

    def _use_up(i, diff_state, static_state, *rest):
        clock.budget = 0.0 if i == stop_at else budget
        return False, diff_state, static_state

    callback = MultiCallback([*savers, *([_use_up] if stop_at is not None else []), clock])
    _, history = OptaxOptimizer(_loss, optax.sgd(0.1), callback=callback).run(
        {"x": FitParameter(jnp.asarray(0.0))}, max_steps=max_steps
    )
    return OptimizationResult(name="fit", history=history)


@pytest.mark.parametrize(
    "fit, steps",
    [(lambda: _fit(7, 3), [0, 3, 6]), (lambda: _fit(50, 10, budget=3600.0, stop_at=4), [0, 4])],
    ids=["saved steps", "stopped between saved steps"],
)
def test_the_step_coordinate_of_a_fit_holds_the_saved_step_numbers(fit, steps, tmp_path):
    opt = fit()
    assert list(opt.steps) == steps
    with _container(ExperimentResult(optimizations={"fit": opt}, source=_SOURCE), tmp_path) as ds:
        assert list(ds["step"].values) == steps
        for field in ("loss_trajectory", "wall_time", "history__x"):
            assert ds[f"optimization__fit__{field}"].dims[0] == "step", field


def test_the_step_coordinate_of_a_multi_start_fit_holds_the_saved_step_numbers(tmp_path):
    from tvbo.generate.backends.tvboptim.fitting import fit_lanes, lane_state, starts_result
    from tvbo.specify.pytree import Bunch

    def loss(state):
        return jnp.sum((state.dynamics.x - 3.0) ** 2)

    state = Bunch(dynamics=Bunch(x=FitParameter(jnp.asarray(0.0))))
    starts = {"dynamics.x": np.asarray([0.0, 1.0])}
    fitted, record = fit_lanes(
        loss, lane_state(state, ["dynamics.x"], starts, 1), optax.sgd(0.1), max_steps=12, save_every=5, n_parallel=2
    )
    result = starts_result(fitted, record, ["dynamics.x"], starts, 1)
    assert list(result.step) == [0, 5, 10]
    opt = OptimizationResult(name="fit", history=Bunch(wall_time=np.asarray(record["wall_time"])), starts=result)
    with _container(ExperimentResult(optimizations={"fit": opt}, source=_SOURCE), tmp_path) as ds:
        assert ds["optimization__fit__loss_trajectory"].dims == ("start", "repetition", "step")
        assert ds["optimization__fit__wall_time"].dims == ("step",)
        assert list(ds["step"].values) == [0, 5, 10]


@pytest.mark.backend_tvboptim
def test_a_fit_stores_the_steps_its_interval_declares(tmp_path):
    absent = _rww().run("tvboptim", mode="optimization", quiet=True).optimizations["fc_fitting"]
    result = _rww(save_every=5).run("tvboptim", mode="optimization", quiet=True)
    declared = result.optimizations["fc_fitting"]
    assert list(absent.steps) == list(range(12))
    assert list(declared.steps) == [0, 5, 10]
    assert declared.loss_trajectory.shape == declared.wall_time.shape == (3,)
    np.testing.assert_allclose(declared.loss_trajectory, absent.loss_trajectory[[0, 5, 10]], rtol=1e-6)
    with _container(result, tmp_path) as ds:
        assert list(ds["optimization__fc_fitting__loss_trajectory"]["step"].values) == [0, 5, 10]


@pytest.mark.backend_tvboptim
def test_an_algorithm_stores_the_iterations_its_interval_declares(tmp_path):
    absent = _fic(n_iter=120).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    every = _fic(save_every=1, n_iter=120).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    result = _fic(save_every=5).run("tvboptim", mode="algorithms", quiet=True)
    declared = result.algorithms["fic"]
    assert np.asarray(absent.history["J_i"]).shape[0] == 13 and absent.get("iterations") is None
    assert list(every.iterations) == list(range(120))
    np.testing.assert_allclose(
        np.asarray(every.history["J_i"])[[0, *range(9, 120, 10)]], np.asarray(absent.history["J_i"]), rtol=1e-10
    )
    assert list(declared.iterations) == [0, 4, 9]
    np.testing.assert_allclose(np.asarray(every.history["J_i"])[[0, 4, 9]], np.asarray(declared.history["J_i"]), rtol=1e-10)
    with _container(result, tmp_path) as ds:
        track = ds["algorithm__fic__history__J_i"]
        assert track.dims[0] == "iteration" and list(track["iteration"].values) == [0, 4, 9]


@pytest.mark.backend_tvboptim
def test_a_staged_algorithm_stores_its_last_stage_at_the_declared_interval():
    algo = _staged(_fic(save_every=5)).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    assert list(algo.iterations) == [0, 4, 9]
    assert np.asarray(algo.history["J_i"]).shape[0] == 3


@pytest.mark.backend_tvboptim
def test_a_budget_stop_ends_the_declared_history_with_the_stopping_iteration():
    algo = _fic(save_every=1, budget=1e-9).run("tvboptim", mode="algorithms", quiet=True).algorithms["fic"]
    assert algo.stopped_at == 0 and list(algo.iterations) == [0]
    assert np.asarray(algo.history["J_i"]).shape[0] == 1

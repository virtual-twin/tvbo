"""A gradient fit records the wall-clock time of its saved steps, and stops once a declared wall-time budget is used up.

The time is the seconds since the fit started, read after the step has completed, at the steps where the loss and the parameters are saved. A budget stops the fit after the first step that ends past it, records that step as `stopped_at`, and saves it, so the history ends with the step the fit stopped at instead of being padded.
"""

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tvboptim")

import jax.numpy as jnp
import optax
from tvboptim.optim.callbacks import MultiCallback, SavingLossCallback, SavingParametersCallback
from tvboptim.optim.optax import OptaxOptimizer
from tvboptim.types.parameter import Parameter

from tvbo.generate.backends.tvboptim.callbacks import WallTimeCallback
from tvbo.run.results.experiment import ExperimentResult
from tvbo.run.results.optimization import OptimizationResult


def _loss(state):
    return jnp.sum((state["x"] - 3.0) ** 2)


def _fit(max_steps, save_every, budget=None):
    savers = (SavingLossCallback(every=save_every), SavingParametersCallback(every=save_every))
    callback = MultiCallback([*savers, WallTimeCallback(save_every, budget=budget, savers=savers)])
    return OptaxOptimizer(_loss, optax.sgd(0.1), callback=callback).run(
        {"x": Parameter(jnp.asarray(0.0))}, max_steps=max_steps
    )


def test_the_saved_steps_carry_their_wall_time():
    _, history = _fit(7, 3)
    assert list(history["wall_time"]["step"]) == list(history["loss"]["step"]) == [0, 3, 6]
    times = np.asarray(history["wall_time"]["save"], dtype=float)
    assert np.all(np.diff(times) >= 0) and times[0] >= 0
    assert "stopped_at" not in history


def test_a_used_up_budget_stops_the_fit_at_the_first_step_and_saves_it():
    _, history = _fit(50, 10, budget=0.0)
    assert history["stopped_at"] == 0
    assert list(history["loss"]["step"]) == list(history["wall_time"]["step"]) == [0]


def test_a_stop_between_saved_steps_saves_the_stopping_step():
    savers = (SavingLossCallback(every=10), SavingParametersCallback(every=10))
    clock = WallTimeCallback(10, budget=3600.0, savers=savers)

    def _stop_at_four(i, diff_state, static_state, *rest):
        """Use the budget up at step 4, between the saved steps 0 and 10."""
        clock.budget = 0.0 if i == 4 else 3600.0
        return False, diff_state, static_state

    callback = MultiCallback([*savers, _stop_at_four, clock])
    _, history = OptaxOptimizer(_loss, optax.sgd(0.1), callback=callback).run({"x": Parameter(jnp.asarray(0.0))}, max_steps=50)
    assert history["stopped_at"] == 4
    assert list(history["loss"]["step"]) == list(history["parameters"]["step"]) == list(history["wall_time"]["step"]) == [0, 4]


def test_the_result_reads_the_wall_time_and_the_stop():
    _, history = _fit(50, 10, budget=0.0)
    opt = OptimizationResult(name="fit", history=history)
    assert opt.stopped_at == 0
    assert opt.wall_time.shape == opt.loss_trajectory.shape == (1,)


def test_the_wall_time_and_the_stop_reach_the_container(tmp_path):
    xr = pytest.importorskip("xarray")
    _, history = _fit(50, 10, budget=0.0)
    source = SimpleNamespace(network=SimpleNamespace(node_labels=["n0"]), dynamics=None, coupling=None)
    written = ExperimentResult(optimizations={"fit": OptimizationResult(name="fit", history=history)}, source=source).save(
        str(tmp_path), compress=False, record_only=False
    )
    with xr.open_dataset([p for p in written if p.endswith(".h5")][0], engine="h5netcdf") as ds:
        assert ds["optimization__fit__wall_time"].dims == ds["optimization__fit__loss_trajectory"].dims == ("step",)
        assert int(ds["optimization__fit__stopped_at"]) == 0


def test_a_fit_that_ran_out_its_steps_writes_no_stop(tmp_path):
    xr = pytest.importorskip("xarray")
    _, history = _fit(7, 3)
    source = SimpleNamespace(network=SimpleNamespace(node_labels=["n0"]), dynamics=None, coupling=None)
    written = ExperimentResult(optimizations={"fit": OptimizationResult(name="fit", history=history)}, source=source).save(
        str(tmp_path), compress=False, record_only=False
    )
    with xr.open_dataset([p for p in written if p.endswith(".h5")][0], engine="h5netcdf") as ds:
        assert ds["optimization__fit__wall_time"].shape == (3,)
        assert "optimization__fit__stopped_at" not in ds


def test_the_generated_fit_records_wall_time_and_passes_a_declared_budget():
    from tvbo.specify.datamodel import SimulationExperiment

    exp = SimulationExperiment.from_file("tvbo/explore/database/experiments/RWW_BOLD_FC_Optimization.yaml")
    stage = exp.optimizations["fc_fitting"].stages[0]
    stage.wall_time_budget = 900.0
    exp.optimizations["fc_fitting"].stages = [stage]
    code = exp.render("tvboptim")
    assert "WallTimeCallback(" in code
    assert "wall_time_budget=900.0" in code


def test_a_callers_own_callback_keeps_the_budget(tmp_path):
    from tvbo.specify.datamodel import SimulationExperiment

    path = tmp_path / "rww_generated.py"
    path.write_text(
        SimulationExperiment.from_file("tvbo/explore/database/experiments/RWW_BOLD_FC_Optimization.yaml").render("tvboptim")
    )
    spec = importlib.util.spec_from_file_location("rww_generated", path)
    generated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generated)
    steps = []

    def own(i, diff_state, static_state, *rest):
        steps.append(i)
        return False, diff_state, static_state

    optimizer = generated.create_optimizer(
        _loss, optimizer="adam", learning_rate=0.1, max_steps=50, callback=own, wall_time_budget=1e-9
    )
    _, history = optimizer.run({"x": Parameter(jnp.asarray(0.0))}, max_steps=50)
    assert history["stopped_at"] == 0 and steps == [0]


def test_a_budget_on_a_fit_refining_an_exploration_front_is_refused_at_load():
    from tvbo.specify.datamodel import SimulationExperiment

    exp = SimulationExperiment.from_file("tvbo/explore/database/experiments/Hopf_Pareto_ParallelOpt.yaml")
    exp.optimizations["refine"].wall_time_budget = 60.0
    with pytest.raises(
        ValueError, match=r"optimization 'refine' refines the front of exploration 'ga_presearch'.*wall_time_budget"
    ):
        exp = exp.elaborate()

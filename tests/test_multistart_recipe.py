"""`Optimization.starts` in a recipe: what is refused at load and at code generation, and the run end to end on the curated RWW fit.

A grid exploration in `depends_on` supplies its best cells as starts and is refused without `starts`; a declaration that cannot be honoured (a fraction without an exploration, a criterion the exploration does not compute, an axis that is no free parameter, a draw without a domain, repetitions without noise) is refused naming what is wrong, never dropped.
"""

import numpy as np
import pytest

from tvbo.classes.experiment import SimulationExperiment
from tvbo.specify.datamodel import DataRef, OptimizationStarts, Range

_EXP = "tvbo/explore/database/experiments/RWW_BOLD_FC_Optimization.yaml"


def _rww(starts=None, depends_on=None, max_iterations=2, grid_n=None):
    """The curated RWW fit cut to its global stage, short enough to run, with *starts* and *depends_on* on the optimization."""
    exp = SimulationExperiment.from_file(_EXP)
    opt = exp.optimizations["fc_fitting"]
    stage = opt.stages[0]
    stage.max_iterations = max_iterations
    opt.stages = [stage]
    opt.starts = OptimizationStarts(**starts) if starts is not None else None
    opt.depends_on = depends_on
    if grid_n is not None:
        for axis in exp.explorations["parameter_landscape"].space.values():
            axis.domain.n = grid_n
    return exp


def _with_domains(exp):
    for fp in exp.optimizations["fc_fitting"].stages[0].free_parameters:
        fp.domain = Range(lo=0.05, hi=0.6)
    return exp


@pytest.mark.parametrize(
    "starts, depends_on, message",
    [
        (None, "parameter_landscape", r"depends on grid exploration 'parameter_landscape'.*declare `starts`"),
        ({"n": 3, "fraction": 0.1, "criterion": "rmse"}, "parameter_landscape", r"`n` or `fraction`, not both"),
        ({"fraction": 0.1}, None, r"`fraction`.*only with a grid exploration"),
        ({"n": 3, "criterion": "rmse"}, None, r"`criterion`.*only with a grid exploration"),
        ({"n": 3}, "parameter_landscape", r"needs a `criterion`"),
        ({"criterion": "rmse"}, "parameter_landscape", r"needs `n` or `fraction`"),
        ({"n": 2, "criterion": "fc_corr"}, "parameter_landscape", r"criterion 'fc_corr'.*'rmse'"),
        ({"fraction": 1.5, "criterion": "rmse"}, "parameter_landscape", r"`fraction` 1.5.*between 0 and 1"),
        ({"n": 2}, "parameter_landscpe", r"depends_on 'parameter_landscpe'.*neither an exploration nor an algorithm"),
    ],
)
def test_a_starts_declaration_that_cannot_be_honoured_is_refused_at_load(starts, depends_on, message):
    with pytest.raises(ValueError, match=message):
        _rww(starts, depends_on).elaborate()


def test_starts_on_a_fit_in_stages_are_refused_at_load():
    exp = SimulationExperiment.from_file(_EXP)
    exp.optimizations["fc_fitting"].starts = OptimizationStarts(repetitions=2)
    with pytest.raises(ValueError, match=r"optimization 'fc_fitting'.*starts.*single-stage"):
        exp = exp.elaborate()


def test_starts_beside_a_second_optimization_are_refused_at_load():
    exp = _rww({"repetitions": 2})
    exp.optimizations["second"] = exp.optimizations["fc_fitting"].model_copy(update={"name": "second", "starts": None})
    with pytest.raises(ValueError, match=r"optimization 'fc_fitting' declares starts.*runs 2 optimizations"):
        exp = exp.elaborate()


def test_starts_with_trajectory_observations_are_refused_at_load():
    exp = _rww({"repetitions": 2})
    exp.optimizations["fc_fitting"].trajectory_observations = ["fc"]
    with pytest.raises(ValueError, match=r"trajectory_observations.*starts"):
        exp = exp.elaborate()


def test_a_draw_needs_the_domain_of_every_free_parameter():
    exp = _rww({"n": 2})
    exp.dynamics.parameters["w"].domain = None
    with pytest.raises(ValueError, match=r"free parameter 'w'.*domain"):
        exp.render_code("tvboptim")


def test_an_exploration_axis_that_is_no_free_parameter_is_refused():
    exp = _rww({"n": 2, "criterion": "rmse"}, "parameter_landscape")
    exp.optimizations["fc_fitting"].stages[0].free_parameters = exp.optimizations["fc_fitting"].stages[0].free_parameters[:1]
    with pytest.raises(ValueError, match=r"axis 'FastLinearCoupling.G'.*does not sweep a whole free parameter"):
        exp.render_code("tvboptim")


def test_repetitions_without_noise_are_refused():
    exp = _rww({"repetitions": 3})
    exp.dynamics.state_variables["S"].noise = None
    with pytest.raises(ValueError, match=r"repetitions.*noise"):
        exp.render_code("tvboptim")


def test_absent_starts_the_fit_renders_no_multi_start_path():
    code = _rww().render_code("tvboptim")
    assert "fit_lanes" not in code and "best_cells" not in code


def test_the_report_prints_the_starts_and_the_stage_controls():
    exp = _with_domains(_rww(starts={"n": 4}))
    stage = exp.optimizations["fc_fitting"].stages[0]
    stage.gradient_clip = 1.5
    stage.wall_time_budget = 600.0
    report = exp.render("markdown")
    for row in (
        "| Starts | 4 |",
        "| Repetitions | 1 |",
        "| Gradient clip (global norm) | 1.5 |",
        "| Wall-time budget | 600.0 s |",
    ):
        assert row in report, row
    plain = _rww().render("markdown")
    for absent in ("**Starts**", "Gradient clip", "Wall-time budget"):
        assert absent not in plain, absent


def _tiny(exp):
    """*exp* on a minute of BOLD without a settle, the shortest window whose FC is defined in every grid cell."""
    exp.integration.duration = 60000.0
    exp.integration.transient_time = 0.0
    return exp


@pytest.mark.backend_tvboptim
def test_the_best_cells_of_the_grid_start_repeated_fits_and_every_fit_is_kept(tmp_path):
    xr = pytest.importorskip("xarray")
    exp = _tiny(_rww({"n": 2, "criterion": "rmse", "repetitions": 2, "n_parallel": 2}, "parameter_landscape", grid_n=3))
    result = exp.run("tvboptim", mode="all", quiet=True)
    grid = result.explorations["parameter_landscape"]
    best = grid.best_cells(grid.observable, mode="min", count=2)
    fit = result.optimizations["fc_fitting"]
    np.testing.assert_allclose(fit.starts.start["dynamics.w"], best["ReducedWongWang.w"])
    assert fit.starts.loss_trajectory.shape[:2] == (2, 2)
    assert np.all(np.isfinite(fit.starts.final_loss))
    assert not np.allclose(fit.starts.final_loss[:, 0], fit.starts.final_loss[:, 1])
    written = result.save(str(tmp_path), compress=False)
    with xr.open_dataset([p for p in written if p.endswith(".h5")][0], engine="h5netcdf") as ds:
        assert ds["optimization__fc_fitting__final_loss"].dims == ("start", "repetition")
        assert ds["optimization__fc_fitting__wall_time"].dims == ("step",)


@pytest.mark.backend_tvboptim
def test_cells_read_from_another_run_start_the_fits(tmp_path):
    """Axes whose values are another run's array give their cells as starts, as axes with a domain do."""
    xr = pytest.importorskip("xarray")
    drawn = {"w": [0.31, 0.12, 0.47], "G": [0.21, 0.42, 0.33]}
    xr.Dataset({f"observation__{name}": ("start", values) for name, values in drawn.items()}).to_netcdf(
        tmp_path / "exp-7_model-Source_result.h5", engine="h5netcdf"
    )
    exp = _tiny(_rww({"n": 3, "criterion": "rmse"}, "parameter_landscape"))
    grid = exp.explorations["parameter_landscape"]
    grid.mode = "zip"
    for axis in grid.space.values():
        axis.domain = None
        axis.values = DataRef(experiment="7", output=f"observation__{str(axis.parameter).rsplit('.', 1)[-1]}")
    fit = exp.run("tvboptim", mode="all", quiet=True, results_root=str(tmp_path)).optimizations["fc_fitting"]
    w = np.asarray(fit.starts.start["dynamics.w"])
    G = np.asarray(next(values for path, values in fit.starts.start.items() if path.endswith(".G")))
    pairs = sorted(zip(w.tolist(), G.tolist(), strict=True))
    np.testing.assert_allclose(pairs, sorted(zip(drawn["w"], drawn["G"], strict=True)), rtol=1e-6)


@pytest.mark.backend_tvboptim
def test_a_timed_multi_start_fit_keeps_its_fits_and_its_timed_evaluations_on_dimensions_of_their_own(tmp_path):
    """The fits lie on (start, repetition) and the timed evaluations on `evaluation`, each under its own name in the container."""
    xr = pytest.importorskip("xarray")
    exp = _tiny(_with_domains(_rww({"repetitions": 1})))
    exp.explorations = None
    exp.execution.timing = {"warmup": 1, "repeats": 5}
    written = exp.run("tvboptim", mode="all", quiet=True).save(str(tmp_path), compress=False)
    with xr.open_dataset([p for p in written if p.endswith(".h5")][0], engine="h5netcdf") as ds:
        assert ds["optimization__fc_fitting__final_loss"].dims == ("start", "repetition")
        assert ds["timing__wall_time"].dims == ("evaluation",) and ds.sizes["evaluation"] == 5
        assert not any("__repetition" in dim or "__evaluation" in dim for dim in ds.dims)


@pytest.mark.backend_tvboptim
def test_the_selected_fit_is_simulated_after_under_its_own_noise_key():
    """The loss recomputed from the stored post-fit observations is the selected fit's final loss: same parameters, same noise realisation."""
    exp = _tiny(_with_domains(_rww({"n": 2, "repetitions": 2, "n_parallel": 4})))
    exp.explorations = None
    fit = exp.run("tvboptim", mode="optimization", quiet=True).optimizations["fc_fitting"]
    observed = fit.simulation.observations
    fc, empirical = (np.asarray(getattr(observed[name], "data", observed[name])) for name in ("fc", "empirical_fc"))
    assert np.sqrt(np.mean((fc - empirical) ** 2)) == pytest.approx(
        float(fit.starts.final_loss[fit.starts.selected]), rel=1e-6
    )


@pytest.mark.backend_tvboptim
def test_uniform_draws_start_the_fits_within_the_declared_domains():
    exp = _tiny(_with_domains(_rww({"n": 3, "n_parallel": 3})))
    exp.explorations = None
    fit = exp.run("tvboptim", mode="optimization", quiet=True).optimizations["fc_fitting"]
    w = fit.starts.start["dynamics.w"]
    assert w.shape == (3,) and np.all((w >= 0.05) & (w <= 0.6))
    assert fit.starts.final_loss.shape == (3, 1)

"""A backend's record states the methods it steps by, and a run by a method it does not offer stops."""

from __future__ import annotations

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.generate.backends.tvboptim.adapter import SOLVER_MAP
from tvbo.run.workflow.planner import plan
from tvbo.specify.datamodel import Backend, Exploration
from tvbo.specify.elaboration.features import refuse_unoffered_method
from tvbo.specify.elaboration.integration import INTEGRATION_METHODS


def _decay(method=None, **scheme) -> SimulationExperiment:
    """``x' = -0.5 x`` from 1 over ten steps of 0.1, by *method* or the default, with the expressions of a *scheme* of its own."""
    model = {"name": "Decay", "state_variables": {"x": {"equation": {"rhs": "-0.5 * x"}, "initial_value": 1.0}}}
    integration = {"step_size": 0.1, "duration": 1.0, **({"method": method} if method else {}), **scheme}
    return SimulationExperiment(dynamics=model, integration=integration)


def test_every_stated_method_is_one_tvbo_knows():
    assert set().union(*(backend.integrates_by for backend in Backend.every())) == set(INTEGRATION_METHODS)


def test_tvboptim_has_a_solver_for_every_method_it_states():
    assert set(SOLVER_MAP) == set(Backend.of("tvboptim").integrates_by)


@pytest.mark.parametrize("backend", ["jax", "tvb", "python", "pyrates", "brian2", "neuroml"])
def test_a_run_by_a_method_the_backend_does_not_offer_stops(backend):
    with pytest.raises(
        NotImplementedError, match=rf"{backend} backend integrates by Euler.*and not by Dopri5.*\(networkdynamics, tvboptim\)"
    ):
        _decay("Dopri5").run(backend)


MIDPOINT = {
    "intermediate_expressions": {"X1": {"name": "X1", "equation": {"rhs": "X + dX0 * dt / 2"}}},
    "update_expression": {"name": "dX", "equation": {"rhs": "dX1 * dt"}},
}


@pytest.mark.parametrize("backend", ["jax", "tvb", "python"])
def test_a_scheme_the_experiment_writes_out_runs_under_any_name(backend):
    x = np.asarray(_decay("Midpoint", **MIDPOINT).run(backend).integration.data).ravel()
    np.testing.assert_allclose(x[-10:], (1 - 0.05 + 0.05**2 / 2) ** np.arange(1, 11), rtol=1e-6)


@pytest.mark.parametrize("backend", ["tvboptim", "pyrates", "brian2"])
def test_a_scheme_the_experiment_writes_out_stops_where_it_is_not_read(backend):
    with pytest.raises(NotImplementedError, match="and not by Midpoint"):
        _decay("Midpoint", **MIDPOINT).run(backend)


def test_an_expression_the_ontology_fills_in_is_no_scheme_of_the_experiment():
    experiment = _decay("Identity")
    experiment = experiment.elaborate()
    assert experiment.integration.update_expression is not None
    with pytest.raises(NotImplementedError, match="and not by Identity"):
        refuse_unoffered_method(experiment, "python")


@pytest.mark.parametrize("backend", ["jax", "tvb", "python"])
def test_a_method_set_after_the_experiment_was_built_is_the_one_that_runs(backend):
    changed = _decay()
    changed.integration.method = "Euler"
    np.testing.assert_allclose(
        np.asarray(changed.run(backend).integration.data).ravel()[-10:], 0.95 ** np.arange(1, 11), rtol=1e-6
    )


@pytest.mark.parametrize("backend", ["jax", "tvb", "python"])
def test_a_run_goes_by_the_solver_it_asks_for_and_leaves_the_experiment_as_declared(backend):
    declared = _decay("Heun")
    ran = declared.run(backend, solver="Euler")
    np.testing.assert_allclose(np.asarray(ran.integration.data).ravel()[-10:], 0.95 ** np.arange(1, 11), rtol=1e-6)
    assert (declared.integration.method, ran.source.integration.method) == ("Heun", "Euler")


def test_an_alias_runs_the_backend_it_names():
    aliased, named = (_decay().run(name).integration.data for name in ("numpy", "python"))
    np.testing.assert_array_equal(aliased, named)


def test_pyrates_takes_its_own_solver_by_name_and_in_place_of_the_method():
    pytest.importorskip("pyrates")
    runs = [
        np.asarray(_decay(method).run("pyrates", **asked).integration.data).ravel()
        for method, asked in (("scipy", {}), ("Dopri5", {"solver": "scipy"}))
    ]
    np.testing.assert_array_equal(*runs)
    np.testing.assert_allclose(runs[0], np.exp(-0.05 * np.arange(1, 11)), rtol=1e-3)


@pytest.mark.parametrize(
    "declared, asked", [("Dopri5", {}), ("Heun", {"solver": "Dopri5"})], ids=["declared", "asked for by the run"]
)
def test_pyrates_steps_by_no_adaptive_method_but_its_own(declared, asked):
    with pytest.raises(
        NotImplementedError, match="integrates by Euler, Heun, RungeKutta4thOrder, scipy, and not by Dopri5, the method"
    ):
        _decay(declared).run("pyrates", **asked)


def test_a_kit_is_refused_when_it_is_planned():
    with pytest.raises(NotImplementedError, match="brian2 backend integrates by Euler, and not by Heun"):
        plan(study_key="s", experiment=_decay(), backend="brian2", engine="snakemake")


def _over_methods(*methods) -> SimulationExperiment:
    experiment = _decay()
    axis = {"integration.method": {"parameter": "integration.method", "explored_values": list(methods)}}
    experiment.explorations = {"methods": Exploration(name="methods", each_cell="run", space=axis)}
    return experiment


def test_a_plan_judges_each_whole_run_cell_by_its_own_method():
    planned = plan(study_key="s", experiment=_over_methods("Euler", "Heun"), backend="python", engine="snakemake")
    assert planned.n_workflow_cells == 2
    with pytest.raises(ValueError, match="integration.method = 'Dopri5'.*and not by Dopri5"):
        plan(study_key="s", experiment=_over_methods("Euler", "Dopri5"), backend="python", engine="snakemake")
    with pytest.raises(ValueError, match="integration.method = 'Heun'.*and not by Heun"):
        plan(study_key="s", experiment=_over_methods("Euler", "Heun"), backend="brian2", engine="snakemake")


@pytest.mark.parametrize("backend", ["jax", "tvb", "brian2"])
def test_a_script_that_would_integrate_by_another_method_is_not_written(backend):
    with pytest.raises(NotImplementedError, match="and not by VODE, the method this experiment declares"):
        _decay("VODE").render(backend)


def test_a_method_nobody_declared_is_named_as_the_default():
    with pytest.raises(
        NotImplementedError,
        match="brian2 backend integrates by Euler, and not by Heun, the method this experiment takes by default",
    ):
        refuse_unoffered_method(_decay(), "brian2")


@pytest.mark.parametrize(
    "backend, method", [("nd", "AutoTsit5"), ("tvboptim", "rk4"), ("cuda", "Dopri5"), ("bifurcationkit", "Heun")]
)
def test_an_offered_method_an_open_vocabulary_and_an_unlisted_backend_pass(backend, method):
    refuse_unoffered_method(_decay(method), backend)


def test_a_lems_file_is_written_whatever_the_method():
    assert "<Lems" in _decay("Heun").render("lems")

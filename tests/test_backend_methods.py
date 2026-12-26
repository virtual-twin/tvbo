"""What a backend performs, provides and steps by is stated once in the ontology and once in the table a run reads, and a run by a method the backend does not offer stops."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from rdflib import Graph, Namespace
from rdflib.namespace import RDF, RDFS

from tvbo import SimulationExperiment
from tvbo.adapters.tvboptim import SOLVER_MAP
from tvbo.datamodel import Exploration
from tvbo.run.backends import BACKENDS, refuse_unoffered_method, refuse_unrun_explorations, refuse_unrun_optimizations
from tvbo.run.workflow import plan
from tvbo.utils import INTEGRATION_METHODS

TVBO = Namespace("https://w3id.org/tvbo/")
AXIOMS_PATH = pathlib.Path(__file__).resolve().parents[1] / "ontology" / "tvb-o-axioms.ttl"


def _decay(method=None, **scheme) -> SimulationExperiment:
    """``x' = -0.5 x`` from 1 over ten steps of 0.1, by *method* or the default, with the expressions of a *scheme* of its own."""
    model = {"name": "Decay", "state_variables": {"x": {"equation": {"rhs": "-0.5 * x"}, "initial_value": 1.0}}}
    integration = {"step_size": 0.1, "duration": 1.0, **({"method": method} if method else {}), **scheme}
    return SimulationExperiment(dynamics=model, integration=integration)


@pytest.mark.parametrize(
    "predicate, field", [("supportsTask", "tasks"), ("providesCapability", "capabilities"), ("integratesBy", "methods")]
)
def test_the_table_states_what_the_ontology_does(predicate, field):
    axioms = Graph().parse(AXIOMS_PATH, format="turtle")
    stated = {
        str(axioms.value(backend, RDFS.label)): {
            str(value).rsplit("/", 1)[1] for value in axioms.objects(backend, TVBO[predicate])
        }
        for backend in axioms.subjects(RDF.type, TVBO.Backend)
    }
    assert stated == {spec.label: set(getattr(spec, field)) for spec in BACKENDS.values()}


def test_every_stated_method_is_one_tvbo_knows():
    assert set().union(*(spec.methods for spec in BACKENDS.values())) == set(INTEGRATION_METHODS)


def test_tvboptim_has_a_solver_for_every_method_it_states():
    assert set(SOLVER_MAP) == BACKENDS["tvboptim"].methods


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
    experiment.configure()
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
    "asked, said", [({}, "the method this experiment declares"), ({"solver": "rk4"}, "the solver this run asks for")]
)
def test_pyrates_steps_by_no_fourth_order_method(asked, said):
    with pytest.raises(NotImplementedError, match=f"integrates by Euler, Heun, scipy, and not by RungeKutta4thOrder, {said}"):
        _decay("rk4").run("pyrates", **asked)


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


def _swept(**exploration) -> SimulationExperiment:
    """`_decay` by Euler with one sweep of its rate."""
    experiment = _decay("Euler")
    experiment.explorations = {
        "rates": Exploration(name="rates", space=[{"parameter": "Decay.k", "explored_values": [1.0, 2.0]}], **exploration)
    }
    return experiment


@pytest.mark.parametrize("backend", ["jax", "python", "tvb", "nd", "mtk", "julia", "lems", "brian2", "cuda"])
def test_a_run_that_would_leave_a_sweep_out_stops(backend):
    with pytest.raises(NotImplementedError, match=r"runs no exploration in-process.*declares rates.*\(pyrates, tvboptim\)"):
        _swept().run(backend)


@pytest.mark.parametrize("backend, offered", [("jax", True), ("julia", False), ("cuda", False)])
def test_a_refused_sweep_is_sent_to_a_kit_only_where_one_can_be_written(backend, offered):
    with pytest.raises(NotImplementedError) as refused:
        refuse_unrun_explorations(_swept(), backend)
    assert (f"--backend {backend}" in str(refused.value)) is offered


def test_a_sweep_of_whole_runs_is_sent_to_the_run_that_expands_it():
    experiment = _decay("Euler")
    experiment.explorations = {
        "schemes": Exploration(
            name="schemes", each_cell="run", space=[{"parameter": "integration.method", "explored_values": ["Euler", "Heun"]}]
        )
    }
    with pytest.raises(Exception, match="tvbo run"):
        experiment.run("jax")


@pytest.mark.parametrize("backend", ["tvboptim", "pyrates", "bifurcation-julia", "auto-07p", "pycobi"])
def test_a_sweep_passes_where_the_run_integrates_it(backend):
    refuse_unrun_explorations(_swept(), backend)


def test_a_ramp_passes_on_brian2_alone():
    ramp = _swept(strategy="continuation")
    refuse_unrun_explorations(ramp, "brian2")
    with pytest.raises(NotImplementedError, match="runs no exploration in-process"):
        refuse_unrun_explorations(ramp, "jax")


def test_a_run_that_would_leave_a_fit_out_stops():
    experiment = _decay("Euler")
    experiment.optimizations = {"rate": {"name": "rate"}}
    refuse_unrun_optimizations(experiment, "tvboptim")
    with pytest.raises(NotImplementedError, match=r"jax backend fits no parameter.*optimization rate.*\(tvboptim\)"):
        experiment.run("jax")

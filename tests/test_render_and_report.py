"""Every record is written out by `render` and `report` alone, whatever class it is of, and what is written of a part of an experiment runs by itself."""

import pytest

from tvbo import Coupling, Dynamics, Network, SimulationExperiment
from tvbo.generate import parts
from tvbo.specify import datamodel
from tvbo.specify.methods._runtime import Rendered

FORMER = ("render_code", "generate_report", "save_code", "save_report", "render_yaml", "to_lems", "to_jax", "to_numpy")


@pytest.mark.parametrize("kind", [*parts.PARTS, "Network", "SimulationExperiment", "Integrator"])
def test_a_record_has_one_verb_for_its_code_and_one_for_its_report(kind):
    record = getattr(datamodel, kind)
    assert record.render is Rendered.render and record.report is Rendered.report
    assert not [name for name in FORMER if hasattr(record, name)]


@pytest.mark.parametrize("format", ["tvb", "tvboptim", "jax", "numpy", "python"])
def test_a_model_written_alone_defines_what_its_entry_names(format):
    model = Dynamics.from_db("Generic2dOscillator")
    assert parts.entry(model, format) in model.render(format)
    assert model.execute(format) is not None


@pytest.mark.parametrize("format", ["tvb", "tvboptim"])
def test_a_coupling_written_alone_carries_its_imports(format):
    assert type(Coupling.from_db("Linear").execute(format)).__name__ == "Linear"


def test_a_model_in_the_format_of_an_experiment_is_the_experiment_that_declares_it_alone():
    model = Dynamics.from_db("Generic2dOscillator")
    assert model.render("networkdynamics") == SimulationExperiment(dynamics=model, label=model.label or model.name).render(
        "networkdynamics"
    )


def test_a_model_runs_on_a_tool_as_the_experiment_that_declares_it_alone():
    model = Dynamics.from_db("Generic2dOscillator")
    assert model.run("jax", duration=2.0, dt=0.1).data.shape[:2] == (20, 2)


def test_a_format_a_record_is_not_written_in_is_refused_by_name():
    with pytest.raises(ValueError, match="a Coupling is written as yaml or tvb, tvboptim, jax, python, and not as julia"):
        Coupling.from_db("Linear").render("julia")
    with pytest.raises(ValueError, match="a Network has no report of its own"):
        Network(number_of_nodes=2).report()
    with pytest.raises(ValueError, match="takes parameters, decomposition, equations, inputs, reorder, and not baseline"):
        Coupling.from_db("Linear").report(baseline=None)

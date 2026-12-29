"""`elaborate` states what an experiment leaves implicit in a new record, and leaves the record it is given as it was.

Construction keeps the record as written: a coupling takes its default post-expression, and the integrator its update step, only in the elaborated record. A coupling that declares no incoming states reads the states the model flags, else the one state of a one-state model, and is refused by name over a model of several states that flags none, unless the network is a single node, which transmits nothing, or the model has no network coupling input, which reads no coupling; a network without delays has its delay flags switched off. The elaborated record holds the arrays of the one it came from, and elaborating it again changes nothing.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from tvbo import SimulationExperiment
from tvbo.specify.elaboration.connections import network_couplings
from tvbo.specify.elaboration.elaborate import DeviatingCouplingWarning, elaborate

DELAYED = Path(__file__).resolve().parents[1] / "tvbo/explore/database/experiments/Delay_Speed_Synchronization.yaml"
FLAGGED = """
label: Two coupled leaks
dynamics:
  name: Leak
  parameters: {a: {value: -0.3}}
  coupling_inputs: {c: {name: c}}
  state_variables:
    x: {equation: {rhs: "a * x + c"}, initial_value: 1.0, coupling_variable: true}
    y: {equation: {rhs: "-y"}, initial_value: 0.0}
network:
  number_of_nodes: 2
  edges: [{source: 0, target: 1, weight: 1.0}, {source: 1, target: 0, weight: 1.0}]
  coupling:
    c: {pre_expression: {rhs: "x_j"}, post_expression: {rhs: "gx"}, delayed: true}
integration: {method: euler, step_size: 0.1, duration: 1.0}
"""


def _flagged():
    return SimulationExperiment.from_string(FLAGGED)


def test_the_elaborated_record_states_the_incoming_states_and_the_delay_flags():
    elaborated = elaborate(_flagged())
    coupling = elaborated.network.coupling["c"]
    assert list(coupling.incoming_states) == ["x"]
    assert coupling.delayed is False


def test_an_event_whose_parameters_are_left_empty_takes_those_of_its_equation():
    experiment = SimulationExperiment.from_string(
        "id: 1\nlabel: stimulated\ndynamics: {iri: 'tvbo:Generic2dOscillator'}\n"
        "events: {I: {parameters: , equation: {rhs: amp, parameters: {amp: {value: 2.0}}}}}\n"
    )
    assert list(experiment.elaborate().events["I"].parameters) == ["amp"]


def test_the_record_elaborated_is_left_as_it_was():
    experiment = _flagged()
    before = experiment.model_dump()
    elaborate(experiment)
    assert experiment.model_dump() == before
    assert not experiment.network.coupling["c"].incoming_states


def test_elaborating_an_elaborated_record_changes_nothing():
    once = elaborate(_flagged())
    assert elaborate(once).model_dump() == once.model_dump()


def test_the_elaborated_record_holds_the_arrays_of_the_one_it_came_from():
    experiment = SimulationExperiment.from_file(str(DELAYED))
    experiment.network.matrix("weight")
    arrays = experiment.network._get_arrays()
    elaborated = experiment.elaborate()
    assert arrays and all(elaborated.network._get_arrays()[path] is array for path, array in arrays.items())


def test_a_one_state_model_that_flags_nothing_transmits_its_state():
    experiment = SimulationExperiment.from_string(
        FLAGGED.replace(", coupling_variable: true", "").replace('    y: {equation: {rhs: "-y"}, initial_value: 0.0}\n', "")
    )
    assert list(elaborate(experiment).network.coupling["c"].incoming_states) == ["x"]


def test_a_coupling_over_a_model_of_several_unflagged_states_is_refused_by_name():
    experiment = SimulationExperiment.from_string(FLAGGED.replace(", coupling_variable: true", ""))
    with pytest.raises(
        ValueError,
        match=r"the coupling 'c' declares no `incoming_states`, and 'Leak' flags none of its states x, y `coupling_variable`",
    ):
        elaborate(experiment)


def test_construction_keeps_the_record_as_written_and_elaborate_fills_it():
    experiment = SimulationExperiment.from_string(FLAGGED.replace(', post_expression: {rhs: "gx"}', ""))
    assert (experiment.network.coupling["c"].post_expression, experiment.integration.update_expression) == (None, None)
    elaborated = elaborate(experiment)
    assert elaborated.network.coupling["c"].post_expression.rhs == "gx"
    assert elaborated.integration.update_expression is not None


def test_a_single_node_of_a_model_of_several_unflagged_states_transmits_nothing():
    experiment = SimulationExperiment.from_string(
        FLAGGED.replace(", coupling_variable: true", "")
        .replace("number_of_nodes: 2", "number_of_nodes: 1")
        .replace("  edges: [{source: 0, target: 1, weight: 1.0}, {source: 1, target: 0, weight: 1.0}]\n", "")
    )
    assert not elaborate(experiment).network.coupling["c"].incoming_states


def test_an_isolated_node_of_a_model_that_flags_several_states_is_not_asked_which_one_its_input_reads():
    from tvbo.specify.elaboration.coupling import wiring

    model = FLAGGED.replace('{rhs: "-y"}, initial_value: 0.0', '{rhs: "-y"}, initial_value: 0.0, coupling_variable: true')
    alone = model.replace("number_of_nodes: 2", "number_of_nodes: 1").replace(
        "  edges: [{source: 0, target: 1, weight: 1.0}, {source: 1, target: 0, weight: 1.0}]\n", ""
    )
    assert list(elaborate(SimulationExperiment.from_string(model)).network.coupling["c"].incoming_states) == ["x", "y"]
    isolated = elaborate(SimulationExperiment.from_string(alone))
    assert isolated.dynamics.coupling_inputs["c"].state == "x"
    assert set(wiring(isolated.dynamics, isolated.network.coupling)) == {"c"}


def test_an_isolated_node_reads_the_row_its_input_names():
    spec = FLAGGED.replace("{c: {name: c}}", "{c: {name: c, state: y}}").replace(
        '{rhs: "-y"}, initial_value: 0.0', '{rhs: "-y"}, initial_value: 0.0, coupling_variable: true'
    )
    spec = spec.replace("number_of_nodes: 2", "number_of_nodes: 1").replace(
        "  edges: [{source: 0, target: 1, weight: 1.0}, {source: 1, target: 0, weight: 1.0}]\n", ""
    )
    isolated = elaborate(SimulationExperiment.from_string(spec))
    assert isolated.dynamics.coupling_inputs["c"].state == "y"
    assert list(isolated.network.coupling["c"].incoming_states) == ["x", "y"]


def test_a_coupling_no_input_of_the_model_reads_is_not_refused_for_its_states():
    experiment = SimulationExperiment.from_string(
        FLAGGED.replace(", coupling_variable: true", "")
        .replace("  coupling_inputs: {c: {name: c}}\n", "")
        .replace('"a * x + c"', '"a * x"')
    )
    assert not elaborate(experiment).network.coupling["c"].incoming_states


def test_the_registry_renders_the_elaborated_record_of_an_experiment_it_is_handed():
    from tvbo.generate import formats as export

    experiment = _flagged()
    assert export.render(experiment, "jax") == experiment.render("jax")
    assert experiment.integration.update_expression is None


def _jansen_rit(model: str, **network) -> SimulationExperiment:
    return SimulationExperiment(dynamics={"iri": f"tvbo:models/{model}"}, network=network)


@pytest.mark.parametrize(("model", "maximum"), [("JansenRit", 0.005), ("Jansen1995", 0.005), ("JansenRit1995", 5.0)])
def test_a_model_that_requires_a_coupling_gets_it_in_its_own_units(model, maximum):
    coupling = _jansen_rit(model, number_of_nodes=2).elaborate().network.coupling["SigmoidalJansenRit"]
    assert list(coupling.incoming_states) == ["y1", "y2"]
    assert coupling.parameters["cmax"].value == maximum


def test_another_coupling_than_the_required_one_runs_and_is_reported_with_its_study():
    experiment = _jansen_rit("JansenRit", number_of_nodes=2, coupling={"c_glob": {"iri": "tvbo:Linear"}})
    with pytest.warns(DeviatingCouplingWarning, match=r"'tvbo:Linear'.*'SigmoidalJansenRit' \(Jansen1995"):
        elaborated = experiment.elaborate()
    assert list(elaborated.network.coupling) == ["c_glob"]


@pytest.mark.parametrize(
    "network",
    [
        {"number_of_nodes": 1, "coupling": {"c_glob": {"iri": "tvbo:Linear"}}},
        {"number_of_nodes": 2, "coupling": {"c_glob": {"iri": "tvbo:SigmoidalJansenRit"}}},
        {"number_of_nodes": 2},
    ],
    ids=["one node", "required one declared", "none declared"],
)
def test_a_coupling_that_does_not_deviate_is_not_reported(network):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeviatingCouplingWarning)
        _jansen_rit("JansenRit", **network).elaborate()


@pytest.mark.parametrize("recipe", ["JR_MEG_FrequencyGradient_Optimization", "TBPTT_JansenRit_FC_Optimization"])
def test_the_required_function_written_out_does_not_deviate_and_a_changed_one_does(recipe):
    network = SimulationExperiment.from_file(DELAYED.with_name(f"{recipe}.yaml")).network
    [(key, written)] = network_couplings(network).items()
    experiment = _jansen_rit("JansenRit", number_of_nodes=2, coupling={key: written})
    assert experiment.dynamics.requires_coupling.iri != written.iri
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeviatingCouplingWarning)
        experiment.elaborate()
    changed = experiment.network.coupling[key].pre_expression
    changed.rhs = changed.rhs.replace("exp(", "2 * exp(")
    with pytest.warns(DeviatingCouplingWarning):
        experiment.elaborate()


def test_a_formula_in_latex_is_elaborated_to_the_expression_it_states():
    written = FLAGGED.replace('"a * x + c"', r"'a \cdot x + c'").replace('"x_j"', r"'\frac{x_j}{2}'")
    experiment = SimulationExperiment.from_string(written)
    elaborated = experiment.elaborate()
    plain = SimulationExperiment.from_string(FLAGGED.replace('"x_j"', '"x_j / 2"')).elaborate()
    assert elaborated.render("jax") == plain.render("jax")
    assert "\\" not in elaborated.network.coupling["c"].pre_expression.rhs
    assert experiment.network.coupling["c"].pre_expression.rhs == r"\frac{x_j}{2}"


def _required(pre: str, post: str = "gx", **states) -> dict:
    return {"name": "c", "pre_expression": {"rhs": pre}, "post_expression": {"rhs": post}, **states}


@pytest.mark.parametrize(
    ("required", "declared", "same"),
    [
        (_required("tanh(u_j)", incoming_states=["u"]), _required("tanh(x_j)", incoming_states=["u"]), True),
        (_required("u - v", incoming_states=["u", "v"]), _required("x_j[0] - x_j[1]", incoming_states=["u", "v"]), True),
        (_required("x_j", incoming_states=["u"]), _required("x_j", "3 * gx + 1", incoming_states=["u"]), True),
        (_required("x_j", incoming_states=["u"]), _required("x_j", incoming_states=["v"]), False),
        (_required("x_j", incoming_states=["u"]), _required("x_j", "tanh(gx)", incoming_states=["u"]), False),
        (_required("x_j", incoming_states=["u"]), _required("x_j", "gx - x_i", incoming_states=["u"]), False),
        ({"name": "SigmoidalJansenRit"}, {"name": "SigmoidalJansenRit"}, True),
    ],
    ids=["placeholder", "indexed placeholder", "scaled sum", "other state", "other post", "target state", "by name alone"],
)
@pytest.mark.parametrize("place", ["experiment", "node"])
def test_two_couplings_are_the_same_where_they_compute_the_same_function(required, declared, same, place):
    states = {s: {"equation": {"rhs": f"-{s}"}} for s in ("u", "v", "y1", "y2")}
    model = {"name": "m", "state_variables": states, "coupling_inputs": {"c": {}}, "requires_coupling": required}
    network = {"number_of_nodes": 2, "coupling": {"c": declared}}
    if place == "node":
        plain = {key: value for key, value in model.items() if key != "requires_coupling"} | {"name": "plain"}
        model, network = plain, network | {"dynamics": {"m": model}}
    experiment = SimulationExperiment(dynamics=model, network=network)
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        experiment.elaborate()
    assert any(issubclass(w.category, DeviatingCouplingWarning) for w in raised) is not same


def test_a_model_in_latex_is_read_against_its_own_names():
    """An observation named like a product of the model's parameters, or like Euler's number, changes nothing the model states."""
    states = {"x": {"equation": {"rhs": r"-ab \cdot x + e^{x}"}}}
    model = {"name": "m", "parameters": {"a": {"value": 1.0}, "b": {"value": 2.0}}, "state_variables": states}
    observations = {name: {"source": ["x"], "aggregation": "mean"} for name in ("ab", "e")}
    written = SimulationExperiment(dynamics=model, observations=observations).elaborate().dynamics.state_variables["x"]
    assert written.equation.rhs == "(-a)*b*x + E**(x)"

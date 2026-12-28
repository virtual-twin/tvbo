"""`bind` binds every name a coupling's expressions read, once, by the coupling contract every backend translates, and `wiring` says which coupling, and which row of it, feeds each coupling input, every match made by name.

``x_j`` and ``x_i`` are always the placeholders for the gathered states at the source and the local states at the target, the gathered ones where the coupling declares none, so a state called ``x`` is reached as ``x_j[k]``. A bare state name reads the source, and one the coupling does not transmit, a local state included, is refused. A name the coupling declares as a parameter is the parameter, also where a state has the same name. A coupling whose pre-expression applies ``x_j`` to each gathered state has a row for each, which an input reads by the state's name. Where the model transmits no state it has no row and feeds no input, and it is refused when its post-expression is not zero over the empty sum.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.specify.datamodel import Coupling, Dynamics
from tvbo.specify.elaboration.coupling import Feed, accumulated_states, bind, gathers_nothing, overridden_flags, wiring

MODEL = Dynamics(
    name="TwoStates",
    state_variables={"x": {"equation": {"rhs": "-x"}}, "y": {"equation": {"rhs": "-y"}}},
)


def coupling(pre: str, post: str = "gx", **states) -> Coupling:
    return Coupling(name="c", pre_expression={"rhs": pre}, post_expression={"rhs": post}, **states)


def test_x_j_and_x_i_are_placeholders_even_beside_a_state_called_x():
    binding = bind(MODEL, coupling("x_j - x_i", incoming_states=["x", "y"]))
    assert (binding.gathered, binding.x_i_states) == (("x", "y"), ("x", "y"))
    assert (binding.source, binding.target, binding.bare) == ((), (), ())
    assert binding.reads_x_j and binding.reads_x_i


def test_x_i_reads_the_declared_local_states_and_the_post_expression_may_read_it():
    binding = bind(MODEL, coupling("sin(x_j - x_i)", "gx + x_i", incoming_states=["x"], local_states=["y"]))
    assert binding.x_i_states == ("y",)
    assert binding.post_reads_x_i


def test_a_state_is_read_at_the_source_by_its_bare_name_and_as_state_j_and_at_the_target_as_state_i():
    binding = bind(MODEL, coupling("y + y_j - y_i", "gx * x_i", incoming_states=["y"]))
    assert (binding.bare, binding.source, binding.target) == (("y",), ("y",), ("y",))


@pytest.mark.parametrize("pre", ["y - x_j", "y_j - x_j"])
@pytest.mark.parametrize("states", [{"incoming_states": ["x"]}, {"incoming_states": ["x"], "local_states": ["y"]}])
def test_a_source_state_the_coupling_does_not_transmit_is_refused(states, pre):
    with pytest.raises(ValueError, match=r"reads \['y'\] at the source"):
        bind(MODEL, coupling(pre, **states))


@pytest.mark.parametrize("incoming", [["x"], ["x", "y"]])
def test_a_name_the_coupling_declares_as_a_parameter_is_the_parameter_not_the_state_of_that_name(incoming):
    binding = bind(MODEL, coupling("y * x_j", incoming_states=incoming, parameters={"y": {"value": 2.0}}))
    assert (binding.bare, dict(binding.parameters)) == ((), {"y": 2.0})


def inputs_model(*inputs: str, local: str | None = None, **declared: dict) -> Dynamics:
    """`MODEL` with the global coupling *inputs*, each declared as *declared* gives it, and a *local* one."""
    slots = {name: declared.get(name, {}) for name in inputs}
    if local:
        slots[local] = {"local": True}
    return MODEL.model_copy(update={"coupling_inputs": Dynamics(name="m", coupling_inputs=slots).coupling_inputs})


PER_STATE = {"Linear": coupling("x_j", incoming_states=["x", "y"])}
"""One coupling that applies to each state it transmits, so its output has the rows ``x`` and ``y``."""


def test_an_input_reads_the_row_its_state_names_whatever_the_order():
    model = inputs_model("c0", "c1", local="lc", c0={"state": "y"}, c1={"state": "x"})
    assert wiring(model, PER_STATE) == {"c0": Feed("Linear", "y", 1), "c1": Feed("Linear", "x", 0)}


def test_several_inputs_may_read_one_row():
    model = inputs_model("c0", "c1", c0={"state": "y"}, c1={"state": "y"})
    assert wiring(model, PER_STATE) == {"c0": Feed("Linear", "y", 1), "c1": Feed("Linear", "y", 1)}


def test_an_input_reads_the_output_of_its_own_name():
    couplings = {"Both": coupling("[x, y]", incoming_states=["x", "y"], outsym=["c1", "c0"])}
    assert wiring(inputs_model("c0", "c1"), couplings) == {"c0": Feed("Both", "c0", 1), "c1": Feed("Both", "c1", 0)}


def test_a_coupling_with_one_row_feeds_it_to_every_input():
    couplings = {"Diff": coupling("x_j[0] - x_j[1]", incoming_states=["x", "y"])}
    assert wiring(inputs_model("c0", "c1"), couplings) == {"c0": Feed("Diff", None, 0), "c1": Feed("Diff", None, 0)}


def test_inputs_named_by_source_or_by_key_take_that_coupling():
    couplings = {"fast": coupling("x_j", incoming_states=["x"]), "slow": coupling("y_j", incoming_states=["y"])}
    fed = wiring(inputs_model("slow", "c", c={"source": "fast"}), couplings)
    assert fed == {"c": Feed("fast", "x", 0), "slow": Feed("slow", None, 0)}


@pytest.mark.parametrize(
    ("declared", "said"),
    [
        ({}, r"'c0' of TwoStates.*\['x', 'y'\], and names none of them"),
        ({"state": "z"}, r"names the state 'z', which is not among them"),
    ],
)
def test_an_input_that_names_no_row_of_a_coupling_of_several_is_refused(declared, said):
    with pytest.raises(ValueError, match=said):
        wiring(inputs_model("c0", c0=declared), PER_STATE)


def test_inputs_that_name_no_coupling_while_several_are_left_are_refused():
    couplings = {"fast": coupling("x_j", incoming_states=["x"]), "slow": coupling("x_j", incoming_states=["y"])}
    with pytest.raises(ValueError, match=r"\['c0', 'c1'\] of TwoStates name no coupling.*\['fast', 'slow'\]"):
        wiring(inputs_model("c0", "c1"), couplings)


def nothing_gathered(b: float) -> Coupling:
    """A coupling that applies to each state `MODEL` transmits, which is none: `MODEL` flags no coupling variable and the coupling declares no incoming state."""
    return coupling("x_j", "a * gx + b", parameters={"a": {"value": 2.0}, "b": {"value": b}})


def test_a_coupling_that_gathers_nothing_feeds_no_input():
    linear = nothing_gathered(b=0.0)
    assert gathers_nothing(MODEL, linear)
    assert bind(MODEL, linear).rows == 0
    assert wiring(inputs_model("c0", "c1", local="lc"), {"Linear": linear}) == {}


def test_a_coupling_that_declares_its_incoming_states_gathers_them():
    declared = coupling("x_j", incoming_states=["x"])
    assert not gathers_nothing(MODEL, declared)
    assert wiring(inputs_model("c0"), {"Linear": declared}) == {"c0": Feed("Linear", "x", 0)}


def test_a_coupling_that_gathers_nothing_is_refused_where_its_post_expression_is_not_zero_over_an_empty_sum():
    with pytest.raises(
        ValueError, match=r"'Linear' transmits no state of TwoStates.*`a \* gx \+ b` is 0\.3\d* over an empty sum"
    ):
        wiring(inputs_model("c0"), {"Linear": nothing_gathered(b=0.3)})


def test_a_backend_that_sums_one_state_reads_the_state_a_row_names_else_the_one_state_transmitted():
    assert accumulated_states(inputs_model("x", "y"), PER_STATE) == {"x": "x", "y": "y"}
    named = {"c": coupling("[x_j, x_j]", incoming_states=["x"], outsym=["lre", "ffi"])}
    assert accumulated_states(inputs_model("lre", "ffi"), named) == {"lre": "x", "ffi": "x"}


def test_a_backend_that_sums_one_state_refuses_a_named_row_past_several_transmitted_states():
    named = {"c": coupling("[x_j[0], x_j[1], x_j[0]]", incoming_states=["x", "y"], outsym=["a", "b", "d"])}
    with pytest.raises(NotImplementedError, match=r"coupling input 'd' of TwoStates reads the row 'd' of the coupling 'c'"):
        accumulated_states(inputs_model("a", "b", "d"), named)


@pytest.mark.parametrize("named", [{"iri": "tvbo:coupling_functions/SigmoidalJansenRit"}, {"name": "SigmoidalJansenRit"}])
def test_a_curated_coupling_reads_the_states_a_record_transmits(named):
    """Each state of the record stands where the curated coupling names its own, also when the two sets overlap."""
    own = Coupling(**named).fill_function()
    renamed = Coupling(**named, incoming_states=["v1", "v2"]).fill_function()
    assert str(renamed.pre_expression.rhs) == str(own.pre_expression.rhs).replace("y1_j", "v1_j").replace("y2_j", "v2_j")
    swapped = Coupling(**named, incoming_states=["y2", "y1"]).fill_function()
    assert "y2_j - y1_j" in str(swapped.pre_expression.rhs)
    assert list(own.incoming_states) == ["y1", "y2"]


def test_a_curated_coupling_is_refused_for_states_it_cannot_read():
    named = {"iri": "tvbo:coupling_functions/SigmoidalJansenRit"}
    with pytest.raises(ValueError, match="name one state for each"):
        Coupling(**named, incoming_states=["v1"])
    with pytest.raises(ValueError, match="which the model does not declare"):
        bind(MODEL, Coupling(**named))


def flagged_model(*flagged):
    """`MODEL` with other state names, those *flagged* its coupling variables."""
    states = {name: {"equation": {"rhs": f"-{name}"}, "coupling_variable": name in flagged} for name in ("V", "W")}
    return Dynamics(name="Pair", state_variables=states)


@pytest.mark.parametrize(
    ("flagged", "pre", "post", "gathered", "local"),
    [
        ((), "V_j - V_i", "gx", ("V",), ()),
        ((), "W_j - V_i", "gx", ("W",), ("V",)),
        ((), "V_j", "gx * W_i", ("V",), ("W",)),
        ((), "W", "gx", ("W",), ()),
        ((), "W_j * V_j", "gx", ("V", "W"), ()),
        (("V",), "V_j - V_i", "gx", ("V",), ()),
        (("V",), "x_j - x_i", "gx", ("V",), ()),
        (("V", "W"), "V_j", "gx", ("V", "W"), ()),
        (("W",), "V_j - V_i", "gx", ("V",), ()),
    ],
)
def test_the_states_an_expression_names_are_read_without_a_list(flagged, pre, post, gathered, local):
    """An undeclared coupling transmits the flagged states where they hold those its pre-expression names, else the named ones, in the model's order; a named target state that is not transmitted is local."""
    binding = bind(flagged_model(*flagged), coupling(pre, post))
    assert (binding.gathered, binding.local) == (gathered, local)


def test_a_declared_list_stands_whatever_the_expression_names():
    binding = bind(flagged_model("V"), coupling("W_j - x_i", incoming_states=["W"], local_states=["V"]))
    assert (binding.gathered, binding.local) == (("W",), ("V",))
    assert not overridden_flags(flagged_model("V"), coupling("W_j", incoming_states=["W"]))


@pytest.mark.parametrize(("declared", "said"), [({}, "beside `x_i`"), ({"local_states": ["V"]}, r"names only \['V'\]")])
def test_a_target_state_that_no_list_holds_is_refused(declared, said):
    with pytest.raises(ValueError, match=rf"reads \['W_i'\] at the target.*{said}"):
        bind(flagged_model("V"), coupling("x_j - x_i", "gx * W_i", **declared))


@pytest.mark.parametrize(
    ("pre", "post", "said"),
    [
        ("V_j", "gx * (V - 1)", r"`post_expression` reads \['V'\] by bare name.*\['V_i'\]"),
        ("x_j[1]", "gx", r"reads `x_j\[1\]`, but `x_j` has one row for each of \['V'\].*`incoming_states`"),
        ("x_j[0] - x_i[1]", "gx", r"reads `x_i\[1\]`, but `x_i` has one row for each of \['V'\].*`local_states`"),
    ],
)
def test_a_name_or_a_row_that_stands_for_nothing_is_refused(pre, post, said):
    with pytest.raises(ValueError, match=said):
        bind(flagged_model("V"), coupling(pre, post))


def test_a_name_that_is_a_parameter_names_no_state():
    named = coupling("W * V_j", parameters={"W": {"value": 2.0}})
    assert bind(flagged_model(), named).gathered == ("V",)


PAIR = """
dynamics:
  name: Pair
  coupling_inputs: [c]
  state_variables:
    V: {equation: {rhs: "-V + 0.1*W + c"}, initial_value: 1.0}
    W: {equation: {rhs: "-0.5*W"}, initial_value: 2.0, coupling_variable: true}
network:
  nodes: [{id: 0, state: {V: 1.0}}, {id: 1, state: {V: 3.0}}]
  edges: [{source: 0, target: 1}, {source: 1, target: 0}]
  coupling: {c: {delayed: false, pre_expression: V_j - V_i, post_expression: 0.6*gx}}
integration: {method: heun, step_size: 0.1, duration: 1.0}
"""


@pytest.mark.backend_jax
@pytest.mark.parametrize("backend", ["tvboptim", "jax"])
def test_an_expression_that_disagrees_with_the_model_is_run_as_written_with_a_warning(backend):
    """The model flags `W` and the coupling reads `V`: the run is the one with both lists declared, which gives no warning."""
    said = r"`V_j - V_i` of the coupling 'c' reads \['V'\] at the source, but 'Pair' flags \['W'\]"
    with pytest.warns(UserWarning, match=said):
        named = SimulationExperiment.from_string(PAIR).run(backend)
    declared = SimulationExperiment.from_string(PAIR.replace("{delayed", "{incoming_states: [V], local_states: [V], delayed"))
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        stated = declared.run(backend)
    assert not [w for w in given if "coupling_variable" in str(w.message)]
    np.testing.assert_array_equal(np.asarray(named.integration.data), np.asarray(stated.integration.data))


@pytest.mark.parametrize(
    ("states", "said"),
    [
        ("incoming_states: [Vv]", r"declares the `incoming_states` \['Vv'\], which no model of the experiment declares"),
        ("incoming_states: [V, Vv]", r"declares the `incoming_states` \['Vv'\]"),
        ("local_states: [V]", "which of them the coupling transmits is not stated"),
    ],
)
def test_a_coupling_that_leaves_its_transmitted_states_open_is_refused(states, said):
    """A misspelt state would leave the nodes uncoupled, or coupled through the others alone, and local states say nothing of what is transmitted."""
    spec = (
        PAIR.replace(", coupling_variable: true", "")
        .replace("{delayed", f"{{{states}, delayed")
        .replace("V_j - V_i", "x_j - x_i")
    )
    with pytest.raises(ValueError, match=said):
        SimulationExperiment.from_string(spec).render_code("tvboptim")

"""`bind` binds every name a coupling's expressions read, once, by the coupling contract every backend translates, and `wiring` says which coupling, and which row of it, feeds each coupling input, every match made by name.

``x_j`` and ``x_i`` are always the placeholders for the gathered states at the source and the local states at the target, the gathered ones where the coupling declares none, so a state called ``x`` is reached as ``x_j[k]``. A bare state name reads the source, and one the coupling does not transmit, a local state included, is refused. A name the coupling declares as a parameter is the parameter, also where a state has the same name. A coupling whose pre-expression applies ``x_j`` to each gathered state has a row for each, which an input reads by the state's name. Where the model transmits no state it has no row and feeds no input, and it is refused when its post-expression is not zero over the empty sum.
"""

from __future__ import annotations

import pytest

from tvbo.specify.datamodel import Coupling, Dynamics
from tvbo.specify.elaboration.coupling import Feed, accumulated_states, bind, gathers_nothing, wiring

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

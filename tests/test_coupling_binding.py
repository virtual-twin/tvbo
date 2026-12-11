"""`bind` binds every name a coupling's expressions read, once, by the coupling contract every backend translates, and `wiring` says which coupling, and which row of it, feeds each coupling input.

``x_j`` and ``x_i`` are always the placeholders for the gathered states at the source and the local states at the target, the gathered ones where the coupling declares none, so a state called ``x`` is reached as ``x_j[k]``. A bare state name reads the source, and one the coupling does not transmit, a local state included, is refused. A coupling whose pre-expression applies ``x_j`` to each of several gathered states has a row for each, and feeds the k-th input its k-th row, as TVB hands a model the coupling of its k-th coupling variable.
"""

from __future__ import annotations

import pytest

from tvbo.datamodel import Coupling, Dynamics
from tvbo.semantics.coupling import bind, wiring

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


def inputs_model(*inputs: str, local: str | None = None, **sources: str) -> Dynamics:
    declared = {name: {"source": sources[name]} if name in sources else {} for name in inputs}
    if local:
        declared[local] = {"local": True}
    return MODEL.model_copy(update={"coupling_inputs": Dynamics(name="m", coupling_inputs=declared).coupling_inputs})


def test_a_coupling_with_a_row_per_gathered_state_feeds_the_k_th_input_its_k_th_row():
    model = inputs_model("c0", "c1", local="lc")
    assert wiring(model, {"Linear": coupling("x_j", incoming_states=["x", "y"])}) == {"c0": ("Linear", 0), "c1": ("Linear", 1)}


def test_a_coupling_with_more_rows_than_inputs_feeds_its_first_rows():
    assert wiring(inputs_model("c0"), {"Linear": coupling("x_j", incoming_states=["x", "y"])}) == {"c0": ("Linear", 0)}


def test_a_coupling_with_one_row_feeds_it_to_every_input():
    couplings = {"Diff": coupling("x_j[0] - x_j[1]", incoming_states=["x", "y"])}
    assert wiring(inputs_model("c0", "c1"), couplings) == {"c0": ("Diff", 0), "c1": ("Diff", 0)}


def test_inputs_named_by_source_or_by_key_take_that_coupling():
    couplings = {"fast": coupling("x_j", incoming_states=["x"]), "slow": coupling("y_j", incoming_states=["y"])}
    assert wiring(inputs_model("slow", "c", c="fast"), couplings) == {"slow": ("slow", 0), "c": ("fast", 0)}


def test_a_coupling_with_several_rows_but_fewer_than_its_inputs_is_refused():
    model = inputs_model("c0", "c1", "c2")
    with pytest.raises(ValueError, match=r"more than it has rows"):
        wiring(model, {"Linear": coupling("x_j", incoming_states=["x", "y"])})

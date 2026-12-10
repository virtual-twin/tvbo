"""`bind` binds every name a coupling's expressions read, once, by the coupling contract every backend translates.

``x_j`` and ``x_i`` are always the placeholders for the gathered states at the source and the local states at the target, the gathered ones where the coupling declares none, so a state called ``x`` is reached as ``x_j[k]``. A bare state name reads the source, and one the coupling does not transmit, a local state included, is refused.
"""

from __future__ import annotations

import pytest

from tvbo.datamodel import Coupling, Dynamics
from tvbo.semantics.coupling import bind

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


@pytest.mark.parametrize("states", [{"incoming_states": ["x"]}, {"incoming_states": ["x"], "local_states": ["y"]}])
def test_a_bare_name_the_coupling_does_not_transmit_is_refused(states):
    with pytest.raises(ValueError, match=r"reads \['y'\] by bare name"):
        bind(MODEL, coupling("y - x_j", **states))

"""A model written element by element is the one its file states."""

import pytest

from tvbo import Dynamics

pytestmark = pytest.mark.backend_core


def test_each_add_method_writes_its_element():
    model = (
        Dynamics(name="Built")
        .add_function("f", "k*x", arguments=["x"])
        .add_coupling_input("c")
        .add_derived_parameter("k", "2*g")
        .add_derived_variable("w", conditionals=[("V", "V > 0"), ("0", "True")])
        .add_state_variable("V", "a*V - c + f(w)", domain=(-1, 1), boundaries={"lo": -2, "hi": 2}, unit="mV")
        .add_output("twice", "2*V")
    )
    stated = Dynamics.from_string("""
name: Built
parameters: {a: {value: 1.0}, g: {value: 1.0}}
functions: {f: {equation: {lhs: f, rhs: k*x}, arguments: {x: {}}}}
coupling_inputs: {c: {}}
derived_parameters: {k: {equation: {lhs: k, rhs: 2*g}}}
derived_variables:
  w: {equation: {lhs: w, conditionals: [{expression: V, condition: V > 0}, {expression: "0", condition: "True"}]}}
  twice: {equation: {lhs: twice, rhs: 2*V}}
state_variables:
  V:
    equation: {lhs: V, rhs: a*V - c + f(w)}
    domain: {lo: -2, hi: 2, enforce: clamp}
    distribution: {domain: {lo: -1, hi: 1}}
    initial_value: 0.1
    unit: mV
output: [twice]
""")
    assert model.get_equations() == stated.get_equations()
    assert model.model_dump(exclude_defaults=True) == stated.model_dump(exclude_defaults=True)


def test_a_name_declared_later_is_no_longer_a_parameter():
    model = Dynamics(name="Built").add_state_variable("x", "-y").add_state_variable("y", "x*rate")
    assert list(model.parameters) == ["rate"]

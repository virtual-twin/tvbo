"""RateML writes a model's equations as the model means them: its own names and functions, and fractions that single-precision C does not drop."""

import re
from math import tanh

import pytest

from tvbo import Dynamics, SimulationExperiment
from tvbo.generate import formats as registry

MODEL = {
    "name": "Driven",
    "parameters": {"I": {"value": 0.5}, "gamma": {"value": 2.0}},
    "functions": {"gain": {"arguments": {"v": {}}, "equation": {"rhs": "tanh(gamma*v)"}}},
    "derived_variables": {"drive": {"equation": {"rhs": "I + 1/2"}}},
    "state_variables": {"x": {"equation": {"rhs": "drive - x**3/3 + gain(x)"}, "initial_value": 0.1}},
}


def _render(fmt):
    return registry.render(SimulationExperiment(dynamics=Dynamics(**MODEL), network={"number_of_nodes": 1}), fmt)


@pytest.mark.parametrize(("fmt", "tanh"), [("rateml", "tanh("), ("rateml-cuda", "tanhf(")])
def test_an_equation_reads_the_models_names_and_functions(fmt, tanh):
    code = _render(fmt)
    assert "1j" not in code and "gain(" not in code
    assert re.search(r"\bI\b", code) and tanh in code


def test_no_fraction_in_the_kernel_is_an_integer_division():
    code = _render("rateml-cuda")
    assert "1.0f / 2.0f" in code
    assert not re.search(r"(?<![\w.])\d+ ?/ ?\d+(?![\w.])", code)


def test_the_numba_right_hand_side_has_the_models_value():
    line = next(line for line in _render("rateml").splitlines() if line.strip().startswith("dx[0] ="))
    scope = {"x": 0.3, "drive": 1.0, "gamma": 2.0, "tanh": tanh}
    assert eval(line.split("=", 1)[1], scope) == pytest.approx(1.0 - 0.3**3 / 3 + tanh(0.6))

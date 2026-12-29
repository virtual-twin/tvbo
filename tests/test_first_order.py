"""`first_order` turns ModelingToolkit.jl's first-order lowering back into the kind of system it was given.

`_compiled_equations` runs Julia, so the tests that need none hand it the equations it returns for a second-order oscillator, one per state and one for the auxiliary ``x_t`` that stands for ``dx/dt``.
"""

import pytest
import sympy as sp

from tvbo import Dynamics, SimulationExperiment
from tvbo.run.analysis import first_order as lowering
from tvbo.run.analysis.first_order import first_order

OSCILLATOR = Dynamics.from_string(
    """
name: Oscillator
parameters:
  w: {value: 2.0}
state_variables:
  x:
    initial_value: 1.0
    derivative_initial_value: 0.5
    equation_order: 2
    equation: {lhs: "Derivative(x, t, 2)", rhs: "-w**2*x"}
"""
)


@pytest.fixture
def compiled(monkeypatch):
    x, x_t, w = sp.symbols("x x_t w")
    monkeypatch.setattr(lowering, "_compiled_equations", lambda experiment: {"x": x_t, "x_t": -(w**2) * x})


def test_a_second_order_model_is_a_first_order_one_with_its_auxiliary(compiled):
    lowered = first_order(OSCILLATOR)
    assert lowered.name == "Oscillator_FirstOrder"
    assert set(lowered.state_variables) == {"x", "x_t"}
    assert {sv.equation_order for sv in lowered.state_variables.values()} == {1}
    aux = lowered.state_variables["x_t"]
    assert aux.name == "x_t" and aux.equation.rhs == "-w**2*x" and aux.initial_value == 0.5
    assert lowered.state_variables["x"].equation.lhs == "Derivative(x, t)"


def test_lowering_leaves_the_original_model_unchanged(compiled):
    first_order(OSCILLATOR)
    assert set(OSCILLATOR.state_variables) == {"x"} and OSCILLATOR.state_variables["x"].equation_order == 2


def test_lowering_an_experiment_returns_the_experiment_with_its_model_lowered(compiled):
    experiment = SimulationExperiment(dynamics=OSCILLATOR, label="oscillator run")
    lowered = first_order(experiment)
    assert isinstance(lowered, SimulationExperiment)
    assert set(lowered.dynamics.state_variables) == {"x", "x_t"} and lowered.model == "Oscillator_FirstOrder"
    assert lowered.label == "oscillator run" and experiment.dynamics is OSCILLATOR and experiment.model == "Oscillator"


def test_a_compiled_equation_is_read_from_the_text_julia_prints():
    state, rhs = lowering._equation(
        "Differential(t, 1)(xˍt(t))", "-(w^2)*x(t) - 2xˍt(t) + 1.5e-3(x(t) + w)", ["x(t)", "xˍt(t)"], ["w"]
    )
    x, x_t, w = sp.symbols("x x_t w")
    assert state == "x_t" and sp.simplify(rhs - (-(w**2) * x - 2 * x_t + 1.5e-3 * (x + w))) == 0


@pytest.mark.julia
@pytest.mark.backend_julia
def test_modelingtoolkit_lowers_the_oscillator():
    lowered = first_order(OSCILLATOR)
    x, x_t, w = sp.symbols("x x_t w")
    rhs = {name: sp.sympify(str(sv.equation.rhs)) for name, sv in lowered.state_variables.items()}
    assert rhs["x"] == x_t and sp.simplify(rhs["x_t"] + w**2 * x) == 0

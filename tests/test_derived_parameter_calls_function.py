"""A derived parameter may call a function of its model: the backends that integrate in Python define the model's functions ahead of the derived parameters."""

import numpy as np
import pytest

from tvbo import SimulationStudy

RECIPE = """
title: A study whose model derives a parameter through a function
label: Dose
key: Dose2020
experiments:
  - id: 1
    label: baseline
    dynamics:
      name: Relaxation
      state_variables:
        x:
          equation: {rhs: "-rate * x"}
          initial_value: 0.1
      parameters:
        rate_0: {value: 2.0}
        fall: {value: 0.5}
        dose: {value: 0.3}
        steepness: {value: 10.0}
        midpoint: {value: 0.5}
      derived_parameters:
        rate:
          equation: {rhs: "rate_0 - fall*(sigma(dose) - sigma(0))/(sigma(1) - sigma(0))"}
      functions:
        sigma:
          arguments: [d]
          equation: {rhs: "1/(1 + exp(-steepness*(d - midpoint)))"}
    integration:
      method: Heun
      duration: 1.0
      step_size: 0.001
"""


def _sigma(dose):
    return 1 / (1 + np.exp(-10.0 * (dose - 0.5)))


RATE = 2.0 - 0.5 * (_sigma(0.3) - _sigma(0)) / (_sigma(1) - _sigma(0))


def _last_value(recipe, backend, tmp_path):
    path = tmp_path / "Dose.yaml"
    path.write_text(recipe)
    result = SimulationStudy.from_file(str(path)).get_experiment(1).run(backend)
    return float(np.ravel(np.asarray(result.integration.data))[-1])


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("tvboptim", marks=pytest.mark.backend_tvboptim),
        pytest.param("jax", marks=pytest.mark.backend_jax),
        pytest.param("tvb", marks=pytest.mark.backend_tvb),
        pytest.param("numpy", marks=pytest.mark.backend_core),
    ],
)
def test_a_derived_parameter_that_calls_a_function_decays_at_the_rate_it_states(backend, tmp_path):
    assert _last_value(RECIPE, backend, tmp_path) == pytest.approx(0.1 * np.exp(-RATE), rel=1e-5)


@pytest.mark.backend_jax
def test_a_called_function_keeps_the_default_of_its_argument(tmp_path):
    recipe = RECIPE.replace("arguments: [d]", "arguments: {d: {}, gain: {value: 1.0}}")
    recipe = recipe.replace('"1/(1 + exp', '"gain/(1 + exp')
    assert _last_value(recipe, "jax", tmp_path) == pytest.approx(0.1 * np.exp(-RATE), rel=1e-5)


def test_a_derived_parameter_follows_the_one_its_function_reads(tmp_path):
    path = tmp_path / "Dose.yaml"
    shifted = '        shifted:\n          equation: {rhs: "midpoint"}\n      functions:'
    path.write_text(RECIPE.replace("(d - midpoint)", "(d - shifted)").replace("      functions:", shifted))
    model = SimulationStudy.from_file(str(path)).get_experiment(1).dynamics
    assert list(model.in_dependency_order("derived_parameters")) == ["shifted", "rate"]


def test_a_function_without_arguments_is_among_those_a_derived_parameter_calls(tmp_path):
    from tvbo.specify.equations.inlining import called_functions

    path = tmp_path / "Dose.yaml"
    constant = '      functions:\n        one:\n          equation: {rhs: "1.0"}\n'
    path.write_text(RECIPE.replace("      functions:\n", constant).replace("rate_0 - fall", "rate_0*one() - fall"))
    model = SimulationStudy.from_file(str(path)).get_experiment(1).dynamics
    assert [function.name for function in called_functions(model, model.derived_parameters)] == ["one", "sigma"]

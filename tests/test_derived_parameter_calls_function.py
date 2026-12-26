"""A derived parameter may call a function of its model: the backends that integrate in Python compute the parameter with the function's body inlined."""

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
    path = tmp_path / "Dose.yaml"
    path.write_text(RECIPE)
    result = SimulationStudy.from_file(str(path)).get_experiment(1).run(backend)
    last = float(np.ravel(np.asarray(result.integration.data))[-1])
    assert last == pytest.approx(0.1 * np.exp(-RATE), rel=1e-5)


def test_a_derived_parameter_follows_the_one_its_function_reads(tmp_path):
    path = tmp_path / "Dose.yaml"
    shifted = '        shifted:\n          equation: {rhs: "midpoint"}\n      functions:'
    path.write_text(RECIPE.replace("(d - midpoint)", "(d - shifted)").replace("      functions:", shifted))
    model = SimulationStudy.from_file(str(path)).get_experiment(1).dynamics
    assert list(model.in_dependency_order("derived_parameters")) == ["shifted", "rate"]

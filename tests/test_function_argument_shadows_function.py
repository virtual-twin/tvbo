"""Inside a function's body its own arguments are the values it is called with, even where another function of the experiment shares an argument's name; the other functions it calls stay calls."""

import numpy as np
import pytest

from tvbo import Function, SimulationExperiment

FC_PRED = [0.2, 0.4, 0.1, 0.9]
FC_TARGET = [0.3, 0.1, 0.2, 0.7]
ACTIVITY = [0.21, 0.3, 0.27, 0.22]

LOSS = """
  loss_activity:
    equation: {rhs: "sqrt(mean((fc_pred - fc_target)**2)) + mean((mean_activity - target_activity)**2)"}
    arguments: {fc_pred: {}, fc_target: {}, mean_activity: {}, target_activity: {value: 0.25}}
"""

SPEC = f"""
id: 1
dynamics:
  name: Hold
  parameters: {{c: {{value: 0.0}}}}
  state_variables: {{x: {{initial_value: 2.0, equation: {{rhs: "-c * x"}}}}}}
  output: [x]
network: {{number_of_nodes: 4, nodes: [{{id: 0}}, {{id: 1}}, {{id: 2}}, {{id: 3}}], edges: []}}
integration: {{method: euler, step_size: 1.0, duration: 4.0, transient_time: 0.0, unit: ms}}
execution: {{random_seed: 0, precision: float64}}
functions:
  mean_activity:
    equation: {{rhs: "mean(y)"}}
    arguments: {{y: {{}}}}
{LOSS}
observations:
  loss:
    pipeline:
      - function: loss_activity
        arguments: {{fc_pred: {{value: {FC_PRED}}}, fc_target: {{value: {FC_TARGET}}}, mean_activity: {{value: {ACTIVITY}}}}}
"""


def _want():
    pred, target, activity = map(np.asarray, (FC_PRED, FC_TARGET, ACTIVITY))
    return np.sqrt(np.mean((pred - target) ** 2)) + np.mean((activity - 0.25) ** 2)


@pytest.mark.backend_tvboptim
def test_an_argument_named_like_another_function_of_the_experiment_is_the_value_passed(observation_values):
    pytest.importorskip("tvboptim")
    exp = SimulationExperiment.from_string(SPEC)
    got = observation_values(exp.run("tvboptim", quiet=True).observations.loss)
    np.testing.assert_allclose(float(np.asarray(got)), _want(), rtol=1e-12)


def test_the_other_functions_a_body_calls_stay_calls():
    """`rmse` is called and `mean_activity` read, though both are names of functions the body is rendered beside."""
    loss = Function.from_string(
        "name: loss_activity\n"
        "equation: {rhs: 'rmse(fc_pred, fc_target) + mean((mean_activity - target_activity)**2)'}\n"
        "arguments: {fc_pred: {}, fc_target: {}, mean_activity: {}, target_activity: {value: 0.25}}"
    )
    names = {"rmse": "rmse", "mean_activity": "mean_activity", "loss_activity": "loss_activity"}
    rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))  # noqa: E731
    call = loss.to_callable(format="numpy", user_functions=names, namespace={"rmse": rmse})
    got = call(np.asarray(FC_PRED), np.asarray(FC_TARGET), np.asarray(ACTIVITY))
    np.testing.assert_allclose(float(got), _want(), rtol=1e-12)


def test_an_argument_the_body_calls_is_called():
    """`kernel(x)` calls the argument `kernel` the function is passed, though a function of that name is rendered beside it, while `mean_activity` beside it is read as the value passed."""
    shaped = Function.from_string(
        "name: shaped\nequation: {rhs: 'kernel(x) + mean_activity'}\narguments: {kernel: {}, x: {}, mean_activity: {}}"
    )
    call = shaped.to_callable(format="numpy", user_functions={"kernel": "kernel", "mean_activity": "mean_activity"})
    assert call(np.square, 3.0, 0.5) == 9.5

"""Inside a function's body its own arguments are the values it is called with, even where another function of the experiment shares an argument's name; the other functions it calls stay calls."""

import numpy as np
import pytest

from tvbo import Function, SimulationExperiment

from .hold_experiment import hold_experiment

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


BODY = "mean((mean_activity - target)**2)"
SHADOWED = {"mean_activity": "mean_activity"}
WANT = np.mean((np.asarray(ACTIVITY) - 0.25) ** 2)


def _shadowing(cls=Function):
    return cls(name="spread", equation={"rhs": BODY}, arguments={"mean_activity": {}, "target": {}})


def _executed(code: str, name: str):
    namespace = {"np": np}
    exec(code, namespace)
    return namespace[name]


def _loss_function():
    from tvbo.specify.datamodel import LossFunction

    return _shadowing(LossFunction).to_callable(format="numpy", inner_func_names=["mean_activity"])


def _indexed_function():
    from tvbo.generate.printing.functions import generate_indexed_function

    return _executed(generate_indexed_function(_shadowing(), format="numpy", user_functions=SHADOWED), "spread")


def _inline_function():
    from tvbo.generate.printing.functions import generate_inline_function

    return eval(generate_inline_function(_shadowing(), format="numpy", user_functions=SHADOWED), {"np": np})


def _function_body_only():
    from tvbo.generate.templates import lookup

    body = lookup.get_template("function-def.mako").get_def("function_body_only")
    code = body.render(func=_shadowing(), format="numpy", user_functions=SHADOWED).strip()
    return lambda mean_activity, target: eval(code, {"np": np, "mean_activity": mean_activity, "target": target})


@pytest.mark.parametrize(
    "rendered",
    [_loss_function, _indexed_function, _inline_function, _function_body_only],
    ids=["loss-function", "indexed-function", "inline-function", "function-body-only"],
)
def test_every_function_renderer_reads_an_argument_named_like_another_function_as_the_value_passed(rendered):
    """A body reading its argument `mean_activity`, rendered beside a function of that name, computes on the value it is passed, whichever renderer prints it."""
    assert rendered()(np.asarray(ACTIVITY), 0.25) == pytest.approx(WANT, rel=1e-12)


def test_a_name_given_as_a_parameter_and_a_function_is_the_function_only_where_it_is_called():
    from sympy import Symbol
    from sympy.core.function import AppliedUndef

    from tvbo.specify.equations.expression import parse_eq

    read = parse_eq("mean_activity - target", parameters=["mean_activity", "target"], functions=["mean_activity"])
    called = parse_eq("kernel(x)", parameters=["kernel", "x"], functions=["kernel"])
    assert read == Symbol("mean_activity") - Symbol("target")
    assert isinstance(called, AppliedUndef) and called.func.__name__ == "kernel"


@pytest.mark.parametrize(
    "expression, calls",
    [
        ("x.mean(axis=0) * mean", set()),
        ("kernel(x) + kernel", {"kernel"}),
        ("mean (x)", {"mean"}),
        ("2 kernel(x)", {"kernel"}),
    ],
    ids=["method", "call", "spaced-call", "not-python"],
)
def test_the_names_an_expression_calls_are_its_calls_of_a_name_and_no_method(expression, calls):
    """A method `x.mean` calls no function `mean`; text that is not Python syntax is read by its applied names."""
    from tvbo.specify.equations.expression import called_names

    assert called_names(expression) == calls


STEP_FUNCTIONS = """
mean_activity:
  equation: {rhs: "mean(y)"}
  arguments: {y: {}}
"""

STEP_OBSERVATIONS = """
spread:
  source: [x]
  pipeline:
    - name: level
      equation: {rhs: "mean_activity(x)"}
    - name: dev
      equation: {rhs: "mean((mean_activity - target)**2)"}
      arguments: {mean_activity: {value: level}, target: {value: 0.25}}
"""


@pytest.mark.backend_tvboptim
def test_an_equation_step_reads_an_argument_named_like_a_function_as_the_value_it_binds(observation_values):
    """An observation's equation step binds its arguments before printing (`equation_step_code`), so `mean_activity` there is the earlier step `level`, not the function of that name."""
    pytest.importorskip("tvboptim")
    got = observation_values(
        hold_experiment(STEP_FUNCTIONS, STEP_OBSERVATIONS).run("tvboptim", quiet=True).observations.spread
    )
    np.testing.assert_allclose(float(np.asarray(got)), (2.0 - 0.25) ** 2, rtol=1e-12)


MODEL_FUNCTIONS = """
id: 1
dynamics:
  name: Hold
  parameters: {c: {value: 0.5}}
  functions:
    gain: {equation: {rhs: "2 * y"}, arguments: {y: {}}}
    drive: {equation: {rhs: "gain * x"}, arguments: {gain: {}, x: {}}}
  state_variables: {x: {initial_value: 2.0, equation: {rhs: "-c * drive(c, x) + gain(x)"}}}
  output: [x]
network: {number_of_nodes: 2, nodes: [{id: 0}, {id: 1}], edges: []}
integration: {method: euler, step_size: 1.0, duration: 4.0, transient_time: 0.0, unit: ms}
execution: {random_seed: 0, precision: float64}
"""


@pytest.mark.parametrize("backend", ["tvb", "tvboptim"])
def test_a_model_function_reads_an_argument_named_like_another_model_function_as_the_value_passed(backend):
    """The model's own renderers (`render_func`, `render_func_cse`) parse a body in its function's scope, where its arguments shadow the model's functions."""
    code = SimulationExperiment.from_string(MODEL_FUNCTIONS).render_code(backend)
    assert "def drive(gain, x):" in code and "return gain * x" in code

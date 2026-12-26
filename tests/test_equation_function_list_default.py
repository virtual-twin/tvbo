"""An equation function's argument declared with a list value is handed to the equation as an array of the backend, since an equation computes on its arguments as arrays; a function whose body is its own code receives the list as declared."""

import numpy as np
import pytest

from tvbo import Function

jax = pytest.importorskip("jax")

TARGET = [8.9, 7.6, 7.9, 10.7]
DATA = np.array([9.1, 7.2, 8.4, 10.1])


def _function(body):
    return Function.from_string(f"name: corr\n{body}\narguments: {{data: {{}}, target: {{value: {TARGET}}}}}")


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
def test_a_list_default_is_an_array_the_equation_computes_on(fmt):
    got = _function("equation: {rhs: 'pearson(data, target)'}").to_callable(format=fmt)(DATA)
    np.testing.assert_allclose(float(got), np.corrcoef(DATA, TARGET)[0, 1], rtol=1e-6)


def test_a_function_written_as_code_receives_the_list_as_declared():
    code = _function("source_code: 'len(target)'").render_code("jax")
    assert f"target={TARGET}" in code


def test_a_pipeline_step_hands_a_list_value_to_the_equation_as_an_array(observation_values):
    """The value a pipeline step passes for the argument is the list, rendered at the call as an array as the default is."""
    pytest.importorskip("tvboptim")
    from tvbo import SimulationExperiment

    exp = SimulationExperiment.from_string(f"""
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
  corr:
    equation: {{rhs: "pearson(data, target)"}}
    arguments: {{data: {{}}, target: {{value: {TARGET}}}}}
observations:
  agreement:
    pipeline:
      - function: corr
        arguments: {{data: {{value: {DATA.tolist()}}}}}
""")
    got = observation_values(exp.run("tvboptim", quiet=True).observations.agreement)
    np.testing.assert_allclose(float(np.asarray(got)), np.corrcoef(DATA, TARGET)[0, 1], rtol=1e-12)


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
def test_a_list_of_labels_stays_a_list(fmt):
    """Only numbers make an array; a list of labels, which no array of the backend holds, reaches the equation as the list it is."""
    fn = Function.from_string(
        "name: scaled\nequation: {rhs: '2 * data'}\narguments: {data: {}, labels: {value: [L.LOG, R.LOG]}}"
    ).to_callable(format=fmt)
    np.testing.assert_array_equal(np.asarray(fn(DATA)), 2 * DATA)


def test_a_default_is_rendered_for_jax_by_the_one_rule_function_definitions_use():
    from tvbo.generate.backends.tvboptim.utils import render_jax_default

    assert render_jax_default([1.0, 2.5]) == "jnp.array([1.0, 2.5])"
    assert render_jax_default(np.array([[1, 2], [3, 4]])) == "jnp.array([[1, 2], [3, 4]])"
    assert render_jax_default(["L.LOG", "R.LOG"]) == "['L.LOG', 'R.LOG']"
    assert render_jax_default(0.5) == "0.5"

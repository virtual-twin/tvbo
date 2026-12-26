"""A derived observation's callable stages take their arguments as declared (G15).

A number, boolean or list is handed to the callable as that Python value. A stage whose arguments give its input, by naming an observation or an earlier stage's output or under a conventional input name, is not handed the input positionally as well. An argument value is a literal or a name, so one written as an expression over the pipeline's names, ``fcd[upper]``, is refused instead of reaching the callable as a string. The case is the FCD histogram of Pille et al. 2026, Fig. S2: ``jnp.histogram`` over a matrix's upper triangle with ``range=(-1, 1)`` and ``density=True``.
"""

import ast

import numpy as np
import pytest

pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment

pytestmark = [pytest.mark.backend_tvboptim, pytest.mark.usefixtures("jax_float64")]

_DYNAMICS = """
id: 1
dynamics:
  name: Rotor
  parameters:
    w: {value: 0.0628}
  state_variables:
    x: {initial_value: 1.0, equation: {rhs: "w * y"}}
    y: {initial_value: 0.0, equation: {rhs: "-w * x"}}
  output: [x]
integration: {method: rk4, step_size: 1.0, duration: 400.0, transient_time: 0.0, unit: ms}
execution: {random_seed: 0, precision: float64}
observations:
  x_trace: {source: [x], aggregation: none}
"""

_SPEC = (
    _DYNAMICS
    + """
  x_hist:
    source: [x_trace]
    pipeline:
      - callable: {module: jax.numpy, name: histogram}
        output: counts, edges
        arguments: {a: {value: x_trace}, bins: {value: 10}, range: {value: [-1.0, 1.0]}, density: {value: true}}
  magnitude_hist:
    source: [x_trace]
    pipeline:
      - callable: {module: jax.numpy, name: abs}
        output: magnitude
      - callable: {module: jax.numpy, name: histogram}
        output: counts, edges
        arguments: {a: {value: magnitude}, bins: {value: 8}, range: {value: [0.0, 1.0]}, density: {value: true}}
"""
)


@pytest.fixture(scope="module")
def observed():
    return SimulationExperiment.from_string(_SPEC).run("tvboptim", quiet=True).observations


def test_a_list_argument_is_handed_over_as_a_list(observed, observation_values):
    want, _ = np.histogram(observation_values(observed.x_trace), bins=10, range=(-1.0, 1.0), density=True)
    np.testing.assert_allclose(observation_values(observed.x_hist), want, rtol=1e-12)


def test_a_later_stage_binding_its_input_by_keyword_takes_it_once(observed, observation_values):
    want, _ = np.histogram(np.abs(observation_values(observed.x_trace)), bins=8, range=(0.0, 1.0), density=True)
    np.testing.assert_allclose(observation_values(observed.magnitude_hist), want, rtol=1e-12)
    calls = [
        node
        for node in ast.walk(ast.parse(SimulationExperiment.from_string(_SPEC).render_code("tvboptim")))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "jax.numpy.histogram"
    ]
    assert len(calls) == 2 and not any(call.args for call in calls)


def test_an_argument_written_as_an_expression_is_refused():
    spec = (
        _DYNAMICS
        + """
  upper_hist:
    source: [x_trace]
    pipeline:
      - callable: {module: jax.numpy, name: nonzero}
        output: kept
        arguments: {a: {value: x_trace}}
      - callable: {module: jax.numpy, name: histogram}
        arguments: {a: {value: "x_trace[kept]"}, bins: {value: 10}}
"""
    )
    with pytest.raises(
        ValueError,
        match=r"Observation 'upper_hist': argument 'a' is the expression 'x_trace\[kept\]' over \['kept', 'x_trace'\]",
    ):
        SimulationExperiment.from_string(spec).render_code("tvboptim")


@pytest.mark.parametrize("value", ["results/fc.csv", "bold-fc", "fc", "fc.data", "not python at all"])
def test_a_string_that_only_parses_as_python_is_a_literal(value):
    from tvbo.generate.backends.tvboptim.utils import refuse_argument_expression

    refuse_argument_expression("Observation 'o'", "label", value, {"fc", "bold"})


@pytest.mark.parametrize("value", ["fc[bold]", "abs(fc)", "bold - fc[0]"])
def test_a_string_that_subscripts_or_calls_a_bound_name_is_refused(value):
    from tvbo.generate.backends.tvboptim.utils import refuse_argument_expression

    with pytest.raises(ValueError, match="is the expression"):
        refuse_argument_expression("Observation 'o'", "label", value, {"fc", "bold"})

"""A sampling step's stride declared as a literal is the stride the jax backend applies, as tvboptim applies it, and only a stride left undeclared is resolved from the observation's period; a step whose `input` names a function step reads that step's result."""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment

pytestmark = pytest.mark.backend_jax


def _spec(step: str, period: str = "", extra: str = "") -> str:
    """A two-node rotor whose observation subsamples by a `subsample` function declared as the curated records declare it, its stride argument given as *step*, followed by the pipeline steps *extra*."""
    return f"""
id: 1
dynamics:
  name: Rotor
  parameters:
    w: {{value: 0.0628}}
  state_variables:
    x: {{initial_value: 1.0, equation: {{rhs: "w * y"}}}}
    y: {{initial_value: 0.0, equation: {{rhs: "-w * x"}}}}
  output: [x]
network: {{number_of_nodes: 2, nodes: [{{id: 0}}, {{id: 1}}], edges: []}}
integration: {{method: rk4, step_size: 1.0, duration: 100.0, transient_time: 0.0, unit: ms}}
execution: {{random_seed: 0, precision: float64}}
functions:
  subsample:
    name: subsample
    equation: {{rhs: "subsample(data, 0, step)"}}
    apply_on_dimension: time
    arguments:
      data: {{}}
      step: {step}
observations:
  decimated:{period}
    pipeline:
      - function: subsample
        arguments:
          data: {{value: integration.result}}{extra}
"""


DECLARED = "{value: 10}"


def _values(exp, backend, observation_values):
    return np.asarray(observation_values(exp.run(backend, quiet=True).observations.decimated))


def test_a_declared_stride_is_applied_as_tvboptim_applies_it(observation_values):
    """The jax run keeps the declared output `x` and the tvboptim run every state variable of the integration result, so `x` is compared."""
    exp = SimulationExperiment.from_string(_spec(DECLARED))
    jax_values = _values(exp, "jax", observation_values)
    assert jax_values.shape == (10, 2)
    np.testing.assert_allclose(jax_values, _values(exp, "tvboptim", observation_values)[:, 0], rtol=1e-12, atol=1e-15)


def test_a_declared_stride_needs_no_period():
    code = SimulationExperiment.from_string(_spec(DECLARED)).render_code("jax")
    assert "step=10" in code


def test_an_undeclared_stride_is_resolved_from_the_period():
    code = SimulationExperiment.from_string(_spec("{}", period="\n    period: 5.0")).render_code("jax")
    assert "step=5" in code


def test_an_undeclared_stride_without_a_period_is_refused():
    with pytest.raises(
        ValueError, match=r"'subsample' needs a sampling stride, but the observation declares no output period"
    ):
        SimulationExperiment.from_string(_spec("{}")).render_code("jax")


def test_a_step_reading_a_function_step_without_an_output_reads_that_step(observation_values):
    """A step whose `input` names a function step that declares no `output` reads that step's result, as JR_MEG's `psd` reads its `subsample`."""
    steps = '\n      - name: doubled\n        input: subsample\n        equation: {rhs: "2 * X"}\n      - name: halved\n        input: subsample\n        equation: {rhs: "X / 2"}'
    exp = SimulationExperiment.from_string(_spec("{}", period="\n    period: 10.0", extra=steps))
    halved = _values(exp, "jax", observation_values)
    reference = _values(SimulationExperiment.from_string(_spec(DECLARED)), "jax", observation_values)
    np.testing.assert_allclose(halved, reference / 2, rtol=1e-12, atol=1e-15)

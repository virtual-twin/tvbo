"""A monitor step's argument that names another observation is called with that observation's value, as its own monitor computes it, on the axes the axis follower gives the argument."""

import re

import numpy as np
import pytest

from .hold_experiment import hold_experiment

FUNCTIONS = {
    "shift": {"equation": {"rhs": "a + 1"}, "arguments": {"a": {}}},
    "total": {"callable": {"module": "jax.numpy", "name": "sum"}, "arguments": {"a": {}, "axis": {}}},
}

DOUBLED_OBSERVATION = {"source": ["x"], "pipeline": [{"name": "twice", "equation": {"rhs": "2 * sum_axis(x, time)"}}]}
"""The observation `doubled`, which the step under test reads."""

DOUBLED = 2 * 4 * 2.0
"""`doubled`: twice the sum over the four samples of a trajectory held at 2."""

STEPS = {
    "equation-function": ({"function": "shift", "arguments": {"a": {"value": "doubled"}}}, np.full((1, 4), DOUBLED + 1)),
    "callable": ({"function": "total", "arguments": {"a": {"value": "doubled"}, "axis": {"value": 0}}}, np.full(4, DOUBLED)),
}


def _experiment(step):
    reads = {"source": ["x"], "pipeline": [STEPS[step][0]]}
    return hold_experiment(FUNCTIONS, {"doubled": DOUBLED_OBSERVATION, "reads": reads})


@pytest.mark.parametrize("step", STEPS)
def test_the_step_is_called_with_the_value_the_other_observations_monitor_computes(step):
    code = _experiment(step).render_code("tvboptim")
    assert "_doubled_result = self._doubled_monitor(result)" in code
    assert "a=_obs_data(_doubled_result)" in code


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("step", STEPS)
def test_a_run_computes_the_step_on_the_other_observations_value(step):
    pytest.importorskip("tvboptim")
    got = _experiment(step).run("tvboptim", quiet=True).observations.reads
    np.testing.assert_allclose(np.asarray(getattr(got, "data", got)), STEPS[step][1])


CYCLES = {"itself": {"selfie": "selfie"}, "each-other": {"ping": "pong", "pong": "ping"}}


@pytest.mark.parametrize("reads", CYCLES.values(), ids=list(CYCLES))
def test_observations_whose_steps_read_one_another_in_a_ring_are_refused_by_name(reads):
    """Each monitor builds the monitors of the observations it reads, so a ring of them, one reading itself included, would build itself without end."""
    observations = {
        name: {"source": ["x"], "pipeline": [{"function": "shift", "arguments": {"a": {"value": other}}}]}
        for name, other in reads.items()
    }
    ring = " -> ".join(repr(name) for name in [*reads, next(iter(reads))])
    with pytest.raises(ValueError, match=re.escape(ring)):
        hold_experiment(FUNCTIONS, observations).render_code("tvboptim")

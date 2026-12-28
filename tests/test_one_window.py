"""Every backend opens its settle a whole number of steps before the measured window, whose first sample is one step after `t = 0`, and reads the time an expression is evaluated at."""

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.specify.datamodel import Integrator

SPEC = """
label: A settle between two steps
dynamics:
  name: Driven
  state_variables:
    x: {equation: {rhs: "-x + t"}, initial_value: 1.0}
  derived_variables:
    y: {equation: {rhs: "x - t"}}
  output: [x, y]
network: {number_of_nodes: %d}
integration: {method: heun, step_size: 0.125, duration: 1.0, transient_time: 0.3}
execution: {precision: float64}
"""
BACKENDS = [
    pytest.param("jax", marks=pytest.mark.backend_jax),
    pytest.param("tvboptim", marks=pytest.mark.backend_tvboptim),
    "python",
    pytest.param("julia", marks=[pytest.mark.julia, pytest.mark.backend_julia_diffeq]),
    pytest.param("modelingtoolkit", marks=[pytest.mark.julia, pytest.mark.backend_mtk]),
]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_settle_between_two_steps_leaves_the_samples_on_the_grid(backend):
    data = SimulationExperiment.from_string(SPEC % 1).run(backend).integration.data
    np.testing.assert_allclose(data.time, 0.125 * np.arange(1, 9), atol=1e-12)


def test_the_graph_runner_opens_on_the_same_grid():
    data = (
        SimulationExperiment.from_string(SPEC.replace("transient", "coupling_evaluation: per_step, transient") % 2)
        .run("python")
        .integration.data
    )
    np.testing.assert_allclose(data.time, 0.125 * np.arange(1, 9), atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS[:2])
def test_a_recorded_derived_variable_reads_the_time_of_its_sample(backend):
    data = SimulationExperiment.from_string(SPEC % 1).run(backend).integration.data
    x, y = (np.ravel(data.sel(variable=name)) for name in ("x", "y"))
    np.testing.assert_allclose(y, x - data.time.values, atol=1e-12)


def test_the_stages_of_a_scheme_stand_where_its_weights_place_them():
    assert Integrator(method="RungeKutta4thOrder").enrich().stage_times() == {"X1": 0.5, "X2": 0.5, "X3": 1.0}
    chained = Integrator(
        method="Chained",
        intermediate_expressions={
            "X1": {"name": "X1", "equation": {"rhs": "X + dt/2 * dX0"}},
            "X2": {"name": "X2", "equation": {"rhs": "X1 + dt/2 * dX1"}},
        },
    )
    assert chained.stage_times() == {"X1": 0.5, "X2": 1.0}

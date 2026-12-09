"""An exploration cell's analysis observations are taken where the cell's measured window is: on the state that window opens from and with the settle behind it.

Three leaky nodes that start away from rest; the first and the third drive the second through a coupling of strength G. The experiment declares a settle, so a run measures the window after it. The gradient of the second node's summed trace with respect to G depends on the state the window opens from, so the cell of a G sweep that sits at the base run's G must record the gradient the base run reports.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("tvboptim")

from tvbo.classes.experiment import SimulationExperiment

_SPEC = """
id: 1
functions:
  total:
    source_code: jnp.sum(data[:, 0, 1])
    arguments: {data: {}}
dynamics:
  name: Leak
  parameters:
    k: {value: 0.1}
  coupling_inputs:
    c: {}
  state_variables:
    x:
      equation: {rhs: -k * x + c}
      initial_value: 1.0
      coupling_variable: true
network:
  number_of_nodes: 3
  nodes:
    - {id: 0, label: r0}
    - {id: 1, label: r1}
    - {id: 2, label: r2}
  edges:
    - {source: 0, target: 1, weight: 1.0}
    - {source: 2, target: 1, weight: 0.25}
  coupling:
    c:
      parameters:
        G: {value: 0.05}
      pre_expression: {rhs: x_j}
      post_expression: {rhs: G * gx}
      incoming_states: [x]
      local_states: [x]
integration: {method: Euler, duration: 20.0, step_size: 0.1, transient_time: TRANSIENT}
execution: {precision: float64}
observations:
  trace:
    source: [x]
    aggregation: none
    record: true
  received:
    source: [x]
    pipeline:
      - output: received
        function: total
        arguments: {data: {value: trace}}
  sensitivity:
    analysis:
      type: gradient
      target: received
      wrt: [c.G]
explorations:
  sweep:
    space:
      c.G:
        domain: {lo: 0.05, hi: 0.1, n: 2}
    record: [received, sensitivity]
"""


def _values(obs, name):
    value = obs[name]
    return np.asarray(getattr(value, "data", value))


@pytest.fixture(scope="module", params=[30.0, 0.0], ids=["settled", "no settle"])
def run(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("cell")
    spec = root / "cell.yaml"
    spec.write_text(_SPEC.replace("TRANSIENT", str(request.param)))
    return SimulationExperiment.from_file(str(spec)).run(format="tvboptim", results_root=str(root))


@pytest.mark.backend_tvboptim
def test_the_cell_at_the_base_value_records_the_base_runs_observation(run):
    cells = _values(run.explorations["sweep"].observations, "received")
    np.testing.assert_allclose(cells[0], _values(run.observations, "received"), rtol=1e-9)


@pytest.mark.backend_tvboptim
def test_the_cell_at_the_base_value_records_the_base_runs_gradient(run):
    cells = _values(run.explorations["sweep"].observations, "sensitivity")
    assert cells.shape == (2,)
    np.testing.assert_allclose(cells[0], _values(run.observations, "sensitivity"), rtol=1e-9)

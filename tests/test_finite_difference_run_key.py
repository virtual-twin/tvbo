"""`seeds: run` takes a finite-difference analysis once, under the noise key the run itself holds, where a number of seeds averages the difference over keys the analysis draws for itself.

Three leaky nodes under additive noise; the first and the third drive the second, and nothing drives them, through a coupling of strength G. The second node's summed trace is linear in G, so a central difference in G under one noise realisation equals the derivative under that realisation. On the run's own key it therefore meets the automatic gradient, which is taken on that key too; averaged over other keys it does not.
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
      coupling_variable: trueNOISE
network:
  number_of_nodes: 3
  nodes:
    - {id: 0, label: r0}
    - {id: 1, label: r1}
    - {id: 2, label: r2}
  edges:
    - {source: 0, target: 1, weight: 1.0, directed: true}
    - {source: 2, target: 1, weight: 0.25, directed: true}
  coupling:
    c:
      parameters:
        G: {value: 0.05}
      pre_expression: {rhs: x_j}
      post_expression: {rhs: G * gx}
      incoming_states: [x]
      local_states: [x]
integration: {method: Euler, duration: 20.0, step_size: 0.1, transient_time: 30.0}
execution: {precision: float64, random_seed: 3}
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
  ad:
    analysis: {type: gradient, target: received, wrt: [c.G]}
  fd_run:
    analysis:
      type: finite_difference
      target: received
      wrt: [c.G]
      parameters: {delta: {value: 0.01}, seeds: {value: run}EXTRA}
  fd_drawn:
    analysis:
      type: finite_difference
      target: received
      wrt: [c.G]
      parameters: {delta: {value: 0.01}, seeds: {value: 8}}
explorations:
  sweep:
    space:
      c.G:
        domain: {lo: 0.05, hi: 0.1, n: 2}
    record: [ad, fd_run, fd_drawn]
"""
_NOISE = "\n      noise: {additive: true, parameters: {sigma: {value: 0.5}}}"


def _experiment(tmp_path, noise=_NOISE, extra=""):
    spec = tmp_path / "fd.yaml"
    spec.write_text(_SPEC.replace("NOISE", noise).replace("EXTRA", extra))
    return SimulationExperiment.from_file(str(spec))


def _values(obs, name):
    value = obs[name]
    return np.asarray(getattr(value, "data", value))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("fd")
    return _experiment(root).run(format="tvboptim", results_root=str(root))


def test_the_run_key_form_draws_no_keys(tmp_path):
    code = _experiment(tmp_path).render_code("tvboptim")
    assert "_keys_fdgrp0 = state.noise.key[None]" in code
    assert "_keys_fdgrp1 = jax.random.split(jax.random.key(0), 8)" in code


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("where", ["main run", "cells"])
def test_the_difference_on_the_runs_key_meets_the_automatic_gradient(run, where):
    obs = run.observations if where == "main run" else run.explorations["sweep"].observations
    ad, on_run_key, drawn = (_values(obs, name) for name in ("ad", "fd_run", "fd_drawn"))
    np.testing.assert_allclose(on_run_key, ad, rtol=1e-7)
    assert np.all(np.abs(drawn - ad) > 1e4 * np.abs(on_run_key - ad))
    assert np.all(np.abs(drawn - ad) > 1e-2 * np.abs(ad))


@pytest.mark.parametrize(
    ("noise", "extra", "refused"),
    [
        (_NOISE, ", seed_base: {value: 4}", r"'fd_run'.*seeds: run.*seed_base"),
        (_NOISE, ", stat: {value: sem}", r"'fd_run'.*seeds: run.*stat: sem"),
        ("", "", r"'fd_run'.*seeds: run.*no noise"),
    ],
    ids=["a seed base", "a spread", "no noise"],
)
def test_the_run_key_form_is_refused_where_it_cannot_be_honoured(tmp_path, noise, extra, refused):
    with pytest.raises(ValueError, match=refused):
        _experiment(tmp_path, noise, extra).render_code("tvboptim")

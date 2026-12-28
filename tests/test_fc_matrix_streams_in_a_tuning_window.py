"""The curated ``FCMatrix`` inside a tuning loop's sliding window, where it is streamed by the ``windowed_fc`` reducer as TVB-Optim's ``compute_fc`` is.

A pipeline step is known to the streaming-reducer registry and to the table of reduction kinds by one identity, :func:`step_identity`: ``module.name`` for a callable and the ``iri`` for a curated function. The window's own value, written as the algorithm's last window, is the function's equation rendered inline over the buffer, as the experiment template renders an equation stage.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment  # noqa: E402
from tvbo.generate.backends.tvboptim.streaming_reducers import is_windowed_reducer, lookup_streaming_reducer  # noqa: E402
from tvbo.specify.elaboration.observation_axes import step_kind  # noqa: E402
from tvbo.specify.elaboration.pipeline import step_identity

FC_MATRIX = "tvbo:functions/FCMatrix"
COMPUTE_FC = "tvboptim.observations.observation.compute_fc"

SPEC = """
id: 1
dynamics:
  name: NoisyLeak
  parameters:
    g: {value: 0.2, heterogeneous: true, shape: "(n_nodes,)"}
    tau: {value: 5.0}
  state_variables:
    x:
      initial_value: 0.0
      equation: {rhs: "(g - x) / tau"}
      coupling_variable: true
      noise: {parameters: {sigma: {value: 0.05}}}
  output: [x]
network:
  number_of_nodes: 3
  nodes: [{id: 0, label: r0}, {id: 1, label: r1}, {id: 2, label: r2}]
  edges: []
integration: {method: euler, step_size: 0.5, duration: 20.0, unit: ms, noise: {parameters: {sigma: {value: 0.05}}}}
observations:
  level: {source: [x], aggregation: mean}
  fc_window:
    source: [level]
    dims: [node_i, node_j]
    pipeline:
STEP
execution: {random_seed: 0, precision: float64}
algorithms:
  tune:
    objective: {type: activity_target, target_variable: x, target_value: 0.5}
    observations: [level, fc_window]
    update_rules:
      - name: g_update
        target_parameter: {name: g}
        equation: {rhs: "g - eta * (level - 0.5)"}
    hyperparameters:
      - {name: eta, value: 0.05}
      - {name: window_size, value: 6}
    n_iterations: 9
    simulation_period: 4.0
"""
"""Three uncoupled noisy nodes relaxing to their own g, whose per-period levels over a window of six correlate into a full matrix."""

STEPS = {
    "callable": "      - callable: {name: compute_fc, module: tvboptim.observations.observation}\n        arguments: {timeseries: {value: level}, skip_t: {value: 0}}",
    "curated": f"      - iri: {FC_MATRIX}\n        arguments: {{timeseries: {{value: level}}, skip_t: {{value: 0}}}}",
}


def _experiment(step):
    return SimulationExperiment.from_string(SPEC.replace("STEP", step))


def _window_fc(buffer):
    """The zero-diagonal correlation of a window buffer's node series."""
    fc = np.corrcoef(np.asarray(buffer)[:, 0, :].T)
    np.fill_diagonal(fc, 0.0)
    return fc


def test_fc_matrix_is_registered_with_the_reducer_compute_fc_streams_through():
    spec = lookup_streaming_reducer("tvboptim", FC_MATRIX)
    assert spec is not None and spec is lookup_streaming_reducer("tvboptim", COMPUTE_FC)
    assert is_windowed_reducer(FC_MATRIX)


def test_a_step_is_known_by_its_callable_else_by_the_curated_function_it_names():
    exp = _experiment(STEPS["curated"])
    curated = exp.observations["fc_window"].pipeline[0]
    callable_step = _experiment(STEPS["callable"]).observations["fc_window"].pipeline[0]
    assert step_identity(curated) == FC_MATRIX
    assert step_identity(callable_step) == COMPUTE_FC
    assert step_kind(curated) == step_kind(callable_step) == "comoment"


def test_the_curated_window_streams_and_its_last_window_is_the_equation_over_the_buffer():
    code = _experiment(STEPS["curated"]).render("tvboptim")
    assert "tvboptim.observations.observation" not in code
    assert "fc_window = _fc_window_reducer.emit(" in code
    tune = _experiment(STEPS["curated"]).run("tvboptim", quiet=True).algorithms["tune"]
    np.testing.assert_allclose(np.asarray(tune.last_window.fc_window), _window_fc(tune.level_buffer), rtol=0, atol=1e-12)


def test_the_streamed_window_equals_the_equation_recomputed_over_the_same_buffer(monkeypatch):
    """The streamed run and the run with streaming switched off see the same buffers, so their per-iteration window scores are the reducer's ``emit`` and the equation over one window."""
    streamed = _experiment(STEPS["curated"]).run("tvboptim", quiet=True).algorithms["tune"]
    monkeypatch.setenv("TVBO_STREAMING_REDUCERS", "0")
    recomputed = _experiment(STEPS["curated"]).run("tvboptim", quiet=True).algorithms["tune"]
    np.testing.assert_array_equal(np.asarray(streamed.level_buffer), np.asarray(recomputed.level_buffer))
    np.testing.assert_allclose(
        np.asarray(streamed.history.fc_window), np.asarray(recomputed.history.fc_window), rtol=0, atol=1e-12
    )
    assert np.abs(np.asarray(streamed.history.fc_window)).max() > 0.01, (
        "the windows must hold signal for the comparison to mean anything"
    )


def test_the_curated_window_scores_as_compute_fc_does():
    curated = _experiment(STEPS["curated"]).run("tvboptim", quiet=True).algorithms["tune"]
    library = _experiment(STEPS["callable"]).run("tvboptim", quiet=True).algorithms["tune"]
    np.testing.assert_allclose(
        np.asarray(curated.history.fc_window), np.asarray(library.history.fc_window), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(curated.last_window.fc_window), np.asarray(library.last_window.fc_window), rtol=0, atol=1e-12
    )


def test_a_window_step_that_is_neither_a_callable_nor_an_equation_is_refused_by_name():
    spec = SPEC.replace("STEP", "      - function: window_fc\n        arguments: {data: {value: level}}").replace(
        "execution:",
        'functions:\n  window_fc:\n    equation: {rhs: "corrcoef(transpose(data))"}\n    arguments: {data: {}}\nexecution:',
    )
    with pytest.raises(
        ValueError, match=r"'fc_window'.*first pipeline step 'window_fc' is neither a callable nor an equation"
    ):
        SimulationExperiment.from_string(spec).render("tvboptim")


def test_a_window_equation_followed_by_another_stage_is_refused():
    step = STEPS["curated"] + "\n      - name: halve\n        equation: {rhs: 'X / 2'}"
    with pytest.raises(ValueError, match=r"'fc_window'.*must be the pipeline's only stage"):
        _experiment(step).render("tvboptim")

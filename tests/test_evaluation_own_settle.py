"""The evaluation after an algorithm has tuned is the experiment at the tuned values: it runs the declared settle itself, under those values, before its measured window.

``integration.transient_time`` is settling the experiment declares, so it belongs to every run of the experiment, and the evaluation an algorithm reports is such a run. An evaluation that opens its window on the state the base run settled to, under the values the algorithm has since replaced, records the relaxation from the untuned operating point to the tuned one inside the measured window, and a kernel observation convolves its first support over activity the tuned model never produced.

The reference for every case here is the experiment run alone, without the algorithm, with the tuned value written in. That is what the evaluation is, so the comparison holds from the window's first sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment  # noqa: E402
from tvbo.run.results.container import _one_clock  # noqa: E402

SPEC = """
id: 1
dynamics:
  name: TunedLeak
  label: TunedLeak
  parameters:
    g: {value: GAIN, heterogeneous: true, shape: "(n_nodes,)"}
    tau: {value: TAU}
  state_variables:
    x:
      initial_value: 0.0
      equation: {rhs: "(1 - g - x) / tau"}
      coupling_variable: true
  output: [x]
network:
  number_of_nodes: 1
  nodes:
    - {id: 0, label: r0}
  edges: []
integration: {method: euler, step_size: STEP, duration: DURATION, transient_time: SETTLE, unit: ms}
observations:OBSERVATIONS
execution: {random_seed: 0, precision: float64}
"""
"""One leaky node relaxing to 1 - g with time constant tau, so a window that opens off the fixed point of its own g shows the relaxation for several tau."""

TUNING = """algorithms:
  tune:
    objective: {type: activity_target, target_variable: x, target_value: 0.5}
    observations: [mean_x]
    update_rules:
      - name: g_update
        target_parameter: {name: g}
        equation: {rhs: "g + eta * (mean_x - 0.5)"}
    hyperparameters:
      - {name: eta, value: 0.3}
    n_iterations: ITERATIONS
    simulation_period: PERIOD
"""
"""A homeostatic rule that moves g from 0 towards 0.5, the value at which the node rests at the target."""


def _spec(settle, *, gain=0.0, tuned=True, tau=5.0, step=0.1, duration=4.0, period=2.0, iterations=200, observation=""):
    """The experiment with its tuning algorithm, or alone at *gain*. Alone it observes only what the case compares, since the rule's own input is the algorithm's and not the experiment's."""
    text = SPEC + (TUNING.replace("ITERATIONS", str(iterations)).replace("PERIOD", str(period)) if tuned else "")
    for token, value in {"GAIN": gain, "TAU": tau, "STEP": step, "DURATION": duration, "SETTLE": settle}.items():
        text = text.replace(token, repr(value))
    observed = (["mean_x: {source: [x], aggregation: mean}"] if tuned or not observation else []) + (
        [f"bold: {{source: [x], {observation}}}"] if observation else []
    )
    return text.replace("OBSERVATIONS", "".join(f"\n  {line}" for line in observed))


def _values(view):
    return np.asarray(getattr(view, "data", view)).reshape(-1)


def _tuned(spec):
    tune = SimulationExperiment.from_string(spec).run("tvboptim").algorithms["tune"]
    return tune, float(np.asarray(tune.state.dynamics.g)[0])


@pytest.mark.parametrize("settle", [40.0, 0.0], ids=["declared-settle", "no-settle"])
def test_the_evaluation_window_is_the_experiment_alone_at_the_tuned_value(settle):
    """With a settle of eight time constants the evaluation records the tuned fixed point from its first sample; with none declared it opens at the initial condition, as the experiment alone does."""
    tune, gain = _tuned(_spec(settle))
    assert abs(gain - 0.5) < 1e-6, "the rule must have moved g off its untuned value for the comparison to mean anything"
    alone = SimulationExperiment.from_string(_spec(settle, gain=gain, tuned=False)).run("tvboptim").integration
    evaluated, reference = _values(tune.post_tuning), _values(alone.data)
    assert evaluated.shape == reference.shape
    np.testing.assert_allclose(evaluated, reference, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("observation", "settings"),
    [
        (
            "iri: 'tvbo:observation_models/bold_tvb', period: 1000.0, dims: [time, variable, node]",
            "record: [bold], algorithms: [tune], ",
        ),
        ("iri: 'tvbo:BOLD_HRF_strided'", ""),
        ("iri: 'tvbo:BOLD_HRF_strided', reduce: streaming", ""),
    ],
    ids=["cells-tuned", "clocks-equal-to-rounding", "streamed"],
)
def test_the_evaluation_and_a_sweep_after_tuning_are_saved_on_the_clock_of_the_run(observation, settings, tmp_path):
    """A tuned experiment writes no base run, and its container still says when each BOLD volume was taken."""
    shape = {"tau": 4000.0, "step": 1.0, "duration": 20000.0, "period": 4000.0, "iterations": 2, "observation": observation}
    space = "space: {TunedLeak.tau: {explored_values: [4000.0, 5000.0]}}"
    sweep = f"explorations: {{sweep: {{{settings}{space}}}}}\n"
    result = SimulationExperiment.from_string(_spec(4000.0, **shape) + sweep).run("tvboptim")
    written = next(path for path in result.save(tmp_path) if path.endswith(".h5"))
    times = SimulationExperiment.from_string(_spec(4000.0, tuned=False, **shape)).run("tvboptim").observations.bold.time
    with xr.open_dataset(written, engine="h5netcdf") as saved:
        for name in ("algorithm__tune__bold", "bold"):
            np.testing.assert_allclose(saved[name].coords["time"].values, np.asarray(times))


@pytest.mark.parametrize(
    "observation",
    ["iri: 'tvbo:BOLD_HRF_strided', reduce: streaming", "iri: 'tvbo:BOLD_HRF_strided'"],
    ids=["streamed", "materialised"],
)
def test_a_kernel_observation_of_the_evaluation_opens_on_its_own_settle(observation):
    """The evaluation's BOLD is the BOLD of the experiment alone at the tuned value, from its first sample: the kernel is warmed on the settle the tuned model ran."""
    shape = {"tau": 4000.0, "step": 1.0, "duration": 40000.0, "period": 20000.0, "iterations": 40, "observation": observation}
    tune, gain = _tuned(_spec(60000.0, **shape))
    assert abs(gain - 0.5) < 1e-3
    alone = SimulationExperiment.from_string(_spec(60000.0, gain=gain, tuned=False, **shape)).run("tvboptim")
    reference = _values(alone.observations.bold)
    assert abs(reference).max() > 0, "the reference must carry signal for the comparison to mean anything"
    np.testing.assert_allclose(_values(tune.post_tuning.observations.bold), reference, rtol=1e-9)


def test_an_analysis_after_tuning_names_its_axes_as_the_run_does():
    """The exponents and the per-node profile taken at the tuned values keep the axes the untuned run gives them, so an analysis can stack the two."""
    analysis = "lam: {analysis: {type: lyapunov, parameters: {segment_time: {value: 1.0}, n: {value: 3}, k: {value: 1}}}}"
    axes = {}
    for tuned in (True, False):
        spec = _spec(4.0, tuned=tuned, iterations=2, observation="aggregation: mean")
        spec = spec.replace("\nexecution:", f"\n  {analysis}\nexecution:")
        result = SimulationExperiment.from_string(spec).run("tvboptim")
        axes[tuned] = {name: result.observations[name].dims for name in ("lam", "lam_xi")}
    assert axes[True] == axes[False] == {"lam": ("exponent",), "lam_xi": ("node",)}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_two_clocks_are_one_when_they_differ_by_rounding_alone(dtype):
    """At either precision a clock through zero equals the same clock computed another way, and a clock shifted by one integration step does not."""
    clock = np.arange(-20, 20, dtype=dtype) * np.asarray(720, dtype)
    rounded = pd.Index(clock + np.spacing(clock[-1]))
    assert _one_clock(pd.Index(clock), rounded)
    assert not _one_clock(pd.Index(clock), pd.Index(clock + np.asarray(0.1, dtype)))

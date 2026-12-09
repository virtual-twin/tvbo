"""An equation stage of an observation sourced from another observation binds what its declaration names: the source under the conventional input names, the stage's literal arguments as constants, and an argument naming an observation to that observation's data.

A curated function named by `iri` merges its equation and its argument declarations into the stage, so the stage's equation speaks of `x` or `psd` and of hyperparameters such as `beta` and `skip` that the stage gives as argument values. Binding only the source's own name and only `equation.parameters` left those names undefined, and the generated monitor raised `NameError` on its first call instead of the codegen refusing or binding them.
"""

import numpy as np
import pytest

pytest.importorskip("tvboptim")
scipy_signal = pytest.importorskip("scipy.signal")

from tvbo import SimulationExperiment

pytestmark = pytest.mark.backend_tvboptim

_FREQ_HZ = 10.0
_FS = 1000.0
_NFFT = 256

_DYNAMICS = f"""
id: 1
dynamics:
  name: Rotor
  parameters:
    w: {{value: {2 * np.pi * _FREQ_HZ / 1000.0!r}}}
  state_variables:
    x: {{initial_value: 1.0, equation: {{rhs: "w * y"}}}}
    y: {{initial_value: 0.0, equation: {{rhs: "-w * x"}}}}
  output: [x]
integration: {{method: rk4, step_size: 1.0, duration: 2048.0, transient_time: 0.0, unit: ms}}
execution: {{random_seed: 0, precision: float64}}
"""

_OBSERVED = (
    _DYNAMICS
    + f"""
observations:
  x_trace: {{source: [x], aggregation: none}}
  doubled:
    source: [x_trace]
    pipeline: [{{name: scale, equation: {{rhs: "X * k"}}, arguments: {{k: {{value: 2.0}}}}}}]
  psd:
    source: [x_trace]
    pipeline:
      - iri: tvbo:functions/WelchPSD
        arguments: {{fs: {{value: {_FS}}}, nperseg: {{value: {_NFFT}}}, noverlap: {{value: 0}}, nfft: {{value: {_NFFT}}}}}
  freqs:
    source: [psd]
    pipeline: [{{name: bins, equation: {{rhs: "rfftfreq({_NFFT}, {1.0 / _FS})"}}}}]
  peak:
    source: [psd, freqs]
    pipeline:
      - iri: tvbo:functions/SoftPeakFrequency
        apply_on_dimension: node
        arguments: {{psd: {{value: psd}}, freqs: {{value: freqs}}, beta: {{value: 200.0}}, skip: {{value: 2}}}}
"""
)


@pytest.fixture(scope="module")
def observed():
    return SimulationExperiment.from_string(_OBSERVED).run("tvboptim", quiet=True).observations


def test_the_conventional_input_name_binds_the_source(observed, observation_values):
    np.testing.assert_allclose(observation_values(observed.doubled), 2.0 * observation_values(observed.x_trace), rtol=1e-12)


def test_a_curated_function_takes_its_literal_arguments(observed, observation_values):
    _, want = scipy_signal.welch(
        observation_values(observed.x_trace), fs=_FS, window="hann", nperseg=_NFFT, noverlap=0, nfft=_NFFT
    )
    np.testing.assert_allclose(observation_values(observed.psd), want, rtol=1e-6, atol=1e-12)


def test_an_argument_naming_an_observation_binds_its_data(observed, observation_values):
    psd, freqs = observation_values(observed.psd)[2:], np.fft.rfftfreq(_NFFT, 1.0 / _FS)[2:]
    weights = np.exp(200.0 * (psd / psd.max() - 1.0))
    want = float(np.sum(freqs * weights) / np.sum(weights))
    assert float(observation_values(observed.peak)) == pytest.approx(want, rel=1e-9)
    assert abs(want - _FREQ_HZ) < _FS / _NFFT


def test_a_per_node_stage_keeps_the_variable_and_node_axes(observed):
    assert np.asarray(getattr(observed.peak, "data", observed.peak)).shape[-2:] == (1, 1)


def test_a_per_node_stage_without_a_node_axis_is_refused_by_name():
    spec = (
        _OBSERVED
        + """  flat_peak:
    source: [freqs]
    pipeline:
      - iri: tvbo:functions/SoftPeakFrequency
        apply_on_dimension: node
        arguments: {psd: {value: freqs}, freqs: {value: freqs}, beta: {value: 200.0}, skip: {value: 2}}
"""
    )
    with pytest.raises(
        ValueError,
        match=r"Observation 'flat_peak': an equation stage applied per node needs an input with \(leading, variable, node\) axes",
    ):
        SimulationExperiment.from_string(spec).run("tvboptim", quiet=True)


def test_an_unbound_name_is_refused_at_codegen():
    spec = (
        _DYNAMICS
        + """
observations:
  x_trace: {source: [x], aggregation: none}
  scaled:
    source: [x_trace]
    pipeline: [{name: scale, equation: {rhs: "X * q"}}]
"""
    )
    with pytest.raises(ValueError, match=r"\bq\b"):
        SimulationExperiment.from_string(spec).render_code("tvboptim")


def test_an_array_function_in_an_equation_stage_is_no_unbound_name(observation_values):
    spec = (
        _DYNAMICS
        + """
observations:
  x_trace: {source: [x], aggregation: none}
  running:
    source: [x_trace]
    pipeline: [{name: accumulate, equation: {rhs: "cumsum(x)"}}]
"""
    )
    observed = SimulationExperiment.from_string(spec).run("tvboptim", quiet=True).observations
    np.testing.assert_allclose(
        observation_values(observed.running), np.cumsum(observation_values(observed.x_trace)), atol=1e-9
    )


def test_a_per_node_mapping_on_a_callable_stage_is_refused_by_name():
    spec = (
        _OBSERVED
        + """  magnitude:
    source: [x_trace]
    pipeline:
      - callable: {module: jax.numpy, name: abs}
        apply_on_dimension: node
"""
    )
    with pytest.raises(
        ValueError,
        match=r"Observation 'magnitude': the stage calling 'jax.numpy.abs' declares `apply_on_dimension: node`, and only an equation stage of a derived observation maps per node",
    ):
        SimulationExperiment.from_string(spec).render_code("tvboptim")


def test_an_unnamed_equation_step_is_named_by_its_position(observation_values):
    spec = (
        _DYNAMICS
        + f"""
observations:
  freqs:
    record: true
    pipeline: [{{equation: {{rhs: "rfftfreq({_NFFT}, {1.0 / _FS})"}}}}]
"""
    )
    code = SimulationExperiment.from_string(spec).render_code("tvboptim")
    assert "Pipeline: step0" in code
    freqs = SimulationExperiment.from_string(spec).run("tvboptim", quiet=True).observations.freqs
    np.testing.assert_allclose(observation_values(freqs), np.fft.rfftfreq(_NFFT, 1.0 / _FS), rtol=1e-12)

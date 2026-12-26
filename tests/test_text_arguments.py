"""An argument whose value is text binds by where it stands in the equation, never by what the text says.

In an axis or a name position of a primitive (`median(x, over)`, the `scaling` of `spectrogram` and `welch`) the text is that literal, as if written there quoted. Anywhere else, on an observation's equation stage, the text names a source observation, as it always did, and on an analysis it is refused by name. So a stage that gives `scaling: spectrum` beside an observation named `spectrum` reads the scaling as text and an argument in a data position as that observation.

`spectrogram` and `welch` take `scaling`, `'density'` (power per unit frequency, the default, which they computed before) or `'spectrum'` (power), as `scipy.signal.spectrogram` and `scipy.signal.welch` do.
"""

import numpy as np
import pytest
import scipy.signal
import xarray as xr

pytest.importorskip("jax")

from tvbo.generate.printing.code import render_expression
from tvbo.run.analysis.analysis_io import render_tvboptim
from tvbo.specify.datamodel import Analysis
from tvbo.specify.equations.expression import parse_eq

FORMATS = ["jax", "numpy"]


def _run(rhs, fmt, **values):
    """Render *rhs* for *fmt* and evaluate it on *values* in float64."""
    code = render_expression(parse_eq(rhs, parameters=list(values)), format=fmt, parameters=list(values))
    if fmt == "jax":
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        return np.asarray(eval(code, {"jnp": jnp, **{k: jnp.asarray(v) for k, v in values.items()}}))
    return np.asarray(eval(code, {"np": np, **values}))


@pytest.fixture(scope="module")
def signal():
    rng = np.random.default_rng(0)
    t = np.arange(2500) / 100.0
    return np.stack([np.sin(2 * np.pi * 7 * t), np.sin(2 * np.pi * 13 * t + 1)], axis=1) + 0.3 * rng.standard_normal((2500, 2))


def _scipy_spectrogram(signal, w, scaling):
    _, _, want = scipy.signal.spectrogram(
        signal, fs=100.0, window=w, noverlap=16, nfft=128, detrend="constant", scaling=scaling, axis=0
    )
    return np.moveaxis(want, -1, 1)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("scaling", ["density", "spectrum"])
def test_spectrogram_scales_as_scipy(fmt, signal, scaling):
    w = scipy.signal.get_window(("tukey", 0.25), 128)
    got = _run(f"spectrogram(x, w, fs, 16, 128, 1, '{scaling}')", fmt, x=signal, w=w, fs=100.0)
    np.testing.assert_allclose(got, _scipy_spectrogram(signal, w, scaling), rtol=1e-10, atol=1e-16)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("scaling", ["density", "spectrum"])
def test_welch_scales_as_scipy(fmt, signal, scaling):
    got = _run(f"welch(x, hann(256), fs, 128, 512, 1, '{scaling}')", fmt, x=signal, fs=100.0)
    _, want = scipy.signal.welch(signal, fs=100.0, window="hann", nperseg=256, noverlap=128, nfft=512, scaling=scaling, axis=0)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("primitive", ["spectrogram", "welch"])
def test_density_is_the_default_and_prints_the_same_code(fmt, primitive):
    rhs = f"{primitive}(x, w, fs, 16, 128, 1"
    printed = [
        render_expression(parse_eq(r, parameters=["x", "w", "fs"]), format=fmt) for r in (f"{rhs})", f"{rhs}, 'density')")
    ]
    assert printed[0] == printed[1]


def test_a_scaling_scipy_does_not_name_is_refused():
    with pytest.raises(ValueError, match=r"scaling must be 'density' or 'spectrum', quoted, got power"):
        render_expression(parse_eq("welch(x, hann(8), 1.0, 4, 8, 1, 'power')", parameters=["x"]), format="numpy")


def _analysis(rhs):
    return Analysis(name="spectral", equation={"rhs": rhs}, execution={"backend": "tvboptim", "precision": "float64"})


def test_an_analysis_binds_a_text_argument_in_a_name_position_as_that_text(signal):
    w = scipy.signal.get_window(("tukey", 0.25), 128)
    x = xr.DataArray(signal, dims=["time", "node"])
    got = render_tvboptim(
        _analysis("spectrogram(x, w, fs, 16, 128, 1, scaling)"),
        {"x": x, "w": xr.DataArray(w, dims=["tap"]), "fs": 100.0, "scaling": "spectrum"},
    )
    np.testing.assert_allclose(np.asarray(got), _scipy_spectrogram(signal, w, "spectrum"), rtol=1e-10, atol=1e-16)


def test_an_analysis_binds_a_text_argument_in_an_axis_position_as_that_axis(signal):
    x = xr.DataArray(signal, dims=["time", "node"], coords={"node": ["a", "b"]})
    got = render_tvboptim(_analysis("median(x, over)"), {"x": x, "over": "time"})
    np.testing.assert_allclose(np.asarray(got), np.median(signal, axis=0))
    assert got.dims == ("node",)


def test_an_analysis_refuses_a_text_argument_outside_an_axis_or_name_position(signal):
    x = xr.DataArray(signal, dims=["time", "node"])
    with pytest.raises(ValueError, match=r"argument 'scaling' is the text 'spectrum', which .* axis or a name position"):
        render_tvboptim(_analysis("x * scaling"), {"x": x, "scaling": "spectrum"})


_FS, _NFFT = 1000.0, 256

_EXPERIMENT = f"""
id: 1
dynamics:
  name: Rotor
  parameters:
    w: {{value: {2 * np.pi * 10.0 / 1000.0!r}}}
  state_variables:
    x: {{initial_value: 1.0, equation: {{rhs: "w * y"}}}}
    y: {{initial_value: 0.0, equation: {{rhs: "-w * x"}}}}
  output: [x]
integration: {{method: rk4, step_size: 1.0, duration: 2048.0, transient_time: 0.0, unit: ms}}
execution: {{random_seed: 0, precision: float64}}
observations:
  x_trace: {{source: [x], aggregation: none}}
  spectrum: {{source: [x], aggregation: none}}
  power:
    source: [x_trace, spectrum]
    pipeline:
      - name: welch
        equation: {{rhs: "welch(signal, hann({_NFFT}), {_FS}, 0, {_NFFT}, 1, scaling) + 0 * sum(other)"}}
        arguments: {{signal: {{value: x_trace}}, scaling: {{value: spectrum}}, other: {{value: spectrum}}}}
"""


@pytest.mark.backend_tvboptim
def test_an_observation_stage_tells_text_from_a_source_by_where_the_argument_stands(observation_values):
    """`scaling: spectrum` stands in `welch`'s name position, so it is the text; `other: spectrum` stands in a data position, so it is the observation `spectrum`, which an unbound name would have refused."""
    pytest.importorskip("tvboptim")
    from tvbo import SimulationExperiment

    observed = SimulationExperiment.from_string(_EXPERIMENT).run("tvboptim", quiet=True).observations
    _, want = scipy.signal.welch(
        observation_values(observed.x_trace), fs=_FS, window="hann", nperseg=_NFFT, noverlap=0, nfft=_NFFT, scaling="spectrum"
    )
    np.testing.assert_allclose(observation_values(observed.power), want, rtol=1e-6, atol=1e-12)

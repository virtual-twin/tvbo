"""An integer scalar argument of a `tvboptim` equation analysis is a compile-time constant, so it can set a slice bound or a shape, and so is a float scalar standing where the generated code needs a fixed value.

The curated `SoftPeakFrequency` leaves out its leading `skip` bins with `slice_from(psd, 0, skip)`, and `WelchPSD` declares `nperseg`, `noverlap` and `nfft` as integers fixed when the code is generated. Passing every scalar through `jax.jit` as a traced argument made each of them an abstract value, and the slice raised `ConcretizationTypeError`. A whole number stored as a float, read where a length stands, is bound as that integer, and a float that selects the formula, as `tukey`'s `alpha`, as that float, so a sweep over it compiles one kernel per value; any other float stays traced, so a sweep over a gain shares one kernel.
"""

import numpy as np
import pytest
import scipy.signal
import xarray as xr

pytest.importorskip("jax")

from tvbo.generate.printing.expressions import lowered
from tvbo.run.analysis.renderers import render_tvboptim  # noqa: E402
from tvbo.run.analysis.sweeps import evaluated_sweep, swept_axes  # noqa: E402


class _Eq:
    def __init__(self, rhs):
        self.rhs = rhs


class _Analysis:
    def __init__(self, rhs, apply_on_dimension=None, dims=None):
        self.name = "peak"
        self.equation = _Eq(rhs)
        self.apply_on_dimension = apply_on_dimension
        self.aggregate = None
        self.dims = dims
        self.callable = None
        self.class_call = None
        self.function = None
        self.execution = None


_SOFT_PEAK = "sum(slice_from(freqs, 0, skip) * exp(beta * (slice_from(psd, 0, skip) / max(slice_from(psd, 0, skip)) - 1))) / sum(exp(beta * (slice_from(psd, 0, skip) / max(slice_from(psd, 0, skip)) - 1)))"


def _want(psd, freqs, beta, skip):
    p, f = psd[skip:], freqs[skip:]
    w = np.exp(beta * (p / p.max() - 1.0))
    return float(np.sum(f * w) / np.sum(w))


def test_an_integer_scalar_sets_a_slice_bound():
    rng = np.random.default_rng(0)
    psd = rng.random(65)
    freqs = np.linspace(0.0, 32.0, 65)
    kwargs = {
        "psd": xr.DataArray(psd, dims=["frequency"]),
        "freqs": xr.DataArray(freqs, dims=["frequency"]),
        "beta": 50.0,
        "skip": 3,
    }
    got = render_tvboptim(_Analysis(_SOFT_PEAK), kwargs)
    assert float(np.asarray(got)) == pytest.approx(_want(psd, freqs, 50.0, 3), rel=1e-6)


def test_the_constant_holds_under_a_mapped_axis():
    rng = np.random.default_rng(1)
    psd = rng.random((4, 65))
    freqs = np.linspace(0.0, 32.0, 65)
    kwargs = {
        "psd": xr.DataArray(psd, dims=["cell", "frequency"]),
        "freqs": xr.DataArray(freqs, dims=["frequency"]),
        "beta": 50.0,
        "skip": 2,
    }
    got = np.asarray(render_tvboptim(_Analysis(_SOFT_PEAK, apply_on_dimension="cell", dims=["cell"]), kwargs))
    np.testing.assert_allclose(got, [_want(row, freqs, 50.0, 2) for row in psd], rtol=1e-6)


def test_a_float_scalar_stays_an_argument():
    out = render_tvboptim(_Analysis("a * s"), {"a": xr.DataArray(np.arange(3.0), dims=["i"]), "s": 2.5})
    np.testing.assert_allclose(np.asarray(out), [0.0, 2.5, 5.0])


@pytest.mark.parametrize("weights", [[1, 2, 3], np.array([1, 2, 3])], ids=["list", "array"])
def test_an_integer_list_stays_an_argument(weights):
    """Only a scalar is compiled in: an unlabelled integer list or array is an array argument, broadcast like any other."""
    out = render_tvboptim(_Analysis("a * w"), {"a": xr.DataArray(np.arange(3.0), dims=["i"]), "w": weights})
    np.testing.assert_allclose(np.asarray(out), [0.0, 2.0, 6.0])


def test_a_whole_float_where_a_length_stands_is_bound_as_that_integer():
    """`selected_nperseg` stored as the float 128.0 and read through `used:` sets the window and FFT length of a spectrogram."""
    rng = np.random.default_rng(2)
    signal = rng.standard_normal((1000, 2))
    kwargs = {"x": xr.DataArray(signal, dims=["time", "node"]), "fs": 100.0, "noverlap": 16, "nperseg": xr.DataArray(128.0)}
    analysis = _Analysis(
        "spectrogram(x, tukey(nperseg, 0.25), fs, noverlap, nperseg, 1)", dims=["frequency", "segment", "node"]
    )
    analysis.execution = {"precision": "float64"}
    _, _, want = scipy.signal.spectrogram(
        signal, fs=100.0, window=("tukey", 0.25), nperseg=128, noverlap=16, nfft=128, detrend="constant", axis=0
    )
    np.testing.assert_allclose(np.asarray(render_tvboptim(analysis, kwargs)), np.moveaxis(want, -1, 1), rtol=1e-10, atol=1e-16)


def test_a_float_that_is_no_whole_number_where_an_integer_stands_is_refused_by_name():
    with pytest.raises(ValueError, match=r"argument 'n' is 127\.5.*`hann`.*whole number"):
        render_tvboptim(_Analysis("hann(n)"), {"n": 127.5})


@pytest.mark.parametrize("alpha", [0.25, 1.0, 0.0])
def test_a_float_that_selects_the_formula_is_bound_as_its_value(alpha):
    got = render_tvboptim(_Analysis("tukey(n, alpha)", dims=["sample"]), {"n": 16, "alpha": alpha})
    np.testing.assert_allclose(np.asarray(got), scipy.signal.windows.tukey(16, alpha, sym=False), rtol=1e-6, atol=1e-7)


def test_a_sweep_compiles_a_kernel_per_fixed_value_and_one_for_every_traced_gain():
    x = xr.DataArray(np.arange(3.0), dims=["i"])
    lowered.cache_clear()
    for gain in (1.0, 2.0, 3.0):
        render_tvboptim(_Analysis("a * s"), {"a": x, "s": gain})
    assert lowered.cache_info().currsize == 1
    lowered.cache_clear()
    for alpha in (0.25, 1.0, 0.0):
        render_tvboptim(_Analysis("tukey(n, alpha)", dims=["sample"]), {"n": 16, "alpha": alpha})
    assert lowered.cache_info().currsize == 3


def test_an_analysis_sweeps_the_value_that_selects_the_formula():
    from tvbo.specify.datamodel import Analysis

    analysis = Analysis(
        name="window",
        equation={"rhs": "tukey(n, alpha)"},
        dims=["sample"],
        arguments={"n": {"value": 16}, "alpha": {"value": 0.25}},
        explorations={
            "sweep": {"space": {"arguments.alpha": {"parameter": "arguments.alpha", "explored_values": [0.25, 1.0, 0.0]}}}
        },
        execution={"backend": "tvboptim", "precision": "float64"},
    )
    kwargs = {"n": 16, "alpha": 0.25}
    swept = evaluated_sweep(analysis, swept_axes(analysis), lambda _: (kwargs, {}))["observation__window"]
    for alpha in (0.25, 1.0, 0.0):
        np.testing.assert_allclose(
            swept.sel(alpha=alpha).values, scipy.signal.windows.tukey(16, alpha, sym=False), rtol=1e-12, atol=1e-15
        )

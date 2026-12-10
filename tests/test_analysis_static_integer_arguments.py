"""An integer scalar argument of a `tvboptim` equation analysis is a compile-time constant, so it can set a slice bound or a shape.

The curated `SoftPeakFrequency` leaves out its leading `skip` bins with `slice_from(psd, 0, skip)`, and `WelchPSD` declares `nperseg`, `noverlap` and `nfft` as integers fixed when the code is generated. Passing every scalar through `jax.jit` as a traced argument made each of them an abstract value, and the slice raised `ConcretizationTypeError`.
"""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("jax")

from tvbo.data.analysis_io import render_tvboptim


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

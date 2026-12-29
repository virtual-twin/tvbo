"""Every Python indexing idiom the curated workflows and a study wrote as `source_code` has an equation of the expression vocabulary that computes the same numbers.

Each case pairs a `source_code` body, executed as the generated script executes it (the body returned by a function of its arguments, `jnp` and `jax` in scope), with the equation that replaces it, rendered by the route a `functions:` entry takes (:func:`tvbo.generate.printing.functions.generate_function`) for jax and for numpy. The jax rendering must give the body's numbers bit for bit where the body is exact indexing or the same operations in the same order, and within a stated tolerance where the two reduce in a different order or call a different FFT. Selecting regions by label is not arithmetic: there the equation reads the rows a DataRef `sel` delivers, which the case emulates with xarray, as the resolver selects.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.signal
import xarray as xr
import yaml

from tvbo.generate.printing.functions import generate_function
from tvbo.specify.datamodel import Function
from tvbo.specify.sources import yaml_loader

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy

RNG = np.random.default_rng(2026)
LABELS = [f"R{i}" for i in range(68)]
LABELS[10], LABELS[44], LABELS[5] = "L.LOG", "R.LOG", "L.FG"


def _spectra(n_freq, n_node, axis):
    """Positive spectra with one peak per node between 7 and 11 Hz on a 100 Hz Welch grid, frequency on *axis*."""
    f = np.fft.rfftfreq(2 * (n_freq - 1), 0.01)
    peaks = RNG.uniform(7, 11, n_node)
    p = 1.0 / (1.0 + (f[:, None] - peaks[None, :]) ** 2) + 0.05 * RNG.random((n_freq, n_node)) + 1e-3
    return (p if axis == 0 else p.T), f


def _symmetric(n):
    a = RNG.standard_normal((n, n))
    return np.tanh((a + a.T) / 4)


PSD_FN, FREQS = _spectra(1025, 68, axis=0)
PSD_NF, _ = _spectra(1025, 84, axis=1)
LENGTHS = np.abs(_symmetric(68)) * 150.0
FC, EMPIRICAL_FC = _symmetric(84), _symmetric(84)


def _select(ndim, axis, labels):
    """What a DataRef ``sel`` on axis *axis* of an *ndim*-dimensional array labelled by region hands the equation: the entries labelled *labels*."""
    dims = [f"d{i}" for i in range(ndim)]
    dims[axis] = "node"
    return lambda a: xr.DataArray(a, dims=dims, coords={"node": LABELS}).sel(node=labels).values


CASES = {
    "after_skip": dict(
        body="data[skip:]",
        rhs="slice_from(data, 0, skip)",
        args={"data": None, "skip": 20},
        inputs={"data": RNG.standard_normal((300, 1, 68))},
    ),
    "every_tenth": dict(
        body="x[::step, 0, :]",
        rhs="squeeze(slice_axis(subsample(x, 0, step), 1, 0, 1), 1)",
        args={"x": None, "step": 10},
        inputs={"x": RNG.standard_normal((1001, 2, 68))},
    ),
    "last_samples": dict(
        body="x[-n:]",
        rhs="slice_from(x, 0, shape(x, 0) - n)",
        args={"x": None, "n": 5000},
        inputs={"x": RNG.standard_normal((6000, 68))},
    ),
    "distance_from_seed": dict(
        body="lengths[[list(labels).index(s) for s in seeds], :].mean(axis=0)",
        body_inputs={"labels": LABELS, "seeds": ["L.LOG", "R.LOG"]},
        rhs="mean(lengths, 0)",
        args={"lengths": None},
        inputs={"lengths": LENGTHS},
        select={"lengths": _select(2, 0, ["L.LOG", "R.LOG"])},
    ),
    "cauchy_spectra": dict(
        body="1.0 / (3.141592653589793 * gamma * (1.0 + ((freqs[:, None] - f0[None, :]) / gamma) ** 2))",
        rhs="1.0 / (pi * gamma * (1.0 + ((freqs - f0) / gamma) ** 2))",
        args={"freqs": None, "f0": None, "gamma": 1.0},
        inputs={"freqs": FREQS[:129], "f0": RNG.uniform(7, 11, 68)},
        per_node=("f0", 1),
    ),
    "cauchy_spectra_gamma": dict(
        body="1.0 / (3.141592653589793 * gamma * (1.0 + ((freqs[:, None] - f0[None, :]) / gamma) ** 2))",
        rhs="1.0 / (pi * gamma * (1.0 + ((freqs - f0) / gamma) ** 2))",
        args={"freqs": None, "f0": None, "gamma": 0.7},
        inputs={"freqs": FREQS[:129], "f0": RNG.uniform(7, 11, 68)},
        per_node=("f0", 1),
        rtol=1e-15,
    ),
    "region_series": dict(
        body="x[..., list(labels).index(region)]",
        body_inputs={"labels": LABELS, "region": "L.FG"},
        rhs=None,
        args={"x": None},
        inputs={"x": RNG.standard_normal((100, 68))},
        select={"x": _select(2, 1, "L.FG")},
    ),
    "soft_peak_frequencies": dict(
        body="jnp.sum(jax.nn.softmax(beta * psd[skip:] / (jnp.max(psd[skip:], axis=0, keepdims=True) + 1e-12), axis=0) * freqs[skip:, None], axis=0)",
        rhs="matmul(slice_from(freqs, 0, skip), exp(beta * slice_from(psd, 0, skip) / (max(slice_from(psd, 0, skip), 0) + 1e-12) - max(beta * slice_from(psd, 0, skip) / (max(slice_from(psd, 0, skip), 0) + 1e-12), 0)) / sum(exp(beta * slice_from(psd, 0, skip) / (max(slice_from(psd, 0, skip), 0) + 1e-12) - max(beta * slice_from(psd, 0, skip) / (max(slice_from(psd, 0, skip), 0) + 1e-12), 0)), 0))",
        args={"psd": None, "freqs": None, "skip": 3, "beta": 150.0},
        inputs={"psd": PSD_FN, "freqs": FREQS},
        rtol=4e-15,
    ),
    "peak_frequencies": dict(
        body="freqs[skip:][jnp.argmax(psd[skip:], axis=0)]",
        rhs="take(slice_from(freqs, 0, skip), argmax(slice_from(psd, 0, skip), 0))",
        args={"psd": None, "freqs": None, "skip": 3},
        inputs={"psd": PSD_FN, "freqs": FREQS},
    ),
    "spectrogram_density": dict(
        body="(lambda seg: jnp.moveaxis(jnp.abs(jnp.fft.rfft((seg - seg.mean(axis=1, keepdims=True)) * window.reshape((1, -1) + (1,) * (x.ndim - 1)), axis=1)) ** 2, 0, 1) * jnp.where((jnp.arange(window.size // 2 + 1) == 0) | (2 * jnp.arange(window.size // 2 + 1) == window.size), 1.0, 2.0).reshape((-1, 1) + (1,) * (x.ndim - 1)) / (fs * jnp.sum(window ** 2)))(x[jnp.arange(0, x.shape[0] - window.size + 1, window.size - noverlap)[:, None] + jnp.arange(window.size)[None, :]])",
        rhs="spectrogram(x, window, fs, noverlap, shape(window, 0), 1)",
        args={"x": None, "window": None, "fs": None, "noverlap": None},
        inputs={
            "x": RNG.standard_normal((5000, 68)),
            "window": scipy.signal.windows.tukey(128, 0.25, sym=False),
            "fs": 100.0,
            "noverlap": 16,
        },
    ),
    "subsample": dict(
        body="data[::step]",
        rhs="subsample(data, 0, step)",
        args={"data": None, "step": 10},
        inputs={"data": RNG.standard_normal((1003, 1, 84))},
    ),
    "index_at": dict(
        body="arr[idx]",
        rhs="take(arr, idx)",
        args={"arr": None, "idx": None},
        inputs={"arr": FREQS, "idx": np.argmax(PSD_FN, axis=0)},
    ),
    "index_at_scalar": dict(
        body="arr[idx]", rhs="take(arr, idx)", args={"arr": None, "idx": None}, inputs={"arr": FREQS, "idx": np.int64(57)}
    ),
    "cauchy_pdf": dict(
        body="1.0 / (3.141592653589793 * gamma * (1.0 + ((x[None, :] - x0[:, None]) / gamma) ** 2))",
        rhs="1.0 / (pi * gamma * (1.0 + ((x - x0) / gamma) ** 2))",
        args={"x": None, "x0": None, "gamma": 1.0},
        inputs={"x": FREQS[:129], "x0": RNG.uniform(7, 11, 84)},
        per_node=("x0", 0),
    ),
    "temporal_average": dict(
        body="jnp.mean(data[: (data.shape[0] // period_samples) * period_samples].reshape((-1, period_samples) + data.shape[1:]), axis=1)",
        rhs="complete_window_mean(data, period_samples)",
        args={"data": None, "period_samples": 4},
        inputs={"data": RNG.standard_normal((1003, 1, 84))},
    ),
    "temporal_average_unit": dict(
        body="jnp.mean(data[: (data.shape[0] // period_samples) * period_samples].reshape((-1, period_samples) + data.shape[1:]), axis=1)",
        rhs="complete_window_mean(data, period_samples)",
        args={"data": None, "period_samples": 1},
        inputs={"data": RNG.standard_normal((1003, 1, 84))},
    ),
    "subsample_bold": dict(
        body="data[step::step]",
        rhs="subsample(data, step, step)",
        args={"data": None, "step": 1000},
        inputs={"data": RNG.standard_normal((20500, 1, 84))},
    ),
    "subsample_bold_s": dict(
        body="data[s::s]",
        rhs="subsample(data, s, s)",
        args={"data": None, "s": 250},
        inputs={"data": RNG.standard_normal((5100, 1, 84))},
    ),
    "welch_psd": dict(
        body="jax.scipy.signal.welch(data[::subsample, 0, :].T, fs=fs_obs, nperseg=512, nfft=2048)[1]",
        rhs="transpose(welch(squeeze(slice_axis(subsample(data, 0, step), 1, 0, 1), 1), hann(512), fs_obs, 256, 2048, 1))",
        args={"data": None, "subsample": 10, "fs_obs": 100.0},
        eq_args={"data": None, "step": 10, "fs_obs": 100.0},
        inputs={"data": RNG.standard_normal((20000, 2, 12))},
        rtol=1e-14,
    ),
    "soft_peak_freqs": dict(
        body="jnp.sum(jax.nn.softmax(beta * (data[:, transient:] / (jnp.max(data[:, transient:], axis=1, keepdims=True) + 1e-12)), axis=1) * jnp.linspace(0.0, fs_obs / 2.0, data.shape[1])[transient:][None, :], axis=1)",
        rhs="matmul(slice_from(rfftfreq(2 * (shape(data, 1) - 1), 1 / fs_obs), 0, transient), exp(beta * (transpose(slice_from(data, 1, transient)) / (max(transpose(slice_from(data, 1, transient)), 0) + 1e-12)) - max(beta * (transpose(slice_from(data, 1, transient)) / (max(transpose(slice_from(data, 1, transient)), 0) + 1e-12)), 0)) / sum(exp(beta * (transpose(slice_from(data, 1, transient)) / (max(transpose(slice_from(data, 1, transient)), 0) + 1e-12)) - max(beta * (transpose(slice_from(data, 1, transient)) / (max(transpose(slice_from(data, 1, transient)), 0) + 1e-12)), 0)), 0))",
        args={"data": None, "transient": 3, "beta": 150.0, "fs_obs": 100.0},
        inputs={"data": PSD_NF},
        rtol=4e-15,
    ),
    "psd_mae_fn": dict(
        body="jnp.mean(jnp.abs(data - target))",
        rhs="mean(abs(data - target))",
        args={"data": None, "target": 9.0},
        inputs={"data": RNG.uniform(7, 11, 84)},
    ),
    "freq_grad_corr_fn": dict(
        body="jnp.corrcoef(data, jnp.asarray(target))[0, 1]",
        rhs="pearson(data, target)",
        args={"data": None, "target": None},
        inputs={"data": RNG.uniform(7, 11, 84), "target": RNG.uniform(7, 11, 84)},
        atol=1e-15,
    ),
    "select_voi": dict(
        body="data[:, voi:voi + 1, :]",
        rhs="slice_axis(data, 1, voi, voi + 1)",
        args={"data": None, "voi": 1},
        inputs={"data": RNG.standard_normal((100, 3, 84))},
    ),
    "one_minus_fc_fn": dict(
        body="1.0 - jnp.corrcoef(fc.flatten(), empirical_fc.flatten())[0, 1]",
        rhs="1.0 - pearson(fc, empirical_fc)",
        args={"fc": None, "empirical_fc": None},
        inputs={"fc": FC, "empirical_fc": EMPIRICAL_FC},
        atol=1e-15,
    ),
    "combined_loss_fn": dict(
        body="-fc_corr_val - freq_grad_corr",
        rhs="-fc_corr_val - freq_grad_corr",
        args={"fc_corr_val": None, "freq_grad_corr": None},
        inputs={"fc_corr_val": np.float64(0.4137), "freq_grad_corr": np.float64(0.8261)},
    ),
}
"""One case per distinct body: the ten of the study, and the nineteen of the five curated experiments, of which the four ``temporal_average`` bodies are one text and the ``subsample_bold`` bodies two. A case states the body, its replacing equation (``None`` where a DataRef ``sel`` alone replaces it), the arguments with their declared defaults, inputs of the size the workflows run on, and ``rtol`` (``atol`` for a correlation) where the two legitimately round differently."""


def _source_fn(body, args):
    """*body* as the generated script runs it: returned by a function of *args*, their declared defaults kept."""
    params = ", ".join(name if default is None else f"{name}={default!r}" for name, default in args.items())
    namespace = {"jnp": jnp, "jax": jax, "np": np}
    exec(f"def f({params}):\n    return {body}\n", namespace)
    return namespace["f"]


def _equation_fn(rhs, args, fmt):
    """*rhs* as a curated `Function` of *args*, rendered for *fmt* by the route a `functions:` entry takes."""
    record = {
        "name": "f",
        "equation": {"rhs": rhs},
        "arguments": {n: ({} if d is None else {"value": d}) for n, d in args.items()},
    }
    namespace = {"jnp": jnp, "jax": jax, "np": np}
    exec(generate_function(yaml_loader.loads(yaml.safe_dump(record, sort_keys=False), Function), format=fmt), namespace)
    return namespace["f"]


def _evaluate(case, fmt):
    """The body's result and the equation's, the equation applied per node where the case maps one argument over its node axis.

    On jax both run compiled, as a generated observation runs inside the compiled loss and simulation: the arrays are traced and the scalars, which fix shapes, stay constants.
    """
    inputs, labelled = case["inputs"], case.get("body_inputs", {})
    traced = [k for k, v in inputs.items() if isinstance(v, np.ndarray)]
    constants = {k: v for k, v in inputs.items() if k not in traced}

    def compiled(f, values):
        return np.asarray(
            jax.jit(lambda *a: f(**dict(zip(traced, a, strict=True)), **constants))(*[values[k] for k in traced])
        )

    source = _source_fn(case["body"], {**case["args"], **dict.fromkeys(labelled)})
    body = compiled(lambda **kw: source(**kw, **labelled), inputs)
    selected = {k: case.get("select", {}).get(k, lambda a: a)(v) for k, v in inputs.items()}
    if case["rhs"] is None:
        return body, np.asarray(next(iter(selected.values())))
    fn = _equation_fn(case["rhs"], case.get("eq_args", case["args"]), fmt)
    name, axis = case.get("per_node", (None, None))
    if fmt == "jax":
        per_node = lambda **kw: jax.vmap(lambda v: fn(**{**kw, name: v}), out_axes=axis)(kw[name])  # noqa: E731
        return body, compiled(per_node if name else fn, selected)
    if name is None:
        return body, np.asarray(fn(**selected))
    return body, np.stack([np.asarray(fn(**{**selected, name: v})) for v in selected[name]], axis=axis)


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
@pytest.mark.parametrize("name", list(CASES))
def test_the_equation_computes_what_the_source_code_did(name, fmt):
    """Bit for bit on jax unless the case states an ``rtol`` or, for a correlation that may lie near 0, an ``atol``; the numpy rendering, which runs analyses, agrees with the jax body to 1e-10 relative, the difference between numpy's and XLA's FFT and transcendental functions."""
    case = CASES[name]
    body, equation = _evaluate(case, fmt)
    assert equation.shape == body.shape
    rtol, atol = case.get("rtol", 0.0), case.get("atol", 0.0)
    if fmt == "jax" and not (rtol or atol):
        np.testing.assert_array_equal(equation, body)
    else:
        np.testing.assert_allclose(equation, body, rtol=rtol if fmt == "jax" else max(rtol, 1e-10), atol=atol)


def test_every_body_has_a_case():
    """29 bodies: 10 in the study and 19 in the five curated experiments (4 + 2 + 2 + 9 + 2)."""
    distinct = {case["body"] for case in CASES.values()}
    assert len(distinct) == 22


def _fc_of(bold, skip):
    """TVB-Optim's ``compute_fc(bold, skip_t=skip)``, written out: the Pearson correlation of the regions after *skip* samples of variable 0, its diagonal set to 0."""
    fc = jnp.corrcoef(bold[skip:, 0, :], rowvar=False)
    return fc.at[jnp.diag_indices(fc.shape[0])].set(0)


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
def test_the_fc_matrix_is_the_correlation_of_the_columns_with_a_zero_diagonal(fmt):
    """The library callable `compute_fc` the curated FC fits call becomes one equation; bit for bit compiled, as the fits run it, wherever no region is constant (a constant region's diagonal is NaN instead of 0). Run eagerly, the transpose is materialised before the correlation and the products are summed in another order, to 2e-16."""
    bold = RNG.standard_normal((300, 1, 84))
    fn = _equation_fn(
        "zero_diagonal(corrcoef(transpose(squeeze(slice_axis(slice_from(x, 0, skip), 1, 0, 1), 1))))",
        {"x": None, "skip": 20},
        fmt,
    )
    want = np.asarray(jax.jit(lambda b: _fc_of(b, 20))(bold))
    if fmt == "jax":
        np.testing.assert_array_equal(np.asarray(jax.jit(fn)(bold)), want)
    else:
        np.testing.assert_allclose(fn(bold), want, rtol=1e-12, atol=1e-15)


def test_the_fcd_histogram_counts_the_upper_triangle():
    """`jnp.histogram(fcd, weights=triu(ones, 1), bins=100, range=(-1, 1), density=True)` reads as a histogram of the entries above the diagonal."""
    fcd = _symmetric(60)
    fn = _equation_fn("histogram(upper_triangle(fcd, 1), 100, -1.0, 1.0, 1)", {"fcd": None}, "jax")
    want = jax.jit(
        lambda m: jnp.histogram(m, weights=jnp.triu(jnp.ones_like(m), k=1), bins=100, range=(-1.0, 1.0), density=True)[0]
    )
    np.testing.assert_array_equal(np.asarray(jax.jit(fn)(fcd)), np.asarray(want(fcd)))
    np.testing.assert_array_equal(np.asarray(fn(jnp.asarray(fcd))), np.asarray(want.__wrapped__(jnp.asarray(fcd))))


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
def test_the_spectrogram_taper_is_scipys(fmt):
    """`scipy.signal.windows.tukey(128, 0.25, sym=False)` becomes `tukey(128, 0.25)`: bit for bit on numpy, within one rounding of the cosine on jax."""
    got = np.asarray(_equation_fn("tukey(128, 0.25)", {}, fmt)())
    want = scipy.signal.windows.tukey(128, 0.25, sym=False)
    if fmt == "numpy":
        np.testing.assert_array_equal(got, want)
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-16)

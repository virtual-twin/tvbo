"""The order statistics, element-wise tests, matrix parts, spectra and windows of the expression vocabulary, each checked against an independent reference.

Every primitive is rendered for jax and numpy, executed in float64, and compared with what a reader would compute by hand or with scipy: ``median`` with the middle of the sorted values, ``percentile`` with linear interpolation worked out on paper, ``spectrogram`` with ``scipy.signal.spectrogram``, ``tukey`` and ``get_window`` with ``scipy.signal``'s windows, ``histogram`` with a count by comparison. The axes each result carries are checked against :func:`tvbo.specify.elaboration.axis_rules.expression_dims`.
"""

import math
import statistics

import numpy as np
import pytest
import scipy.signal
import scipy.stats
import sympy as sp

from tvbo.generate.backends.tvboptim.equations import resolve_step_expression
from tvbo.generate.printing.code import get_printer, render_expression
from tvbo.generate.printing.verbatim import render_verbatim
from tvbo.specify.elaboration.axis_calls import AXIS_ARGUMENTS
from tvbo.specify.elaboration.axis_rules import axis_symbols, expression_dims
from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.equations.python_syntax import array_syntax

FORMATS = ["jax", "numpy"]
TVN = ("time", "variable", "node")


def _code(rhs, fmt, names, dims=None):
    return render_expression(parse_eq(rhs, parameters=list(names)), format=fmt, parameters=list(names), dims=dims)


def _run(rhs, fmt, dims=None, **values):
    """Render *rhs* for *fmt* and evaluate it on *values* in float64, as tvbo executes generated code."""
    code = _code(rhs, fmt, values, dims)
    if fmt == "jax":
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        return np.asarray(eval(code, {"jnp": jnp, **{k: jnp.asarray(v) for k, v in values.items()}}))
    return np.asarray(eval(code, {"np": np, **values}))


@pytest.fixture(scope="module")
def table():
    """Five rows by three columns with a tie in column 0 and a repeated maximum in column 2."""
    return np.array([[3.0, 1.0, 7.0], [1.0, 4.0, 2.0], [3.0, -2.0, 7.0], [10.0, 0.5, 1.0], [2.0, 9.0, -3.0]])


@pytest.mark.parametrize("fmt", FORMATS)
def test_median_is_the_middle_of_the_sorted_values(fmt, table):
    assert float(_run("median(x)", fmt, x=table)) == statistics.median(table.ravel())
    np.testing.assert_array_equal(_run("median(x, 0)", fmt, x=table), [statistics.median(c) for c in table.T])
    np.testing.assert_array_equal(_run("median(x, -1)", fmt, x=table), [statistics.median(r) for r in table])


@pytest.mark.parametrize("fmt", FORMATS)
def test_percentile_interpolates_linearly_between_ranks(fmt):
    """The 25th percentile of 1, 2, 3, 4, 10 lies at rank 0.25 * 4 = 1, the value 2; the 90th at rank 3.6, 4 + 0.6 * (10 - 4) = 7.6."""
    x = np.array([10.0, 1.0, 3.0, 2.0, 4.0])
    assert float(_run("percentile(x, 25)", fmt, x=x)) == 2.0
    assert abs(float(_run("percentile(x, 90)", fmt, x=x)) - 7.6) < 1e-12
    np.testing.assert_allclose(
        _run("percentile(x, q, 0)", fmt, x=np.stack([x, 2 * x], 1), q=np.array([25.0, 90.0])), [[2.0, 4.0], [7.6, 15.2]]
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_nan_reductions_leave_out_the_nans(fmt):
    x = np.array([[1.0, np.nan], [np.nan, 4.0], [5.0, 6.0], [2.0, np.nan]])
    np.testing.assert_allclose(_run("nanmean(x, 0)", fmt, x=x), [statistics.mean([1.0, 5.0, 2.0]), 5.0])
    np.testing.assert_array_equal(_run("nanmedian(x, 0)", fmt, x=x), [2.0, 5.0])
    assert float(_run("nanmean(x)", fmt, x=x)) == statistics.mean([1.0, 4.0, 5.0, 6.0, 2.0])


@pytest.mark.parametrize("fmt", FORMATS)
def test_sort_orders_each_line_ascending(fmt, table):
    np.testing.assert_array_equal(_run("sort(x, 0)", fmt, x=table), np.array([sorted(c) for c in table.T]).T)
    np.testing.assert_array_equal(_run("sort(x)", fmt, x=table), np.array([sorted(r) for r in table]))


@pytest.mark.parametrize("fmt", FORMATS)
def test_argmax_and_argmin_take_the_first_of_a_tie(fmt, table):
    first = lambda column, best: next(i for i, v in enumerate(column) if v == best(column))  # noqa: E731
    np.testing.assert_array_equal(_run("argmax(x, 0)", fmt, x=table), [first(c, max) for c in table.T])
    np.testing.assert_array_equal(_run("argmin(x, 1)", fmt, x=table), [first(r, min) for r in table])
    assert int(_run("argmax(x)", fmt, x=table)) == first(list(table.ravel()), max)


@pytest.mark.parametrize("fmt", FORMATS)
def test_squeeze_drops_a_length_one_axis(fmt):
    x = np.arange(12.0).reshape(4, 1, 3)
    np.testing.assert_array_equal(_run("squeeze(x, 1)", fmt, x=x), x.reshape(4, 3))
    np.testing.assert_array_equal(_run("squeeze(x)", fmt, x=x), x.reshape(4, 3))


@pytest.mark.parametrize("fmt", FORMATS)
def test_diff_takes_numpys_order_then_axis(fmt, table):
    """``diff(x[, n[, axis]])`` reads as ``numpy.diff`` does: the second argument is the order of the difference, the third its axis, the last axis by default."""
    np.testing.assert_array_equal(_run("diff(x)", fmt, x=table), table[:, 1:] - table[:, :-1])
    np.testing.assert_array_equal(_run("diff(x, 1, 0)", fmt, x=table), table[1:] - table[:-1])
    np.testing.assert_array_equal(
        _run("diff(x, 2)", fmt, x=table), (table[:, 2:] - table[:, 1:-1]) - (table[:, 1:-1] - table[:, :-2])
    )
    np.testing.assert_array_equal(_run("diff(x, 2, 0)", fmt, x=table), (table[2:] - table[1:-1]) - (table[1:-1] - table[:-2]))


@pytest.mark.parametrize("fmt", FORMATS)
def test_an_order_and_axis_read_alike_on_the_route_that_keeps_the_authored_order(fmt, table):
    """``render_verbatim`` prints an observation step as written; ``diff(x, 2)`` there is the second difference, as everywhere else."""
    import jax.numpy as jnp

    code = render_verbatim("diff(x, 2)", format=fmt)
    module = {"jax": {"jnp": jnp}, "numpy": {"np": np}}[fmt]
    np.testing.assert_array_equal(np.asarray(eval(code, {**module, "x": table})), np.diff(table, 2))


def test_diff_is_the_array_difference_and_not_a_derivative():
    """An analysis equation is parsed by sympify against the vocabulary, where `diff(x)` must resolve to the array difference and not to SymPy's derivative of x by x."""
    vocab = {**ARRAY_FUNCTIONS, "x": sp.Symbol("x")}
    assert get_printer("numpy").doprint(sp.sympify(array_syntax("diff(x)"), locals=vocab)) == "np.diff(x)"


@pytest.mark.parametrize("fmt", FORMATS)
def test_round_rounds_half_to_even(fmt):
    x = np.array([0.5, 1.5, 2.5, -0.5, -1.5, 2.4, 2.6])
    np.testing.assert_array_equal(_run("round(x)", fmt, x=x), [round(v) for v in x])
    np.testing.assert_allclose(_run("round(x, 1)", fmt, x=np.array([0.25, 0.35, 1.04])), [0.2, 0.4, 1.0])


@pytest.mark.parametrize("fmt", FORMATS)
def test_isclose_is_the_absolute_plus_relative_band(fmt):
    a = np.array([1.0, 1.0 + 1e-6, 1.0 + 1e-4, 0.0, 1e-9])
    b = np.ones(5) * np.array([1, 1, 1, 1, 0])
    for rhs, rtol, atol in [
        ("isclose(a, b)", 1e-5, 1e-8),
        ("isclose(a, b, 1e-3)", 1e-3, 1e-8),
        ("isclose(a, b, 0, 1e-8)", 0.0, 1e-8),
    ]:
        np.testing.assert_array_equal(_run(rhs, fmt, a=a, b=b), np.abs(a - b) <= atol + rtol * np.abs(b))


@pytest.mark.parametrize("fmt", FORMATS)
def test_isfinite_and_log10(fmt):
    x = np.array([1.0, np.nan, np.inf, -np.inf, 1000.0])
    np.testing.assert_array_equal(_run("isfinite(x)", fmt, x=x), [math.isfinite(v) for v in x])
    np.testing.assert_allclose(
        _run("log10(x)", fmt, x=np.array([1.0, 1000.0, 0.02])), [math.log10(v) for v in (1.0, 1000.0, 0.02)], rtol=1e-15
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_predicate_is_a_condition(fmt):
    """`isclose` and `isfinite` are truth values, so they classify entries in a `Piecewise` and combine with `&` and `~`."""
    ad = np.array([1.0, 1.0, 0.5, 1e-9, 2.0])
    fd = np.array([1.0 + 1e-9, 0.0, 0.9, 0.0, -2.0])
    classes = _run("Piecewise((0, isclose(ad, fd, 1e-6)), (1, abs(fd) < 1e-3), (2, True))", fmt, ad=ad, fd=fd)
    want = [0 if abs(a - f) <= 1e-8 + 1e-6 * abs(f) else 1 if abs(f) < 1e-3 else 2 for a, f in zip(ad, fd, strict=True)]
    np.testing.assert_array_equal(classes, want)
    x = np.array([1.0, np.nan, -2.0, np.inf])
    np.testing.assert_array_equal(_run("Piecewise((x, isfinite(x) & (x > 0)), (0, True))", fmt, x=x), [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(_run("Piecewise((1, ~isfinite(x)), (0, True))", fmt, x=x), [0, 1, 0, 1])


@pytest.fixture(scope="module")
def series():
    """Five correlated regions over 400 samples, time on the leading axis."""
    rng = np.random.default_rng(3)
    shared = rng.standard_normal((400, 1))
    return shared * np.array([1.0, 0.5, 0.0, -0.8, 0.2]) + rng.standard_normal((400, 5))


@pytest.mark.parametrize("fmt", FORMATS)
def test_corrcoef_correlates_the_rows(fmt, series):
    """corrcoef(transpose(x)) of a time-by-region series is its functional connectivity: entry (i, j) is Pearson's r of regions i and j."""
    got = _run("corrcoef(transpose(x))", fmt, x=series)
    want = np.array([[scipy.stats.pearsonr(series[:, i], series[:, j]).statistic for j in range(5)] for i in range(5)])
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-15)
    if fmt == "numpy":
        np.testing.assert_array_equal(got, np.corrcoef(series, rowvar=False))


def test_corrcoef_takes_one_matrix():
    """Two vectors are correlated by `pearson`; a second argument would be another name for it."""
    with pytest.raises(ValueError, match=r"corrcoef\(M\) expects 1 argument"):
        _code("corrcoef(x, y)", "jax", ["x", "y"])


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n", [1, 2, 5])
def test_off_diagonal_reads_every_entry_off_the_diagonal_row_by_row(fmt, n):
    m = np.arange(float(n * n)).reshape(n, n)
    want = [m[i, j] for i in range(n) for j in range(n) if i != j]
    np.testing.assert_array_equal(_run("off_diagonal(m)", fmt, m=m), want)


@pytest.mark.parametrize("fmt", FORMATS)
def test_off_diagonal_keeps_leading_axes(fmt):
    m = np.arange(2 * 3 * 4 * 4, dtype=float).reshape(2, 3, 4, 4)
    np.testing.assert_array_equal(_run("off_diagonal(m)", fmt, m=m), m[..., ~np.eye(4, dtype=bool)])


def test_off_diagonal_compiles_under_jit():
    """Gathered by index, so the shape is known when the code is compiled; a boolean mask would not be."""
    import jax
    import jax.numpy as jnp

    code = _code("off_diagonal(m)", "jax", ["m"])
    f = jax.jit(lambda m: eval(code, {"jnp": jnp, "m": m}))
    m = np.arange(16.0).reshape(4, 4)
    np.testing.assert_array_equal(f(m), m[~np.eye(4, dtype=bool)])


def _counted(x, n_bins, lower, upper):
    """Counts by comparison: bin k holds lower + k w <= v < lower + (k + 1) w, the last bin also v == upper."""
    edges = [lower + k * (upper - lower) / n_bins for k in range(n_bins + 1)]
    return [sum(1 for v in x if edges[k] <= v < edges[k + 1] or (k == n_bins - 1 and v == upper)) for k in range(n_bins)]


@pytest.mark.parametrize("fmt", FORMATS)
def test_histogram_counts_equal_bins_closed_below(fmt):
    x = np.array([-1.0, -0.5, -0.25, 0.0, 0.1, 0.5, 0.99, 1.0, 1.5, -2.0, np.nan])
    np.testing.assert_array_equal(_run("histogram(x, 4, -1.0, 1.0, 0)", fmt, x=x), _counted(x[np.isfinite(x)], 4, -1.0, 1.0))
    density = _run("histogram(x, 4, -1.0, 1.0, 1)", fmt, x=x)
    np.testing.assert_allclose(density, np.array(_counted(x[np.isfinite(x)], 4, -1.0, 1.0)) / (8 * 0.5))
    assert abs(float(np.sum(density)) * 0.5 - 1.0) < 1e-15


def test_histogram_compiles_with_traced_bounds():
    import jax
    import jax.numpy as jnp

    code = _code("histogram(x, 20, lo, hi, 0)", "jax", ["x", "lo", "hi"])
    f = jax.jit(lambda x, lo, hi: eval(code, {"jnp": jnp, "x": x, "lo": lo, "hi": hi}))
    x = np.random.default_rng(4).uniform(-1, 1, 500)
    np.testing.assert_array_equal(f(x, -1.0, 1.0), np.histogram(x, 20, (-1.0, 1.0))[0])


@pytest.mark.parametrize(
    "rhs,where", [("histogram(x, 4, 0.0, 1.0, 2)", "density must be 0"), ("histogram(x, 4, 0.0, 1.0)", "expects 5 argument")]
)
def test_histogram_refuses_what_it_cannot_emit(rhs, where):
    with pytest.raises(ValueError, match=where):
        _code(rhs, "numpy", ["x"])


@pytest.fixture(scope="module")
def signal():
    """Two channels of noisy oscillation at 100 Hz, time on the leading axis."""
    rng = np.random.default_rng(0)
    t = np.arange(2500) / 100.0
    return np.stack([np.sin(2 * np.pi * 7 * t), np.sin(2 * np.pi * 13 * t + 1)], axis=1) + 0.3 * rng.standard_normal((2500, 2))


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    ("window", "nperseg", "noverlap", "nfft", "detrend"),
    [(("tukey", 0.25), 128, 16, 128, 1), ("hann", 256, 128, 512, 1), ("boxcar", 100, 0, 101, 0)],
)
def test_spectrogram_matches_scipy(fmt, signal, window, nperseg, noverlap, nfft, detrend):
    w = scipy.signal.get_window(window, nperseg)
    got = _run(f"spectrogram(x, w, fs, {noverlap}, {nfft}, {detrend})", fmt, x=signal, w=w, fs=100.0)
    _, _, want = scipy.signal.spectrogram(
        signal, fs=100.0, window=w, noverlap=noverlap, nfft=nfft, detrend="constant" if detrend else False, axis=0
    )
    want = np.moveaxis(want, -1, 1)  # scipy puts the segments last; tvbo keeps them beside frequency, before the channels
    assert got.shape == want.shape == (nfft // 2 + 1, (2500 - nperseg) // (nperseg - noverlap) + 1, 2)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-16)


@pytest.mark.parametrize("fmt", FORMATS)
def test_welch_is_the_mean_of_the_spectrogram(fmt, signal):
    """The two share one segment density; Welch's average is the segments' mean."""
    spec = _run("spectrogram(x, hann(256), 100.0, 128, 512, 1)", fmt, x=signal)
    welch = _run("welch(x, hann(256), 100.0, 128, 512, 1)", fmt, x=signal)
    np.testing.assert_allclose(spec.mean(axis=1), welch, rtol=1e-12)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n", [1, 2, 7, 128])
@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 0.9, 1.0, 1.5, -0.1])
def test_tukey_is_scipys_periodic_window(fmt, n, alpha):
    got = _run(f"tukey({n}, {alpha})", fmt)
    want = scipy.signal.windows.tukey(n, alpha, sym=False)
    if fmt == "numpy" and 0 < alpha < 1:
        np.testing.assert_array_equal(got, want)  # each taper written as scipy writes it, on the same libm
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-15)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    "name,rhs",
    [
        ("hann", "get_window('hann', 64)"),
        ("boxcar", "get_window('boxcar', 64)"),
        (("tukey", 0.25), "get_window('tukey', 64, 0.25)"),
    ],
)
def test_get_window_builds_the_window_scipy_names(fmt, name, rhs):
    np.testing.assert_allclose(_run(rhs, fmt), scipy.signal.get_window(name, 64), rtol=0, atol=1e-15)
    if name != "boxcar":
        own = f"{name[0]}(64, {name[1]})" if isinstance(name, tuple) else f"{name}(64)"
        np.testing.assert_array_equal(_run(rhs, fmt), _run(own, fmt))


@pytest.mark.parametrize(
    "rhs,where",
    [
        ("get_window('hamming', 8)", r"one of \['boxcar', 'hann', 'tukey'\]"),
        ("get_window('tukey', 8)", "takes 2 argument"),
        ("get_window(n, 8)", "one of"),
    ],
)
def test_get_window_refuses_a_window_it_does_not_build(rhs, where):
    with pytest.raises(ValueError, match=where):
        _code(rhs, "numpy", ["n"])


@pytest.mark.parametrize(
    "src,want",
    [
        ("myfun(x, 'abc')", "myfun(x, 'abc')"),
        ("myfun(x, 'a b')", "myfun(x, 'a b')"),
        ("exp(x) + myfun('hann')", "np.exp(x) + myfun('hann')"),
    ],
)
def test_a_string_outside_a_name_position_is_kept_quoted_by_the_verbatim_route(src, want):
    """Only ``get_window``'s first argument is a name the printer reads; every other string reaches the call as written."""
    assert render_verbatim(src, format="numpy", user_functions={"myfun": "myfun"}) == want


def test_a_window_name_is_a_literal_on_every_route():
    """Kept as written by the printer that keeps the authored order, and not taken for an unresolved variable by a pipeline step."""
    assert "np.ones(" in render_verbatim("2 * get_window('boxcar', 4)", format="numpy")
    assert axis_symbols(parse_eq("get_window('tukey', 8, 0.25)")) == {"tukey"}
    step = resolve_step_expression(
        "spectrogram(data, get_window('hann', 8), 1.0, 4, 8, 1)", "_d", {}, {}, {"dt": 0.1, "period": 0.1}, "obs"
    )
    assert "spectrogram(_d" in str(step)


@pytest.mark.parametrize(
    "rhs,expected",
    [
        ("median(x)", ()),
        ("median(x, time)", ("variable", "node")),
        ("nanmean(x, 1)", ("time", "node")),
        ("nanmedian(x, node)", ("time", "variable")),
        ("percentile(x, 50, time)", ("variable", "node")),
        ("percentile(x, q, time)", ("quantile", "variable", "node")),
        ("percentile(x, 50)", ()),
        ("argmax(x, node)", ("time", "variable")),
        ("argmin(x)", ()),
        ("sort(x, time)", TVN),
        ("diff(x, 1, 0)", TVN),
        ("diff(x, 2)", TVN),
        ("abs(sort(x, time))", TVN),
        ("clip(x, 0, 1)", TVN),
        ("x - mean(x)", TVN),
        ("squeeze(x, variable)", ("time", "node")),
        ("round(x)", TVN),
        ("isclose(x, c, 1e-6)", TVN),
        ("isfinite(x)", TVN),
        ("log10(x * c)", TVN),
        ("corrcoef(transpose(squeeze(x, variable)))", ("node_i", "node_j")),
        ("corrcoef(c)", ()),
        ("histogram(x, 10, 0.0, 1.0, 1)", ("bin",)),
        ("spectrogram(x, hann(8), 1.0, 4, 8, 1)", ("frequency", "segment", "variable", "node")),
        ("tukey(8, 0.25)", ("sample",)),
        ("get_window('hann', 8)", ("sample",)),
    ],
)
def test_the_axes_of_each_primitive_follow_its_operands(rhs, expected):
    env = {"x": TVN, "c": (), "q": ("quantile",)}
    assert expression_dims(parse_eq(rhs, parameters=["x", "c", "q"]), env) == expected


@pytest.mark.parametrize("rhs", ["squeeze(x)", "off_diagonal(x)"])
def test_axes_these_primitives_leave_unnamed_are_unknown(rhs):
    assert expression_dims(parse_eq(rhs, parameters=["x"]), {"x": TVN}) is None


def test_corrcoef_refuses_more_than_two_axes_by_name():
    """A matrix is correlated row by row, so an operand that keeps a third axis is refused with the names of all three."""
    with pytest.raises(ValueError, match=r"corrcoef\(M\): the operand lies on \['time', 'variable', 'node'\]"):
        expression_dims(parse_eq("corrcoef(x)", parameters=["x"]), {"x": TVN})


@pytest.mark.parametrize(
    "name", ["median", "percentile", "nanmean", "nanmedian", "sort", "argmax", "argmin", "squeeze", "diff"]
)
def test_every_axis_taking_primitive_accepts_an_axis_name(name):
    assert name in AXIS_ARGUMENTS and name in ARRAY_FUNCTIONS
    rhs = {"percentile": "percentile(x, 50, node)", "diff": "diff(x, 1, node)"}.get(name, f"{name}(x, node)")
    code = _code(rhs, "jax", ["x"], dims={"x": TVN})
    assert code.endswith(", 2)"), code


@pytest.mark.parametrize("fmt", FORMATS)
def test_an_axis_name_runs_as_its_position(fmt, table):
    np.testing.assert_array_equal(_run("median(x, node)", fmt, dims={"x": ("time", "node")}, x=table), np.median(table, 1))
    np.testing.assert_array_equal(_run("diff(x, 1, time)", fmt, dims={"x": ("time", "node")}, x=table), np.diff(table, axis=0))

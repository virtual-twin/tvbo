"""A length computed from axis lengths and literals stays a Python number in the generated code, so it can set a window or a segment length under ``jit``.

``Min``, ``Max`` and ``floor`` over values known when the code is generated (``tvbo.specify.elaboration.axis_rules.is_static``) print as Python's ``min``, ``max`` and an integer floor division, and over anything else as the backend's elementwise functions. That is what lets a Welch spectrum shorten its segments to a signal shorter than them, as ``scipy.signal.welch`` and ``jax.scipy.signal.welch`` do when ``nperseg`` exceeds the signal.
"""

import warnings

import numpy as np
import pytest
import scipy.signal
import sympy as sp

from tvbo.generate.printing.code import render_expression
from tvbo.specify.equations.expression import parse_eq

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy

N = "Min(256, shape(X, 0))"
PSD = f"welch(X, hann({N}), 100.0, floor({N} / 2), {N}, 1)"
FREQS = f"rfftfreq({N}, 1 / 100.0)"
LENGTHS = [99, 100, 300, 1000]


def _function(rhs, fmt):
    code = render_expression(parse_eq(rhs, parameters=["X"]), format=fmt, parameters=["X"])
    fn = eval(f"lambda X: {code}", {"jnp": jnp, "jax": jax, "np": np, "scipy": scipy})
    return jax.jit(fn) if fmt == "jax" else fn


def _scipy(x):
    """The Welch density scipy computes along the leading axis with ``nperseg=256``, which it shortens to a shorter signal."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return scipy.signal.welch(x, fs=100.0, nperseg=256, axis=0)


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
@pytest.mark.parametrize("length", LENGTHS)
def test_the_segments_shorten_to_a_shorter_signal_as_scipy_shortens_them(fmt, length):
    x = np.random.default_rng(length).standard_normal((length, 1, 3))
    freqs, want = _scipy(x)
    got_freqs = np.asarray(_function(FREQS, fmt)(x))
    got = np.asarray(_function(PSD, fmt)(x))
    assert got.shape == want.shape == (min(256, length) // 2 + 1, 1, 3)
    np.testing.assert_array_equal(got_freqs, freqs)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


@pytest.mark.parametrize("length", LENGTHS)
def test_on_jax_the_spectrum_is_jax_s_welch(length):
    """The generated code runs jitted, so it is compared with jax's welch jitted too: under jit XLA may fold a division by a constant into a multiplication by its reciprocal, which moves the last bit."""
    x = np.random.default_rng(length).standard_normal((length, 1, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        freqs, want = jax.jit(lambda signal: jax.scipy.signal.welch(signal, fs=100.0, nperseg=256))(jnp.transpose(x))
    np.testing.assert_array_equal(np.asarray(_function(FREQS, "jax")(x)), np.asarray(freqs))
    np.testing.assert_allclose(np.asarray(_function(PSD, "jax")(x)).T, np.asarray(want), rtol=1e-12, atol=0)


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
def test_a_static_length_prints_as_python_arithmetic(fmt):
    code = render_expression(parse_eq(f"floor({N} / 2) + Max(shape(X, 1), 2)", parameters=["X"]), format=fmt, parameters=["X"])
    assert "min(256, X.shape[0])" in code and "max(2, X.shape[1])" in code and "// 1" in code
    assert "minimum" not in code and "maximum" not in code and "floor" not in code


@pytest.mark.parametrize(("fmt", "module"), [("jax", "jnp"), ("numpy", "np")])
def test_a_traced_operand_keeps_the_elementwise_functions(fmt, module):
    code = render_expression(
        parse_eq("Min(y, shape(X, 0)) + Max(y, 2) + floor(y / 2)", parameters=["X", "y"]), format=fmt, parameters=["X", "y"]
    )
    assert f"{module}.minimum(" in code and f"{module}.maximum(" in code and f"{module}.floor(" in code


def test_static_means_literals_and_axis_lengths_only():
    from tvbo.specify.elaboration.axis_rules import is_static

    x, y = sp.Symbol("x"), sp.Symbol("y")
    shape, hann = sp.Function("shape"), sp.Function("hann")
    assert is_static(sp.floor(sp.Min(256, shape(x, 0)) / 2))
    assert is_static(sp.Integer(3))
    assert not is_static(sp.Min(y, shape(x, 0)))
    assert not is_static(sp.Min(hann(4), 3))


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
def test_a_pipeline_step_in_its_authored_order_keeps_a_static_length_python(fmt):
    """An ``equation`` pipeline step is printed in its authored operation order, call by call (``render_verbatim``), and a static length in it stays Python there too."""
    from tvbo.generate.printing.verbatim import render_verbatim

    code = render_verbatim(f"rfftfreq({N}, 1 / 100.0) + Min(y, 3)", format=fmt)
    assert "min(256, X.shape[0])" in code and ".minimum(3, y)" in code

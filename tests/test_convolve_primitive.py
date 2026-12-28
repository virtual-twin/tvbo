"""``convolve(x, k)``, the valid convolution of every column of ``x`` along its leading axis with the kernel ``k``, checked against a direct convolution by numpy and, on jax, against the nested ``vmap`` of ``jax.scipy.signal.fftconvolve`` that a BOLD pipeline step with a ``fftconvolve`` callable mapped over states and nodes renders to.

The axes of the result are those of ``x``; the leading axis keeps the labels of the samples each window ends on, from the kernel's length on.
"""

import numpy as np
import pytest
import scipy.signal
import sympy as sp

from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.axis_labels import Unlabelled
from tvbo.specify.elaboration.axis_rules import expression_axes, expression_dims
from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS
from tvbo.specify.equations.expression import parse_eq

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy

RNG = np.random.default_rng(7)
SIGNAL = RNG.standard_normal((400, 2, 5))
KERNEL = np.exp(-np.arange(60) / 15.0) * np.sin(np.arange(60) / 9.0)


def _function(fmt):
    """``convolve(x, k)`` rendered for *fmt* as a function of ``x`` and ``k``."""
    code = render_expression(parse_eq("convolve(x, k)", parameters=["x", "k"]), format=fmt, parameters=["x", "k"])
    namespace = {"jnp": jnp, "jax": jax, "np": np, "scipy": scipy}
    return eval(f"lambda x, k: {code}", namespace)


def _direct(x, k):
    """The valid convolution of each column by numpy's direct sum, the reference neither route shares."""
    flat = x.reshape(x.shape[0], -1)
    out = np.stack([np.convolve(flat[:, c], k, mode="valid") for c in range(flat.shape[1])], axis=1)
    return out.reshape((out.shape[0],) + x.shape[1:])


def test_convolve_is_a_primitive_of_the_vocabulary():
    assert "convolve" in ARRAY_FUNCTIONS


@pytest.mark.parametrize("fmt", ["jax", "numpy"])
@pytest.mark.parametrize("shape", [(400,), (400, 5), (400, 2, 5)])
def test_convolve_is_the_valid_convolution_of_each_column(fmt, shape):
    x = SIGNAL.reshape(400, -1)[:, : int(np.prod(shape[1:], dtype=int))].reshape(shape)
    got = np.asarray(_function(fmt)(x, KERNEL))
    assert got.shape == (400 - 60 + 1,) + shape[1:]
    np.testing.assert_allclose(got, _direct(x, KERNEL), rtol=0, atol=1e-12)


def test_on_jax_convolve_is_the_nested_vmap_of_fftconvolve_bit_for_bit():
    """Compiled and eager, as a generated observation and the byte-identity suite run it."""

    def nested(x, k):
        inner = jax.vmap(lambda c: jax.scipy.signal.fftconvolve(c, k, "valid"), in_axes=1, out_axes=1)
        return jax.vmap(lambda y: inner(y), in_axes=1, out_axes=1)(x)

    fn = _function("jax")
    np.testing.assert_array_equal(np.asarray(jax.jit(fn)(SIGNAL, KERNEL)), np.asarray(jax.jit(nested)(SIGNAL, KERNEL)))
    with jax.disable_jit():
        np.testing.assert_array_equal(np.asarray(fn(SIGNAL, KERNEL)), np.asarray(nested(SIGNAL, KERNEL)))


def test_the_axes_of_a_convolution_are_its_signals():
    expr = parse_eq("convolve(x, k)", parameters=["x", "k"])
    assert expression_dims(expr, {"x": ("time", "variable", "node"), "k": None}) == ("time", "variable", "node")


def test_the_leading_labels_follow_the_valid_window():
    """Output sample ``i`` is the window ending on input sample ``i + len(k) - 1``, so it keeps that sample's label."""
    t = 0.5 * np.arange(20)
    axes = expression_axes(
        parse_eq("convolve(x, k)", parameters=["x", "k"]),
        {"x": (("time", t), ("node", Unlabelled(3))), "k": (("lag", Unlabelled(4)),)},
    )
    np.testing.assert_array_equal(axes[0][1], t[3:])
    assert axes[0][0] == "time" and axes[1] == ("node", Unlabelled(3))


def test_an_unknown_kernel_length_leaves_the_leading_labels_unknown():
    axes = expression_axes(parse_eq("convolve(x, k)", parameters=["x", "k"]), {"x": (("time", np.arange(20.0)),), "k": None})
    assert axes == (("time", None),)


def test_convolve_takes_a_signal_and_a_kernel():
    with pytest.raises(ValueError, match=r"convolve\(x, k\)"):
        render_expression(sp.Function("convolve")(sp.Symbol("x")), format="jax", parameters=["x"])

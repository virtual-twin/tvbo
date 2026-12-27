"""Index notation in JAX code, held to the same formula computed entry by entry."""

import builtins
import itertools

import numpy as np
import pytest

from tvbo.generate.printing.code import render_expression
from tvbo.generate.printing.indices import axes_of
from tvbo.specify.equations.expression import parse_eq

jnp = pytest.importorskip("jax.numpy")

N, T, K = 4, 7, 3
SIZES = {"i": N, "j": N, "k": K, "l": N, "t": T, "region": N}
_draw = np.random.default_rng(0).random
ARRAYS = {"W": _draw((N, N)), "J": _draw((N, N)), "V": _draw((N, K)), "X": _draw((T, N)), "Y": _draw((T, N))}
VALUES = {**ARRAYS, "x": _draw(N), "y": _draw(N), "b": _draw(K), "c": 2.0, "N": N, "T": T, "K": K}


def _entry_by_entry(expression):
    """The value of *expression* from the loops the Python printer writes, one entry of the free indices at a time."""
    free = [str(index) for index in axes_of(expression)]
    code = render_expression(expression, format="python").replace("math.", "np.")
    entry = eval(f"lambda {', '.join(free)}: {code}", {**VALUES, "np": np, "builtins": builtins})
    shape = [SIZES[index] for index in free]
    return np.array([entry(*at) for at in itertools.product(*map(range, shape))]).reshape(shape)


@pytest.mark.parametrize(
    "rhs",
    [
        "Sum(W[i,j]*x[j], (j,0,N-1))",
        "Sum(W[j,i], (j,0,N-1))",
        "Sum(W[i,j]*V[j,k], (j,0,N-1))",
        "Sum(X[t,i]*X[t,j], (t,0,T-1))",
        "Sum(X[t,i]*Y[t,j], (t,0,T-1))/T",
        "Sum(W[i,region]*J[region,j], (region,0,N-1))",
        "Sum(J[i,j]*V[j,k]*b[k], (j,0,N-1), (k,0,K-1))",
        "Sum(W[i,j]*W[j,i], (i,0,N-1), (j,0,N-1))",
        "Sum(W[i,j]*(x[j] - x[i]), (j,0,N-1))",
        "Sum(sin(x[j] - x[i]), (j,0,N-1))",
        "Sum(x[i]*W[i,j] + y[j], (j,0,N-1))",
        "Sum(Sum(W[i,j]*x[j], (j,0,N-1))*y[i], (i,0,N-1))",
        "Sum(Piecewise((W[i,j], x[j] > x[i]), (0, True)), (j,0,N-1))",
        "Sum(W[i,i], (i,0,N-1))",
        "Sum(j*W[i,j], (j,0,N-1))",
        "Sum(k**2, (k,1,3))",
        "Sum(x[i], (i,1,N-1))",
        "Sum(x[I]*y[I], (I,0,N-1))",
        "Sum(Sum(W[E,I]*y[I], (E,0,N-1)), (I,0,N-1))",
        "Sum(x[i]/(y[i] > 0.5), (i,0,N-1))",
        "2*c*Sum(x[i]*y[j], (i,0,N-1))",
        "x[i] + Sum(W[i,j]*x[j], (j,0,N-1))",
        "V[i,k]*sqrt(Sum((W[i,j] - J[i,j])**2, (j,0,N-1))/N)",
        "W[i,j]*x[i] + x[i]*y[j]",
        "W[0,j]*x[j]",
        "W[i,1]*W[j,2]",
    ],
)
def test_a_formula_in_index_notation_is_what_it_is_entry_by_entry(rhs):
    expression = parse_eq(rhs)
    value = eval(
        render_expression(expression, format="jax"),
        {**VALUES, **{k: jnp.asarray(v) for k, v in VALUES.items() if isinstance(v, np.ndarray)}, "jnp": jnp},
    )
    expected = _entry_by_entry(expression)
    assert np.shape(value) == expected.shape
    np.testing.assert_allclose(value, expected, rtol=1e-5)


@pytest.mark.parametrize(
    ("rhs", "expected"),
    [
        ("Sum(f(W[i,j]), (j,0,N-1))", (VALUES["W"] ** 2).sum(axis=1)),
        ("W[i,j]*f(x[i])", VALUES["W"] * VALUES["x"][:, None] ** 2),
        ("Sum(W[j,i]*f(x[j]), (j,0,N-1))", (VALUES["W"] * VALUES["x"][:, None] ** 2).sum(axis=0)),
    ],
)
def test_a_function_the_record_declares_keeps_the_indices_of_its_argument(rhs, expected):
    code = render_expression(rhs, format="jax", user_functions={"f": "f"})
    np.testing.assert_allclose(eval(code, {**VALUES, "jnp": jnp, "f": lambda a: a**2}), expected, rtol=1e-5)


def test_a_sum_over_a_whole_axis_names_no_size_when_the_order_of_terms_is_kept():
    assert "N" not in render_expression("Sum(W[i,j]*x[j], (j,0,N-1))", format="jax", preserve_order=True)


def test_a_matrix_product_is_not_laid_out_as_a_three_dimensional_array():
    assert "einsum" in render_expression("Sum(W[i,j]*V[j,k], (j,0,N-1))", format="jax")


@pytest.mark.parametrize(
    ("rhs", "said"),
    [
        ("Sum(x[i+1]*x[i], (i,0,N-2))", "computed index"),
        ("Sum(x[j], (j,1,N))", "counts j from 1"),
        ("Sum(W[i,j], (j,0,i))", "bounds another index sets"),
        ("Sum(x[i], (i,0,N-1), (k,0,3))", "sums over k"),
        ("matmul(W[i,j], V[j,k])", "reads the index i, j, k inside a function of whole arrays"),
        ("W[i,j]/sum(W[i,j], 1)", "reads the index i, j inside a function of whole arrays"),
        ("mean(x[m])", "a mask as a condition"),
        ("Sum(where(j <= i, W[i,j], 0), (j,0,N-1))", "index i stands as a number"),
        ("Sum(W[i,:], (i,0,N-1))", "sums over i"),
        ("Sum(x[i]*W[i,:], (i,0,N-1))", "reads the index i inside a function of whole arrays"),
    ],
)
def test_what_has_no_whole_array_form_is_refused(rhs, said):
    with pytest.raises(ValueError, match=said):
        render_expression(rhs, format="jax")

"""Vectors, matrices and masks written in an equation as they are in numpy, against numpy's own answer."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from sympy import latex

from tvbo.generate.printing.code import render_expression
from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.equations.python_syntax import array_syntax

RNG = np.random.default_rng(0)
VALUES = {
    "x": RNG.normal(size=6),
    "y": RNG.normal(size=6),
    "keep": np.array([1, 0, 1, 1, 0, 1]),
    "W": RNG.normal(size=(6, 6)),
    "X": RNG.normal(size=(8, 6)),
    "n": 2,
}
"""Two vectors over nodes, a mask of them, a matrix over their pairs, a time series of them and a count."""

MODULES = {"numpy": np, "jax": jnp}

NOTATIONS = {
    "W @ x": "W @ x",
    "W.T @ x": "W.T @ x",
    "(W @ x).T": "(W @ x).T",
    "outer(x, y)": "np.outer(x, y)",
    "norm(x)": "np.linalg.norm(x)",
    "norm(X, 0)": "np.linalg.norm(X, axis=0)",
    "norm(x[keep > 0])": "np.linalg.norm(x[keep > 0])",
    "x / norm(x)": "x / np.linalg.norm(x)",
    "where(x > 0, x, 0)": "np.where(x > 0, x, 0)",
    "Piecewise((nan, x > 0), (x, True))": "np.where(x > 0, np.nan, x)",
    "Piecewise((oo, x > 0), (E, x > -1), (pi, True))": "np.where(x > 0, np.inf, np.where(x > -1, np.e, np.pi))",
    "x / (y > 0)": "x / (y > 0)",
    "y / (n * (x > 0))": "y / (n * (x > 0))",
    "x[2]": "x[2]",
    "x[-1]": "x[-1]",
    "x[1:3]": "x[1:3]",
    "x[-2:]": "x[-2:]",
    "x[:-1]": "x[:-1]",
    "x[-3:-1]": "x[-3:-1]",
    "slice_from(x, 0, -2)": "x[-2:]",
    "x[-n:]": "x[-2:]",
    "x[:-n]": "x[:-2]",
    "x[-n - 1:]": "x[-3:]",
    "x[-10:]": "x[-10:]",
    "x[::2]": "x[::2]",
    "W[:, 0]": "W[:, 0]",
    "W[:, -1]": "W[:, -1]",
    "W[-2, :]": "W[-2, :]",
    "W[1, 2:4]": "W[1, 2:4]",
    "X[2:, 1:3]": "X[2:, 1:3]",
    "sum(x[x > 0])": "x[x > 0].sum()",
    "mean(x[x > 0])": "x[x > 0].mean()",
    "mean(x, x > 0)": "x[x > 0].mean()",
    "mean(x, Gt(x, 0))": "x[x > 0].mean()",
    "mean(x[And(x > 0, x < 1)])": "x[(x > 0) & (x < 1)].mean()",
    "2x / mean(x[x > 0])": "2 * x / x[x > 0].mean()",
    "x / mean(x[x > 0])": "x / x[x > 0].mean()",
    "prod(x[keep > 0])": "x[keep > 0].prod()",
    "max(x[keep > 0])": "x[keep > 0].max()",
    "min(x[(keep > 0) & (y < 1)])": "x[(keep > 0) & (y < 1)].min()",
    "any(x[y > 0] > 1)": "(x[y > 0] > 1).any()",
    "all(x[y > 0] > -9)": "(x[y > 0] > -9).all()",
    "mean(x[y > 0] * y[y > 0])": "(x[y > 0] * y[y > 0]).mean()",
    "mean(x[x > mean(x[keep > 0])])": "x[x > x[keep > 0].mean()].mean()",
    "mean(X[keep > 0])": "X[:, keep > 0].mean()",
    "mean(X[keep > 0], 1)": "X[:, keep > 0].mean(1)",
    "mean(X[X > 0], 0)": "np.array([column[column > 0].mean() for column in X.T])",
}
"""Each notation beside the numpy expression that says what it is worth."""


def evaluate(rhs, module):
    """The value of *rhs* over :data:`VALUES`, computed by the code *module*'s printer writes."""
    space = {
        "np": np,
        "jnp": jnp,
        **{name: value if np.isscalar(value) else MODULES[module].asarray(value) for name, value in VALUES.items()},
    }
    return np.asarray(eval(render_expression(parse_eq(rhs), format=module), space))


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize("rhs", NOTATIONS)
def test_a_notation_is_worth_what_numpy_says(rhs, module):
    """Both array backends compute the notation, and neither drops a mask."""
    expected = eval(NOTATIONS[rhs], {"np": np, **VALUES})
    computed = evaluate(rhs, module)
    assert computed.shape == np.shape(expected)
    np.testing.assert_allclose(computed, expected, rtol=1e-4)


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize(
    "condition",
    [
        "x > max(Piecewise((x, keep > 0), (-oo, True)))",
        "x > mean(Piecewise((x, keep > 0), (0, True)))",
        "x > max(Piecewise((x, keep > 0), (y, x > 0), (-9, True)))",
    ],
)
def test_a_choice_inside_a_reduction_stays_inside_it(condition, module):
    """SymPy moves a ``Piecewise`` out of a condition through any function, which holds entry by entry and not for a reduction, so the whole choice must reach the reduction."""
    space = {"np": np, "oo": np.inf, **VALUES}
    inner = {
        "x > max(Piecewise((x, keep > 0), (-oo, True)))": "x > x[keep > 0].max()",
        "x > mean(Piecewise((x, keep > 0), (0, True)))": "x > np.where(keep > 0, x, 0).mean()",
        "x > max(Piecewise((x, keep > 0), (y, x > 0), (-9, True)))": "x > np.where(keep > 0, x, np.where(x > 0, y, -9)).max()",
    }[condition]
    expected = eval(inner, space).astype(int)
    np.testing.assert_array_equal(evaluate(f"Piecewise((1, {condition}), (0, True))", module), expected)
    np.testing.assert_array_equal(evaluate(f"1 * ({condition})", module), expected)


def test_the_extremum_of_nothing_is_infinite_and_its_mean_undefined():
    """A mask that keeps nothing gives no value a reader could take for a result."""
    assert evaluate("max(x[x > 99])", "jax") == -np.inf
    assert np.isnan(evaluate("mean(x[x > 99])", "jax"))


@pytest.mark.parametrize(
    ("rhs", "says"),
    [
        ("x[x > 0]", "outside a reduction"),
        ("median(x[x > 0])", "outside a reduction"),
        ("sum(x[x > 0] * y[y > 0])", "more than one mask"),
        ("x[::-1]", "backwards"),
        ("x[:, None]", "adds or skips axes"),
        ("1 * (x > max(Piecewise((x, keep > 0))))", "no condition holds"),
    ],
)
def test_a_selection_with_no_fixed_shape_is_refused(rhs, says):
    """What depends on the data for its shape is named, and nothing is computed in its place."""
    with pytest.raises(ValueError, match=says):
        parse_eq(rhs)


def test_a_notation_is_read_wherever_a_call_holds_it():
    """In a keyword's value and before a method as in an argument."""
    assert array_syntax("f(x, weights=A @ B)") == "f(x, weights=matmul(A, B))"
    assert array_syntax("(A @ B).mean()") == "matmul(A, B).mean()"


def test_a_backend_of_single_values_reads_a_choice_and_refuses_a_selection():
    """Plain Python and Fortran have no arrays in an equation, and no name for either word."""
    assert render_expression(parse_eq("where(x > 0, x, 0)"), format="python") == "(x if (x > 0) else 0)"
    for format in ("python", "pyrates", "fortran", "lems"):
        with pytest.raises(ValueError, match="selects entries of an array"):
            render_expression(parse_eq("mean(x[x > 0])"), format=format)


@pytest.mark.parametrize("fmt", ["python", "brian2", "fortran", "lems", "pyrates"])
@pytest.mark.parametrize("rhs", ["abs(x[:n])", "x[1:]", "norm(x)"])
def test_a_backend_of_single_values_refuses_what_only_an_array_has(rhs, fmt):
    with pytest.raises(ValueError, match="this backend's equations have none"):
        render_expression(rhs, format=fmt)


@pytest.mark.parametrize("name", ["norm", "where", "mean"])
def test_a_quantity_named_like_a_function_is_a_quantity_where_it_is_only_read(name):
    assert eval(render_expression(f"{name} * 2", format="jax"), {name: 3.0}) == 6.0


def test_a_declared_function_reads_the_notation():
    """The body of a ``functions:`` entry is printed as every other equation is."""
    from tvbo.generate.printing.functions import generate_function
    from tvbo.specify.datamodel import Argument, Equation, Function

    function = Function(name="tail", equation=Equation(rhs="norm(x[1:3])"), arguments={"x": Argument(name="x")})
    space = {"jnp": jnp}
    exec(generate_function(function, format="jax"), space)
    np.testing.assert_allclose(space["tail"](jnp.asarray(VALUES["x"])), np.linalg.norm(VALUES["x"][1:3]), rtol=1e-4)


def test_the_backend_check_reads_a_choice():
    """A choice is one ``Piecewise`` however it is written, and the ``where`` a condition's reduction keeps is compared as one."""
    from tvbo.generate.backend_check import _stand_in

    choice = parse_eq("Piecewise((x, x > 0), (a, True))")
    assert parse_eq("where(x > 0, x, a)") == choice
    (value, condition), (other, _) = choice.args
    assert _stand_in(ARRAY_FUNCTIONS["where"](condition, value, other)) == choice


def test_an_index_symbol_is_no_mask():
    """A SymPy symbol counts as a truth value too, and an index named by one still reads an entry."""
    assert render_expression(parse_eq("w[i, k]"), format="jax") == "w"


@pytest.mark.parametrize(
    ("rhs", "written"),
    [
        ("W @ x", r"W \cdot x"),
        ("(W + V) @ x", r"\left(V + W\right) \cdot x"),
        ("(W @ x)**2", r"\left(W \cdot x\right)^{2}"),
        ("W.T @ x", r"W^{\top} \cdot x"),
        ("(W @ x).T", r"\left(W \cdot x\right)^{\top}"),
        ("A @ B @ x", r"A \cdot B \cdot x"),
        ("outer(W @ x, y)", r"\left(W \cdot x\right) \otimes y"),
        ("outer(x, y)", r"x \otimes y"),
        ("norm(x)", r"\left\lVert x\right\rVert"),
        ("x[1:3]", r"{x}_{1:3}"),
        ("X[:, 1:3]", r"{X}_{:, 1:3}"),
        ("mean(x[x > 0])", r"\operatorname{mean}{\left({x}_{x > 0} \right)}"),
        ("y / mean(x[x > 0])", r"\frac{y}{\operatorname{mean}{\left({x}_{x > 0} \right)}}"),
    ],
)
def test_a_report_writes_the_notation_of_linear_algebra(rhs, written):
    """A formula in a report reads as mathematics and not as the calls behind it."""
    assert latex(parse_eq(rhs)) == written


@pytest.mark.parametrize("fmt", ["numpy", "jax"])
@pytest.mark.parametrize(
    "call",
    [
        "slice_from({}, 0, 1)",
        "slice_from({}, 0, -2)",
        "slice_axis({}, 1, 1, -1)",
        "subsample({}, 2)",
        "window_mean({}, 2)",
        "complete_window_mean({}, 2)",
        "strided_convolve({}, 2*k, 1)",
        "sampled_convolve({}, 2*k, 1)",
        "shape({}, 0) * x",
        "transpose({})",
        "positions({}, 1)",
    ],
)
def test_a_function_of_an_expression_is_the_function_of_its_value(call, fmt):
    """Code that writes a ``.shape`` or an index after its operand reads the whole of it, not its last factor."""
    module = jnp if fmt == "jax" else np
    x = module.asarray(np.arange(24.0).reshape(6, 4) + 1)
    names = {"np": np, "jnp": jnp, "jax": jax, "x": x, "y": x[::-1], "k": module.asarray([1.0, 3.0])}
    whole = eval(render_expression(call.format("0.5*x + y"), format=fmt), names)
    bound = eval(render_expression(call.format("z"), format=fmt), {**names, "z": 0.5 * x + x[::-1]})
    np.testing.assert_allclose(whole, bound, rtol=1e-6)


@pytest.mark.parametrize("rhs", ["sum(x[x > 0] @ y[x > 0])", "sum(x[x > 0][0])", "sum(X[X > 0].T)", "mean(f(x[x > 0]))"])
def test_a_selection_read_as_a_whole_is_refused_inside_a_reduction_too(rhs):
    with pytest.raises(ValueError, match="selects by a condition outside a reduction"):
        array_syntax(rhs)


@pytest.mark.parametrize("fmt", ["numpy", "jax"])
@pytest.mark.parametrize(
    "rhs", ["x[-n + 1:]", "x[1 - n:]", "x[:n - 4]", "x[-n:]", "x[:-n]", "x[1:9 * n]", "x[:100]", "x[8:100]"]
)
@pytest.mark.parametrize("n", [0, 2, 3])
def test_a_bound_whose_sign_depends_on_a_value_is_read_as_numpy_reads_it(rhs, n, fmt):
    names = {"np": np, "jnp": jnp, "x": np.arange(6.0), "n": n}
    np.testing.assert_array_equal(eval(render_expression(rhs, format=fmt), names), eval(rhs, names))


def test_a_slice_as_long_as_another_array_ends_where_its_own_axis_does():
    code = render_expression("x[:shape(y, 0)]", format="jax")
    np.testing.assert_array_equal(eval(code, {"jnp": jnp, "x": jnp.arange(3.0), "y": jnp.zeros(5)}), [0.0, 1.0, 2.0])


@pytest.mark.parametrize("fmt", ["numpy", "jax"])
@pytest.mark.parametrize("rhs", ["X[:, -n]", "X[:, -1]", "X[:, n]"])
def test_an_entry_of_an_axis_is_counted_as_numpy_counts_it(rhs, fmt):
    names = {"np": np, "jnp": jnp, "X": np.arange(12.0).reshape(3, 4), "n": 2}
    np.testing.assert_array_equal(eval(render_expression(rhs, format=fmt), names), eval(rhs, names))


@pytest.mark.parametrize("fmt", ["python", "fortran", "brian2"])
def test_a_constant_is_printed_for_a_backend_of_single_values(fmt):
    assert render_expression(1.5, format=fmt).startswith("1.5")


def test_a_function_of_the_record_may_not_take_the_name_of_the_notation():
    with pytest.raises(ValueError, match="name it otherwise"):
        render_expression("a / norm(a)", format="jax", user_functions={"norm": "own_norm"})

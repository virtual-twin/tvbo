"""Every spelling of a choice, and a formula written in LaTeX, parses to the expression its plain spelling does, whoever parses it.

A choice is held to its meaning by evaluating it on numbers, on both sides of and at each threshold, against NumPy written out by hand; a LaTeX formula is held to the plain expression it states. The printers are held to emit the equality in the operator each target evaluates.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp
from sympy.core.function import AppliedUndef

from tvbo.generate.printing.code import render_expression
from tvbo.specify.datamodel import Equation
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.equations.latex import from_latex
from tvbo.specify.equations.python_syntax import array_syntax

V = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 3.0])
W = np.array([1.0, -1.0, 2.0, 0.0, 1.0, -3.0])

CHOICES = {
    "where(v > 0, v, w)": np.where(V > 0, V, W),
    "jnp.where(v > 0, v, w)": np.where(V > 0, V, W),
    "ifelse(v > 0, v, w)": np.where(V > 0, V, W),
    "v if v > 0 else w": np.where(V > 0, V, W),
    "1 if v < 0 else (2 if v < 1 else 3)": np.where(V < 0, 1, np.where(V < 1, 2, 3)),
    "where(v == 0, 1, where(v != 1, v, w))": np.where(V == 0, 1, np.where(V != 1, V, W)),
    "Piecewise((v, 0 < v <= 1), (w, True))": np.where((V > 0) & (V <= 1), V, W),
    "v if v > 0 and w > 0 else 0": np.where((V > 0) & (W > 0), V, 0),
    "v if v > 0 or not w > 0 else 0": np.where((V > 0) | ~(W > 0), V, 0),
    "(v > 0 and w > 0) * 2 + 1": ((V > 0) & (W > 0)) * 2 + 1,
    "where(2*v, 1, 0)": np.where(2 * V, 1, 0),
    "maximum(v, w) - minimum(v, 0)": np.maximum(V, W) - np.minimum(V, 0),
    "heaviside(v, 1)": np.heaviside(V, 1),
    "heaviside(v)": np.heaviside(V, 0.5),
    "where((v > 0) & (w > 0), 1, 0)": np.where((V > 0) & (W > 0), 1, 0),
    "where(~(v > 0), v, w)": np.where(~(V > 0), V, W),
    "where(v > 0, 2v, 0)": np.where(V > 0, 2 * V, 0),
    "where(2v, 1, 0)": np.where(2 * V, 1, 0),
    "v +  # the first\n    w": V + W,
    "v / (w * (v > 0))": np.array([-np.inf, np.inf, np.nan, np.inf, 1.0, -1.0]),
    "v / where(w > 0, w, 0)": np.array([-2.0, -np.inf, 0.0, np.inf, 1.0, np.inf]),
    "where(w * isclose(v, 1) > 0.5, v, w)": np.where(W * np.isclose(V, 1) > 0.5, V, W),
    "where(w * isfinite(1 / v) > 0.5, v, w)": np.where(W * (V != 0) > 0.5, V, W),
    "min(Piecewise((v, w * isfinite(v) > 0.5), (oo, True)))": np.min(V[W > 0.5]),
}


@pytest.mark.parametrize("expression", CHOICES)
def test_a_choice_means_what_numpy_computes(expression):
    evaluate = sp.lambdify(sp.symbols("v w"), parse_eq(expression), "numpy")
    np.testing.assert_allclose(np.broadcast_to(evaluate(V, W), V.shape), CHOICES[expression])


@pytest.mark.parametrize(
    ("expression", "chosen"),
    [("where(a & b, 1, 2)", "a & b"), ("where(a | b, 1, 2)", "a | b"), ("1 if ~a else 2", "~a"), ("where(a, 1, 2)", "a")],
)
def test_a_choice_by_masks_keeps_its_condition(expression, chosen):
    """A mask is a name of truth values, which combine without being compared with a number."""
    assert parse_eq(expression) == sp.Piecewise((1, sp.sympify(chosen)), (2, True))


@pytest.mark.parametrize("name", ["nan", "oo", "pi", "E"])
@pytest.mark.parametrize("choice", ["Piecewise(({}, a < 1), (b, True))", "where(a < 1, {}, b)", "{} if a < 1 else b"])
def test_a_constant_chosen_first_stays_the_constant(choice, name):
    """A branch opens like the limits of a sum, ``(name, …, …)``, which name an index."""
    assert parse_eq(choice.format(name)).free_symbols == set(sp.symbols("a b"))


def test_a_choice_as_the_default_leaves_the_branches_beside_it():
    equation = Equation(rhs="where(v > 1, 5, 0)", conditionals=[{"condition": "v < 0", "expression": "-1"}])
    assert sp.piecewise_fold(parse_eq(equation)) == parse_eq("Piecewise((-1, v < 0), (5, v > 1), (0, True))")


@pytest.mark.parametrize("text", ["(a", "a +", "a b c)"])
def test_text_that_is_no_expression_is_a_value_error(text):
    with pytest.raises(ValueError, match="Sympify of expression"):
        parse_eq(text)


@pytest.mark.parametrize("call", ["heaviside(v)", "where(v, w, 1)"])
def test_a_function_of_the_callers_own_keeps_its_name(call):
    assert str(parse_eq(call, functions=["heaviside", "where"])) == call


def test_a_call_of_an_undeclared_name_is_a_function_and_not_a_product():
    called = parse_eq("cumsum(p) / k(p + 1)", parameters=["p"])
    assert {str(f.func) for f in called.atoms(AppliedUndef)} == {"cumsum", "k"}
    k, p = sp.symbols("k p")
    assert parse_eq("k(p + 1)", parameters=["k", "p"]) == k * (p + 1)


def test_an_expression_without_a_choice_is_left_as_written():
    assert array_syntax("a*x + b") == "a*x + b"


@pytest.mark.parametrize(
    ("target", "text"),
    [
        ("tvb", "where(v == 0, 1, 2)"),
        ("julia", "ifelse(v == 0, 1, 2)"),
        ("jax", "jnp.where(jnp.equal(v, 0), 1, 2)"),
        ("numpy", "np.where(np.equal(v, 0), 1, 2)"),
    ],
)
def test_an_equality_is_printed_as_the_target_evaluates_it(target, text):
    assert render_expression("where(v == 0, 1, 2)", format=target) == text


NAMES = ["a", "b", "c", "v", "w", "x", "y1", "y2", "y_1", "y_2", "r", "v_0", "e_0", "V_th", "tau_m", "gain"]

FORMULAS = {
    r"\frac{2 e_0}{1 + e^{r (v_0 - v)}}": "2*e_0/(1 + exp(r*(v_0 - v)))",
    r"S(y_1 - y_2)": "S(y_1 - y_2)",
    r"r(v + w)": "r*(v + w)",
    r"\tanh(x) + \sin^2 x": "tanh(x) + sin(x)**2",
    r"V_{th} - \tau_{m} \cdot v": "V_th - tau_m*v",
    r"gain x + \mathrm{gain}(v + w)": "gain*x + gain*(v + w)",
    r"ab^2 c": "a*b**2*c",
    r"a \cdot y1 - y2_{j} + undeclared": "a*y1 - y2_j + undeclared",
    r"\exp\left(-\frac{v}{\tau_m}\right)": "exp(-v/tau_m)",
    r"-\frac12 x + \sqrt[3]{x} + \pi": "-x/2 + x**(1/3) + pi",
    r"\tau_m \cdot 2e-3 + 1.5E4 x - 2e v": "0.002*tau_m + 15000.0*x - 2*E*v",
    r"\pi x^2e-3": "pi*x**2*E - 3",
    r"\left| v \right| + \max(v, 0)": "Abs(v) + Max(v, 0)",
    r"\sum_{j=1}^{n} w_{ij} x_j + v": "Sum(w[i, j]*x[j], (j, 1, n)) + v",
    r"\sum_{j=1}^{n} g_{ion} x_{j+1}": "Sum(g_ion*x[j + 1], (j, 1, n))",
    r"v_\mathrm{th} + \tau_\mathrm{m}": "v_th + tau_m",
    r"\sin 2\pi x v + \cos x \sin v": "sin(2*pi*x*v) + cos(x)*sin(v)",
    r"\sin^{-1} x + \tanh^{-1}(v)": "asin(x) + atanh(v)",
    r"\mathrm{e}^{-v} + \operatorname{min}(x, 0) + \mathrm{max}(v)": "exp(-v) + Min(x, 0) + max(v)",
    r"\begin{cases} v & v > V_{th} \\ 0 & \text{otherwise} \end{cases}": "Piecewise((v, v > V_th), (0, True))",
    r"1 + \begin{cases} v, & \text{if } 0 < v < 1 \\ w & v \geq 1 \land w \ne 0 \\ 0 \end{cases}": "1 + Piecewise((v, 0 < v < 1), (w, v >= 1 and w != 0), (0, True))",
}


@pytest.mark.parametrize("formula", FORMULAS)
def test_a_latex_formula_is_the_expression_it_states(formula):
    scope = {"parameters": NAMES, "functions": ["S"]}
    plain = parse_eq(FORMULAS[formula], **scope)
    assert parse_eq(Equation(rhs=formula, latex=True), **scope) == plain
    if "\\" in formula:
        assert parse_eq(formula, **scope) == plain


def test_the_branches_of_a_latex_equation_are_read_as_latex():
    equation = Equation(conditionals=[{"condition": r"v \ge V_{th}", "expression": r"\frac{v}{2}"}], rhs="ab", latex=True)
    plain = Equation(conditionals=[{"condition": "v >= V_th", "expression": "v/2"}], rhs="a*b")
    assert parse_eq(equation, parameters=NAMES) == parse_eq(plain, parameters=NAMES)


@pytest.mark.parametrize(
    ("formula", "found"),
    [
        (r"\dot{x}", r"'\\\\dot'"),
        (r"\frac{a}{", "its end"),
        (r"\begin{matrix} a \end{matrix}", "`cases`"),
        (r"\log^{-1} x", "'x'"),
    ],
)
def test_a_formula_that_cannot_be_read_is_refused_by_what_stops_it(formula, found):
    with pytest.raises(ValueError, match=found):
        from_latex(formula)

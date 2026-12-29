# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""How the reports set the names of a recipe that SymPy does not know."""

import pytest
from sympy import Symbol

from tvbo.report.document.equations import equation_latex
from tvbo.specify.equations.expression import parse_eq


@pytest.mark.parametrize(
    ("rhs", "printed"),
    [
        ("abs(x - y)", r"\left|{x - y}\right|"),
        ("abs(x)**2", r"\left|{x}\right|^{2}"),
        ("sum(x*y)/sum(y**2)", r"\frac{\sum x y}{\sum y^{2}}"),
        ("sum(x + y, random_seed)", r"\sum_{\mathrm{random\ seed}} \left(x + y\right)"),
        ("sum(x)*y", r"\left(\sum x\right) y"),
        ("sum(x)**2", r"\left(\sum x\right)^{2}"),
        ("x*samples*(x + y)", r"x \cdot \mathrm{samples} \cdot \left(x + y\right)"),
        ("tau*x", r"\tau x"),
    ],
)
def test_sums_absolute_values_and_words_print_as_mathematics(rhs, printed):
    assert equation_latex(parse_eq(rhs, parameters=["x", "y", "samples", "tau"], evaluate=False)) == printed


def test_a_word_with_a_declared_symbol_prints_as_that_symbol():
    product = parse_eq("x*samples", parameters=["x", "samples"], evaluate=False)
    assert equation_latex(product, symbol_names={Symbol("samples"): "f_s"}) == "x f_s"

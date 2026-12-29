# Copyright © 2026 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""How a name is typeset (`tvbo.specify.equations.latex.latex`), the one printer every report and plot label goes through."""

import re
from pathlib import Path

import pytest
from sympy import Function, Symbol

import tvbo
from tvbo.report.document import model_equations_latex
from tvbo.report.document.values import symbol_latex
from tvbo.specify.datamodel import Dynamics
from tvbo.specify.equations.latex import latex


@pytest.mark.parametrize(
    ("name", "typeset"),
    [
        ("local_coupling", "c_{local}"),
        ("empirical_fc", r"\mathrm{empirical}_{fc}"),
        ("c_electrical", "c_{electrical}"),
        ("w_local", "w_{local}"),
        ("xbar", r"\bar{x}"),
        ("x1hat", r"\hat{x1}"),
        ("alphahatdot", r"\dot{\hat{\alpha}}"),
        ("lamdabar", r"\bar{\lambda}"),
        ("tau_xbar", r"\tau_{\bar{x}}"),
        ("w_{+}", "w_{+}"),
    ],
)
def test_an_ending_is_an_accent_on_a_letter_and_part_of_a_word(name, typeset):
    assert latex(Symbol(name)) == symbol_latex(name) == typeset


def test_a_function_is_named_by_the_same_rule():
    assert latex(Function("empirical")(Symbol("x"))) == r"\operatorname{empirical}{\left(x \right)}"


def test_the_local_input_of_a_model_reads_as_the_coupling_it_is():
    equations = " ".join(model_equations_latex(Dynamics.from_db("JansenRit")))
    assert "c_{local}" in equations and "mathcal" not in equations


def test_no_module_prints_names_with_sympys_own_printer():
    """SymPy's ``latex`` reads ``local`` as a calligraphic letter, so a module that imports it typesets names apart from the rest."""
    package = Path(tvbo.__file__).parent
    sources = [path for pattern in ("*.py", "*.mako") for path in package.rglob(pattern) if "datamodel" not in path.parts]
    sympys_own = re.compile(r"\b(?:sympy|sp)\.latex\(|from sympy[.\w]* import (?:\([^)]*|[^\n]*)\blatex\b")
    assert not [str(path.relative_to(package)) for path in sources if sympys_own.search(path.read_text())]

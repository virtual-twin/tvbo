# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

r"""How the reports set an equation of a recipe as LaTeX: SymPy's printer, which also knows the names a recipe writes in lower case and sets a name that is a word upright."""

from __future__ import annotations

import re

from sympy.core.function import AppliedUndef
from sympy.printing.latex import LatexPrinter
from sympy.printing.precedence import PRECEDENCE

SUMS = ("sum", "sum_axis")
"""The names a recipe sums an array under."""


def is_word(tex: str) -> bool:
    """Whether *tex*, a printed symbol, has three letters or more before its index, so that italics would read as a product of letters, unlike a short sign such as `dt`."""
    return re.match(r"[A-Za-z]{3}", tex) is not None


class EquationPrinter(LatexPrinter):
    r"""SymPy's LaTeX printer with three additions: ``abs(x)`` prints as ``\left|x\right|``, ``sum(x)`` and ``sum(x, time)`` as ``\sum x`` and ``\sum_{\mathrm{time}} x``, all functions SymPy does not know, and a symbol that is a word stands upright, ``\mathrm{samples}``. A display symbol given in ``symbol_names`` stays as given."""

    def _print_Symbol(self, expr, style="plain"):
        tex = super()._print_Symbol(expr, style)
        if expr in self._settings["symbol_names"] or not is_word(tex):
            return tex
        return re.sub(r"^[A-Za-z]+", lambda name: rf"\mathrm{{{name[0]}}}", tex)

    def _print_Function(self, expr, exp=None):
        name = expr.func.__name__ if isinstance(expr, AppliedUndef) else None
        if name == "abs" and len(expr.args) == 1:
            return self._print_Abs(expr, exp)
        if name in SUMS:
            total = self._total(*expr.args)
            return total if exp is None else rf"\left({total}\right)^{{{exp}}}"
        return super()._print_Function(expr, exp)

    def _total(self, summand, *along) -> str:
        """The sum of *summand*, under the sign the axes it runs along, each a name or a position."""
        axes = ", ".join(rf"\mathrm{{{a if a.is_Symbol else f'axis {a}'}}}" for a in along)
        under = "_{" + re.sub("[ _]", r"\\ ", axes) + "}" if axes else ""
        return rf"\sum{under} {self.parenthesize(summand, PRECEDENCE['Add'])}"

    def _needs_mul_brackets(self, expr, first=False, last=False) -> bool:
        """A sum before another factor stands in brackets, so that the factor is not read as part of the summand."""
        is_sum = isinstance(expr, AppliedUndef) and expr.func.__name__ in SUMS
        return (is_sum and not last) or super()._needs_mul_brackets(expr, first, last)

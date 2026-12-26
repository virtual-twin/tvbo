"""A model's expressions written in LEMS."""

from __future__ import annotations

import re

from sympy import Eq, Piecewise, S, Symbol, piecewise_fold

from tvbo.generate.backends.neuroml.clock import on_the_measurement_clock
from tvbo.generate.printing.code import render_expression
from tvbo.generate.printing.lems import LEMSPrinter
from tvbo.specify.equations.expression import function_bodies, parse_eq
from tvbo.specify.equations.inlining import inline_functions

_COMPARISONS = {"!=": ".neq.", ">=": ".geq.", "<=": ".leq.", "==": ".eq.", ">": ".gt.", "<": ".lt."}
_WRITTEN_IN_LEMS = re.compile(r"\.(gt|lt|geq|leq|eq|neq)\.", re.IGNORECASE)
"""LEMS spells comparisons `.gt.`, `.leq.` and so on, which SymPy cannot parse."""


def comparisons_to_lems(text: str) -> str:
    """*text* with Python's comparison operators spelled as LEMS spells them (``v >= thresh`` as ``v .geq. thresh``) and nothing else changed."""
    return " ".join(re.sub(r"[!<>=]=|[<>]", lambda found: f" {_COMPARISONS[found[0]]} ", text).split())


def comparisons_to_python(text: str) -> str:
    """The inverse of `comparisons_to_lems`."""
    python = {lems: operator for operator, lems in _COMPARISONS.items()}
    return _WRITTEN_IN_LEMS.sub(lambda found: python[found[0].lower()], text)


def negated(condition: str) -> str:
    """The LEMS *condition* that holds where the one given does not, for a single comparison of order."""
    opposite = {".gt.": ".leq.", ".leq.": ".gt.", ".lt.": ".geq.", ".geq.": ".lt."}
    return _WRITTEN_IN_LEMS.sub(lambda found: opposite[found[0].lower()], condition)


class Expressions:
    """The expressions of one component type as LEMS writes them.

    An expression is parsed under the names of the model, has each call to one of the model's functions replaced by its body, since LEMS has no functions of a user's own, and reads ``t`` on the measurement clock (`on_the_measurement_clock`). A variable named like a function of LEMS is renamed (`renamed`).

    Args:
        dynamics: The model, for its functions.
        names: Every name an expression may read.
        clock: The run's clock.
        in_model_time: Whether the equations are plain numbers in the model's time unit, so that ``t`` is read as one too.
    """

    def __init__(self, dynamics, names, clock, in_model_time: bool):
        self._functions, self._bodies = list(dynamics.functions or {}), function_bodies(dynamics)
        self._clock, self._in_model_time = clock, in_model_time
        self._names = [str(name) for name in names]
        self._renamed = {name: self.renamed(name) for name in self._names if self.renamed(name) != name}

    @staticmethod
    def renamed(name: str) -> str:
        """*name* as a LEMS document holds it: with ``_dv`` behind it where LEMS has a function of that name."""
        return f"{name}_dv" if name in LEMSPrinter.LEMS_FUNCTIONS else str(name)

    def _parsed(self, stated):
        return parse_eq(stated, parameters=self._names, functions=self._functions)

    def text(self, stated) -> str:
        """*stated*, an expression, its text or an `Equation`, as LEMS; text already written in LEMS, as a model read from a LEMS file holds it, stays as written."""
        text = stated if isinstance(stated, str) else getattr(stated, "rhs", None)
        if not (isinstance(text, str) and _WRITTEN_IN_LEMS.search(text)):
            expression = inline_functions(self._parsed(stated), self._bodies)
            expression = expression.subs({Symbol(old): Symbol(new) for old, new in self._renamed.items()})
            text = render_expression(expression, format="lems", parameters=[*self._names, *self._renamed.values()])
        return on_the_measurement_clock(text, self._clock, in_model_time=self._in_model_time)

    def cases(self, stated) -> list[tuple[str | None, str]]:
        """The condition and the value of each piece of *stated*, ``None`` for the condition that always holds; empty where the expression has no pieces, and neither a `Min` nor a `Max` that LEMS writes as some."""
        text = getattr(stated, "rhs", stated)
        if isinstance(text, str) and _WRITTEN_IN_LEMS.search(text):
            return []
        expression = self._parsed(stated).rewrite(Piecewise)
        if expression.has(Piecewise) and not isinstance(expression, Piecewise):
            expression = piecewise_fold(expression)
        if not isinstance(expression, Piecewise):
            return []
        return [
            (None if condition == S.true else self.text(condition), self.text(value))
            for value, condition in expression.args
            if not isinstance(condition, Eq)
        ]

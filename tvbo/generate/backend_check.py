"""Read generated code back into SymPy and compare it with the specification.

The golden corpus freezes what each backend emits, so it reports that an output changed and says nothing about whether it was right. This module asks the other question: for one model and one backend, does every emitted right-hand side mean what the specification states? [`check_backend`](#tvbo.generate.backend_check.check_backend) parses the emitted source, rebuilds each state variable's derivative as a SymPy expression over the model's own symbols, and compares it with the specification's, one verdict per state variable.

The readers interpret the emitted text and share nothing with the printers that wrote it, which is what makes agreement evidence: Python's `ast` for the JAX, NumPy, TVB and tvboptim outputs, tree-sitter for Julia, and the standard XML parser for LEMS. A reader refuses what it does not understand by raising [`Unreadable`](#tvbo.generate.readers.expressions.Unreadable), and the verdict says so, because a construct skipped in silence would pass as agreement.

Two expressions are compared by subtracting them. A difference SymPy cancels to zero is a proof; otherwise both are evaluated at random points in 30-digit arithmetic, where agreement at every point is strong evidence and disagreement at one is a counterexample.
"""

from __future__ import annotations

import functools
import random
from dataclasses import dataclass, field
from typing import Any
from xml.etree import ElementTree

import mpmath
import sympy as sp
from sympy.core.function import AppliedUndef

from tvbo.generate.readers.expressions import (
    PRECISION,
    TOLERANCE,
    Unreadable,
    piecewise_of,
)
from tvbo.generate.readers.julia import read_julia
from tvbo.generate.readers.lems import read_lems
from tvbo.generate.readers.python import PYTHON_ENTRY, read_python
from tvbo.specify.equations.expression import function_bodies

EQUAL = "equal"
DIFFERS = "differs"
UNREAD = "unread"

SAMPLE_POINTS = 24
DRAWS_PER_POINT = 8
"""How many random points are drawn for each one that must evaluate to a real number on both sides."""


@dataclass
class Verdict:
    """Whether one state variable's emitted derivative matches the specification."""

    name: str
    status: str
    detail: str = ""
    specified: Any = None
    emitted: Any = None
    pinned: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.status == EQUAL


CHECKED_FORMATS = (*PYTHON_ENTRY, "julia", "neuroml")
"""The code formats a reader covers."""

READERS = {"python": read_python, "julia": read_julia, "xml": read_lems}
"""The reader for each output language a code format declares."""


def specified_derivatives(model) -> dict:
    """Each state variable's right-hand side as the specification states it, keyed by state variable.

    Derived parameters and derived variables stay as their symbols, and the comparison evaluates them from their own definitions. For a discrete system the right-hand side is the map itself.
    """
    form = model.symbolic_system.form()
    return {name: equation.rhs for name, equation in form["state-equations"].items()}


def _definitions(model) -> dict:
    """The model's derived quantities, `{symbol: expression}`, in an order where each follows what it reads."""
    form = model.symbolic_system.form()
    return {
        equation.lhs: equation.rhs
        for group in ("derived-parameters", "derived-variables")
        for equation in form[group].values()
    }


def _stand_in(application):
    """A concrete expression for a call SymPy cannot evaluate, the same for the same call on either side.

    `abs` and `where` have a meaning of their own: the parser keeps them as array functions, and they state the absolute value and the choice between two values.
    """
    if application.func.__name__ == "where":
        return piecewise_of(*application.args)
    if application.func.__name__ == "abs":
        return sp.Abs(*application.args)
    seed = sum(ord(character) for character in application.func.__name__)
    return sp.sin(seed + sum((position + sp.Rational(137, 100)) * a for position, a in enumerate(application.args)))


@functools.lru_cache(maxsize=4096)
def _compiled(concrete) -> tuple:
    """*concrete*'s free symbols in a fixed order, and the mpmath function of them it computes; the same for the same expression in any model."""
    symbols = tuple(sorted(concrete.free_symbols, key=str))
    return symbols, sp.lambdify(symbols, concrete, modules="mpmath", cse=True)


class _Comparison:
    """Compares expressions over one model's definitions at one fixed set of random points."""

    def __init__(self, model, pinned: dict):
        from tvbo.specify.equations.inlining import inline_functions

        self.inline_functions = inline_functions
        self.bodies = function_bodies(model)
        self.definitions = _definitions(model)
        self.pinned = pinned
        self.random = random.Random(0)
        self.points: list[dict] = []
        self.compiled: dict = {}

    def point(self, index: int, symbols) -> dict:
        """Sample point *index*, extended to cover *symbols*: inputs drawn at random, definitions evaluated from them.

        Odd points draw every input positive, where the roots and logarithms of a model written for positive rates and time constants stay real; even points draw both signs, which is what reaches both sides of a threshold.
        """
        while len(self.points) <= index:
            self.points.append({symbol: mpmath.mpmathify(value) for symbol, value in self.pinned.items()})
        point = self.points[index]
        for symbol in symbols:
            if symbol in point:
                continue
            if symbol in self.definitions:
                point[symbol] = self.evaluate(self.definitions[symbol], index)
            else:
                point[symbol] = mpmath.mpf(self.random.uniform(0.1 if index % 2 else -2, 2))
        return point

    def evaluate(self, expression, index: int):
        """The value of *expression* at sample point *index*."""
        if expression not in self.compiled:
            inlined = self.inline_functions(expression, self.bodies)
            self.compiled[expression] = _compiled(inlined.replace(lambda e: isinstance(e, AppliedUndef), _stand_in))
        symbols, function = self.compiled[expression]
        point = self.point(index, symbols)
        return function(*[point[symbol] for symbol in symbols])

    def real_value(self, expression, index: int):
        """The value of *expression* at sample point *index* when it is a finite real number, else `None`; a complex value whose imaginary part vanishes, as `sqrt(k/m)**2` at a negative `m`, is real."""
        try:
            value = mpmath.mpmathify(self.evaluate(expression, index))
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        if isinstance(value, mpmath.mpc) and abs(value.imag) <= TOLERANCE * max(1, abs(value.real)):
            value = value.real
        return value if isinstance(value, mpmath.mpf) and mpmath.isfinite(value) else None

    def verdict(self, name: str, specified, emitted) -> Verdict:
        """Equal when the two are one expression, or agree at every sample point where either is a finite real number.

        A point where only one side is a finite real number is a difference: an emitted `sqrt(x)` for a specified `sqrt(Abs(x))` differs wherever `x` is negative. Inputs the code fixes to a constant are fixed in the specification too, and named in the verdict.
        """
        common = {"name": name, "specified": specified, "emitted": emitted, "pinned": self.pinned}
        fixed = ", ".join(f"{symbol} = {value}" for symbol, value in self.pinned.items())
        but = f"; the code fixes {fixed}" if fixed else ""
        if specified.xreplace(self.pinned) == emitted:
            return Verdict(status=EQUAL, detail=f"the same expression{but}", **common)
        compared = 0
        with mpmath.workdps(PRECISION):
            for index in range(SAMPLE_POINTS * DRAWS_PER_POINT):
                if compared == SAMPLE_POINTS:
                    break
                expected, found = self.real_value(specified, index), self.real_value(emitted, index)
                if expected is None and found is None:
                    continue
                compared += 1
                if expected is None or found is None or abs(expected - found) > TOLERANCE * max(1, abs(expected)):
                    read = specified.free_symbols | emitted.free_symbols
                    at = {str(symbol): mpmath.nstr(value, 6) for symbol, value in self.points[index].items() if symbol in read}
                    spelled = ["no real number" if value is None else mpmath.nstr(value, 12) for value in (expected, found)]
                    detail = f"specified {spelled[0]}, emitted {spelled[1]} at {at}{but}"
                    return Verdict(status=DIFFERS, detail=detail, **common)
        if compared < SAMPLE_POINTS // 2:
            detail = f"only {compared} of {SAMPLE_POINTS * DRAWS_PER_POINT} random points evaluate to a real number"
            return Verdict(status=UNREAD, detail=detail, **common)
        return Verdict(status=EQUAL, detail=f"agrees at {compared} random points{but}", **common)


def check_backend(model, format: str, code: str | None = None) -> list[Verdict]:
    """Per-state-variable verdicts on whether *format*'s generated code states the model's equations.

    Args:
        model: The `Dynamics` whose specification is the reference.
        format: A code format `Dynamics.render` accepts, e.g. `"jax"`, `"tvb"`, `"julia"` or `"neuroml"`.
        code: Source to check in place of a fresh render, e.g. a frozen reference or a hand-edited file.

    Returns:
        One [`Verdict`](#tvbo.generate.backend_check.Verdict) per state variable. `equal` means the emitted derivative matches the specification, `differs` carries a point where the two disagree, and `unread` means the reader met something it does not interpret, named in `detail`.

    Raises:
        ValueError: If *format* emits a language no reader covers, or Python whose entry point no reader knows.
    """
    from tvbo.generate.parts import source_language

    language = source_language(format)
    if language not in READERS or language == "python" and format not in PYTHON_ENTRY:
        raise ValueError(f"Format '{format}' emits {language or 'unformatted'} output in a layout no reader covers.")
    specified = specified_derivatives(model)
    try:
        readback = READERS[language](model.render(format=format) if code is None else code, model, format)
    except (Unreadable, SyntaxError, ElementTree.ParseError) as error:
        return [Verdict(name, UNREAD, str(error), expression) for name, expression in specified.items()]
    comparison = _Comparison(model, readback.pinned)
    verdicts = []
    for name, expression in specified.items():
        if name not in readback.derivatives:
            verdicts.append(Verdict(name, DIFFERS, "the code computes no derivative for it", expression))
        else:
            verdicts.append(comparison.verdict(name, expression, readback.derivatives[name]))
    return verdicts

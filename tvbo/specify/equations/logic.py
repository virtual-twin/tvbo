# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

r"""Statements in symbols: the formulas of an argument, read by SymPy as every other equation of tvbo is.

A formula uses the symbols its argument declares (`Symbol`) and the signs of logic. SymPy brings `And`, `Or`, `Not`, `Implies` and `Equivalent`; `LOGIC` adds what it lacks: `ForAll(x, D, statement)` and `Exists(x, D, statement)`, each with or without the set `D` its item is taken from, `Element(x, D)`, `Subset(A, B)` and `Union(A, B)`. A property or a relation is a truth value and combines with these; a function, a quantity or a set is not, so `And(Dep(r), Complete(s, r))` is refused.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from sympy import Basic, Function, Symbol
from sympy.logic.boolalg import Boolean
from sympy.printing.precedence import PRECEDENCE

from tvbo.specify.equations.array_functions import _typeset
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.equations.latex import latex
from tvbo.specify.records import as_list


def is_statement(formula) -> bool:
    """Whether *formula* is true or false, which the name of an item or a set alone is not."""
    return isinstance(formula, Boolean) and not isinstance(formula, Symbol)


def _statement(name: str, write: Callable, **slots) -> type:
    """A function called *name* whose value is a truth value and which prints as ``write(printer, *arguments)``."""
    return type(name, (Function, Boolean), {"_latex": lambda self, p, exp=None: write(p, *self.args), **slots})


def _between(sign: str) -> Callable:
    """The writer of arguments with *sign* between them."""
    return lambda p, *args: f" {sign} ".join(p.parenthesize(a, PRECEDENCE["Relational"]) for a in args)


def _word(name: str, face: str) -> str:
    r"""The *name* of a symbol as a word in the typeface *face* (``\mathsf``)."""
    return rf"{face}{{{name}}}".replace("_", r"\_")


def _applied(word: str) -> Callable:
    """The writer of arguments in brackets after *word*."""
    return lambda p, *args: rf"{word}\left({', '.join(map(p._print, args))}\right)"


def _quantifier(name: str, sign: str) -> type:
    """The quantifier *name*, whose arguments are the item it binds, the set the item is taken from where one is given, and the statement."""

    def write(p, item, *rest):
        *domain, statement = map(p._print, rest)
        bound = r" \in ".join([p._print(item), *domain])
        return rf"{sign}\, {bound} : {statement}"

    def refuse(cls, *args):
        if not isinstance(args[0], Symbol) or not is_statement(args[-1]):
            raise ValueError(f"{name} takes an item, the set it is from where there is one, and a statement about it")

    return _statement(name, write, nargs=(2, 3), is_Boolean=True, eval=classmethod(refuse))


LOGIC = {
    "ForAll": _quantifier("ForAll", r"\forall"),
    "Exists": _quantifier("Exists", r"\exists"),
    "Element": _statement("Element", _between(r"\in"), nargs=2),
    "Subset": _statement("Subset", _between(r"\subseteq"), nargs=2),
    "Union": _typeset("Union", _between(r"\cup")),
}
"""The signs of logic and of sets that SymPy has no function for, by the name a formula calls them by."""

VOCABULARY = LOGIC.keys() | set("And Or Not Implies Equivalent and or not true false abs min max sum sqrt exp log".split())
"""The names a formula may use without declaring them. SymPy knows many more, among them ``E`` for Euler's number and ``N`` for a numerical value, and would read a symbol nobody declared as one of those."""

_NAME = re.compile(r"\b[^\W\d]\w*")

_APPLIED = {
    "function": lambda name, tex: _typeset(name, _applied(tex or _word(name, r"\mathrm"))),
    "quantity": lambda name, tex: _typeset(name, _applied(tex or latex(Symbol(name)))),
    "property": lambda name, tex: _statement(name, _applied(tex or _word(name, r"\mathsf"))),
    "relation": lambda name, tex: _statement(name, _between(tex or r"\mathrel{" + _word(name, r"\mathsf") + "}"), nargs=2),
}
"""What a symbol of each kind that takes arguments becomes, given its name and its LaTeX."""


def formula_scope(symbols: Iterable) -> tuple[dict, dict]:
    """The *symbols* of an argument as what a formula reads bare and what it calls, by name, for :func:`parse_formula`; a quantity can be both."""
    kinds = {s.name: (str(s.kind), s.symbol) for s in symbols}
    read = {name: Symbol(name) for name, (kind, _) in kinds.items() if kind in ("set", "item", "quantity")}
    called = {name: _APPLIED[kind](name, tex) for name, (kind, tex) in kinds.items() if kind in _APPLIED}
    return read, called


def parse_formula(text: str, scope: tuple[dict, dict]) -> Basic:
    """The formula *text* as a SymPy expression in the symbols of *scope* (:func:`formula_scope`).

    Raises:
        ValueError: It is no formula, uses a symbol nobody declared, or puts something that is neither true nor false where a statement belongs.
    """
    read, called = scope
    if undeclared := set(_NAME.findall(text)) - read.keys() - called.keys() - VOCABULARY:
        raise ValueError(f"{text!r} uses {', '.join(sorted(undeclared))}, which the argument does not declare as a symbol")
    try:
        return parse_eq(text, parameters=read, functions={**LOGIC, **called})
    except (TypeError, AttributeError) as error:
        raise ValueError(f"{text!r}: {error}") from error


def formula_latex(equation, symbols: Iterable) -> str:
    r"""*equation* in the declared *symbols* as LaTeX. With a left-hand side it is a definition: a property holds exactly when the right-hand side does (``\iff``), and anything else equals it."""
    symbols = as_list(symbols)
    scope = formula_scope(symbols)
    names = {Symbol(s.name): s.symbol for s in symbols if s.symbol}
    right = parse_formula(equation.rhs, scope)
    printed = latex(right, symbol_names=names)
    if not equation.lhs:
        return printed
    sign = r"\iff" if is_statement(right) else "="
    return f"{latex(parse_formula(equation.lhs, scope), symbol_names=names)} {sign} {printed}"

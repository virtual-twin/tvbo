# Copyright © 2026 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""LaTeX read as TVBO's own expression language, and expressions printed as LaTeX.

[`from_latex`](latex.qmd#tvbo.specify.equations.latex.from_latex) writes a formula as the text [`parse_eq`](expression.qmd#tvbo.specify.equations.expression.parse_eq) reads, so a LaTeX equation means what the same equation written out does. LaTeX alone cannot say whether ``S(x)`` applies a function or multiplies, or whether ``ab`` is one name or two; the names the caller declares decide both. [`latex`](latex.qmd#tvbo.specify.equations.latex.latex) is the way back, SymPy's printer with TVBO's reading of a name.
"""

from __future__ import annotations

import re
from collections.abc import Collection

from sympy.core.function import AppliedUndef
from sympy.printing.conventions import split_super_sub
from sympy.printing.latex import LatexPrinter, greek_letters_set, modifier_dict, tex_greek_dictionary, translate
from sympy.printing.precedence import PRECEDENCE

_TOKEN = re.compile(r"\\\\|\\[A-Za-z]+|\\.|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[A-Za-z][A-Za-z0-9]*|\S")
_SPACING = {"\\,", "\\;", "\\:", "\\!", "\\ ", "~", "\\quad", "\\qquad", "\\left", "\\right", "\\displaystyle", "\\limits"}
_GREEK = greek_letters_set | {name for name, tex in tex_greek_dictionary.items() if tex == f"\\{name}"}
_FUNCTIONS = {
    **{name: name for name in "exp log sin cos tan cot sec csc sinh cosh tanh coth".split()},
    "ln": "log",
    "arcsin": "asin",
    "arccos": "acos",
    "arctan": "atan",
    "max": "Max",
    "min": "Min",
}
_INVERSES = {name: f"a{name}" for name in ("sin", "cos", "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh", "coth")}
"""The functions whose power of -1 is their inverse, as in ``sin^{-1} x``."""
_OPERATORS = {**dict.fromkeys(("*", "\\cdot", "\\times", "\\ast"), "*"), "/": "/", "\\div": "/"}
_RELATIONS = {
    "<": "<",
    ">": ">",
    "=": "==",
    "\\lt": "<",
    "\\gt": ">",
    "\\le": "<=",
    "\\leq": "<=",
    "\\ge": ">=",
    "\\geq": ">=",
    "\\ne": "!=",
    "\\neq": "!=",
}
_CONNECTIVES = {"\\land": "and", "\\wedge": "and", "\\lor": "or", "\\vee": "or", "and": "and", "or": "or"}
_UPRIGHT = {"\\mathrm", "\\mathit", "\\text", "\\operatorname", "\\mathbf", "\\textrm", "\\mathsf"}
_BRACKETS = {"(": ")", "[": "]", "{": "}", "\\{": "\\}", "|": "|", "\\lvert": "\\rvert"}
_FRACTIONS = {"\\frac", "\\dfrac", "\\tfrac"}
_FACTORS = (_BRACKETS.keys() - {"|"}) | _FRACTIONS | {"\\sqrt", "\\sum", "\\begin", "\\infty"}
"""The tokens other than names, numbers and functions that open a factor, so that one may follow another without an operator; a ``|`` there closes the bars around it."""


_MODIFIED = re.compile(rf"(.+?)(?:{'|'.join(modifier_dict)})+", re.IGNORECASE)
"""A name that ends as SymPy writes an accent or a typeface (``xbar``, ``alphahat``), and what stands before the ending."""


def _typeset(part: str) -> str:
    r"""*part* of a name as LaTeX: an ending is an accent or a typeface on one letter, numbered or not, or on a Greek one (``xbar`` is ``\bar{x}``), and belongs to the word otherwise, where SymPy reads ``local`` as a calligraphic ``lo``."""
    modified = _MODIFIED.fullmatch(part)
    word = modified and not re.fullmatch(r".\d*", modified[1]) and translate(modified[1]) == modified[1]
    return part if word else translate(part)


_SUMS = ("sum", "sum_axis")
"""The names a recipe sums an array under."""

_WORD = re.compile(r"^[A-Za-z]{3,}")
"""A printed symbol that is a word before its index, three letters or more, which italics would show as a product of letters, unlike a short sign such as ``dt``."""


class _Printer(LatexPrinter):
    r"""SymPy's printer with the names typeset as :func:`latex` says, and with ``abs`` and ``sum``, which SymPy does not know in lower case, set as signs."""

    def _split_super_sub(self, name):
        if name == "local_coupling":
            return "c", [], ["local"]
        if name is None or "{" in name or self._settings["disable_split_super_sub"]:
            return super()._split_super_sub(name)
        base, supers, subs = split_super_sub(name)
        return _typeset(base), [*map(_typeset, supers)], [*map(_typeset, subs)]

    def _print_Symbol(self, expr, style="plain"):
        tex = super()._print_Symbol(expr, style)
        return tex if expr in self._settings["symbol_names"] else _WORD.sub(r"\\mathrm{\g<0>}", tex)

    def _print_Function(self, expr, exp=None):
        name = expr.func.__name__ if isinstance(expr, AppliedUndef) else None
        if name == "abs" and len(expr.args) == 1:
            return self._print_Abs(expr, exp)
        if name in _SUMS:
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
        is_sum = isinstance(expr, AppliedUndef) and expr.func.__name__ in _SUMS
        return (is_sum and not last) or super()._needs_mul_brackets(expr, first, last)


def latex(expr, **settings) -> str:
    r"""*expr* as LaTeX, with the settings of ``sympy.latex``: a name that is a word stands upright, ``\mathrm{samples}``, unless it is a letter with an accent or a display symbol of ``symbol_names``, and the reserved input ``local_coupling`` prints as ``c_{local}``; ``abs(x)`` prints as ``\left|x\right|``, ``sum(x)`` and ``sum(x, time)`` as ``\sum x`` and ``\sum_{\mathrm{time}} x``."""
    return _Printer(settings).doprint(expr)


_COMMAND = re.compile(r"\\[A-Za-z{|,;:!\\]")


def states_latex(text: str) -> bool:
    """Whether *text* holds a LaTeX command."""
    return bool(_COMMAND.search(text))


def from_latex(formula: str, names: Collection[str] = (), functions: Collection[str] = ()) -> str:
    r"""*formula* as an expression [`parse_eq`](expression.qmd#tvbo.specify.equations.expression.parse_eq) reads.

    A subscript is part of its name, braces dropped (``V_{th}`` is ``V_th``), but one that holds the index of a ``\sum`` around it indexes the name. Letters written together are the product of their letters where *names* declares each letter and not the whole, and one name otherwise. A name before a parenthesis applies the function it is in *functions* and multiplies otherwise; an upright one that *names* does not declare (``\operatorname{welch}(x)``) applies. ``e`` is Euler's number unless declared. A ``cases`` environment is a ``Piecewise`` whose last branch may state ``\text{otherwise}``.

    Args:
        formula: The LaTeX of an expression or a condition, without math delimiters.
        names: The parameters and variables the expression may read.
        functions: The functions it may apply.

    Raises:
        ValueError: The formula holds a command or a symbol that has no meaning here, or ends early; it is named.
    """
    reader = _Reader(formula, set(names), set(functions))
    text = reader.condition()
    if reader.peek():
        reader.refuse()
    return text


class _Reader:
    """A recursive descent over the tokens of one formula, each method returning the text of what it read."""

    def __init__(self, formula: str, names: set[str], functions: set[str]):
        self.formula, self.names, self.functions, self.declared = formula, names, functions, names | functions
        self.tokens = [t for t in _TOKEN.findall(formula) if t not in _SPACING]
        self.at = 0
        self.indices: set[str] = set()

    def peek(self) -> str:
        return self.tokens[self.at] if self.at < len(self.tokens) else ""

    def take(self, expected: str | None = None) -> str:
        token = self.peek()
        if not token or (expected is not None and token != expected):
            self.refuse(expected)
        self.at += 1
        return token

    def takes(self, *tokens: str) -> bool:
        """Whether one of *tokens* stands next, taken where it does."""
        if self.peek() not in tokens:
            return False
        self.at += 1
        return True

    def refuse(self, expected: str | None = None):
        found = repr(self.peek()) if self.peek() else "its end"
        wanted = f" where {expected!r} belongs" if expected else ""
        raise ValueError(f"the LaTeX formula {self.formula!r} cannot be read at {found}{wanted}.")

    def split(self, token: str) -> None:
        """Put the first character of *token*, the one that stands next, apart from the rest."""
        self.tokens[self.at : self.at + 1] = [token[0], *_TOKEN.findall(token[1:])]

    def braced(self) -> str:
        r"""What stands between braces, or the one symbol that stands without them, as in ``x^2`` and ``\frac12``."""
        if self.takes("{"):
            text = self.sum()
            self.take("}")
            return text
        if re.fullmatch(r"[A-Za-z0-9]{2,}|\d+[eE][+-]\d+", self.peek()):
            self.split(self.peek())
        return self.atom()

    def label(self) -> str:
        """The text of a subscript or an upright name, spaces, commas and braces dropped."""
        self.takes(*_UPRIGHT)
        if not self.takes("{"):
            return self.take().lstrip("\\")
        parts = []
        while not self.takes("}"):
            parts.append(self.label())
        return "".join(parts).replace(",", "")

    def word(self) -> str | None:
        """The upright text or the one token that stands next, taken; ``None`` at the end."""
        if self.takes(*_UPRIGHT):
            return self.label()
        return self.take() if self.peek() else None

    def connective(self) -> str | None:
        """The ``and`` or ``or`` that stands next, as a command or as upright text, taken; ``None``, and nothing taken, where none does."""
        start = self.at
        connective = _CONNECTIVES.get(self.word())
        if connective is None:
            self.at = start
        return connective

    def condition(self) -> str:
        text = self.relation()
        while word := self.connective():
            text = f"({text}) {word} ({self.relation()})"
        return text

    def relation(self) -> str:
        if self.takes("\\lnot", "\\neg"):
            return f"not ({self.relation()})"
        text = self.sum()
        while self.peek() in _RELATIONS:
            text += f" {_RELATIONS[self.take()]} {self.sum()}"
        return text

    def sum(self) -> str:
        text = self.term()
        while self.peek() in ("+", "-"):
            text += f" {self.take()} {self.term()}"
        return text

    def term(self) -> str:
        text = self.factor()
        while True:
            if self.peek() in _OPERATORS:
                operator = _OPERATORS[self.take()]
            elif self.starts_a_factor():
                operator = "*"
            else:
                return text
            text += operator + self.factor()

    def starts_a_factor(self) -> bool:
        token, start = self.peek(), self.at
        if token in _UPRIGHT:
            opens = self.connective() is None
            self.at = start
            return opens
        return token[:1].isalnum() or token in _FACTORS or token[1:] in _GREEK or token[1:] in _FUNCTIONS

    def factor(self) -> str:
        if self.peek() in ("+", "-"):
            return f"({self.take()}{self.factor()})"
        return self.atom() + self.power()

    def power(self) -> str:
        return f"**({self.braced()})" if self.takes("^") else ""

    def atom(self) -> str:
        token = self.take()
        if token[0].isdigit() or (token[0] == "." and len(token) > 1):
            return token
        if token in _BRACKETS:
            text = self.sum()
            self.take(_BRACKETS[token])
            return f"Abs({text})" if token in ("|", "\\lvert") else f"({text})"
        if token in _FRACTIONS:
            return f"(({self.braced()})/({self.braced()}))"
        if token == "\\sqrt":
            degree = None
            if self.takes("["):
                degree = self.sum()
                self.take("]")
            return f"(({self.braced()})**(1/({degree})))" if degree else f"sqrt({self.braced()})"
        if token == "\\sum":
            return self.summation()
        if token == "\\begin":
            return self.cases()
        if token == "\\infty":
            return "oo"
        if token in _UPRIGHT:
            label = self.label()
            if label in _FUNCTIONS and label not in self.names:
                return self.applied(label)
            name = self.subscripted(label)
            applies = self.peek() == "(" and (name in self.functions or name not in self.declared)
            return f"{name}({self.arguments()})" if applies else self.named(name)
        if token[1:] in _FUNCTIONS:
            return self.applied(token[1:])
        if token[1:] in _GREEK:
            return self.named(self.subscripted(token[1:]))
        self.at -= 1
        if not token.isalnum():
            self.refuse()
        return self.letters()

    def applied(self, command: str) -> str:
        r"""The function *command* names, applied to the parenthesis that follows or, without one, to the numbers and names that follow without an operator, as ``\sin 2\pi f t`` is the sine of the whole product. ``\max`` and ``\min`` of one argument reduce it, of several compare them."""
        function, power = _FUNCTIONS[command], self.power()
        if power == "**((-1))":
            if command not in _INVERSES:
                self.refuse()
            function, power = _INVERSES[command], ""
        if self.peek() == "(":
            argument = self.arguments()
        else:
            argument = self.factor()
            while self.peek()[:1].isalnum() or self.peek()[1:] in _GREEK:
                argument += f"*{self.factor()}"
        if command in ("max", "min") and "," not in argument:
            function = command
        return f"{function}({argument}){power}"

    def letters(self) -> str:
        """The name that stands next, or the first letter of it where the letters are declared one by one and the name is not."""
        start, run = self.at, self.take()
        name = self.subscripted(run)
        if name not in self.declared and len(run) > 1 and set(run) <= self.declared:
            self.at = start
            self.split(run)
            name = self.subscripted(self.take())
        return self.named(name)

    def subscripted(self, name: str) -> str:
        """*name* with the subscript that follows it. It is part of the name, unless the name is not declared with it and it holds the index of a sum around it: alone or beside other single letters after a declared name (``w_{ij}``), or in arithmetic (``x_{i+1}``); then it indexes the name."""
        if not self.takes("_"):
            return name
        start = self.at
        subscript = self.label()
        full = f"{name}_{subscript}"
        letters = set(subscript)
        if full in self.declared or not self.indices & letters:
            return full
        if not subscript.isalnum():
            self.at = start
            return f"{name}[{self.braced()}]"
        if letters <= self.indices or (name in self.declared and len(subscript) == 2):
            return f"{name}[{', '.join(subscript)}]"
        return full

    def named(self, name: str) -> str:
        """*name* as the caller spells it, applied to the parenthesis that follows where it is a function."""
        if name in self.functions and self.peek() == "(":
            return f"{name}({self.arguments()})"
        return name if name in self.declared else {"e": "E", "lambda": "lamda"}.get(name, name)

    def arguments(self) -> str:
        self.take("(")
        arguments = [self.sum()]
        while self.takes(","):
            arguments.append(self.sum())
        self.take(")")
        return ", ".join(arguments)

    def summation(self) -> str:
        r"""``\sum_{i=1}^{n}`` over the term that follows it."""
        self.take("_")
        self.take("{")
        index = self.take()
        self.take("=")
        lower = self.sum()
        self.take("}")
        self.take("^")
        upper = self.braced()
        outer, self.indices = self.indices, self.indices | {index}
        body = self.term()
        self.indices = outer
        return f"Sum({body}, ({index}, {lower}, {upper}))"

    def cases(self) -> str:
        self.environment()
        branches = []
        while not self.takes("\\end"):
            value = self.sum()
            self.takes(",")
            branches.append(f"({value}, {self.case_condition()})")
            self.takes("\\\\")
        self.environment()
        return f"Piecewise({', '.join(branches)})"

    def environment(self) -> None:
        if self.label() != "cases":
            raise ValueError(
                f"the LaTeX formula {self.formula!r} opens or closes an environment other than `cases`, which has no meaning here."
            )

    def case_condition(self) -> str:
        """The condition of one branch, an upright ``if``, ``for`` or ``when`` before it dropped, or ``True`` for the branch that states ``otherwise``, ``else`` or nothing."""
        if not self.takes("&") or self.peek() in ("\\\\", "\\end"):
            return "True"
        start, word = self.at, self.word()
        if word in ("otherwise", "else"):
            return "True"
        if word not in ("if", "for", "when"):
            self.at = start
        return self.condition()

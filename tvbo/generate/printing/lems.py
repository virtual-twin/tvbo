"""The printer of LEMS expressions."""

import math
from typing import ClassVar

from sympy import S
from sympy.printing import StrPrinter
from sympy.printing.precedence import PRECEDENCE


class LEMSPrinter(StrPrinter):
    """Printer for LEMS (Low Entropy Model Specification) math expressions.

    Key differences from plain StrPrinter:
    - Powers use ``^`` instead of ``**``
    - Natural log is ``log`` (both SymPy and LEMS ``log`` are natural log)
    - ``abs`` instead of ``Abs``
    - ``sign(x)`` → ``(H(x) - H(-1*x))`` (Heaviside decomposition)
    - ``Mod(x, y)`` → ``(x + y*ceil(-(x/y)))``
    - Relational operators use LEMS dot-notation: ``.gt.``, ``.geq.``, ``.lt.``,
      ``.leq.``, ``.eq.``, ``.neq.``
    - Boolean operators: ``.and.``, ``.or.``, ``.not.``
    - ``Piecewise`` rendered as a sum of terms gated by 0/1 indicators built from ``H``

    Parameters
    ----------
    settings : dict, optional
        Printer settings.  Recognised key:

        ``parameters`` : list of str
            Model symbol names.  When a SymPy ``Function`` whose name matches a parameter is encountered, it is printed as implicit multiplication (``gamma*x``) instead of a function call (``gamma(x)``).  This defends against symbols that were parsed without proper ``parameters=`` overrides.
    """

    # SymPy function name → LEMS function name
    _lems_functions = {
        "Abs": "abs",
        "ceiling": "ceil",
        "Heaviside": "H",
    }

    LEMS_FUNCTIONS = frozenset(
        {"abs", "ceil", "cos", "cosh", "exp", "factorial", "H", "ln", "log", "random", "sin", "sinh", "sqrt", "tan", "tanh"}
    )
    """Every function a LEMS expression may call: the ones jLEMS, the reference engine, evaluates."""

    def __init__(self, settings=None):
        settings = dict(settings or {})
        params = settings.pop("parameters", [])
        super().__init__(settings)
        self._model_params = set(params)

    def _print_Pow(self, expr):
        from sympy.core.numbers import equal_valued
        from sympy.printing.precedence import precedence

        PREC = precedence(expr)
        if equal_valued(expr.exp, 0.5):
            return f"sqrt({self._print(expr.base)})"
        if equal_valued(expr.exp, -0.5):
            return f"1/sqrt({self._print(expr.base)})"
        if equal_valued(expr.exp, -1):
            return f"1/{self.parenthesize(expr.base, PREC)}"
        return f"{self.parenthesize(expr.base, PREC)}^{self.parenthesize(expr.exp, PREC)}"

    def _print_log(self, expr):
        # SymPy log() is natural log; LEMS log() is also natural log
        if len(expr.args) == 1:
            return f"log({self._print(expr.args[0])})"
        # log(x, base) — change of base via natural log
        return f"(log({self._print(expr.args[0])}) / log({self._print(expr.args[1])}))"

    def _print_Pi(self, expr):
        return repr(math.pi)  # LEMS names no constants, so `pi` would be an unbound variable

    def _print_Exp1(self, expr):
        return repr(math.e)

    def _print_sign(self, expr):
        # sign(x) = H(x) - H(-x) using LEMS built-in Heaviside
        arg = self._print(expr.args[0])
        return f"(H({arg}) - H(-1*{arg}))"

    def _print_Mod(self, expr):
        # Mod(x, y) = x + y*ceil(-(x/y))  [floor = -ceil(-x)]
        x = self._print(expr.args[0])
        y = self._print(expr.args[1])
        return f"({x} + {y}*ceil(-({x})/({y})))"

    def _print_Min(self, expr):
        return self._extremum(expr, lambda first, other: first <= other)

    def _print_Max(self, expr):
        return self._extremum(expr, lambda first, other: first >= other)

    def _extremum(self, expr, first_wins) -> str:
        """`Min` or `Max` as the `Piecewise` that picks its first argument where *first_wins* against the extremum of the rest, since LEMS has neither function."""
        from sympy import Piecewise

        first, *rest = expr.args
        other = expr.func(*rest) if len(rest) > 1 else rest[0]
        return self._print(Piecewise((first, first_wins(first, other)), (other, True)))

    def _print_Function(self, expr):
        name = expr.func.__name__
        # Safety net: if a model parameter was mis-parsed as a function call (e.g. gamma(x) instead of gamma*x), treat as multiplication.
        if self._model_params and name in self._model_params:
            args = "*".join(self._print(a) for a in expr.args)
            return f"{name}*{args}" if args else name
        lems_name = self._lems_functions.get(name, name)
        if lems_name not in self.LEMS_FUNCTIONS:
            raise ValueError(
                f"LEMS has no function `{lems_name}`, so {expr} cannot be written in LEMS; its functions are {', '.join(sorted(self.LEMS_FUNCTIONS))}."
            )
        args = ", ".join(self._print(a) for a in expr.args)
        return f"{lems_name}({args})"

    # ── Relational operators ───────────────────────────────────────────

    _RELATIONS: ClassVar[dict[str, str]] = {
        ">": ".gt.",
        ">=": ".geq.",
        "<": ".lt.",
        "<=": ".leq.",
        "==": ".eq.",
        "!=": ".neq.",
    }

    def _print_Relational(self, expr):
        return f"{self._print(expr.lhs)} {self._RELATIONS[expr.rel_op]} {self._print(expr.rhs)}"

    # ── Boolean operators ──────────────────────────────────────────────

    def _print_And(self, expr):
        return " .and. ".join(self.parenthesize(a, 0) for a in expr.args)

    def _print_Or(self, expr):
        return " .or. ".join(self.parenthesize(a, 0) for a in expr.args)

    def _print_Not(self, expr):
        return f".not. {self.parenthesize(expr.args[0], 0)}"

    # ── Piecewise → Heaviside product ─────────────────────────────────

    def _print_Piecewise(self, expr):
        """Lower an ordered `Piecewise` to a sum of indicator-gated terms.

        LEMS has no ternary and no `Piecewise`, so each branch becomes `indicator * value` and the branches are summed, the indicator being the condition as a number: see `_indicator`. `Piecewise` is *first match wins*, so a term is only reached when no earlier condition held — hence the `(1 - earlier)` factors. The final `True` branch is gated by all of them and nothing else.

        Summing the terms un-gated is correct only when the default is zero and the conditions are mutually exclusive. Otherwise the else-branch is added to whichever branch was taken: `TentMap` evaluated to `mu*x + mu*(1 - x)` on its whole lower arm, and `Hopfield` added its entire un-thresholded term to the thresholded one.

        A zero default is dropped: it contributes nothing to a sum, and emitting it would append a `(1 - H(…)) * 0` tail to every single-branch expression.

        Bracketing is not decided here — see `parenthesize`, which tells an enclosing operator that this output binds like the sum it is.
        """
        from sympy import S as sympy_S

        terms, taken = [], []
        for val, cond in expr.args:
            unreached = "".join(f"(1 - {c}) * " for c in taken)
            value = self.parenthesize(val, PRECEDENCE["Mul"])
            if cond == sympy_S.true:
                if not val.is_zero:
                    terms.append(f"{unreached}{value}" if unreached else value)
                break
            condition = self._indicator(cond)
            if not val.is_zero:
                terms.append(f"{unreached}{condition} * {value}")
            taken.append(condition)
        return " + ".join(terms) if terms else "0"

    def _indicator(self, condition) -> str:
        """*condition* as a LEMS expression that is 1 where it holds and 0 where it does not.

        LEMS's `H` takes a number, not a condition: jLEMS rejects `H(x .lt. 0.5)` with "Wrong node type in function". It is also 0.5 at zero, in jLEMS and PyLEMS alike, so `H(b - a)` alone would take half of each branch where `a` equals `b`. Shifting it and stepping again removes the half: `H(H(d) - 0.75)` is 1 only for a positive `d`, and `H(H(d) - 0.25)` for a positive or zero one.

        Conjunction is a product, negation a complement and disjunction the complement of the product of complements, each exact on 0/1 operands.
        """
        from sympy import And, Eq, Ge, Gt, Le, Lt, Ne, Not, Or

        def step(difference, shift: str) -> str:
            return f"H(H({self._print(difference)}) - {shift})"

        if condition in (S.true, S.false):
            return "1" if condition == S.true else "0"
        if isinstance(condition, (Gt, Lt)):
            return step(condition.gts - condition.lts, "0.75")
        if isinstance(condition, (Ge, Le)):
            return step(condition.gts - condition.lts, "0.25")
        if isinstance(condition, Eq):
            return self._indicator(And(Ge(*condition.args), Le(*condition.args), evaluate=False))
        if isinstance(condition, Ne):
            return self._indicator(Not(Eq(*condition.args), evaluate=False))
        if isinstance(condition, And):
            return "(" + " * ".join(self._indicator(operand) for operand in condition.args) + ")"
        if isinstance(condition, Not):
            return f"(1 - {self._indicator(condition.args[0])})"
        if isinstance(condition, Or):
            return "(1 - " + " * ".join(f"(1 - {self._indicator(operand)})" for operand in condition.args) + ")"
        raise ValueError(f"LEMS has no arithmetic form for the condition {condition}.")

    def parenthesize(self, item, level, strict=False):
        """Bracket a `Piecewise` operand, or a `Min` or `Max` lowered to one, as the sum this printer renders it into.

        SymPy gives `Piecewise` `Func` precedence — right for the printers that emit `np.where(...)` or `ifelse(...)`, which really are atoms, and wrong here, where the output is `H(c) * a + (1 - H(c)) * b`. Without this an enclosing `Mul`, `Pow` or negation binds to the first arm alone.

        Declaring the precedence rather than wrapping in `_print_Piecewise` keeps the brackets to the contexts that need them: `parenthesize` is only ever called by an enclosing operator, so a top-level equation stays unwrapped.
        """
        from sympy import Max, Min, Piecewise

        if isinstance(item, (Piecewise, Min, Max)):
            printed = self._print(item)
            as_sum = PRECEDENCE["Add"]
            if as_sum < level or (not strict and as_sum <= level):
                return f"({printed})"
            return printed
        return super().parenthesize(item, level, strict)

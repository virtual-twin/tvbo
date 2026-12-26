"""The printer of Fortran code."""

import sympy.printing.fortran as spf
from sympy import Float, Function, N
from sympy.printing.codeprinter import CodePrinter


class FortranPrinter(spf.FCodePrinter):
    """Fortran code printer for TVBO symbolic expressions.

    Extends SymPy's `FCodePrinter` with free-form source, the Fortran 2003 standard, and array contraction disabled. Symbolic constants (`pi`, `E`, …) are emitted as plain double-precision literals instead of `parameter` declarations, which would be invalid in an expression context.

    Args:
        settings: Printer settings forwarded to the SymPy base printer;
            `source_format`, `standard`, and `contract` are defaulted.
    """

    def __init__(self, settings=None):
        settings = settings or {}
        settings.setdefault("source_format", "free")
        settings.setdefault("standard", 2003)
        settings.setdefault("contract", False)
        super().__init__(settings=settings)

    def _print_NumberSymbol(self, expr):
        """Render `pi` and `E` as plain double-precision literals.

        SymPy's `FCodePrinter` inlines them by emitting a `parameter (pi = ...)` declaration, which is not valid inside an expression: `F(1) = parameter (pi=...) pi*r`.
        """
        return self._settings.get("precision_str", "%.17g") % float(expr) + "d0"

    @staticmethod
    def _real(value):
        """*value* as a double literal where it is an integer one, which Fortran types INTEGER."""
        return Float(value) if value.is_Integer else value

    def _print_Piecewise(self, expr):
        """Render *expr* with every integer branch as a double literal.

        SymPy's `FCodePrinter` emits an expression-context Piecewise as nested ``merge(tsource, fsource, mask)`` calls, and ``merge`` requires both sources of one type and kind, so an integer branch beside a real one (``merge(0, aa*x, x < 0)``) does not compile.
        """
        branches = ((self._real(value), condition) for value, condition in expr.args)
        return super()._print_Piecewise(expr.func(*branches, evaluate=False))

    def _print_Function(self, expr):
        """Render a call with every integer argument as a double literal: the intrinsics a model calls take REAL arguments, so ``atan2(0, x)`` does not compile.

        SymPy's `FCodePrinter` evaluates constant arguments numerically first, which leaves an exact zero an integer.
        """
        call = expr.func(*(self._real(N(arg, self._settings["precision"])) for arg in expr.args))
        return CodePrinter._print_Function(self, call) if isinstance(call, Function) else self._print(call)

    def _print_MinMaxBase(self, expr):
        """Render ``max`` and ``min`` with every integer argument as a double literal: Fortran requires all their arguments of one type, so ``max(0, x)`` does not compile."""
        return CodePrinter._print_Function(self, expr.func(*(self._real(arg) for arg in expr.args)))

    _print_Catalan = _print_NumberSymbol
    _print_EulerGamma = _print_NumberSymbol
    _print_Exp1 = _print_NumberSymbol
    _print_GoldenRatio = _print_NumberSymbol
    _print_Pi = _print_NumberSymbol

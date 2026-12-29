"""The printers of Julia code: plain Julia and ModelingToolkit."""

import sympy.printing.julia as spj
from sympy import S
from sympy.printing.codeprinter import PrintMethodNotImplementedError

from tvbo.generate.printing.array_calls import ARRAY_FUNCTION_PRINTERS
from tvbo.generate.printing.array_names import ARRAY_FUNCTION_MAPPINGS
from tvbo.generate.printing.arrays import ArrayFunctionPrinterMixin
from tvbo.generate.printing.reserved import JuliaKeywordsMixin

# Ops Julia renders natively (slice/stride family + shape, the mode-axis contractions used by multi-mode models, and the linear-algebra primitives for streaming co-moment reducers); the rest defer to Julia's name-mappings (vcat/transpose/…) or graceful-degrade, so Julia output never regresses.
_JULIA_HANDLED_OPS = {
    "subsample",
    "slice_axis",
    "slice_from",
    "shape",
    "mode_dot",
    "mode_sum",
    "outer",
    "diag",
    "zero_diagonal",
    "matmul",
    "global_mean",
    "node_mean",
    "where",
}


class JuliaPrinter(JuliaKeywordsMixin, ArrayFunctionPrinterMixin, spj.JuliaCodePrinter):
    """Julia code printer for TVBO symbolic expressions.

    Extends SymPy's `JuliaCodePrinter` with the `ARRAY_FUNCTION_MAPPINGS["julia"]` vocabulary and Julia-specific overrides of the mixin's array primitives, which use 1-based, `end`-relative indexing. Runs strict, so a primitive this printer has no Julia form for raises `PrintMethodNotImplementedError` instead of printing a `# Not supported` comment into code that would then fail to compile, maps the legacy `atan2` name onto Julia's two-argument `atan`, and routes domain-restricted powers inside `Piecewise` branches through NaNMath.

    Args:
        settings: Printer settings forwarded to the SymPy base printer; `strict` defaults to `True`.
    """

    # Julia array functions are bare names (resolved via known_functions), not module-qualified.
    _module = ""

    def __init__(self, settings=None):
        settings = settings or {}
        settings.setdefault("strict", True)
        super().__init__(settings=settings)
        # Add array function mappings
        self.known_functions.update(ARRAY_FUNCTION_MAPPINGS["julia"])
        # SymPy's Julia printer still emits the pre-0.7 name ``atan2``; modern Julia spells the two-argument arctangent ``atan(y, x)`` (same arg order/semantics).
        self.known_functions["atan2"] = "atan"
        # Set while printing Piecewise branch bodies so domain-restricted powers are routed through NaNMath (see _print_Pow / _print_Piecewise).
        self._in_piecewise = False

    def _print_Function(self, expr):
        """Route only the ops with a clean Julia form through the shared handlers.

        The slice and stride family plus `shape` go through the mixin, which then calls the Julia-overridden primitives below. Everything else — `concatenate` to `vcat`, transposes, reductions — defers to Julia's own name mappings, so existing Julia output cannot regress. That means bypassing the mixin's catch-all `_print_Function`, which would route every registered op, by dispatching to the SymPy base directly.
        """
        name = expr.func.__name__
        if name == "diag" and expr.args:
            self._refuse_a_stack_of_matrices(expr.args[0])
        if name in _JULIA_HANDLED_OPS:
            return ARRAY_FUNCTION_PRINTERS[name](self, expr)
        return self._named_call(expr)

    def _print_Piecewise(self, expr):
        """Print a Piecewise, flagging its branch bodies as domain-unsafe.

        numpy/JAX evaluate every ``where`` branch and let out-of-domain ops yield NaN (harmlessly discarded by the select). Julia's ``ifelse`` is also eager, but its ``sqrt``/``^`` *throw* ``DomainError`` on a negative argument instead of returning NaN — so a dead branch (e.g. ``sqrt`` of a momentarily-negative discriminant) aborts the whole solve. Flag the bodies so ``_print_Pow`` routes domain-restricted powers through NaNMath and restores the numpy contract.
        """
        prev = self._in_piecewise
        self._in_piecewise = True
        try:
            return super()._print_Piecewise(expr)
        finally:
            self._in_piecewise = prev

    def _print_Pow(self, expr):
        """Route domain-restricted powers inside Piecewise branches through NaNMath.

        Only fractional exponents are affected (``sqrt`` = exp 1/2, ``x^(1/3)`` …), and only within a Piecewise body; integer powers and every non-Piecewise expression keep SymPy's default Julia rendering, so non-branching models are byte-for-byte unchanged. NaNMath results equal ``Base`` results for in-domain inputs, so this never alters valid numerics.
        """
        from sympy.core.numbers import equal_valued

        if self._in_piecewise:
            exp = expr.exp
            if equal_valued(exp, 0.5):
                return f"NaNMath.sqrt({self._print(expr.base)})"
            if expr.is_commutative and equal_valued(exp, -0.5):
                sym = "/" if expr.base.is_number else "./"
                return f"1 {sym} NaNMath.sqrt({self._print(expr.base)})"
            if getattr(exp, "is_number", False) and not exp.is_integer:
                return f"NaNMath.pow({self._print(expr.base)}, {self._print(exp)})"
        return spj.JuliaCodePrinter._print_Pow(self, expr)

    def _print_Indexed(self, expr):
        """Convert a real indexed object such as `A[i]` to Julia's 1-based indexing.

        A symbolic index is left alone: Python-centric logic produces 0-based indices, but without a concrete numeric value there is nothing safe to add one to. An index this printer has no Julia form for leaves the whole written as SymPy writes it; any other error, a reserved word's refusal among them, is raised.
        """
        try:
            return super()._print_Indexed(expr)
        except PrintMethodNotImplementedError:
            return str(expr)

    # --- Julia primitive overrides: 1-based, `end`-relative, column-major indexing ---
    def _where3(self, cond, a, b):
        """Julia's `ifelse`, which is what lets one `_print_Piecewise` serve every printer."""
        return f"ifelse({cond}, {a}, {b})"

    def _static_floor(self, x):
        """Julia is not traced, so a static ``floor`` is its ordinary one."""
        return f"floor({x})"

    def _minmax(self, name, args):
        """Julia takes `min`/`max` variadic, and carries no module prefix to qualify."""
        julia_name = {"minimum": "min", "maximum": "max"}[name]
        return f"{julia_name}({', '.join(self._print(arg) for arg in args)})"

    def _shape(self, base, axis):
        return f"size({base}, {axis + 1})"

    def _from_either_end(self, bound, size):
        return f"(_b -> _b < 0 ? max({size} + _b, 0) : min(_b, {size}))({bound})"

    def _mat_dot(self, a, b):
        # `dot(X, M)` is `result[j] = sum_i X[i]*M[i][j]`; `reduce(hcat, M)` is Mᵀ, so this reproduces it.
        return f"(reduce(hcat, {b}) * {a})"

    def _outer(self, a, b):
        # Column-vector outer product a_i b_j -> a * transpose(b) (real: == adjoint).
        return f"({a} * transpose({b}))"

    def _diag(self, base):
        return f"diag({base})"

    def _refuse_a_stack_of_matrices(self, m):
        """Refuse ``diag(M)`` of an operand *m* known to carry more than two axes, naming them: Julia's ``diag`` takes one matrix, and the diagonal of each matrix of a stack (:meth:`ArrayFunctionPrinterMixin._diag`) is printed for numpy and jax only."""
        known = self._operand_dims(m)
        if known is not None and len(known) > 2:
            raise ValueError(
                f"diag(M): `{m}` carries the axes {list(known)}; the diagonal of each matrix of a stack is printed for numpy and jax only, and Julia's `diag` takes one matrix."
            )

    def _zero_diagonal(self, base):
        # M - Diagonal(diag(M)) -> zero the main diagonal (needs `using LinearAlgebra`).
        return f"({base} - Diagonal(diag({base})))"

    def _matmul(self, a, b):
        # Parenthesize both operands (see the numpy/jax _matmul): Julia's `*`/`/` also left-associate, so matmul(A, B/c) must render A * (B/c), not (A * B)/c.
        return f"(({a}) * ({b}))"

    def _reduce_axis(self, fn, base, axis, keepdims=False):
        jl_fn = {"sum": "sum", "mean": "Statistics.mean"}.get(fn, fn)
        # Mode-axis reduction (``mode_sum``, axis -1) over a per-node mode vector reduces the whole vector to a scalar that broadcasts back through ``.+``/``.-``.
        if axis == -1:
            return f"{jl_fn}({base})"
        # General keepdims axis reduction (e.g. ``global_mean``, axis -2). The numpy axis (possibly negative) maps to a 1-based Julia dim at runtime; ``dims=`` keeps it.
        jl_dim = f"ndims({base}) {axis + 1:+d}" if axis < 0 else str(axis + 1)
        return f"{jl_fn}({base}, dims={jl_dim})"

    def _slice_text(self, start, stop, step=None):
        """The 1-based range Julia writes that slice as, its last index part of it."""
        first, last = "1" if start is None else f"{start} + 1", stop or "end"
        return f"{first}:{last}" if step is None else f"{first}:{step}:{last}"

    def _slice_axis(self, base, axis, start, stop, step=None):
        stride = None if step is None else self._print(step)
        bounds = self._slice_text(self._bound(base, axis, start), self._stop(base, axis, stop), stride)
        return f"selectdim({base}, {axis + 1}, {bounds})"

    def _slice_from(self, base, axis, start):
        return f"selectdim({base}, {axis + 1}, {self._slice_text(self._bound(base, axis, start), self._shape(base, axis))})"

    def _print_Add(self, expr, order=None):
        """Element-wise addition/subtraction (``.+`` / ``.-``).

        Unlike ``*``/``/``/``^`` (which the base Julia printer already emits as ``.*``/``./``/``.^``), scalar+array ``+``/``-`` is NOT auto-broadcast in Julia — ``[1,2] + 1`` raises ``MethodError``. Array-valued models (mode-coupling, quadrature vectors) mix scalar and vector terms, so we emit the dotted forms, which work uniformly for scalars and arrays.
        Mirrors the base printer's term ordering and sign handling.
        """
        from sympy.printing.precedence import precedence

        terms = self._as_ordered_terms(expr, order=order)
        prec = precedence(expr)
        parts = []
        for term in terms:
            t = self._print(term)
            if t.startswith("-") and not term.is_Add:
                sign = ".-"
                t = t[1:]
            else:
                sign = ".+"
            if precedence(term) < prec or term.is_Add:
                parts.extend([sign, f"({t})"])
            else:
                parts.extend([sign, t])
        sign = parts.pop(0)
        if sign == ".+":
            sign = ""
        elif sign == ".-":
            sign = "-"  # leading unary negation broadcasts fine in Julia
        return sign + " ".join(parts)


class MTKPrinter(JuliaPrinter):
    """Printer for ModelingToolkit.jl @mtkmodel equations.

    MTK equations are scalar symbolic, so we use plain ``+``, ``-``, ``*``, ``/``, ``^`` instead of Julia's element-wise ``.+``, ``.-``, ``.*``, ``./``, ``.^``.
    """

    def _print_Add(self, expr, order=None):
        # Plain +/-, bypassing JuliaPrinter's element-wise .+/.- override.
        return spj.JuliaCodePrinter._print_Add(self, expr, order=order)

    def _print_And(self, expr):
        """Conditions joined by ``&``: a symbolic condition has no truth value for ``&&`` to branch on."""
        return " & ".join(f"({self._print(condition)})" for condition in expr.args)

    def _print_Or(self, expr):
        """Conditions joined by ``|``, as `_print_And` joins them by ``&``."""
        return " | ".join(f"({self._print(condition)})" for condition in expr.args)

    def _print_Mul(self, expr):
        from sympy import Mul, Pow, Rational
        from sympy.printing.precedence import precedence

        if expr.is_number and expr.is_imaginary and expr.as_coeff_Mul()[0].is_integer:
            return f"{self._print(-S.ImaginaryUnit * expr)}im"

        prec = precedence(expr)

        c, e = expr.as_coeff_Mul()
        if c < 0:
            from sympy.core.mul import _keep_coeff

            expr = _keep_coeff(-c, e)
            sign = "-"
        else:
            sign = ""

        a = []  # numerator
        b = []  # denominator

        pow_paren = []
        if self.order not in ("old", "none"):
            args = expr.as_ordered_factors()
        else:
            args = Mul.make_args(expr)

        for item in args:
            if item.is_commutative and item.is_Pow and item.exp.is_Rational and item.exp.is_negative:
                if item.exp != -1:
                    b.append(Pow(item.base, -item.exp, evaluate=False))
                else:
                    if len(item.args[0].args) != 1 and isinstance(item.base, Mul):
                        pow_paren.append(item)
                    b.append(Pow(item.base, -item.exp))
            elif item.is_Rational and item is not S.Infinity and item.p == 1:
                b.append(Rational(item.q))
            else:
                a.append(item)

        a = a or [S.One]
        a_str = [self.parenthesize(x, prec) for x in a]
        b_str = [self.parenthesize(x, prec) for x in b]

        for item in pow_paren:
            if item.base in b:
                b_str[b.index(item.base)] = f"({b_str[b.index(item.base)]})"

        # Always scalar: use * and / (never .* or ./)
        def multjoin(a_str):
            return " * ".join(a_str)

        if not b:
            return sign + multjoin(a_str)
        elif len(b) == 1:
            return f"{sign + multjoin(a_str)} / {b_str[0]}"
        else:
            return f"{sign + multjoin(a_str)} / ({multjoin(b_str)})"

    def _print_Pow(self, expr):
        from sympy.core.numbers import equal_valued
        from sympy.printing.precedence import precedence

        PREC = precedence(expr)
        if equal_valued(expr.exp, 0.5):
            return f"sqrt({self._print(expr.base)})"
        if expr.is_commutative:
            if equal_valued(expr.exp, -0.5):
                return f"1 / sqrt({self._print(expr.base)})"
            if equal_valued(expr.exp, -1):
                return f"1 / {self.parenthesize(expr.base, PREC)}"
        # Symbolics.jl traces neither `.^` nor a NaNMath call.
        return f"{self.parenthesize(expr.base, PREC)} ^ {self.parenthesize(expr.exp, PREC)}"

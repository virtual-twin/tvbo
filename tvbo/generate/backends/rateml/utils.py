"""Code printers for generating RateML-style CUDA and Python from TVBO.

The LinkML datamodel already carries every piece of metadata a RateML template needs, so all this module adds is the printers that turn a sympy right-hand side into target-language source.

    <%
    from tvbo.generate.backends.rateml.utils import cuda_code, right_sides
    %>
    ${cuda_code(right_sides(model)[sv.name])}
"""

import sympy.printing.c as spc
from sympy import Derivative, Expr
from sympy.printing.pycode import PythonCodePrinter

from tvbo.generate.printing.code import _CKeywordsMixin, inline_functions
from tvbo.specify.equations.expression import function_bodies

KERNEL_NAMES = frozenset(
    "i_step n_node nh n_step n_work_items dt weights lengths params_pwi state_pwi tavg_pwi id size params state tavg rec_speed_dt crndst sqrt_dt "
    "dij_i dij wij i_node t i_n j_node global_speed global_coupling PI PI_2 INF NH WARP_SIZE".split()
)
"""The names the CUDA kernel defines itself (`tvbo-rateml-cuda.c.mako`), beside which a model declares no variable of its own; it also defines the slope `d<state>` of each state variable."""

# CUDA Code Printer


class CUDACodePrinter(_CKeywordsMixin, spc.C99CodePrinter):
    """CUDA code printer extending SymPy's C99 printer.

    Handles:
    - powf instead of pow for floats
    - CUDA math functions (expf, sinf, etc.)
    - PI/INF macros
    """

    printmethod = "_cuda_code"

    _default_settings = {
        **spc.C99CodePrinter._default_settings,
        "precision": None,  # Use powf, expf, etc.
    }

    # CUDA single-precision math functions
    _cuda_functions = {
        "exp": "expf",
        "log": "logf",
        "sin": "sinf",
        "cos": "cosf",
        "tan": "tanf",
        "asin": "asinf",
        "acos": "acosf",
        "atan": "atanf",
        "sqrt": "sqrtf",
        "abs": "fabsf",
        "tanh": "tanhf",
        "sinh": "sinhf",
        "cosh": "coshf",
    }

    def __init__(self, settings=None):
        super().__init__(settings or {})
        self.known_functions.update(self._cuda_functions)

    def _print_Pow(self, expr):
        """Use powf for float exponentiation."""
        base = self._print(expr.base)
        exp = self._print(expr.exp)

        # Special cases
        if expr.exp == -1:
            return f"(1.0f / {base})"
        if expr.exp == 0.5:
            return f"sqrtf({base})"
        if expr.exp == 2:
            return f"({base} * {base})"

        return f"powf({base}, {exp})"

    def _print_Float(self, expr):
        """Ensure floats have 'f' suffix for CUDA."""
        val = super()._print_Float(expr)
        if "e" in val.lower() or "." in val:
            if not val.endswith("f"):
                val = val + "f"
        return val

    def _print_Integer(self, expr):
        """Keep integers as floats for consistency in CUDA."""
        return f"{int(expr)}.0f"

    def _print_Rational(self, expr):
        """A ratio of single-precision constants, since a division of C integers would drop the fraction."""
        return f"({int(expr.p)}.0f / {int(expr.q)}.0f)"

    def _print_Pi(self, expr):
        return "PI"

    def _print_Symbol(self, expr):
        """Handle special symbols."""
        name = super()._print_Symbol(expr)
        # Replace pi/inf with CUDA macros
        if name.lower() == "pi":
            return "PI"
        if name.lower() == "inf":
            return "INF"
        return name

    def _print_Piecewise(self, expr):
        """Convert Piecewise to ternary operators."""
        args = expr.args
        if len(args) == 2:
            # Simple if-else
            cond = self._print(args[0][1])
            val_true = self._print(args[0][0])
            val_false = self._print(args[1][0])
            return f"(({cond}) ? ({val_true}) : ({val_false}))"

        # Nested ternary for multiple conditions
        result = self._print(args[-1][0])  # Default (else)
        for val, cond in reversed(args[:-1]):
            cond_str = self._print(cond)
            val_str = self._print(val)
            result = f"(({cond_str}) ? ({val_str}) : ({result}))"
        return result


# Numba Code Printer (for TVB Python models)


class NumbaPrinter(PythonCodePrinter):
    """Python printer compatible with Numba's nopython mode.

    Uses numpy functions but avoids constructs Numba doesn't support.
    """

    def _print_Piecewise(self, expr):
        """Numba-compatible piecewise using if/else."""
        # For numba gufuncs, we need simple if/else, not np.where
        args = expr.args
        if len(args) == 2:
            cond = self._print(args[0][1])
            val_true = self._print(args[0][0])
            val_false = self._print(args[1][0])
            return f"({val_true} if {cond} else {val_false})"

        # Nested for multiple conditions
        result = self._print(args[-1][0])
        for val, cond in reversed(args[:-1]):
            cond_str = self._print(cond)
            val_str = self._print(val)
            result = f"({val_str} if {cond_str} else {result})"
        return result


# Convenience Functions for Templates

_cuda_printer = CUDACodePrinter()
_numba_printer = NumbaPrinter({"fully_qualified_modules": False, "user_functions": {"abs": "abs"}})


def right_sides(model) -> dict[str, Expr]:
    """The right-hand side of every derived parameter, derived variable and state variable of *model* by name, parsed against the names the model declares, so its input `I` is a symbol and not the imaginary unit, with each call of one of its functions replaced by the function's body, since a RateML model defines none."""
    bodies = function_bodies(model)
    equations = model.get_equations(format="dict")
    return {
        str(equation.lhs.args[0] if isinstance(equation.lhs, Derivative) else equation.lhs): inline_functions(
            equation.rhs, bodies
        )
        for kind in ("derived-parameters", "derived-variables", "state-equations")
        for equation in equations.get(kind, [])
    }


def cuda_code(expr: Expr) -> str:
    """*expr* as single-precision CUDA C."""
    return _cuda_printer.doprint(expr)


def python_code(expr: Expr) -> str:
    """*expr* as Python that Numba compiles, its functions the ones `from numpy import *` brings."""
    return _numba_printer.doprint(expr)


# Template Helpers (direct attribute access, minimal processing)


def _enforced_clamp(sv):
    """Return (lo, hi) when a state variable's ``domain`` opts into hard clamping (``enforce == 'clamp'``), else None. The legacy ``boundaries`` slot is folded into ``domain`` with ``enforce: clamp`` by the Dynamics loader; a domain with the default ``enforce: none`` is descriptive metadata and is not clamped."""
    from tvbo.specify.elaboration.values import domain_enforcement

    dom = getattr(sv, "domain", None)
    if not dom or domain_enforcement(dom) != "clamp":
        return None
    return getattr(dom, "lo", None), getattr(dom, "hi", None)


def has_boundaries(model) -> bool:
    """Check if any state variable opts into clamping (domain enforce='clamp')."""
    if not hasattr(model, "state_variables") or not model.state_variables:
        return False
    return any(_enforced_clamp(sv) is not None for sv in model.state_variables.values())


def get_domain_str(obj) -> str:
    """Get domain as 'lo, hi' string for state variable initialization."""
    domain = getattr(obj, "domain", None)
    if domain:
        lo = getattr(domain, "lo", 0.0) or 0.0
        hi = getattr(domain, "hi", 1.0) or 1.0
        return f"{lo}, {hi}"
    if hasattr(obj, "initial_value") and obj.initial_value is not None:
        v = float(obj.initial_value)
        return f"{v}, {v}"
    return "0.0, 1.0"


def get_boundary_str(sv) -> str:
    """Get clamp bounds as 'lo, hi' string for state variable clipping."""
    rng = _enforced_clamp(sv)
    if rng:
        lo, hi = rng
        if lo is not None and hi is not None:
            return f"{lo}, {hi}"
    return ""


def get_range_str(param) -> str:
    """Get parameter range as 'lo=x, hi=y, step=z' string for NArray domain."""
    domain = getattr(param, "domain", None)
    if domain:
        lo = getattr(domain, "lo", 0.0) or 0.0
        hi = getattr(domain, "hi", 1.0) or 1.0
        step = getattr(domain, "step", 0.01) or 0.01
        return f"lo={lo}, hi={hi}, step={step}"
    return ""

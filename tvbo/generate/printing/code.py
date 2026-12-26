"""SymPy expression printers that render symbolic model math to backend source code.

Each printer subclasses a SymPy code printer and layers on TVBO's array-function vocabulary (defined in `tvbo.specify.equations.expression`), the backend-abstracted array primitives from `_ArrayFunctionPrinterMixin` (slicing, reductions, broadcasting), and per-backend syntax fixes. `get_printer` selects a printer by target format (`numpy`, `jax`, `julia`, `mtk`, `fortran`, `python`, `lems`, `sympy`), and `render_expression` is the high-level entry point that parses a string or SymPy expression and prints it for the chosen backend.

Array-manipulation primitives are the ones SymPy cannot represent natively. Each is a handler `(printer, expr) -> code string` in `ARRAY_FUNCTION_PRINTERS`, shared by the NumPy and JAX printers so a new primitive is one dict entry rather than one per backend. A handler stays backend-agnostic by calling the printer's own rendering primitives — `_cat`, `_render_index`, `_slice_axis`, `_transpose`, `_reduce_axis`, `_shape` — which each printer implements for its own conventions: numpy and jax use Python's 0-based slicing, Julia 1-based and `end`-relative. Adding an operation is therefore one handler, plus one primitive override wherever a backend's syntax genuinely differs, and never the same string-building duplicated across printers.
"""

import ast
import keyword
import logging
import math
import re
from functools import lru_cache

import sympy.printing.fortran as spf
import sympy.printing.julia as spj
import sympy.printing.numpy as spn
from sympy import Float, Function, N, S, Symbol, latex
from sympy.printing import StrPrinter
from sympy.printing.codeprinter import CodePrinter, PrintMethodNotImplementedError
from sympy.printing.precedence import PRECEDENCE
from sympy.printing.pycode import PythonCodePrinter as _PythonCodePrinter

from tvbo.specify.datamodel import Equation
from tvbo.specify.elaboration.dims import (
    MODULE_REDUCTIONS,
    NAME_ARGUMENTS,
    broadcast_by_name,
    dims_reader,
    is_static,
    named_axis,
)
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.records import keyed_items

logger = logging.getLogger(__name__)


def _qualify(module, names):
    """Prefix a SymPy name table with a printer's module, or leave it bare without one.

    An empty module is how a printer says its target resolves the array vocabulary itself — see [`_ArrayFunctionPrinterMixin._afn`](#_ArrayFunctionPrinterMixin).
    """
    prefix = f"{module}." if module else ""
    return {name: prefix + target for name, target in names.items()}


_MODULE_ARRAY_FUNCTIONS = {
    name: name
    for name in (
        # reductions
        "sum",
        "mean",
        "std",
        "var",
        "max",
        "min",
        "abs",
        "prod",
        "cumsum",
        # shape / construction / manipulation
        "concatenate",
        "stack",
        "vstack",
        "hstack",
        "pad",
        "roll",
        "flip",
        "reshape",
        "transpose",
        "expand_dims",
        "take",
        "tile",
        "repeat",
        "arange",
        "zeros",
        "ones",
        "clip",
        "interp",
        "any",
        "all",
        "dot",
        "matmul",
        # element-wise
        "round",
        "log10",
    )
}
"""The array vocabulary NumPy and JAX both spell as the module function of the same name, unqualified; each printer prefixes it with its own module through `_qualify`."""


# The ARRAY_FUNCTIONS of `tvbo.specify.equations.expression` to their per-format implementations, consumed through `known_functions`.
ARRAY_FUNCTION_MAPPINGS = {
    "jax": _qualify("jnp", _MODULE_ARRAY_FUNCTIONS),
    "numpy": _qualify("np", _MODULE_ARRAY_FUNCTIONS),
    "julia": {
        "sum": "sum",
        "mean": "mean",
        "std": "std",
        "var": "var",
        "max": "maximum",
        "min": "minimum",
        "abs": "abs",
        "prod": "prod",
        "cumsum": "cumsum",
        "diff": "diff",
        "argmax": "argmax",
        "argmin": "argmin",
        "concatenate": "vcat",
        "stack": "stack",
        "vstack": "vcat",
        "hstack": "hcat",
        "flip": "reverse",
        "reshape": "reshape",
        "transpose": "transpose",
        "clip": "clamp",
        "dot": "dot",
        "matmul": "*",
    },
    "python": {
        "sum": "sum",
        "mean": "statistics.mean",
        "std": "statistics.stdev",
        "var": "statistics.variance",
        "max": "max",
        "min": "min",
        "abs": "abs",
        "prod": "math.prod",
        "concatenate": "list.__add__",
    },
}


def inline_functions(expr, func_defs):
    """Replace every call to a model-defined function with that function's body.

    The one inliner in TVBO. Backends with no user-function mechanism (LEMS, PyRates) must expand every call before printing, and the generic printers expand on request; all of them arrive here. Build *func_defs* with [`function_bodies`](../parse/expression.qmd#function_bodies), which reads each body from the model's symbolic layer, parsed once against the model's own scope.

    A body may itself call a function — the call graph is a DAG, e.g. Zerlaut's ``TF_e`` calls ``sigmaV`` calls ``muV`` — so the bodies are first expanded into *each other*, once, and only then substituted into *expr* in a single pass.

    Reaching the fixed point on *expr* instead re-probes every body against an expression that grows as it is inlined: Zerlaut's NeuroML render spent 5.6 s of 10 s here, walking a 12 000-node expression four times over to find nothing on the last pass. Flattening the bodies costs the same work once, over expressions that are small, and the result is memoised because every equation in a model inlines against the same table.

    Parameters
    ----------
    expr : sympy.Expr
        The expression containing function calls to inline.
    func_defs : dict
        Maps function name -> (arg_names, body_expr). *arg_names* are the formal arguments, as strings or as Symbols; *body_expr* is the parsed body.

    Returns:
    -------
    sympy.Expr
        Expression with all function calls replaced by their inlined bodies.

    Example:
    -------
    >>> from sympy import symbols, Function, exp
    >>> A, x, y, e0, r, v0 = symbols('A x y e0 r v0')
    >>> func_defs = {'Sigm': (['v'], 2*e0/(1 + exp(r*(v0 - symbols('v')))))}
    >>> inline_functions(A*Function('Sigm')(x - y), func_defs) 2*A*e0/(1 + exp(r*(v0 - x + y)))
    """
    if not func_defs:
        return expr
    definitions = tuple(
        (
            str(name),
            tuple(a if isinstance(a, Symbol) else Symbol(str(a)) for a in arg_names),
            body,
        )
        for name, (arg_names, body) in func_defs.items()
    )
    for name, formals, body in _flattened_bodies(definitions):
        expr = _replace_calls(expr, name, formals, body)
    return expr


def _replace_calls(expr, name, formals, body):
    """Substitute every call to *name* in *expr* with *body*.

    The head is matched by name rather than by rebuilding `Function(name)`. An `UndefinedFunction` carrying assumptions is a *different class* from a bare one, so a reconstructed head silently matches nothing wherever the scope built its heads with `real=True`: the expression visibly contains `Sigm(...)` while `expr.has(Function("Sigm"))` is False. A model function is identified by its name; its assumptions are not part of that identity.
    """
    return expr.replace(
        lambda e: e.is_Function and getattr(e.func, "__name__", None) == name,
        lambda e: _substitute(name, formals, body, *e.args),
    )


def _substitute(name, formals, body, *actual):
    """Bind *actual* to *formals*, refusing a call whose arity does not match.

    `zip` would truncate silently: an extra argument is dropped and a missing one leaves its formal free, so the surplus symbol prints into the emitted source as an undeclared name and fails at run time in whichever backend consumed it.
    """
    if len(actual) != len(formals):
        raise ValueError(
            f"{name}() takes {len(formals)} argument(s) "
            f"({', '.join(str(f) for f in formals) or 'none'}) but is called with {len(actual)}"
        )
    return body.xreplace(dict(zip(formals, actual, strict=True)))


@lru_cache(maxsize=64)
def _flattened_bodies(definitions):
    """Function bodies with every nested call already expanded, so one pass inlines them all.

    Keyed on the definitions themselves — SymPy expressions are hashable — because every equation in a model inlines against the same table, and flattening it once is what turns a fixed point over the growing target expression into a single pass over small ones.
    """
    bodies = {name: (formals, body) for name, formals, body in definitions}
    for _ in range(len(bodies) + 1):
        expanded = False
        for name, (formals, body) in bodies.items():
            for other, (other_formals, other_body) in bodies.items():
                if other == name:
                    continue
                replaced = _replace_calls(body, other, other_formals, other_body)
                if replaced != body:
                    body, expanded = replaced, True
            bodies[name] = (formals, body)
        if not expanded:
            break
    return tuple((name, formals, body) for name, (formals, body) in bodies.items())


def print_Piecewise(Printer, expr, verbose=False):
    """Print Piecewise expressions as nested np.where statements."""
    args = expr.args

    # Start with the default case (the last piece)
    default = Printer._print(args[-1][0])
    result = default  # Default fallback for np.where

    if verbose:
        logger.debug("Piecewise expr=%s args=%s default=%s", expr, args, default)

    # Iterate over conditions and expressions in reverse order (excluding the default)
    for value, condition in reversed(args[:-1]):
        if verbose:
            logger.debug("Piecewise branch: condition=%s value=%s", condition, value)
        condition_str = Printer._print(condition)
        value_str = Printer._print(value)
        # Build the nested conditional via the printer's backend-abstracted primitive (numpy/jax -> ``<mod>.where(...)``; julia -> ``ifelse(...)``).
        result = Printer._where3(condition_str, value_str, result)

    if verbose:
        logger.debug("Piecewise result=%s", result)
    return result


def _afp_concatenate(p, expr):
    args = list(expr.args)
    if args and args[-1].is_integer:
        axis, arrays = int(args[-1]), args[:-1]
    else:
        axis, arrays = 0, args
    return p._cat([p._print(a) for a in arrays], axis)


def _afp_window_mean(p, expr):
    return p._window_mean(p._print(expr.args[0]), p._print(expr.args[1]))


def _afp_subsample(p, expr):
    """Strided slice of the leading (time) axis, taking the last sample of each stride.

    ``subsample(x, step)`` -> ``x[step - 1::step]``, ``subsample(x, start, step)`` -> ``x[start::step]``. A sample row is the state after its step, so the two-argument form keeps the samples at ``step, 2 step, ...`` steps into the series: the grid TVB's periodic monitors, tvboptim's ``SubSampling``, the streamed stride reducer and the period-end stamp of an observation all use. The three-argument form states another phase.
    """
    a = expr.args
    if len(a) >= 3:
        return p._render_index(a[0], [(a[1], None, a[2])])
    return p._render_index(a[0], [(a[1] - 1, None, a[1])])


def _afp_slice_axis(p, expr):
    """``slice_axis(x, axis, start, stop[, step])`` -> bounded slice of one axis (keeps ndim)."""
    a = expr.args
    step = a[4] if len(a) > 4 else None
    return p._slice_axis(
        p._print(a[0]), _literal_axis(p, a[0], a[1], "slice_axis(x, axis, start, stop[, step])"), a[2], a[3], step
    )


def _afp_slice_from(p, expr):
    """``slice_from(x, axis, start)`` -> open-ended slice of one axis (to the end)."""
    a = expr.args
    return p._slice_from(p._print(a[0]), _literal_axis(p, a[0], a[1], "slice_from(x, axis, start)"), a[2])


def _shape_of(p, x, axis, signature):
    """The length of *x* along *axis* as *p* prints it; an operand that binds looser than a call is parenthesised, since ``.shape`` would bind to its last factor alone."""
    return p._shape(p.parenthesize(x, PRECEDENCE["Func"], strict=True), _literal_axis(p, x, axis, signature))


def _afp_shape(p, expr):
    """``shape(x, axis)`` -> length of ``x`` along ``axis`` (for open-ended slices etc.)."""
    return _shape_of(p, expr.args[0], expr.args[1], "shape(x, axis)")


def _afp_positions(p, expr):
    """``positions(x, axis)`` -> ``0, 1, …, n - 1``, *n* the length of *x* along ``axis``."""
    x, axis = _afp_arity(expr, 2, "positions(x, axis)")
    return f"{p._afn('arange')}({_shape_of(p, x, axis, 'positions(x, axis)')})"


def _afp_ravel(p, expr):
    """``ravel(x[, name])`` -> every entry of *x* along one axis, in row-major order; the name only names that axis."""
    return f"{p._afn('ravel')}({p._print(expr.args[0])})"


def _afp_reduction(p, expr):
    """``name(x[, axis])``, a module reduction (:data:`tvbo.specify.elaboration.dims.MODULE_REDUCTIONS`): an axis given by the name of one of the operand's axes is printed as its position, as :func:`_afp_axis` prints it (:func:`tvbo.specify.elaboration.dims.named_axis`), and every other call as the printer's own function table prints it, any other name in the axis's place being a variable."""
    if named_axis(expr, p._operand_dims) is None:
        return super(_ArrayFunctionPrinterMixin, p)._print_Function(expr)
    name = expr.func.__name__
    return _afp_axis(name, 1, f"{name}(x[, axis])")(p, expr)


def _afp_diag(p, expr):
    """``diag(M)`` -> ``_diag``. An operand whose axes are known (:func:`tvbo.specify.elaboration.dims.expression_dims`) and are fewer than two is refused by name, since ``diag`` takes a diagonal and builds no matrix from a vector."""
    (m,) = _afp_arity(expr, 1, "diag(M)")
    known = p._operand_dims(m)
    if known is not None and len(known) < 2:
        raise ValueError(
            f"diag(M): `{m}` carries the axes {list(known)}, fewer than the two whose main diagonal `diag` takes; it builds no matrix from a vector."
        )
    return p._diag(p._print(m))


def _afp_global_mean(p, expr):
    return p._reduce_axis("mean", p._print(expr.args[0]), -2, keepdims=True)


def _afp_node_mean(p, expr):
    """``node_mean(X)`` -> the mean over axis 2, the node axis of an observation series in both the `[time, variable, node, mode]` and the mode-free `[time, variable, node]` layout, kept at width one."""
    return p._reduce_axis("mean", p._print(expr.args[0]), 2, keepdims=True)


def _afp_transpose(p, expr):
    """``transpose(X)`` -> *X* with its axes reversed; an operand that binds looser than a call (a product, a power) is parenthesised, since ``.T`` would bind to its last factor alone."""
    return p._transpose(p.parenthesize(expr.args[0], PRECEDENCE["Func"], strict=True))


def _afp_broadcast_axes(p, expr):
    """``broadcast_axes(x, held, to)`` (:func:`tvbo.specify.elaboration.dims.broadcast_by_name`) -> *x*, whose axes are named *held*, with its axes moved into the order *to* names them and a length-one axis added for each it lacks."""
    x, held, to = _afp_arity(expr, 3, "broadcast_axes(x, held, to)")
    held, to = [str(name) for name in held], [str(name) for name in to]
    order = tuple(held.index(name) for name in to if name in held)
    printed = p._print(x)
    if order != tuple(range(len(held))):
        printed = f"{p._afn('transpose')}({printed}, {order})"
    added = tuple(at for at, name in enumerate(to) if name not in held)
    return f"{p._afn('expand_dims')}({printed}, {added})" if added else printed


def _afp_mode_dot(p, expr):
    """Contract X's mode axis with matrix M (TVB's ``numpy.dot(xi, A_ik)``)."""
    return p._mat_dot(p._print(expr.args[0]), p._print(expr.args[1]))


def _afp_mode_sum(p, expr):
    """Sum over the mode axis, broadcasting back (TVB's ``coupling[0].sum(axis=1)[:, None]``)."""
    return p._reduce_axis("sum", p._print(expr.args[0]), -1, keepdims=True)


def _afp_arity(expr, n, signature):
    """Check a primitive's argument count, *n*, or a ``range`` of counts where trailing arguments are optional.

    Indexing ``expr.args`` blind raises a bare ``IndexError: tuple index out of range`` from inside the printer, naming neither the primitive nor the step that wrote it.
    """
    counts = range(n, n + 1) if isinstance(n, int) else n
    if len(expr.args) not in counts:
        expected = n if isinstance(n, int) else f"{counts.start} to {counts.stop - 1}"
        raise ValueError(f"{signature} expects {expected} argument(s), got {len(expr.args)}.")
    return expr.args


def _literal_axis(p, operand, axis, signature, name="axis"):
    """*axis* as an ``int``: an integer literal, or the name of one of *operand*'s axes where the printer *p* knows them (:func:`tvbo.specify.elaboration.dims.resolve_axis`).

    An array axis is fixed when the code is compiled. With no *operand* the argument is a plain offset (a diagonal's ``k``) that only a literal can give.
    """
    from tvbo.specify.elaboration.dims import resolve_axis

    if operand is None and not getattr(axis, "is_Integer", False):
        raise ValueError(f"{signature}: {name} must be an integer literal, got {axis!r}.")
    known = p._operand_dims(operand) if isinstance(axis, Symbol) else None
    return resolve_axis(axis, known, signature, name)


def _afp_forward(primitive, arity, signature):
    """Build the handler for a primitive that prints its *arity* arguments and hands them to the printer method *primitive*.

    What the operation means is documented on that method, which is also what a backend overrides; *signature* names the call in the arity error.
    """

    def handler(p, expr):
        return getattr(p, primitive)(*map(p._print, _afp_arity(expr, arity, signature)))

    handler.__name__ = f"_afp_{signature.split('(')[0]}"
    handler.__doc__ = f"``{signature}`` -> ``{primitive}``."
    return handler


def _afp_sum_axis(p, expr):
    """``sum_axis(x, axis)`` -> reduce a single axis (e.g. the numerator of an axis-1 masked mean). ``axis`` is an integer literal or, where ``x``'s axes are known, the name of one of them (:func:`_literal_axis`)."""
    axis = _literal_axis(p, expr.args[0], expr.args[1], "sum_axis(x, axis)")
    return p._reduce_axis("sum", p._print(expr.args[0]), axis)


def _afp_rankdata(p, expr):
    """``rankdata(x, axis)`` -> average-tie ranks of ``x`` along ``axis``, an integer literal or an axis name as for ``sum_axis``."""
    args = _afp_arity(expr, 2, "rankdata(x, axis)")
    return p._rankdata(p._print(args[0]), _literal_axis(p, args[0], args[1], "rankdata(x, axis)"))


def _afp_upper_triangle(p, expr):
    """``upper_triangle(M, k)`` -> the entries of ``M`` on and above its ``k``-th diagonal; ``k`` must be an integer literal, since it fixes which entries the compiled code gathers."""
    signature = "upper_triangle(M, k)"
    args = _afp_arity(expr, 2, signature)
    return p._upper_triangle(p._print(args[0]), _literal_axis(p, None, args[1], signature, "k"))


def _flag(arg, signature, name, meaning):
    """*arg* as the ``bool`` its literal 0 or 1 stands for, which decides the code that is emitted; anything else is refused, naming *meaning*."""
    if not (getattr(arg, "is_Integer", False) and int(arg) in (0, 1)):
        raise ValueError(f"{signature}: {name} must be {meaning}, got {arg!r}.")
    return bool(int(arg))


SCALINGS = ("density", "spectrum")
"""How ``welch`` and ``spectrogram`` scale a segment's power, as scipy's ``scaling`` does: per unit frequency (``density``, the default), or as power (``spectrum``)."""

_SPECTRAL_SIGNATURE = "{}(x, window, fs, noverlap, nfft, detrend[, scaling])"
"""The call ``welch`` and ``spectrogram`` take, as their errors name it."""


def _afp_spectral(primitive):
    """Build the handler for ``welch`` or ``spectrogram``, ``(x, window, fs, noverlap, nfft, detrend[, scaling])`` along the leading axis, handed to the printer method of the same name; ``detrend`` must be the literal 0 or 1, and ``scaling`` one of :data:`SCALINGS`, quoted, ``'density'`` where it is left out."""
    signature = _SPECTRAL_SIGNATURE.format(primitive)
    at = NAME_ARGUMENTS[primitive]

    def handler(p, expr):
        args = _afp_arity(expr, range(at, at + 2), signature)
        detrend = _flag(args[5], signature, "detrend", "0 (none) or 1 (remove each segment's mean)")
        scaling = SCALINGS[0] if len(args) == at else str(args[at]) if isinstance(args[at], Symbol) else None
        if scaling not in SCALINGS:
            raise ValueError(f"{signature}: scaling must be 'density' or 'spectrum', quoted, got {args[at]}.")
        return getattr(p, f"_{primitive}")(*map(p._print, args[:5]), detrend=detrend, scaling=scaling)

    handler.__name__ = f"_afp_{primitive}"
    handler.__doc__ = f"``{signature}`` -> ``_{primitive}``."
    return handler


def _afp_histogram(p, expr):
    """``histogram(x, n_bins, lower, upper, density)`` -> ``_histogram``; ``density`` must be the literal 0 or 1."""
    signature = "histogram(x, n_bins, lower, upper, density)"
    args = _afp_arity(expr, 5, signature)
    density = _flag(args[4], signature, "density", "0 (counts) or 1 (counts over their sum and the bin width)")
    return p._histogram(*map(p._print, args[:4]), density=density)


def _afp_axis(name, n_required, signature):
    """Build the handler for the module function *name*, which takes *n_required* arguments and then optional ones up to its axis, at the position :data:`tvbo.specify.elaboration.dims.AXIS_ARGUMENTS` gives, every argument in numpy's positional order.

    The axis is an integer literal or an axis name (:func:`_literal_axis`), printed as its position.
    """
    from tvbo.specify.elaboration.dims import AXIS_ARGUMENTS

    at = AXIS_ARGUMENTS[name]

    def handler(p, expr):
        args = _afp_arity(expr, range(n_required, at + 2), signature)
        printed = [str(_literal_axis(p, args[0], a, signature)) if i == at else p._print(a) for i, a in enumerate(args)]
        return f"{p._afn(name)}({', '.join(printed)})"

    handler.__name__ = f"_afp_{name}"
    handler.__doc__ = f"``{signature}`` -> ``{name}``, its axis resolved."
    return handler


def _afp_predicate(name):
    """Build the handler for a truth-valued primitive, printed as the module function of the same name with its arguments in order. It is printed here rather than through the module's name table because a name in that table is reparsed as a plain function, which can no longer stand as a ``Piecewise`` condition."""

    def handler(p, expr):
        return f"{p._afn(name)}({', '.join(map(p._print, expr.args))})"

    handler.__name__ = f"_afp_{name}"
    handler.__doc__ = f"``{name}(...)`` -> ``{name}``."
    return handler


_WINDOWS = {"hann": ("_hann", 1), "boxcar": ("_boxcar", 1), "tukey": ("_tukey", 2)}
"""The windows ``get_window`` names, each as the printer method that builds it and the number of arguments that method takes."""


def _afp_get_window(p, expr):
    """``get_window('name', n[, param])`` -> the printer method :data:`_WINDOWS` names. The name is fixed when the code is generated; it is written quoted, since ``hann`` and ``tukey`` unquoted are the primitives themselves."""
    signature = "get_window('name', n[, param])"
    args = expr.args
    name = str(args[0]) if args and isinstance(args[0], Symbol) else None
    if name not in _WINDOWS:
        raise ValueError(
            f"{signature}: the name must be one of {sorted(_WINDOWS)}, quoted, got {args[0] if args else None!r}."
        )
    method, arity = _WINDOWS[name]
    if len(args) - 1 != arity:
        raise ValueError(f"{signature}: the {name!r} window takes {arity} argument(s) after its name, got {len(args) - 1}.")
    return getattr(p, method)(*map(p._print, args[1:]))


def _afp_normalize(p, expr):
    """``normalize(M, axis)`` -> ``M`` divided by its sum along ``axis`` (column-normalised in-strength when axis=0). ``axis`` is an integer literal or an axis name, as for ``sum_axis``."""
    args = _afp_arity(expr, 2, "normalize(M, axis)")
    axis = _literal_axis(p, args[0], args[1], "normalize(M, axis)")
    return p._normalize(p._print(args[0]), axis)


def _afp_sample(distribution, n_params):
    """Build the handler for one distribution's sampler.

    ``sample_<d>(key, <n_params params>, *shape)``. The PRNG state leads because JAX is functionally pure — there is no ambient RNG a rendered expression could reach — so every backend receives the state explicitly and derives the same sub-streams. The trailing arguments are the sample shape.
    """

    def handler(p, expr):
        args = expr.args
        if len(args) < 2 + n_params:
            raise ValueError(
                f"sample_{distribution}(key, substream, ...) expects a key, a substream "
                f"index and {n_params} distribution parameter(s), got {len(args)} "
                f"argument(s)."
            )
        key = p._print(args[0])
        substream = p._print(args[1])
        params = [p._print(a) for a in args[2 : 2 + n_params]]
        shape = [p._print(a) for a in args[2 + n_params :]]
        return p._sample(distribution, key, substream, params, shape)

    handler.__name__ = f"_afp_sample_{distribution}"
    handler.__doc__ = f"``sample_{distribution}(key, ...)`` -> a draw from {distribution}."
    return handler


_ARRAY_FUNCTION_PRINTERS = {
    "concatenate": _afp_concatenate,
    "window_mean": _afp_window_mean,
    "complete_window_mean": _afp_forward("_complete_window_mean", 2, "complete_window_mean(X, w)"),
    "subsample": _afp_subsample,
    "slice_axis": _afp_slice_axis,
    "slice_from": _afp_slice_from,
    "shape": _afp_shape,
    "positions": _afp_positions,
    "ravel": _afp_ravel,
    **dict.fromkeys(MODULE_REDUCTIONS, _afp_reduction),
    "global_mean": _afp_global_mean,
    "node_mean": _afp_node_mean,
    "transpose": _afp_transpose,
    "broadcast_axes": _afp_broadcast_axes,
    "mode_dot": _afp_mode_dot,
    "mode_sum": _afp_mode_sum,
    "outer": _afp_forward("_outer", 2, "outer(a, b)"),
    "diag": _afp_diag,
    "zero_diagonal": _afp_forward("_zero_diagonal", 1, "zero_diagonal(M)"),
    "matmul": _afp_forward("_matmul", 2, "matmul(A, B)"),
    "strided_convolve": _afp_forward("_strided_convolve", 3, "strided_convolve(X, k, s)"),
    "sampled_convolve": _afp_forward("_sampled_convolve", 3, "sampled_convolve(X, k, s)"),
    "convolve": _afp_forward("_convolve", 2, "convolve(x, k)"),
    "take": _afp_forward("_gather", 2, "take(x, idx)"),
    "scatter_sum": _afp_forward("_scatter_sum", 3, "scatter_sum(values, index, size)"),
    "sum_axis": _afp_sum_axis,
    "pearson": _afp_forward("_pearson", 2, "pearson(x, y)"),
    "spearman": _afp_forward("_spearman", 3, "spearman(x, y, mask)"),
    "upper_triangle": _afp_upper_triangle,
    # Graph-construction primitives (Procedural GraphGenerator DAG).
    "grid_positions": _afp_forward("_grid_positions", 4, "grid_positions(nx, ny, x_extent, y_extent)"),
    "pairwise_distance": _afp_forward("_pairwise_distance", 1, "pairwise_distance(pos)"),
    "fill_diagonal": _afp_forward("_fill_diagonal", 2, "fill_diagonal(M, value)"),
    "gaussian_pdf": _afp_forward("_gaussian_pdf", 3, "gaussian_pdf(pos, mean, cov)"),
    "normalize": _afp_normalize,
    "minmax_rescale": _afp_forward("_minmax_rescale", 3, "minmax_rescale(x, lo, hi)"),
    "eigvals": _afp_forward("_eigvals", 1, "eigvals(M)"),
    "pinv": _afp_forward("_pinv", 2, "pinv(M, rtol)"),
    "rankdata": _afp_rankdata,
    "hann": _afp_forward("_hann", 1, "hann(n)"),
    "rfftfreq": _afp_forward("_rfftfreq", 2, "rfftfreq(n, d)"),
    "welch": _afp_spectral("welch"),
    "spectrogram": _afp_spectral("spectrogram"),
    "histogram": _afp_histogram,
    "tukey": _afp_forward("_tukey", 2, "tukey(n, alpha)"),
    "get_window": _afp_get_window,
    "corrcoef": _afp_forward("_corrcoef", 1, "corrcoef(M)"),
    "off_diagonal": _afp_forward("_off_diagonal", 1, "off_diagonal(M)"),
    "median": _afp_axis("median", 1, "median(x[, axis])"),
    "percentile": _afp_axis("percentile", 2, "percentile(x, q[, axis])"),
    "nanmean": _afp_axis("nanmean", 1, "nanmean(x[, axis])"),
    "nanmedian": _afp_axis("nanmedian", 1, "nanmedian(x[, axis])"),
    "sort": _afp_axis("sort", 1, "sort(x[, axis])"),
    "argmax": _afp_axis("argmax", 1, "argmax(x[, axis])"),
    "argmin": _afp_axis("argmin", 1, "argmin(x[, axis])"),
    "squeeze": _afp_axis("squeeze", 1, "squeeze(x[, axis])"),
    "diff": _afp_axis("diff", 1, "diff(x[, n[, axis]])"),
    "isclose": _afp_predicate("isclose"),
    "isfinite": _afp_predicate("isfinite"),
    "sample_normal": _afp_sample("normal", 2),
    "sample_uniform": _afp_sample("uniform", 2),
    "sample_lognormal": _afp_sample("lognormal", 2),
    "sample_beta": _afp_sample("beta", 2),
    "sample_exponential": _afp_sample("exponential", 1),
}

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
}


class _ArrayFunctionPrinterMixin:
    """Shared printer hooks + backend-abstracted array primitives.

    Routes array primitives (``concatenate``, ``subsample``, ``mode_dot``, …) through ``_ARRAY_FUNCTION_PRINTERS`` and ``Piecewise`` through ``print_Piecewise``, deferring to the parent printer otherwise. Kept as a mixin listed first in the MRO so ``super()`` resolves to the concrete SymPy printer base.

    The ``_*`` primitive methods below emit the **numpy/jax** forms (Python, 0-based slicing). ``JuliaPrinter`` overrides the ones whose syntax differs (1-based, ``end``-relative indexing), so each array op is defined once as a backend-agnostic handler and only its differing syntax is overridden per backend.
    """

    # --- routing ---
    def _print_Piecewise(self, expr):
        return print_Piecewise(self, expr)

    def _print_Min(self, expr):
        return self._static_minmax("min", expr.args) if is_static(expr) else self._minmax("minimum", expr.args)

    def _print_Max(self, expr):
        return self._static_minmax("max", expr.args) if is_static(expr) else self._minmax("maximum", expr.args)

    def _print_floor(self, expr):
        """``floor`` of a value known when the code is generated (:func:`tvbo.specify.elaboration.dims.is_static`) as a Python int, which can set a length under ``jit``; any other as the backend's elementwise ``floor``."""
        if is_static(expr):
            return self._static_floor(self._print(expr.args[0]))
        parent = getattr(super(), "_print_floor", None)
        return parent(expr) if parent else self._print_Function(expr)

    def _static_minmax(self, name, args):
        """``Min``/``Max`` of values known when the code is generated as Python's ``min``/``max``, so the result stays a Python number under ``jit``."""
        return f"{name}({', '.join(self._print(arg) for arg in args)})"

    def _static_floor(self, x):
        """``floor`` of a value known when the code is generated, as a Python int."""
        return f"int(({x}) // 1)"

    dims_env: dict = {}
    """The axis names of each symbol an expression reads, set by :func:`render_expression` so a primitive may name the axis it acts on (``sum_axis(x, node)``); empty, only a position names an axis."""

    dims_calls: dict = {}
    """The axes a call to each function the expression names leaves (:data:`tvbo.specify.elaboration.dims.Calls`), set by :func:`render_expression` beside :attr:`dims_env`."""

    def _operand_dims(self, node):
        """The axis names *node*'s value carries, followed through :attr:`dims_env` and :attr:`dims_calls` in one pass per printer (:func:`tvbo.specify.elaboration.dims.dims_reader`), or ``None`` where they cannot be followed."""
        if "_dims_of" not in vars(self):
            self._dims_of = dims_reader(self.dims_env, self.dims_calls)
        return self._dims_of(node)

    def _print_Float(self, expr):
        """A double-precision float as a literal that parses back to the same double.

        SymPy prints a 53-bit ``Float`` at 15 significant digits, which drops the last bits of a value such as ``1/3`` or ``0.1 + 0.2``; such a value is printed as Python's shortest round-tripping ``repr`` instead, and every other literal keeps SymPy's text.
        """
        printed = super()._print_Float(expr)
        if expr._prec != 53:
            return printed
        try:
            exact = float(printed) == float(expr)
        except ValueError:
            exact = False
        return printed if exact else repr(float(expr))

    def _print_Function(self, expr):
        handler = _ARRAY_FUNCTION_PRINTERS.get(expr.func.__name__)
        if handler is not None:
            return handler(self, expr)
        return super()._print_Function(expr)

    # --- backend-abstracted array primitives (numpy/jax defaults) ---
    def _afn(self, name):
        """Module-qualify an array function, e.g. ``jnp.take``.

        A printer with no module prefix emits the bare name, for the targets that resolve the array vocabulary themselves rather than through an import — TVB's `numexpr`-evaluated equation DSL, and Brian2's.
        """
        return f"{self._module}.{name}" if self._module else name

    def _minmax(self, name, args):
        """Fold ``Min``/``Max`` into nested elementwise calls.

        SymPy's own numpy printer emits ``functools.reduce(numpy.minimum, [...])``, which needs a ``functools`` import that generated modules do not carry — an undefined name in code that is otherwise valid. Nesting the binary primitive needs no import and stays elementwise, so it broadcasts like every other term.
        """
        rendered = [self._print(arg) for arg in args]
        folded = rendered[0]
        for nxt in rendered[1:]:
            folded = f"{self._afn(name)}({folded}, {nxt})"
        return folded

    def _where3(self, cond, a, b):
        return f"{self._afn('where')}({cond}, {a}, {b})"

    def _cat(self, arrays, axis):
        return f"{self._afn('concatenate')}([{', '.join(arrays)}], axis={axis})"

    def _transpose(self, base):
        return f"{base}.T"

    def _mat_dot(self, a, b):
        return f"{self._afn('dot')}({a}, {b})"

    def _outer(self, a, b):
        """``outer(a, b)``: the rank-1 outer product ``a_i b_j`` (a mean/co-moment update)."""
        return f"{self._afn('outer')}({a}, {b})"

    def _diag(self, base):
        """``diag(M)``: the main diagonal of the trailing two axes of ``M``, its leading axes kept, so a matrix gives one vector and a stack of matrices one per matrix."""
        return f"{self._afn('diagonal')}({base}, axis1=-2, axis2=-1)"

    def _zero_diagonal(self, base):
        """``zero_diagonal(M)``: ``M`` with its main diagonal set to 0 (e.g. FC self-links)."""
        # ``M - diag(diag(M))``: extract the diagonal, embed it back as a diagonal matrix, subtract -> exact-zero diagonal (M_ii - M_ii), off-diagonal untouched. Byte-identical to a scatter-set of the diagonal to 0.
        return f"({base} - {self._afn('diag')}({self._afn('diag')}({base})))"

    def _matmul(self, a, b):
        """``matmul(A, B)``: the ordinary matrix product ``A @ B`` (e.g. the ``Xᵀ X`` co-moment)."""
        # Parenthesize both operands: `@` and `/`/`*` share precedence and left-associate, so `A @ B/c` would parse as `(A @ B)/c`. matmul(hhd, pg/nrm) must stay hhd @ (pg/nrm).
        return f"(({a}) @ ({b}))"

    def _reduce_axis(self, fn, base, axis, keepdims=False):
        kw = ", keepdims=True" if keepdims else ""
        return f"{self._afn(fn)}({base}, axis={axis}{kw})"

    def _gather(self, base, idx):
        """``take(x, idx)``: gather ``x`` by an integer index array; the result takes the shape of ``idx`` (a 2-D k-ring neighbour gather, a scatter-read, …)."""
        # numpy/jax: `take` with an int index array returns the index array's shape (a fancy-index gather). JuliaPrinter overrides for 1-based indexing.
        return f"{self._afn('take')}({base}, {idx})"

    def _scatter_sum(self, values, index, size):
        """``scatter_sum(values, index, size)``: ``size`` slots, each the sum of the entries of ``values`` whose entry in ``index`` names that slot, as ``numpy.add.at`` accumulates them: a slot named twice adds both entries, and a slot no entry names stays 0. ``index`` has the shape of ``values`` and names slots 0 to ``size - 1``, as a mesh's faces name the vertices a per-corner field of the faces sums onto.

        NumPy accumulates into fresh zeros in place; :class:`JaxPrinter` writes the functional ``.at[index].add``.
        """
        accumulate = f"(lambda _z: ({self._afn('add.at')}(_z, _i, _v), _z)[1])"
        return f"(lambda _v, _i: {accumulate}({self._slots(size)}))({values}, {index})"

    def _slots(self, size):
        """The fresh zeros ``scatter_sum`` accumulates the values ``_v`` into: ``size`` of them, in the values' dtype."""
        return f"{self._afn('zeros')}({self._length(size, 'scatter_sum(values, index, size)', 'size')}, _v.dtype)"

    # --- graph-construction primitives (Procedural GraphGenerator DAG) ---
    def _pairwise_distance(self, pos):
        """`||p_i - p_j||`: broadcast `[n,1,d]` against `[1,n,d]` and reduce the coordinate axis.

        Built from `_expand_dims` rather than a literal `[:, None, :]` slice, so the expansion carries no Python indexing syntax and a backend that spells broadcasting differently overrides `_expand_dims` alone instead of re-deriving the formula. That is the pattern for this whole group: expressed through the reduction and array primitives above, so a backend implementing those inherits these for free.

        ``pairwise_distance(pos)`` gives the [n, n] euclidean distance matrix between the rows of ``pos`` ([n, d] positions): the distance kernel every spatially-embedded generator starts from (Koller's 2-D sheet, Roberts 2019, Pang 2023).
        """
        rows = self._expand_dims(pos, 1)
        cols = self._expand_dims(pos, 0)
        return f"{self._afn('sqrt')}({self._afn('sum')}(({rows} - {cols})**2, axis=-1))"

    def _expand_dims(self, base, axis):
        return f"{self._afn('expand_dims')}({base}, {axis})"

    def _grid_positions(self, nx, ny, x_extent, y_extent):
        """``grid_positions(nx, ny, x_extent, y_extent)``: the [nx*ny, 2] coordinates of a regular lattice spanning [0, x_extent] x [0, y_extent], ordered x-major (row k = (x[k//ny], y[k%ny])).

        Node ORDER is part of the contract, not an implementation detail. A connectome's row order is its node identity, so a layout that ordered nodes differently would silently permute every downstream per-node quantity.

        Built from a flat index rather than meshgrid+reshape so the expansion needs only arange/stack, which every backend's function table already carries.

        The spacing denominators are floored at 1 because a degenerate axis (nx or ny of 1 — a line of nodes, the standard 1-D neural-field layout) otherwise divides by zero. With nx=1 every ``k // ny`` is 0, so the coordinate is 0 regardless of the spacing, which is exactly what ``linspace(0, extent, 1)`` returns.
        """
        k = f"{self._afn('arange')}({nx} * {ny})"
        dx = f"({x_extent} / {self._afn('maximum')}({nx} - 1, 1))"
        dy = f"({y_extent} / {self._afn('maximum')}({ny} - 1, 1))"
        px = f"(({k} // {ny}) * {dx})"
        py = f"(({k} % {ny}) * {dy})"
        return f"{self._afn('stack')}([{px}, {py}], axis=-1)"

    def _fill_diagonal(self, base, value):
        """``base`` with its main diagonal replaced by ``value``, off-diagonal untouched.

        Written as a ``where`` over an identity mask rather than an in-place scatter so it stays functional and therefore valid under jax tracing.

        ``fill_diagonal(M, v)`` is the declarative form of "no self-connections": a generator sets the diagonal to ``inf`` before a decaying distance kernel (so the kernel evaluates to 0 there) or to 0 after one. It generalises ``zero_diagonal``, which is the v=0 special case.
        """
        eye = f"{self._afn('eye')}({self._shape(base, 0)})"
        return self._where3(f"{eye} > 0", value, base)

    def _gaussian_pdf(self, pos, mean, cov):
        """Isotropic multivariate-normal density at each row of ``pos``.

        ``exp(-||p - mu||^2 / 2c) / (2*pi*c)^(d/2)``, with ``mean`` a coordinate tuple and ``cov`` the isotropic scalar variance (covariance matrix ``cov * I``), matching the sink/source Gaussian fields that build a spatial gradient.
        """
        d = f"({pos} - {self._afn('asarray')}({mean}))"
        sq = f"{self._afn('sum')}({d}**2, axis=-1)"
        norm = f"(2 * {self._afn('pi')} * {cov})**({self._shape(pos, -1)} / 2)"
        return f"({self._afn('exp')}(-{sq} / (2 * {cov})) / {norm})"

    def _normalize(self, base, axis):
        """``base`` divided by its sum along ``axis``.

        A zero sum is divided by 1 instead, leaving that slice as zeros. Without the guard an unconnected node — which a stochastic connection mask produces routinely at low density — yields an all-NaN column that propagates silently into the connectome instead of a harmless zero column.
        """
        total = self._reduce_axis("sum", base, axis, keepdims=True)
        return f"({base} / {self._where3(f'{total} == 0', '1', total)})"

    def _minmax_rescale(self, x, lo, hi):
        """``x`` affinely mapped from its own [min, max] onto [lo, hi] (e.g. a difference-of-Gaussians field rescaled to [-1, 1] as a gradient template).

        A constant input has zero span; it maps to the MIDPOINT of the target interval rather than dividing by zero. That keeps a degenerate field neutral (a flat field rescaled to [-1, 1] becomes 0, matching what a hand-written generator special-cases it to) instead of emitting NaN everywhere.
        """
        xmin, xmax = f"{self._afn('min')}({x})", f"{self._afn('max')}({x})"
        span = f"({xmax} - {xmin})"
        safe = self._where3(f"{span} == 0", "1", span)
        scaled = f"({lo} + (({x} - {xmin}) / {safe}) * ({hi} - {lo}))"
        midpoint = f"(({lo} + {hi}) / 2)"
        return self._where3(f"{span} == 0", midpoint, scaled)

    def _eigvals(self, base):
        """``eigvals(M)``: the eigenvalues of ``M`` (spectral-radius rescaling of a reservoir substrate reads ``max(abs(eigvals(M)))``)."""
        return f"{self._linalg('eigvals')}({base})"

    def _pinv(self, M, rtol):
        """``pinv(M, rtol)``: the Moore-Penrose pseudo-inverse of ``M``, singular values at or below ``rtol`` times the largest treated as zero, as ``numpy.linalg.pinv(M, rtol=rtol)`` computes it.

        ``rtol`` is an argument rather than a default because the defaults differ: numpy cuts at 1e-15 of the largest singular value, JAX at ten times ``max(M.shape)`` machine epsilons, so a near-singular design would get a different inverse on each backend.
        """
        return f"{self._linalg('pinv')}({M}, rtol={rtol})"

    def _rankdata(self, x, axis):
        """``rankdata(x, axis)``: the 1-based rank of each element of ``x`` among the elements that share its other indices, ties given their average rank, as ``scipy.stats.rankdata(x, method='average', axis=axis)`` computes it.

        Written as counts rather than a sort, so it is one broadcast expression on every backend: an element's rank is the number of elements below it, plus half the number equal to it (itself included), plus one half. The comparison holds the square of the axis length in booleans. NaN compares unequal to everything, so ``x`` must hold none; scipy would return NaN ranks. ``x`` is bound once through a lambda, so a compound operand is evaluated once.
        """
        this, other = (axis + 1, axis) if axis >= 0 else (axis, axis - 1)
        pairs = self._expand_dims("_x", other), self._expand_dims("_x", this)
        below = self._reduce_axis("sum", f"({pairs[0]} < {pairs[1]})", this)
        equal = self._reduce_axis("sum", f"({pairs[0]} == {pairs[1]})", this)
        return f"(lambda _x: {below} + ({equal} + 1) / 2)({x})"

    def _length(self, value, signature, name):
        """*value* as the integral length a shape needs, checked in the emitted code: ``512`` and ``512.0`` pass as ``512``, anything else raises naming the primitive and the argument, so a length that arrives as a float from a derived parameter is never rounded in silence.

        Emitted inline, so a kit stays self-contained. A traced value cannot set a shape, and ``float()`` of a tracer raises the backend's own concretization error at the same point.
        """
        message = f"{signature}: {name} must be an integral length (512 or 512.0), got %r"
        return f"(lambda _n: int(_n) if float(_n).is_integer() else (_ for _ in ()).throw(ValueError({message!r} % (_n,))))({value})"

    def _hann(self, n):
        """``hann(n)``: the periodic Hann window of ``n`` samples, ``0.5 - 0.5 cos(2 pi k / n)``, which is ``scipy.signal.get_window('hann', n)`` and the window ``scipy.signal.welch`` uses by default; a one-sample window is ``[1]``, as scipy has it."""
        return f"(lambda _m: {self._hann_of_m()})({self._length(n, 'hann(n)', 'n')})"

    def _hann_of_m(self):
        """The window of :meth:`_hann` over the ``_m`` samples an enclosing lambda binds."""
        return self._where3(
            "_m == 1", "1.0", f"(0.5 - 0.5 * {self._afn('cos')}(2 * {self._afn('pi')} * {self._afn('arange')}(_m) / _m))"
        )

    def _rfftfreq(self, n, d):
        """``rfftfreq(n, d)``: the frequencies of a real FFT of length ``n`` at sample spacing ``d``, ``k / (n d)`` for ``k`` up to ``n // 2``, as ``numpy.fft.rfftfreq`` gives them; the frequency axis of ``welch`` with ``d = 1 / fs``."""
        return f"{self._afn('fft.rfftfreq')}({self._length(n, 'rfftfreq(n, d)', 'n')}, {d})"

    def _welch(self, x, w, fs, noverlap, nfft, *, detrend, scaling):
        """``welch(x, window, fs, noverlap, nfft, detrend[, scaling])``: Welch's power spectral density of ``x`` along its leading (time) axis, one-sided and density-scaled, or a power spectrum with ``scaling`` ``spectrum``, as ``scipy.signal.welch(x, fs, window, len(window), noverlap, nfft, detrend, scaling=scaling, axis=0)`` computes it: the segments' densities of :meth:`_spectral`, averaged over segments. The result has ``nfft // 2 + 1`` rows, at ``rfftfreq(nfft, 1 / fs)``, and the trailing axes of ``x``."""

        def average(power, weights, trailing):
            return f"{self._afn('mean')}({power}, axis=0) * {self._afn('reshape')}({weights}, (-1,) + {trailing})"

        return self._spectral("welch", x, w, fs, noverlap, nfft, detrend, scaling, average)

    def _spectrogram(self, x, w, fs, noverlap, nfft, *, detrend, scaling):
        """``spectrogram(x, window, fs, noverlap, nfft, detrend[, scaling])``: the one-sided, density-scaled power of each segment of ``x`` along its leading (time) axis, or its power with ``scaling`` ``spectrum``, as ``scipy.signal.spectrogram(x, fs, window, len(window), noverlap, nfft, detrend, scaling=scaling, axis=0)`` computes it: the segments' densities of :meth:`_spectral`, frequency first. The result is frequency (``nfft // 2 + 1`` rows, at ``rfftfreq(nfft, 1 / fs)``) by segment by the trailing axes of ``x``; segment ``i`` is centred on sample ``i * (len(window) - noverlap) + len(window) / 2``."""

        def per_segment(power, weights, trailing):
            return f"{self._afn('moveaxis')}({power}, 0, 1) * {self._afn('reshape')}({weights}, (-1, 1) + {trailing})"

        return self._spectral("spectrogram", x, w, fs, noverlap, nfft, detrend, scaling, per_segment)

    def _spectral(self, primitive, x, w, fs, noverlap, nfft, detrend, scaling, assemble):
        """The segment densities ``welch`` averages and ``spectrogram`` keeps, which *assemble* lays out.

        ``x`` is cut into segments of ``len(window)`` samples, ``len(window) - noverlap`` apart, a trailing remainder dropped. With ``detrend`` each segment's mean is removed first (scipy's ``'constant'``). Each segment is multiplied by ``window`` and transformed by a real FFT of length ``nfft``. *assemble* receives the squared magnitudes (segment by frequency by the trailing axes of ``x``), the one-sided weights (2 on every bin but DC and an even ``nfft``'s Nyquist bin, 1 there) and the trailing axes' broadcast shape, and the result is divided by ``fs * sum(window**2)``, power per unit frequency, or with ``scaling`` ``spectrum`` by ``sum(window)**2``, power, as scipy scales them. ``x`` and ``window`` are bound once through a lambda, so each is evaluated once however often the formula reads it.
        """
        af, X, W, n = self._afn, "_x", "_w", "_n"
        length = f"{W}.shape[0]"
        starts = f"{af('arange')}(0, {X}.shape[0] - {length} + 1, {length} - _o)"
        seg = f"{X}[{starts}[:, None] + {af('arange')}({length})[None, :]]"
        if detrend:
            seg = f"({seg} - {af('mean')}({seg}, axis=1, keepdims=True))"
        trailing = f"(1,) * ({X}.ndim - 1)"
        power = f"{af('abs')}({af('fft.rfft')}({seg} * {af('reshape')}({W}, (1, -1) + {trailing}), n={n}, axis=1)) ** 2"
        k = f"{af('arange')}({n} // 2 + 1)"
        weights = f"{af('where')}(({k} == 0) | (2 * {k} == {n}), 1, 2)"
        signature = _SPECTRAL_SIGNATURE.format(primitive)
        lengths = f"{self._length(noverlap, signature, 'noverlap')}, {self._length(nfft, signature, 'nfft')}"
        scale = f"({fs}) * {af('sum')}({W} ** 2)" if scaling == "density" else f"{af('sum')}({W}) ** 2"
        return f"(lambda _x, _w, _o, _n: {assemble(power, weights, trailing)} / ({scale}))({x}, {w}, {lengths})"

    def _histogram(self, x, n_bins, lower, upper, *, density):
        """``histogram(x, n_bins, lower, upper, density)``: the number of entries of ``x``, read flat, in each of ``n_bins`` bins of equal width from ``lower`` to ``upper``, as ``numpy.histogram(x, n_bins, (lower, upper))`` cuts them: each bin closed below and open above, the last closed on both sides, an entry outside the range or NaN not counted. With ``density`` each count is divided by the bin width and the total count, so the result integrates to 1 over the range.

        ``n_bins`` fixes the result's length, so it is an integer known when the code is compiled; ``lower`` and ``upper`` may be traced. The curated ``tvbo:functions/Histogram`` is the analysis function that also returns the edges and centres and takes a mask; this primitive is the count alone, inside an equation.
        """
        signature = "histogram(x, n_bins, lower, upper, density)"
        bins = self._length(n_bins, signature, "n_bins")
        return f"{self._afn('histogram')}({x}, bins={bins}, range=({lower}, {upper}), density={density})[0]"

    def _corrcoef(self, M):
        """``corrcoef(M)``: the Pearson correlation between the rows of ``M``, as ``numpy.corrcoef(M)`` computes it, a matrix with one row and column per row of ``M``. The functional connectivity of a time-by-node series ``x`` is ``corrcoef(transpose(x))``, which is ``numpy.corrcoef(x, rowvar=False)``. Two vectors are correlated by ``pearson``."""
        return f"{self._afn('corrcoef')}({M})"

    def _off_diagonal(self, M):
        """``off_diagonal(M)``: the entries of the square matrix ``M`` off its main diagonal, flat and row by row, which is ``M[~numpy.eye(n, dtype=bool)]``; leading axes of ``M`` are kept, so a stack of matrices gives one row of entries per matrix.

        The entries are gathered by index, not by a boolean mask, so the result has a shape known when the code is compiled: entry ``k`` is row ``k // (n - 1)`` and column ``k % (n - 1)``, moved one to the right where it reaches the diagonal. ``M`` is bound once, so an expression passed as ``M`` is evaluated once.
        """
        n = "_m.shape[-1]"
        step = f"max({n} - 1, 1)"
        k = f"{self._afn('arange')}({n} * ({n} - 1))"
        return f"(lambda _m: (lambda _r, _c: _m[..., _r, _c + (_c >= _r)])({k} // {step}, {k} % {step}))({M})"

    def _tukey(self, n, alpha):
        """``tukey(n, alpha)``: the periodic Tukey window of ``n`` samples, which is ``scipy.signal.windows.tukey(n, alpha, sym=False)`` and ``scipy.signal.get_window(('tukey', alpha), n)``, the default window of ``scipy.signal.spectrogram`` at ``alpha = 0.25``.

        A cosine taper rises over the first ``floor(alpha n / 2) + 1`` samples and falls over the last ``floor(alpha n / 2)``, and the samples between are 1. Each taper is written as scipy writes it, so the numpy form matches scipy bit for bit. ``alpha <= 0`` is the rectangular window and ``alpha >= 1`` the periodic Hann window (:meth:`_hann`), as scipy has them, and a one-sample window is ``[1]``. ``alpha`` decides which formula runs, so it is a number when the code runs, not a traced value.
        """
        af = self._afn
        k, edge = f"{af('arange')}(_m)", f"{af('floor')}(_a * _m / 2.0)"
        rise = f"0.5 * (1 + {af('cos')}({af('pi')} * (-1 + 2.0 * {k} / _a / _m)))"
        fall = f"0.5 * (1 + {af('cos')}({af('pi')} * (-2.0 / _a + 1 + 2.0 * {k} / _a / _m)))"
        taper = self._where3(f"{k} <= {edge}", rise, self._where3(f"{k} >= _m - {edge}", fall, "1.0"))
        length = self._length(n, "tukey(n, alpha)", "n")
        return f"(lambda _m, _a: {af('ones')}(_m) if _a <= 0 or _m == 1 else {self._hann_of_m()} if _a >= 1 else {taper})({length}, {alpha})"

    def _boxcar(self, n):
        """``get_window('boxcar', n)``: the rectangular window, ``n`` ones."""
        return f"{self._afn('ones')}({self._length(n, 'boxcar(n)', 'n')})"

    def _linalg(self, name):
        """Module path for a linear-algebra routine (``np.linalg.eigvals``)."""
        return self._afn(f"linalg.{name}")

    def _sample(self, distribution, key, substream, params, shape):
        """A draw from ``distribution`` given explicit PRNG state and a sub-stream index.

        ``substream`` selects an independent stream derived from the generator's base seed, so two draws in one procedure are independent *and* every backend derives them the same structural way (here a freshly-seeded Generator; under jax a folded key). Without it, backends would differ in how draws decorrelate — the silent cross-backend divergence the RNG contract exists to prevent.
        """
        shape_arg = f", size=({', '.join(shape)},)" if shape else ""
        rng = f"{self._afn('random.default_rng')}({key} + {substream})"
        return f"{rng}.{distribution}({', '.join(params)}{shape_arg})"

    def _pearson(self, x, y):
        """``pearson(x, y)``: the Pearson correlation of two FLAT/1-D operands, reduced over all elements.

        This is the per-step, node-collapsing correlation an observer needs (e.g. corr(in-strength, flow-potential) for one timestep); it is NOT a columnwise correlation of 2-D operands. Distinct from the loss-helper ``correlation`` in ``codegen/functions.py``, which is a preserved call to a generated function, not an inline-expanded expression primitive.
        """
        # Pearson r over the shared axis, expanded into the reduction primitives so it is backend-agnostic: sum(xc*yc) / sqrt(sum(xc^2)*sum(yc^2)), xc = x - mean(x).
        xc = f"({x} - {self._afn('mean')}({x}))"
        yc = f"({y} - {self._afn('mean')}({y}))"
        num = f"{self._afn('sum')}({xc} * {yc})"
        den = f"{self._afn('sqrt')}({self._afn('sum')}({xc}**2) * {self._afn('sum')}({yc}**2))"
        return f"({num} / {den})"

    def _spearman(self, x, y, mask):
        """``spearman(x, y, mask)``: Spearman's rank correlation of ``x`` and ``y`` over the entries where ``mask`` is nonzero, ties given their average rank, which is ``scipy.stats.spearmanr`` of the kept entries alone.

        The three are read flat, entry by entry, so they hold the same number of entries, as a padded group's vertices and its mask do. An entry the mask leaves out is excluded twice. It is counted in no kept entry's rank: each kept entry's rank is the number of kept entries below it, plus half the number tied with it, itself included, plus one half, as :meth:`_rankdata` counts a whole axis, so the kept entries rank 1 to n among themselves. And its own rank is set to the kept entries' mean rank, (n + 1) / 2, so it adds nothing to the Pearson correlation of the ranks (:meth:`_pearson`) and leaves the ranks' means where the kept entries put them. A left-out entry's value only ever meets a comparison, so padding needs no cleaning, NaN included; a kept entry has to hold a number. Fewer than two kept entries, or kept ranks all tied, give NaN, as scipy does. Like :meth:`_rankdata` it compares every pair, so it holds the square of the entry count.
        """
        kept = self._expand_dims("_m", 0)

        def ranks(v):
            others, each = self._expand_dims(v, 0), self._expand_dims(v, 1)
            below = self._reduce_axis("sum", f"({kept} & ({others} < {each}))", 1)
            tied = self._reduce_axis("sum", f"({kept} & ({others} == {each}))", 1)
            return self._where3("_m", f"({below} + ({tied} + 1) / 2)", f"(({self._afn('sum')}(_m) + 1) / 2)")

        flat = ", ".join(f"{self._afn('ravel')}({a})" for a in (x, y))
        correlation = f"(lambda _rx, _ry: {self._pearson('_rx', '_ry')})({ranks('_x')}, {ranks('_y')})"
        return f"(lambda _x, _y, _m: {correlation})({flat}, {self._afn('ravel')}({mask}) != 0)"

    def _upper_triangle(self, M, k):
        """``upper_triangle(M, k)``: the entries of ``M`` on and above its ``k``-th diagonal as one flat vector, row by row, which is ``M[numpy.triu_indices(n, k, m)]``.

        ``k = 1`` drops the diagonal, leaving the off-diagonal half of a symmetric matrix once: the entries a Pearson agreement between a simulated and an empirical FC is computed over, ``pearson(upper_triangle(fc, 1), upper_triangle(empirical_fc, 1))``, so neither the constant diagonal nor the mirrored half inflates it. ``M`` is bound once, so an expression passed as ``M`` is evaluated once.
        """
        return f"(lambda _m: _m[{self._afn('triu_indices')}(_m.shape[0], {k}, _m.shape[1])])({M})"

    def _window_mean(self, X, w):
        return f"{self._afn('mean')}({X}.reshape(-1, {w}, *{X}.shape[1:]), axis=1)"

    def _complete_window_mean(self, X, w):
        """``complete_window_mean(X, w)``: the mean of each complete window of ``w`` samples along the leading axis, counted from the first sample, a trailing partial window dropped.

        Printed as a static slice, reshape and mean, the operations of tvboptim's ``TemporalAverage``, so the two reduce in the same order wherever the input is a traced value or a constant the compiler folds.
        """
        return f"(lambda _x: {self._afn('mean')}(_x[: (_x.shape[0] // {w}) * {w}].reshape((-1, {w}) + _x.shape[1:]), axis=1))({X})"

    def _strided_convolve(self, X, k, s):
        """``strided_convolve(X, k, s)``: the ``'valid'`` convolution of ``X`` (leading time axis) with kernel ``k``, evaluated ONLY at output indices ``[s::s]``.

        Fuses a full convolution and a strided subsample: computing just the retained outputs is a small ``(n_kept, len(k))`` window matmul instead of an FFT over the whole signal, so it avoids the FFT buffer entirely. Trailing axes are preserved (per-node), matching ``fftconvolve(..., 'valid')[s::s]``.
        """
        # 'valid' convolution X⊛k sampled only at the [s::s] output indices. Build the retained windows by gathering the leading (time) axis with the index grid kept[:, None] + arange(len(k)), then contract the reversed kernel over the window axis; trailing axes (nodes, …) ride along via tensordot. Equivalent to fftconvolve(X, k, 'valid')[s::s] to FFT roundoff, and byte-identical to a direct full 'valid' convolution then [s::s] — no FFT buffer.
        af = self._afn
        kept = f"{af('arange')}({s}, {X}.shape[0] - {k}.shape[0] + 1, {s})"
        idx = f"({kept}[:, None] + {af('arange')}({k}.shape[0])[None, :])"
        return f"{af('tensordot')}({k}[::-1], {X}[{idx}], axes=([0], [1]))"

    def _sampled_convolve(self, X, k, s):
        """``sampled_convolve(X, k, s)``: the samples of :meth:`_strided_convolve`; a backend that has to match another implementation's arithmetic overrides the route."""
        return self._strided_convolve(X, k, s)

    def _convolve(self, x, k):
        """``convolve(x, k)``: the ``'valid'`` convolution of every column of ``x`` along its leading axis with the 1-D kernel ``k``, ``len(x) - len(k) + 1`` samples, each the window that ends on its sample, by FFT as ``scipy.signal.fftconvolve`` computes it. It always takes the FFT route and keeps every sample, where ``sampled_convolve`` keeps only every ``s``-th and picks its route by size. ``k`` is reshaped to broadcast along the trailing axes of ``x``; both are bound once through a lambda."""
        return f"(lambda _x, _k: scipy.signal.fftconvolve(_x, {self._afn('reshape')}(_k, (-1,) + (1,) * (_x.ndim - 1)), mode='valid', axes=0))({x}, {k})"

    def _shape(self, base, axis):
        return f"{base}.shape[{axis}]"

    def _render_index(self, base, specs):
        """Render ``base[...]`` with Python 0-based slices.

        ``specs`` is a per-axis list; each entry is ``None`` (full ``:``) or ``(start, stop, step)`` with ``None`` parts.
        """
        parts = []
        for s in specs:
            if s is None:
                parts.append(":")
                continue
            start, stop, step = s
            lo = "" if start is None else self._print(start)
            hi = "" if stop is None else self._print(stop)
            parts.append(f"{lo}:{hi}" if step is None else f"{lo}:{hi}:{self._print(step)}")
        return f"{self._print(base)}[{', '.join(parts)}]"

    def _slice_axis(self, base, axis, start, stop, step=None):
        rng = f"{self._afn('arange')}({self._print(start)}, {self._print(stop)}"
        rng += f", {self._print(step)})" if step is not None else ")"
        return f"{self._afn('take')}({base}, {self._int_index(rng, start, stop, step)}, axis={axis})"

    def _slice_from(self, base, axis, start):
        rng = f"{self._afn('arange')}({self._print(start)}, {self._shape(base, axis)})"
        return f"{self._afn('take')}({base}, {self._int_index(rng, start)}, axis={axis})"

    def _int_index(self, rng, *bounds):
        """An index range, cast to integer only when its bounds are not already integral.

        Indexing requires integers. A literal bound is already one and the cast would be noise on every slice in the codebase, so it is not applied. A DERIVED bound is not: the number of whole windows that fit in a trace is ``floor((n - 1) / w)``, and `floor` returns a real, so the range comes out floating and indexing rejects it with ``indices must have an integer type``. The cast goes on the index rather than on the expression that computed the bound, because it is indexing that demands an integer; `floor` is doing real arithmetic and is right to return a real.

        A bound counts as integral only when SymPy says so outright. ``is_integer`` is tri-state there -- ``True``, ``False``, or ``None`` for "cannot tell" -- while on a plain Python number it is a bound METHOD and therefore truthy whatever the value is, so a bare truth test would read 2.5 as whole and skip the cast the bound needs.
        """
        if all(b is None or getattr(b, "is_integer", None) is True for b in bounds):
            return rng
        return f"{rng}.astype(int)"


class _ReservedWordsMixin:
    """A printer of a language whose :attr:`reserved_words` cannot be names.

    The code generated around a printed expression declares the names the expression reads as they are written, a parameter of a model or an argument of a function, so a symbol named like a reserved word that the printer writes as a name is refused, naming it, wherever it stands, indexed or not, in a matrix or a sequence; one the printer writes as what it names prints, the axis ``end`` of ``slice_axis(x, end, 0, 2)`` in Julia written as its position (:func:`_afp_axis`). The names a model or a standalone function declares are checked once where its code is generated (:func:`refuse_reserved_names`).
    """

    reserved_language = ""
    """The language the reserved words are of, as a refusal names it."""

    def _print_Symbol(self, expr):
        """*expr* written as its name; one named like a reserved word is refused."""
        if expr.name in self.reserved_words:
            raise ValueError(
                f"{expr.name!r} is a reserved word of {self.reserved_language}, and the code generated around an expression declares the names it reads as they are written; name it otherwise."
            )
        return super()._print_Symbol(expr)

    def _print_IndexedBase(self, expr):
        """The base of an indexed name written as the symbol it labels is, so a reserved word is refused there as anywhere."""
        return self._print(expr.label)

    def _print_Indexed(self, expr):
        """``base[index, ...]``, the base printed (:meth:`_print_IndexedBase`); SymPy's own writes it as it is named."""
        return f"{self._print(expr.base)}[{', '.join(self._print(index) for index in expr.indices)}]"


class _PythonKeywordsMixin(_ReservedWordsMixin):
    """Python's keywords as the reserved words of a printer of Python code; SymPy's own list leaves out ``async`` and ``await``."""

    reserved_language = "Python"
    reserved_words = frozenset(keyword.kwlist)


class _JuliaKeywordsMixin(_ReservedWordsMixin):
    """Julia's reserved words, those its manual lists, as the reserved words of a printer of Julia code; SymPy's Julia printer has none. ``public``, a keyword only at the start of a top-level statement, is a name everywhere an expression stands."""

    reserved_language = "Julia"
    reserved_words = frozenset(
        "baremodule begin break catch const continue do else elseif end export false finally for function global if import let local macro module quote return struct true try using while".split()
    )


class _CKeywordsMixin(_ReservedWordsMixin):
    """C's keywords, and those C++ adds, which CUDA code is compiled as, as the reserved words of a printer of C code; SymPy's C printer writes a symbol named like a keyword under another name than the code around it declares."""

    reserved_language = "C"
    reserved_words = frozenset(
        "alignas alignof and and_eq asm auto bitand bitor bool break case catch char class compl const const_cast constexpr continue decltype default delete do double dynamic_cast else enum explicit export extern false float for friend goto if inline int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected public register reinterpret_cast restrict return short signed sizeof static static_assert static_cast struct switch template this thread_local throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq".split()
    )


_RESERVED_WORDS = {mixin.reserved_language.lower(): mixin for mixin in (_PythonKeywordsMixin, _JuliaKeywordsMixin)}
"""The printer of each output language (:func:`tvbo.generate.printing.templater.source_language`) that reserves words and declares every name of a record, by that language. The one C format, the CUDA kernel, writes functions and couplings in place and checks the variables it declares itself."""

_DECLARING_SLOTS = (
    "parameters",
    "derived_parameters",
    "derived_variables",
    "coupling_inputs",
    "state_variables",
    "functions",
    "arguments",
)
"""The slots of a model, a coupling, an experiment or a function whose entries the code generated from it declares by name: an experiment's own `functions` among them, a coupling's `parameters`."""


def _declared_names(model, slots=_DECLARING_SLOTS):
    """Every name *model* declares, a model, a coupling, an experiment or a function: each entry of its *slots* and each argument of a function among them."""
    for slot in slots:
        for name, item in keyed_items(getattr(model, slot, None), slot):
            yield name
            yield from (argument for argument, _ in keyed_items(getattr(item, "arguments", None), "arguments"))


def refuse_reserved_names(models, language: str) -> None:
    """Refuse a model, a coupling, an experiment or a function among *models* that declares a name *language* reserves (:data:`_RESERVED_WORDS`), naming the word and the record, by its name or else its label: the code generated from it in that language writes every name it declares as it is written, whether or not an expression reads it. A language that reserves none of them here, the XML of NeuroML and LEMS or YAML, takes every name; the NeuroML adapter is the one generator that writes the names of a model's nested `components`."""
    printer = _RESERVED_WORDS.get(language)
    if printer is not None:
        refuse_declared_names(models, printer.reserved_words, f"a reserved word of {printer.reserved_language}")


def refuse_declared_names(models, taken, meaning: str, slots=_DECLARING_SLOTS) -> None:
    """Refuse a model, a coupling, an experiment or a function among *models* that declares one of the names *taken* in one of its *slots*, naming the name, what it is in the generated code (*meaning*) and the record."""
    for model in models:
        declared = sorted(set(_declared_names(model, slots)) & taken)
        if declared:
            raise ValueError(
                f"{getattr(model, 'name', None) or getattr(model, 'label', None)!r} declares {declared[0]!r}, {meaning}, which the code generated from it would write as a name; name it otherwise."
            )


class _ElementwiseLogicMixin:
    """``&`` and ``|`` taken entry by entry, as nested ``logical_and`` and ``logical_or``, for the array printers: SymPy's own form stacks the operands into one array and reduces it, which refuses two comparisons on different axes, such as a per-model test beside a per-step one, instead of broadcasting them."""

    def _print_And(self, expr):
        return self._minmax("logical_and", expr.args)

    def _print_Or(self, expr):
        return self._minmax("logical_or", expr.args)


class NumPyPrinter(_PythonKeywordsMixin, _ElementwiseLogicMixin, _ArrayFunctionPrinterMixin, spn.NumPyPrinter):
    """NumPy code printer for TVBO symbolic expressions.

    Extends SymPy's `NumPyPrinter` with the array-function vocabulary from `ARRAY_FUNCTION_MAPPINGS["numpy"]` and the backend-abstracted array primitives supplied by `_ArrayFunctionPrinterMixin`. Known functions and constants are module-qualified with `module`, and `erf`/`erfc` are routed to `scipy.special`.

    Args:
        settings: Printer settings forwarded to the SymPy base printer.
        module: Module prefix used to qualify NumPy names (e.g. `np`).
    """

    def __init__(self, settings=None, module="np"):
        self._module = module
        self._kf = _qualify(module, spn._known_functions_numpy)
        self._kc = _qualify(module, spn._known_constants_numpy)

        self._kf.update({"erfc": "scipy.special.erfc"})
        self._kf.update({"erf": "scipy.special.erf"})
        super().__init__(settings=settings)
        self.known_functions.update(_qualify(module, _MODULE_ARRAY_FUNCTIONS))

    def _module_format(self, fqn, register=True):
        """Drop the separator SymPy leaves behind when this printer has no module.

        SymPy builds some of its own names as ``self._module + ".sqrt"``, which for a module-less printer is the unparseable ``.sqrt``. Declared here rather than on ``_ArrayFunctionPrinterMixin``: that mixin also serves the Julia printers, whose base has no ``_module_format`` to delegate to, so the override would be a latent ``AttributeError`` there. A no-op for any printer that does have a module.
        """
        formatted = super()._module_format(fqn, register)
        return formatted[1:] if not self._module and formatted.startswith(".") else formatted


class JaxPrinter(_PythonKeywordsMixin, _ElementwiseLogicMixin, _ArrayFunctionPrinterMixin, spn.JaxPrinter):
    """JAX code printer for TVBO symbolic expressions.

    Extends SymPy's `JaxPrinter` with the array-function vocabulary from `ARRAY_FUNCTION_MAPPINGS["jax"]` and the mixin's array primitives, routing `erf`/`erfc`/`gamma` to `jsp.special`, where they take traced values. When broadcasting inference is enabled it analyzes the index usage of indexed subexpressions to insert explicit axes so that `jnp` operations broadcast correctly.

    Args:
        settings: Printer settings forwarded to the SymPy base printer.
        module: Module prefix used to qualify JAX names (e.g. `jnp`).
    """

    def __init__(self, settings=None, module="jnp"):
        self._module = module
        self._kf = _qualify(module, spn._known_functions_numpy)
        self._kc = _qualify(module, spn._known_constants_numpy)

        self._kf.update({"erfc": "jsp.special.erfc"})
        self._kf.update({"erf": "jsp.special.erf"})
        self._kf.update({"gamma": "jsp.special.gamma"})
        super().__init__(settings=settings)
        self.known_functions.update(_qualify(module, _MODULE_ARRAY_FUNCTIONS))
        # Context for broadcasting inference
        self._index_context = None  # Set by top-level print to enable broadcasting

    def _scatter_sum(self, values, index, size):
        """``scatter_sum`` as an ``.at[index].add`` on fresh zeros, which adds a slot named twice as ``numpy.add.at`` does and stays functional under tracing."""
        return f"(lambda _v, _i: {self._slots(size)}.at[_i].add(_v))({values}, {index})"

    def _sample(self, distribution, key, substream, params, shape):
        """Draw from ``distribution`` with an explicit, functionally-pure PRNG key.

        ``substream`` is folded into the key, the jax-native way to derive an independent stream from an integer — structurally the same derivation numpy performs by re-seeding, which is what the RNG contract requires of every backend.

        jax.random exposes standardised variates, so location/scale families are composed from the standard draw rather than passed as parameters — which is also what keeps the draw differentiable with respect to those parameters. The shape is required (there is no implicit scalar draw), so an empty shape renders as ``()``.
        """
        shape_arg = f"({', '.join(shape)},)" if shape else "()"
        rnd = "jax.random"
        key = f"jax.random.fold_in({key}, {substream})"
        if distribution == "normal":
            mean, std = params
            return f"({mean} + {std} * {rnd}.normal({key}, {shape_arg}))"
        if distribution == "uniform":
            lo, hi = params
            return f"{rnd}.uniform({key}, {shape_arg}, minval={lo}, maxval={hi})"
        if distribution == "lognormal":
            mu, sigma = params
            return f"{self._afn('exp')}({mu} + {sigma} * {rnd}.normal({key}, {shape_arg}))"
        if distribution == "beta":
            a, b = params
            return f"{rnd}.beta({key}, {a}, {b}, {shape_arg})"
        if distribution == "exponential":
            (scale,) = params
            return f"({scale} * {rnd}.exponential({key}, {shape_arg}))"
        raise ValueError(f"jax sampler for distribution {distribution!r} is not defined.")

    def _analyze_indices(self, expr):
        """Analyze all indexed expressions to build index context.

        Returns a dict mapping index symbols to their position (axis), the maximum dimensionality found, and Sum reduction info.

        Example: For expr containing a[i,j], b[i,j], rmse[i]:
        - index_positions = {i: 0, j: 1}
        - max_dims = 2

        For Sum(f(a[i,j]), (j, 0, m-1)) - the result has only index i.
        """
        from sympy import Indexed, Sum, preorder_traversal

        index_positions = {}  # {index_symbol: axis_position}
        max_dims = 0
        sum_reduced_indices = set()  # Indices that are reduced by Sum

        for sub_expr in preorder_traversal(expr):
            if isinstance(sub_expr, Sum):
                # Track which indices are being summed over
                for limit in sub_expr.limits:
                    sum_reduced_indices.add(limit[0])
            elif isinstance(sub_expr, Indexed):
                indices = sub_expr.indices
                # Only count indices that are NOT reduced by a Sum
                [idx for idx in indices if idx not in sum_reduced_indices]
                max_dims = max(max_dims, len(indices))
                for pos, idx in enumerate(indices):
                    if idx not in index_positions:
                        index_positions[idx] = pos

        return {"positions": index_positions, "max_dims": max_dims, "reduced": sum_reduced_indices}

    def _print_with_broadcasting(self, expr):
        """Print expression with automatic broadcasting inference.

        Analyzes index usage across the entire expression and generates appropriate broadcasting (e.g., [:, None]) for lower-dimensional terms.
        """
        # Analyze the full expression to understand index context
        self._index_context = self._analyze_indices(expr)
        try:
            return self._print(expr)
        finally:
            self._index_context = None

    def _print_Indexed(self, expr):
        """Print indexed expression with automatic broadcasting.

        A concrete component index (`x_j[1]`) prints as written, with or without an index context. When index context is set:
        - a[i,j] in a 2D context -> a (no change needed)
        - rmse[i] in a 2D context -> rmse[:, None] (broadcast over missing j dimension)

        The key insight: if rmse[i] appears alongside a[i,j], then:
        - i is at axis 0 for both
        - j is at axis 1, but rmse doesn't have it
        - So rmse needs [:, None] to broadcast correctly
        """
        base_name = self._print(expr.base)
        indices = expr.indices

        if all(getattr(index, "is_Integer", False) for index in indices):
            return f"{base_name}[{', '.join(str(int(index)) for index in indices)}]"
        if self._index_context is None:
            return base_name

        max_dims = self._index_context["max_dims"]
        index_positions = self._index_context["positions"]

        # If this indexed expr has the same dimensionality as max, no broadcasting needed
        if len(indices) >= max_dims:
            return base_name

        covered_axes = set()  # broadcasting dims are added for the axes this expr does not cover
        for idx in indices:
            if idx in index_positions:
                covered_axes.add(index_positions[idx])

        # Build slice notation: [:, None, :, None, ...] where : is for axes we have, None is for axes we're missing
        slices = []
        for axis in range(max_dims):
            if axis in covered_axes:
                slices.append(":")
            else:
                slices.append("None")

        return f"{base_name}[{', '.join(slices)}]"

    def _print_Sum(self, expr):
        """Convert SymPy Sum to jnp.sum for array operations.

        Handles patterns with single, multi-index, or nested sums:

        Single index (full reduction):
        - Sum(x[i], (i, 0, n-1)) -> jnp.sum(x)
        - Sum(x[i]*y[i], (i, 0, n-1)) -> jnp.sum(x*y)

        Multi-index (partial reduction - row/column-wise):
        - Sum(a[i,j], (j, 0, m-1)) -> jnp.sum(a, axis=1)  # sum over j (cols), keep i (rows)
        - Sum((a[i,j] - b[i,j])**2, (j, 0, m-1)) -> jnp.sum((a - b)**2, axis=1)

        Nested sums (full reduction over multiple indices):
        - Sum(a[i,j], (i, 0, n-1), (j, 0, m-1)) -> jnp.sum(a)  # full reduction

        The dummy index position determines the axis: for a[i,j], i=axis0, j=axis1.
        Summing over j means axis=1. The remaining index i yields the output shape.
        """
        from sympy import Indexed, preorder_traversal

        func = expr.function  # The expression being summed
        limits = expr.limits  # ((i, lower, upper), (j, lower, upper), ...)

        if not limits:
            # No limits - just print the function
            return f"{self._module}.sum({self._print(func)})"

        # Collect ALL dummy variables from all limits
        dummies = [lim[0] for lim in limits]

        # Find all indexed expressions and determine axes from index positions
        axes = []  # List of axes to reduce over
        max_indices = 0
        remaining_indices = set()  # Indices that remain after reduction

        for sub_expr in preorder_traversal(func):
            if isinstance(sub_expr, Indexed):
                indices = sub_expr.indices
                if len(indices) > max_indices:
                    max_indices = len(indices)
                # Find positions of all dummies in this indexed expression
                for idx, index_sym in enumerate(indices):
                    if index_sym in dummies:
                        if idx not in axes:
                            axes.append(idx)
                    else:
                        remaining_indices.add(index_sym)

        # Replace indexed expressions: remove the summed indices
        result = func
        for sub_expr in list(preorder_traversal(func)):
            if isinstance(sub_expr, Indexed):
                has_dummy = any(d in sub_expr.indices for d in dummies)
                if has_dummy:
                    # Replace indexed expr with its base array
                    result = result.subs(sub_expr, sub_expr.base)

        # Generate code with appropriate axis specification
        n_axes_to_reduce = len(axes)
        if n_axes_to_reduce == max_indices or n_axes_to_reduce == 0:
            # Full reduction: summing over ALL indices -> scalar
            return f"{self._module}.sum({self._print(result)})"
        elif n_axes_to_reduce == 1:
            # Partial reduction over single axis
            axis = axes[0]
            sum_code = f"{self._module}.sum({self._print(result)}, axis={axis})"

            # Check if we need to add broadcasting dimensions
            if self._index_context is not None:
                ctx_max_dims = self._index_context["max_dims"]
                ctx_positions = self._index_context["positions"]

                # The Sum result has (max_indices - 1) dimensions
                result_dims = max_indices - 1

                if result_dims < ctx_max_dims:
                    covered_axes = set()
                    for idx in remaining_indices:
                        if idx in ctx_positions:
                            covered_axes.add(ctx_positions[idx])

                    # Build slice notation
                    slices = []
                    for ax in range(ctx_max_dims):
                        if ax in covered_axes:
                            slices.append(":")
                        else:
                            slices.append("None")

                    sum_code = f"({sum_code})[{', '.join(slices)}]"

            return sum_code
        else:
            axes_tuple = tuple(sorted(axes))  # back to front, so earlier axis numbers stay valid
            return f"{self._module}.sum({self._print(result)}, axis={axes_tuple})"

    def _convolve(self, x, k):
        """The JAX form: ``jax.scipy.signal.fftconvolve`` of one column, mapped by one ``vmap`` over axis 1 for each trailing axis of ``x``, so a ``(time, variable, node)`` signal is mapped over its variables and, inside, over its nodes."""
        column = "lambda _c: jax.scipy.signal.fftconvolve(_c, _k, 'valid')"
        nest = f"(lambda _nest: _nest(_nest, _x.ndim - 1))(lambda _nest, _n: ({column}) if _n == 0 else jax.vmap(_nest(_nest, _n - 1), in_axes=1, out_axes=1))"
        return f"(lambda _x, _k: {nest}(_x))({x}, {k})"

    def _sampled_convolve(self, X, k, s):
        """The JAX form, computed as tvboptim's ``HRFBold`` computes its ``'valid'`` samples so the two agree bit for bit.

        ``X`` is ``[time, channel, node]``. Nothing is emitted while the valid length does not exceed ``s``. Otherwise the route is chosen from the static shapes as tvboptim chooses it: one reversed-kernel dot per retained sample where that is no more work than one padded FFT (``n_emit * len(k) <= L * max(1, log2(L))`` for the power of two ``L`` covering the full convolution), else the FFT convolution of every channel and node, sampled at ``[s::s]``.
        """
        direct = f"jax.lax.map(lambda _i: jnp.tensordot(_k[::-1], jax.lax.dynamic_slice_in_dim(_x, _i, _k.shape[0], axis=0), axes=(0, 0)), jnp.arange({s}, _v, {s}))"
        fft = f"jax.vmap(lambda _c: jax.vmap(lambda _s: jax.scipy.signal.fftconvolve(_s, _k, mode='valid'), in_axes=1, out_axes=1)(_c), in_axes=1, out_axes=1)(_x)[{s}::{s}]"
        fft_work = (
            "(lambda _l: _l * max(1, _l.bit_length() - 1))(1 << (max(1, _x.shape[0] + _k.shape[0] - 1) - 1).bit_length())"
        )
        route = f"({direct} if ((_v - 1) // {s}) * _k.shape[0] <= {fft_work} else {fft})"
        return f"(lambda _x, _k: (lambda _v: _x[:0] if _v <= {s} else {route})(_x.shape[0] - _k.shape[0] + 1))({X}, {k})"


class JuliaPrinter(_JuliaKeywordsMixin, _ArrayFunctionPrinterMixin, spj.JuliaCodePrinter):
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
            return _ARRAY_FUNCTION_PRINTERS[name](self, expr)
        return spj.JuliaCodePrinter._print_Function(self, expr)

    def _print_Piecewise(self, expr):
        """Print a Piecewise, flagging its branch bodies as domain-unsafe.

        numpy/JAX evaluate every ``where`` branch and let out-of-domain ops yield NaN (harmlessly discarded by the select). Julia's ``ifelse`` is also eager, but its ``sqrt``/``^`` *throw* ``DomainError`` on a negative argument instead of returning NaN — so a dead branch (e.g. ``sqrt`` of a momentarily-negative discriminant) aborts the whole solve. Flag the bodies so ``_print_Pow`` routes domain-restricted powers through NaNMath and restores the numpy contract.
        """
        prev = self._in_piecewise
        self._in_piecewise = True
        try:
            return print_Piecewise(self, expr)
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
        """Julia's `ifelse`, which is what lets `print_Piecewise` be shared rather than reimplemented."""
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

    def _mat_dot(self, a, b):
        # `dot(X, M)` is `result[j] = sum_i X[i]*M[i][j]`; `reduce(hcat, M)` is Mᵀ, so this reproduces it.
        return f"(reduce(hcat, {b}) * {a})"

    def _outer(self, a, b):
        # Column-vector outer product a_i b_j -> a * transpose(b) (real: == adjoint).
        return f"({a} * transpose({b}))"

    def _diag(self, base):
        return f"diag({base})"

    def _refuse_a_stack_of_matrices(self, m):
        """Refuse ``diag(M)`` of an operand *m* known to carry more than two axes, naming them: Julia's ``diag`` takes one matrix, and the diagonal of each matrix of a stack (:meth:`_ArrayFunctionPrinterMixin._diag`) is printed for numpy and jax only."""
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

    def _render_index(self, base, specs):
        parts = []
        for s in specs:
            if s is None:
                parts.append(":")
                continue
            start, stop, step = s
            lo = "1" if start is None else f"{self._print(start)} + 1"
            hi = "end" if stop is None else self._print(stop)
            parts.append(f"{lo}:{hi}" if step is None else f"{lo}:{self._print(step)}:{hi}")
        return f"{self._print(base)}[{', '.join(parts)}]"

    def _slice_axis(self, base, axis, start, stop, step=None):
        lo = f"{self._print(start)} + 1"
        hi = self._print(stop)
        rng = f"{lo}:{hi}" if step is None else f"{lo}:{self._print(step)}:{hi}"
        return f"selectdim({base}, {axis + 1}, {rng})"

    def _slice_from(self, base, axis, start):
        return f"selectdim({base}, {axis + 1}, {self._print(start)} + 1:{self._shape(base, axis)})"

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
        from sympy import Mul, Pow, Rational, S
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

    def _print_StrictGreaterThan(self, expr):
        return f"{self._print(expr.lhs)} .gt. {self._print(expr.rhs)}"

    def _print_GreaterThan(self, expr):
        return f"{self._print(expr.lhs)} .geq. {self._print(expr.rhs)}"

    def _print_StrictLessThan(self, expr):
        return f"{self._print(expr.lhs)} .lt. {self._print(expr.rhs)}"

    def _print_LessThan(self, expr):
        return f"{self._print(expr.lhs)} .leq. {self._print(expr.rhs)}"

    def _print_Equality(self, expr):
        return f"{self._print(expr.lhs)} .eq. {self._print(expr.rhs)}"

    def _print_Unequality(self, expr):
        return f"{self._print(expr.lhs)} .neq. {self._print(expr.rhs)}"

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
        from sympy.printing.precedence import PRECEDENCE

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
        from sympy.printing.precedence import PRECEDENCE

        if isinstance(item, (Piecewise, Min, Max)):
            printed = self._print(item)
            as_sum = PRECEDENCE["Add"]
            if as_sum < level or (not strict and as_sum <= level):
                return f"({printed})"
            return printed
        return super().parenthesize(item, level, strict)


class PythonCodePrinter(_PythonKeywordsMixin, _PythonCodePrinter):
    """Plain-Python code printer for TVBO symbolic expressions.

    Extends SymPy's `PythonCodePrinter` to run non-strict (partial printing of unknown constructs) and adds `ceil`, `sign`, and the `ARRAY_FUNCTION_MAPPINGS["python"]` vocabulary. `Piecewise` is rendered as nested conditional expressions and `sign(x)` as an inline comparison, so the output depends only on `math` and the standard library.

    Args:
        settings: Printer settings forwarded to the SymPy base printer; `strict` defaults to `False`.
    """

    def __init__(self, settings=None):
        settings = settings or {}
        # Be lenient: allow partial printing for unknown constructs
        settings.setdefault("strict", False)
        super().__init__(settings=settings)

        # Add additional math functions not in the base printer
        self.known_functions.update(
            {
                "ceil": "math.ceil",
                "sign": "math.copysign(1, {0})",  # Python's math doesn't have sign directly
            }
        )
        # Add array function mappings
        self.known_functions.update(ARRAY_FUNCTION_MAPPINGS["python"])

    def _print_Piecewise(self, expr):
        # Basic nested conditional for plain Python
        args = expr.args
        default = self._print(args[-1][0])
        result = default

        for value, condition in reversed(args[:-1]):
            condition_str = self._print(condition)
            value_str = self._print(value)
            result = f"({value_str} if {condition_str} else {result})"

        return result

    def _print_sign(self, expr):
        # sign(x) -> (1 if x > 0 else (-1 if x < 0 else 0))
        arg = self._print(expr.args[0])
        return f"(1 if {arg} > 0 else (-1 if {arg} < 0 else 0))"


class Brian2Printer(PythonCodePrinter):
    """Code printer for Brian2 equation strings.

    Brian2's equation DSL is Python-like but expects **unqualified** function names (``exp``, ``sin``, ``abs`` …), not the ``math.``-prefixed forms SymPy's ``PythonCodePrinter`` emits — Brian2 resolves them against its own runtime functions so the same equation compiles under any codegen target. Otherwise the plain-Python scalar printing (including the nested-conditional ``Piecewise``, which Brian2 accepts) is exactly what a per-neuron Brian2 equation needs. Units are not printed here — they are carried by the Brian2 namespace and the ``: dimension`` annotations the template adds.
    """

    # SymPy function name -> Brian2 function name (all unqualified).
    _BRIAN2_FUNCTIONS = {
        "exp": "exp",
        "log": "log",
        "log10": "log10",
        "sqrt": "sqrt",
        "sin": "sin",
        "cos": "cos",
        "tan": "tan",
        "sinh": "sinh",
        "cosh": "cosh",
        "tanh": "tanh",
        "asin": "arcsin",
        "acos": "arccos",
        "atan": "arctan",
        "floor": "floor",
        "ceiling": "ceil",
        "ceil": "ceil",
        "Abs": "abs",
        "sign": "sign",
    }

    def __init__(self, settings=None):
        super().__init__(settings=settings)
        # Override the math.-qualified names inherited from PythonCodePrinter.
        self.known_functions.update(self._BRIAN2_FUNCTIONS)

    def _print_sign(self, expr):
        # Brian2 has a native sign().
        return f"sign({self._print(expr.args[0])})"

    def _print_Piecewise(self, expr):
        """A comparison's 0/1 indicator, ``Piecewise((1, c), (0, True))``, as Brian2's ``int(c)``: its equations have no conditional expression, and ``int`` of a comparison is how they write one as a number. Any other ``Piecewise`` prints as :class:`PythonCodePrinter` prints it."""
        if len(expr.args) == 2 and expr.args[0].expr == 1 and expr.args[1].expr == 0 and expr.args[1].cond == S.true:
            return f"int({self._print(expr.args[0].cond)})"
        return super()._print_Piecewise(expr)


class TVBEquationPrinter(NumPyPrinter):
    """Print an expression for TVB's ``Equation.equation`` DSL.

    TVB evaluates that string with `numexpr` (falling back to `eval` against ``numpy.__dict__``), a vocabulary narrower than NumPy's in three ways: names are unqualified, comparisons are operators rather than ``numpy.greater`` calls, and boolean connectives are bitwise. Everything else is NumPy — in particular a `Piecewise` still lowers to ``where(...)`` through the one shared [`print_Piecewise`](#print_Piecewise), which is what makes a conditional stimulus array-safe. Rendering one as a Python ``a if c else b`` instead, as TVBO did before, produces a string `numexpr` refuses outright.

    The relational and boolean methods come from `StrPrinter`, whose operator spelling is exactly the accepted one but for the two equalities, which it writes as SymPy's ``Eq`` and ``Ne``.
    """

    _print_Relational = StrPrinter._print_Relational
    _print_And = StrPrinter._print_And
    _print_Or = StrPrinter._print_Or
    _print_Not = StrPrinter._print_Not

    def __init__(self, settings=None):
        super().__init__(settings=settings, module="")

    def _print_Equality(self, expr):
        return f"{self._print(expr.lhs)} == {self._print(expr.rhs)}"

    def _print_Unequality(self, expr):
        return f"{self._print(expr.lhs)} != {self._print(expr.rhs)}"


_PRINTERS = {
    "numpy": NumPyPrinter,
    "jax": JaxPrinter,
    "julia": JuliaPrinter,
    "mtk": MTKPrinter,
    "fortran": FortranPrinter,
    "python": PythonCodePrinter,
    "brian2": Brian2Printer,
    "tvb": TVBEquationPrinter,
    "sympy": StrPrinter,
    "symbolic": StrPrinter,
    "pyrates": StrPrinter,
}
"""The printer class for each target format that needs nothing but its settings; `lems` also takes the parameter names and is built in `get_printer`."""


def get_printer(format, parameters=None, order=None):
    """Return a code printer instance for the given target format.

    Args:
        format: Target output format. One of `numpy`, `jax`, `julia`, `mtk`, `fortran`, `python`, `brian2`, `tvb`, `lems`, or `sympy`/`symbolic`/`pyrates`.
        parameters: Parameter names passed to `LEMSPrinter`; used only for the `lems` format.
        order: Term ordering passed to the printer; `none` preserves source term order. When omitted the printer's default ordering is used.

    Returns:
        A configured printer instance for `format`.

    Raises:
        ValueError: If `format` is not a supported output format.
    """
    extra = {} if order is None else {"order": order}
    if format == "lems":
        return LEMSPrinter(settings={"parameters": parameters or [], **extra})
    printer = _PRINTERS.get(format)
    if printer is None:
        raise ValueError(f"Unsupported format: {format}")
    return printer(settings=extra or None)


def render_expression(
    expression,
    format="jax",
    user_functions=None,
    parameters=None,
    infer_broadcasting=False,
    preserve_order=False,
    dims=None,
    laid_axes=None,
    calls=None,
):
    """Render a SymPy expression or string to target format code.

    Uses parse_eq for proper handling of indexed expressions and Sum/Product.

    Parameters
    ----------
    expression : str, Equation or sympy.Expr
        The expression to render.
    format : str
        Target format ('jax', 'numpy', 'julia', 'python', etc.)
    user_functions : dict
        Custom function name mappings for the printer. These are also passed to parse_eq so they're recognized as functions (not implicit multiplication).
    parameters : list of str, optional
        Parameter names to define as Symbols. These OVERRIDE SymPy built-in functions (e.g., 'gamma' becomes Symbol('gamma'), not the gamma function).
    infer_broadcasting : bool
        If True, analyze indexed expressions and automatically add broadcasting dimensions (e.g., rmse[i] -> rmse[:, None] when used with a[i,j]). This enables mathematically correct notation to generate correct array code.
    preserve_order : bool
        If True, keep the source term order (no SymPy Add/Mul canonicalization) so generated code matches reference code operation-for-operation.
    dims : dict, optional
        The axis names each symbol carries (:func:`tvbo.specify.elaboration.dims.expression_dims`), so an axis argument may be a name (``sum_axis(x, node)``) and is resolved to its position here.
    laid_axes : dict, optional
        The axes each symbol the expression reads carries, on which the operands of each elementwise combination are laid on one set of axes by name (:func:`tvbo.specify.elaboration.dims.broadcast_by_name`); given, they stand for *dims*.
    calls : dict, optional
        The axes a call to each function it names leaves (:data:`tvbo.specify.elaboration.dims.Calls`), read with *dims* and *laid_axes*, so a call to a function no rule of the dims module follows is neither read as an elementwise combination of its arguments nor has its arguments laid as one.
    """
    if user_functions is None:
        user_functions = {}
    if isinstance(expression, (str, Equation)):
        # Both go to parse_eq as functions, else implicit multiplication splits `pad(x)` into `pad*x`.
        func_names = list(user_functions.keys()) if user_functions else []
        func_names += list(ARRAY_FUNCTION_MAPPINGS.get(format, {}).keys())
        # preserve_order: parse unevaluated + print order='none' so SymPy keeps the authored term order (float +/* are non-associative).
        _po = {"evaluate": False} if preserve_order else {}
        expression = parse_eq(expression, parameters=parameters, functions=func_names, **_po)
    if laid_axes is not None:
        expression, dims = broadcast_by_name(expression, laid_axes, calls), laid_axes

    printer = get_printer(format, parameters=parameters, order="none" if preserve_order else None)
    printer.dims_env, printer.dims_calls = dict(dims or {}), dict(calls or {})
    # User functions extend built-in mappings (don't override if already mapped)
    if user_functions:
        for name, target in user_functions.items():
            if name not in printer.known_functions:
                printer.known_functions[name] = target

    # Use broadcasting-aware printing if requested and printer supports it
    if infer_broadcasting and hasattr(printer, "_print_with_broadcasting"):
        return printer._print_with_broadcasting(expression)

    return printer.doprint(expression)


_VERBATIM_FORMATS = frozenset({"jax", "numpy", "python"})
_VERBATIM_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.FloorDiv,
    ast.USub,
    ast.UAdd,
    ast.Gt,
    ast.Lt,
    ast.GtE,
    ast.LtE,
    ast.Eq,
    ast.NotEq,
)
_VERBATIM_CONSTANTS = frozenset({"pi"})
_VERBATIM_BUILTINS = frozenset({"int", "float"})
_STATIC_CALLS = frozenset({"Min", "Max", "floor"})
"""The calls that print as Python arithmetic over a value known when the code is generated (:func:`tvbo.specify.elaboration.dims.is_static`)."""
_ATOMIC = (ast.Call, ast.Subscript, ast.Attribute, ast.Name, ast.Constant)


def _verbatim_tree(source):
    """*source* parsed as Python syntax, or ``None`` when it is more than arithmetic, comparisons and positional calls over names and numbers (a subscript, a ``^``, a keyword argument, …)."""
    if "^" in str(source):
        return None
    try:
        tree = ast.parse(str(source).strip(), mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, _VERBATIM_NODES) or (
            isinstance(node, ast.Call) and (node.keywords or not isinstance(node.func, ast.Name))
        ):
            return None
    return tree


def _is_int_literal(node):
    """Whether *node* is an integer literal, negated or not: an argument a primitive may read as a literal (an axis), which has no operation order to keep."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) is int


def _is_name_argument(node, callee, position):
    """Whether *node*, argument *position* of *callee*, is a string where *callee* takes a name fixed when the code is generated (:data:`tvbo.specify.elaboration.dims.NAME_ARGUMENTS`), which the printer reads rather than passes on."""
    from tvbo.specify.elaboration.dims import NAME_ARGUMENTS

    return isinstance(node, ast.Constant) and type(node.value) is str and NAME_ARGUMENTS.get(callee) == position


def _as_node(text):
    """*text* as a node ``ast.unparse`` writes verbatim, parenthesised unless it is already atomic."""
    atomic = isinstance(ast.parse(text, mode="eval").body, _ATOMIC)
    return ast.Name(id=text if atomic else f"({text})", ctx=ast.Load())


class _Bind(ast.NodeTransformer):
    """Replaces each free name in *bindings* with its value: a number as its literal, a negative one as the negation of its magnitude so it keeps its sign under an operator that binds tighter (``k ** 2``), a string as the local it is emitted as. A callee is never a free name."""

    def __init__(self, tree, bindings):
        self.callees = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
        self.bindings = bindings

    def visit_Name(self, node):
        if id(node) in self.callees or node.id not in self.bindings:
            return node
        value = self.bindings[node.id]
        if isinstance(value, str):
            return _as_node(value)
        if isinstance(value, (int, float)) and str(value).startswith("-"):
            return ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=-value))
        return ast.Constant(value=value)


def bind_names(source, bindings):
    """*source* with the free names in *bindings* bound, and the names left free, as ``(text, free)``.

    The operation order is kept exactly as written, which is what :func:`render_verbatim` prints. ``None`` when *source* is not plain Python arithmetic (see :func:`render_verbatim`).
    """
    tree = _verbatim_tree(source)
    if tree is None:
        return None
    tree = _Bind(tree, dict(bindings)).visit(tree)
    callees = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    free = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and id(node) not in callees and node.id.isidentifier()
    }
    return ast.unparse(tree.body), free - _VERBATIM_CONSTANTS


def render_verbatim(source, format="jax", user_functions=None, bindings=None):
    """*source*, a Python-syntax expression, printed for *format* in its authored operation order.

    SymPy canonicalises a product even when it parses unevaluated (``(t / 1000.0) / tau`` becomes ``t/(1000.0*tau)``, ``k / m`` becomes ``k*m**(-1.0)``, ``k_1 * V_0`` becomes ``V_0*k_1``), and floating-point arithmetic is not associative, so a reference implementation is matched bit for bit only by keeping every operator, grouping and literal as written. The expression is walked as Python syntax instead. Each call is spelled as :func:`render_expression` spells that function for *format*, with its arguments printed the same way, so the backend's vocabulary (``jnp.exp``, the array primitives, …) stays the printer's; ``pi`` is spelled by the printer too, Python's ``int`` and ``float`` are called as written, and every other name is printed as written unless *bindings* binds it (see :func:`bind_names`).

    Returns ``None`` when *format* is not Python-family or *source* is more than arithmetic, comparisons and positional calls over names and numbers (a subscript, a ``^``, a keyword argument, …), for the caller to fall back to :func:`render_expression`.
    """
    tree = _verbatim_tree(source) if format in _VERBATIM_FORMATS else None
    if tree is None:
        return None
    tree = _Bind(tree, dict(bindings or {})).visit(tree)
    callees = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}

    class _Spell(ast.NodeTransformer):
        def visit_Name(self, node):
            if id(node) not in callees and node.id in _VERBATIM_CONSTANTS:
                return _as_node(render_expression(node.id, format=format))
            return node

        def visit_Call(self, node):
            if node.func.id in _STATIC_CALLS:
                names = sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name) and id(n) not in callees})
                whole = parse_eq(ast.unparse(node), parameters=names, functions=[*ARRAY_FUNCTION_MAPPINGS.get(format, {})])
                if is_static(whole):
                    return _as_node(render_expression(whole, format=format, parameters=names))
            visited = [self.visit(arg) for arg in node.args]
            args = [ast.unparse(arg) for arg in visited]
            if node.func.id in _VERBATIM_BUILTINS:
                return _as_node(f"{node.func.id}({', '.join(args)})")
            slots = [
                text if _is_int_literal(arg) or _is_name_argument(arg, node.func.id, i) else f"__verbatim_{i}__"
                for i, (arg, text) in enumerate(zip(visited, args, strict=True))
            ]
            holders = [slot for slot in slots if slot.startswith("__verbatim_")]
            known = [*(user_functions or {}), *ARRAY_FUNCTION_MAPPINGS.get(format, {})]
            call = parse_eq(f"{node.func.id}({', '.join(slots)})", parameters=holders, functions=known)
            if Symbol(node.func.id) in call.free_symbols:
                raise ValueError(f"{node.func.id!r} in {str(source)!r} is not a function the {format} printer knows.")
            text = render_expression(call, format=format, user_functions=user_functions, parameters=holders)

            def argument(m):
                """The argument a placeholder stands for, parenthesised unless it is atomic or a whole call argument."""
                arg = args[int(m.group(2))]
                whole = m.group(1) in ("(", ", ") and m.group(3) in (")", ",")
                return (
                    m.group(1)
                    + (arg if whole or isinstance(ast.parse(arg, mode="eval").body, _ATOMIC) else f"({arg})")
                    + m.group(3)
                )

            return _as_node(re.sub(r"(\(|, |)__verbatim_(\d+)__(\)|,|)", argument, text))

    return ast.unparse(_Spell().visit(tree).body)


def render_equation(
    equation: Equation,
    format="jax",
    local_dict=None,
    user_functions=None,
    replace=None,
    remove=None,
    inline_funcs=None,
    preserve_order=False,
    **kwargs,
):
    """Render an equation to a target format.

    Parameters
    ----------
    equation : Equation
        The equation to render.
    format : str
        Target format: 'jax', 'numpy', 'python', 'julia', 'fortran', 'latex'.
    local_dict : dict
        Dictionary of local symbols/functions for parsing.
    user_functions : dict
        Custom function mappings for the printer.
    replace : dict
        Symbol replacements {old_name: new_name}.
    remove : list
        Symbols to replace with zero.
    inline_funcs : dict, optional
        Dictionary mapping function name -> (arg_names, body_expr) for inlining custom functions. The body_expr should be a sympy expression.
        Example: {'Sigm': (['v'], 2*e0/(1 + exp(r*(v0 - v))))}
    preserve_order : bool
        If True, keep the source term order (no SymPy canonicalization).
    **kwargs
        Additional arguments passed to parse_eq.

    Returns:
    -------
    str
        The rendered equation string.
    """
    # latex prints the raw parsed expression (before replace/remove), so it keeps its own short path; every other format shares the route below.
    if user_functions is None:
        user_functions = {}
    if local_dict is None:
        local_dict = {}
    if format == "latex":
        if preserve_order:  # keep authored term order (see render_expression)
            kwargs.setdefault("evaluate", False)
        return latex(parse_eq(equation, local_dict=local_dict, **kwargs))

    expr, uf = _prepare_expr(equation, local_dict, user_functions, replace, remove, inline_funcs, preserve_order, kwargs)
    return _printer_for(format, uf, preserve_order).doprint(expr)


def _prepare_expr(equation, local_dict, user_functions, replace, remove, inline_funcs, preserve_order, kwargs):
    """Parse ``equation`` and resolve its model-function set for printing.

    Shared by :func:`render_equation` and :func:`render_equation_cse` so both take one identical parse -> replace -> remove -> inline route (no drift). Returns ``(expr, uf)`` where ``uf`` maps model-defined function names for the printer.
    """
    if preserve_order:  # keep authored term order (see render_expression)
        kwargs.setdefault("evaluate", False)
    expr = parse_eq(equation, local_dict=local_dict, **kwargs)

    if replace:
        expr = expr.xreplace({Symbol(k): Symbol(v) for k, v in replace.items()})
    if remove:
        expr = expr.xreplace({Symbol(k): S.Zero for k in remove})
    if inline_funcs:
        expr = inline_functions(expr, inline_funcs)

    # Registered so the printer emits `f(x)`; it already knows ARRAY_FUNCTION_MAPPINGS.
    uf = dict(user_functions) if isinstance(user_functions, dict) else {}
    if isinstance(local_dict, dict) and local_dict:
        for name, obj in local_dict.items():
            if getattr(obj, "is_Function", False) and name not in uf:
                uf[str(name)] = str(name)
    return expr, uf


def _printer_for(format, uf, preserve_order):
    """Build a printer for ``format`` with model-defined functions registered."""
    printer = get_printer(format, order="none" if preserve_order else None)
    if uf:
        try:
            printer.known_functions.update(uf)
        except AttributeError:
            pass  # Some printers don't have known_functions
    return printer


def render_equation_cse(
    equation: Equation,
    format="numpy",
    local_dict=None,
    user_functions=None,
    replace=None,
    remove=None,
    inline_funcs=None,
    preserve_order=False,
    symbol_prefix="_cse",
    **kwargs,
):
    """Render ``equation`` as ``(setup, final)`` with common subexpressions hoisted.

    ``setup`` is a list of ``(name, expr_str)`` assignments (dependency order) and ``final`` is the return-expression string. Repeated subexpressions — notably repeated model-function calls such as ``muV(fe, fi, ...)`` — are computed once via :func:`sympy.cse`. Interpreted backends (numpy / TVB) would otherwise re-evaluate every occurrence; the jax path keeps the flat ``render_equation`` form and leans on XLA's JIT-time CSE. ``setup`` is empty when nothing is shared.
    """
    from sympy import cse, numbered_symbols

    if user_functions is None:
        user_functions = {}
    if local_dict is None:
        local_dict = {}
    expr, uf = _prepare_expr(equation, local_dict, user_functions, replace, remove, inline_funcs, preserve_order, kwargs)
    printer = _printer_for(format, uf, preserve_order)

    replacements, reduced = cse(expr, symbols=numbered_symbols(symbol_prefix))
    setup = [(printer.doprint(sym), printer.doprint(sub)) for sym, sub in replacements]
    final = printer.doprint(reduced[0] if reduced else expr)
    return setup, final

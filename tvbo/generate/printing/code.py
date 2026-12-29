"""SymPy expression printers that render symbolic model math to backend source code.

Each printer subclasses a SymPy code printer and layers on TVBO's array-function vocabulary (defined in `tvbo.specify.equations.expression`), the backend-abstracted array primitives of `tvbo.generate.printing.arrays` (slicing, reductions, broadcasting), and per-backend syntax fixes. `get_printer` selects a printer by target format (`numpy`, `jax`, `julia`, `mtk`, `fortran`, `python`, `lems`, `sympy`), and `render_expression` is the high-level entry point that parses a string or SymPy expression and prints it for the chosen backend.
"""

from sympy import Basic, S, Symbol
from sympy.core.function import AppliedUndef
from sympy.printing import StrPrinter

from tvbo.generate.printing.array_names import ARRAY_FUNCTION_MAPPINGS
from tvbo.generate.printing.fortran import FortranPrinter
from tvbo.generate.printing.julia import JuliaPrinter, MTKPrinter
from tvbo.generate.printing.lems import LEMSPrinter
from tvbo.generate.printing.python import Brian2Printer, JaxPrinter, NumPyPrinter, PythonCodePrinter, TVBEquationPrinter
from tvbo.specify.datamodel import Equation
from tvbo.specify.elaboration.axis_pairing import broadcast_by_name
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.equations.inlining import inline_functions
from tvbo.specify.equations.latex import latex
from tvbo.specify.equations.python_syntax import piecewise_of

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


_NOT_REDECLARED = frozenset({"norm", "where", "take_where"})
"""The names of the notation a record may not give to a function of its own, which would silently stand for tvbo's."""

_SINGLE_VALUED = frozenset({"python", "brian2", "fortran", "lems", "pyrates"})
"""The formats whose equations compute with single values and hold no array."""

_OF_ARRAYS = {
    "take_where": "selects entries of an array",
    "slice_axis": "slices an array",
    "slice_from": "slices an array",
    "norm": "is the length of an array",
}
"""The calls of the notation that only an array has a value for, each with what it does."""


def _of_single_values(expr):
    """*expr* for a backend that computes with single values: a ``where`` is the ``Piecewise`` it means, and what only an array has (:data:`_OF_ARRAYS`) is refused, in each entry where *expr* is a list."""
    if isinstance(expr, list | tuple):
        return type(expr)(map(_of_single_values, expr))
    if not isinstance(expr, Basic):
        return expr
    for call in expr.atoms(AppliedUndef):
        if says := _OF_ARRAYS.get(call.func.__name__):
            raise ValueError(f"{call} {says}, and this backend's equations have none.")
    return expr.replace(
        lambda node: getattr(node.func, "__name__", None) == "where",
        lambda node: piecewise_of(*node.args),
    )


def render_expression(
    expression,
    format="jax",
    user_functions=None,
    parameters=None,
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
    preserve_order : bool
        If True, keep the source term order (no SymPy Add/Mul canonicalization) so generated code matches reference code operation-for-operation.
    dims : dict, optional
        The axis names each symbol carries (:func:`tvbo.specify.elaboration.axis_rules.expression_dims`), so an axis argument may be a name (``sum_axis(x, node)``) and is resolved to its position here.
    laid_axes : dict, optional
        The axes each symbol the expression reads carries, on which the operands of each elementwise combination are laid on one set of axes by name (:func:`tvbo.specify.elaboration.axis_pairing.broadcast_by_name`); given, they stand for *dims*.
    calls : dict, optional
        The axes a call to each function it names leaves (:data:`tvbo.specify.elaboration.axis_calls.Calls`), read with *dims* and *laid_axes*, so a call to a function no rule of the dims module follows is neither read as an elementwise combination of its arguments nor has its arguments laid as one.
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
    if format in _SINGLE_VALUED:
        expression = _of_single_values(expression)
    printer.dims_env, printer.dims_calls = dict(dims or {}), dict(calls or {})
    # User functions extend built-in mappings (don't override if already mapped)
    if user_functions:
        for name, target in user_functions.items():
            if name in _NOT_REDECLARED:
                raise ValueError(
                    f"The record declares a function {name!r}, which every equation reads as tvbo's own {name!r}; name it otherwise."
                )
            if name not in printer.known_functions:
                printer.known_functions[name] = target

    return printer.doprint(expression)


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

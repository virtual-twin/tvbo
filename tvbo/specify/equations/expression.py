"""Parse TVBO equation strings into SymPy expressions.

[`parse_eq`](expression.qmd#tvbo.specify.equations.expression.parse_eq) is the only parser in TVBO. An `Equation` states its right-hand side either directly or as a list of conditional branches, and `parse_eq` resolves both, so callers never have to ask which form they were given. The namespace to parse against is supplied by the caller, normally as a [`SymbolContext`](symbols.qmd#tvbo.specify.equations.symbols.SymbolContext); the array functions an equation may call are in `tvbo.specify.equations.array_functions`.

Symbolic summation uses SymPy's own `Sum`, which needs explicit index variables: `Sum(x[i]*y[i], (i, 0, n-1))`. Index variables are detected from the `Sum` and `Product` limits, and the code printers handle the translation.
"""

import ast
import re
import tokenize

from sympy import Function, IndexedBase, Piecewise, Product, Sum, Symbol, SympifyError, oo, sqrt, true, zoo
from sympy.core.basic import Basic
from sympy.core.function import FunctionClass
from sympy.parsing.sympy_parser import (
    convert_xor,
    function_exponentiation,
    implicit_application,
    implicit_multiplication,
    split_symbols_custom,
    standard_transformations,
)

from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS, Mean
from tvbo.specify.equations.python_syntax import array_syntax, piecewise_of

# Implicit multiplication WITHOUT split_symbols: multi-letter identifiers (e.g. "perturbation") stay as a single Symbol instead of being expanded into the product of their letters. Digit-prefix splitting like "2x" -> "2*x" is unaffected because that lives in `implicit_multiplication`.
_no_split_symbols = split_symbols_custom(lambda _name: False)
_implicit_mul_app_no_split = (
    _no_split_symbols,
    implicit_multiplication,
    implicit_application,
    function_exponentiation,
)
from sympy.printing.printer import Printer

from tvbo.specify.datamodel import Equation
from tvbo.specify.equations.latex import from_latex, states_latex
from tvbo.specify.equations.text import namespace, parse_expr

# Terms print in the order they are written. `init_printing` would set this too, but it also makes Jupyter render integers as images.
Printer.set_global_settings(order="none")

_MATHEMATICAL_CONSTANTS = frozenset({"pi", "E", "I", "oo", "zoo", "nan", "true", "false"})
"""The bare names that mean a number rather than a model quantity."""

_BARE_NAME = re.compile(r"\b([a-zA-Z_]\w*)\s*(\(?)")


def _quantity_names(expression: str):
    """The names *expression* uses as quantities rather than as functions.

    A quantity is whatever its author named it, so an undeclared `beta` is the model's `beta` and not SymPy's Beta function — the star-imported namespace `parse_expr` falls back to would otherwise decide that for every name the caller's scope leaves out.
    Applied names keep resolving there: `exp(x)`, `Piecewise(...)` and the `ARRAY_FUNCTIONS` are functions in the notation, not quantities.
    """
    return {name for name, applied in _BARE_NAME.findall(expression) if not applied and name not in _MATHEMATICAL_CONSTANTS}


def function_bodies(model):
    """A model's function definitions as ``{name: (arg_names, body)}``.

    The table [`inline_functions`](inlining.qmd#tvbo.specify.equations.inlining.inline_functions) consumes, for the backends that have no user-function mechanism and must expand every call before printing.

    Read from the model's symbolic layer, so a body is parsed once however many backends inline it. The caller no longer supplies a namespace of its own, which is what let a body be parsed against names the model does not declare.

    The layer's scope registers every function name as a function, so a call to one inside another's body parses as an application rather than a product — Zerlaut's `sigmaV` calls `muV`. Functions with no arguments or no equation are skipped: there is nothing to substitute into, and a call to one is left for the printer to emit verbatim.
    """
    return {
        name: ([str(argument) for argument in equation.lhs.args], equation.rhs)
        for name, equation in model.symbolic_system.form()["functions"].items()
    }


def states_an_expression(equation) -> bool:
    """Whether `equation` states anything to parse — a right-hand side, or branches.

    An `Equation` carries its expression in either slot, so a caller that guards with `if eq.rhs:` silently skips every equation written purely as conditional branches.
    Guard with this instead and hand the whole `Equation` to [`parse_eq`](#parse_eq), which resolves both spellings.
    """
    if isinstance(equation, str):
        return bool(equation)
    if equation is None:
        return False
    return bool(equation.rhs or equation.conditionals)


_STATES_ITS_BRANCHES = re.compile(r"\bPiecewise\b|\\begin\b")
"""A right-hand side that restates the equation's conditionals as a whole, ``Piecewise`` or a LaTeX ``cases``; any other choice, ``where`` among them, is a default like every other text."""


def _has_unfolded_conditionals(equation: Equation) -> bool:
    """Whether `equation`'s branches still need folding into its right-hand side.

    `rhs` means two different things depending on how a model was authored. Written out as branches, `rhs` is the Piecewise's *default* — the value when no condition holds — and the branches fold in around it. But 42 curated equations instead state the whole `Piecewise(...)` in `rhs` directly while still populating `conditionals`; folding those again would nest the expression inside its own default branch.

    Sniffing the string is how TVBO tells the two spellings apart.
    """
    conditionals = getattr(equation, "conditionals", None)
    if not conditionals:
        return False
    return not _STATES_ITS_BRANCHES.search(str(equation.rhs or ""))


def _piecewise_from_conditionals(equation: Equation, local_dict):
    """Assemble an equation's conditional branches into one `Piecewise`.

    Parsed unevaluated so the authored term order reaches the printers intact. The final branch is the equation's own `rhs` — the value when no condition holds — or zero when it has none; it is unreachable whenever the last conditional is itself unconditional, and SymPy drops it then.
    """

    def read(text):
        return parse_eq(text, local_dict=local_dict, latex=equation.latex, evaluate=False)

    branches = [(read(conditional.expression), read(conditional.condition)) for conditional in equation.conditionals]
    default = read(equation.rhs) if equation.rhs else 0
    return Piecewise(*branches, (default, true))


def called_names(expression: str) -> set[str]:
    """The names *expression* calls as functions, ``kernel`` in ``kernel(x) + 1`` but not the method ``mean`` in ``x.mean(axis=0)``, read as Python syntax; text that is not Python syntax (implicit multiplication, ``2x``) is read as the names :func:`_quantity_names` leaves out."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return {name for name, applied in _BARE_NAME.findall(expression) if applied}
    return {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def _divided_as_floats(expression):
    """*expression* with ``oo`` for each ``zoo`` inside a ``Piecewise``: SymPy divides by a choice branch by branch, and a branch of zero gives infinity in floating point, whose sign is that of the factors outside the choice."""
    return expression.replace(
        lambda part: isinstance(part, Piecewise) and part.has(zoo), lambda part: part.xreplace({zoo: oo})
    )


def _index_names(expression: str) -> set[str]:
    """The names the sums, products and means of *expression* run over, ``I`` in ``Sum(x[I], (I, 0, 2))``, each an index there and not the number it may name elsewhere; none for text that is not Python syntax."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return set()
    reductions = (
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) in ("Sum", "Product", "Mean")
    )
    limits = (limit.elts[0] for node in reductions for limit in node.args[1:] if isinstance(limit, ast.Tuple) and limit.elts)
    return {index.id for index in limits if isinstance(index, ast.Name)}


def parse_eq(
    equation: Equation,
    parameters=None,
    **kwargs,
):
    """Parse the right-hand side of an equation or a raw expression string.

    Extends parsing with the ability to pass parameters, functions, symbols, and arbitrary SymPy objects commonly used in nonlinear systems dynamics.

    A user-defined parameter always overrides a SymPy built-in of the same name, so a model free to call something `gamma` or `beta` gets its own symbol rather than the special function. A Python keyword is no name, so an expression reading one as a name, `lambda` included, is refused by that name (:func:`_refuse_keyword_names`). A name the expression only calls and nobody declares is a function of that name, never a factor of a product. A name given both as a parameter and as a function is the function where the expression calls it (:func:`called_names`) and the parameter where it only reads it, so a function's argument named like another function of its scope is the value it is passed. Indexed variables are detected in the source text and bound as `IndexedBase`, which likewise overrides any `Symbol` of that name — `x[i]` cannot be parsed against a plain `Symbol`. Every other name the expression reads is a plain `Symbol`, except that `pi`, `E`, `I`, `oo` and `nan` are the numbers they name (:data:`_MATHEMATICAL_CONSTANTS`) unless the caller declares a quantity of that name or a `Sum`, `Product` or `Mean` runs over it (:func:`_index_names`).

    Parameters
    ----------
    equation : Equation | str
        An Equation from tvbo's datamodel or a raw expression string. An `Equation` with `latex=True`, and any text that holds a LaTeX command, is read as LaTeX against the names given here ([`from_latex`](latex.qmd#tvbo.specify.equations.latex.from_latex)).
    parameters : Iterable[str] | Mapping[str, object] | None
        Names or a mapping of parameter names to SymPy objects or numbers. If an iterable of strings is provided, they are created as SymPy Symbols and injected into the parsing context. If a mapping is provided, the values are injected as-is (Symbols, Functions, Expressions, numbers, etc.).

    Keyword-only enhancements (optional)
    ------------------------------------
    local_dict : dict
        Additional local names to inject into the parser (merged on top of defaults).
    functions : Iterable[str] | Mapping[str, object]
        Names or mapping for functions. String names are created as undefined SymPy functions, e.g., Function('f'). Mapping values are used as-is.
    symbols : Iterable[str] | Mapping[str, Symbol]
        Extra symbol names or mapping for state variables, etc. String names are created as SymPy Symbols. Mapping values are used as-is.
    objects : Mapping[str, object]
        Arbitrary additional objects (e.g., Heaviside, MatrixSymbol, IndexedBase, Derivative alias, etc.) to inject into the local namespace.
    extra_transformations : Iterable[callable]
        Extra SymPy parser transformations to augment the defaults.
    transformations : Iterable[callable]
        Full control over the transformation pipeline (overrides defaults if provided).
    latex : bool
        Whether a raw string is LaTeX although it holds no LaTeX command, as an `Equation` states by its own `latex`.

    Returns:
    -------
    sympy.Expr
        Parsed SymPy expression.

    Raises:
    ------
    ValueError
        The text is no expression (`SympifyError`), or holds more than mathematics.
    """
    # Start with user-provided locals (sympy's parse_expr handles pi, E, etc. by default)
    local_dict = dict(kwargs.pop("local_dict", {}))

    local_dict.setdefault("Sum", Sum)
    local_dict.setdefault("Product", Product)
    local_dict.setdefault("IndexedBase", IndexedBase)
    local_dict.setdefault("Mean", Mean)  # Custom Mean function for indexed averaging
    local_dict.setdefault("sqrt", sqrt)
    local_dict.setdefault("ifelse", piecewise_of)

    # Merge array functions (user-provided local_dict takes precedence)
    for name, fn in ARRAY_FUNCTIONS.items():
        if name not in local_dict:
            local_dict[name] = fn

    def _update_from_names_or_map(container, factory) -> dict:
        """Bind each name of *container* in the parser's namespace, returning what it bound by name."""
        if not container:
            return {}
        # Mapping case - user values override everything; an array bound with `used:` is the module constant it spells
        if isinstance(container, dict):
            from tvbo.specify.sources.matrix_io import StagedArray

            bound = {k: Symbol(v.name) if isinstance(v, StagedArray) else v for k, v in container.items()}
            local_dict.update(bound)
            return bound
        # Iterable of names/objects
        bound = {}
        try:
            for item in container:
                if isinstance(item, str):
                    bound[item] = factory(item)  # Override any existing (including SymPy functions)
                else:
                    # Allow passing actual SymPy objects; try to infer name
                    name = getattr(item, "name", None)
                    if name:
                        bound[name] = item
        except TypeError:
            # Not iterable -> ignore
            pass
        local_dict.update(bound)
        return bound

    # Parameters: create Symbols for bare string names; accept mapping of name->object/value
    given = _update_from_names_or_map(parameters, Symbol)

    # Functions: create undefined SymPy Functions for bare string names; accept mapping
    named = _update_from_names_or_map(kwargs.pop("functions", None), lambda n: Function(n))
    displaced = {n: given[n] for n in given.keys() & named.keys()}

    # Symbols/variables: explicit symbols beyond parameters
    _update_from_names_or_map(kwargs.pop("symbols", None), Symbol)

    # Arbitrary additional objects (e.g., Derivative, Heaviside, MatrixSymbol)
    objs = kwargs.pop("objects", None) or kwargs.pop("extras", None)
    if isinstance(objs, dict):
        local_dict.update(objs)

    # Determine expression string to parse
    if isinstance(equation, Basic):
        return equation  # already parsed; accepted so callers need not test for it
    if isinstance(equation, str):
        expression = equation
    elif _has_unfolded_conditionals(equation):
        return _piecewise_from_conditionals(equation, local_dict)
    else:
        expression = equation.rhs

    if expression is None:
        raise ValueError(
            f"{equation!r} states no right-hand side and no conditionals, so there is "
            "nothing to parse. Callers that tolerate an element stating nothing should "
            "ask `states_an_expression` first rather than parse and test the result."
        )

    # If it's already an Expr, return it directly
    if not isinstance(expression, str):
        return expression
    stated = expression

    applied = {n for n, v in local_dict.items() if isinstance(v, FunctionClass)}
    if kwargs.pop("latex", False) or getattr(equation, "latex", False) or states_latex(expression):
        expression = from_latex(expression, local_dict.keys() - applied, applied)

    if "\n" in expression.strip():
        expression = f"({expression})"  # a line goes on in the next inside a bracket

    expression = array_syntax(expression, defined={n for n in applied if local_dict[n] is not ARRAY_FUNCTIONS.get(n)})
    calls = called_names(expression)
    local_dict.update({n: v for n, v in displaced.items() if local_dict[n] is named[n] and n not in calls})

    for name in _quantity_names(expression) | _index_names(expression):
        only_read = name in ARRAY_FUNCTIONS and name not in calls and isinstance(local_dict[name], type)
        if only_read or name not in local_dict:
            local_dict[name] = Symbol(name)
    for name in calls - local_dict.keys() - namespace().keys():
        local_dict[name] = Function(name)

    indexed_pattern = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\[")
    for match in indexed_pattern.finditer(expression):
        var_name = match.group(1)
        # Override even if already defined - indexed access requires IndexedBase
        local_dict[var_name] = IndexedBase(var_name)

    # Build transformations pipeline
    extra_transformations = tuple(kwargs.pop("extra_transformations", ()))
    transformations = kwargs.pop(
        "transformations",
        standard_transformations + _implicit_mul_app_no_split + (convert_xor,) + extra_transformations,
    )

    # Remaining kwargs forwarded to parse_expr (e.g., evaluate=False, global_dict=...)
    try:
        parsed = parse_expr(expression, local_dict=local_dict, transformations=transformations, **kwargs)
    except (tokenize.TokenError, SyntaxError, IndexError) as error:
        raise SympifyError(stated, error) from error
    return _divided_as_floats(parsed) if isinstance(parsed, Basic) else parsed

"""What the equations of a model read, and the bodies of its functions written into the equations that call them."""

import re
from functools import lru_cache

from sympy import Symbol


def referenced(names, *expressions):
    """The subset of *names* that any of *expressions* refers to, order preserved.

    Used to unpack only what a generated function body reads. A coupling's ``post()`` and ``pre()`` share one parameter list but each uses part of it, so unpacking the whole list leaves the rest dead — ``post()`` returning ``G * gx`` was still binding ``cmax``, ``cmin``, ``midpoint`` and ``r``.

    Matching is on word boundaries, so ``r`` is not found inside ``r_max``.

    Args:
        names: Candidate names, in the order they should be emitted.
        *expressions: Expression sources to search; ``None`` entries are skipped.
    """
    text = "\n".join(str(e) for e in expressions if e is not None)
    return [n for n in names if re.search(rf"\b{re.escape(str(n))}\b", text)]


def model_reads(model, within=None):
    """Every symbol a generated dfun body will read, by name.

    Taken from the free symbols of the model's symbolic form, which is what makes it an answer rather than a guess: whether an expression refers to a quantity is a property of the expression, and only the expression can be asked. Searching printed source for the name instead finds it in a substring, in a comment, in a function's name — the compare-by-spelling mistake the symbolic layer exists to remove.

    All four groups come in one pass, which the caller needs: a parameter can reach the derivatives through a derived parameter (``C1 = C``), a derived variable, or a function body — ``Sigm`` reads ``e0``, ``r`` and ``v0`` and nothing else does — and a conditional equation holds its branches in ``conditionals`` with an empty ``rhs``, so a scan of the stored right-hand sides sees nothing at all.

    *within* narrows the scan to the named quantities' own equations and the model functions they call — what a backend asks when it emits one collection on its own, as the derived-parameter unpack does.
    """
    equations = model.get_equations() or {}
    if within is not None:
        scanned = {*within, *(function.name for function in called_functions(model, within))}
        equations = {name: equation for name, equation in equations.items() if name in scanned}
    return {str(symbol) for equation in equations.values() for symbol in equation.rhs.free_symbols}


def called_functions(model, within):
    """The model functions the named quantities call, directly or through another function, in declared order.

    A backend that computes one collection in a scope of its own, as TVB and JAX compute the derived parameters, defines these functions there ahead of the collection. A function the symbolic form holds no equation for, one without arguments or with code of its own, is called but followed no further.
    """
    from sympy.core.function import AppliedUndef

    equations = model.get_equations() or {}
    functions = model.functions or {}
    pending, called = [name for name in within if name in equations], set()
    while pending:
        for call in equations[pending.pop()].rhs.atoms(AppliedUndef):
            name = call.func.__name__
            if name in functions and name not in called:
                called.add(name)
                if name in equations:
                    pending.append(name)
    return [function for name, function in functions.items() if name in called]


def referenced_parameters(model, names=None, within=None):
    """Which of *names* the model's equations read, in the order given.

    Emitting an unpack for the rest leaves dead bindings; emitting one for too few leaves the body naming something nothing binds. `TentMap` reads `mu` twice from inside a conditional branch, so it is exactly the case a scan of the stored ``rhs`` gets wrong.

    *names* defaults to the model's own parameters. A caller that has already put them in the order it emits — the tvboptim dfun sorts trained parameters ahead of the rest — passes that order in and gets the same order back, minus what nothing reads.

    *within* scopes the question to one collection: a backend emitting only the derived-parameter block unpacks what those expressions read and nothing more — ``ReducedSetHindmarshRose`` derives twelve of them from ``a``, ``b``, ``sigma`` and friends, so dropping the unpack breaks the model and widening it leaves dead bindings.
    """
    reading = model_reads(model, within)
    return [name for name in (model.parameters if names is None else names) if str(name) in reading]


def inline_functions(expr, func_defs):
    """Replace every call to a model-defined function with that function's body.

    The one inliner in TVBO. Backends with no user-function mechanism (LEMS, PyRates) must expand every call before printing, and the generic printers expand on request; all of them arrive here. Build *func_defs* with [`function_bodies`](expression.qmd#tvbo.specify.equations.expression.function_bodies), which reads each body from the model's symbolic layer, parsed once against the model's own scope.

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

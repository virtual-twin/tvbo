"""The order equations are computed in, and the values read into them."""

import logging
from collections import deque

import sympy as sp
from sympy.core.symbol import symbols

from tvbo.specify.equations.text import sympify

logger = logging.getLogger(__name__)


def dependency_tree(equations, through_functions: bool = False):
    """Build a directed dependency graph from a list of equations.

    Each equation gives an edge from every symbol its right-hand side reads to its left-hand side. The sources of an equation are taken in the order of their names, so the graph and any drawing laid out from it come out the same in every run.

    Args:
        equations: An iterable of SymPy equations exposing `lhs` and `rhs`.
        through_functions: Make each function the equations define one node between what its calls are given and the equations that call it: the symbols in a call's arguments point to the function, the function points to the calling equation, and the function's own equation gives it the symbols of its body without its formal arguments. Unset, a call counts as the symbols of its arguments, read by the calling equation.

    Returns:
        A `networkx.DiGraph` whose edges point from dependencies to dependents.
    """
    import networkx as nx
    from sympy.core.function import AppliedUndef

    right_sides = {eq.lhs: eq.rhs for eq in equations}
    defined = {lhs.func: lhs for lhs in right_sides if through_functions and isinstance(lhs, AppliedUndef)}
    G = nx.DiGraph()
    nodes = {}

    def read(expression, target, bound=frozenset()):
        """Add an edge to `target` from everything `expression` reads outside the calls of defined functions and from each function it calls, and let each such call fill its function."""
        calls = [call for call in expression.atoms(AppliedUndef) if call.func in defined]
        outermost = [call for call in calls if not any(other != call and other.has(call) for other in calls)]
        marks = {call: sp.Dummy() for call in outermost}
        sources = (expression.xreplace(marks).free_symbols - set(marks.values()) - bound) | {
            defined[call.func] for call in outermost
        }
        for source in sorted(sources, key=str):
            if source != target:
                G.add_edge(nodes.setdefault(str(source), source), nodes.setdefault(str(target), target))
        for call in sorted(outermost, key=str):
            for argument in call.args:
                read(argument, defined[call.func])

    for target, right_side in right_sides.items():
        read(right_side, target, frozenset(target.args) if target in defined.values() else frozenset())
    return G


def build_dependency_graph(eq_dict):
    # DEPRECATED #TODO: remove
    """Builds a directed graph of dependencies from the eq_dict using SymPy."""
    graph = {}
    symbol_dict = {var: symbols(var) for var in eq_dict.keys()}  # Create a dictionary of SymPy symbols

    for var, expr in eq_dict.items():
        graph[var] = set()
        parsed_expr = sympify(expr, locals=symbol_dict, evaluate=False)
        for atom in parsed_expr.atoms():
            if atom in symbol_dict.values() and atom != symbol_dict[var]:
                graph[var].add(str(atom))

    return graph


def topological_sort(graph):
    """Performs topological sorting on the dependency graph."""
    in_degree = {u: 0 for u in graph}
    for u in graph:
        for v in graph[u]:
            in_degree[v] += 1

    queue = deque([u for u in graph if in_degree[u] == 0])
    sorted_order = []

    while queue:
        u = queue.popleft()
        sorted_order.append(u)
        for v in graph[u]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)

    if len(sorted_order) != len(graph):
        raise ValueError("Circular dependency detected or unresolved dependencies remain")

    return sorted_order


def sort_equations_by_dependencies(equations):
    """Return equations ordered so each is defined before it is used.

    Builds a dependency graph over the equation names, topologically sorts it and returns a new dictionary in dependency-respecting order.

    Args:
        equations: Mapping of variable names to their expression strings.

    Returns:
        A new dictionary with the same items ordered by dependency.
    """
    graph = build_dependency_graph(equations)
    sorted_vars = topological_sort(graph)
    sorted_vars.reverse()
    return {var: equations[var] for var in sorted_vars}


def substitute_function_in_state_equations(sv_eqs, funcs):
    """Inline auxiliary function definitions into state-variable equations.

    For each state-variable equation, replaces any function symbol that appears in it with the function's defining expression.

    Args:
        sv_eqs: Mapping of state-variable names to SymPy expressions; mutated in place.
        funcs: Mapping of function names to their defining SymPy expressions.

    Returns:
        The updated `sv_eqs` mapping with functions inlined.
    """
    for sv, sv_eq in sv_eqs.items():
        subs = dict()
        for f, f_eq in funcs.items():
            f = sp.symbols(f)
            if f in sv_eq.free_symbols:
                subs[f] = f_eq

        sv_eqs[sv] = sv_eq.subs(subs)

    return sv_eqs


def time_dependent_equations(model) -> list[str]:
    """Names whose equation reads the time symbol ``t``, sorted.

    A backend whose derivative signature carries no time — TVB's ``Model.dfun`` — cannot express these, and emitting the term anyway yields an unbound name. The equations are the ground truth rather than the ``autonomous`` slot, which is author-declared and can disagree with them.

    A model that declares a symbol of its own named ``t`` — a time constant, a threshold — reads no time at all: there the name means that symbol, and flagging it would block a valid autonomous export.
    """
    t = sp.Symbol("t")
    # Only integrated and derived quantities: a `functions:` entry taking an argument named `t` binds it as a parameter, so its rhs naming `t` is not time dependence.
    scoped = set(model.state_variables) | set(model.derived_variables) | set(model.derived_parameters)
    # `t` is integrator time only when the model declares no symbol of its own by that name.
    if "t" in scoped | set(model.parameters):
        return []
    return sorted(name for name, eq in (model.get_equations() or {}).items() if name in scoped and t in eq.rhs.free_symbols)

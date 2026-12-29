"""The dependency graph of a set of equations is the same in every process."""

import sympy as sp

from tvbo.specify.equations.dependencies import dependency_tree


def test_the_symbols_of_an_equation_enter_the_graph_by_name():
    """A set's order follows the hash seed of the process, and a layout computed from the graph follows that order."""
    names = [f"k_{i}" for i in range(9)]
    target = sp.Symbol("rate")
    graph = dependency_tree([sp.Eq(target, sp.Add(*sp.symbols(names[::-1])), evaluate=False)])
    assert [str(source) for source in graph.predecessors(target)] == names


def _edges(graph):
    return {(str(source), str(target)) for source, target in graph.edges}


def _with_a_function():
    g, k, v, x, y = sp.symbols("g k v x y")
    S = sp.Function("S")
    return [sp.Eq(S(v), g * v, evaluate=False), sp.Eq(x, k * S(y), evaluate=False), sp.Eq(y, S(x) + x, evaluate=False)]


def test_a_defined_function_stands_once_between_what_its_calls_are_given_and_its_callers():
    """The formal argument is bound, so it is no node; what a call is given reaches the caller only through the function."""
    graph = dependency_tree(_with_a_function(), through_functions=True)
    assert _edges(graph) == {("g", "S(v)"), ("x", "S(v)"), ("y", "S(v)"), ("S(v)", "x"), ("k", "x"), ("S(v)", "y"), ("x", "y")}


def test_a_call_counts_as_its_arguments_unless_functions_are_asked_for():
    assert _edges(dependency_tree(_with_a_function())) == {("g", "S(v)"), ("v", "S(v)"), ("k", "x"), ("y", "x"), ("x", "y")}


def test_a_call_inside_a_call_fills_the_outer_function():
    a, v, x, y = sp.symbols("a v x y")
    S, T = sp.Function("S"), sp.Function("T")
    equations = [sp.Eq(S(v), v, evaluate=False), sp.Eq(T(v), a * v, evaluate=False), sp.Eq(x, S(T(y)), evaluate=False)]
    assert _edges(dependency_tree(equations, through_functions=True)) == {
        ("a", "T(v)"),
        ("y", "T(v)"),
        ("T(v)", "S(v)"),
        ("S(v)", "x"),
    }

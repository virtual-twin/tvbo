"""The dependency graph of a set of equations is the same in every process."""

import sympy as sp

from tvbo.classes.equation import dependency_tree


def test_the_symbols_of_an_equation_enter_the_graph_by_name():
    """A set's order follows the hash seed of the process, and a layout computed from the graph follows that order."""
    names = [f"k_{i}" for i in range(9)]
    target = sp.Symbol("rate")
    graph = dependency_tree([sp.Eq(target, sp.Add(*sp.symbols(names[::-1])), evaluate=False)])
    assert [str(source) for source in graph.predecessors(target)] == names

"""The equation graph of a model: derivatives merged with their states, the variables in boxes, every other symbol beside what it enters."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from tvbo import Coupling, Dynamics
from tvbo.report.plot.equation_graph import WEIGHT, arrange, equation_graph


@pytest.fixture(scope="module")
def lorenz():
    """The Lorenz system with an input to its first equation."""
    return Dynamics.from_string(
        """
name: Lorenz
parameters: {sigma: {value: 10.0}, rho: {value: 28.0}, beta: {value: 2.7}}
coupling_inputs: {c_glob: {}}
state_variables:
  X: {equation: {rhs: "sigma*(Y - X) + c_glob"}}
  Y: {equation: {rhs: "X*(rho - Z) - Y"}}
  Z: {equation: {rhs: "X*Y - beta*Z"}}
"""
    )


LORENZ = {
    ("sigma", "X"),
    ("Y", "X"),
    ("c_glob", "X"),
    ("X", "Y"),
    ("rho", "Y"),
    ("Z", "Y"),
    ("X", "Z"),
    ("Y", "Z"),
    ("beta", "Z"),
}


def test_the_graph_holds_what_enters_each_equation(lorenz):
    """A derivative is its state, and a state's dependence on itself is left out."""
    assert set(equation_graph(lorenz).edges) == LORENZ


def test_a_single_node_has_no_coupling(lorenz):
    assert set(equation_graph(lorenz, alone=True).edges) == LORENZ - {("c_glob", "X")}


def test_a_coupling_function_opens_the_input_it_fills(lorenz):
    """The input depends on the function's parameters, on the local states it reads and on the connection weight."""
    coupling = Coupling(name="c_glob", local_states=["X"], parameters={"a": {"value": 0.6}})
    assert set(equation_graph(lorenz, {"c_glob": coupling}).edges) == LORENZ | {
        ("a", "c_glob"),
        ("X", "c_glob"),
        (WEIGHT, "c_glob"),
    }


def test_the_arrangement_is_reproducible_and_gives_each_node_its_own_place():
    graph = equation_graph(Dynamics.from_db("JansenRit"))
    variables = graph.subgraph([node for node in graph if graph.in_degree(node)])
    places = arrange(variables)
    assert places == arrange(variables)
    assert len(set(places.values())) == len(variables)


def test_every_symbol_is_drawn_once_and_the_names_do_not_overlap(lorenz):
    figure, ax = plt.subplots(figsize=(4, 3))
    lorenz.plot_dependency_tree(ax=ax, style="graph")
    names = [text for text in ax.texts if text.get_text()]
    assert sorted(text.get_text() for text in names) == sorted(
        ["$X$", "$Y$", "$Z$", r"$\sigma$", r"$\rho$", r"$\beta$", "$c_{glob}$"]
    )
    boxes = [text.get_window_extent() for text in names]
    plt.close(figure)
    assert not any(boxes[i].overlaps(boxes[j]) for i in range(len(boxes)) for j in range(i))


def test_without_axes_a_figure_is_returned(lorenz):
    figure = lorenz.plot_dependency_tree(style="graph")
    assert len(figure.axes) == 1
    assert not plt.fignum_exists(figure.number)


def test_axes_too_small_for_a_name_are_refused(lorenz):
    figure, ax = plt.subplots(figsize=(0.4, 0.3))
    with pytest.raises(ValueError, match="make them larger"):
        lorenz.plot_dependency_tree(ax=ax, style="graph")
    plt.close(figure)


def test_a_symbol_linked_to_no_boxed_variable_is_drawn_beside_what_it_enters():
    """With one state boxed, most symbols reach it only through others, which are placed first."""
    figure, ax = plt.subplots(figsize=(12, 9))
    model = Dynamics.from_db("JansenRit")
    model.plot_dependency_tree(ax=ax, style="graph", places={"y0": (0.5, 0.5)})
    drawn = [text for text in ax.texts if text.get_text()]
    plt.close(figure)
    assert len(drawn) == len(equation_graph(model))


def test_an_unknown_style_is_refused(lorenz):
    with pytest.raises(ValueError, match="'tree' or 'graph'"):
        lorenz.plot_dependency_tree(style="web")

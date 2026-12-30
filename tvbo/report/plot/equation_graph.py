# Copyright © 2026 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""The equation graph of a model: its state and derived variables in boxes with an arrow for every dependency, and everything that only enters an equation, the parameters and the inputs, as small symbols beside the variables they enter.

Each derivative is merged with its state, so the feedback between the states is visible, which a tree of symbols above derivatives does not show. A function of the model is drawn once, between what its calls are given and the variables whose equations call it. A variable's dependence on itself is left out.

Example:
    ```python
    from tvbo import Dynamics

    Dynamics.from_db("JansenRit").plot_dependency_tree(style="graph")
    ```
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import sympy
from matplotlib import rcParams
from matplotlib.transforms import Bbox

from tvbo.report.plot import palette
from tvbo.specify.equations.dependencies import dependency_tree
from tvbo.specify.equations.latex import latex

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from tvbo.specify.datamodel import Dynamics

#: The weight of a connection, as the coupling equation of a network prints it.
WEIGHT = "w_i,j"
#: The printed names of the coupling within a region and between regions.
PRINTED = {"local_coupling": "c_loc", "c_pop0": "c_glob"}


def equation_graph(dynamics: Dynamics, coupling: Mapping | None = None, alone: bool = False) -> nx.DiGraph:
    """What enters each equation of a model, by name.

    Args:
        dynamics: The model.
        coupling: The coupling functions of a network by the input they fill. Each such input then has its own dependencies: the function's parameters, the local states it reads and the connection weight.
        alone: Set the coupling inputs to zero, as they are for a single node, so that a term they multiply drops out.

    Returns:
        A graph with an edge from every parameter, variable and input to the variable whose equation holds it. A function of the model is one node: what its calls are given points to it, and it points to every variable whose equation calls it.
    """
    equations = dynamics.get_equations(format="dict")
    absent = {sympy.Symbol(name): 0 for name in dynamics.coupling_inputs} if alone else {}
    kinds = ("derived-parameters", "functions", "derived-variables", "state-equations")
    present = [
        sympy.Eq(equation.lhs, equation.rhs.subs(absent), evaluate=False)
        for kind in kinds
        for equation in equations.get(kind, [])
    ]
    tree = dependency_tree(present, through_functions=True)
    graph = nx.relabel_nodes(tree, {node: str(node.args[0] if isinstance(node, sympy.Derivative) else node) for node in tree})
    for slot, function in (coupling or {}).items():
        graph.add_edges_from((name, slot) for name in (*function.parameters, *function.local_states, WEIGHT))
    graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    return graph


def _over(source, target, places: Mapping) -> bool:
    """Whether a straight line between two nodes runs over a third."""
    start, stop = np.array(places[source]), np.array(places[target])
    way = stop - start
    for node, place in places.items():
        along = np.dot(np.array(place) - start, way) / np.dot(way, way)
        if node not in (source, target) and 0 < along < 1 and np.hypot(*(start + along * way - place)) < 1e-6:
            return True
    return False


def arrange(graph: nx.DiGraph) -> dict[str, tuple[float, float]]:
    """A place in the unit square for every node of a graph, on centred rows, such that linked nodes are close and few arrows run over a third node.

    The nodes start in the order of the graph and swap places while that shortens the arrows, so one graph always gets one arrangement.
    """
    nodes = list(graph)
    rows = min(len(nodes), max(2, math.ceil(math.sqrt(len(nodes) / 3)))) if len(nodes) > 2 else 1
    columns = math.ceil(len(nodes) / rows)
    slots = []
    for row in range(rows):
        count = min(columns, len(nodes) - row * columns)
        slots += [((k + 0.5 + (columns - count) / 2) / columns, 1 - (row + 0.5) / rows) for k in range(count)]

    spots = dict(enumerate(slots))
    lengths = {(a, b): math.dist(spots[a], spots[b]) + _over(a, b, spots) for a in spots for b in spots if a != b}

    def cost(order):
        slot = {node: k for k, node in enumerate(order)}
        return sum(lengths[slot[a], slot[b]] for a, b in graph.edges)

    best, improved = cost(nodes), True
    while improved:
        improved = False
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                nodes[i], nodes[j] = nodes[j], nodes[i]
                if (tried := cost(nodes)) < best - 1e-9:
                    best, improved = tried, True
                else:
                    nodes[i], nodes[j] = nodes[j], nodes[i]
    return dict(zip(nodes, slots, strict=True))


def bend(source: str, target: str, edges: Iterable, places: Mapping[str, tuple[float, float]]) -> float:
    """How far the arrow of an edge bows, as matplotlib's `arc3` counts it: most where a straight one would run over a third node, less beside its own return, else not at all."""
    return 0.35 if _over(source, target, places) else 0.25 if (target, source) in edges else 0.0


def draw_variables(
    ax: Axes,
    edges: Iterable,
    places: Mapping[str, tuple[float, float]],
    colors: Mapping[str, str],
    names: Mapping[str, str],
    filled: str | None = None,
) -> dict:
    """Every node of `places` as its name in a box, and an arrow per edge from box to box.

    Args:
        ax: The axes, whose data coordinates `places` are in.
        edges: The `(source, target)` pairs.
        places: The place of every node.
        colors: The colour of every node.
        names: The LaTeX name of every node.
        filled: A node to draw on a ground of its colour.

    Returns:
        The drawn names by node.
    """
    renderer, page, edges, drawn = ax.figure.canvas.get_renderer(), palette.background(), set(edges), {}
    for node, (x, y) in places.items():
        chosen, color = node == filled, colors[node]
        box = {"boxstyle": "round,pad=0.25", "facecolor": color if chosen else page, "edgecolor": color, "linewidth": 0.6}
        drawn[node] = ax.text(
            x,
            y,
            f"${names[node]}$",
            ha="center",
            va="center",
            fontsize=rcParams["axes.titlesize"],
            zorder=3,
            color=page if chosen else color,
            bbox=box,
        )
        drawn[node].update_bbox_position_size(renderer)
    for source, target in sorted(edges):
        arrow = {
            "arrowstyle": "-|>",
            "mutation_scale": 5,
            "linewidth": 0.6,
            "color": palette.base(),
            "shrinkA": 1,
            "shrinkB": 1,
        }
        arrow |= {"patchA": drawn[source].get_bbox_patch(), "patchB": drawn[target].get_bbox_patch()}
        ax.annotate(
            "",
            xy=places[target],
            xytext=places[source],
            zorder=4,
            arrowprops=arrow | {"connectionstyle": f"arc3,rad={bend(source, target, edges, places)}"},
        )
    return drawn


def _first_free(spots: np.ndarray, half: np.ndarray, taken: np.ndarray, block: int = 256) -> np.ndarray | None:
    """The first of `spots` around which a box of half size `half` overlaps none of the boxes `taken` (left, bottom, right, top), or `None`. The spots are tried in blocks, since a free one is usually near the front."""
    for start in range(0, len(spots), block):
        tried = spots[start : start + block]
        apart = (tried + half)[:, None] <= taken[:, :2]
        apart |= (tried - half)[:, None] >= taken[:, 2:]
        free = apart.any(axis=2).all(axis=1)
        if free.any():
            return tried[free.argmax()]
    return None


def draw_context(
    ax: Axes,
    graph: nx.DiGraph,
    focus: nx.DiGraph,
    drawn: Mapping,
    colors: Mapping[str, str],
    names: Mapping[str, str],
    band: tuple[float, float] = (0.0, 1.0),
) -> None:
    """The rest of an equation graph around the variables already drawn: every other node its name in small type with hairlines to what it enters.

    A name takes the free place nearest to its neighbours already placed, those linked to a placed node first, clear of the boxes, of the arrows and of the other names.

    Args:
        ax: The axes.
        graph: The whole graph.
        focus: The part of it that is drawn.
        drawn: The drawn names of that part, from `draw_variables`.
        colors: The colour of every node of `graph`.
        names: The LaTeX name of every node of `graph`.
        band: The bottom and top, in data coordinates, between which the names stay.

    Raises:
        ValueError: If the axes are too small to hold a name.
    """
    renderer, to_data = ax.figure.canvas.get_renderer(), ax.transData.inverted()
    point = ax.figure.dpi / 72
    taken = [node.get_bbox_patch().get_window_extent(renderer).padded(1.2 * point) for node in drawn.values()]
    ends = {node: ax.transData.transform(text.get_position()) for node, text in drawn.items()}
    along, places = np.linspace(0, 1, 60)[:, None], {node: text.get_position() for node, text in drawn.items()}
    for source, target in focus.edges:
        start, stop = ends[source], ends[target]
        way = stop - start
        middle = (start + stop) / 2 + bend(source, target, focus.edges, places) * np.array([way[1], -way[0]])
        curve = (1 - along) ** 2 * start + 2 * along * (1 - along) * middle + along**2 * stop
        taken += [Bbox.from_bounds(*(spot - 1.3 * point), 2.6 * point, 2.6 * point) for spot in curve]
    (left, low), (right, high) = ax.transData.transform([(ax.get_xlim()[0], band[0]), (ax.get_xlim()[1], band[1])])
    grid = np.array([(x, y) for x in np.arange(left, right, 1.5 * point) for y in np.arange(low, high, 1.5 * point)])
    waiting = set(graph) - set(focus)
    while waiting:
        linked = [node for node in waiting if any(other in ends for other in nx.all_neighbors(graph, node))]
        node = min(linked or waiting, key=lambda node: (-graph.degree(node), node))
        waiting.remove(node)
        near = [ends[other] for other in nx.all_neighbors(graph, node) if other in ends]
        ground = {"boxstyle": "square,pad=0.1", "facecolor": palette.background(), "edgecolor": "none"}
        small = ax.text(
            0,
            0,
            f"${names[node]}$",
            ha="center",
            va="center",
            fontsize=rcParams["legend.fontsize"],
            color=colors[node],
            zorder=3,
            bbox=ground,
        )
        size = small.get_window_extent(renderer)
        half = np.array([size.width + 3 * point, size.height + 1.5 * point]) / 2
        spots = grid[np.argsort(sum((np.hypot(*(grid - end).T) for end in near), np.zeros(len(grid))), kind="stable")]
        spots = spots[(spots[:, 0] - half[0] >= left) & (spots[:, 0] + half[0] <= right)]
        spot = _first_free(spots, half, np.array([box.extents for box in taken]))
        if spot is None:
            raise ValueError(f"the axes hold no free place for {node}; make them larger")
        taken.append(Bbox([spot - half, spot + half]))
        ends[node] = spot
        small.set_position(to_data.transform(spot))
    for source, target in sorted(set(graph.edges) - set(focus.edges)):
        ax.plot(
            *zip(to_data.transform(ends[source]), to_data.transform(ends[target]), strict=True),
            color=palette.muted(),
            linewidth=0.4,
            zorder=1,
            clip_on=False,
        )


def plot_equation_graph(
    dynamics: Dynamics,
    ax: Axes | None = None,
    coupling: Mapping | None = None,
    places: Mapping[str, tuple[float, float]] | None = None,
    colors: Mapping[str, str] | None = None,
    names: Mapping[str, str] | None = None,
    filled: str | None = None,
) -> Figure | None:
    """The equation graph of a model: its variables in boxes, everything else small around them.

    Args:
        dynamics: The model.
        ax: The axes; their limits become the unit square and their frame is hidden. Without them a figure is made that fits the number of variables.
        coupling: The coupling functions of a network by the input they fill, to draw what such an input is made of.
        places: The nodes to draw in boxes and where, in the unit square. By default every node that has an equation, placed by `arrange`.
        colors: Colours by node; the others take the theme's base colour.
        names: LaTeX names by node; the others are printed from their own name.
        filled: A node to draw on a ground of its colour.

    Returns:
        The figure when `ax` was not given, otherwise `None`.
    """
    graph = equation_graph(dynamics, coupling)
    if places is None:
        places = arrange(graph.subgraph([node for node in graph if graph.in_degree(node)]))
    figure = None
    if ax is None:
        rows = len({round(y, 6) for _, y in places.values()})
        figure, ax = plt.subplots(figsize=(1.4 * math.ceil(len(places) / rows) + 1, 1.4 * rows))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    focus = graph.subgraph(places)
    colors = dict.fromkeys(graph, palette.base()) | dict(colors or {})
    names = {node: latex(sympy.Symbol(PRINTED.get(node, node))) for node in graph} | dict(names or {})
    draw_context(ax, graph, focus, draw_variables(ax, focus.edges, places, colors, names, filled), colors, names)
    if figure is not None:
        plt.close(figure)
    return figure


def plot_equation_tree(
    dynamics: Dynamics,
    ax: Axes | None = None,
    edgecolor: str = "#426665",
    pos: str = "graphviz",
    edgekwargs: Mapping | None = None,
    **kwargs,
) -> Figure | None:
    """What a model's equations read as a tree: every symbol above the derivatives it enters, the derivatives in one row at the foot.

    Args:
        dynamics: The model.
        ax: The axes, by default those of a new figure.
        edgecolor: The colour of the frames around the symbols.
        pos: ``"graphviz"`` for the tree, any other name for a Kamada-Kawai layout.
        edgekwargs: What `networkx.draw_networkx_edges` takes.
        **kwargs: What `tvbo.report.plot.ontology_marks.draw_custom_nodes` takes.

    Returns:
        The figure when `ax` was not given, otherwise `None`.
    """
    from tvbo.report.plot.ontology_marks import draw_custom_nodes

    figure = None
    if ax is None:
        figure, ax = plt.subplots(figsize=(12, 2))
    graph = dynamics.get_dependency_tree(include_state_equations=True, through_functions=True)
    printed = {sympy.Symbol(name): sympy.Symbol(short) for name, short in PRINTED.items()}
    graph = nx.relabel_nodes(graph, printed)
    if pos == "graphviz":
        places = nx.nx_pydot.graphviz_layout(graph, prog="dot")
        derivatives = [node for node in places if isinstance(node, sympy.Derivative)]
        foot = min((places[node][1] for node in derivatives), default=None)
        places |= {node: (places[node][0], foot) for node in derivatives}
    else:
        places = nx.kamada_kawai_layout(graph)

    labels = {node: f"${latex(node)}$" for node in graph.nodes}
    draw_custom_nodes(
        graph, places, **{"labels": labels, "alpha": 1, "facecolor": "white", **kwargs}, ax=ax, edgecolor=edgecolor
    )
    lines = edgekwargs or {"connectionstyle": "arc3,rad=0", "edge_color": "grey"}
    for edge in nx.draw_networkx_edges(graph, places, ax=ax, width=0.5, **lines):
        edge.set_zorder(0)
    ax.axis("off")
    ax.set_xlim([1.01 * limit for limit in ax.get_xlim()])
    if figure is not None:
        figure.tight_layout()
        plt.close(figure)
    return figure

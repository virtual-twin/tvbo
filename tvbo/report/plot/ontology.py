# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""Plots of the ontology graph and of a model's place in it.

```python
# | fig-align: center
import matplotlib.pyplot as plt
from tvbo.report import plot

fig, ax = plt.subplots()
plot.ontology.plot_model('Generic2dOscillator', ax=ax)
```
"""

import pickle
from typing import Any

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib import colormaps
from sympy import latex, symbols

from tvbo.explore.ontology import graph
from tvbo.explore.ontology.model_parts import get_default_values, get_model, get_model_suffix, replace_suffix
from tvbo.report.plot.ontology_marks import draw_custom_arrows, draw_custom_nodes, get_node_color_mapping
from tvbo.specify.sources.ontology_text import sub_equation, symbolic_model_equations

figure_params = {
    "figsize": (19, 15),
    "font_size": 15,
    "alpha": 1,
    "xpad": 0.5,
    "ypad": 0.5,
    "return_fig": False,
}

layout_params = {
    "layout": "kamada",
    "ax": None,
}


def get_layout(
    G,
    layout_type="spring",
    k_factor=1,
    save_pos=None,
    use_precomputed_pos=None,
):
    """Get the layout positions for the nodes in the graph.

    Parameters:
    ----------
    G : networkx.Graph
        The graph for which the layout positions are calculated.
    layout_type : str, optional
        The type of layout algorithm to use ('spring', 'kamada', etc.) (default is "spring").
    k_factor : float, optional
        Scaling factor for the layout algorithm (default is 1).
    save_pos : str, optional
        Path to save the computed positions to a file (default is None).
    use_precomputed_pos : str, optional
        Path to a file with precomputed positions (default is None).

    Returns:
    -------
    dict
        A dictionary with nodes as keys and positions as values.
    """
    if not isinstance(use_precomputed_pos, type(None)):
        with open(use_precomputed_pos, "rb") as f:
            pos = pickle.load(f)
        return pos

    if layout_type == "spring":
        # Get Graph postions
        layout_k = k_factor / np.sqrt(G.number_of_nodes())
        pos = nx.spring_layout(G, k=layout_k, seed=1312)
    elif layout_type == "graphviz":
        pos = nx.nx_pydot.graphviz_layout(G, prog="dot")
    else:
        pos = nx.kamada_kawai_layout(G, scale=k_factor)
    if not isinstance(save_pos, type(None)):
        with open(save_pos, "wb") as f:
            pickle.dump(pos, f)

    return pos


def hierarchy_pos(
    G,
    root=None,
    width=1.0,
    vert_gap=0.2,
    hor_gap=1,
    vert_loc=0,
    xcenter=0.5,
    direction="down",
    vert_scatter=0.0,
):
    """If the graph is a DAG this will return the positions to plot this in a hierarchical layout.

    G: the graph (must be a DAG) root: the root node of current branch width: horizontal space allocated for this branch vert_gap: gap between levels of hierarchy hor_gap: gap between nodes within the same level vert_loc: vertical location of root xcenter: horizontal location of root direction: 'down' for top-down layout, 'up' for bottom-up layout vert_scatter: vertical scatter factor for nodes on the same level
    """
    vert_scatter /= 10
    if not nx.is_directed_acyclic_graph(G):
        raise TypeError("cannot use hierarchy_pos on a graph that is not a directed acyclic graph (DAG)")

    def _hierarchy_pos(
        G,
        root,
        width=1.0,
        vert_gap=0.2,
        hor_gap=1,
        vert_loc=0,
        xcenter=0.5,
        pos=None,
        parent=None,
        parsed=None,
    ):
        if parsed is None:
            parsed = []
        if pos is None:
            pos = {root: (xcenter, vert_loc)}
        else:
            pos[root] = (xcenter, vert_loc)
        if direction == "down":
            children = list(G.successors(root))
        else:
            children = list(G.predecessors(root))
        if not isinstance(G, nx.DiGraph) and parent is not None:
            children.remove(parent)
        if len(children) != 0:
            dx = width / len(children) * hor_gap
            nextx = xcenter - width / 2 + dx / 2
            for i, child in enumerate(children):
                scatter = vert_scatter if i % 2 == 0 else -vert_scatter
                pos = _hierarchy_pos(
                    G,
                    child,
                    width=dx,
                    vert_gap=vert_gap,
                    hor_gap=hor_gap,
                    vert_loc=(vert_loc - vert_gap + scatter if direction == "down" else vert_loc + vert_gap + scatter),
                    xcenter=nextx,
                    pos=pos,
                    parent=root,
                    parsed=parsed,
                )
                nextx += dx
        return pos

    if root is None:
        if direction == "down":
            root = [n for n, d in G.in_degree() if d == 0][0]
        else:
            root = [n for n, d in G.out_degree() if d == 0][0]

    return _hierarchy_pos(G, root, width, vert_gap, hor_gap, vert_loc, xcenter)


# DEPRECATED FUNCTIONS #


# TODO: either return g or modify it in place ("nx.relabel_nodes(g, relabel, copy=False)")


# Graph Plotting Model #


def plot_model(
    model: Any,
    k_factor: float = 1,
    edge_cmap: str = "viridis",
    node_cmap: str = "viridis",
    edge_width: float = 1,
    font_size: float = 20,
    node_colors: Any = "math_type",
    add_equations_to_labels: bool = False,
    add_parameter_values: bool = False,
    circle_matches: bool = False,
    ax: Any = None,
    legend: bool = True,
    figsize: tuple[float, float] = (10, 6),
    legend_kwargs: dict = None,
    edge_kwargs: dict = None,
    node_kwargs: dict = None,
    **kwargs,
):
    """Render a `Dynamics` model as a directed graph: parameters → equations → state vars.

    The graph layout is computed via a force-directed algorithm tuned by
    *k_factor*. Node coloring is driven by the variable's `math_type` (parameter / derived variable / state variable / function) unless overridden.

    Args:
        model: A `Dynamics` instance.
        k_factor: Spring-constant multiplier for the force-directed layout.
        edge_cmap: Matplotlib colormap name for edges.
        node_cmap: Matplotlib colormap name for nodes.
        edge_width: Stroke width for edges (auto-scaled with *font_size*).
        font_size: Axes font size; also rescales edge width.
        node_colors: Either a category attribute (`"math_type"`) or a dict of overrides.
        add_equations_to_labels: Append the LaTeX equation to each node label.
        add_parameter_values: Append the current value to parameter labels.
        circle_matches: Draw a circle around nodes whose name matches the model's coupling vars.
        ax: Existing matplotlib axes; created if `None`.
        legend: Whether to render the category legend.
        legend_kwargs: Forwarded to the legend constructor.
        figsize: Figure size when *ax* is `None`.
        edge_kwargs: Forwarded to the edge-drawing helper.
        node_kwargs: Forwarded to the node-drawing helper.
        **kwargs: Forwarded to the layout routine.
    """
    if node_kwargs is None:
        node_kwargs = {}
    if edge_kwargs is None:
        edge_kwargs = {"shrinkA": 15, "shrinkB": 15}
    if legend_kwargs is None:
        legend_kwargs = {}
    edge_width = font_size / 20
    edge_kwargs.update({"shrinkA": 15 * (font_size / 20), "shrinkB": 15 * (font_size / 20)})
    if isinstance(model, str):
        model = get_model(model)

    default_legend_kwargs = dict(handlelength=1, handletextpad=0.5, loc="best", ncol=2)
    default_legend_kwargs.update(legend_kwargs)

    G = graph.model2graph(model)
    # Collect the edges to be removed
    edges_to_remove = [
        (u, v, key) for u, v, key, attrs in G.edges(keys=True, data=True) if not attrs.get("type", "").startswith("is")
    ]

    # Remove the collected edges
    for u, v, key in edges_to_remove:
        G.remove_edge(u, v, key)

    layout_type = kwargs.pop("layout_type", "spring")
    pos = get_layout(
        G,
        k_factor=k_factor,
        layout_type=layout_type,
    )

    if isinstance(ax, type(None)):
        # Initialize figure
        fig, ax = plt.subplots(figsize=figsize)
        fig.suptitle(model.name, bbox=dict(dict(facecolor="none", edgecolor="none")))
        return_fig = True
    else:
        return_fig = False

    x_values, y_values = zip(*pos.values(), strict=True)

    if layout_type != "graphviz":
        ax.set_xlim(min(x_values) - 0.15, max(x_values) + 0.1)
        ax.set_ylim(min(y_values) - 0.15, max(y_values) + 0.1)

    # Node colors
    cat_dict, categories = get_node_color_mapping(G, node_colors, return_categories=True)
    cat_keys = sorted(cat_dict.keys())

    labels = {n: latex(sub_equation(symbols(replace_suffix(n)), model)) for n in G.nodes()}
    if add_equations_to_labels:
        eqs = symbolic_model_equations(model)
        for n in labels.keys():
            nlab = n.label.first().replace(get_model_suffix(model), "")
            if nlab in eqs.keys():
                labels[n] = labels[n] + " = " + latex(sub_equation(eqs[nlab], model))
    if add_parameter_values:
        param_vals = get_default_values(model)
        for n in labels.keys():
            nlab = replace_suffix(n)
            if nlab in param_vals.keys():
                unit = n.unit.first() if n.unit else n.has_unit.first()
                unit = latex(symbols(unit)) if unit else ""
                labels[n] = labels[n] + " = " + str(round(param_vals[nlab], 2)) + unit

    draw_custom_nodes(
        G,
        pos,
        ax=ax,
        labels={n: f"${lbl}$" for n, lbl in labels.items()},
        node_colors=[cat_dict[categories[n]] for n in G.nodes],
        **node_kwargs,
        font_size=font_size,
    )

    # Edge colors
    edge_types = sorted(set(nx.get_edge_attributes(G, "type").values()))
    edge_types = list(set(sorted(edge_types)))

    edge_colors_list = colormaps[edge_cmap](np.linspace(0, 1, len(edge_types) + 1))[:-1]

    edge_color_dict = dict(zip(edge_types, edge_colors_list, strict=True))
    edge_colors = [edge_color_dict[data["type"]] for _, _, data in G.edges(data=True)]
    draw_custom_arrows(
        G,
        pos,
        ax=ax,
        edge_colors=edge_colors,
        edge_width=edge_width,
        alpha=0.7,
        **edge_kwargs,
    )

    cat_labels = [cat.label.first() if not isinstance(cat, str) else cat for cat in cat_keys]
    legend_handles = [
        mpatches.Patch(color=cat_dict[cat], label=label) for cat, label in zip(cat_keys, cat_labels, strict=True)
    ]
    # Create a second legend for edge types
    legend_handles_edges = [
        mlines.Line2D([], [], color=edge_color_dict[etype], lw=edge_width, label=etype) for etype in edge_types
    ]

    # Assuming legend_handles contains handles for nodes
    all_handles = []
    all_labels = []

    # Add node legend with subtitle
    all_handles.append(mpatches.Patch(color="none", label="Node Types"))
    all_labels.append("Node Types")
    for handle in legend_handles:
        all_handles.append(handle)
        all_labels.append(handle.get_label())

    if default_legend_kwargs.get("ncol", 2) == 2:
        while len(all_handles) < len(edge_types) + 1:
            all_handles.append(mpatches.Patch(color="none", label=""))
        while len(all_labels) < len(edge_types) + 1:
            all_labels.append("")

    # Add edge legend with subtitle if edge_legend is True
    all_handles.append(mpatches.Patch(color="none", label="Edge Types"))
    all_labels.append("Edge Types")
    for handle in legend_handles_edges:
        all_handles.append(handle)
        all_labels.append(handle.get_label())

    # Now, use plt.legend() once to create the unified legend
    if legend:
        leg = ax.legend(
            all_handles,
            all_labels,
            **default_legend_kwargs,
        )

        # Hide the patches that we added just for the subtitles
        for text in leg.get_texts():
            if text.get_text() == "Node Types" or text.get_text() == "Edge Types":
                text.set_weight("bold")  # You can set the subtitles to bold for better distinction

    if return_fig:
        ax.axis("off")
        plt.tight_layout()
        plt.close()
        return fig


########

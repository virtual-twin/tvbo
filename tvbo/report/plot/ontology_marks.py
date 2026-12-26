"""Draws the nodes, the edges and the arrows of an ontology graph."""

from collections import defaultdict
from typing import Any

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch

from tvbo.explore.ontology import owl as ontology
from tvbo.explore.ontology.loading import onto
from tvbo.report.plot.utils import tvb_colors_simple as tvb_colors

# Default Parameters #
node_params = {
    "node_size_factor": 100,
    "node_filling": "category",
    "node_linewidth": 1,
    "node_size_by": "degree",
    "label_as_symbol": False,
    "relabel": None,
    "draw_labels": True,
}


edge_params = {
    "draw_edgelabels": False,
    "colored_edges": False,
    "edge_width": 2,
    "edge_font_size": 12,
}


color_params = {
    "c_order": None,
    "colors": tvb_colors,
}


logo_params = {
    "logo_pos": [0.7, 0.3, 0.2, 0.2],
}


legend_params = {
    "legend": True,
    "legend_size": 10,
    "legend_bbox": (0.68, 0.24),
    "legend_loc": "lower right",
}


# Graph Plotting #
def get_edge_color_mapping(G, colormap="viridis", color_by="type"):
    """Generate a color mapping for edges in graph G based on their specified attribute.

    Parameters:
    ----------
    G : networkx.Graph
        The graph containing the edges with the specified attribute.
    colormap : str, optional
        The name of the colormap to use (default is 'viridis').
    color_by : str, optional
        The edge attribute to color by (default is 'type').

    Returns:
    -------
    edge_colors : dict
        A dictionary mapping edge attributes to colors.
    """
    # Extract all edge attributes for the specified attribute
    edge_attributes = [data[color_by] if color_by in data.keys() else "n.a." for u, v, data in G.edges(data=True)]
    unique_edge_attributes = list(set(edge_attributes))

    # Ensure "n.a." is first in the list
    if "n.a." in unique_edge_attributes:
        unique_edge_attributes.remove("n.a.")
    unique_edge_attributes.insert(0, "n.a.")

    # Create a colormap
    cmap = colormaps[colormap]
    norm = Normalize(vmin=0, vmax=len(unique_edge_attributes) - 1)

    # Map edge attributes to colors
    edge_colors = {
        attr: cmap(norm(i)) if attr != "n.a." else (0.6, 0.6, 0.6, 1) for i, attr in enumerate(unique_edge_attributes)
    }

    return edge_colors


def compute_bezier_midpoint(p0, p1, p2, t=0.5):
    """Compute the midpoint of a quadratic Bézier curve at a given t.

    Parameters:
    - p0, p1, p2: Control points of the Bézier curve.
    - t: The parameter at which to evaluate the midpoint (default is 0.5 for true midpoint).

    Returns:
    - tuple of (x, y) coordinates of the midpoint.
    """
    midpoint_x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]
    midpoint_y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]
    return (midpoint_x, midpoint_y)


def compute_midpoint(start, end, rad):
    """Compute the midpoint of a quadratic Bézier curve.

    Parameters:
    - start: tuple of (x, y) coordinates of the start point.
    - end: tuple of (x, y) coordinates of the end point.
    - rad: curvature radius as a percentage.

    Returns:
    - tuple of (x, y) coordinates of the midpoint.
    """
    x1, y1 = start
    x2, y2 = end
    y12 = (y1 + y2) / 2
    dy = y2 - y1
    cy = y12 + rad * dy

    # Ensure cy is a single value
    if isinstance(cy, np.ndarray):
        cy = cy.item()

    # Midpoint of the quadratic Bézier curve
    t = 0.5
    midpoint_x = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * (x1 + (x2 - x1) / 2) + t**2 * x2
    midpoint_y = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t**2 * y2
    return (midpoint_x, midpoint_y)


def plot_curve(
    ax: Any,
    start: tuple[float, float],
    end: tuple[float, float],
    rad: float,
    color: str = "black",
    shrinkA: float = 0,
    shrinkB: float = 0.03,
    arrow_size: float = 0.1,
    arrow_style: str = "->",
    annotate: str | None = None,
    **kwargs,
):
    """Draw a quadratic Bézier arrow from *start* to *end* on *ax*.

    Used internally by the ontology-graph layout to render edges with smooth curvature controlled by *rad*. Optional *annotate* renders a midpoint label.

    Args:
        ax: Target matplotlib axes.
        start: `(x, y)` start coordinate.
        end: `(x, y)` end coordinate.
        rad: Curvature offset; `0` is a straight line, positive bends right.
        color: Stroke color.
        shrinkA: Start-point shrinkage (fraction of segment length).
        shrinkB: End-point shrinkage (fraction of segment length).
        arrow_size: Head width.
        arrow_style: Matplotlib arrow style (e.g. `"->"`, `"-|>"`).
        annotate: Optional midpoint label string.
        **kwargs: Forwarded to `FancyArrowPatch`.
    """
    font_size = kwargs.pop("font_size") if "font_size" in kwargs else 12

    x1, y1 = start
    x2, y2 = end
    y12 = (y1 + y2) / 2
    dy = y2 - y1
    cy = y12 + rad * dy
    midpoint = compute_midpoint(start, end, rad)

    tau = np.linspace(0, 1, 100)
    xsupport = np.linspace(x1, x2, 100)
    ysupport = [(1 - i) ** 2 * y1 + 2 * (1 - i) * i * cy + i**2 * y2 for i in tau]

    # Apply shrink to the start and end
    shrink_index_start = int(len(xsupport) * shrinkA)
    shrink_index_end = int(len(xsupport) * (1 - shrinkB))

    line = ax.plot(
        xsupport[shrink_index_start:shrink_index_end],
        ysupport[shrink_index_start:shrink_index_end],
        color=color,
        **kwargs,
    )
    line = line[0]
    if isinstance(annotate, str):
        ax.annotate(
            annotate,
            xy=midpoint,
            xytext=(midpoint[0], midpoint[1]),  # + 0.05 * ax.get_xlim()[1],
            xycoords="data",
            ha="left",
            va="center",
            color="k",
            fontsize=font_size,
        )


def get_unique_node_pairs(G):
    """Return the set of unordered node pairs that share at least one edge.

    Each pair is sorted so that `(a, b)` and `(b, a)` collapse to a single entry; nodes are ordered by their string value or, for object nodes, their `name` attribute.

    Args:
        G: A networkx graph to extract edges from.

    Returns:
        A set of node-pair tuples, one per connected pair regardless of direction.
    """
    unique_pairs = set()  # Use a set to store unique node pairs
    for n1, n2 in G.edges():
        # Sort using the 'name' attribute of the nodes (assuming each node has a 'name' attribute)
        pair = tuple(sorted([n1, n2], key=lambda node: node if isinstance(node, str) else node.name))
        unique_pairs.add(pair)  # Add the sorted pair to the set
    return unique_pairs


def draw_custom_edges(
    G,
    pos,
    ax=None,
    edge_labels=False,
    color_by="type",
    edge_colors="#606060",
    edge_radius=0,
    **kwargs,
):
    """Draw curved Bézier edges between connected node pairs on an axes.

    For every unique node pair, edges in each direction are fanned out with distinct curvature so that parallel and bidirectional edges stay distinguishable. Colors may be a single color or resolved from a colormap.

    Args:
        G: The graph whose edges are drawn.
        pos: Mapping of nodes to `(x, y)` positions.
        ax: Target matplotlib axes.
        edge_labels: Whether to annotate each edge with its `type`.
        color_by: Edge attribute used to look up colors when `edge_colors` names a colormap.
        edge_colors: A single color, or the name of a colormap to map edge attributes onto.
        edge_radius: Curvature used when a pair has a single edge.
        **kwargs: Additional keyword arguments forwarded to `plot_curve`.
    """
    if edge_colors in colormaps.keys():
        cmap = edge_colors if isinstance(edge_colors, str) and edge_colors in colormaps.keys() else "viridis"
        colmap = get_edge_color_mapping(G, colormap=cmap, color_by=color_by)
        edge_colors = [colmap[data[color_by] if color_by in data else "n.a."] for (u, v, data) in G.edges(data=True)]
    elif isinstance(edge_colors, str):
        edge_colors = np.repeat(edge_colors, len(G.edges()))

    for n1, n2 in get_unique_node_pairs(G):
        point1 = pos[n1]
        point2 = pos[n2]
        types12 = {e["type"] for e in G[n1][n2].values()} if n2 in G[n1] else set()
        types21 = {e["type"] for e in G[n2][n1].values()} if n1 in G[n2] else set()

        num_edges = len(types12) + len(types21)

        if num_edges == 1:
            rad = [edge_radius]
        else:
            rad = np.linspace(-0.5, 0.5, num_edges)

        i = 0
        for t in types12:
            plot_curve(
                ax,
                point1,
                point2,
                rad[i],
                color=edge_colors[i],
                annotate=t if edge_labels else None,
                **kwargs,
            )
            i += 1
        for t in types21:
            plot_curve(
                ax,
                point2,
                point1,
                rad[i],
                color=edge_colors[i],
                annotate=t if edge_labels else None,
                **kwargs,
            )
            i += 1


def count_directed_edges(G) -> dict[tuple[Any, Any], int]:
    """Count number of edges between each directed node pair (u, v), not treating (u, v) ≡ (v, u).

    Returns:
        Dict[Tuple[Any, Any], int]: Mapping (u, v) → count of edges from u to v.
    """
    counts = defaultdict(int)
    for u, v, _ in G.edges(data=True):
        counts[(u, v)] += 1
    return counts


def draw_custom_arrows(
    G,
    pos,
    edge_width: int = 1,
    ax: Any | None = None,
    edge_colors: str = "grey",
    edge_labels: bool = False,
    scatter_edges: bool = True,
    color_by: str | None = None,
    return_color_mapping: bool = False,
    radius: float = -0.3,
    **kwargs: Any,
) -> dict[Any, Any] | None:
    """Draw custom arrows on a graph `G` with given positions and styles.

    Args:
        G (networkx.Graph): The graph on which arrows will be drawn.
        pos (dict): A dictionary with nodes as keys and positions as values.
            Positions should be tuples of (x, y) coordinates.
        edge_width (int, optional): Width of the edges. Defaults to 1.
        ax (matplotlib.axes.Axes, optional): Matplotlib axes object to draw the arrows on.
            If None, the current axes will be used. Defaults to None.
        edge_colors (str or list, optional): Color(s) of the edges. If a single string, all edges will have the same color. If a list, it should be the same length as the number of edges. Defaults to "grey".
        scatter_edges (bool, optional): If True, scatter multiple edges between nodes to make them distinguishable. Defaults to False.
        edge_labels (bool, optional): Annotate each arrow with its edge type. Defaults to False.
        color_by (str, optional): Edge attribute whose value selects the colour. Defaults to None, which uses `edge_colors` for every edge.
        return_color_mapping (bool, optional): Return the attribute-value → colour dict instead of None. Defaults to False.
        radius (float, optional): Curvature of the arrows; negative bends left. Defaults to -0.3.
        **kwargs (Any): Additional keyword arguments to customize arrow properties. This can include: connectionstyle (str, optional): The connection style of the arrows.
                More info: https://matplotlib.org/stable/gallery/userdemo/connectionstyle_demo.html.
                Defaults to "arc3, rad=-0.3".
            arrowstyle (str, optional): The style of the arrow.
                Defaults to "-|>,head_length=0.4,head_width=0.2".
            mutation_scale (float, optional): The scale factor for the arrow head.
                Defaults to 10.0.
            shrinkA (float, optional): Shrink factor at the start of the arrow.
                Defaults to 15.
            shrinkB (float, optional): Shrink factor at the end of the arrow.
                Defaults to 15.

    Returns:
        Optional[Dict[Any, Any]]: Color mapping if return_color_mapping is True, otherwise None.

    Example:
        ```python
        import networkx as nx
        import matplotlib.pyplot as plt
        from tvbo.report.plot.ontology_marks import draw_custom_arrows, draw_custom_nodes

        G = nx.DiGraph()
        G.add_edges_from([(0, 1, {"type": 1}), (1, 2, {"type": 2}), (0, 2, {"type": 3})])
        pos = {0: (0, 0), 1: (1, 1), 2: (2, 0)}
        fig, ax = plt.subplots(figsize=(2,2))
        draw_custom_nodes(G, pos, ax=ax)
        draw_custom_arrows(G, pos, ax=ax, color_by="type", edge_colors="viridis")
        ax.axis("off");
        ```

    Notes:
        This function uses `FancyArrowPatch` from `matplotlib.patches` to draw arrows.
    """
    count_directed_edges(G)
    if color_by:
        cmap = edge_colors if isinstance(edge_colors, str) and edge_colors in colormaps.keys() else "viridis"
        colmap = get_edge_color_mapping(G, colormap=cmap, color_by=color_by)
        edge_colors = [colmap[data[color_by] if color_by in data else "n.a."] for (u, v, data) in G.edges(data=True)]

    if isinstance(edge_colors, str):
        edge_colors = np.repeat(edge_colors, len(G.edges()))

    if "shrinkA" not in kwargs.keys():
        kwargs["shrinkA"] = 15
    if "shrinkB" not in kwargs.keys():
        kwargs["shrinkB"] = 15
    if "arrowstyle" not in kwargs.keys():
        kwargs["arrowstyle"] = "-|>,head_length=0.4,head_width=0.2"
    if "mutation_scale" not in kwargs.keys():
        kwargs["mutation_scale"] = 10.0

    if "connectionstyle" not in kwargs.keys():
        kwargs["connectionstyle"] = f"arc3,rad={radius}"

    if ax is None:
        ax = plt.gca()

    from collections import defaultdict

    # Group edges by unordered node pair
    edge_groups = defaultdict(list)
    for i, (u, v, data) in enumerate(G.edges(data=True)):
        edge_groups[frozenset({u, v})].append((u, v, i, data))

    used_annotation_coords = []
    for node_pair, edges in edge_groups.items():
        u, v = tuple(node_pair)
        both_directions = G.has_edge(u, v) and G.has_edge(v, u)
        num_edges = len(edges)
        rad_vals = np.linspace(-0.3, 0.3, num_edges) if both_directions or num_edges > 1 else [0]

        for r, (n1, n2, i, d) in zip(rad_vals, edges, strict=True):
            if (n1, n2) in G.edges():
                r = abs(r)
            else:
                r = -abs(r)
            point1 = pos[n1]
            point2 = pos[n2]

            local_kwargs = kwargs.copy()
            local_kwargs["connectionstyle"] = f"arc3,rad={r}"

            arrow = FancyArrowPatch(point1, point2, color=edge_colors[i], lw=edge_width, **local_kwargs)
            ax.add_patch(arrow)

            if edge_labels:
                connector = arrow.get_connectionstyle()
                path = connector.connect(point1, point2)
                p0, p1_, p2 = path.vertices[:3]

                midpoint = compute_bezier_midpoint(p0, p1_, p2)

                x, y = midpoint
                xrange = ax.get_xlim()[1] - ax.get_xlim()[0]
                yrange = ax.get_ylim()[1] - ax.get_ylim()[0]

                min_x_dist = 0.1 * xrange  # 1% of axis width
                min_y_dist = 0.1 * yrange  # 1% of axis height

                attempts = 0
                max_attempts = 20
                while (
                    any(abs(x - ux) < min_x_dist and abs(y - uy) < min_y_dist for ux, uy in used_annotation_coords)
                    and attempts < max_attempts
                ):
                    y += min_y_dist
                    attempts += 1

                used_annotation_coords.append((x, y))

                ax.annotate(
                    d["type"],
                    xy=(x, y),
                    xycoords="data",
                    ha="left",
                    va="center",
                    color="k",
                    bbox=dict(
                        facecolor="white",
                        edgecolor="none",
                        boxstyle="round,pad=0.2",
                        alpha=0.7,
                    ),
                )

    if return_color_mapping:
        return colmap


def get_actual_bounds(ax, axis="x"):
    """Compute the data-coordinate extent of all rendered text on an axes.

    Iterates over the non-empty text artists, transforms each one's window extent into data coordinates, and returns the min and max along the requested axis.
    The axes must already be drawn so that text extents are available.

    Args:
        ax: The matplotlib axes to inspect.
        axis: Either `"x"` or `"y"`, selecting which axis to bound.

    Returns:
        A `(min, max)` tuple of the text bounds along the selected axis.
    """
    renderer = ax.figure.canvas.get_renderer()
    xcoords = []
    ycoords = []

    for artist in ax.get_children():
        if not isinstance(artist, matplotlib.text.Text):
            continue  # Only process text elements
        elif artist.get_text() == "":
            continue
        if hasattr(artist, "get_window_extent"):
            try:
                # Get the bounding box in display coordinates
                bbox = artist.get_window_extent(renderer=renderer)

                # Transform the bounding box corners to data coordinates
                bbox_data = ax.transData.inverted().transform(
                    [
                        [bbox.x0, bbox.y0],  # Bottom-left
                        [bbox.x1, bbox.y1],  # Top-right
                    ]
                )
                xcoords.extend([bbox_data[0, 0], bbox_data[1, 0]])
                ycoords.extend([bbox_data[0, 1], bbox_data[1, 1]])
            except Exception as e:
                print(f"Error processing '{artist.get_text()}': {e}")

    if axis == "x":
        return np.min(xcoords), np.max(xcoords)
    elif axis == "y":
        return np.min(ycoords), np.max(ycoords)


def draw_custom_nodes(
    G,
    pos,
    labels=None,
    font_size=10,
    ax=None,
    node_colors=None,
    alpha=0.8,
    facecolor=None,
    edgecolor=None,
):
    """Custom function to draw nodes as text in a network graph.

    Parameters:
    ----------
    G : networkx.Graph
        The graph on which nodes will be drawn.
    pos : dict
        A dictionary with nodes as keys and positions as values. Positions should be tuples of (x, y) coordinates.
    labels : dict, optional
        A dictionary with node labels. If None, nodes are labeled with node names.
    font_size : int, optional
        The font size of the node labels (default is 10).
    ax : matplotlib.axes.Axes, optional
        Matplotlib axes object to draw the nodes on. If None, the current axes will be used (default is None).
    node_colors : dict or str, optional
        A dictionary specifying the color for each node or a single color for all nodes (default is None).

    Returns:
    -------
    list
        A list of text objects for the node labels.
    """
    x = [v[0] for v in pos.values()]
    y = [v[1] for v in pos.values()]

    if ax is None:
        ax = plt.gca()

    if min(x) != max(x):
        ax.set_xlim([min(x), max(x)])
    if min(y) != max(y):
        ax.set_ylim([min(y), max(y)])

    if labels is None:
        labels = {node: node for node in G.nodes()}

    if node_colors is None:
        node_colors = ["grey" for node in G.nodes()]
    elif isinstance(node_colors, str):
        if node_colors.startswith("#"):
            node_colors = mcolors.to_rgba(node_colors)
        node_colors = [node_colors for node in G.nodes()]
    elif isinstance(node_colors, dict):
        node_colors = [
            (mcolors.to_rgba(node_colors[node]) if isinstance(node_colors[node], str) else node_colors[node])
            for node in G.nodes()
        ]

    # TODO: buffer_factor not used, remove?
    texts = {}  # To store the text objects
    bbox_pad = 0.3  # Padding for the bounding box
    for i, (node, position) in enumerate(pos.items()):
        text = labels[node]
        x, y = position
        txt_obj = ax.text(
            x,
            y,
            text,
            bbox=dict(
                facecolor=node_colors[i] if facecolor is None else facecolor,
                edgecolor=node_colors[i] if edgecolor is None else edgecolor,
                alpha=alpha,
                boxstyle=f"round,pad={bbox_pad}",
            ),
            ha="center",
            va="top",
            fontsize=font_size,
        )
        texts[node] = txt_obj
    ax.figure.canvas.draw()
    # Force rendering to ensure bounding boxes are accurate
    bbox_positions = {
        node: txt.get_window_extent(renderer=ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
        for node, txt in texts.items()
    }

    xmin, xmax = get_actual_bounds(ax, axis="x")
    ymin, ymax = get_actual_bounds(ax, axis="y")
    ax.set_xlim([xmin - bbox_pad, xmax + bbox_pad])
    ax.set_ylim([ymin - bbox_pad, ymax + bbox_pad])

    return texts, bbox_positions


def get_node_color_mapping(G, node_colors="math_type", colors="tvb", return_categories=False):
    """Generate a color mapping for nodes in graph G based on their specified attribute.

    Parameters:
    ----------
    G : networkx.Graph
        The graph containing the nodes with the specified attribute.
    node_colors : str, optional
        The node attribute to color by (default is 'math_type').
    colors : str, optional
        The color scheme to use (default is 'tvb').

    Returns:
    -------
    node_color_dict : dict
        A dictionary mapping node attributes to colors.
    categories : dict
        A dictionary mapping nodes to their categories.
    """
    categories = {}
    cat_dict = {}

    if node_colors == "math_type":
        categories = {
            n: (
                "Parameter"
                if onto.Parameter in n.is_a
                else (
                    "StateVariable"
                    if onto.StateVariable in n.is_a
                    else (
                        "Function"
                        if onto.Function in n.is_a
                        else (
                            "Constant"
                            if onto.Constant in n.is_a
                            else ("TimeDerivative" if onto.TimeDerivative in n.is_a else "other")
                        )
                    )
                )
            )
            for n in G.nodes
        }
    elif node_colors == "bnm_component":
        categories = {
            n: (
                "LocalDynamics"
                if onto.LocalNeuralDynamics in n.ancestors()
                and not (onto.GlobalConnectivity in n.ancestors() or onto.LocalConnectivity in n.ancestors())
                else (
                    "GlobalCoupling"
                    if onto.GlobalConnectivity in n.ancestors()
                    else ("LocalCoupling" if onto.LocalConnectivity in n.ancestors() else "other")
                )
            )
            for n in G.nodes
        }
    elif node_colors == "excinh":
        categories = {
            n: (
                "excitatory"
                if (
                    n.definition.first()
                    and "excit" in n.definition.first().lower()
                    and "inhib" not in n.definition.first().lower()
                )
                or len(
                    ontology.intersection(
                        n.is_a,
                        list(onto.Excitation.subclasses()) + [onto.Excitation],
                    )
                )
                > 0
                else (
                    "inhibitory"
                    if (
                        n.definition.first()
                        and "inhib" in n.definition.first().lower()
                        and "excit" not in n.definition.first().lower()
                    )
                    or len(
                        ontology.intersection(
                            n.is_a,
                            list(onto.Inhibition.subclasses()) + [onto.Inhibition],
                        )
                    )
                    > 0
                    else "other"
                )
            )
            for n in G.nodes
        }
        cat_dict = dict(excitatory="#BE4E30", inhibitory="#4EA8E5", other="#657684")

    elif isinstance(node_colors, str):
        categories = {
            n: (
                node_colors
                if (n.definition.first() and node_colors.lower() in n.definition.first().lower())
                or node_colors.lower() in n.label.first().lower()
                else "other"
            )
            for n in G.nodes
        }
        cat_keys = [node_colors, "other"]
        cat_dict = dict(zip(cat_keys, ["#30be80", "#dcdedd"], strict=True))
    else:
        cat_dict = node_colors
        categories = {n: cat_dict.get(n) for n in G.nodes()}

    if not cat_dict:
        cat_keys = sorted(set(categories.values()))
        if colors == "tvb":
            color_list = tvb_colors
        elif isinstance(colors, str) and colors in colormaps:
            color_list = colormaps[colors](np.linspace(0, 1, len(cat_keys)))
        cat_dict = dict(zip(cat_keys, color_list, strict=False))  # tvb_colors is a fixed palette, not sized to cat_keys

    if "other" in categories.values():
        cat_dict.update({"other": "#dcdedd"})
    if return_categories:
        return cat_dict, categories
    else:
        return {n: cat_dict[categories[n]] for n in G.nodes()}

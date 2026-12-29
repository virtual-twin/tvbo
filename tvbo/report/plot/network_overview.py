# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""A network's edge matrices as heatmaps, and the overview that sets each beside the graph or the brain surface it belongs to."""

from __future__ import annotations

import importlib.util
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

from tvbo.report.plot.network import plot_graph, plot_graph_brain
from tvbo.specify.elaboration.connections import edge_param
from tvbo.specify.records import normalize_params


def _draw_matrix(ax: Axes, matrix, title: str, cmap: str = "magma", log: bool = False) -> AxesImage:
    """*matrix* as a square heatmap on *ax*, a single zero where the network holds none; a logarithmic scale starts at the smallest positive value, so only absent connections stay blank."""
    matrix = np.zeros((1, 1)) if matrix is None else matrix
    norm = None
    if log:
        positive = matrix[matrix > 0]
        norm = LogNorm(vmin=positive.min(), vmax=positive.max()) if positive.size else LogNorm(vmin=1e-10, vmax=1.0)
    image = ax.imshow(matrix, cmap=cmap, interpolation="none", norm=norm)
    ax.set_title(title)
    ax.set_box_aspect(1)
    return image


def plot_weights(network, ax: Axes, cmap: str = "magma", log: bool = False) -> AxesImage:
    """The connection weights of *network* as a heatmap on *ax*, on a logarithmic colour scale with *log*; the image returned takes a colorbar.

    Examples:
    --------
    ```python
    import matplotlib.pyplot as plt
    sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
    fig, ax = plt.subplots()
    im = sc.plot_weights(ax, log=True)
    plt.colorbar(im, ax=ax)
    ```
    """
    return _draw_matrix(ax, network.matrix("weight", format="dense"), "weight", cmap, log)


def plot_lengths(network, ax: Axes, cmap: str = "magma") -> AxesImage:
    """The tract lengths of *network* as a heatmap on *ax*; the image returned takes a colorbar."""
    return _draw_matrix(ax, network.lengths_matrix, "length", cmap)


def plot_matrix(network, log_weights: bool = False, cmap: str = "magma") -> Figure:
    """Plot both weights and lengths matrices side by side.

    Parameters
    ----------
    network : Network
        The network to draw.
    log_weights : bool, default=False
        If True, use log scale for weights colormap
    cmap : str, default="magma"
        Matplotlib colormap name

    Returns:
    -------
    matplotlib.figure.Figure
        Figure containing both matrix plots

    Examples:
    --------
    ```python
    sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
    sc.plot_matrix(log_weights=True)
    ```
    """
    fig, (left, right) = plt.subplots(ncols=2, sharey=True)
    fig.colorbar(plot_weights(network, left, cmap=cmap, log=log_weights), ax=left, shrink=0.5)
    fig.colorbar(plot_lengths(network, right, cmap=cmap), ax=right, shrink=0.5)
    plt.close()
    return fig


def _edge_label(edge) -> str | None:
    """The name a matrix stands for in the edge list: the label of the edge that describes it, else its name."""
    return getattr(edge, "label", None) or getattr(edge, "name", None)


def _edge_properties(network) -> list[str]:
    """Every property an edge of *network* has a value for, in the order they are first met: the matrices the edge list describes, the parameters of edges between two nodes, and the matrices held."""
    found = {}
    for edge in network.edges or []:
        if label := _edge_label(edge):
            found[label] = True
        if getattr(edge, "parameters", None) and getattr(edge, "source", None) is not None:
            found.update(dict.fromkeys(normalize_params(edge.parameters), True))
    found.update(dict.fromkeys(network.edge_arrays(), True))
    return list(found)


def _drawable_on_a_brain(network) -> bool:
    """Whether bsplot is installed and a region has a position to be drawn at."""
    if importlib.util.find_spec("bsplot") is None:
        return False
    return any(any(centre) for centre in network.get_centers().values())


def _visible_edges(graph, percentile: float) -> int:
    """How many edges of *graph* have a weight at or above *percentile* of all."""
    weights = np.array([abs(data.get("weight", 1.0)) for *_, data in graph.edges(keys=True, data=True)], dtype=float)
    if percentile <= 0 or not weights.size:
        return len(weights)
    return int(np.sum(weights >= np.percentile(weights, percentile)))


def _enlarge_text(ax: Axes, factor: float) -> None:
    """Scale the title, the axis labels and the tick labels of *ax* by *factor*."""
    for text in (*ax.get_xticklabels(), *ax.get_yticklabels(), ax.title, ax.xaxis.label, ax.yaxis.label):
        text.set_fontsize(text.get_fontsize() * factor)


def plot_overview(
    network,
    edge_properties: list[str] | None = None,
    graph_kwargs: dict[str, Any] | None = None,
    log_weights: bool = False,
    plot_brain: bool | None = None,
    brain_kwargs: dict[str, Any] | None = None,
    cmap: str | dict[str, str] = "magma",
    edge_percentile: float = 0,
    show_nodes: bool = True,
    show_edges: bool = True,
    max_edge_labels: int = 15,
) -> Figure:
    """Create comprehensive visualization with brain surface and matrices.

    Produces a multi-panel figure with one row per edge property.
    Each row contains either a brain surface + matrix heatmap (when *plot_brain* is True) or just a matrix heatmap, both coloured by the same property.

    Parameters
    ----------
    network : Network
        The network to draw.
    edge_properties : list of str, optional
        Names of edge matrices to plot (e.g. ``["weight", "length"]`` or ``["weight", "length", "fc"]``).  Each name must match a matrix stored in the network (see ``set_matrix`` / ``matrix``).  If *None*, auto-discovers all available edge properties.
    graph_kwargs : dict, optional
        Keyword arguments passed to `plot_graph`
    log_weights : bool, default=False
        Use logarithmic scale for the ``"weight"`` panel
    plot_brain : bool, optional
        If *True*, render on brain surface (requires ``bsplot``).
        If *False*, use matrix-only layout.  If *None* (default), auto-detect: use brain surface when ``bsplot`` is installed and atlas coordinates are available.
    brain_kwargs : dict, optional
        Keyword arguments passed to `plot_brain_surface` when the brain surface panel is used.
    cmap : str or dict, default="magma"
        Colormap of every row, or one per edge property (``{"weight": "viridis", "length": "magma"}``) so two quantities are not read on one scale; a property the dict leaves out takes ``"magma"``.
    edge_percentile : float, default=0
        Only show edges above this percentile of weights in the brain surface and graph panels.  ``0`` (default) plots all connections.
    show_nodes : bool, default=True
        Show node spheres on the brain surface panel.
    show_edges : bool, default=True
        Show edge tubes on the brain surface panel.
    max_edge_labels : int, default=15
        In graph panels (``plot_brain=False``), automatically hide edge labels when the number of visible edges exceeds this value.
        Set to a negative value to always show edge labels.

    Returns:
    -------
    matplotlib.figure.Figure
        Figure with subplots

    Examples:
    --------
    ```python
    sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
    sc.plot_overview(log_weights=True)
    ```
    """
    if edge_properties is None:
        edge_properties = _edge_properties(network)
    if plot_brain is None:
        plot_brain = _drawable_on_a_brain(network)
    units = {_edge_label(edge): getattr(edge, "unit", None) for edge in network.edges or []}

    fig, axs = plt.subplots(
        nrows=len(edge_properties),
        ncols=2,
        layout="tight",
        figsize=(10, 5 * len(edge_properties)),
        squeeze=False,
    )

    def colorbar(mappable, ax, label, **kwargs):
        fig.colorbar(mappable, ax=ax, label=label, **kwargs).outline.set_visible(False)

    for (left, right), prop in zip(axs, edge_properties, strict=True):
        matrix = network.matrix(prop, format="dense")
        if matrix is None:
            matrix = network.edge_matrix(lambda edge, *_, name=prop: edge_param(edge, name))
        if matrix is None:
            matrix = np.zeros((1, 1))
        log = prop == "weight" and log_weights
        prop_cmap = cmap.get(prop, "magma") if isinstance(cmap, dict) else cmap
        label = str(units.get(prop) or prop)
        label = f"log({label})" if log else label

        if plot_brain:
            surface = {
                "view": "top",
                "surface_alpha": 0.25,
                "node_radius": 1.5,
                "node_color": "auto",
                "node_data_key": "strength",
                "node_scale": {"strength": 2},
                "edge_radius": 0.12,
                "edge_color": "auto",
                "edge_data_key": "weight",
                "edge_cmap": prop_cmap,
                "node_cmap": prop_cmap,
                "edge_scale": {"weight": 6},
                "threshold_percentile": edge_percentile,
                "show_nodes": show_nodes,
                "show_edges": show_edges,
                **(brain_kwargs or {}),
            }
            *_, mappables = plot_graph_brain(network, ax=left, weight_matrix=matrix, log_weights=log, **surface)
            if mappables.get("edges") is not None:
                colorbar(mappables["edges"], left, label, shrink=0.4, location="right")
        else:
            labelled = max_edge_labels < 0 or _visible_edges(network.graph, edge_percentile) <= max_edge_labels
            drawn = {
                "edge_labels": labelled,
                "threshold_percentile": edge_percentile,
                "edge_color": prop,
                **(graph_kwargs or {}),
            }
            plot_graph(network, ax=left, **drawn)
            left.set_title(prop)

        colorbar(_draw_matrix(right, matrix, prop, prop_cmap, log), right, label, shrink=0.5)

    for ax in axs.flat:
        _enlarge_text(ax, 1.5)
    plt.close()
    return fig

"""Panels of a network: its regions and connections in space, and its springs."""

from __future__ import annotations

import functools
from pathlib import Path

from tvbo.report.figures.containers import check_placeable, load_frame, load_layer, open_ds, region_labels
from tvbo.report.figures.limits import colour_limits, limits_source
from tvbo.report.figures.plain import resolve_path
from tvbo.report.figures.theme import fan_colors, fan_entries, resolve_color, resolve_colormap
from tvbo.specify.elaboration.connections import dense_matrix

# The plot_surf camera each anatomical projection is seen through, named for the radiological plane so a spec says which view it wants.
_PROJECTIONS = {"axial": "dorsal", "coronal": "anterior", "sagittal": "lateral"}


@functools.cache
def _network_geometry(ref: str, base_dir: Path):
    """``(centres, weights, labels)`` of the connectome a ``network`` panel draws.

    Cached because an animation redraws the panel once per frame and the connectome is the one thing in it that never moves. The reference is a curated IRI or a path to a network beside the study; a path that does not exist is not quietly retried as an IRI, so a mistyped file is an error rather than a silent fall-through to some other network.
    """
    import numpy as _np

    from tvbo.specify.datamodel import Network

    candidate = Path(str(resolve_path(ref, base_dir)))
    if ":" in str(ref) and not candidate.exists():
        network = Network(iri=str(ref))
    elif candidate.exists():
        network = Network.from_file(str(candidate))
    else:
        raise FileNotFoundError(
            f"network panel: {ref!r} is neither a curated IRI nor a file under {base_dir}. "
            "Name the connectome the panel draws as an IRI (tvbo:DesikanKilliany) or as a path to a network beside the study."
        )
    labels = [str(nm) for nm in network.node_labels]
    centres = network.get_centers()
    coords = _np.asarray([centres[i] for i in range(len(labels))], dtype=float)
    weights = dense_matrix(network, "weight")
    return coords, weights, labels


def _frozen_network(layers) -> str | None:
    """The network a layer's experiment ran on: the frozen copy a run writes beside its result container (`tvbo.specify.sources.result_records.network_companion_path`), or ``None`` when no layer's container has one."""
    from tvbo.specify.sources.result_records import network_companion_path

    for layer in layers:
        if layer.get("container"):
            candidate = network_companion_path(layer["container"])
            if candidate.exists():
                return str(candidate)
    return None


def network_panel(fig, ax, ctx):
    """The connectome on the cortical surface, nodes as spheres and edges as tubes, coloured by a layer — the built-in ``kind: network``.

    The panel a whole-brain paper draws beside its time courses: the network the model actually ran on, with the state living on it. Registered here rather than shipped per study, so ``kind: network`` needs no ``code_modules``. It is drawn the way bsplot draws a brain network: the graph is bsplot's ``create_network``, and ``plot_network_on_surface`` renders the region spheres and connection tubes depth-sorted with a translucent ``plot_surf`` cortex (fsaverage, both hemispheres), so the network panels and the surface panels of a figure share one camera and one shading.

    A spec declares all of this as ``network:`` — the `Graph` class names and documents every attribute. What is only true here: the connectome is the one ``network:`` names, or else the network the layer's experiment ran on, read from the copy the run froze beside its result; ``symmetric`` defaults to FALSE, because a state variable is not a signed deviation from zero the way a brain map of differences is; ``projection`` picks the camera (axial from above, coronal from the front, sagittal from the left) and defaults to axial, ``edge_percentile`` to 92, and ``labels`` to off, since 87 region names on one panel is a block of text rather than a figure. A layer with one value per region colours the spheres; one with a value per pair of regions colours the tubes kept by ``edge_percentile`` on the panel's colour scale, and the spheres take ``color``. Tube radii grow with the weight from ``edge_width``, so a strong connection reads as strong; a tube ends at the surfaces of the two spheres it joins and is built in sections, so it is drawn behind a node that lies in front of it. Sizes are in millimetres of the brain. With no layer the panel draws the bare graph in ``color`` and ``edge_color``.
    """
    import numpy as _np
    from bsplot.graph import create_network, plot_network_on_surface
    from bsplot.surface import view_coords

    from tvbo.report.figures.colormaps import resolve as _resolve_cmap

    opts, base = ctx.get("opts", {}), Path(ctx.get("base_dir") or ".")
    layers = ctx.get("layers") or []
    ref = opts.get("network") or _frozen_network(layers)
    if not ref:
        raise ValueError(
            "network panel: declare `network:` — the connectome whose nodes and edges the panel draws, "
            "as a curated IRI (tvbo:DesikanKilliany) or a path to a network beside the study — or bind a layer to an experiment, whose run writes its network beside the result."
        )
    coords, weights, labels = _network_geometry(str(ref), base)
    plane = str(opts.get("projection", "axial"))
    if plane not in _PROJECTIONS:
        raise ValueError(f"network panel: projection {plane!r} is not one of {sorted(_PROJECTIONS)}.")
    view = _PROJECTIONS[plane]

    node_values = edge_values = None
    if layers:
        da = load_layer(layers[0])
        edge_values = _edge_values(da, labels, str(ref))
        if edge_values is None:
            node_values = _node_values(da, labels, str(ref))
    cmap = _resolve_cmap(resolve_colormap(opts.get("cmap")))
    shown = node_values if edge_values is None else edge_values
    vmin, vmax = colour_limits(limits_source(layers, shown), opts, False) if shown is not None else (None, None)

    graph = create_network(
        {nm: tuple(coords[i]) for i, nm in enumerate(labels)},
        weights,
        labels=labels,
        threshold_percentile=float(opts.get("edge_percentile", 92.0)),
    )
    index = {nm: i for i, nm in enumerate(labels)}
    if node_values is not None:
        for nm in labels:
            graph.nodes[nm]["value"] = float(node_values[index[nm]])
    if edge_values is not None:
        for u, v, data in graph.edges(data=True):
            data["value"] = float(_np.fmax(edge_values[index[u], index[v]], edge_values[index[v], index[u]]))

    shaded = {"color": "auto", "cmap": cmap, "data_key": "value", "vmin": vmin, "vmax": vmax}
    node_kw = shaded if node_values is not None else {"color": resolve_color(opts.get("color", "palette.0"))}
    if edge_values is not None:
        edge_kw = shaded
    elif opts.get("edge_color") == "weight":
        from matplotlib.colors import LinearSegmentedColormap, to_rgb

        faint = 0.6 * _np.array(fig.get_facecolor()[:3]) + 0.4 * _np.array(to_rgb(resolve_color("base")))
        ramp = LinearSegmentedColormap.from_list("weight", [faint, resolve_color("ink")])
        edge_kw = {"color": "auto", "cmap": ramp, "data_key": "weight", "vmin": 0.0}
    else:
        edge_kw = {"color": resolve_color(opts.get("edge_color", "base"))}
    node_radius = float(opts.get("node_size", 2.5))
    plot_network_on_surface(
        graph,
        ax=ax,
        template="fsaverage",
        density="41k",
        view=view,
        color=resolve_color(opts.get("surface_color", "base")),
        surface_alpha=float(opts.get("surface_alpha", 0.12)),
        nodes=labels,
        node_radius=node_radius,
        node_resolution=32,
        show_edges=graph.number_of_edges() > 0,
        edge_radius=float(opts.get("edge_linewidth", 0.35)),
        edge_resolution=16,
        edge_segments=12,
        edge_trim=0.9 * node_radius,
        edge_scale={"weight": 3.0},
        edge_alpha=float(opts.get("edge_alpha", 1.0)),
        **{f"node_{k}": v for k, v in node_kw.items()},
        **{f"edge_{k}": v for k, v in edge_kw.items()},
    )
    if opts.get("labels"):
        size = float(opts.get("label_size", 4.0))
        for (x, y), nm in zip(view_coords(coords, view=view, hemi="lh"), labels, strict=True):
            ax.annotate(
                nm, (x, y), fontsize=size, ha="center", va="bottom", xytext=(0, size), textcoords="offset points", zorder=20
            )
    ax.axis("off")
    if opts.get("title"):
        ax.set_title(str(opts["title"]))


def _edge_values(da, labels: list[str], ref: str):
    """A per-edge layer as a matrix in the network's own node order, placed BY LABEL along both axes, or ``None`` when the layer has one value per node.

    A matrix whose two axes carry region labels (`node_i`, `node_j`) is reconciled with the network by name, as a per-node layer is; one without them is accepted only at the network's own square size.
    """
    import numpy as _np

    squeezed = da.squeeze()
    if squeezed.ndim != 2:
        return None
    values = _np.asarray(squeezed.values, dtype=float)
    names = [region_labels(squeezed[dim]) for dim in squeezed.dims]
    if None in names:
        if values.shape != (len(labels), len(labels)):
            raise ValueError(
                f"network panel: the layer supplies a {values.shape} matrix for a network of {len(labels)} nodes "
                "and carries no node-label coordinates to place it by."
            )
        return values
    index = {nm: i for i, nm in enumerate(labels)}
    for axis_names in names:
        check_placeable(axis_names, index, "network", ref)
    rows, cols = ([index[nm] for nm in axis_names] for axis_names in names)
    placed = _np.full((len(labels), len(labels)), _np.nan)
    placed[_np.ix_(rows, cols)] = values
    return placed


def spring_panel(fig, ax, ctx):
    """Masses on coil springs at the displacement the layers hold now — the built-in ``kind: spring``.

    One mass per entry along a layer's ``color`` dim (a node, a swept parameter, a seed), or one per layer without it; several layers add their masses side by side, so a spring and its damped sibling from two experiments hang in one panel. Colours follow the line fan over the same dim, a layer's ``style.color`` otherwise, so a mass and its trace beside it agree. The drawing is bsplot's :mod:`bsplot.mechanics`; the scale and the frame are fixed from the whole run, so a movie holds still while the masses move. A still draws the first sample.

    A spec declares the mounting as ``spring:`` (the `Springs` class). Unset, ``equilibrium`` is the experiment's own rest state (:func:`tvbo.report.plot.field.experiment_rest`) at each entry's swept parameters, for the variable the layer selected, so a loaded spring's shifted rest is computed, not typed; a model with no rest state draws none.
    """
    import numpy as _np
    from bsplot import mechanics

    opts = ctx.get("opts", {})
    arrangement = str(opts.get("arrangement") or "hanging")
    if arrangement not in ("hanging", "lying", "chain", "ring"):
        raise ValueError(f"spring panel: arrangement {arrangement!r} is not one of hanging, lying, chain, ring.")
    layers = ctx.get("layers") or []
    if not layers:
        raise ValueError("spring panel: bind a layer holding the displacement of each mass.")
    hues = iter(fan_colors(len(layers)))
    now, extent, colors, labels, masses, rests = [], [], [], [], [], []
    for layer in layers:
        whole = load_layer({**layer, "frame_pos": None})
        frame = load_frame(whole, layer)
        fan = layer.get("color")
        if fan:
            axis, fan_labels, shades = fan_entries(
                open_ds(layer["container"]), whole, fan, layer.get("cmap"), bool(layer.get("cmap_declared"))
            )
        else:
            axis, fan_labels, shades = (
                None,
                [layer["style"].get("label", "")],
                [resolve_color(layer["style"].get("color")) or next(hues)],
            )
        values = _np.asarray(whole.values, dtype=float)
        extent.extend([float(_np.nanmin(values)), float(_np.nanmax(values))])
        for i, shade in enumerate(shades):
            series, at = (whole.isel({axis: i}), frame.isel({axis: i})) if axis else (whole, frame)
            cell = {str(k): v.item() for k, v in series.coords.items() if v.ndim == 0}
            now.append(float(_np.asarray(at.values, dtype=float).ravel()[0]))
            colors.append(shade)
            if opts.get("labels"):
                value = series.coords[fan].item() if fan in series.coords else fan_labels[i]
                labels.append(str(opts.get("label_format") or "{}").format(value))
            if opts.get("mass"):
                masses.append(float(series.coords[opts["mass"]].item()))
            rests.append(
                opts["equilibrium"] if opts.get("equilibrium") is not None else _spring_rest(layer["container"], cell)
            )
    common = {
        "extent": extent,
        "masses": masses if opts.get("mass") else None,
        "colors": colors,
        "labels": labels if opts.get("labels") else None,
        "rule_color": resolve_color("base"),  # a rest mark is read against the motion, so it takes the secondary ink
    }
    if opts.get("stretch") is not None:
        common["stretch"] = float(opts["stretch"])
    if arrangement in ("hanging", "lying"):
        mechanics.springs(
            ax, now, orientation="vertical" if arrangement == "hanging" else "horizontal", equilibrium=rests, **common
        )
    elif arrangement == "chain":
        mechanics.chain(
            ax, now, walls=opts.get("walls", True) is not False, coupling_color=opts.get("coupling_color"), **common
        )
    else:
        mechanics.ring(
            ax,
            now,
            motion="radial" if opts.get("radial") else "tangential",
            coupling_color=opts.get("coupling_color"),
            **common,
        )


def _spring_rest(container: str, cell: dict):
    """Where the displacement of a spring panel's mass rests: the experiment's rest state for the variable *cell* selected (else `_spring_variable`), or ``None`` when the model has none or the container has no model or no readable sidecar."""
    from tvbo.report.plot import field

    try:
        variable = cell.get("variable") or _spring_variable(str(container))
        return field.experiment_rest(str(container), field.cell_key(cell))[str(variable)]
    except (ValueError, RuntimeError, KeyError, OSError):
        return None


@functools.lru_cache(maxsize=64)
def _spring_variable(container: str) -> str:
    """The state variable a spring's displacement is read as when its layer selects none: the first variable of interest of the model *container* was run with, else its first state variable. Cached, because a movie asks once per mass and frame."""
    from tvbo.report.plot import field

    model = field.dynamics_of(container)
    return next((n for n, sv in model.state_variables.items() if sv.variable_of_interest), next(iter(model.state_variables)))


def _node_values(da, labels: list[str], ref: str):
    """A layer's values in the network's own node order, placed BY LABEL.

    A container writes its node labels alongside its values, so the two orders are reconciled by name rather than trusted to agree. A layer that carries no labels is accepted only when it already has one value per node, which is the one case where position cannot be wrong.
    """
    import numpy as _np

    values = _np.asarray(da.values, dtype=float).squeeze()
    if values.ndim != 1:
        raise ValueError(
            f"network panel: expected one value per node, got shape {values.shape} over dims {tuple(da.dims)}. "
            "Add a `sel:` picking a single map, or animate the panel over the extra dimension."
        )
    names = region_labels(da)
    if names is None:
        if values.size != len(labels):
            raise ValueError(
                f"network panel: the layer supplies {values.size} values for a network of {len(labels)} nodes "
                "and carries no node-label coordinate to place them by."
            )
        return values
    index = {nm: i for i, nm in enumerate(labels)}
    check_placeable(names, index, "network", ref)
    placed = _np.full(len(labels), _np.nan)
    for nm, value in zip(names, values, strict=True):
        placed[index[nm]] = value
    return placed

"""What stands beside and between the rows of a panel: groups, trees, backdrops and connectors."""

from __future__ import annotations

import itertools

from tvbo.report.figures.containers import labels_along, load_layer, placed_by_index, refuse_repeated
from tvbo.report.figures.theme import resolve_color


def _rows_drawn(positions):
    """Where a heatmap's rows are drawn: at *positions*, or at 0, 1, … where those are names, which matplotlib places as categories."""
    import numpy as _np

    positions = _np.asarray(positions)
    return positions.astype(float) if _np.issubdtype(positions.dtype, _np.number) else _np.arange(float(len(positions)))


def row_tree(ax, labels, positions, tree: dict) -> None:
    """Draw a heatmap panel's ``row_tree`` beside its rows (see the ``RowTree`` class) — public API, imported by the emitted plot script.

    *labels* are the rows' labels in the order they are stored and *positions* where they are drawn; leaf ``k`` of the tree is the ``k``-th of the sorted labels, as :func:`tvbo.run.analysis.statistics.clusters.hierarchical_clustering` numbers them. Each merge is drawn as scipy's ``dendrogram`` lays it out, its leaves taken from scipy's spacing of ten onto the rows and its heights onto the panel's width, in the panel's own axes: x in axes fractions and y in data, so the tree follows the rows wherever the axis puts them and moves no limit.
    """
    import matplotlib as mpl
    import numpy as _np
    from matplotlib.collections import LineCollection
    from scipy.cluster.hierarchy import dendrogram

    drawn = dendrogram(_np.asarray(load_layer(tree["used"]).values, dtype=float), no_plot=True)
    named = _np.sort(_np.asarray(labels))  # leaf k is the k-th of the sorted labels
    if len(drawn["leaves"]) != len(named) or not _np.array_equal(named[drawn["leaves"]], _np.asarray(labels)):
        leaves = named[drawn["leaves"]].tolist() if len(drawn["leaves"]) == len(named) else drawn["leaves"]
        raise ValueError(
            f"panel {tree['panel']}: `row_tree` joins its leaves in the order {leaves}, and the heatmap's rows run {_np.asarray(labels).tolist()}. A tree beside rows in another order joins rows it did not cluster: put the matrix in the tree's leaf order in the analysis that clusters it."
        )
    rows = _rows_drawn(positions)
    y = _np.interp(drawn["icoord"], 10.0 * _np.arange(len(rows)) + 5.0, rows)
    depth = tree["pad"] + tree["fraction"] * _np.asarray(drawn["dcoord"]) / _np.max(drawn["dcoord"])
    x = -depth if tree["side"] == "left" else 1.0 + depth
    ax.add_collection(
        LineCollection(
            [_np.column_stack(merge) for merge in zip(x, y, strict=True)],
            colors=resolve_color(tree["color"] or "ink"),
            linewidths=tree["width"] or mpl.rcParams["axes.linewidth"],
            transform=ax.get_yaxis_transform(),
            clip_on=False,
        ),
        autolim=False,
    )


def row_groups(ax, labels, positions, groups: dict) -> None:
    """Draw a heatmap panel's ``row_groups`` beside its tick labels (see the ``RowGroups`` class) — public API, imported by the emitted plot script.

    *labels* and *positions* are :func:`row_tree`'s. A row is as tall as ``pcolormesh`` draws it, the distance between its neighbours' midpoints, so each group's line runs from a quarter of its first row inside that row's outer edge to a quarter of its last row inside that one's. The name stands outside the line, as far beyond its edge as a tick label stands from its tick. Both are drawn in the panel's axes as the tree is.
    """
    import matplotlib as mpl
    import numpy as _np
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy

    where = f"panel {groups['panel']}: `row_groups`"
    group_of = groups_by_label(groups["used"], where)
    labels = _np.asarray(labels).tolist()
    missing = [label for label in labels if label not in group_of]
    if missing:
        raise ValueError(
            f"{where} holds no group for the rows labelled {missing[:5]}{' …' if len(missing) > 5 else ''}; the groups are placed by label, so they must name every row's."
        )
    runs = group_runs([group_of[label] for label in labels], where)
    names, colours = group_marks(len(runs), groups, where)
    rows = _rows_drawn(positions)
    step = _np.gradient(rows) if len(rows) > 1 else _np.ones(1)
    outward = -1.0 if groups["side"] == "left" else 1.0
    x = 0.5 + outward * (0.5 + groups["pad"])
    width = groups["width"] or mpl.rcParams["axes.linewidth"]
    size = groups["label_size"] or mpl.rcParams["font.size"]
    away = width / 2 + mpl.rcParams["ytick.major.pad"]
    beside = offset_copy(ax.get_yaxis_transform(), fig=ax.figure, x=outward * away, units="points")
    inner_edge = "right" if outward < 0 else "left"  # the name's edge that faces its line
    for (_group, first, last), name, colour in zip(runs, names, colours, strict=True):
        ends = [rows[first] - step[first] / 4, rows[last] + step[last] / 4]
        ax.add_artist(
            Line2D(
                [x, x],
                ends,
                color=colour,
                linewidth=width,
                solid_capstyle="butt",
                transform=ax.get_yaxis_transform(),
                clip_on=False,
            )
        )
        if name is not None:
            ax.text(
                x,
                sum(ends) / 2,
                str(name),
                rotation=90,
                fontweight="bold",
                fontsize=size,
                color=colour,
                ha=inner_edge,
                va="center",
                transform=beside,
                clip_on=False,
            )


def backdrop(fig, entry: dict) -> None:
    """Print one of a figure's ``backdrops`` (see the ``Backdrop`` class) on its page, behind every panel — public API, imported by the emitted plot script.

    *entry* is its resolved form (:func:`_backdrops`). The tint is an image stretched over the rectangle, fading out toward the edge ``fade`` names so the page shows through there whatever its colour, or flat without one. It is an artist of the figure rather than of a panel, so a layout engine, which places the axes, leaves it out, and a trimmed save keeps it whole as it keeps every figure artist.
    """
    import numpy as _np
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
    from matplotlib.image import BboxImage
    from matplotlib.transforms import Bbox, TransformedBbox

    ramp = _np.linspace(0.0, 1.0, 256)
    shade = {"right": ramp[None, :], "left": ramp[None, ::-1], "top": ramp[:, None], "bottom": ramp[::-1, None]}.get(
        entry["fade"], _np.zeros((1, 1))
    )
    x0, y0, x1, y1 = entry["bounds"]
    tint = to_rgba(entry["color"])
    image = BboxImage(
        TransformedBbox(Bbox([[x0, y0], [x1, y1]]), fig.transFigure),
        cmap=LinearSegmentedColormap.from_list("backdrop", [tint, (*tint[:3], 0.0)]),
        norm=Normalize(0.0, 1.0),
        interpolation="bilinear",
        origin="lower",
        zorder=-1,  # below the axes, which stand at zero
    )
    image.set_data(shade)
    fig.add_artist(image)


def connector(fig, start_ax, end_ax, line: dict) -> None:
    """Draw one of a figure's ``connectors`` (see the ``Connector`` class) — public API, imported by the emitted plot script.

    *start_ax* and *end_ax* are the axes its ends stand on and *line* its entry (:func:`_connectors`). Every point keeps each coordinate in the frame it is stated in (:func:`_connector_point`): a waypoint's stated coordinate in the figure's fractions, its unset one in the frame of the point before. Each leg is a ``ConnectionPatch`` between two points, each in the frame blended from its two, so the line follows the panels wherever the layout puts them; only the last leg carries the head, and ``dot`` sets a marker of that diameter on the start.
    """
    import matplotlib as mpl
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch
    from matplotlib.transforms import blended_transform_factory

    points = [_connector_point(start_ax, line["start"], line["connector"])]
    for x, y in line["via"]:
        before_x, before_y = points[-1]
        points.append((before_x if x is None else (x, fig.transFigure), before_y if y is None else (y, fig.transFigure)))
    points.append(_connector_point(end_ax, line["end"], line["connector"]))
    style = {
        "color": line["color"],
        "linewidth": line["width"] or mpl.rcParams["axes.linewidth"],
        "capstyle": "round",  # two legs meet at a corner without a notch
        "shrinkA": 0.0,
        "shrinkB": 0.0,
    }
    legs = list(itertools.pairwise(points))
    for n, (((xa, frame_xa), (ya, frame_ya)), ((xb, frame_xb), (yb, frame_yb))) in enumerate(legs, start=1):
        fig.add_artist(
            ConnectionPatch(
                (xa, ya),
                (xb, yb),
                blended_transform_factory(frame_xa, frame_ya),
                blended_transform_factory(frame_xb, frame_yb),
                arrowstyle=line["head"] if n == len(legs) else "-",
                **style,
            )
        )
    if line["dot"]:
        (x0, frame_x0), (y0, frame_y0) = points[0]
        frame = blended_transform_factory(frame_x0, frame_y0)
        fig.add_artist(
            Line2D(
                [x0],
                [y0],
                transform=frame,
                marker="o",
                markersize=line["dot"],
                markeredgewidth=0.0,  # the dot is as wide as declared, with no edge around it
                color=line["color"],
                linestyle="none",
            )
        )


def _connector_point(ax, end: dict, connector: int) -> tuple:
    """Where a connector's *end* stands on *ax*, as ``((x, frame), (y, frame))``: a binding's point in *ax*'s data, read from the coordinates the end names on the one point the binding selects (:func:`load_layer`) and placed where the panel draws them (:func:`_drawn_at`), or the end's axes fractions in *ax*. A coordinate the point does not carry, or carries more than one value of, is refused, naming the connector."""
    if end["layer"] is None:
        return (end["x"], ax.transAxes), (end["y"], ax.transAxes)
    from tvbo.specify.sources.labelled import resolve_dim

    da = load_layer(end["layer"])
    point = []
    for channel, name in (("x", end["x"]), ("y", end["y"])):
        held = resolve_dim(da, str(name))
        if held not in da.coords:
            raise ValueError(
                f"connector {connector}: its end stands at the coordinate {name!r} of {end['layer']['output']!r}, which has none; its coordinates are {list(map(str, da.coords))}."
            )
        values = da.coords[held].values
        if values.size != 1:
            raise ValueError(
                f"connector {connector}: its end stands at the coordinate {name!r} of {end['layer']['output']!r}, which holds {values.size} values where a point holds one; select the point with `sel`."
            )
        point.append((_drawn_at(ax, channel, name, values.ravel()[0], end, connector), ax.transData))
    return tuple(point)


def _drawn_at(ax, channel: str, name: str, value, end: dict, connector: int) -> float:
    """Where *ax* draws the *value* of the coordinate *name* along its *channel* axis, ``x`` or ``y``: at the index of the cell holding it where the heatmap layer the end stands on (``heatmap``) places its cells by index (:func:`placed_by_index`, and every ``triangle``, whose ``gap`` slides one half along one axis), otherwise where the axis's units put it, a label at its category. A value no such cell holds is refused, naming the connector."""
    import numpy as _np

    from tvbo.specify.sources.labelled import resolve_dim

    layer = end["heatmap"]
    if layer is not None:
        da = load_layer(layer)
        cells = labels_along(da, resolve_dim(da, str(name)))
        if layer["triangle"] or placed_by_index(cells):
            held = value.item() if isinstance(value, _np.generic) else value
            if held not in cells:
                raise ValueError(
                    f"connector {connector}: its end stands at {name} = {held!r}, and no cell of the heatmap it stands on holds that value; its cells run {cells}."
                )
            slid = layer["triangle"] == {"x": "upper", "y": "lower"}[channel]
            return float(cells.index(held) + (end["gap"] if slid else 0))
    return float(getattr(ax, f"{channel}axis").convert_units(value))


def groups_by_label(used: dict, where: str) -> dict:
    """``{label: group}`` from the array of groups the resolved layer *used* reads, in the array's order, each entry labelled by its coordinate or, where it has none, by its position. An array of more than one dimension and one that holds a label twice are refused, naming *where*."""
    import numpy as _np

    da = load_layer(used)
    if da.ndim != 1:
        raise ValueError(
            f"{where}: the groups are one array along one axis, and {used['output']!r} has {da.ndim}: {', '.join(map(str, da.dims))}."
        )
    labels = labels_along(da, da.dims[0])
    refuse_repeated(labels, where)
    return dict(zip(labels, _np.asarray(da.values).tolist(), strict=True))


def group_runs(groups: list, where: str) -> list[tuple]:
    """Each group of *groups*, the group of every entry in the order they are drawn, as ``(group, first, last)``: the positions of its first and last entry, in the order the groups first appear. A group whose entries stand apart is refused, naming *where*, since one mark per group would then span another group's entries."""
    runs, first = [], 0
    for group, members in itertools.groupby(groups):
        last = first + len(list(members)) - 1
        if any(group == seen for seen, _, _ in runs):
            raise ValueError(
                f"{where}: group {group} stands in two places in the order the entries are drawn, so one mark for it would span another group's. Order the entries by group where they are computed."
            )
        runs.append((group, first, last))
        first = last + 1
    return runs


def group_marks(n: int, groups: dict, where: str) -> tuple[list, list]:
    """The name and the colour of each of *n* groups from the ``labels`` and ``colors`` *groups* declares: no name and ``ink`` where it declares none, and a list of another length refused, naming *where*."""
    for slot in ("labels", "colors"):
        stated = groups[slot]
        if stated and len(stated) != n:
            raise ValueError(
                f"{where}: {len(stated)} `{slot}` for {n} groups; declare one per group, in the order the groups first appear."
            )
    return groups["labels"] or [None] * n, [resolve_color(c) for c in groups["colors"] or ["ink"] * n]

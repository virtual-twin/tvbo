"""Marks a figure draws that bsplot has none for."""

from __future__ import annotations

from tvbo.report.figures.theme import fan_entries


def box_mark(ax, ds, da, layer: dict) -> None:
    """Draw a resolved ``box`` layer on *ax* — public API, imported by the emitted plot script.

    One box per category along the dimension the layer's ``x`` names, each at its category's label, over the finite values along every other dimension, by matplotlib's own quartile and 1.5 interquartile-range whisker rule. A ``color`` channel naming that dimension fills each box in its entry's colour (:func:`fan_entries`), and a colour that varies along another dimension is refused, since a box summarises its category; a layer ``color`` fills every box alike. Box, whiskers, caps, median and outliers are drawn in the theme's ink at the layer's ``linewidth`` option, or else at the theme's line width.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from tvbo.specify.sources.labelled import resolve_dim

    dim = resolve_dim(da, str(layer["x"]))
    if dim not in da.dims:
        raise ValueError(
            f"box layer {layer['output']!r}: x {layer['x']!r} names no dimension of its array (dims {list(da.dims)})."
        )
    labels = [str(v) for v in (da.coords[dim].values if dim in da.coords else range(da.sizes[dim]))]
    groups = [np.asarray(da.isel({dim: i}).values, dtype=float).ravel() for i in range(len(labels))]
    kw = dict(layer["style"])
    fill, alpha, label = kw.pop("color", None), kw.pop("alpha", None), kw.pop("label", None)
    fills = [fill] * len(labels)
    if layer["color"]:
        along, _labels, fills = fan_entries(ds, da, layer["color"], layer["cmap"], bool(layer.get("cmap_declared")))
        if along != dim:
            raise ValueError(
                f"box layer {layer['output']!r}: colour {layer['color']!r} varies along {along!r}, and a box summarises one category of {dim!r}; colour by {dim!r}."
            )
    ink, width = plt.rcParams["axes.edgecolor"], kw.pop("linewidth", plt.rcParams["lines.linewidth"])
    line = {"color": ink, "linewidth": width}
    drawn = ax.boxplot(
        [g[np.isfinite(g)] for g in groups],
        positions=np.arange(len(labels)),
        tick_labels=labels,
        patch_artist=True,
        boxprops={"edgecolor": ink, "linewidth": width},
        whiskerprops=line,
        capprops=line,
        medianprops=line,
        flierprops={"markeredgecolor": ink, "markeredgewidth": width},
        **({"label": label} if label else {}),
        **kw,
    )
    for patch, colour in zip(drawn["boxes"], fills, strict=True):
        patch.set_facecolor("none" if colour is None else colour)
        if alpha is not None:
            patch.set_alpha(alpha)


def outline_cells(ax, mesh, color, width=None, straight=False) -> None:
    """Trace the edge of the cells *mesh* paints on *ax*: the rim of a whole matrix, the stepped edge of a triangle, the border of any region its masked or non-finite cells leave.

    An edge is drawn wherever a painted cell meets an unpainted one or the border of the grid, so the line follows exactly the cells the reader sees, at the mesh's own cell corners. With *straight* the painted cells are one triangle and its outline is the three straight sides through the corners of its bounding cells, the diagonal drawn as one line rather than a staircase. *width* unset takes the axes' line weight. The line is not clipped, so the half of it outside the matrix is drawn too.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    corners = np.asarray(mesh.get_coordinates())
    values = mesh.get_array()
    painted = ~(np.ma.getmaskarray(values) | ~np.isfinite(np.ma.getdata(values).astype(float)))
    painted = painted.reshape(corners.shape[0] - 1, corners.shape[1] - 1)
    style = {
        "linewidth": plt.rcParams["axes.linewidth"] if width is None else float(width),
        "capstyle": "projecting",
        "zorder": mesh.get_zorder() + 0.5,
        "clip_on": False,
    }
    if straight:
        rows, cols = np.nonzero(painted)
        r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
        around = [((r0, c0), (r0, c0)), ((r0, c1), (r0, c1 + 1)), ((r1, c1), (r1 + 1, c1 + 1)), ((r1, c0), (r1 + 1, c0))]
        ax.add_patch(
            Polygon([corners[corner] for cell, corner in around if painted[cell]], fill=False, edgecolor=color, **style)
        )
        return
    rim = np.pad(painted, 1)
    rows, cols = np.nonzero(rim[1:, 1:-1] != rim[:-1, 1:-1])
    down_rows, down_cols = np.nonzero(rim[1:-1, 1:] != rim[1:-1, :-1])
    segments = np.concatenate(
        [
            np.stack([corners[rows, cols], corners[rows, cols + 1]], axis=1),
            np.stack([corners[down_rows, down_cols], corners[down_rows + 1, down_cols]], axis=1),
        ]
    )
    ax.add_collection(LineCollection(segments, colors=color, linewidths=style.pop("linewidth"), **style), autolim=False)

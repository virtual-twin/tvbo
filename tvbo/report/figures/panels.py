"""A panel as the figure script draws it: its layers, its facets and insets, its axes, and the space each takes."""

from __future__ import annotations

from pathlib import Path

from tvbo.report.figures.blocks import tick_count
from tvbo.report.figures.captions import panel_annotations, panel_title
from tvbo.report.figures.containers import (
    bound_container,
    equation_container,
    labels_along,
    load_layer,
    plain_sel,
    reading_containers,
    refuse_repeated,
)
from tvbo.report.figures.keys import key_entries, legend_kwargs
from tvbo.report.figures.layers import UsedOnly, default_label, groups_entry, is_shaded, resolve_layer
from tvbo.report.figures.plain import as_plain, enum_value, resolve_path
from tvbo.report.figures.rows import group_marks, group_runs, groups_by_label
from tvbo.report.figures.slots import (
    DRAWER_DIRECTIVES,
    KEY_ENTRY_DIRECTIVES,
    LEGEND_DIRECTIVES,
    POST_FORMAT_OPTS,
    axis_directives,
    panel_opts,
)
from tvbo.report.figures.surfaces import STRIP_MARKS
from tvbo.report.figures.theme import TYPE_SCALES, resolve_color
from tvbo.report.plot.capture import stated_options


def expand_bare_axes(fig, axes, pad: float = 0.004) -> list:
    """Grow each of *axes* until it meets a neighbour's ink, and return the ones moved.

    A layout engine sizes rows and columns uniformly and reserves each cell's margins for whichever panel in that row or column needs the most of them: ticks, tick labels, an axis label. A panel that draws none of that — a schematic, a chain diagram, a captured graph — is padded to match its neighbours and prints smaller than the slot it owns, which on a print figure is millimetres of a panel that had to fit in the first place.

    The rule is about ink rather than about cells: a panel expands in each direction until it reaches the *drawn* extent of the nearest panel that could collide with it, so it can never overlap anything and needs to know nothing about how the grid was divided. Nothing shrinks, and only space no one draws in is taken. Panels are grown one at a time against where the previous one now ends, so two panels sharing a gap cannot both claim it. The layout engine is switched off first, since it would recompute these positions away on the next draw.

    Opt-in per panel (``opts: {fill_cell: true}``): a panel whose position carries meaning — aligned with the one above it, or sized to match a sibling — must keep the position the engine gave it.
    """
    from matplotlib.transforms import Bbox

    fig.canvas.draw()  # the engine has to settle before its result can be read or replaced
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    boxes = {ax: ax.get_tightbbox(renderer).transformed(inverse) for ax in fig.axes}
    fig.set_layout_engine("none")

    moved = []
    for ax in axes:
        if hasattr(ax, "zaxis"):
            continue
        # The engine pinned this panel's axis labels at an offset measured for the box it is about to leave; only a panel that moves needs its labels placed again from scratch.
        ax.xaxis._autolabelpos = True
        ax.yaxis._autolabelpos = True
        here = ax.get_position()
        others = [box for other, box in boxes.items() if other is not ax]
        beside = [b for b in others if b.y1 > here.y0 and b.y0 < here.y1]
        stacked = [b for b in others if b.x1 > here.x0 and b.x0 < here.x1]
        # With nothing in the way the panel stops at the figure's own ink, not at its edge: growing past everything else would enlarge the figure rather than fill it, and the panel would hang below its neighbours' axis labels; a lone panel has no other ink, so its frame is the figure's.
        edge = Bbox.union(others) if others else Bbox.unit()
        # A neighbour is a limit as soon as its ink reaches past this panel's edge, even where it already overlaps the cell: a panel whose labels hang into this one's slot must stop it here rather than be stepped over.
        left = max([b.x1 for b in beside if b.x0 < here.x0], default=edge.x0) + pad
        right = min([b.x0 for b in beside if b.x1 > here.x1], default=edge.x1) - pad
        bottom = max([b.y1 for b in stacked if b.y0 < here.y0], default=edge.y0) + pad
        top = min([b.y0 for b in stacked if b.y1 > here.y1], default=edge.y1) - pad
        left, right = min(left, here.x0), max(right, here.x1)  # never shrink: the engine's box is the floor
        bottom, top = min(bottom, here.y0), max(top, here.y1)
        if right <= left or top <= bottom:
            continue  # hemmed in on both sides: the engine's own box is already the honest one
        ax.set_position([left, bottom, right - left, top - bottom])
        if ax.get_aspect() != "auto" and ax.get_images():
            ax.set_aspect("auto")  # a picture keeping its own aspect would re-shrink inside the box it was just given
        # A label is placed below the lowest tick box among the axes it is aligned with, and these axes draw no ticks but still carry them. Left in place, a panel grown to the figure floor drags its neighbours' axis labels down there with it.
        ax.set_xticks([])
        ax.set_yticks([])
        boxes[ax] = Bbox([[left, bottom], [right, top]])  # the next panel grows against where this one now ends
        moved.append(ax)

    _trim_to_content(fig, moved)
    return moved


def _trim_to_content(fig, moved: list) -> None:
    """Give back any side of a grown panel that reaches past everything the figure draws.

    A panel spanning several rows is handed the margin the bottom row keeps for its axis label, and a panel hanging past every label on the page is as wrong as one printed too small. The reference is measured only now, because clearing the grown panels' ticks lets their neighbours' axis labels rise back to where they belong, and a side is never given back so far that the panel leaves the cell it was dealt.
    """
    from matplotlib.transforms import Bbox

    rest = [ax for ax in fig.axes if ax not in set(moved)]
    if not moved or not rest:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    content = Bbox.union([ax.get_tightbbox(renderer).transformed(inverse) for ax in rest])
    for ax in moved:
        here = ax.get_position()
        mid_x, mid_y = (here.x0 + here.x1) / 2, (here.y0 + here.y1) / 2
        left = content.x0 if here.x0 < content.x0 < mid_x else here.x0
        right = content.x1 if mid_x < content.x1 < here.x1 else here.x1
        bottom = content.y0 if here.y0 < content.y0 < mid_y else here.y0
        top = content.y1 if mid_y < content.y1 < here.y1 else here.y1
        if right > left and top > bottom:
            ax.set_position([left, bottom, right - left, top - bottom])


def _refuse_table_extras(panel, key) -> None:
    """Refuse what a ``table`` panel's binding states beyond its one container.

    The rows name the outputs and the columns the labels, so a second layer, a layer's ``output``, ``sel`` or ``transform``, or a mark, encoding or style on it would be accepted and then ignored.
    """
    layers = list(getattr(panel, "layers", None) or [])
    if len(layers) != 1:
        raise ValueError(
            f"panel {key}: a table reads the outputs its rows name from one container, bound by one layer; it has {len(layers)}."
        )
    layer = layers[0]
    stated = [
        k for k in ("mark", "encoding", "style", "transform", "label", "triangle", "frame", "twin") if getattr(layer, k, None)
    ]
    stated += [f"used.{k}" for k in ("output", "sel", "transform") if getattr(layer.used, k, None)]
    if stated:
        raise ValueError(
            f"panel {key}: a table's layer names where its outputs are and nothing else, but states {', '.join(stated)}; the rows' formats name the outputs."
        )


def _group_axis(opts, axis: str) -> dict | None:
    """A categorical axis whose entries fall into named groups, from ``<axis>groups`` opts.

    A paper labels 47 task contrasts as seven families, not as 47 tick labels: one name per family, centred on its block, with a rule between blocks. The same shape recurs wherever a categorical axis has structure — ROIs by system, nodes by module, subjects by cohort — so it is an axis feature rather than something a bespoke panel redraws each time.

    ``bounds`` are the cumulative COUNTS at which each group ends, which is what makes the group sizes readable off the declaration and the last bound the axis length. Entry *i* of a categorical axis is drawn centred on coordinate *i*, so the boundary after count
    *n* lies half a unit below it — the rules and the label centres carry that shift, and a bound is therefore declared as "how many", never as a plotted coordinate.
    """
    spec = opts.get(f"{axis}groups")
    if not spec:
        return None
    spec = dict(spec) if isinstance(spec, dict) else {"bounds": spec}
    bounds = [float(b) for b in (spec.get("bounds") or [])]
    labels = [str(t) for t in (spec.get("labels") or [])]
    if not bounds:
        raise ValueError(f"`{axis}groups` needs `bounds:` — the cumulative index where each group ends.")
    if labels and len(labels) != len(bounds):
        raise ValueError(
            f"`{axis}groups` has {len(bounds)} bounds and {len(labels)} labels; a group is "
            "one bound and one name, so the two lists have to be parallel."
        )
    starts = [0.0] + bounds[:-1]
    edge = float(spec.get("edge_offset", -0.5))  # count -> plotted coordinate of the gap
    return {
        "axis": axis,
        "rules": [b + edge for b in bounds[:-1]],  # interior only: the last is the axis end
        "rule_kwargs": {"color": str(spec.get("color", "k")), "linewidth": float(spec.get("linewidth", 0.6))},
        "labels": [
            # Not strict on `labels`: it is optional, and the check above already rejects a partial list.
            {"text": t, "at": (s + e) / 2.0 + edge}
            for (s, e), t in zip(zip(starts, bounds, strict=True), labels, strict=False)
        ],
        "pad": float(spec.get("pad", 0.04)),
        "kwargs": {
            "ha": "right" if axis == "y" else "center",
            "va": "center" if axis == "y" else "top",
            **{k: spec[k] for k in ("rotation", "size", "color") if k in spec},
        },
    }


# Interior drawn by a callable or sub-axes rather than by the grammar.
_DRAWER_KINDS = {"custom", "surface", "volume", "network", "grid", "line3d", "spring", "table", "equation"}


# Kinds whose interior is a built-in callable, needing no `render:` and no code_modules.
_BUILTIN_PANELS = {"surface", "volume", "network", "colorbar", "legend", "spring", "table", "equation"}


# Kinds whose axes span what no frame moves (a mesh, a brain, a picture, a key), so a movie has no extent to pin on them.
FIXED_EXTENT_KINDS = {"surface", "volume", "network", "image", "colorbar", "legend"}


class _GridCell:
    """One cell of a ``grid`` panel: the shared ``cell:`` template with this cell's overrides.

    Shaped like a Panel so it resolves through :func:`resolve_drawable` — a grid cell must draw exactly as the same kind draws in a mosaic slot, and a second resolution path is how the two would drift apart. It carries the grid's ``placeholder``, so a cell whose data is missing falls back to the grid's label as a mosaic panel falls back to its own, and a cell drawn from data shows none.
    """

    opts_are_resolved = True
    """Its ``opts`` are the directives the template's and the cell's declared slots resolved to, not what anyone wrote."""

    def __init__(self, template, cell, layers, opts, placeholder):
        self.kind = getattr(cell, "kind", None) or getattr(template, "kind", None)
        self.render = getattr(cell, "render", None) or getattr(template, "render", None)
        self.path = getattr(cell, "path", None) or getattr(template, "path", None)
        self.label = getattr(cell, "label", None)
        self.layers = layers
        self.opts = opts
        self.annotations = getattr(cell, "annotations", None)
        self.legend = getattr(cell, "legend", None)
        self.placeholder = placeholder
        self.number = self.number_loc = self.insets = None


_GRID_GAP = 0.02
"""The gap between a grid's cells, across and down, as a fraction of the panel, where the grid declares no ``wspace`` or ``hspace``."""


def _grid_geometry(opts, n_cells, places=None, groups=()):
    """Cell boxes and label anchors of a ``grid``, in the host panel's axes fractions.

    Rows and columns are labelled ONCE, at the left and top, which is the whole reason a paper's composite panel is one lettered panel rather than n of them: declaring each cell as its own mosaic entry repeats the row name in every cell and renumbers panels the paper letters once. The label strips are reserved out of the drawable area (``left`` and ``top``), so the cells shrink to make room instead of being drawn over.

    A column header sits just above the cells rather than at the panel's own top: parked at a fixed fraction it would leave a dead band whenever ``top`` is opened up for something else, and stop reading as belonging to its column. ``between`` writes text in the gap BEFORE each cell, which is what turns a row of maps into a paper's decomposition equation ``y = a1 x psi_1 + a2 x psi_2 + ...``.

    An unset ``nrows`` holds every cell, so declaring only ``ncols`` wraps rather than drops. An explicit ``nrows`` still caps the grid — cropping the extras deliberately.
    ``bottom`` is ``top``'s counterpart and ``right`` is ``left``'s: cells that carry tick labels or a shared axis label need that strip reserved, or the labels are drawn outside the panel's own box — and on the right that is the panel next door.

    ``xlabel``/``ylabel`` name the quantity the cells SHARE, once, in the reserved strip — the same argument that makes row and column labels grid-level rather than per-cell, applied to the axes. They are what a paper prints under and beside such a block instead of repeating one axis title ten times, and they are inert as per-cell opts because a grid's own axes is turned off. ``ylabel_side: right`` puts the label opposite ``left``, which is where it belongs when the cells carry their ticks on the right. Both sit at the strip's OUTER edge, because the strip also holds the tick labels of the cells nearest it and an axis title anchored just outside the cells is drawn straight over them.

    Every fraction is of the HOST PANEL, cells included: a cell is ``cw - wspace`` wide, so a ``wspace`` approaching ``cw`` collapses the cells rather than merely separating them.

    *places* are the cells' ``(row, column)``, which a faceted grid's groups decide (:func:`_facets`); unset, the cells fill the rows in turn. *groups* are a faceted grid's groups as ``(first row, last row, name, colour)``, each name written in the left strip as a row label is, centred on its group's rows, bold and in its colour.
    """
    rows = list(opts.get("row_labels") or [])
    cols = list(opts.get("col_labels") or [])
    ncols = int(opts.get("ncols") or (1 + max(c for _, c in places) if places else n_cells) or 1)
    places = places or [divmod(n, ncols) for n in range(n_cells)]
    nrows = int(opts.get("nrows") or 1 + max((r for r, _ in places), default=0))
    wspace, hspace = float(opts.get("wspace", _GRID_GAP)), float(opts.get("hspace", _GRID_GAP))
    named = [group for group in groups if group[2] is not None]
    left = float(opts.get("left", 0.16 if rows or named else 0.0))
    right = float(opts.get("right", 0.0))
    top = float(opts.get("top", 0.10 if cols else 0.0))
    bottom = float(opts.get("bottom", 0.0))
    cw, ch = (1.0 - left - right) / ncols, (1.0 - top - bottom) / nrows

    boxes = []
    for r, c in places:
        if r >= nrows:
            break
        boxes.append([left + c * cw + wspace / 2, 1.0 - top - (r + 1) * ch + hspace / 2, cw - wspace, ch - hspace])

    def _text(text, x, y, **kw):
        kwargs = {"ha": "center", "va": "center", **kw}
        return {
            "text": str(text),
            "x": x,
            "y": y,
            "xycoords": "axes fraction",
            "layer": None,
            "arrow": None,
            "tail": None,
            "significance": None,
            "kwargs": kwargs,
        }

    labels = []
    _col_size = {"size": float(opts["col_label_size"])} if opts.get("col_label_size") else {}
    for c, text in enumerate(cols[:ncols]):
        labels.append(
            _text(text, left + (c + 0.5) * cw, 1.0 - top + float(opts.get("col_label_pad", 0.012)), va="bottom", **_col_size)
        )
    rotation = float(opts.get("row_label_rotation", 0.0))

    def _row_label(text, middle, **kw):
        return _text(
            text,
            left * (0.55 if rotation else 0.9),
            1.0 - top - middle * ch,
            ha="center" if rotation else "right",
            **({"rotation": rotation} if rotation else {}),
            **kw,
        )

    for r, text in enumerate(rows[:nrows]):
        labels.append(_row_label(text, r + 0.5))
    size = getattr(opts.get("groups"), "label_size", None)
    for first, last, name, colour in named:
        labels.append(
            _row_label(name, (first + last + 1) / 2, weight="bold", color=colour, **({"size": size} if size else {}))
        )
    for n, text in enumerate(list(opts.get("between") or [])[:n_cells]):
        if str(text).strip():
            r, c = places[n]
            labels.append(_text(text, left + c * cw, 1.0 - top - (r + 0.5) * ch))
    if opts.get("trailing"):
        r, c = places[n_cells - 1]
        labels.append(_text(opts["trailing"], min(left + (c + 1) * cw + wspace / 4, 0.99), 1.0 - top - (r + 0.5) * ch))
    if opts.get("xlabel"):
        labels.append(_text(opts["xlabel"], left + ncols * cw / 2, float(opts.get("xlabel_pad", 0.01)), va="bottom"))
    if opts.get("ylabel"):
        pad = float(opts.get("ylabel_pad", 0.01))
        on_right = str(opts.get("ylabel_side", "left")) == "right"
        labels.append(_text(opts["ylabel"], 1.0 - pad if on_right else pad, 1.0 - top - nrows * ch / 2, rotation=90))
    return boxes, labels


def _grid_cells(panel, key, base_dir, opts) -> tuple:
    """Resolve a ``grid`` panel into positioned cell drawables, its label annotations and the bands behind its groups.

    Cells come from ``cells:`` (one entry each, with its own layers), from the panel's ``layers:``, one cell per layer drawn by the shared ``cell:`` template, or, with ``facet``, from its one layer, one cell per label along that dimension, each drawing the layer at its label and titled by it (:func:`_facets`).

    An opt named ``row.<name>`` or ``col.<name>`` supplies ``<name>`` one value per row or column, which is how an option that belongs to the ROW — the same frames shown laterally and then medially — is declared once instead of repeated in every cell of it.
    """
    template = getattr(panel, "cell", None)
    template_opts = panel_opts(template) if template is not None else {}
    declared = list(getattr(panel, "cells", None) or [])
    layers = list(getattr(panel, "layers", None) or [])
    if declared and layers:
        raise ValueError(
            f"grid panel {key!r}: declare either `cells:` (a cell each, with its own "
            "layers) or `layers:` (one cell per layer, all drawn by `cell:`) — not both."
        )
    if not declared and not layers:
        raise ValueError(f"grid panel {key!r}: nothing to draw. Give it `layers:` (one cell each) or `cells:`.")
    if template is None and not declared:
        raise ValueError(
            f"grid panel {key!r}: `layers:` fills the grid with cells drawn by `cell:`, "
            "which declares what kind of cell they are; it is missing."
        )
    facet = opts.get("facet")
    if opts.get("groups") is not None and not facet:
        raise ValueError(f"grid panel {key!r}: `groups` orders the cells a `facet` draws, and this grid names no `facet`.")

    items, facets, places, groups = declared or layers, [], None, []
    if facet:
        faceted = _facets(panel, key, base_dir, opts)
        if faceted is None:
            return [], [], []
        facets, places, groups = faceted
        items = layers * len(facets)
    ncols = int(opts.get("ncols", len(items)) or 1)
    places = places or [divmod(n, ncols) for n in range(len(items))]
    row_opts = {k.split(".", 1)[1]: v for k, v in opts.items() if k.startswith("row.")}
    col_opts = {k.split(".", 1)[1]: v for k, v in opts.items() if k.startswith("col.")}
    cells = []
    for n, item in enumerate(items):
        r, c = places[n]
        merged = dict(template_opts)
        merged.update({k: v[min(r, len(v) - 1)] for k, v in row_opts.items() if len(v)})
        merged.update({k: v[min(c, len(v) - 1)] for k, v in col_opts.items() if len(v)})
        cell = item if declared else None
        merged.update(panel_opts(cell) if cell is not None else {})
        if facets:
            merged["title"] = str(facets[n])
        cell_layers = list(getattr(cell, "layers", None) or []) if declared else [item]
        cells.append(_GridCell(template, cell, cell_layers, merged, getattr(panel, "placeholder", None)))

    boxes, labels = _grid_geometry(opts, len(cells), places, groups)
    resolved = [
        dict(resolve_drawable(cell, f"{key}_cell{i}", base_dir), bounds=box)
        for i, (cell, box) in enumerate(zip(cells, boxes, strict=False))  # nrows crops: fewer boxes than cells is legal
    ]
    for entry, label in zip(resolved, facets, strict=False):
        entry["layers"][0]["sel"] = {**(entry["layers"][0]["sel"] or {}), facet: label}
    record = opts.get("groups")
    if getattr(record, "opacity", None) is None:
        return resolved, labels, []
    hspace = float(opts.get("hspace", _GRID_GAP))
    reach = hspace - (hspace / 2 if record.gap is None else record.gap)
    return resolved, labels, _group_bands(groups, boxes, places, record.opacity, reach)


def _facets(panel, key, base_dir, opts) -> tuple | None:
    """A faceted grid's cells, read when the script is generated, since they decide how many cells there are (see the ``Grid`` class's ``facet`` and the ``CellGroups`` class).

    Returns ``(labels, places, groups)``: the label of the layer each cell draws, in the order the cells are drawn; each cell's ``(row, column)``, each group starting a row and wrapping at ``ncols`` within itself, or held in one row where ``ncols`` is unset; and each group as ``(first row, last row, name, colour)``, the cells forming one group where the grid declares no ``groups``. The labels are read from the study's own containers, also while a kit binds its script to the ones its rules will write (:func:`reading_containers`). Returns ``None`` when a container is not on disk and the grid declares a ``placeholder``, which then is the panel; without one that is refused.
    """
    from tvbo.specify.sources.labelled import resolve_dim

    facet, template = opts["facet"], panel.cell
    declared, layers = list(getattr(panel, "cells", None) or []), list(getattr(panel, "layers", None) or [])
    if declared or len(layers) != 1:
        stated = f"{len(declared)} `cells:`" if declared else f"{len(layers)} layers"
        raise ValueError(f"grid panel {key!r}: `facet` draws a cell per label of one layer, and this grid declares {stated}.")
    if getattr(template, "title", None) is not None:
        raise ValueError(
            f"grid panel {key!r}: `facet` titles each cell by its label, and `cell:` declares a `title` the labels would replace."
        )
    (layer,) = layers
    if facet in (plain_sel(layer.used) or {}):
        raise ValueError(
            f"grid panel {key!r}: `facet` draws a cell per label of {facet!r}, and its layer already selects one."
        )
    record = opts.get("groups")
    where = f"grid panel {key!r}: `groups`"
    try:
        with reading_containers({}):  # the study's own containers: a kit's are written after its script is generated
            groups = groups_entry(record, base_dir) if record is not None else None
            da = load_layer(resolve_layer(layer, enum_value(template.kind), base_dir, planned=True))
            group_of = groups_by_label(groups["used"], where) if groups else None
    except FileNotFoundError as err:
        if getattr(panel, "placeholder", None):
            return None
        raise ValueError(f"grid panel {key!r}: `facet` reads its labels when the script is generated, and {err}") from err
    dim = resolve_dim(da, facet)
    if dim not in da.dims:
        raise ValueError(
            f"grid panel {key!r}: `facet` names {facet!r}, which is no axis of {layer.used.output!r}: {', '.join(map(str, da.dims))}."
        )
    labels = labels_along(da, dim)
    refuse_repeated(labels, f"grid panel {key!r}: `facet` {facet!r}")
    runs = [(None, 0, len(labels) - 1)]
    if group_of is not None:
        if set(group_of) != set(labels):
            raise ValueError(
                f"{where} places the labels {list(group_of)}, and the layer's {facet!r} runs over {labels}. A cell is drawn per label, so the groups must place every label of the layer and no other."
            )
        labels, runs = list(group_of), group_runs(list(group_of.values()), where)
    names, colours = group_marks(len(runs), groups, where) if groups else ([None], [None])
    ncols = int(opts.get("ncols") or max(last - first + 1 for _, first, last in runs))
    places, spans = [], []
    for (_group, first, last), name, colour in zip(runs, names, colours, strict=True):
        start = places[-1][0] + 1 if places else 0
        places += [(start + i // ncols, i % ncols) for i in range(last - first + 1)]
        spans.append((start, places[-1][0], name, colour))
    return labels, places, spans


def _group_bands(groups, boxes, places, opacity, reach) -> list:
    """The band of its colour behind each of a faceted grid's *groups*, as ``{bounds, color, opacity}`` in the host panel's axes fractions: across the panel, from the bottom of the group's last row of cells to *reach* above the top of its first (see the ``CellGroups`` class). A group ``nrows`` crops away has none."""
    bands = []
    for first, last, _name, colour in groups:
        own = [box for box, (r, _c) in zip(boxes, places, strict=False) if first <= r <= last]
        if own:
            bottom, top = min(b[1] for b in own), max(b[1] + b[3] for b in own) + reach
            bands.append({"bounds": [0.0, bottom, 1.0, top - bottom], "color": colour, "opacity": float(opacity)})
    return bands


def _inset_bounds(inset, key, i) -> list:
    """An inset's declared ``[x0, y0, w, h]``, which only a grid cell may leave unset."""
    bounds = [float(b) for b in (getattr(inset, "bounds", None) or [])]
    if len(bounds) != 4:
        raise ValueError(
            f"panel {key!r} inset {i}: `bounds:` must be [x0, y0, width, height] in host-axes "
            f"fractions, got {bounds or 'nothing'}. Only a `grid` cell may omit them — there "
            "the grid computes the position from the row and column the cell lands in."
        )
    return bounds


def _strip_entry(strip, base_dir) -> dict:
    """A panel's ``atlas_strip`` as its template entry: the recipe with its ``axis`` as plain text and ``positions``, the name of the emitted script's variable holding that axis's node positions."""
    axis = enum_value(strip.axis)
    return {**stated_options(strip), "axis": axis, "positions": f"_{axis}", "base_dir": str(base_dir)}


def _row_marks(panel, key, layers, opts, base_dir) -> dict:
    """A panel's ``row_tree`` and ``row_groups`` as template entries, ``None`` where it declares none, read when the script draws them (:func:`row_tree`, :func:`row_groups`). Both stand beside the rows of the panel's last layer, so a panel whose last layer is no heatmap is refused, as is a tree above or below the rows."""
    tree, groups = getattr(panel, "row_tree", None), getattr(panel, "row_groups", None)
    for slot, stated in (("row_tree", tree), ("row_groups", groups)):
        if stated is not None and (not layers or layers[-1]["mark"] != "heatmap"):
            raise ValueError(
                f"panel {key}: `{slot}` stands beside the rows of the panel's last layer, which only a heatmap layer draws; this panel's last layer is {layers[-1]['mark'] if layers else 'missing'!r}."
            )
    side = enum_value(getattr(tree, "side", None)) or "left"
    if side not in ("left", "right"):
        raise ValueError(f"panel {key}: `row_tree` stands on the `left` or `right` of the rows it joins, not {side!r}.")
    entries = {"row_tree": None, "row_groups": None}
    if tree is not None:
        entries["row_tree"] = {
            "panel": key,
            "used": resolve_layer(UsedOnly(tree.used), "cartesian", base_dir, planned=True),
            "side": side,
            "fraction": 0.2 if tree.fraction is None else tree.fraction,
            "pad": tree.pad or 0.0,
            "color": tree.color,
            "width": tree.width,
        }
    if groups is not None:
        entries["row_groups"] = {
            **groups_entry(groups, base_dir),
            "panel": key,
            "side": opts.get("ytick_side") or "left",
            "pad": 0.1 if groups.pad is None else groups.pad,
            "width": groups.width,
        }
    return entries


def resolve_drawable(panel, key, base_dir, animation=None, keyed: bool = False) -> dict:
    """Resolve one drawable — a mosaic Panel or an Inset — into its template entry.

    An inset is a panel in everything that draws, so both go through this one function and the template emits both from one partial. Splitting them would let an inset's heatmap, triangle gap or colourbar quietly diverge from the identical panel beside it.
    """
    kind = str(panel.kind)  # datamodel enum -> plain string (flavor-agnostic)
    opts = panel_opts(panel)
    if kind == "table":
        _refuse_table_extras(panel, key)
    elif getattr(panel, "table", None) is not None:
        raise ValueError(f"panel {key}: `table` sets what a `kind: table` panel prints, and this panel is a {kind!r} one.")
    if kind == "equation":
        opts["container"] = equation_container(panel, key, opts, base_dir)
    elif getattr(panel, "equation", None) is not None:
        raise ValueError(
            f"panel {key}: `equation` names the experiment a `kind: equation` panel typesets, and this panel is a {kind!r} one."
        )
    if opts.get("mesh_result") is not None:
        opts["mesh_result"] = bound_container(opts["mesh_result"], base_dir, "surface panel: the mesh")
    # A grid's `layers:` belong to its cells, so they are not also drawn on the host axes.
    cells, cell_labels, bands = _grid_cells(panel, key, base_dir, opts) if kind == "grid" else ([], [], [])
    layers = (
        []
        if kind == "grid"
        else [
            resolve_layer(layer, kind, base_dir, animation, planned=True) for layer in (getattr(panel, "layers", None) or [])
        ]
    )
    # A callable-drawn kind gets the whole opts dict; grammar panels read the axis subset.
    ctx = (
        {
            "layers": layers,
            "opts": opts,
            "key": key,
            "base_dir": str(base_dir),
            "path": resolve_path(getattr(panel, "path", None), base_dir),
            "source": getattr(panel, "source", None),
            "capture": stated_options(getattr(panel, "capture", None)) or None,
        }
        if kind == "custom" or kind in _BUILTIN_PANELS
        else None
    )
    # One colourbar per panel (not per layer — a split matrix is two layers, one scale), suppressed with `colorbar: false` where the paper prints none. It is slim by default: matplotlib's own default steals ~20% of a small panel's width. A heatmap is unreadable without its scale, so it carries one by default; a scatter shaded by a third quantity still reads as a scatter, and a row of them conventionally shares ONE bar, so that case opts in with `colorbar: true`.
    _mappable = any(is_shaded(layer) for layer in layers)
    _default_on = any(layer["mark"] == "heatmap" for layer in layers)
    colorbar = _mappable and bool(opts.get("colorbar", _default_on))
    colorbar_kwargs = {"fraction": opts.get("colorbar_fraction", 0.046), "pad": opts.get("colorbar_pad", 0.04)}
    # A scale drawn under its own x-axis, the way a scatter's third quantity is conventionally keyed.
    for name, kw in (("colorbar_orientation", "orientation"), ("colorbar_location", "location")):
        if opts.get(name):
            colorbar_kwargs[kw] = str(opts[name])
    if opts.get("colorbar_aspect"):
        colorbar_kwargs["aspect"] = float(opts["colorbar_aspect"])
    if opts.get("colorbar_shrink") is not None:
        colorbar_kwargs["shrink"] = float(opts["colorbar_shrink"])
    if opts.get("colorbar_extend"):
        colorbar_kwargs["extend"] = str(opts["colorbar_extend"])
    # Default the axis labels to the first layer's x-dim / output and the display it declares; opts override them.
    axopts = axis_directives(panel)
    axopts.update(key_entries(layers, key, axopts, keyed))
    # A DECLARED frame (the paper's own tick marks and ranges) is re-applied after the theme's axis rule has placed everything nobody declared, so intent written in the spec is never replaced by it. A custom panel's declared labels and legend go on then too, because its drawer gets no axis pass of its own and nothing else would apply them.
    post = {k: v for k, v in axopts.items() if k in POST_FORMAT_OPTS or (kind == "custom" and k in DRAWER_DIRECTIVES)}
    if kind in ("cartesian", "heatmap", "line3d") and layers:
        axopts.setdefault("xlabel", default_label(layers[0], "x"))
        axopts.setdefault("ylabel", default_label(layers[0], "y", layers[0]["output"]))
    if kind == "line3d" and layers:
        axopts.setdefault("zlabel", default_label(layers[0], "z"))
    twin = _twin_axis(panel, key, kind, layers, axopts)
    grid_lines = _panel_grid(panel, key, kind)
    type_scales = _panel_type_scales(panel, key, kind)
    placeholder = getattr(panel, "placeholder", None)
    # A built-in kind names no `render:` and falls back to the callable core registers.
    render = getattr(panel, "render", None) or (kind if kind in _BUILTIN_PANELS else None)
    path = resolve_path(getattr(panel, "path", None), base_dir)
    # Nothing to draw at all, not even a grid's cells: the placeholder IS the panel, not a fallback. Without this the guarded draw succeeds silently (no layer raises) and the slot renders as an empty 0-1 axes instead of the honest label.
    placeholder_only = bool(placeholder) and not (cells if kind == "grid" else draws(panel))
    source = getattr(panel, "source", None)
    # An image with a `source` is a build product the script renders before drawing it, from a source resolved as `path` is so the script runs from any directory; writing the script runs nothing.
    capture = (
        {
            "source": str(source),
            "spec": stated_options(getattr(panel, "capture", None)) or None,
            "base_dir": str(Path(base_dir).resolve()),
        }
        if kind == "image" and source and path
        else None
    )
    strip = getattr(panel, "atlas_strip", None)
    if strip and (not layers or layers[-1]["mark"] not in STRIP_MARKS):
        raise ValueError(
            f"panel {key}: `atlas_strip` is drawn beside the node axis of the panel's last layer, which only a {' or '.join(STRIP_MARKS)} layer places; this panel's last layer is {layers[-1]['mark'] if layers else 'missing'!r}."
        )
    return {
        "key": key,
        "kind": kind,
        "fill_cell": bool(opts.get("fill_cell")),
        "aspect": opts.get("aspect"),
        "drawer": kind in _DRAWER_KINDS,
        "title": panel_title(panel, key, base_dir),
        "path": path,
        "capture": capture,
        "render": render,
        "placeholder": placeholder,
        "placeholder_only": placeholder_only,
        "layers": layers,
        "colorbar": colorbar,
        "colorbar_kwargs": colorbar_kwargs,
        "colorbar_label": opts.get("colorbar_label"),
        "colorbar_outline_width": 0.5,
        # Ticks written out to this many decimals instead of a shared multiplier. A slim bar has nowhere to put an exponent, so a range like 1e-4 otherwise reads as "3, 0, -1" — the axis is then silently wrong by four orders of magnitude.
        "colorbar_decimals": opts.get("colorbar_decimals"),
        # A paper's colourbar tick set is declared intent exactly as `xticks` is, and often carries meaning of its own — the two end values of a deliberately narrow range.
        "colorbar_ticks": opts.get("colorbar_ticks"),
        "colorbar_tick_count": tick_count(opts.get("colorbar_tick_count"), opts.get("colorbar_ticks")),
        # Cells of blank band between two triangle layers, so the halves read as two quantities rather than one field (the paper's own `extra_diagonal`).
        "triangle_gap": int(opts.get("triangle_gap", 0) or 0),
        "atlas_strip": _strip_entry(strip, base_dir) if strip else None,
        **_row_marks(panel, key, layers, opts, base_dir),
        "bands": bands,
        "axopts": axopts,
        "post_axopts": {} if placeholder_only else post,
        "ctx": ctx,
        "annotations": panel_annotations(panel, base_dir) + cell_labels,
        "groups": [g for g in (_group_axis(opts, "x"), _group_axis(opts, "y")) if g],
        "number_loc": getattr(panel, "number_loc", None),
        "number": getattr(panel, "number", None),
        **({"twin": twin} if twin else {}),
        **({"grid_lines": grid_lines} if grid_lines else {}),
        **({"type_scales": type_scales} if type_scales else {}),
        "insets": cells
        + [  # a grid cell IS an inset; only who computes the bounds differs
            dict(resolve_drawable(inset, f"{key}_inset{i}", base_dir), bounds=_inset_bounds(inset, key, i))
            for i, inset in enumerate(getattr(panel, "insets", None) or [])
        ],
    }


_TWIN_SLOTS = {"label": "ylabel", "limits": "ylim", "ticks": "yticks", "scale": "yscale"}
"""Each `SecondAxis` attribute and the panel directive it is on the twin, so the twin is drawn by the pass that draws the panel's own axes."""


def _twin_axis(panel, key, kind, layers, axopts) -> dict | None:
    """A panel's second y axis as its template entry: the directives drawn on it, the colour of its labels and ticks, and the panel's legend as the keyword arguments of the one key drawn on the twin, which holds the marks of both axes and sits above them.

    ``None`` when no layer declares ``twin``. A ``twin_y`` no layer is drawn on, and a twin layer on any kind but ``cartesian``, are refused. The declared limits, ticks and scale are re-applied after the theme's axis rule, as a panel's are (``post``).
    """
    declared = getattr(panel, "twin_y", None)
    if not any(layer.get("twin") for layer in layers):
        if declared is not None:
            raise ValueError(
                f"panel {key}: `twin_y` describes a second axis no layer is drawn on; mark that layer `twin: true`."
            )
        return None
    if kind != "cartesian":
        raise ValueError(
            f"panel {key}: a `twin: true` layer is drawn on a second y axis, which only a `cartesian` panel has, not a {kind!r} one."
        )
    spec = as_plain(declared) or {}
    axopts_twin = {
        directive: ([float(v) for v in spec[slot]] if slot in ("limits", "ticks") else enum_value(spec[slot]))
        for slot, directive in _TWIN_SLOTS.items()
        if spec.get(slot) not in (None, [])
    }
    legend = {k: axopts.pop(k) for k in (*LEGEND_DIRECTIVES, *KEY_ENTRY_DIRECTIVES) if k in axopts}
    return {
        "axopts": axopts_twin,
        "post": {k: v for k, v in axopts_twin.items() if k in POST_FORMAT_OPTS},
        "color": resolve_color(spec.get("color")),
        "legend": legend_kwargs(legend) if legend.get("legend") else None,
        "entries": {k: legend[k] for k in KEY_ENTRY_DIRECTIVES if k in legend},
    }


_PANEL_GRID = {"horizontal": "y", "vertical": "x", "both": "both"}
"""The axis matplotlib grids for each of a panel's ``grid_lines``: horizontal lines stand at the y ticks."""


def _panel_grid(panel, key, kind) -> str | None:
    """The matplotlib axis a panel's declared ``grid_lines`` grids, ``"none"`` for a panel that clears the theme's grid, or None when it declares none.

    Only a panel with two data axes has ticks to stand grid lines at, so any other kind refuses the slot rather than accepting and ignoring it.
    """
    grid = getattr(panel, "grid_lines", None)
    if grid is None:
        return None
    if kind not in ("cartesian", "heatmap"):
        raise ValueError(
            f"panel {key}: `grid_lines` stands lines at the ticks of a `cartesian` or `heatmap` panel, not a {kind!r} one."
        )
    return _PANEL_GRID.get(enum_value(grid), "none")


def _panel_type_scales(panel, key, kind) -> dict:
    """A panel's own ``title_scale`` and ``legend_scale`` as the rcParams they size, each a multiple of the body size, read as the theme's own type scales are.

    A scale for text the panel does not print would be accepted and ignored, so a ``title_scale`` without a title and a ``legend_scale`` on a panel with no legend are refused.
    """
    has = {
        "title_scale": bool(getattr(panel, "title", None)),
        "legend_scale": bool(getattr(panel, "legend", None)) or kind == "legend",
    }
    out = {}
    for slot, printed in has.items():
        scale = getattr(panel, slot, None)
        if scale is None:
            continue
        if not printed:
            raise ValueError(
                f"panel {key}: `{slot}` sizes text this panel does not print; it declares no {slot.split('_')[0]}."
            )
        out.update(dict.fromkeys(TYPE_SCALES[slot], float(scale)))
    return out


def draws(panel) -> bool:
    """Whether *panel* declares something to draw, so that a `placeholder` stands in only where its data is missing."""
    declared = any(getattr(panel, slot, None) for slot in ("layers", "cells", "render", "path"))
    return declared or str(panel.kind) in _BUILTIN_PANELS

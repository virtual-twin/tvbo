"""Panels that are a block of text or a key: colour bars, legends, tables and equations, and the check that none covers another."""

from __future__ import annotations

import functools
import re

from tvbo.report.figures.containers import load_layer, on_disk, open_ds
from tvbo.report.figures.limits import spanned_limits
from tvbo.report.figures.theme import resolve_color, scale_colormap


def label_colorbar(cb, label: str) -> None:
    """Label the colour bar *cb* with *label*, a symbol of one or two characters set upright beside a vertical bar as journals set it, so ``V`` does not read as ``>``; a longer label runs along the bar."""
    if cb.orientation == "vertical" and len(label) <= 2:
        cb.ax.set_ylabel(label, rotation=0, ha="left", va="center")
    else:
        cb.set_label(label)


def colorbar_panel(fig, ax, ctx):
    """A colour scale occupying its own mosaic slot — the built-in ``kind: colorbar``.

    Panels that share one scale cannot each own the bar: attaching it to any one of them steals that panel's width and implies the scale is local to it. The paper puts it in an empty cell instead, and so does this.

    ``shrink`` is the bar's length as a fraction of its slot, centred in it, and ``extend`` ends it in an arrow where its scale is clipped.

    A spec declares all of this as ``colorbar:`` — the `Colorbar` class names and documents every attribute. This is the one panel that states its own scale: a bar attached to another panel keys the field beside it and is refused a ``colormap`` of its own. With a layer bound, an end the bar does not declare is read from the data by the rule the surface, volume and network kinds follow (:func:`colour_limits`): ``symmetric`` centres the scale on zero, ``percentile`` clips it, and without either it spans the data, so the bar cannot drift from what it describes. A bar in a ``share_color`` group is handed the group's scale, both ends and any ``colormap`` or ``center`` a member declares (:func:`shared_colour_limits`), and its own is one of the declarations it follows. ``center`` resolves exactly as the mesh resolves its own, so a bar keying centred heatmaps is the scale they were drawn on. ``decimals`` writes every tick number to that many places. ``ticklabels`` without ``ticks`` are spread evenly from the bar's lower end to its upper end, so ``[low, high]`` labels a quantity in arbitrary units at its two ends rather than with numbers that mean nothing; with ``ticks`` they name those ticks one to one, and lists of different lengths are refused, as is ``decimals`` beside them, since the labels replace the numbers it would write.

    Returns the bar's own axes, so a declared frame (ticks, formats, label padding) lands on the scale rather than on the blanked slot behind it.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as _np

    opts = ctx.get("opts", {})
    vmin, vmax = opts.get("vmin"), opts.get("vmax")
    layers = ctx.get("layers") or []
    if (vmin is None or vmax is None) and layers:
        vmin, vmax = spanned_limits(_np.asarray(load_layer(layers[0]).values, dtype=float), opts)

    vertical = str(opts.get("orientation", "vertical")) == "vertical"
    frac = float(opts.get("width", 0.22))
    length = float(opts.get("shrink", 0.64))
    start = (1.0 - length) / 2
    ax.axis("off")
    box = [0.0, start, frac, length] if vertical else [start, 0.0, length, frac]
    lo, hi = float(vmin if vmin is not None else 0.0), float(vmax if vmax is not None else 1.0)
    norm = mpl.colors.Normalize(vmin=lo, vmax=hi)
    mappable = mpl.cm.ScalarMappable(norm=norm, cmap=scale_colormap(opts.get("cmap"), lo, hi, opts.get("center")))
    decimals = opts.get("decimals")
    if decimals is not None and opts.get("ticklabels") is not None:
        raise ValueError(
            "colorbar panel: `decimals` writes the tick numbers and `ticklabels` replaces them with text; declare one of the two."
        )
    cb = fig.colorbar(
        mappable,
        cax=ax.inset_axes(box),
        orientation="vertical" if vertical else "horizontal",
        format=None if decimals is None else f"{{x:z.{int(decimals)}f}}",  # z: a tick that rounds to zero prints 0, not -0
        extend=str(opts.get("extend", "neither")),
    )
    theme = ctx.get("theme", {})
    cb.outline.set_linewidth(float(theme.get("axis_width", 0.6)))
    cb.outline.set_visible(bool(theme.get("colorbar_outline", True)))
    cb.ax.tick_params(direction=str(theme.get("tick_direction", "in")), labelsize=plt.rcParams["ytick.labelsize"])
    ticks, ticklabels = opts.get("ticks"), opts.get("ticklabels")
    count = tick_count(opts.get("tick_count"), ticks)
    if count:
        ticks = _np.linspace(lo, hi, count)
    if ticklabels is not None and ticks is None:
        ticks = _np.linspace(lo, hi, len(ticklabels))
    elif ticklabels is not None and len(ticklabels) != len(ticks):
        raise ValueError(
            f"colorbar panel: {len(ticklabels)} `ticklabels` for {len(ticks)} `ticks`; give one label per tick, or leave `ticks` unset to spread the labels evenly from the bar's lower end to its upper end."
        )
    if ticks is not None:
        cb.set_ticks([float(t) for t in ticks])
    if ticklabels is not None:
        cb.set_ticklabels([str(t) for t in ticklabels])
    if opts.get("label"):
        label_colorbar(cb, str(opts["label"]))
    return cb.ax


def tick_count(count, ticks) -> int | None:
    """A colour bar's declared ``tick_count``, checked: that many ticks run evenly from the bar's lower end to its upper end.

    Refused beside declared ``ticks``, which place the ticks a count would place, and below two, which span no range.
    """
    if count is None:
        return None
    if ticks is not None:
        raise ValueError("colorbar: `tick_count` spaces the ticks a declared `ticks` list places; declare one of the two.")
    if int(count) < 2:
        raise ValueError(
            f"colorbar: `tick_count` {count} spans no range; a counted bar needs at least 2 ticks, one at each end."
        )
    return int(count)


def legend_panel(fig, ax, ctx):
    """A free-standing key occupying its own mosaic slot — the built-in ``kind: legend``.

    A convention shared by several panels belongs to none of them; drawing it inside one both shrinks that panel and implies the convention is local to it. Papers put it in the grid's spare cell, which is what this kind is.

    The entries are parallel declared lists rather than one encoded string per entry, so each is a typed value the spec can validate: ``labels`` names them and ``colors`` / ``linestyles`` / ``markers`` / ``handles`` style them, each falling back to a sensible default when shorter than ``labels``. A colour may be a palette role or hue, resolved as every other colour is; a ``patch`` handle is a filled swatch, the sample a coloured area is keyed by.

    A key that names ``panels:`` instead takes its entries from their marks once every panel is drawn, by :func:`draw_key`, so its slot is only cleared here.

    A spec declares all of this as ``legend:`` — the same slot every other panel uses for its own key, because this panel IS one. The `Legend` class names and documents every attribute; here the entry lists are what it is for.

    The key takes no part in the layout (:func:`_out_of_layout`).
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    opts = ctx.get("opts", {})
    if opts.get("panels"):
        ax.axis("off")
        return
    labels = [str(t) for t in (opts.get("labels") or [])]
    if not labels:
        raise ValueError("legend panel: name the panels it keys in `panels:`, or its entries in `labels:`.")

    def _at(name, i, default):
        values = list(opts.get(name) or [])
        return values[i] if i < len(values) else default

    handles = []
    for i in range(len(labels)):
        color = resolve_color(str(_at("colors", i, "k")))
        handle = str(_at("handles", i, "line"))
        if handle == "patch":
            handles.append(Patch(facecolor=color, edgecolor="none"))
            continue
        if handle not in ("line", "marker"):
            raise ValueError(
                f"legend panel: entry {labels[i]!r} asks for a {handle!r} handle; a handle is `line`, `marker` or `patch`."
            )
        marker = _at("markers", i, "o" if handle == "marker" else None)
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                linestyle="none" if handle == "marker" else str(_at("linestyles", i, "-")),
                **({"marker": str(marker)} if marker else {}),
            )
        )
    ax.axis("off")
    draw_key(ax, handles, labels, opts)


def draw_key(ax, handles, labels, opts):
    """Draw a free-standing key of *handles* and *labels* in the slot *ax*, placed and titled by a ``kind: legend`` panel's *opts* — public API, imported by the emitted plot script."""
    extra = {k: opts[k] for k in ("ncols", "frameon") if opts.get(k) is not None}
    _out_of_layout(
        ax.legend(
            handles,
            labels,
            loc=str(opts.get("loc", "center")),
            title=opts.get("title"),
            handlelength=float(opts.get("handlelength", 2.2)),
            **extra,
        )
    )


def table_panel(fig, ax, ctx):
    """Numbers set as a table, every cell read from the panel's one bound container by label — the built-in ``kind: table``.

    A column is a label along the table's ``dimension`` and a row's ``format`` names the outputs it prints (:func:`_table_cell`), so a column reads its numbers at its own label wherever the container stores it, and nothing but labels and formats is typed into the spec. Each heading is filled in its column's colour and each column's body cells in its ``fill``, both resolved against the palette in force. The text takes the figure's body size times ``text_scale`` and the rules its axis width and ink. The heading row is one body row tall where its headings fit one and otherwise just tall enough to hold them; the row labels stand left of the panel unless ``row_label_width`` gives them that share of it.
    """
    import matplotlib.pyplot as plt

    opts = ctx["opts"]
    ds = open_ds(ctx["layers"][0]["container"])
    columns, rows = opts["columns"], opts["rows"]
    label_width = opts.get("row_label_width")
    if label_width is not None and not 0.0 < label_width < 1.0:
        raise ValueError(
            f"table: row_label_width {label_width} is not a share of the panel between 0 and 1; the columns take what the row labels leave."
        )
    background = plt.rcParams["axes.facecolor"]
    left = label_width or 0.0
    fills = [resolve_color(col.get("fill")) or "w" for col in columns]
    labels = [row["label"] for row in rows]
    ax.axis("off")
    table = ax.table(
        cellText=[[_table_cell(ds, row["format"], opts["dimension"], col["label"]) for col in columns] for row in rows],
        cellColours=[fills for _ in rows],
        rowLabels=None if label_width else labels,
        colLabels=[col.get("title") or col["label"] for col in columns],
        colColours=[resolve_color(col.get("color")) or background for col in columns],
        colWidths=[(1.0 - left) / len(columns)] * len(columns),
        cellLoc="center",
        bbox=[left, 0.0, 1.0 - left, 1.0],
    )
    for i, label in enumerate(labels if label_width else [], start=1):
        table.add_cell(i, -1, left, table[i, 0].get_height(), text=label, loc="left")
    if opts.get("corner"):
        width = table[1, -1].get_width()
        table.add_cell(0, -1, width, table[0, 0].get_height(), text=str(opts["corner"]), loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(plt.rcParams["font.size"] * opts.get("text_scale", 1.0))
    for cell in table.get_celld().values():
        cell.set_edgecolor(plt.rcParams["axes.edgecolor"])
        cell.set_linewidth(plt.rcParams["axes.linewidth"])
    _size_heading_when_drawn(ax, table, len(rows))
    return None


def _size_heading_when_drawn(ax, table, n_rows: int) -> None:
    """Size the heading row of *table* each time it is drawn, to the height the figure's layout has given the panel by then.

    A layout engine places the panels when the figure is drawn, after every panel is made, so the panel's final height is known only at draw time; the heading row is set to :func:`_heading_growth` body rows there, before the table scales its rows into the panel.
    """
    draw = table.draw

    def sized(renderer):
        cells = table.get_celld().items()
        body = [cell.get_height() for (row, _), cell in cells if row > 0]
        grow = _heading_growth(renderer, ax, table, n_rows)
        for (row, _), cell in cells:
            if row == 0 and body:
                cell.set_height(grow * body[0])
        draw(renderer)

    table.draw = sized


def _heading_growth(renderer, ax, table, n_rows: int) -> float:
    """How many body rows tall the heading row of *table* must be to hold its tallest heading, at least one.

    The heading needs its text's height plus one line of the table's type size as margin. Where that fits the body row a panel of ``n_rows + 1`` equal rows gives, the heading row is one row tall; otherwise it takes exactly what it needs and the body rows share the rest.
    """
    headings = [cell for (row, _), cell in table.get_celld().items() if row == 0]
    pad = renderer.points_to_pixels(max(cell.get_text().get_fontsize() for cell in headings))
    need = max(cell.get_text().get_window_extent(renderer).height for cell in headings) + pad
    height = ax.get_window_extent(renderer).height
    if need <= height / (n_rows + 1):
        return 1.0
    if need >= height:
        raise ValueError(
            f"table: the panel is {height * 72.0 / renderer.dpi:.0f} pt tall and its headings need {need * 72.0 / renderer.dpi:.0f} pt, leaving no room for the body rows; give the panel more height or the table a smaller `text_scale`."
        )
    return need * n_rows / (height - need)


def _table_cell(ds, fmt: str, dim: str, label) -> str:
    """One table cell: *fmt* with each named field replaced by that output of *ds* at *label* along *dim*.

    A field is an output's name, matched as a layer's ``output`` is (``{mean}`` finds ``observation__mean``), and carries the format spec written after it. A positional field (``{}``, ``{0}``) is refused, since it would print whatever stands at a position, and so is a field that is not one number at the column's label.
    """
    from tvbo.specify.sources.result_records import match_output
    from tvbo.specify.sources.selection import select_labeled

    def read(name):
        if not name:
            raise ValueError(
                f"table format {fmt!r}: a positional field names no output; a cell reads each number by the name of the output holding it, as in '{{mean:.3f}}'."
            )
        if dim not in ds.dims:
            raise KeyError(
                f"table: the bound container has no dimension {dim!r} for the columns to run along (dims {list(ds.dims)})."
            )
        if str(label) not in [str(v) for v in ds[dim].values]:
            raise KeyError(
                f"table column {label!r} is not a label along {dim!r}, which holds {[str(v) for v in ds[dim].values]}."
            )
        value = select_labeled(ds[match_output(ds.data_vars, name)], {dim: label})
        if value.size != 1:
            raise ValueError(
                f"table format {fmt!r}: output {name!r} holds {value.size} values at {dim}={label!r}, where a cell prints one; reduce it in the analysis."
            )
        return value.values.item()

    return fill_fields(fmt, read)


def fill_fields(text: str, read) -> str:
    """*text* with each format field replaced by ``read(name)`` written to the field's format spec, *name* empty for a positional field (``{}``, ``{0}``).

    The one reading of a format string every printed number takes, so a table cell, a panel annotation, a key entry and a caption sentence cannot parse the same field differently.
    """
    from string import Formatter

    parts = []
    for literal, name, spec, conversion in Formatter().parse(text):
        parts.append(literal)
        if name is None:
            continue
        value = read("" if not name or name.isdigit() else name)
        parts.append(format({"r": repr, "s": str, "a": ascii}[conversion](value) if conversion else value, spec))
    return "".join(parts)


def equation_panel(fig, ax, ctx):
    """The equations of the experiment a panel's ``equation.used`` names, one per line — the built-in ``kind: equation``.

    The lines are the experiment's equations as a network of its nodes, the coupling substituted for the input it feeds (:func:`_experiment_equations`), each set by matplotlib's mathtext at the figure's body size, as one block centred in the slot with its lines aligned left and left out of the layout (:func:`_out_of_layout`). The container is read when the panel is drawn, as a layer's is, so a kit's script, bound to the container the run will write, typesets the equations once the run has written them, and a result not on disk raises :class:`FileNotFoundError` for a declared ``placeholder`` to catch.
    """
    ax.axis("off")
    lines = [_mathtext(line) for line in _experiment_equations(ctx["opts"]["container"], bool(ctx["opts"].get("reorder")))]
    _out_of_layout(
        ax.text(0.5, 0.5, "\n".join(lines), ha="center", va="center", multialignment="left", transform=ax.transAxes)
    )


_BLOCK = "tvbo-slot-block"
"""The gid of a key or an equation drawn out of the layout (:func:`_out_of_layout`)."""


def _out_of_layout(block):
    """Leave *block*, the key of a legend panel or the equations of an equation panel, out of the layout, so a layout engine sizes its slot from the mosaic alone and a block larger than its slot cannot shrink the axes beside it.

    Such a block may spread into the margins around its slot, where a key taller than the axes beside it belongs. :func:`refuse_colliding_blocks` refuses one that runs into another panel or off the figure, and :func:`saved_kwargs` keeps it in a trimmed file.
    """
    block.set_in_layout(False)
    block.set_gid(_BLOCK)


def _printed_extents(ax, renderer) -> list:
    """What the panel *ax* prints, one box per piece in display units: its axes box and axes when they are drawn, and each artist it lays out. A box per piece, not their union, so a block standing in a gap between two of them, as an equation under a heading its neighbour carries above, is not taken for one inside the panel. Its insets and grid cells are axes of their own (:func:`~tvbo.report.plot.axis_rule.figure_axes`) and are left out here."""
    from matplotlib.axis import Axis
    from matplotlib.spines import Spine

    drawn = [
        a
        for a in ax.get_children()
        if a.get_visible()
        and a.get_in_layout()
        and a is not ax.patch
        and a not in ax.child_axes
        and not isinstance(a, (Axis, Spine))
    ]
    extents = [a.get_tightbbox(renderer) for a in drawn]
    if ax.axison:
        extents += [ax.bbox, ax.xaxis.get_tightbbox(renderer), ax.yaxis.get_tightbbox(renderer)]
    return [e for e in extents if e is not None and e.width > 0 and e.height > 0]  # an empty title measures as the null box


def _hosts(ax, parents) -> list:
    """*ax* and every axes it is drawn in, an inset or grid cell's *parents* entry naming the axes holding it, the panel of the mosaic last."""
    chain = [ax]
    while chain[-1] in parents:
        chain.append(parents[chain[-1]])
    return chain


def refuse_colliding_blocks(fig) -> None:
    """Refuse a key or an equation, drawn out of the layout (:func:`_out_of_layout`), that runs into another panel or off the figure — public API, called by the emitted plot script once the layout has run.

    What every panel, inset and grid cell prints (:func:`~tvbo.report.plot.axis_rule.figure_axes`) is read by :func:`_printed_extents`, and another block counts too. A block drawn in an inset or a grid cell stands inside the axes holding it, which do not count against it; a neighbouring cell does. The message names both panels of the mosaic, so the slot can be widened in the mosaic's ratios or the block shortened.
    """
    from tvbo.report.plot.axis_rule import figure_axes

    blocks = fig.findobj(lambda artist: artist.get_gid() == _BLOCK)
    if not blocks:
        return
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    axes = figure_axes(fig)
    parents = {child: ax for ax in axes for child in ax.child_axes}
    printed = [(ax, ax, extent) for ax in axes if ax.get_visible() for extent in _printed_extents(ax, renderer)]
    printed += [(block, block.axes, block.get_window_extent(renderer)) for block in blocks]
    for block in blocks:
        hosts = _hosts(block.axes, parents)
        extent = block.get_window_extent(renderer).padded(-1.0)  # the pixel a neighbour may share
        what = f"panel {hosts[-1].get_label()}: its {'key runs' if block is block.axes.get_legend() else 'equations run'}"
        if not fig.bbox.padded(1.0).contains(extent.x0, extent.y0) or not fig.bbox.padded(1.0).contains(extent.x1, extent.y1):
            raise ValueError(f"{what} off the figure; widen its slot in the mosaic's ratios or shorten what it prints.")
        for owner, ax, other in printed:
            if owner is not block and owner not in hosts and extent.overlaps(other):
                raise ValueError(
                    f"{what} into panel {_hosts(ax, parents)[-1].get_label()}; widen its slot in the mosaic's ratios or shorten what it prints."
                )


def saved_kwargs(fig, kwargs: dict) -> dict:
    """*kwargs* for ``savefig``, a trimmed save (``bbox_inches="tight"``) given the region that also holds every block drawn out of the layout (:func:`_out_of_layout`), which matplotlib's tight box leaves out — public API, called by the emitted plot script."""
    from matplotlib import rcParams
    from matplotlib.transforms import Bbox

    blocks = fig.findobj(lambda artist: artist.get_gid() == _BLOCK)
    if kwargs.get("bbox_inches") != "tight" or not blocks:
        return kwargs
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    to_inches = fig.dpi_scale_trans.inverted()
    region = Bbox.union([fig.get_tightbbox(renderer), *(b.get_window_extent(renderer).transformed(to_inches) for b in blocks)])
    rest = {k: v for k, v in kwargs.items() if k != "pad_inches"}
    return {**rest, "bbox_inches": region.padded(kwargs.get("pad_inches", rcParams["savefig.pad_inches"]))}


def flatten_alpha(path) -> None:
    """Rewrite the PNG or TIFF at *path* without its alpha channel, composited on white; another format stays as it is.

    Matplotlib writes RGBA even when nothing is transparent, and a uniformly opaque alpha channel becomes a soft mask in the embedding PDF that some viewers mishandle, painting the page and every page after it black.
    """
    from PIL import Image

    if not str(path).lower().endswith((".png", ".tif", ".tiff")):
        return
    with Image.open(path) as im:
        if im.mode not in ("RGBA", "LA", "PA"):
            return
        rgba = im.convert("RGBA")
        flat = Image.new("RGB", rgba.size, "white")
        flat.paste(rgba, mask=rgba.getchannel("A"))
        dpi = im.info.get("dpi")
    flat.save(path, **({"dpi": dpi} if dpi else {}))


@functools.cache
def _experiment_equations(container: str, reorder: bool = False) -> tuple[str, ...]:
    """The equations of the experiment whose result is *container* as a network of its nodes, as LaTeX, one line per state variable with each coupling substituted for the input it feeds, as written unless *reorder* (:func:`~tvbo.report.document.equations.network_equations_latex`).

    The experiment is rebuilt from the recipe its run froze beside the container (:func:`~tvbo.specify.sources.result_records.result_record`), from its dynamics, its network's couplings and the parameters its nodes set, which are all the equations read, so the network's own data need not be on disk. Read once per container, so a movie typesets them once.

    Raises:
        FileNotFoundError: The container is not on disk (:func:`on_disk`).
        ValueError: The container has no recipe or its recipe records no dynamics, as an analysis result's does (:func:`~tvbo.specify.sources.result_records.run_dynamics`).
    """
    from tvbo import SimulationExperiment
    from tvbo.report.document.equations import network_equations_latex
    from tvbo.specify.sources.result_records import result_record, run_dynamics

    recipe = {"dynamics": run_dynamics(str(on_disk(container)))}
    network = result_record(container).get("network") or {}
    if network.get("coupling"):
        nodes = [{"id": n["id"], "parameters": n["parameters"]} for n in network.get("nodes") or [] if n.get("parameters")]
        recipe["network"] = {"coupling": network["coupling"], **({"nodes": nodes} if nodes else {})}
    return tuple(network_equations_latex(SimulationExperiment.from_dict(recipe), reorder))


@functools.cache
def _mathtext(latex: str) -> str:
    r"""*latex*, a display equation of the report, as matplotlib text in math mode, refused with mathtext's own parse error when mathtext cannot set it.

    Mathtext sets an equation in text style, which shrinks a fraction's numerator and denominator, where the report's display sets a fraction standing in the equation itself at full size. A fraction outside every brace group is therefore written ``\dfrac``, so it reads as the report's does, and one inside a group (an exponent, a subscript, another fraction, a function's argument) keeps mathtext's smaller size. The check runs here rather than at the draw, because the draw happens when the figure is saved, outside the panel a ``placeholder`` guards, and fails there for the whole figure. The report typesets an equation written in branches as ``cases``, which mathtext has no command for.
    """
    from matplotlib.mathtext import MathTextParser

    depth, pieces = 0, []
    for piece in re.split(r"(\\frac\b|(?<!\\)[{}])", latex):
        depth += {"{": 1, "}": -1}.get(piece, 0)
        pieces.append(r"\dfrac" if piece == r"\frac" and depth == 0 else piece)
    text = f"${''.join(pieces)}$"
    try:
        MathTextParser("path").parse(text)
    except ValueError as err:
        raise ValueError(f"equation panel: matplotlib's mathtext cannot set {text}: {str(err).splitlines()[-1]}") from None
    return text

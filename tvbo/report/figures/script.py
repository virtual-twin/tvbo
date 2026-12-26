"""bsplot figure codegen adapter.

Resolves a declarative ``Figure`` (see ``schema/figure.yaml``) into a codegen context and renders the ``tvbo/report/figures/`` Mako tree into a self-contained, user-editable ``plot.py``. This is the figure sibling of the simulation adapters (``julia_model``, ``pyrates``, …): resolution lives here in Python, code *structure* lives in the Mako template.

``render_code(figure, base_dir)`` returns the script; ``render(...)`` emits and runs it — mirroring ``experiment.render`` / ``.run``.
"""

from __future__ import annotations

from pathlib import Path

from tvbo.generate.templates import lookup
from tvbo.report.figures.captions import letter_identity, mosaic_layout, panel_layout_order
from tvbo.report.figures.containers import network_layer
from tvbo.report.figures.keys import keyed_panels, share_groups, shared_colour_groups, shared_keys
from tvbo.report.figures.layers import (
    UsedOnly,
    label_units,
    resolve_layer,
)
from tvbo.report.figures.limits import shared_colour_limits
from tvbo.report.figures.marks import box_mark, outline_cells
from tvbo.report.figures.panels import FIXED_EXTENT_KINDS, resolve_drawable
from tvbo.report.figures.plain import enum_value
from tvbo.report.figures.rows import backdrop, connector, row_groups, row_tree
from tvbo.report.figures.theme import (
    letter_case,
    resolve_color,
    stated_theme,
    style_dpi,
    style_files,
    theme_rcparams,
    theme_spec,
    type_scales,
)
from tvbo.specify.records import keyed_items

_TEMPLATE = "tvbo-bsplot-figure.py.mako"


# --------------------------------------------------------------------------- network

# How much larger than the body font a panel letter is drawn when the figure does not say. Journals set panel letters well above the body size; matching the body size makes the letter read as another tick label.
_PANEL_NUMBER_SCALE = 1.6

# Panel-number placement per corner -> kwargs for the emitted `_panel_number`: an inside corner goes to bsplot.panels.add_panel_number, whose coord="axes" mode lands the label at (x_shift, 1.0 + y_shift) with ha/va hugging it just inside the spine; "outside" makes it the axes' left title.
_PANEL_NUM_LOC = {
    "upper left": {"x_shift": 0.02, "y_shift": -0.02, "ha": "left", "va": "top"},
    "upper right": {"x_shift": 0.98, "y_shift": -0.02, "ha": "right", "va": "top"},
    "lower left": {"x_shift": 0.02, "y_shift": -0.98, "ha": "left", "va": "bottom"},
    "lower right": {"x_shift": 0.98, "y_shift": -0.98, "ha": "right", "va": "bottom"},
    "outside upper left": {"outside": True},
}


# --------------------------------------------------------------------------- custom panels The ``custom`` escape hatch: a registered ``fn(fig, ax, ctx)`` draws a bespoke sub-panel the grammar can't (yet) express. ``ctx`` carries the resolved layers (container paths, transforms, selectors already resolved by ``build_context``) plus the panel's ``opts``, so a callable opens the container(s) itself and draws exactly what the paper needs. A study registers its own the same way it registers a transform.


def output_format(figure) -> str:
    """The file extension a figure's render writes, without the dot.

    An animated figure's output is its movie, so the animation's container replaces the still's format rather than sitting beside it — a figure written as both a png and a gif is two artefacts claiming to be one figure. Asked by ``figure_outputs`` and by the renderer, so the name they agree on is derived once.
    """
    animation = animation_slots(figure)
    if animation:
        return animation["format"]
    return str(theme_spec(figure).get("format") or "png").lstrip(".")


def _animated_sources(drawables) -> list:
    """``(container, output)`` of every layer whose data the frames advance through.

    Collected across panels, their insets and their grid cells, because the frame count is a property of the FIGURE: two panels reading different runs must not end up at different instants. A `static` layer is left out — it is the backdrop, and its length says nothing about how long the movie is. A `cursor` layer is measured: it marks the frame at its own coordinate, so its data bounds the frames like a moving layer's, and in a figure where the cursor is the only thing that moves it is what the frames advance through.
    """
    sources: list = []
    for drawable in drawables:
        for layer in drawable.get("layers") or []:
            if layer.get("frame") == "static":
                continue
            pair = [layer["container"], layer["output"]]
            if pair not in sources:
                sources.append(pair)
        sources.extend(pair for pair in _animated_sources(drawable.get("insets") or []) if pair not in sources)
    return sources


def _measured_panels(drawables) -> list:
    """Keys of the panels a movie draws ahead of its frames to pin their axes: those with a layer the frames may move, on axes whose extent follows the values drawn.

    Every other panel spans the same extent on every frame, so drawing it ahead only repeats work, and for a surface that work is the costliest draw in the figure.
    """
    return [
        d["key"]
        for d in drawables
        if d["kind"] not in FIXED_EXTENT_KINDS and any(layer.get("frame") != "static" for layer in d["layers"])
    ]


def animation_slots(figure) -> dict | None:
    """The figure's animation as the flat dict the template consumes, or ``None`` for a still."""
    spec = getattr(figure, "animation", None)
    if spec is None:
        return None
    fmt = str(getattr(spec, "format", None) or "gif").lstrip(".").lower()
    if fmt not in ("gif", "mp4"):
        raise ValueError(f"figure animation: format {fmt!r} is not one of gif, mp4.")
    frames = getattr(spec, "frames", None)
    still = getattr(spec, "still", None)
    return {
        "over": str(spec.over),
        "frames": int(frames) if frames is not None else None,
        "fps": int(getattr(spec, "fps", None) or 20),
        "format": fmt,
        "still": int(still) if still is not None else None,
        "window": _animation_window(getattr(spec, "window", None)),
    }


def _animation_window(window) -> list[float] | None:
    """``Animation.window`` as ``[start, end]`` floats, refusing anything that is not one ascending pair."""
    if not window:
        return None
    bounds = [float(v) for v in window]
    if len(bounds) != 2 or bounds[0] >= bounds[1]:
        raise ValueError(f"figure animation: window {bounds} must be one ascending pair [start, end].")
    return bounds


_SCATTER_EDGE_ALIASES = {"linewidth": "linewidths", "lw": "linewidths", "edgecolor": "edgecolors", "ec": "edgecolors"}
"""The other spellings matplotlib's ``scatter`` takes for its point outline's weight and colour."""


def _theme_reach(drawables, theme: dict) -> None:
    """Carry the theme's declared line weights and tick direction to the marks matplotlib does not take them from, in place, across panels, insets and grid cells.

    ``axis_width`` frames every colour bar, ``colorbar_outline`` draws or hides a standalone one's frame and ``tick_direction`` ticks it, ``line_width`` draws every panel rule that states no width of its own, and ``marker_edge_width`` and ``marker_edge_color`` outline every scatter point whose layer states no ``linewidths`` or ``edgecolors`` of its own; a scatter takes neither from the rcParams, and its layer's colour would otherwise colour the edge too. ``tick_format: shortest`` or ``repr``, which no rcParam states, becomes the tick format of every cartesian and heatmap axis that declares none of its own. A slot the theme leaves unset changes nothing, so each mark keeps what it is drawn with without a theme.
    """
    bar = {slot: theme[slot] for slot in ("axis_width", "colorbar_outline", "tick_direction") if theme.get(slot) is not None}
    rule_width = theme.get("line_width")
    edges = {}
    if theme.get("marker_edge_width") is not None:
        edges["linewidths"] = float(theme["marker_edge_width"])
    if theme.get("marker_edge_color") is not None:
        edges["edgecolors"] = resolve_color(theme["marker_edge_color"])
    for drawable in drawables:
        if theme.get("tick_format") in ("shortest", "repr") and drawable["kind"] in ("cartesian", "heatmap"):
            for opts in (drawable["axopts"], *([drawable["post_axopts"]] if not drawable.get("placeholder_only") else [])):
                opts.setdefault("xtick_format", theme["tick_format"])
                opts.setdefault("ytick_format", theme["tick_format"])
        if "axis_width" in bar:
            drawable["colorbar_outline_width"] = float(bar["axis_width"])
        if bar and drawable["kind"] == "colorbar" and drawable["ctx"] is not None:
            drawable["ctx"]["theme"] = bar
        for rule in ("axhline", "axvline", "axline"):
            if rule_width is not None and rule in drawable["axopts"]:
                widths = drawable["axopts"].get(f"{rule}_width") or [None] * len(drawable["axopts"][rule])
                drawable["axopts"][f"{rule}_width"] = [float(rule_width) if w is None else w for w in widths]
        for layer in drawable["layers"]:
            if edges and layer["mark"] == "scatter":
                own = {_SCATTER_EDGE_ALIASES.get(k, k) for k in layer["style"]}
                layer["style"].update({k: v for k, v in edges.items() if k not in own})
        _theme_reach(drawable["insets"], theme)


HELPERS = {
    helper.__name__: helper
    for helper in (backdrop, box_mark, connector, network_layer, outline_cells, row_groups, row_tree, shared_colour_limits)
}
"""The functions a script imports only where it calls them."""


def _script_helpers(drawables) -> list[str]:
    """Those of `HELPERS` that *drawables*, panels with their insets and grid cells, are drawn with."""
    found: set = set()
    for drawable in drawables:
        found |= {"shared_colour_limits"} if drawable.get("colour_group") is not None else set()
        for layer in drawable.get("layers") or []:
            found |= {"box_mark"} if layer["mark"] == "box" else set()
            found |= {"network_layer"} if layer.get("network") else set()
            found |= {"outline_cells"} if layer.get("outline") else set()
            found |= {"shared_colour_limits"} if layer.get("colour_group") is not None else set()
        found |= {name for name in ("row_tree", "row_groups") if drawable.get(name)}
        found |= set(_script_helpers(drawable.get("insets") or []))
    return sorted(found)


def _backdrops(figure) -> list[dict]:
    """Each of *figure*'s ``backdrops`` as the entry :func:`backdrop` prints: its ``bounds``, its tint resolved, ``surface`` when unset, and the edge it fades toward. Refused, naming the backdrop: ``bounds`` that are not four numbers between 0 and 1 with each upper corner past its lower one, and a colour matplotlib does not read."""
    from matplotlib.colors import is_color_like

    out = []
    for n, declared in enumerate(getattr(figure, "backdrops", None) or []):
        bounds = [float(v) for v in declared.bounds or []]
        if (
            len(bounds) != 4
            or not all(0.0 <= v <= 1.0 for v in bounds)
            or not (bounds[0] < bounds[2] and bounds[1] < bounds[3])
        ):
            raise ValueError(
                f"backdrop {n}: `bounds` {bounds} is no rectangle on the page; it is `[x0, y0, x1, y1]` in fractions of the figure, each between 0 and 1 and each upper corner past its lower one."
            )
        color = resolve_color(declared.color or "surface")
        if not is_color_like(color):
            raise ValueError(
                f"backdrop {n}: `color` {declared.color!r} is no colour; it is a palette role, a hue or any colour matplotlib reads."
            )
        out.append({"bounds": bounds, "color": color, "fade": enum_value(declared.fade)})
    return out


def _connectors(figure, panels, base_dir) -> list[dict]:
    """Each of *figure*'s ``connectors`` as the entry :func:`connector` draws: its ends (:func:`_connector_end`), its ``via`` points as ``[x, y]`` in figure fractions with ``None`` for a coordinate kept from the point before, and its line's colour, weight, head and dot. Refused, naming the connector: a waypoint stating neither coordinate and a head matplotlib does not know."""
    from matplotlib.patches import ArrowStyle

    drawables = {p["key"]: p for p in panels}
    out = []
    for n, declared in enumerate(getattr(figure, "connectors", None) or []):
        where = f"connector {n}"
        via = [[point.x, point.y] for point in declared.via or []]
        empty = next((i for i, (x, y) in enumerate(via) if x is None and y is None), None)
        if empty is not None:
            raise ValueError(
                f"{where}: `via` {empty} states neither `x` nor `y`, so it is the point before it and adds nothing."
            )
        head = declared.head or "-|>"
        try:
            ArrowStyle(head)
        except ValueError as err:
            raise ValueError(f"{where}: `head` {head!r} is no arrow style matplotlib knows ({err}).") from err
        out.append(
            {
                "connector": n,
                "start": _connector_end(declared.start, drawables, base_dir, where),
                "end": _connector_end(declared.end, drawables, base_dir, where),
                "via": via,
                "color": resolve_color(declared.color or "ink"),
                "width": declared.width,
                "head": head,
                "dot": declared.dot,
            }
        )
    return out


def _connector_end(end, drawables, base_dir, where) -> dict:
    """Where a connector's *end* stands, as ``{key, layer, x, y}``: ``key`` the drawable it stands on, a mosaic panel or a grid cell, which is marked ``anchor`` so the emitted script keeps its axes; with a binding, ``layer`` its point, resolved with the ``x`` and ``y`` conversions of the drawable's last layer, ``x`` and ``y`` the coordinates that layer encodes on those channels, ``heatmap`` that layer where it is a heatmap, whose cells place the point (:func:`_drawn_at`), and ``gap`` the panel's ``triangle_gap``; without one, ``layer`` ``None`` and ``x`` and ``y`` the axes fractions. An end on a cell of a grid that is its placeholder as a whole, as a faceted one is while its container is not on disk, stands on the grid's own axes, so the connector is left out with it. Refused, naming the connector *where*: a panel the figure does not have, a ``cell`` on a panel that is no grid or beyond its cells, an end stating a binding beside ``x`` or ``y``, neither, or only one of ``x`` and ``y``, and a binding on a drawable whose last layer encodes no ``x`` or no ``y``."""
    panel = drawables.get(end.panel)
    if panel is None:
        raise ValueError(f"{where}: there is no panel {end.panel!r} in the figure.")
    drawable, name = panel, f"panel {end.panel!r}"
    if end.cell is not None:
        if panel["kind"] != "grid":
            raise ValueError(
                f"{where}: `cell` {end.cell} names a cell of a grid, and {name} is no grid but a {panel['kind']!r} one."
            )
        if panel["placeholder_only"]:
            return {"key": panel["key"], "layer": None, "x": 0.5, "y": 0.5}
        cells = [d for d in panel["insets"] if d["key"].startswith(f"{panel['key']}_cell")]
        if not 0 <= end.cell < len(cells):
            raise ValueError(f"{where}: there is no cell {end.cell} of {name}, which draws {len(cells)} cells.")
        drawable, name = cells[end.cell], f"cell {end.cell} of {name}"
        drawable["anchor"] = True
    if end.used is None:
        if end.x is None and end.y is None:
            raise ValueError(f"{where}: its end on {name} states neither a binding nor `x` and `y`, so it stands nowhere.")
        if end.x is None or end.y is None:
            raise ValueError(f"{where}: an end in axes fractions needs both `x` and `y`, and its end on {name} states one.")
        return {"key": drawable["key"], "layer": None, "x": float(end.x), "y": float(end.y)}
    if end.x is not None or end.y is not None:
        raise ValueError(f"{where}: an end stands at a binding's point or at `x` and `y`, and its end on {name} states both.")
    layer = drawable["layers"][-1] if drawable["layers"] else None
    if layer is None or not (layer["x"] and layer["y"]):
        encodes = "draws no layer" if layer is None else f"has a last layer encoding `x` {layer['x']!r} and `y` {layer['y']!r}"
        raise ValueError(
            f"{where}: a bound end stands at the coordinates the last layer of {name} encodes as `x` and `y`, and {name} {encodes}."
        )
    point = resolve_layer(UsedOnly(end.used), "cartesian", base_dir, planned=True)
    point["display"] = {channel: shown for channel, shown in layer["display"].items() if channel in ("x", "y")}
    return {
        "key": drawable["key"],
        "layer": point,
        "x": layer["x"],
        "y": layer["y"],
        "heatmap": layer if layer["mark"] == "heatmap" else None,
        "gap": drawable["triangle_gap"],
    }


def build_context(figure, base_dir, outfile: str) -> dict:
    """Resolve a ``Figure`` into the template context (all IO paths + names resolved), with the figure's palette in force while the panels resolve, so a role a layer names becomes a colour here."""
    from tvbo.report.plot import axis_rule as _axis_rule
    from tvbo.report.plot import palette as _palette_mod

    base_dir = Path(base_dir)
    theme = theme_spec(figure, base_dir)
    _palette_mod.use({k: v for k, v in theme.items() if k in _palette_mod.FIELDS})
    animation = animation_slots(figure)
    keys = keyed_panels(figure)
    keyed = {source for sources in keys.values() for source in sources}
    panels = [
        resolve_drawable(panel, key, base_dir, animation, keyed=key in keyed)
        for key, panel in keyed_items(figure.panels, "panels")
    ]
    _theme_reach(panels, theme)
    label_units(panels, theme.get("unit_format"), base_dir)
    colour_groups = shared_colour_groups(figure, panels)
    connectors = _connectors(figure, panels, base_dir)
    backdrops = _backdrops(figure)
    if figure.layout:
        layout = mosaic_layout(str(figure.layout).replace("/", "\n"))  # bsplot mosaics split rows on newline
    else:
        # One row of the declared keys. A multi-character key has to go out as a token row: concatenated it would read as one cell per character.
        names = [str(p["key"]) for p in panels] or ["a"]
        layout = [names] if any(len(k) > 1 for k in names) else "".join(names)
    fmt = theme.get("panel_number_format") or "{}"
    fig_loc = theme.get("panel_number_loc")  # unset -> keep bsplot's own default placement
    font_size = theme.get("font_size")
    letter_scale = theme.get("panel_number_scale") or _PANEL_NUMBER_SCALE
    number_size = getattr(figure, "panel_number_size", None) or (font_size * letter_scale if font_size else None)
    offset = [float(v) for v in (theme.get("panel_number_offset") or [])]
    reading = {key: n for n, key in enumerate(panel_layout_order(figure))}
    seen: set[str] = set()
    for p in sorted(panels, key=lambda p: reading.get(p["key"], len(reading))):
        override = p.pop("number", None)  # overrides the mosaic key; "false" drops the letter (many cells, one paper panel)
        ident = letter_identity(override, p["key"], seen)
        if ident is None:
            p["letter"] = None
            p["number_kwargs"] = {}
            continue
        p["letter"] = fmt.format(letter_case(ident, theme.get("panel_number_case")))
        place = {"option": "numbers"}  # label is given verbatim, no int->letter conversion
        if theme.get("panel_number_weight"):
            place["fontweight"] = theme["panel_number_weight"]
        loc = p["number_loc"] or fig_loc
        if loc:  # only override placement when a corner was asked for
            # loc is a Corner enum whose str() is the corner text in both datamodel flavors.
            place.update(_PANEL_NUM_LOC.get(str(loc), _PANEL_NUM_LOC["upper left"]))
        if number_size:
            place["fontsize"] = number_size
        if offset and not place.get("outside"):  # an outside letter's place is measured from its panel
            place["x_shift"] = place.get("x_shift", 0.0) + offset[0]
            place["y_shift"] = place.get("y_shift", 0.0) + offset[1]
        p["number_kwargs"] = place  # resolved here; the template just splats it

    # bsplot.figure.subplots kwargs, resolved here so the template just splats them.
    themed = any(stated_theme(getattr(figure, source, None)) for source in ("_study_theme", "theme"))
    style_entries = style_files(figure, base_dir, theme.get("style"), themed)
    if not style_entries and (theme.get("spine_offset") or theme.get("spine_trim")):
        theme.setdefault("spines", "open")  # a closed box has no spine to stand off or to trim
    dpi = theme.get("dpi") or style_dpi(style_entries)
    subplots_kwargs = {"layout": layout, "dpi": dpi}
    width, height = getattr(figure, "width", None), getattr(figure, "height", None)
    if width and height:  # physical size in mm -> inches
        subplots_kwargs["figsize"] = (width / 25.4, height / 25.4)
    for key in ("height_ratios", "width_ratios"):
        ratios = list(getattr(figure, key, None) or [])
        if ratios:
            subplots_kwargs[key] = ratios

    # fig.savefig kwargs, resolved here so the template just splats them. Trimming re-crops to content, so it is what makes a saved figure's aspect drift from the declared w×h.
    savefig_kwargs = {"dpi": dpi}
    rcparams = theme_rcparams(theme)
    if theme.get("trim_margins") is not False:
        savefig_kwargs["bbox_inches"] = "tight"
        if theme.get("pad") is not None:
            savefig_kwargs["pad_inches"] = float(theme["pad"])
    else:
        # matplotlib reads `bbox_inches=None` as "use rcParams['savefig.bbox']", which the stylesheet sets to "tight" — so the declared `trim_margins: false` only takes effect if the rcParam itself is cleared.
        rcparams["savefig.bbox"] = None

    rule = {slot: theme[slot] for slot in _axis_rule.SLOTS if theme.get(slot) is not None}

    shared = {axis: share_groups(figure, axis) for axis in ("x", "y")}

    return {
        "name": figure.name or "figure",
        "animation": animation,
        "animated_sources": _animated_sources(panels) if animation else [],
        "measured_panels": _measured_panels(panels) if animation else [],
        "still_outfile": str(Path(outfile).with_suffix(".png")) if animation and animation["still"] is not None else None,
        # A movie rebuilds the mosaic per frame, so the emitted script keeps the arguments that made it.
        "mosaic_kwargs": {"mosaic": layout, **{k: v for k, v in subplots_kwargs.items() if k.endswith("_ratios")}},
        "shared_scales": shared,
        "colour_groups": colour_groups,
        "connectors": connectors,
        "backdrops": backdrops,
        "style": style_entries,
        "palette": {k: v for k, v in theme.items() if k in _palette_mod.FIELDS},
        "outfile": outfile,
        "panels": panels,
        "keys": shared_keys(keys, panels),
        "HELPERS": HELPERS,
        "helpers": _script_helpers(panels) + (["connector"] if connectors else []) + (["backdrop"] if backdrops else []),
        "subplots_kwargs": subplots_kwargs,
        "layout_engine": theme.get("layout_engine"),
        "spine_rcparams": rcparams,
        "dpi": dpi,
        "font_size": font_size,
        "type_scales": type_scales(theme),
        "rule": rule,
        "colorbar_outline": theme.get("colorbar_outline"),
        "exponent_as_power": theme.get("exponent_as_power")
        is not False,  # a panel's `sci` axis is typeset unless the theme says otherwise
        "transparent": bool(theme.get("transparent")),
        "panel_numbers": theme.get("panel_numbers") is not False,
        "savefig_kwargs": savefig_kwargs,
        # study-shipped custom panels/transforms register when plot.py imports these
        "code_modules": [str(m) for m in (getattr(figure, "code_modules", None) or [])],
    }


def render_code(figure, base_dir=".", outfile="figure.png") -> str:
    """Render the ``Figure`` into a self-contained ``plot.py`` string."""
    ctx = build_context(figure, base_dir, outfile)
    return lookup.get_template(_TEMPLATE).render(**ctx)


def render(figure, base_dir=".", outfile="figure.png", script_path=None):
    """Render and run the figure. Writes the script to *script_path* if given.

    The script runs in this process, so the matplotlib settings it makes are undone when it returns: a study's figures render one after another, and each starts from the settings it would find run alone.
    """
    import matplotlib

    namespace: dict = {}
    with matplotlib.rc_context():
        code = render_code(figure, base_dir, outfile)
        if script_path:
            Path(script_path).write_text(code, encoding="utf-8")
        exec(compile(code, script_path or "<figure>", "exec"), namespace)
        return namespace["main"]()


# --------------------------------------------------------------------------- captions

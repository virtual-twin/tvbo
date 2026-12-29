"""What a panel, an axis and a mark may declare, and the options a kind of panel reads."""

from __future__ import annotations

from tvbo.report.figures.plain import arg_dict, as_plain, enum_value
from tvbo.report.figures.theme import resolve_color, resolve_colormap, resolve_colors


def style_kwargs(style) -> dict:
    """Resolve a layer/panel Style into matplotlib kwargs, colours included."""
    if style is None:
        return {}
    kw: dict = {}
    if getattr(style, "color", None):
        kw["color"] = style.color
    if getattr(style, "opacity", None) is not None:
        kw["alpha"] = style.opacity
    kw.update(arg_dict(getattr(style, "opts", None)))
    return resolve_colors(kw)


def heatmap_kwargs(style) -> dict:
    """Resolve a Style into pcolormesh kwargs: the colormap, opacity and raw opts.

    A field's colour scale is part of what it shows (a diverging map centred on zero for a correlation matrix), so ``Style.colormap`` and explicit ``vmin``/``vmax`` opts route here. ``Style.color`` — a line colour — is not a mesh property and is dropped.

    ``center`` pins the map's neutral colour to a value and truncates the map to the half-range the data reaches, keeping the limits the data's own: a unit of change is the same colour distance either side of the centre, and the bar shows no colour the field never takes.
    """
    if style is None:
        return {}
    kw: dict = {}
    if getattr(style, "colormap", None):
        kw["cmap"] = style.colormap
    if getattr(style, "opacity", None) is not None:
        kw["alpha"] = style.opacity
    kw.update(arg_dict(getattr(style, "opts", None)))
    if kw.get("cmap") is not None:
        kw["cmap"] = resolve_colormap(kw["cmap"])
    return resolve_colors(kw)


_AXIS_SLOTS = (
    "xlabel",
    "ylabel",
    "zlabel",
    "title",
    "xlabel_pad",
    "ylabel_pad",
    "zlabel_pad",
    "xlabel_side",
    "ylabel_side",
    "xlim",
    "ylim",
    "zlim",
    "xscale",
    "yscale",
    "aspect",
    "box_aspect",
    "invert_x",
    "invert_y",
    "invert_z",
    "frame",
    "hide_yaxis",
)
"""What a panel's axes say, how far they run and what shape they are drawn in — declared outright, beside the tick family. Each is named as the renderer's own directive, so the slot and the thing it sets are one word."""


_AXIS_ENUMS = frozenset({"xlabel_side", "ylabel_side", "xscale", "yscale"})


_AXIS_LIMITS = frozenset({"xlim", "ylim", "zlim"})


_TICK_SLOTS = (
    "tick_size",
    "xtick_size",
    "ytick_size",
    "tick_length",
    "tick_prune",
    "nbins",
    "xticks",
    "yticks",
    "xticklabels",
    "yticklabels",
    "hide_xticklabels",
    "hide_yticklabels",
    "xtick_rotation",
    "ytick_rotation",
    "xtick_format",
    "ytick_format",
    "xtick_side",
    "ytick_side",
)
"""The tick directives a panel declares outright. Named exactly as the theme's own, so a figure-wide default and a panel's override are the same word."""


_TICK_ENUMS = frozenset({"tick_prune", "xtick_format", "ytick_format", "xtick_side", "ytick_side"})


_PANEL_SLOTS = ("fill_cell", "triangle_gap")
"""Directives belonging to no family: one panel's answer to a layout question, declared on the panel itself."""


_FLAT_SLOTS = (*_TICK_SLOTS, *_AXIS_SLOTS, *_PANEL_SLOTS)
"""Every directive a panel declares as a plain value rather than inside an object. One loop resolves them all; the two sets below say which need converting on the way."""


_SLOT_ENUMS = _AXIS_ENUMS | _TICK_ENUMS


_SLOT_FLOATS = _AXIS_LIMITS | {"xticks", "yticks"}


_SLOT_TEXTS = frozenset({"xticklabels", "yticklabels"})


_RULE_DECOR = ("color", "width", "dash", "label", "above")


_REGION_DECOR = ("color", "fill", "opacity", "width", "dash")


_RULE_DIRECTIVES = tuple(f"{k}{s}" for k in ("axhline", "axvline", "axline") for s in ("", *(f"_{d}" for d in _RULE_DECOR)))


_REGION_DIRECTIVES = ("region", *(f"region_{d}" for d in _REGION_DECOR))


LEGEND_DIRECTIVES = (
    "legend",
    "legend_frame",
    "legend_columns",
    "legend_title",
    "legend_handle_length",
    "legend_order",
)


KEY_ENTRY_DIRECTIVES = ("legend_order", "key_markers")
"""The directives that shape the key's entries rather than its placement, read by the template's ``_key_entries``: the labels the legend's ``order`` keys first, and, gathered from the layers, the labels keyed by their marker alone."""


DRAWER_DIRECTIVES = (*LEGEND_DIRECTIVES, "xlabel", "ylabel", "xlabel_pad", "ylabel_pad")
"""What a custom panel declares about its axes that only the template can honour: its drawer owns the interior and gets no axis pass, so the labels and the legend go on once it has drawn."""


_CAMERA_DIRECTIVES = ("elev", "azim", "zoom")


# The flat directives a grammar panel's axes are drawn from — the backend-independent set the template applies uniformly. Every one now has a declared slot behind it; the names survive as the renderer's own vocabulary, which is where the spec's words stop and matplotlib's begin.
_AXIS_OPTS = {
    *_AXIS_SLOTS,
    *_TICK_SLOTS,
    *_RULE_DIRECTIVES,
    *_REGION_DIRECTIVES,
    *LEGEND_DIRECTIVES,
    *_CAMERA_DIRECTIVES,
}


_RESHAPED_OPTS = {
    "axhline": "rules: [{orientation: horizontal, at: <value>}]",
    "axvline": "rules: [{orientation: vertical, at: <value>}]",
    "axline": "rules: [{orientation: diagonal, at: [<slope>, <intercept>]}]",
    "axhline_color": "the `color` of the rule it belongs to",
    "axvline_color": "the `color` of the rule it belongs to",
    "axline_color": "the `color` of the rule it belongs to",
    "region": "regions: [{bounds: [x0, x1, y0, y1]}]",
    "region_color": "the `color` of the region it belongs to",
    "elev": "camera: {elevation: <deg>}",
    "azim": "camera: {azimuth: <deg>}",
    "zoom": "camera: {zoom: <factor>}",
    "legend": "legend: <corner>, or legend: {loc: <corner>, frame: <bool>, columns: <n>} — a panel slot either way",
    "legend_loc": "legend: {loc: <corner>}",
}
"""The retirements that changed a spec's SHAPE rather than a name, so there is no attribute to point at and the replacement is spelled out. Every retirement that IS a rename is derived by :func:`retired_options`.

Kept as a lookup rather than dropped silently: a retired option would otherwise be carried into the emitted script as an unknown keyword and surface as a matplotlib TypeError with nothing pointing back at the spec that wrote it.
"""


# Axis directives re-applied once the theme's axis rule has run. The whole tick family plus the frame the panel declared: what a paper prints ranges and tick marks for is intent, and no rule may quietly replace it.
POST_FORMAT_OPTS = {
    *_TICK_SLOTS,
    "xlabel_side",  # re-applied beside the tick side, which also moves the label and would win alone
    "ylabel_side",
    "xlim",
    "ylim",
    "zlim",
    "xscale",
    "yscale",
    "aspect",
    "box_aspect",
    "frame",
}


_KIND_SLOTS = ("surface", "volume", "network", "grid", "colorbar", "spring", "table", "equation")
"""The panel slots that carry a whole kind's options as one object. Ordered, so what a panel resolves to does not depend on the order its slots happen to be declared in."""


SCALE_ATTRS = ("colormap", "vmin", "vmax", "symmetric", "percentile")
"""What a `ColorScale` answers, spliced into each kind below exactly as `is_a ColorScale` splices it in the schema."""


_KIND_ATTRS = {
    "surface": (
        *SCALE_ATTRS,
        "connectome",
        "used",
        "mesh",
        "mesh_format",
        "template",
        "density",
        "hemi",
        "view",
        "atlas",
        "surface_atlas",
        "mask",
        "geometry",
        "color",
        "shading",
        "markers",
        "marker_size",
        "missing_color",
        "edge_color",
        "edge_width",
    ),
    "volume": (
        *SCALE_ATTRS,
        "atlas",
        "image",
        "view",
        "intensity_projection",
        "outline_color",
        "outline_width",
        "under_color",
    ),
    "network": (
        *SCALE_ATTRS,
        "connectome",
        "projection",
        "labels",
        "label_size",
        "surface_color",
        "surface_alpha",
        "color",
        "node_size",
        "edge_color",
        "edge_alpha",
        "edge_width",
        "edge_percentile",
    ),
    "spring": ("arrangement", "equilibrium", "mass", "labels", "label_format", "walls", "radial", "stretch", "coupling_color"),
    "grid": (
        "ncols",
        "nrows",
        "left",
        "right",
        "top",
        "bottom",
        "wspace",
        "hspace",
        "col_labels",
        "row_labels",
        "col_label_size",
        "col_label_pad",
        "row_label_rotation",
        "between",
        "trailing",
        "facet",
        "groups",
    ),
    "colorbar": (
        *SCALE_ATTRS,
        "center",
        "show",
        "label",
        "ticks",
        "tick_count",
        "ticklabels",
        "decimals",
        "fraction",
        "pad",
        "aspect",
        "orientation",
        "location",
        "width",
        "shrink",
        "extend",
    ),
    "table": ("dimension", "columns", "rows", "corner", "row_label_width", "text_scale"),
    "equation": ("used", "reorder"),
    "legend": (
        "show",
        "loc",
        "frame",
        "columns",
        "title",
        "panels",
        "labels",
        "colors",
        "linestyles",
        "markers",
        "handles",
        "handle_length",
        "order",
    ),
}
"""Every attribute of the object each built-in kind's loose options became, in the schema's own words. The one list per kind: what a panel may declare, what the drawing code is handed, and what the retired spelling was are all read off it below."""


_KIND_RENAMES = {
    "surface": {
        "connectome": "network",
        "used": "mesh_result",
        "colormap": "cmap",
        "edge_color": "edgecolor",
        "edge_width": "edge_linewidth",
    },
    "volume": {"image": "volume", "colormap": "cmap"},
    "network": {
        "connectome": "network",
        "colormap": "cmap",
        "edge_width": "edge_linewidth",
    },
    "grid": {},
    "spring": {},
    "table": {},
    "equation": {"used": "container"},
    "colorbar": {
        "show": "colorbar",
        **{
            a: f"colorbar_{a}"
            for a in (
                "label",
                "ticks",
                "tick_count",
                "ticklabels",
                "decimals",
                "fraction",
                "pad",
                "aspect",
                "orientation",
                "location",
                "shrink",
                "extend",
            )
        },
    },
    "legend": {"handle_length": "handlelength", "columns": "ncols", "frame": "frameon"},
}
"""Only where a drawer spells an attribute differently from the spec. Everything absent here keeps the word the spec uses, which is most of them."""


def _directives(kind: str, renames: dict) -> dict:
    """One kind's attributes mapped to the names its drawing code reads."""
    return {attr: renames.get(attr, attr) for attr in _KIND_ATTRS[kind]}


_KIND_DIRECTIVES = {kind: _directives(kind, _KIND_RENAMES[kind]) for kind in _KIND_ATTRS}


# The standalone `kind: colorbar` panel IS the bar, so its drawer reads the unprefixed names. Same object and same words in the spec; only where they land differs.
COLORBAR_PANEL_DIRECTIVES = _directives("colorbar", {"colormap": "cmap"})


# What the drawing code reads for a panel OF that kind, which is where the standalone bar parts company with an attached one.
_KIND_SPELLING = {**_KIND_DIRECTIVES, "colorbar": COLORBAR_PANEL_DIRECTIVES}


RETIRED_BY_KIND = {kind: {v: a for a, v in spelling.items()} for kind, spelling in _KIND_SPELLING.items()}
"""Each kind's retired option, and the attribute that replaced it. Derived, so a kind's vocabulary is stated once and the refusal cannot fall behind it. Per kind because `color`, `cmap` and `labels` are still perfectly good keywords for a `custom` callable and must not be refused there."""


HEMISPHERES = {"left": "lh", "right": "rh", "both": "both"}
"""The schema's hemisphere vocabulary in the surface backend's spelling. One vocabulary in the spec, whatever each backend calls it."""


def retired_options(kind: str = "") -> dict[str, tuple[str, str]]:
    """Every panel option of *kind* that is a declared slot now, mapped to the ``(slot, attribute)`` that replaced it.

    An empty ``slot`` means the option became a slot of the panel itself. This is the single statement of the renaming half of the retirement: :func:`panel_opts` refuses from it and ``scripts/migrate_panel_marks.py`` rewrites from it, so what a spec is converted into is exactly what the renderer will accept. The retirements that are a change of SHAPE rather than of name — a rule, a region, a viewpoint — are ``_RESHAPED_OPTS``, because there is no attribute to point at.
    """
    return {
        **{name: ("", name) for name in _FLAT_SLOTS},
        **{
            option: ("colorbar", attr)
            for attr, option in _KIND_DIRECTIVES["colorbar"].items()
            if option.startswith("colorbar")  # only the `colorbar_*` spellings; a bare `vmin` is a good keyword anywhere else
        },
        **{option: (kind, attr) for option, attr in RETIRED_BY_KIND.get(kind, {}).items()},
    }


def _declared_kind(panel) -> dict:
    """A panel's kind object — its surface, volume, graph, tiling or colour bar — as the flat directives its drawer reads.

    One object per kind rather than loose options, so the three mutually exclusive places a mesh comes from sit together with the settings that apply only to each, and so a misspelt attribute is a validation error instead of a default nobody was told about.
    """
    out: dict = {}
    kind = enum_value(getattr(panel, "kind", None))
    for slot in _KIND_SLOTS:
        obj = getattr(panel, slot, None)
        if obj is None:
            continue
        renames = COLORBAR_PANEL_DIRECTIVES if (slot == "colorbar" and kind == "colorbar") else _KIND_DIRECTIVES[slot]
        items = obj.items() if isinstance(obj, dict) else vars(obj).items()
        if slot == "colorbar" and kind != "colorbar":
            stated = [a for a in SCALE_ATTRS if dict(items).get(a) is not None]
            if stated:
                raise ValueError(
                    f"panel colorbar: {', '.join(stated)} names a colour scale, and a bar attached to a panel keys the "
                    f"field beside it rather than a scale of its own — state it on that layer's `style: {{opts: {{vmin: …, vmax: …}}}}`, or use a "
                    f"standalone `kind: colorbar` panel, which does carry its own."
                )
        for attr, raw in items:
            if attr.startswith("_") or raw is None:
                continue
            if isinstance(raw, (list, tuple)):
                if not raw:
                    continue  # a multivalued slot nobody declared arrives as [], which is not a declaration of nothing
                value = [as_plain(v) for v in raw]
            elif isinstance(raw, (bool, int, float)):
                value = raw
            elif attr == "used":
                value = as_plain(raw)  # a binding: _resolve_drawable finds its container, knowing the study
            elif attr == "groups":
                value = raw  # kept whole: its binding's `sel` resolves only from the record (_groups_entry)
            else:
                value = enum_value(raw)  # an enum member, whichever of the two loaders produced it
            out[renames.get(attr, attr)] = HEMISPHERES.get(value, value) if attr == "hemi" else value
    if out.get("cmap") is not None:
        out["cmap"] = resolve_colormap(out["cmap"])
    return resolve_colors(out)


# What each kind's own options were before they became one object, per kind, because most of these words — `color`, `labels`, `cmap`, `width` — are still perfectly good keywords for a `custom` callable and must not be refused there.
def panel_opts(panel) -> dict:
    """Resolve ``Panel.opts`` (Argument dict) into a plain ``{name: value}`` dict, refusing the retired spellings.

    The refusal is for what a person wrote. A grid cell arrives with its directives already resolved out of the slots the template and the cell declared, so it says so and is passed through — checking a machine-built dict against the retired names would reject the very spelling the resolution produces.
    """
    opts = arg_dict(getattr(panel, "opts", None))
    kind = enum_value(getattr(panel, "kind", None)) or ""
    renamed = {
        option: f"{slot}: {{{attr}: <value>}}" if slot else f"{attr}: <value> as a panel slot, not an option"
        for option, (slot, attr) in retired_options(kind).items()
    }
    replaced = {**_RESHAPED_OPTS, **renamed}
    retired = [] if getattr(panel, "opts_are_resolved", False) else [k for k in opts if k in replaced]
    if retired:
        lines = "\n  ".join(f"{k}: → {replaced[k]}" for k in sorted(retired))
        raise ValueError(f"panel opts {', '.join(sorted(retired))} are declared objects now, not options:\n  {lines}")
    return {**opts, **_declared_marks(panel)}


def _per_mark(marks: list, prefix: str, decor: tuple) -> dict:
    """One entry per mark for each decoration any of them states, keyed ``<prefix>_<attribute>``.

    Parallel lists rather than one value, so two marks of a family keep the different colours they were given instead of the last one winning for both. A decoration none of them states is left out entirely, so the renderer's own default stands.
    """
    out = {}
    for attr in decor:
        given = [m.get(attr) for m in marks]
        if any(v is not None for v in given):
            out[f"{prefix}_{attr}"] = [resolve_color(v) if attr == "color" and v is not None else v for v in given]
    return out


def _declared_marks(panel) -> dict:
    """A panel's declared axes, ticks, legend, rules, regions and camera as the directives the renderer draws them with.

    The spec states them outright — a rule carries the colour it is drawn in, so the two cannot be given apart; a label, a limit and a scale are slots the schema declares rather than strings in a free-form bag — and this is the one place that shape meets the flat directives the drawing code takes.

    Rules and regions come out as parallel lists, one entry per mark, a horizontal or vertical rule at several values being as many marks of which the first alone carries its label, so two rules of the same orientation keep the different colours they were given rather than the last one winning for both.

    A multivalued slot cannot tell "unset" from "empty": both arrive as ``[]``. Empty is therefore read as unset, because the alternative silently strips every tick from every axis of every figure whose panels declare none. A panel that wants a bare axis says ``hide_xticklabels``, which is a slot of its own.
    """
    out: dict = {}
    rules = as_plain(getattr(panel, "rules", None)) or []
    for orientation, kind in (("horizontal", "axhline"), ("vertical", "axvline"), ("diagonal", "axline")):
        drawn = [r for r in rules if str(r["orientation"]) == orientation and r.get("at")]
        if not drawn:
            continue
        if kind == "axline":
            out[kind] = [[float(v) for v in r["at"]] for r in drawn]
        else:
            drawn = [{**r, "at": at, "label": None if n else r.get("label")} for r in drawn for n, at in enumerate(r["at"])]
            out[kind] = [float(r["at"]) for r in drawn]
        out.update(_per_mark(drawn, kind, _RULE_DECOR))
    regions = as_plain(getattr(panel, "regions", None)) or []
    if regions:
        out["region"] = [[float(v) for v in r["bounds"]] for r in regions]
        out.update(_per_mark(regions, "region", _REGION_DECOR))
    for slot in _FLAT_SLOTS:
        raw = getattr(panel, slot, None)
        if raw is None or (slot in _SLOT_FLOATS | _SLOT_TEXTS and len(raw) == 0):
            continue  # a multivalued slot nobody declared arrives empty, which must not read as a declaration of nothing
        if slot in _SLOT_TEXTS:
            out[slot] = _tick_texts(raw)
            continue
        out[slot] = (
            [float(v) for v in raw] if slot in _SLOT_FLOATS else (enum_value(raw) if slot in _SLOT_ENUMS else as_plain(raw))
        )
    out.update(_declared_kind(panel))
    out.update(_declared_legend(panel))
    camera = as_plain(getattr(panel, "camera", None)) or {}
    for slot, key in (("elevation", "elev"), ("azimuth", "azim"), ("zoom", "zoom")):
        if camera.get(slot) is not None:
            out[key] = float(camera[slot])
    return out


def _tick_texts(raw) -> dict:
    """A tick-label slot as ``{printed label: text}``, from either spelling of the keyed collection."""
    plain = as_plain(raw)
    pairs = plain.items() if isinstance(plain, dict) else ((member["label"], member) for member in plain)
    return {str(key): member["text"] if isinstance(member, dict) else str(member) for key, member in pairs}


def _declared_legend(panel) -> dict:
    """A panel's ``legend`` slot as the renderer's legend directives, in whichever of its three spellings it was written.

    ``legend: true`` asks for a key wherever the backend finds room, ``legend: upper right`` fixes the corner, and the object states the rest. Absent, ``false`` and ``show: false`` all mean no key — the last so a panel can switch off what a shared inclusion turned on without deleting what it says.

    ``frame`` is deliberately absent from the result when the spec does not state it: the renderer then leaves ``legend.frameon`` to the theme, rather than boxing or unboxing a key nobody asked about.

    A standalone ``kind: legend`` panel IS the key rather than carrying one, so the same object resolves to the entries and placement its drawer reads directly. One word in the spec either way.
    """
    raw = getattr(panel, "legend", None)
    if raw is None or raw is False:
        return {}
    if isinstance(raw, str):
        spec = {"loc": raw}
    elif raw is True:
        spec = {}
    else:
        items = raw.items() if isinstance(raw, dict) else vars(raw).items()
        spec = {k: v for k, v in items if not k.startswith("_") and v is not None and v != []}
    if spec.get("show") is False:
        return {}
    if enum_value(getattr(panel, "kind", None)) == "legend" and spec.get("order") and not spec.get("panels"):
        raise ValueError(
            f"panel {getattr(panel, 'panel_key', '?')}: a free-standing key lists its `labels` in the order they are written, so `order` has nothing to reorder."
        )
    if enum_value(getattr(panel, "kind", None)) == "legend":
        return {  # the panel IS the key, so its drawer reads the entries and the placement unprefixed
            _KIND_DIRECTIVES["legend"].get(k, k): (enum_value(v) if k == "loc" else as_plain(v))
            for k, v in spec.items()
            if k != "show"
        }
    out: dict = {"legend": enum_value(spec["loc"]) if spec.get("loc") is not None else True}
    for slot, key in (
        ("frame", "legend_frame"),
        ("columns", "legend_columns"),
        ("title", "legend_title"),
        ("handle_length", "legend_handle_length"),
        ("order", "legend_order"),
    ):
        if spec.get(slot) is not None:
            out[key] = as_plain(spec[slot])
    return out


# Axis directives whose only sensible value is a number, so a numeric-looking string is a parse accident rather than an intent. `aspect: equal` and the tick-format words are deliberately absent.
_NUMERIC_AXIS_OPTS = {
    "xlim",
    "ylim",
    "zlim",
    "region",
    "axhline",
    "axvline",
    "axline",
    "nbins",
    "tick_size",
    "xtick_size",
    "ytick_size",
    "tick_length",
    "xtick_rotation",
    "ytick_rotation",
    "xlabel_pad",
    "ylabel_pad",
    "zlabel_pad",
    "elev",
    "azim",
    "zoom",
}


def _as_number(v):
    """A numeric-looking string as a number, recursively through lists; anything else unchanged.

    YAML 1.1 needs a signed exponent to read a float, so ``[1.0e-4, 1.0e4]`` parses as one float and one string and matplotlib turns that axis categorical -- a declared limit then fails several layers down as "Failed to convert value(s) to axis units", naming neither the figure nor the key.
    """
    if isinstance(v, (list, tuple)):
        return type(v)(_as_number(x) for x in v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def axis_directives(panel) -> dict:
    """Axis-level directives for a grammar panel (labels, limits, ticks, legend).

    Every one of them is a declared slot, resolved by :func:`_declared_marks`; ``Panel.opts`` reaches this only for a figure whose custom callable shares a name with one, and is filtered to the same recognised set. The paper's LaTeX axis labels and its shared ranges live here rather than defaulting to the bare variable name.
    """
    return {k: (_as_number(v) if k in _NUMERIC_AXIS_OPTS else v) for k, v in panel_opts(panel).items() if k in _AXIS_OPTS}

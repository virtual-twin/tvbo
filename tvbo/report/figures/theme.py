"""The colours, the fonts and the house rules a figure is drawn by, from its theme to the settings of matplotlib."""

from __future__ import annotations

import functools

from tvbo.report.figures.plain import as_plain, resolve_path


def style_dpi(entries, fallback: int = 200) -> int:
    """The resolution a figure that declares none inherits from its style sheets.

    A spec's own `dpi:` still wins. Without one the sheet decides, because the sheet is where every other size in the figure comes from and a resolution set there was silently ignored before.
    """
    import matplotlib as mpl
    import matplotlib.style  # noqa: F401 — `mpl.style` is a submodule, and reaching it off the package alone is an AttributeError the loop below would swallow

    dpi = None
    for entry in entries or ():
        if entry.get("kind") != "mplstyle":
            continue
        try:
            with mpl.rc_context():
                mpl.style.use(entry["value"])
                found = mpl.rcParams.get("savefig.dpi")
                dpi = float(found) if isinstance(found, (int, float)) else dpi
        except Exception:
            continue
    return int(dpi) if dpi else fallback


def scale_colormap(name, lo=None, hi=None, center=None):
    """A declared colormap name as the map a field is drawn with, pinned to *center* where one is asked for.

    An undeclared map takes the theme's, and which of the theme's depends on what the field is: a centred scale is signed, so it takes ``diverging``; anything else takes ``sequential``. That is the rule the ``symmetric`` default already encodes for the limits, applied to the map as well, so a field of signed deviations is not drawn on a one-directional ramp.

    ``center`` fixes the map's neutral colour at a value — zero for a signed change, where the sign is the reading. The limits stay the data's own and the map is truncated to the half-range the data actually reaches, so a unit of change is the same colour distance either side of the centre and the scale carries no colour the field never takes.

    The mesh and the bar that keys it both resolve here. A bar built from the untruncated map would put the neutral colour at the middle of a scale whose field crosses the centre anywhere else, and every value the reader looks up would be wrong.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import numpy as _np

    from tvbo.report.figures.colormaps import resolve as _resolve_cmap

    cmap = _resolve_cmap(resolve_colormap(name, "diverging" if center is not None else "sequential"))
    if center is None:
        return cmap
    base = plt.get_cmap(cmap)
    lo, hi, center = float(lo), float(hi), float(center)
    span = max(hi - center, center - lo) or 1.0
    frac = _np.linspace((lo - center + span) / (2 * span), (hi - center + span) / (2 * span), 256)
    return mcolors.ListedColormap(base(frac))


_SHIPPED_PALETTE = "tvbo-palette"
"""A style layer spelling ``theme: {iri: tvbo:themes/default}``, kept because it reads well in a list of layers."""


_SHIPPED_THEME = "tvbo:themes/default"


COLOR_OPTS = frozenset(
    {
        "color",
        "missing_color",
        "axhline_color",
        "axvline_color",
        "axline_color",
        "region_color",
        "edge_color",
        "edgecolor",
        "node_edgecolor",
        "facecolor",
        "coupling_color",
        "outline_color",
        "under_color",
    }
)
"""Every option whose value is a colour, and so the only ones a palette role is resolved in.

An allowlist rather than a name match, because a match on ``color`` would also catch ``colorbar_label`` (display text), ``colorbar_ticks`` and six more ``colorbar_*`` options that are not colours — a project key could then silently replace a caption with a hex. ``edgecolors`` is deliberately absent: a scatter takes a sequence there, which no role can name.
"""


def resolve_color(value):
    """A declared colour as a drawn one — public API, and the only place the translation happens.

    A palette role (``highlight``) or hue (``palette.2``) resolves against the palette in force; a hex, a backend colour name, a sequence or ``None`` passes through untouched, so a spec written before the palette existed draws exactly as it did. A ``custom`` panel colouring by role should call this rather than reading the palette itself, so one rule covers the grammar and the escape hatch alike.
    """
    from tvbo.report.plot import palette

    return palette.as_color(value)


def mesh_colour(value):
    """A declared colour, palette roles included, as the RGBA row a mesh's face colours are written with."""
    import numpy as _np
    from matplotlib.colors import to_rgba

    return _np.asarray(to_rgba(resolve_color(value)))


def resolve_colormap(value, default: str = "sequential"):
    """A declared colormap as a resolvable name — public API, and the only place the translation happens.

    A key the project's theme declares (``diverging``, or its own ``meg``) becomes whatever that key holds; anything else is left for the backend's own registry, so ``cividis`` and ``parula`` are untouched. ``None`` takes *default*, which is how a mark that names no scale lands on the project's rather than on matplotlib's.
    """
    from tvbo.report.plot import palette

    return palette.as_colormap(value, default)


def fan_colors(n: int) -> list:
    """Colours for a categorical line fan — public API, imported by the emitted plot script.

    A fan over a categorical dim asserts unrelated entries, and the palette's own doctrine (see ``palette.ramp``) gives unrelated entries hues rather than samples of an ordered ramp. Beyond the distinct hues a cycle would hand two categories one colour, so a larger fan falls back to even samples of the sequential scale, which stay pairwise distinct.
    """
    from tvbo.report.plot import palette

    hues = palette.palette()
    if n <= len(hues):
        return list(hues[:n])
    return palette.ramp(n, lo=0.0, hi=1.0)


def color_dim(ds, da, name):
    """The dimension a colour encoding iterates, the labels for its entries, and the quantity to shade them by — public API, imported by the emitted plot script.

    ``color`` may name a dimension (labels are its coordinate values, or indices when it has none), a NON-dimension coordinate defined along one — which is how a panel draws one line per region and still labels them by name rather than by atlas number — or a per-entry QUANTITY stored beside the plotted array. Only the last carries a value per line, so only it returns one; the other two shade by position along the map, which orders the lines but says nothing about them.
    """
    import numpy as _np

    from tvbo.specify.sources.result_records import match_output

    if name in da.dims:
        vals = da.coords[name].values if name in da.coords else _np.arange(da.sizes[name])
        return name, [str(v) for v in vals], None
    if name in da.coords:
        coord = da.coords[name]
        return str(coord.dims[0]), [str(v) for v in _np.asarray(coord.values)], None
    try:  # a sibling variable measured once per entry
        sib = ds[match_output(ds.data_vars, name)]
    except KeyError:
        raise KeyError(
            f"colour encoding {name!r} is neither a dim, a coord, nor a variable of this container (dims {tuple(da.dims)}, coords {tuple(da.coords)})."
        ) from None
    dims = [str(d) for d in sib.dims if d in [str(x) for x in da.dims]]
    if len(dims) > 1:  # a length-1 axis cannot be the fan axis, so a singleton `variable` axis still shades per node
        dims = [d for d in dims if sib.sizes[d] > 1] or dims
    if len(dims) != 1:
        raise KeyError(
            f"colour encoding {name!r} must be measured along exactly one axis of the plotted array to give each line a value; it has dims {tuple(sib.dims)}."
        )
    dim = dims[0]
    labels = (
        [str(v) for v in _np.asarray(da.coords[dim].values)] if dim in da.coords else [str(i) for i in range(da.sizes[dim])]
    )
    return dim, labels, _np.asarray(sib.values, dtype=float).squeeze()


def fan_entries(ds, da, name, cmap, declared):
    """The axis a colour fan iterates, a label per entry and a colour per entry (see `color_dim`) — public API, imported by the emitted plot script.

    A categorical fan takes the palette's hues (`fan_colors`) unless the layer declared its own scale; a NUMERIC fan (a quantity stored per entry) is ordered, which is exactly what the ramp is for. One rule, so a line fan, the dots that ride on it and the masses of a spring panel cannot be coloured apart.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import numpy as _np

    dim, labels, values = color_dim(ds, da, name)
    ramp = plt.get_cmap(scale_colormap(cmap))
    if values is not None:
        norm = mcolors.Normalize(vmin=float(_np.nanmin(values)), vmax=float(_np.nanmax(values)))
        return dim, labels, [ramp(norm(v)) for v in _np.atleast_1d(values)]
    if declared:
        return dim, labels, [ramp(i / max(len(labels) - 1, 1)) for i in range(len(labels))]
    return dim, labels, list(fan_colors(len(labels)))


def resolve_colors(kw: dict) -> dict:
    """*kw* with every colour-bearing option resolved against the palette."""
    return {k: (resolve_color(v) if k in COLOR_OPTS else v) for k, v in kw.items()}


_HOUSE_RULE = "tvbo:themes/bsplot"
"""The curated axis rule a figure that asks for one with ``auto_format: true`` is drawn by."""


_FIGURE_LOOK = (
    "font_size",
    "dpi",
    "trim_margins",
    "pad",
    "format",
    "spines",
    "spine_offset",
    "layout_engine",
    "margins",
    "wspace",
    "hspace",
    "panel_pad",
    "panel_numbers",
    "panel_number_format",
    "panel_number_loc",
    "panel_number_offset",
    "style",
)
"""The look slots a Figure carries directly. Each is the same word on the Theme, where it is the study's default and the figure's own value is the override."""


_KEYED_LOOK = ("colormaps", "opts")
"""The look slots written as ``{key: value}``: a theme adds one key without restating the others."""


def adopt_theme(figure, theme):
    """Hand *figure* the theme of the study it belongs to, and return it.

    A study states its look once (``SimulationStudy.theme``) and its figures are separate records, so the one rule has to travel with each of them to wherever it is rendered or captioned. Loading a study does this for every figure in its ``figures`` list; a caller that builds a Figure by hand and wants a study's look calls it directly.
    """
    object.__setattr__(figure, "_study_theme", theme)
    return figure


def stated_theme(theme) -> dict:
    """What a Theme states, as plain Python: a slot left unset is absent, so it never hides the layer beneath it.

    An unset multivalued slot arrives empty rather than None and is dropped with the rest. The keyed ``colormaps`` and ``opts`` are flattened to ``{key: value}`` whichever way they were written, as records or as a plain mapping in a curated file.
    """
    from tvbo.report.plot.palette import keyed_values

    if theme is None:
        return {}
    out = {k: v for k, v in (as_plain(theme) or {}).items() if v not in (None, [], {})}
    for keyed in _KEYED_LOOK:
        if keyed in out:
            out[keyed] = keyed_values(out[keyed])
    return out


@functools.cache
def _curated_theme(iri: str) -> dict:
    """The statements of the curated theme *iri* names."""
    from tvbo.explore.database import resolve_iri
    from tvbo.specify.sources.yaml_loader import load_as_dict, strip_envelope

    curated = strip_envelope(load_as_dict(str(resolve_iri(str(iri)))))
    curated.pop("iri", None)
    return stated_theme(curated)


def _layer(under: dict, over: dict) -> dict:
    """*over* laid on *under*: a stated slot replaces the one beneath it. The colormap roles and the raw backend settings merge key by key instead, so a theme adds one of either without restating the rest."""
    merged = {**under, **over}
    for keyed in _KEYED_LOOK:
        if under.get(keyed) or over.get(keyed):
            merged[keyed] = {**(under.get(keyed) or {}), **(over.get(keyed) or {})}
    return merged


def theme_spec(figure, base_dir=None) -> dict:
    """The look a figure is drawn in: every layer that states one, weakest first.

    TVB-O's shipped theme is the base. Over it comes the curated house axis rule when the figure asks for a rule with ``auto_format: true``, then the theme of the figure's study, then the figure's own theme, then the look slots the figure carries directly. Each theme brings the curated one it names by ``iri`` in underneath its own statements. ``auto_format: false`` then switches the axis rule off for this figure, whoever stated it.

    Returns the whole look as one plain dict, colours, geometry and axis rule together, because all of it travels to the same emitted script: the colours become the palette it puts in force, the geometry the rcParams applied after every style layer, the rule the pass run over the drawn axes. A figure that declares nothing, and one that declares a single tick length, get the same look everywhere they did not speak.
    """
    from tvbo.report.plot import axis_rule, palette

    look = {**palette.DEFAULT, **palette.DEFAULT_GEOMETRY}
    auto = getattr(figure, "auto_format", None)
    if auto is True:
        look = _layer(look, {slot: value for slot, value in _curated_theme(_HOUSE_RULE).items() if slot in axis_rule.SLOTS})
    for stated in (stated_theme(getattr(figure, "_study_theme", None)), stated_theme(getattr(figure, "theme", None))):
        iri = stated.pop("iri", None)
        if iri:
            look = _layer(look, _curated_theme(str(iri)))
        look = _layer(look, stated)
    look = _layer(look, stated_theme({slot: getattr(figure, slot, None) for slot in _FIGURE_LOOK}))
    if auto is False:
        for slot in axis_rule.SLOTS:
            look.pop(slot, None)
    return look


_THEME_RCPARAMS = {
    "tick_length": ("xtick.major.size", "ytick.major.size"),
    "tick_width": ("xtick.major.width", "ytick.major.width"),
    "tick_direction": ("xtick.direction", "ytick.direction"),
    "tick_pad": ("xtick.major.pad", "ytick.major.pad"),
    "minor_ticks": ("xtick.minor.visible", "ytick.minor.visible"),
    "minor_tick_length": ("xtick.minor.size", "ytick.minor.size"),
    "minor_tick_width": ("xtick.minor.width", "ytick.minor.width"),
    "axis_width": ("axes.linewidth",),
    "label_pad": ("axes.labelpad",),
    "title_pad": ("axes.titlepad",),
    "line_width": ("lines.linewidth",),
    "marker_size": ("lines.markersize",),
    "legend_frame": ("legend.frameon",),
    "legend_handle_length": ("legend.handlelength",),
    "legend_pad": ("legend.borderaxespad",),
    "grid_lines": ("axes.grid",),
    "grid_width": ("grid.linewidth",),
    "grid_style": ("grid.linestyle",),
    "grid_below": ("axes.axisbelow",),
    "font_weight": ("font.weight",),
    "label_weight": ("axes.labelweight",),
    "title_weight": ("axes.titleweight",),
    "title_loc": ("axes.titlelocation",),
    "math_font": ("mathtext.fontset",),
    "unicode_minus": ("axes.unicode_minus",),
    "exponent_as_power": ("axes.formatter.use_mathtext",),
    "axis_margin": ("axes.xmargin", "axes.ymargin"),
    "mirror_ticks": ("xtick.top", "ytick.right"),
    "marker_edge_width": ("lines.markeredgewidth",),
    "bar_edge_width": ("patch.linewidth",),
    "line_cap": ("lines.solid_capstyle", "lines.dash_capstyle"),
    "dash_cap": ("lines.dash_capstyle",),  # after `line_cap`, whose value it replaces for broken lines
    "errorbar_cap_size": ("errorbar.capsize",),
    "legend_loc": ("legend.loc",),
    "legend_label_spacing": ("legend.labelspacing",),
    "legend_handle_text_pad": ("legend.handletextpad",),
    "legend_marker_scale": ("legend.markerscale",),
    "transparent": ("savefig.transparent",),
    "wspace": ("figure.subplot.wspace",),
    "hspace": ("figure.subplot.hspace",),
}
"""Which rcParams each Theme slot fixes, value unchanged. The one place the spec's vocabulary meets matplotlib's, so a second backend replaces this table rather than the schema."""


_THEME_COLOUR_RCPARAMS = {
    "marker_edge_color": ("lines.markeredgecolor", "scatter.edgecolors"),
}
"""Which rcParams each colour-valued Theme slot fixes, its palette role or hue resolved to the colour it names."""


_THEME_RCPARAM_VALUES = {
    "tick_format": {
        "sci": {"axes.formatter.limits": [-2, 3], "axes.formatter.use_mathtext": True},
        "plain": {"axes.formatter.limits": [-99, 99], "axes.formatter.useoffset": False},
        "shortest": {},
        "repr": {},
    },
    "spines": {
        "box": {f"axes.spines.{side}": True for side in ("top", "right", "left", "bottom")},
        "open": {"axes.spines.top": False, "axes.spines.right": False},
    },
    "editable_text": {
        True: {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"},
        False: {"pdf.fonttype": 3, "ps.fonttype": 3, "svg.fonttype": "path"},
    },
    "text_hinting": {True: {"text.hinting": "force_autohint"}, False: {"text.hinting": "none"}},
}
"""The Theme slots whose value selects a set of rcParams rather than being one."""


TYPE_SCALES = {
    "label_scale": ("axes.labelsize",),
    "tick_label_scale": ("xtick.labelsize", "ytick.labelsize"),
    "title_scale": ("axes.titlesize",),
    "legend_scale": ("legend.fontsize",),
}
"""Which rcParams each type-scale slot sizes, as a multiple of the body size."""


_BODY_SIZED = ("font.size", "figure.titlesize")
"""The rcParams a declared body size fixes at that size itself."""


_SCRIPT_LOOK = ("colorbar_outline", "panel_number_weight", "panel_number_case", "panel_number_scale", "unit_format")
"""The Theme slots the emitted script or the caption applies itself, so they are neither an rcParam nor part of the axis rule."""


THEME_CONSUMERS = frozenset(
    {
        *_THEME_RCPARAMS,
        *_THEME_COLOUR_RCPARAMS,
        *_THEME_RCPARAM_VALUES,
        *TYPE_SCALES,
        *_FIGURE_LOOK,
        *_SCRIPT_LOOK,
        "font_family",
        "mono_font",
        "opts",
    }
)
"""Every geometry slot of a Theme the adapter reads outside the axis rule. With the rule's own slots it covers the whole Theme, which a test pins, so a slot added to the schema cannot be accepted and then ignored."""


_GENERIC_FONT_FAMILIES = ("sans-serif", "serif", "monospace", "cursive", "fantasy")

_FREE_FONTS = {"Arial": "Liberation Sans", "Helvetica": "TeX Gyre Heros"}
"""The free font of the same letter widths for each proprietary one, which a machine without the original, such as tvbo's image, draws in its place, so text stays as wide."""

_FREE_TRUETYPE_FONTS = {**_FREE_FONTS, "Helvetica": "Liberation Sans"}
"""The free fonts of a figure with `editable_text`, which embeds its fonts as TrueType: TeX Gyre Heros holds PostScript outlines, and an EPS that embeds those as TrueType cannot be opened. Liberation Sans has Helvetica's letter widths too."""


def theme_rcparams(theme: dict) -> dict:
    """The Theme's geometry as rcParams, applied after every style layer so a declared look always wins.

    Only what the theme states: a slot left unset is not a value, so the layer underneath keeps it.
    """
    out: dict = {}
    for slot, choices in _THEME_RCPARAM_VALUES.items():
        value = theme.get(slot)
        if value is None:
            continue
        if value not in choices:
            raise ValueError(f"theme {slot}: {value!r} is not one of {', '.join(map(str, choices))}")
        out.update(choices[value])
    for slot, params in _THEME_RCPARAMS.items():
        value = theme.get(slot)
        if value is None:
            continue
        out.update(dict.fromkeys(params, value))
    for slot, params in _THEME_COLOUR_RCPARAMS.items():
        if theme.get(slot) is not None:
            out.update(dict.fromkeys(params, resolve_color(theme[slot])))
    for side, free in (theme.get("margins") or {}).items():
        if free is not None:
            out[f"figure.subplot.{side}"] = free if side in ("left", "bottom") else 1 - free
    if theme.get("panel_pad"):
        width, height = theme["panel_pad"]
        out.update({"figure.constrained_layout.w_pad": width, "figure.constrained_layout.h_pad": height})
    stated = [str(f) for f in (theme.get("font_family") or [])]
    free_fonts = _FREE_TRUETYPE_FONTS if theme.get("editable_text") else _FREE_FONTS
    faces = list(dict.fromkeys(name for f in stated for name in (f, free_fonts.get(f)) if name))
    if faces:
        if faces[0] in _GENERIC_FONT_FAMILIES:
            out["font.family"] = faces[0]
            if len(faces) > 1:
                out[f"font.{faces[0]}"] = faces[1:]
        else:
            out["font.family"] = "sans-serif"
            out["font.sans-serif"] = faces
    mono = [str(f) for f in (theme.get("mono_font") or [])]
    if mono:
        out["font.monospace"] = mono
    out.update(theme.get("opts") or {})  # the raw backend settings a theme states beat every slot it also states
    return out


def type_scales(theme: dict) -> dict:
    """``{rcParam: multiple of the body size}`` for the type sizes a theme fixes.

    With a body size declared every text size in the figure follows from it, each at its own scale and at the body size where none is stated, so no style sheet's size survives beside a declared one. Without one only the stated scales apply, to whatever body size the style sheets leave in force when the script runs.
    """
    stated = {
        param: float(theme[slot]) for slot, params in TYPE_SCALES.items() if theme.get(slot) is not None for param in params
    }
    if theme.get("font_size"):
        every = [param for params in TYPE_SCALES.values() for param in params]
        return {**dict.fromkeys((*_BODY_SIZED, *every), 1.0), **stated}
    if theme.get("panel_number_scale") is not None:
        stated["figure.titlesize"] = float(theme["panel_number_scale"])  # the size an unsized panel letter takes
    return stated


def letter_case(ident, case):
    """A panel letter in the case the theme draws letters in, or as typed where it states none."""
    if ident is None or case is None:
        return ident
    return str(ident).upper() if str(case) == "upper" else str(ident).lower()


def style_files(figure, base_dir, styles=None, themed=False) -> list:
    """Classify each style layer as a registered bsplot style or a path to an .mplstyle.

    The layers are *styles* where the caller has resolved them against the study's theme, and the figure's own ``style`` otherwise. With none declared, a *themed* figure has no layer at all, its theme being the whole look, and one without a theme takes bsplot's ``tvbo`` style.

    These are the looks TVB-O does not own: bsplot's registered styles, a journal's sheet, the rcParams of a paper being reproduced. Colour is not among them — a figure's colours come from its ``theme``, which is applied after every layer here, so a sheet cannot quietly reintroduce a cycle the project has replaced. ``tvbo-palette`` is read as the theme rather than as a layer, and is dropped here. Only the path form is resolved against base_dir; a registered name is not a filesystem reference.
    """
    styles = [s for s in (styles or getattr(figure, "style", None) or []) if str(s) != _SHIPPED_PALETTE]
    out = []
    for s in styles or ([] if themed else ["tvbo"]):
        s = str(s)
        if s.endswith((".yaml", ".yml")):
            raise ValueError(
                f"figure style {s!r}: a palette is no longer a style layer. Declare it as the figure's theme instead "
                f"— `theme: {{iri: {_SHIPPED_THEME}}}` for TVB-O's own, or `theme: !include {s}` for this file."
            )
        kind = "mplstyle" if (s.endswith(".mplstyle") or "/" in s or "\\" in s) else "named"
        out.append({"kind": kind, "path": kind == "mplstyle", "value": resolve_path(s, base_dir) if kind == "mplstyle" else s})
    return out

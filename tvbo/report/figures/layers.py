"""A layer of a panel as the figure script draws it: its container and channels, the scale and unit of its display, and what of it the caption may name."""

from __future__ import annotations

import functools

from tvbo.report.figures.containers import layer_container, plain_sel, refuse_unread_slots, used_ref
from tvbo.report.figures.plain import as_plain, enum_value
from tvbo.report.figures.slots import COLORBAR_PANEL_DIRECTIVES, SCALE_ATTRS, heatmap_kwargs, style_kwargs
from tvbo.report.figures.theme import resolve_color, resolve_colormap


def groups_entry(groups, base_dir) -> dict:
    """A ``Groups`` record as the plain values :func:`row_groups` and :func:`_facets` read: its binding resolved as a layer's is, its names, colours and type size."""
    return {
        "used": resolve_layer(UsedOnly(groups.used), "cartesian", base_dir, planned=True),
        "labels": list(groups.labels or []),
        "colors": list(groups.colors or []),
        "label_size": groups.label_size,
    }


class PrintedLabel(str):
    """A key label or a title whose fields a result fills: the text as written, whose ``repr`` is the call that prints it, so the emitted script gives each mark its own printed label and two marks sharing one template stay two entries."""

    def __new__(cls, text: str, layer: dict):
        """*text* with the *layer* its fields are printed from."""
        label = super().__new__(cls, text)
        label.layer = layer
        return label

    def __repr__(self) -> str:
        return f"_format_fields({str(self)!r}, {self.layer!r})"


@functools.cache
def _image_style_keys() -> frozenset:
    """The style keys the image of a ``shading: averaged`` layer takes: the properties an image sets, the ends of its scale and the keys the plot script's ``_mesh_style`` reads, none of those :func:`averaged_image` fixes itself."""
    from matplotlib.artist import ArtistInspector
    from matplotlib.image import AxesImage

    taken = set(ArtistInspector(AxesImage).get_setters()) | set(SHARED_SCALE)
    return frozenset(taken - {"extent", "interpolation", "interpolation_stage"})


class UsedOnly:
    """A Layer-shaped view of a bare ``DataRef``, so an annotation binding resolves through the one layer resolver instead of a copy of it."""

    mark = None
    encoding = None
    transform = None
    style = None
    triangle = None

    def __init__(self, used):
        self.used = used


def resolve_layer(layer, panel_kind, base_dir, animation=None, *, planned=False):
    """Resolve one ``Layer`` into the flat dict the template/callables consume.

    Under an ``animation`` the layer also gets its frame role. Undeclared, the role is read off the data: a layer carrying the animated dimension is what moves, one that does not is the fixed backdrop. That inference is the whole reason a two-panel movie needs no per-layer annotation, and a `frame:` on the layer overrides it.

    Every layer and annotation binding a figure draws or prints passes through here, so a ``used`` declaring ``reconcile: by_label`` or a ``coordinate`` is refused here (:func:`refuse_unread_slots`), before anything is opened.

    A ``used`` naming a network (:func:`~tvbo.specify.sources.files.names_a_network`) is read from that network (:func:`network_layer`), and the entry carries its sidecar under ``network``; an entry gains ``twin`` when the layer is drawn on its panel's second y axis. Both keys are absent otherwise, so an entry that uses neither is what it always was.

    *planned* is :func:`container_path`'s: a binding the script draws passes it, so an analysis not yet run is read from the path it writes once it is there; the caption composer does not, since it leaves out the sentence of a placeholder panel whose container is absent.

    The encoding's ``display`` is resolved here to the factor each converted channel is drawn at (:func:`_resolve_display`), so a malformed conversion is refused before any script is written.
    """
    from tvbo.specify.sources.files import names_a_network

    used, enc = layer.used, getattr(layer, "encoding", None)
    refuse_unread_slots(used)
    container = layer_container(used_ref(used), base_dir, planned=planned)
    network = names_a_network(used, base_dir)
    # str() collapses the MarkType enum (dataclass flavor) to a plain string the template compares.
    mark = str(layer.mark) if layer.mark else ("heatmap" if panel_kind == "heatmap" else "line")
    style = getattr(layer, "style", None)
    triangle = getattr(layer, "triangle", None)
    color = getattr(enc, "color", None)
    kwargs = heatmap_kwargs(style) if mark == "heatmap" else style_kwargs(style)
    label = getattr(layer, "label", None)
    # A `color` ENCODING means one of two things, and the mark decides which. On a `scatter` it is a THIRD QUANTITY per point — the paper's convention of shading a cloud by the variable it is not plotted against — drawn as one artist with `c=`. On a line it fans one artist per entry along the named dim, each labelled with its own coordinate value. Every other mark draws a single artist that keeps its own colour and label.
    _shades_points = bool(color) and mark == "scatter"
    _fans_by_color = bool(color) and mark not in (
        "scatter",
        "bar",
        "area",
        "heatmap",
        "band",
        "errorbar",
        "rule",
        "box",
        "sheet",
    )
    if mark == "box" and not getattr(enc, "x", None):
        raise ValueError(
            f"box layer reading {used.output!r}: a box is drawn per category along the dimension `x` names, and this layer names none."
        )
    if mark == "arrow" and panel_kind != "surface":
        raise ValueError(
            f"arrow layer reading {used.output!r}: an arrow is drawn on a mesh's vertices, so only a `surface` panel takes one; this panel is {panel_kind!r}."
        )
    arrow_extras = [
        slot
        for slot, stated in (("label", label), ("style.colormap", getattr(style, "colormap", None)), ("encoding.color", color))
        if stated
    ]
    if mark == "arrow" and arrow_extras:
        raise ValueError(
            f"arrow layer reading {used.output!r}: {arrow_extras} would be dropped, since every arrow of a layer is drawn in the one `style.color` and a surface panel keys no artist by a label."
        )
    outline = as_plain(getattr(layer, "outline", None))
    if outline is not None and mark != "heatmap":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `outline` traces the cells a heatmap layer paints, and this layer paints none."
        )
    straight = outline is not None and enum_value(outline.get("edge")) == "straight"
    if straight and not triangle:
        raise ValueError(
            f"heatmap layer reading {used.output!r}: `edge: straight` draws the diagonal of a `triangle`, and this layer paints its whole matrix."
        )
    detail = getattr(enc, "detail", None)
    if detail and mark != "line":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `detail` splits a `line` layer into one line per entry, and a {mark} draws no lines to split."
        )
    if detail and color:
        raise ValueError(
            f"line layer reading {used.output!r}: `detail` draws its parts alike and `color` tells them apart; declare one of the two."
        )
    size = getattr(enc, "size", None)
    if size and mark != "scatter":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `size` scales the marks of a `scatter` layer, and a {mark} draws none."
        )
    needed = ("x", "y", *(("z",) if panel_kind == "line3d" else ()), "color")
    if mark == "sheet" and (missing := [channel for channel in needed if not getattr(enc, channel, None)]):
        raise ValueError(
            f"sheet layer reading {used.output!r}: a sheet names a quantity for each of {', '.join(f'`{c}`' for c in needed)}, and this layer names none for {', '.join(f'`{c}`' for c in missing)}."
        )
    shading = enum_value(getattr(layer, "shading", None))
    if shading and mark != "heatmap":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `shading` sets how a heatmap fills its cells, and this layer paints none."
        )
    if shading == "averaged" and outline is not None:
        raise ValueError(
            f"heatmap layer reading {used.output!r}: `shading: averaged` draws the matrix as an image, which has no cells for an `outline` to trace."
        )
    if shading == "averaged" and (refused := sorted(set(kwargs) - _image_style_keys())):
        raise ValueError(
            f"heatmap layer reading {used.output!r}: `shading: averaged` draws the matrix as an image, which takes no {', '.join(f'`{k}`' for k in refused)} from the layer's style."
        )
    if shading == "gouraud" and (outline is not None or triangle):
        raise ValueError(
            f"heatmap layer reading {used.output!r}: `shading: gouraud` blends the colour between values, so there are no cells for an `outline` to trace and no values in a `triangle`'s masked half to blend toward."
        )
    color_range = enum_value(getattr(layer, "color_range", None))
    if color_range and mark != "heatmap":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `color_range` sets what a heatmap's colour scale spans, and this layer paints no cells."
        )
    if color_range == "whole" and not triangle:
        raise ValueError(
            f"heatmap layer reading {used.output!r}: `color_range: whole` scales a `triangle` over the whole matrix it is half of, and this layer already paints its whole matrix."
        )
    if label and mark != "heatmap" and not _fans_by_color:
        kwargs["label"] = str(label)  # matplotlib reads the legend entry off the artist
    label_used, legend_marker = getattr(layer, "label_used", None), bool(getattr(layer, "legend_marker", None))
    for slot, stated in (("label_used", label_used is not None), ("legend_marker", legend_marker)):
        if stated and "label" not in kwargs:
            raise ValueError(
                f"{mark} layer reading {used.output!r}: `{slot}` shapes the key entry of the layer's `label`, and this layer keys no artist by a label of its own."
            )
    if label_used is not None:
        kwargs["label"] = PrintedLabel(str(label), resolve_layer(UsedOnly(label_used), "cartesian", base_dir, planned=planned))
    if legend_marker and mark != "line":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `legend_marker` keys a `line` layer by its marker without the line, and a {mark} has no line to leave out."
        )
    if legend_marker and kwargs.get("marker") in (None, "", "None", "none"):
        raise ValueError(
            f"line layer reading {used.output!r}: `legend_marker` keys the layer by its marker alone, and its style declares no `marker`."
        )
    if _fans_by_color or _shades_points or (mark in ("box", "sheet") and color):
        kwargs.pop("color", None)  # a per-entry/per-point colour and a layer-wide one collide
    values = _value_channel(mark, panel_kind, enc)
    return {
        **({"network": str(network), "network_root": str(base_dir)} if network else {}),
        **({"twin": True} if getattr(layer, "twin", None) else {}),
        **(
            {
                "outline": {
                    "color": resolve_color(outline.get("color") or "ink"),
                    "width": outline.get("width"),
                    "straight": straight,
                }
            }
            if outline is not None
            else {}
        ),
        "container": container,
        "output": used.output,
        "mark": mark,
        "x": getattr(enc, "x", None),
        "y": getattr(enc, "y", None),
        "z": getattr(enc, "z", None),
        "color": color,
        "cmap": resolve_colormap(getattr(style, "colormap", None)),
        "cmap_declared": bool(getattr(style, "colormap", None)),
        "transform": getattr(layer, "transform", None),
        "ref_transform": getattr(used, "transform", None),
        "sel": plain_sel(used),
        "triangle": str(triangle) if triangle else None,
        **({"shading": shading} if shading else {}),
        **({"color_range": color_range} if color_range not in (None, "drawn") else {}),
        **({"detail": str(detail)} if detail else {}),
        **({"size": str(size)} if size else {}),
        **({"channels": [str(getattr(enc, channel)) for channel in needed]} if mark == "sheet" else {}),
        **({"legend_marker": True} if legend_marker else {}),
        "style": kwargs,
        "frame": _frame_role(layer, animation),
        "value_channel": values,
        "display": _resolve_display(used, enc, mark, values, container, base_dir),
    }


def _display_scale(scale, container, name, where: str, absent: bool = False) -> dict:
    """What one ``DisplayScale`` makes of the quantity *name* of *container*: the ``factor`` its numbers are drawn at, the ``unit`` that puts them in where one is declared, and the ``origin`` they are counted from where one is, each from what the study declares (:mod:`tvbo.run.results.units`), where no unit means dimensionless. *container* is ``None`` for a network, which declares no unit, and for a run that is *absent*, whose declaration cannot be asked."""
    from tvbo.run.results.units import declared_value, unit_of
    from tvbo.specify.units import unit_factor

    def ratio(source, target):
        source = source or "dimensionless"
        try:
            return float(unit_factor(source, target))
        except ValueError:
            raise ValueError(
                f"{where}: {name!r} is {source!r} by its declaration, which does not convert to {target!r}."
            ) from None

    unit, factor, origin = enum_value(scale.unit), scale.factor, scale.origin
    if (unit is None) == (factor is None) and (unit is not None or origin is None):
        raise ValueError(f"{where}: state the `unit` to show or a `factor`, one of the two, or an `origin`.")
    if factor is not None and not float(factor) > 0:
        raise ValueError(
            f"{where}: factor {factor} is not positive. A display factor rescales an axis; `invert_x` or `invert_y` turns one round."
        )
    if absent:
        return {"factor": 1.0, **({"unit": str(unit)} if unit is not None else {})}
    stored = unit_of(container, name) if container and (unit is not None or origin is not None) else None
    shown = {"factor": ratio(stored, unit) if unit is not None else float(factor or 1.0)}
    if unit is not None:
        shown["unit"] = str(unit)
    if origin is not None:
        try:
            shown["origin"] = float(origin)
        except ValueError:
            if container is None:
                raise ValueError(
                    f"{where}: `origin` {origin!r} names a parameter of a run, and this layer reads a network."
                ) from None
            value, counted_in = declared_value(container, origin)
            shown["origin"] = value * (ratio(counted_in, stored) if counted_in and stored else 1.0)
    return shown


def _resolve_display(used, enc, mark, values, container, base_dir) -> dict:
    """The encoding's ``display`` as ``{channel: {name, factor, values}}``, with the ``unit`` and ``origin`` of a channel that declares them, what :func:`to_display` converts and an axis label names: the name the channel encodes, how its numbers are drawn (:func:`_display_scale`), and whether the channel is *values*, the one that draws the layer's own values (:func:`_value_channel`).

    Refused, naming the channel: a key that is not ``x``, ``y``, ``z`` or ``color``, a factor that is not positive, a coordinate two channels convert (it would be multiplied twice), and any conversion on a ``stream`` layer, which draws the model's field from the run's sidecar, where the conversion does not reach. A run that is not on disk has no numbers to convert, so its factor is a stand-in and only the unit to show is kept.
    """
    from tvbo.run.results.units import declaring_container
    from tvbo.specify.records import keyed_items
    from tvbo.specify.sources.files import names_a_network
    from tvbo.specify.sources.references import reference_text

    declaring = declaring_container(container, base_dir) if container else None
    absent = not container and not names_a_network(used, base_dir)
    out: dict = {}
    for channel, scale in keyed_items(getattr(enc, "display", None), "display"):
        channel = str(channel)  # the dataclass form keys by a str subclass, whose repr the emitted script cannot read
        where = f"`display.{channel}` on the layer reading {reference_text(used)}"
        if channel not in ("x", "y", "z", "color"):
            raise ValueError(f"{where}: {channel!r} is not a channel; a display converts `x`, `y`, `z` or `color`.")
        if mark == "stream":
            raise ValueError(
                f"{where}: a `stream` layer draws the model's field from the run's sidecar, which a display conversion does not reach."
            )
        name = getattr(enc, channel, None)
        twin = next((c for c, shown in out.items() if name is not None and shown["name"] == name), None)
        if twin is not None:
            raise ValueError(f"{where}: {name!r} is converted by `display.{twin}` already; declare its conversion once.")
        out[channel] = {
            "name": name,
            "values": channel == values,
            **_display_scale(scale, declaring, name or used.output, where, absent),
        }
    return out


def _value_channel(mark, panel_kind, enc) -> str | None:
    """The channel a layer draws its own values on: the colour of a heatmap or a brain map, x for a vertical rule or a horizontal bar or error bar, none on a 3-D panel (whose channels each name a coordinate), and y otherwise."""
    x, y = getattr(enc, "x", None), getattr(enc, "y", None)
    if mark == "heatmap" or panel_kind in ("surface", "volume", "network", "colorbar"):
        return "color"
    if panel_kind == "line3d" or mark == "sheet":
        return None
    if (mark == "rule" and x) or (mark in ("bar", "errorbar") and y and not x):
        return "x"
    return "y"


def _shown_as(layer, channel) -> dict:
    """The conversion the numbers on *channel* of the resolved *layer* went through, empty where none did: the channel's own ``display``, or that of another channel naming the same coordinate, which :func:`to_display` converts once for both."""
    display, name = layer["display"], layer[channel]
    shared = (shown for shown in display.values() if name is not None and shown["name"] == name and not shown["values"])
    return display.get(channel) or next(shared, {})


def is_shaded(layer) -> bool:
    """Whether the resolved *layer* paints a quantity on a colour scale, which a colour bar can then key."""
    return layer["mark"] in ("heatmap", "sheet") or (layer["mark"] == "scatter" and bool(layer["color"]))


def default_label(layer, channel, fallback="") -> str:
    """The label a panel that declares none prints on *channel*: the name the resolved *layer* encodes there, or *fallback*, with the factor it is displayed at before it (`1000 × K`) where no unit says what it is displayed in."""
    text, shown = layer[channel] or fallback, _shown_as(layer, channel)
    return f"{shown['factor']:g} × {text}" if text and shown and "unit" not in shown and shown["factor"] != 1 else text


def _shown_unit(layer, channel, values: bool, base_dir) -> str | None:
    """The unit *channel* of a resolved *layer* is read in: the one its ``display`` converts to, else the one declared for the quantity it draws (:func:`tvbo.run.results.units.unit_of`), which is the coordinate the channel names or, where *values*, the layer's output. ``None`` where the figure rescales or transforms the quantity, since what it draws is then in no declared unit."""
    from tvbo.run.results.units import declaring_container, unit_of

    shown = _shown_as(layer, channel)
    if "unit" in shown:
        return shown["unit"]
    name = layer[channel] or (layer["output"] if values else None)
    transformed = layer["transform"] or layer["ref_transform"]
    if name is None or not layer["container"] or transformed or shown.get("factor", 1.0) != 1.0:
        return None
    return unit_of(declaring_container(layer["container"], base_dir), name)


def label_units(drawables, unit_format: str | None, base_dir) -> None:
    """Put the unit of what each axis and colour bar shows behind its label, in place, across panels, insets and grid cells: the theme's ``unit_format`` of the unit's symbol, from the first layer drawn on the axis (:func:`_shown_unit`). An empty or blank label stays as it is, and each label of a custom drawer takes the unit of the first layer that encodes its channel. The layers a custom drawer is handed carry the same text as ``unit_text``, by channel, for the axes the drawer makes itself."""
    from tvbo.specify.units.spellings import unit_to_symbol

    def text(layer, channel, values=False):
        symbol = unit_to_symbol(_shown_unit(layer, channel, values, base_dir)) if unit_format else ""
        return unit_format.format(symbol) if symbol else ""

    def write(labels, slot, layer, channel, values=False):
        if (labels.get(slot) or "").strip():
            labels[slot] += text(layer, channel, values)

    for drawable in drawables:
        layers, kind, twin = drawable["layers"], drawable["kind"], drawable.get("twin")
        drawn = [layer for layer in layers if not layer.get("twin")]
        for layer in layers if kind == "custom" else ():
            layer["unit_text"] = {channel: text(layer, channel) for channel in "xyz" if layer[channel]}
        for channel in "xyz" if drawn else "":
            first = next((layer for layer in drawn if layer[channel]), drawn[0]) if kind == "custom" else drawn[0]
            values = kind == "cartesian" and channel == first["value_channel"]
            for labels in (drawable["axopts"], drawable["post_axopts"]):
                write(labels, f"{channel}label", first, channel, values)
        painted = next((layer for layer in layers if is_shaded(layer)), None)
        if painted:
            write(drawable, "colorbar_label", painted, "color", painted["value_channel"] == "color")
        if kind == "colorbar" and drawable["ctx"] and drawable["ctx"]["layers"]:
            write(drawable["ctx"]["opts"], "label", drawable["ctx"]["layers"][0], "color", True)
        second = next((layer for layer in layers if layer.get("twin")), None)
        for labels in (twin["axopts"], twin["post"]) if twin else ():
            write(labels, "ylabel", second, "y", True)
        label_units(drawable["insets"], unit_format, base_dir)


def _frame_role(layer, animation) -> str | None:
    """This layer's declared frame role, or ``None`` for a figure that does not animate.

    The role is resolved here rather than in the template so the emitted script carries a decision, not a rule to re-derive. An undeclared role stays ``None`` and the script reads it off the opened data — the dimension a layer carries is only knowable once the container is open, which is after codegen. A `stream` layer is `static` unless declared: it draws the model's field, which no frame changes.
    """
    if animation is None:
        return None
    declared = getattr(layer, "frame", None)
    if not declared and str(getattr(layer, "mark", None) or "") == "stream":
        return "static"
    return str(declared) if declared else None


SHARED_SCALE = tuple(COLORBAR_PANEL_DIRECTIVES[a] for a in (*SCALE_ATTRS, "center"))
"""What a member of a ``share_color`` group declares for the whole group, in the names a colour bar's options and a heatmap layer's style both carry: a colour bar any of them, a heatmap layer its ``colormap`` and, in ``style.opts``, its two ends and ``center``."""

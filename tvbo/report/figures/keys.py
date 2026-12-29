"""The keys panels share: one legend for the same entries and one scale for the same colours."""

from __future__ import annotations

from tvbo.report.figures.layers import SHARED_SCALE, PrintedLabel
from tvbo.report.figures.plain import enum_value
from tvbo.specify.records import keyed_items


def keyed_panels(figure) -> dict:
    """``{key panel: [panels it keys]}`` for every ``kind: legend`` panel that names ``panels``, refused where one is unknown, draws no marks of its own, or stands beside entries typed by hand."""
    panels = dict(keyed_items(figure.panels, "panels"))
    keyed = {}
    for key, panel in panels.items():
        legend = getattr(panel, "legend", None)
        sources = [str(s) for s in (getattr(legend, "panels", None) or [])]
        if not sources:
            continue
        if enum_value(getattr(panel, "kind", None)) != "legend":
            raise ValueError(
                f"panel {key}: `legend.panels` names what a `kind: legend` panel keys; a panel's own key takes its entries from its own marks."
            )
        typed = [slot for slot in ("labels", "colors", "linestyles", "markers", "handles") if getattr(legend, slot, None)]
        if typed:
            raise ValueError(
                f"panel {key}: `legend.panels` takes labels and looks from the marks, so {', '.join(f'`{t}`' for t in typed)} beside it would be ignored."
            )
        stray = [
            s
            for s in sources
            if s not in panels or enum_value(getattr(panels[s], "kind", None)) in ("legend", "colorbar", "grid")
        ]
        if stray:
            raise ValueError(
                f"panel {key}: `legend.panels` names {stray}, which are not panels that draw marks; the figure has {list(panels)}."
            )
        keyed[key] = sources
    return keyed


def key_entries(layers, key, axopts, keyed: bool = False) -> dict:
    """The key-entry directives the layers of panel *key* declare: the labels keyed by their marker alone, and the declared ``order`` with each label written as a template standing for the labels printed from it.

    Refused where the panel draws no key and no free-standing one names it (*keyed*), since the entry they shape is never drawn.
    """
    labels = [layer["style"].get("label") for layer in layers]
    markers = [label for label, layer in zip(labels, layers, strict=True) if layer.get("legend_marker")]
    printed = [label for label in labels if isinstance(label, PrintedLabel)]
    if (markers or printed) and not (axopts.get("legend") or keyed):
        slots = [slot for slot, stated in (("legend_marker", markers), ("label_used", printed)) if stated]
        raise ValueError(
            f"panel {key}: {' and '.join(f'`{s}`' for s in slots)} shape an entry of the key, and the panel declares no `legend`."
        )
    order = _printed_order(axopts.get("legend_order"), printed)
    return {**({"key_markers": markers} if markers else {}), **({"legend_order": order} if order else {})}


def _printed_order(order, printed) -> list:
    """A key's declared *order* with each label written as a template standing for the labels *printed* from it."""
    return [match for name in order or [] for match in ([p for p in printed if p == name] or [name])]


def shared_keys(keyed: dict, panels: list[dict]) -> list[dict]:
    """The free-standing keys of :func:`keyed_panels` as the template draws them: the key's panel, each panel it keys with the labels keyed there by their marker alone, the key's options, and whether a keyed panel may stand as its placeholder, which leaves the key without that panel's marks."""
    by_key = {p["key"]: p for p in panels}
    keys = []
    for key, sources in keyed.items():
        drawn = [by_key[s] for s in sources]
        labels = [layer["style"].get("label") for p in drawn for layer in p["layers"]]
        opts = by_key[key]["ctx"]["opts"]
        order = _printed_order(opts.get("order"), [label for label in labels if isinstance(label, PrintedLabel)])
        markers = [(p["twin"]["entries"] if p.get("twin") else p["axopts"]).get("key_markers") for p in drawn]
        keys.append(
            {
                "key": key,
                "sources": list(zip(sources, markers, strict=True)),
                "opts": {**opts, **({"order": order} if order else {})},
                "partial": any(p["placeholder"] for p in drawn),
            }
        )
    return keys


def legend_kwargs(directives: dict) -> dict:
    """A panel's resolved legend directives as the keyword arguments of the backend's legend call; an unstated one is left to the theme."""
    out = {"loc": directives["legend"]} if isinstance(directives["legend"], str) else {}
    for directive, kwarg, cast in (
        ("legend_frame", "frameon", bool),
        ("legend_columns", "ncols", int),
        ("legend_title", "title", str),
        ("legend_handle_length", "handlelength", float),
    ):
        if directives.get(directive) is not None:
            out[kwarg] = cast(directives[directive])
    return out


def _nested(drawable):
    """*drawable* and every inset and grid cell inside it, at any depth."""
    yield drawable
    for inset in drawable["insets"]:
        yield from _nested(inset)


def _colour_members(drawable, where):
    """What *drawable* puts on the scale of the ``share_color`` group *where* names, as ``(member, the scale it declares, its name in an error, the layers it reads)``: each heatmap layer it draws, and itself when it is a colour bar.

    A kind a drawer paints (``_DRAWER_KINDS``) is refused, since its drawing takes no limits from a group; a ``grid`` is not, since it only holds cells, each a drawable of its own.
    """
    kind, key = drawable["kind"], drawable["key"]
    if drawable["drawer"] and kind != "grid":
        raise ValueError(
            f"{where}: {key!r} is a {kind} panel, whose drawing takes no limits from a group; a group sets the scale of heatmap layers and colour bars."
        )
    for layer in drawable["layers"]:
        if layer["mark"] == "heatmap":
            yield (
                layer,
                {a: layer["style"].get(a) for a in SHARED_SCALE},
                f"heatmap layer {layer['output']!r} in {key!r}",
                [layer],
            )
    if kind == "colorbar":
        ctx = drawable["ctx"]
        yield drawable, {a: ctx["opts"].get(a) for a in SHARED_SCALE}, f"colour bar {key!r}", ctx["layers"]


def share_groups(figure, slot) -> list[list[str]]:
    """The panel keys of each group the figure's ``share_<slot>`` lists, each entry split at its commas, blanks dropped."""
    return [[k.strip() for k in str(g).split(",") if k.strip()] for g in (getattr(figure, f"share_{slot}", None) or [])]


def shared_colour_groups(figure, panels) -> list[dict]:
    """Each ``share_color`` group of *figure* as the arguments of :func:`shared_colour_limits`: the layers its values are pooled from and the scale its members declare.

    A group reaches every heatmap layer and every ``kind: colorbar`` drawable in its panels, their insets and grid cells included (:func:`_colour_members`), and marks each with the group's index under ``colour_group``, which the emitted script draws it at. Refused, naming the group: a key that is no panel of the figure, a panel in two groups, a panel that draws no heatmap and holds no colour bar, a group that reads no layer, and two members declaring one end, rule, colormap or centre of the scale differently.
    """
    drawables = {p["key"]: p for p in panels}
    keyed = share_groups(figure, "color")
    entries = [",".join(keys) for keys in keyed]
    owner: dict = {}
    groups = []
    for index, (entry, keys) in enumerate(zip(entries, keyed, strict=True)):
        where = f"share_color group {entry!r}"
        layers, declared = [], {}
        for key in dict.fromkeys(keys):
            if key not in drawables:
                raise ValueError(f"{where}: there is no panel {key!r} in the figure.")
            if owner.setdefault(key, index) != index:
                raise ValueError(
                    f"{where}: panel {key!r} is in two `share_color` groups, this one and {entries[owner[key]]!r}; a panel is drawn on one colour scale."
                )
            members = [m for drawable in _nested(drawables[key]) for m in _colour_members(drawable, where)]
            if not members:
                raise ValueError(
                    f"{where}: panel {key!r} draws no heatmap and holds no colour bar, so it has no colour scale to share."
                )
            for member, scale, name, read in members:
                member["colour_group"] = index
                layers += read
                for attr, value in scale.items():
                    if value is None:
                        continue
                    first, by = declared.setdefault(attr, (value, name))
                    if first != value:
                        raise ValueError(
                            f"{where}: {by} declares `{attr}: {first}` and {name} `{attr}: {value}`; the group is drawn on one scale, so declare it once, or alike."
                        )
        if not layers:
            raise ValueError(
                f"{where}: none of its heatmaps and colour bars reads a layer, so there are no values to set its scale from."
            )
        groups.append({"layers": layers, "scale": {attr: value for attr, (value, _) in declared.items()}})
    return groups

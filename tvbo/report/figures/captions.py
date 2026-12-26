"""The numbers, letters and sentences written on a figure and in its caption."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

from tvbo.report.figures.blocks import fill_fields
from tvbo.report.figures.containers import load_layer, load_scalar
from tvbo.report.figures.layers import PrintedLabel, UsedOnly, resolve_layer
from tvbo.report.figures.plain import as_plain, enum_value, plain_items
from tvbo.report.figures.theme import letter_case, resolve_colors, theme_spec
from tvbo.specify.records import as_list


def format_fields(text: str, layer: dict) -> str:
    """*text* with its format fields filled from the resolved *layer*, for a number a figure prints (public API, imported by the emitted script).

    A positional field (``{:.2f}``) prints the layer's one number (:func:`load_scalar`); a field naming a dimension the layer selects on prints the label selected there, text or number (:func:`_selected_label`); any other named field (``{spearman:.2f}``) prints that output of the layer's container, matched as a layer's ``output`` is and read at the layer's selection, so one label can state several numbers of one result.
    """

    def read(name):
        if name in (layer.get("sel") or {}):
            return _selected_label(layer, name)
        return load_scalar({**layer, "output": name} if name else layer)

    return fill_fields(text, read)


def _selected_label(layer: dict, dim: str):
    """The label along *dim* a resolved *layer* selects, as its container holds it: the nearest sampled value under a number, never the number asked for."""
    if not layer.get("output"):
        raise ValueError(
            f"a printed field names {dim!r}, which {layer.get('container')} is selected on, but the reference names no `output` to read the label from."
        )
    da = load_layer(layer)
    if dim not in da.coords or da.coords[dim].size != 1:
        raise ValueError(
            f"output {layer['output']!r} of {layer.get('container')} keeps no single label along {dim!r}, so a printed field cannot name it."
        )
    return da.coords[dim].values.item()


_ANNOT_LOC = {
    "upper left": (0.03, 0.95),
    "upper right": (0.97, 0.95),
    "lower left": (0.03, 0.05),
    "lower right": (0.97, 0.05),
    "center": (0.5, 0.5),
}


def panel_annotations(panel, base_dir=Path(".")) -> list:
    """Resolve ``Panel.annotations`` into ``[{text, x, y, xycoords, layer, ...}]``, ``xycoords`` naming the units of ``x``, ``y`` and an arrow's offset as ``ax.annotate`` does: ``"axes fraction"``, or ``"data"`` where the annotation declares ``coordinate_system: data``.

    An annotation with a ``used:`` binding carries its resolved layer, so the emitted script reads the number out of the container and formats ``text`` with it — a panel's printed statistic is computed from the run, never typed into the spec. A data position has no default and no named corner, so ``coordinate_system: data`` without both ``x`` and ``y``, or beside ``loc``, is refused.
    """
    out = []
    for a in getattr(panel, "annotations", None) or []:
        if _in_caption(a):
            if getattr(a, "significance", None) is not None:
                raise ValueError(
                    f"annotation {a.text!r} of panel {getattr(panel, 'panel_key', '?')!r} declares `significance` with `placement: caption`: the asterisks belong to a label drawn on the panel, and a caption states the test in words."
                )
            continue
        loc = getattr(a, "loc", None)
        xycoords = "data" if enum_value(getattr(a, "coordinate_system", None)) == "data" else "axes fraction"
        if xycoords == "data" and (loc is not None or getattr(a, "x", None) is None or getattr(a, "y", None) is None):
            raise ValueError(
                f"annotation {a.text!r} of panel {getattr(panel, 'panel_key', '?')!r} declares `coordinate_system: data`, which places it at an `x` and a `y` in the data's units: give both, and no `loc`, which names a corner of the axes."
            )
        if loc in _ANNOT_LOC:
            x, y = _ANNOT_LOC[loc]
        else:
            x = a.x if getattr(a, "x", None) is not None else 0.5
            y = a.y if getattr(a, "y", None) is not None else 0.95
        used = getattr(a, "used", None)
        layer = resolve_layer(UsedOnly(used), "cartesian", base_dir, planned=True) if used is not None else None
        arrow = [float(v) for v in (getattr(a, "arrow", None) or [])] or None
        tail_used = getattr(a, "tail_used", None)
        tail = None
        if tail_used is not None and getattr(a, "tail_x", None) is not None:
            tail = {"x": float(a.tail_x), "layer": resolve_layer(UsedOnly(tail_used), "cartesian", base_dir, planned=True)}
        text_kwargs = resolve_colors(
            {k: getattr(a, k) for k in ("rotation", "ha", "va", "size", "color") if getattr(a, k, None) is not None}
        )
        if getattr(a, "font_weight", None) is not None:
            text_kwargs["weight"] = enum_value(a.font_weight)
        text_kwargs.setdefault("ha", "center")
        text_kwargs.setdefault("va", "center")
        frame = bool(getattr(a, "frame", None))
        if frame and (arrow or tail):
            raise ValueError(
                f"annotation {a.text!r} of panel {getattr(panel, 'panel_key', '?')!r}: `frame` boxes a label that stands alone, and this one points along an arrow."
            )
        out.append(
            {
                "text": a.text,
                "x": x,
                "y": y,
                "xycoords": xycoords,
                "layer": layer,
                "arrow": arrow,
                "tail": tail,
                "significance": _significance(a, base_dir),
                "backdrop": getattr(a, "backdrop", None) is not False,
                **({"frame": True} if frame else {}),
                "kwargs": text_kwargs,
            }
        )
    return out


SIGNIFICANCE_LEVELS = (0.05, 0.01, 0.001)
"""The thresholds an annotation's ``significance`` counts asterisks against when it declares none."""


def panel_title(panel, key, base_dir) -> str | None:
    """The heading of a panel, its named fields printed from the outputs and selected labels of ``title_used`` where it declares one; ``label`` is the older spelling a spec may still carry."""
    title, used = getattr(panel, "title", None), getattr(panel, "title_used", None)
    if used is None:
        return title or getattr(panel, "label", None)
    if not title:
        raise ValueError(f"panel {key}: `title_used` fills the fields of a `title`, and the panel declares none.")
    return PrintedLabel(title, resolve_layer(UsedOnly(used), "cartesian", base_dir, planned=True))


def _significance(annotation, base_dir=Path(".")) -> dict | None:
    """An annotation's ``significance`` as ``{layer, levels}``: where the render script reads the p-value, and the thresholds it sets one asterisk for."""
    declared = getattr(annotation, "significance", None)
    if declared is None:
        return None
    levels = [float(v) for v in (getattr(declared, "levels", None) or SIGNIFICANCE_LEVELS)]
    if any(not 0.0 < v < 1.0 for v in levels):
        raise ValueError(
            f"annotation {annotation.text!r}: every `significance.levels` threshold lies strictly between 0 and 1, got {levels}."
        )
    return {"layer": resolve_layer(UsedOnly(declared.used), "cartesian", base_dir, planned=True), "levels": levels}


def significance_marks(p_value: float, levels=SIGNIFICANCE_LEVELS) -> str:
    """The asterisks a p-value earns: one per threshold in *levels* it is below (public API)."""
    return "*" * sum(p_value < float(level) for level in levels)


def _in_caption(annotation) -> bool:
    """Whether *annotation* is written into the caption (``placement: caption``) rather than drawn."""
    return str(getattr(annotation, "placement", None) or "panel") == "caption"


def _binding_key(annotation) -> tuple[str, str]:
    """What makes two bound caption annotations one statement: the template text and the data reference it is formatted with.

    The rendered sentence cannot tell them apart: two outputs may hold the same number.
    """
    import json

    return (str(annotation.text), json.dumps(as_plain(annotation.used), sort_keys=True, default=str))


def _caption_annotations(panel, base_dir) -> list[tuple]:
    """What a panel's ``placement: caption`` annotations, and those of its insets and grid cells, add to its caption clause, as ``(identity, sentence)`` pairs, each ``text`` formatted with the value its ``used:`` binding reads under *base_dir*.

    The identity is what a sibling panel's annotation must share to be the same statement: :func:`_binding_key` for a bound annotation, the sentence itself for a literal one. Without *base_dir* a bound text keeps its format field (``N={:.0f}``). A binding whose container is absent contributes nothing when the panel declares a ``placeholder``, since the panel then draws that label instead of the data; without one it raises, as rendering the panel would.
    """
    sentences = []
    owners = [
        panel,
        *(inset for _, inset in plain_items(getattr(panel, "insets", None))),
        *(getattr(panel, "cells", None) or []),
    ]
    for owner, a in ((o, a) for o in owners for a in getattr(o, "annotations", None) or []):
        if not _in_caption(a):
            continue
        used = getattr(a, "used", None)
        literal = _sentence(str(a.text))
        if used is None:
            sentences.append((literal, literal))
            continue
        key = _binding_key(a)
        if base_dir is None:
            sentences.append((key, literal))
            continue
        placeholder = getattr(owner, "placeholder", None) or getattr(panel, "placeholder", None)
        layer = resolve_layer(UsedOnly(used), "cartesian", Path(base_dir))
        if not layer.get("container"):
            if placeholder:
                continue
            raise FileNotFoundError(
                f"caption annotation {a.text!r} of panel {getattr(panel, 'panel_key', '?')!r} reads a container that is not under {base_dir}, and the panel declares no placeholder."
            )
        sentences.append((key, _sentence(format_fields(str(a.text), layer))))
    return sentences


def _group_letter(key):
    """The paper letter a mosaic key belongs to: its leading alphabetic run, so ``f1``, ``f2`` and ``f`` are all panel (f)."""
    text = str(key)
    head = "".join(itertools.takewhile(str.isalpha, text))
    return head or text


def letter_identity(number, key, seen=None):
    """The letter a panel carries — its ``number`` override, else the paper letter of its mosaic ``key`` — or None when the override suppresses it (``false``/``none``/``""``: many cells under one paper letter).

    Pass *seen* to letter a group once: keys sharing a leading letter (``f1``, ``f2``, ...) are one paper panel, so only the first cell of the group draws it. Without *seen* every key answers for itself.

    Shared by :func:`build_context` (which formats it onto the figure) and the caption composer, so a caption's ``(a)`` can never disagree with the letter drawn on the panel.
    """
    if number is not None and str(number).lower() in ("false", "none", ""):
        return None
    if number is not None:
        if seen is not None:
            seen.add(_group_letter(key))  # an explicit letter still spends the group, or a sibling cell draws a second one
        return number
    ident = _group_letter(key)
    if seen is None:
        return ident
    if ident in seen:
        return None
    seen.add(ident)
    return ident


def mosaic_layout(layout: str):
    """The mosaic bsplot is handed: the layout string as-is, or a nested list when its rows are whitespace-separated.

    A row of single characters is the compact form and stays a string. Writing a row as tokens (``f1 f1 f2 f2``) is what lets a mosaic name its cells beyond one character, which is how several cells declare themselves parts of one paper panel. The two are told apart by a row holding more than one token, so surrounding whitespace of either kind leaves a compact layout compact.
    """
    rows = [row for row in layout.split("\n") if row.strip()]
    if not any(len(row.split()) > 1 for row in rows):
        return layout
    grid = [row.split() for row in rows]
    if len({len(row) for row in grid}) != 1:
        raise ValueError("every row of a token mosaic must hold the same number of cells")
    return grid


def panel_layout_order(figure) -> list[str]:
    """Panel keys in reading order — first appearance in the ``layout`` mosaic, then any declared panel the mosaic omits, so a caption walks panels the way a reader meets them."""
    declared = [k for k, _ in plain_items(figure.panels)]
    layout = getattr(figure, "layout", None)
    if not layout:
        return declared
    grid = mosaic_layout(str(layout).replace("/", "\n"))
    cells = itertools.chain.from_iterable(grid) if isinstance(grid, list) else str(grid)
    order: list[str] = []
    for cell in cells:
        if cell in declared and cell not in order:
            order.append(cell)
    for k in declared:
        if k not in order:
            order.append(k)
    return order


def _used_source(used) -> tuple:
    """``(source, output)`` for a layer's ``used:`` DataRef — ``("analysis y", "fc")`` — or ``(None, None)`` for a local/unbound layer.

    Split rather than pre-joined so a panel drawing several outputs of ONE analysis (a density with its mean and a reference line on it) names that analysis once. An output that merely repeats its analysis's own name is dropped: it says one thing twice.
    """
    if used is None:
        return None, None
    out = getattr(used, "output", None)
    for attr, word in (("experiment", "experiment"), ("analysis", "analysis")):
        val = getattr(used, attr, None)
        if val:
            return f"{word} {val}", (str(out) if out and str(out) != str(val) else None)
    iri = getattr(used, "iri", None)
    return (Path(str(iri)).name, str(out) if out else None) if iri else (None, None)


def _panel_descriptor(panel) -> str:
    """What a panel draws, read from its spec: the caption clause of a panel whose letter carries no authored description (:func:`compose_caption`).

    From each layer's ``mark`` + ``encoding`` (which quantity is on which axis) and its ``used:`` DataRef (which run/analysis it came from), so the description follows the figure: move a panel or rebind a layer and the sentence changes with it. Units live in the runtime container and are folded in by the renderer, not typed here.

    Clauses are deduplicated. A grid draws one binding per CELL — the same frames laterally and then medially, one analysis per row — so listing them undeduplicated repeated a single source once per cell and buried the authored caption behind eight identical phrases.
    """
    kind = str(getattr(panel, "kind", "") or "")
    if kind == "image":
        src = getattr(panel, "source", None)
        return f"rendered from {Path(str(src)).name}" if src else ""
    if kind == "equation":
        src, _ = _used_source(getattr(getattr(panel, "equation", None), "used", None))
        return f"equations from {src}" if src else kind
    # A grid's cells all draw the same kind, which names them better than "grid" does.
    cell_kind = str(getattr(getattr(panel, "cell", None), "kind", "") or "") if kind == "grid" else ""

    by_source: dict = {}
    for layer in as_list(getattr(panel, "layers", None)):
        enc = getattr(layer, "encoding", None)
        x = getattr(enc, "x", None) if enc else None
        y = getattr(enc, "y", None) if enc else None
        z = getattr(enc, "z", None) if enc else None
        mark = str(getattr(layer, "mark", None) or "")
        shape = mark or ("" if kind == "custom" else "line")  # a custom drawer decides how an unmarked layer looks
        src, out = _used_source(getattr(layer, "used", None))
        if kind == "custom" and not (mark or x or y or z):
            continue  # a layer that only hands its data to the drawer says nothing structural; the authored description says what is drawn
        if kind == "heatmap":
            body = f"{y or x or 'field'} as a matrix"
        elif mark == "rule":
            # A rule's subject is the VALUE it stands at, not the axis it crosses.
            body = f"rule at {out or y or x or 'a value'}"
        elif z:
            body = f"{mark or 'trajectory'} of {y} vs {x} vs {z}"
        elif x and y:
            body = f"{shape} of {y} vs {x}" if shape else f"{y} vs {x}"
        elif y or x:
            body = f"{shape} of {y or x}" if shape else f"{y or x}"
        else:
            body = cell_kind or mark or kind
        if out and mark != "rule" and out not in body:
            body += f" ({out})"
        clauses = by_source.setdefault(src or "", [])
        if body and body not in clauses:
            clauses.append(body)
    return "; ".join(", ".join(c) + (f" from {s}" if s else "") for s, c in by_source.items())


def _sentence(text: str) -> str:
    """Trim and terminate a clause with a single period, for concatenation into a caption."""
    text = (text or "").strip()
    if not text:
        return ""
    return text if text.endswith((".", "!", "?", ":")) else text + "."


def compose_caption(figure, base_dir=None, *, titled: bool = True) -> str:
    """Compose a figure's caption from its spec — the published item it follows, the authored lead, and one clause per panel.

    Each panel contributes ``(letter) label <Panel.description> <caption annotations>`` in the order of the letters, the caption annotations' numbers read from the containers under *base_dir* (:func:`_caption_annotations`), the letter taken from the same identity the panel draws (:func:`letter_identity`) so caption and figure cannot disagree. Cells sharing a paper letter share its clause, each adding only what the clause does not already say, so a grid does not repeat one descriptor per cell and a sibling's authored prose is not dropped with its letter. A sibling that authors no prose and derives no descriptor contributes nothing at all: its drawn title is a label on the figure, not a sentence in the caption. A lettered panel no part of which says anything gets no clause, so its letter does not stand alone. Only where no cell of a letter has a description does the clause state what the panel's layers draw instead (:func:`_panel_descriptor`), so a caption never says one thing twice. Where the figure has a description and none of its panels has one, that description is the whole account of the panels and only their caption annotations join it. The authored ``Figure.description`` (lead) and ``Panel.description`` (per-panel interpretation) are the only parts a human writes. *titled* opens the caption with the bold ``Figure.label``; a float that a document numbers itself leaves it out.
    """
    spec_by_key = {k: p for k, p in plain_items(figure.panels)}
    case = theme_spec(figure).get("panel_number_case")  # the drawn letter's case, so `(A)` in the caption is `A` on the panel
    lead: list[str] = []
    label = getattr(figure, "label", None)
    if label and titled:
        lead.append(f"**{str(label).strip()}.**")  # journal convention: a bold figure title
    published = getattr(figure, "published_item", None)
    if published is not None:
        lead.append(f"After {published.item} of @{published.reference}.")
    lead.append(_sentence(getattr(figure, "description", None) or ""))
    clauses: list[list] = []  # [rank of the letter, text]
    seen: set[str] = set()
    described = {_group_letter(key) for key, panel in spec_by_key.items() if getattr(panel, "description", None)}
    told_once = bool(lead[-1]) and not described
    group_clause: dict[str, int] = {}
    # What each group's clause has already said, by the identity of each part (its text, or a bound annotation's template and reference), never by containment in the clause TEXT: a cell called "network" would lose its name to an earlier sentence that merely used the word.
    group_parts: dict[str, set] = {}
    for key in panel_layout_order(figure):
        panel = spec_by_key.get(key)
        if panel is None:
            continue
        ident = letter_case(letter_identity(getattr(panel, "number", None), key, seen), case)
        group = _group_letter(key)
        authored = [
            "" if told_once else _sentence(getattr(panel, "label", None) or ""),
            "" if told_once or group in described else _sentence(_panel_descriptor(panel)),
            _sentence(getattr(panel, "description", None) or ""),
        ]
        parts = [(s, s) for s in authored] + _caption_annotations(panel, base_dir)
        said = group_parts.setdefault(group, set())
        if ident is not None:
            group_clause[group] = len(clauses)
            said.update(k for k, s in parts if s)
            text = f"**({ident})** {' '.join(s for _, s in parts if s)}".strip()
            clauses.append([(len(str(ident)), str(ident).lower()), text])
            continue
        # A cell of a paper panel already lettered, or whose letter the author suppressed: it shares that panel's clause.
        index = group_clause.get(group)
        # A sibling joins the clause for what it SAYS, never for its own title: a grid whose cells are titled and whose prose is authored once on the lettered cell would otherwise append a run of bare labels ("... power grid. spiking neurons. mean field.") that reads as debris rather than as caption.
        carried = [s for k, s in parts[1:] if s and k not in said]
        fresh = " ".join([s for k, s in parts[:1] if s and k not in said] + carried) if carried else ""
        if not fresh:
            continue
        said.update(k for k, s in parts if s)
        if index is None:
            group_clause[group] = len(clauses)
            clauses.append([clauses[-1][0] if clauses else (0, ""), fresh])
        else:
            clauses[index][1] = f"{clauses[index][1]} {fresh}".strip()
    said_nothing = re.compile(r"\*\*\([^)]*\)\*\*")
    told = [text for _, text in sorted(clauses, key=lambda clause: clause[0]) if not said_nothing.fullmatch(text)]
    return " ".join(" ".join(lead + told).split())

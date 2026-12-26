"""Selects from a labelled array by what a `sel` states."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from tvbo.specify.records import keyed_items
from tvbo.specify.sources.cells import trim_to_cell
from tvbo.specify.sources.labelled import WHOLE_RUN_AXIS, index_bare_axes, is_numeric, resolve_dim
from tvbo.specify.sources.references import reference_text


def _is_unordered_number_axis(index) -> bool:
    """Whether *index* holds distinct numbers in neither rising nor falling order, as a sweep over values declared in another order does; xarray's ``method="nearest"`` refuses such an axis even for a value it holds. An axis that repeats a number is left to xarray, which refuses it, since that number names no one entry."""
    ordered = index.is_monotonic_increasing or index.is_monotonic_decreasing
    return index.dtype.kind in "iuf" and index.is_unique and not ordered


def _at_nearest(da, axis: str, labels, value):
    """*da* at the entries along *axis* whose number in *labels* lies nearest *value*: one entry for a number, which drops the axis, and one per number of a list, which keeps it. A NaN label, the padding of a branch, matches nothing."""
    import numpy as np

    numbers = np.asarray(labels, dtype=float)
    at = [int(np.nanargmin(np.abs(numbers - float(v)))) for v in (value if isinstance(value, (list, tuple)) else [value])]
    return da.isel({axis: at if isinstance(value, (list, tuple)) else at[0]})


def select_labeled(
    da, sel: Mapping[str, object] | None, cells: Collection[str] = (), skipped: Collection[str] = (), values: bool = True
):
    """Apply a label-keyed ``.sel`` to ``da``, never positional.

    Each entry selects along a dimension by coordinate label (``method="nearest"`` for a numeric selection, e.g. the sampled K on a continuous sweep; exact for a label, and for the cells of an exploration whose every cell is a whole run, whose axis is marked ``each_cell: run`` (:data:`WHOLE_RUN_AXIS`), so a cell that was never run is refused rather than answered with its neighbour, and for a :class:`Label` read from a reference, on an axis or coordinate that holds labels, :func:`_select_label`).
    A selection key that is a *non-dimension* coordinate defined along a single dimension is honoured too (the operating-point-out-of-a-branch case: the container is dimmed by ``branch_point`` with ``K`` a coordinate along it) — the nearest index along that coordinate is taken. An array read from a container whose cells were padded onto one grid comes back with the padding taken off, its marks kept along *cells* for a reader that takes those cells one at a time and taken off along *skipped* for one that skips the padding there itself, and the machines its cells name kept unread for a read of no *values* (:func:`trim_to_cell`); any other array comes back unchanged for an empty sel.
    """
    if not sel:
        return trim_to_cell(da, cells, skipped, values)
    import numpy as np

    da = index_bare_axes(da, {dim: value for dim, value in sel.items() if not isinstance(value, Label)})
    laid = {}
    for dim, value in sel.items():
        dim = resolve_dim(da, dim)
        if isinstance(value, Label):
            da = _select_label(da, dim, value, laid)
        elif dim in da.dims and da[dim].attrs.get(WHOLE_RUN_AXIS) == "run":
            missing = [v for v in (value if isinstance(value, (list, tuple)) else [value]) if v not in da.indexes[dim]]
            if missing:
                raise KeyError(
                    f"cross-experiment sourcing: no cell at {dim} = {', '.join(map(repr, missing))}; the whole-run cells gathered hold {da[dim].values.tolist()}."
                )
            da = da.sel({dim: value})
        elif dim in da.dims and is_numeric(value) and _is_unordered_number_axis(da.indexes[dim]):
            da = _at_nearest(da, dim, da.indexes[dim], value)
        elif dim in da.dims:
            da = da.sel({dim: value}, method="nearest" if is_numeric(value) else None)
        elif dim in da.coords:
            coord = da.coords[dim]
            if coord.ndim != 1:
                raise ValueError(
                    f"cross-experiment sourcing: cannot select on coordinate '{dim}' "
                    f"with {coord.ndim} dimensions; sel supports 1-D coordinates only."
                )
            axis = coord.dims[0]
            if is_numeric(value):
                da = _at_nearest(da, axis, coord.values, value)
            else:
                wanted = value if isinstance(value, (list, tuple)) else [value]
                mask = np.isin(np.asarray(coord.values), np.asarray(wanted))
                da = da.isel({axis: np.flatnonzero(mask)})
        else:
            raise KeyError(
                f"cross-experiment sourcing: selection key '{dim}' is neither a "
                f"dimension nor a coordinate of the sourced array (dims {tuple(da.dims)}, "
                f"coords {tuple(da.coords)})."
            )
    return trim_to_cell(da, cells, skipped, values)


@dataclass(frozen=True)
class Label:
    """A ``sel`` label read from a reference (``sel: {dim: {used: ...}}``) once that reference is resolved (:func:`with_referenced_labels`), one label or a labelled array of them, which :func:`select_labeled` matches exactly, a float label within roundoff (:func:`_select_label`); *source* names the reference."""

    label: Any
    source: str = "a reference"


def sel_dict(ref) -> dict:
    """``DataRef.sel`` (a collection of ``Argument``) as a plain ``{dim: value}`` mapping.

    The Argument name is the dimension/coordinate; its ``value`` the coordinate label.
    Keyed by name, never positional. Empty when the reference carries no ``sel``.

    Both spellings resolve: the keyed dict a study writes (``sel: {variable: phi}``) and the list of Arguments a dataclass build produces. An entry that reads its label from a reference is its :class:`Label` once :func:`with_referenced_labels` resolved it, and refused by name before, since only a reader that resolves references (:func:`resolve_dataref`) can read it.
    """
    return {name: _sel_label(ref, name, arg) for name, arg in sel_items(ref)}


def sel_items(ref) -> list:
    """``(dim, entry)`` for each named entry of *ref*'s ``sel``, in either spelling (:func:`tvbo.specify.records.keyed_items`), the dim a plain ``str`` and the entry as written."""
    return [(str(name), arg) for name, arg in keyed_items(getattr(ref, "sel", None), "sel") if name is not None]


def sel_entry(ref, dim: str):
    """The entry *ref*'s ``sel`` holds for *dim* as written, or ``None`` when it holds none: a label, an ``Argument`` that gives one or reads it from a reference (``used``), or the :class:`Label` :func:`with_referenced_labels` read. Nothing is resolved."""
    return dict(sel_items(ref)).get(dim)


def label_references(ref) -> list:
    """The references *ref*'s ``sel`` entries read their labels from (``sel: {dim: {used: ...}}``), in entry order."""
    return [used for _, arg in sel_items(ref) if (used := getattr(arg, "used", None)) is not None]


def plain_label(value):
    """A ``sel`` label as a value, for a reader that takes one label or a list of them (a trial, a cohort's members, a network's nodes): what a :class:`Label` read from a reference holds, its one value where it holds one, along an axis or not, and a list where it holds several; any other label as it is."""
    import numpy as np

    if not isinstance(value, Label):
        return value
    labels = np.ravel(value.label).tolist()
    return labels[0] if len(labels) == 1 else labels


def _sel_label(ref, name, arg):
    """The label of *ref*'s ``sel`` entry *name*, refused by name when it is read from a reference that is not resolved yet."""
    used = getattr(arg, "used", None)
    if used is not None:
        raise ValueError(
            f"`sel` of {reference_text(ref)}: {str(name)!r} takes its label from {reference_text(used)}, which only a reader that resolves the reference (`resolve_dataref`) reads; read it through one, or give the label as written."
        )
    return getattr(arg, "value", arg)


def with_label_references(refs: list) -> list:
    """*refs*, each followed by the references its ``sel`` reads its labels from (:func:`label_references`), and theirs in turn: every reference a reader of *refs* depends on."""
    return [r for ref in refs for r in (ref, *with_label_references(label_references(ref)))]


def _select_label(da, dim: str, label: Label, laid: dict):
    """*da* at *label* along *dim*, a dimension or a one-dimensional coordinate, matched exactly, a float label within the roundoff by which two float labels name the same entry (:func:`tvbo.specify.elaboration.axis_labels.matching_labels`). *label* holds one label, or a labelled array of them, read from a reference of several values, which selects at each of its entries and lays the result along that array's own axes in place of *dim*: labels along one axis read from two references pick one point each, as the cells one container lists pick those cells of another's grid. *laid* maps each axis a label of several values laid out before to the reference it came from, and gains this one's.

    Refused, naming the labels held (:func:`tvbo.specify.elaboration.connections.labels_offered`): an axis that holds none, which would match a label against positions; several labels that carry no axis of their own; a label array laid along an axis *da* already holds other than the one it selects, from an earlier label or of its own, with other labels or another length, naming both, since the two would be paired by position; a label the axis does not hold, and one it holds more than once, each named with its reason.
    """
    import numpy as np
    import xarray as xr

    from tvbo.specify.elaboration.axis_labels import labels_agree, matching_labels
    from tvbo.specify.elaboration.connections import labels_offered

    values, source = label.label, label.source
    many = np.ndim(values) > 0
    if many and not isinstance(values, xr.DataArray):
        raise ValueError(
            f"`sel`: {dim!r} takes {np.size(values)} labels from {source}, which carry no axis of their own to lay the selection along; read the labels as a labelled array, one output of a run or an analysis."
        )
    values = values if many else xr.DataArray(values)
    wanted = np.ravel(values.values)
    told = f"the label{'s' if many else ''} {', '.join(map(repr, wanted[:5].tolist()))}"
    if dim in da.dims and dim not in da.coords:
        raise ValueError(
            f"`sel`: {dim!r} takes {told} from {source}, and the array holds no labels along it, so the label would be matched against positions."
        )
    if dim not in da.coords or da.coords[dim].ndim != 1:
        raise ValueError(
            f"`sel`: {dim!r} takes {told} from {source}, and is no axis or one-dimensional coordinate of the array (dims {list(da.dims)}, coords {list(da.coords)})."
        )
    coord = da.coords[dim]
    for axis in values.dims:
        if axis != coord.dims[0] and axis in da.dims and not labels_agree([values, da], axis):
            raise ValueError(
                f"`sel`: {dim!r} takes labels from {source} along {axis!r}, on which they hold {_axis_text(values, axis)} where {laid.get(axis, 'the array itself')} holds {_axis_text(da, axis)}, so the two would be paired by position; lay both on the same labels of {axis!r} first."
            )
    held = np.asarray(coord.values)
    counts, at = matching_labels(held, wanted)
    missing, twice = wanted[counts == 0].tolist(), wanted[counts > 1].tolist()
    if missing or twice:
        reasons = [
            f"{', '.join(map(repr, wrong[:5]))} {'are' if len(wrong) > 1 else 'is'} {why}"
            for wrong, why in ((missing, "not among"), (twice, "held more than once among"))
            if wrong
        ]
        raise ValueError(
            f"`sel`: {dim!r} takes {told} from {source}, of which {' and '.join(reasons)} the labels {labels_offered(missing + twice, held.tolist()) or '(none)'} the array holds along it."
        )
    index = xr.DataArray(
        at.reshape(values.shape), dims=values.dims, coords={k: v for k, v in values.coords.items() if k not in da.coords}
    )
    for axis in values.dims:
        laid.setdefault(axis, source)
    return da.isel({coord.dims[0]: index})


def _axis_text(da, axis: str) -> str:
    """How many entries *da* holds along *axis*, and their labels, for a refusal."""
    return f"{da.sizes[axis]} entries " + (
        f"labelled {da.coords[axis].values.tolist()[:5]}" if axis in da.coords else "unlabelled"
    )

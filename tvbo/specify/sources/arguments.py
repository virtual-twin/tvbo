"""The value an analysis or experiment argument is bound to, read from what it names."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tvbo.specify.records import as_list, keyed_items
from tvbo.specify.sources import dataref as _dref
from tvbo.specify.sources.dataref import MACHINE, machine_attrs, machine_of


def _slot(obj: Any, name: str, default: Any = None) -> Any:
    """Attribute or mapping item ``name``, tolerating both object and dict spellings."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    value = getattr(obj, name, default)
    return default if value is None else value


def _padded(objs: list, dims: list, points: list[tuple], where: str) -> list:
    """*objs*, labelled arrays or datasets each laid out at its entry of *points*, its values on *dims*, with every axis none of them carries a coordinate for padded at its end to the longest it is in any of them, NaN filling the gap and an integer or boolean variable that is padded becoming floating point.

    Any labelled axis keeps its coordinate, for the caller to join by label. An axis some of them carry a coordinate for and others do not is refused, naming the entries that do not, since their values could be matched neither by label nor by position.
    """
    for d in dict.fromkeys(d for o in objs for d in o.dims):
        missing = [point for o, point in zip(objs, points, strict=True) if d in o.dims and d not in o.coords]
        if missing and any(d in o.coords for o in objs):
            entries = "; ".join(", ".join(f"{k}={v}" for k, v in zip(dims, point, strict=True)) for point in missing)
            raise ValueError(
                f"{where}: {d!r} carries a coordinate on some entries and not on those at {entries}, so their values could be matched neither by label nor by position."
            )
    bare = {d for o in objs for d in o.dims if not any(d in p.coords for p in objs)}
    longest = {d: max(o.sizes.get(d, 0) for o in objs) for d in bare}
    return [_pad_end(o, {d: longest[d] - o.sizes[d] for d in bare if o.sizes.get(d, longest[d]) < longest[d]}) for o in objs]


def _pad_end(obj, short: dict):
    """*obj* padded with NaN at the end of each axis in *short* by its count, an integer or boolean variable on one of them becoming floating point."""
    if not short:
        return obj

    def floats(v):
        return v.astype(float) if v.dtype.kind in "biu" and set(v.dims) & set(short) else v

    obj = obj.map(floats) if hasattr(obj, "data_vars") else floats(obj)
    return obj.pad({d: (0, n) for d, n in short.items()})


def argument_value(arg, where: str, cells=(), skipped=(), **refs):
    """One declared argument's value: its literal ``value`` as written, the labelled array its ``used:`` reference names (:func:`tvbo.specify.sources.dataref.resolve_dataref`, given *refs*), or the arrays its ``stack`` names stacked into one (:func:`_stacked`).

    The one reading of an argument that an analysis and a parameter producer share, *where* naming the argument when it declares more than one of the three or its container cannot be found. *cells* are the axes an analysis maps over (``apply_on_dimension``), along which a ``used:`` read keeps the marks of a container whose cells were padded onto one grid, for each cell to be trimmed as it is taken (:func:`_per_entry`); *skipped* are the axes its function skips that padding along itself (:func:`_skipped_axes`), along which a ``used:`` read and each entry of a ``stack`` hand the padding over as NaN without its marks (:func:`tvbo.specify.sources.dataref.trim_to_cell`). A ``stack`` reads its entries whole along *cells*, refused where they reach the padding there, since the array it builds keeps no marks for each cell to be trimmed by.
    """
    used = _slot(arg, "used")
    value = _slot(arg, "value")
    stack = _slot(arg, "stack")
    if used is not None and value is not None:
        raise ValueError(
            f"{where}: `value` and `used` are mutually exclusive — an argument is either a literal or a sourced array."
        )
    if stack is not None and (used is not None or value is not None):
        raise ValueError(
            f"{where}: `stack` and `{'used' if used is not None else 'value'}` are mutually exclusive — a stacked argument takes its arrays from its entries."
        )
    if stack is not None:
        return _stacked(stack, where, skipped, **refs)
    return value if used is None else _resolved(used, where, cells=cells, skipped=skipped, **refs)


def _resolved(used, where: str, **refs):
    """The labelled array the DataRef *used* names (:func:`tvbo.specify.sources.dataref.resolve_dataref`, given *refs*), a missing or ambiguous container refused naming *where*."""
    try:
        return _dref.resolve_dataref(used, **refs)
    except (FileNotFoundError, _dref.AmbiguousContainerError) as e:
        raise type(e)(f"{where}: {e}") from e


def _stacked(stack, where: str, skipped: list, **refs):
    """The arrays a ``stack`` names, read as arguments are (:func:`argument_value`), the padding of cells along *skipped* left as NaN, and stacked into one labelled array along its declared ``dims``, under the rules ``ArgumentStack`` states."""
    import math

    import numpy as np
    import xarray as xr

    dims = [str(d) for d in as_list(_slot(stack, "dims"))]
    keys, arrays = [], []
    for position, item in enumerate(as_list(_slot(stack, "entries"))):
        labels = {str(k): _plain(_slot(v, "value")) for k, v in keyed_items(_slot(item, "labels"), "labels")}
        at = f"{where}, stack entry {labels or position}"
        if set(labels) != set(dims):
            raise ValueError(
                f"{at}: labels {sorted(labels)} where the stack declares dims {dims}; an entry names one label per stacked dimension and no other."
            )
        array = argument_value(item, at, skipped=skipped, **refs)
        if not isinstance(array, xr.DataArray):
            if np.ndim(array):
                raise ValueError(f"{at}: reads an array with no named dimensions, so it cannot be stacked by name.")
            array = xr.DataArray(array)
        if set(array.dims) & set(dims):
            raise ValueError(
                f"{at}: carries the stacked dimension {sorted(set(array.dims) & set(dims))} itself; select it away with `sel`, or stack along another name."
            )
        keys.append(tuple(labels[d] for d in dims))
        arrays.append(array)
    machines = {key: machine_of(array) for key, array in zip(keys, arrays, strict=True)}
    repeated = sorted({k for k in keys if keys.count(k) > 1}, key=str)
    if repeated:
        raise ValueError(
            f"{where}: stack entries repeat the labels {repeated} on {dims}; each entry is one value of the stack."
        )
    own = {tuple(a.dims) for a in arrays}
    if len({frozenset(d) for d in own}) > 1:
        raise ValueError(
            f"{where}: stack entries carry different dimensions {sorted(own)}; entries are stacked along their shared dimensions only."
        )
    order = next(iter(own)) if len(own) == 1 else tuple(sorted(arrays[0].dims))
    arrays = _padded([a.transpose(*order) for a in arrays], dims, keys, where)
    bare = [d for d in order if not any(d in a.coords for a in arrays)]
    try:
        coords = {d: sorted({k[i] for k in keys}) for i, d in enumerate(dims)}
    except TypeError as e:
        raise ValueError(f"{where}: the labels of one stacked dimension mix numbers and strings ({e}).") from e
    gaps = len(keys) < math.prod(len(c) for c in coords.values()) or any(
        not a.indexes[d].equals(arrays[0].indexes[d]) for a in arrays for d in order if d not in bare
    )
    if gaps:  # a gap is NaN, so a stack with one holds floats
        arrays = [a.astype(float) if a.dtype.kind in "biu" else a for a in arrays]
    arrays = xr.align(*arrays, join="outer")
    dtype = np.result_type(*(a.dtype for a in arrays))
    out = xr.DataArray(
        np.full([len(coords[d]) for d in dims] + list(arrays[0].shape), np.nan if dtype.kind in "fc" else 0, dtype=dtype),
        dims=dims + list(order),
        coords={**coords, **{d: arrays[0][d].values for d in order if d in arrays[0].coords}},
    )
    for key, array in zip(keys, arrays, strict=True):
        out.loc[dict(zip(dims, key, strict=True))] = array.values
    return _labelled_by_machine(out, dims, coords, machines)


def _labelled_by_machine(out, dims: list, coords: dict, machines: dict):
    """The stacked array *out* with the machines its entries were timed on (*machines*, by entry key, :func:`machine_of`): one shared by every entry that names one as attributes, and several, which the stack compares along its declared *dims*, as one coordinate per field of :data:`MACHINE` on those dims, empty where an entry names none."""
    import numpy as np

    found = set(machines.values()) - {None}
    if len(found) == 1:
        return out.assign_attrs(machine_attrs(next(iter(found))))
    if not found:
        return out
    labels = {field: np.full([len(coords[d]) for d in dims], "", dtype=object) for field in MACHINE}
    for key, machine in machines.items():
        at = tuple(coords[d].index(label) for d, label in zip(dims, key, strict=True))
        for field, value in zip(MACHINE, machine or ("",) * len(MACHINE), strict=True):
            labels[field][at] = value
    return out.assign_coords({field: (dims, values.astype(str)) for field, values in labels.items()})


def _plain(value):
    """A declared literal as plain Python, with every string key spelled as `str`. Recursive because the nesting is: a mapping of mappings is one declaration, not two."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value

"""What an analysis returned as the variables and labels of its container."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from tvbo.specify.sources.containers import analysis_container_path


def container_path(name: str, results_root=None) -> Path:
    """Path an analysis named ``name`` writes, whether or not it exists yet.

    The layout itself is defined once, by :func:`tvbo.specify.sources.containers.locate_analysis_container`; this is its write-side counterpart, which must not raise on a container that has not been produced.
    """
    return analysis_container_path(results_root, name)


def as_dataset(name: str, produced, dims=None, node_coords=None):
    """The callable's return as an xarray ``Dataset`` of ``observation__<key>`` variables.

    A mapping contributes one variable per key; a ``Dataset`` keeps its own variable names; a ``DataFrame`` contributes one variable per COLUMN, all sharing a single row dimension, so a table survives the round trip as a table rather than as an unlabelled block; anything else is a single array keyed by the analysis name. A labelled ``DataArray`` passes through with its dims and coordinates intact — that fidelity is the point, since a figure's ``encoding`` names them. An unlabelled array that is the analysis's only output takes the analysis's declared *dims*, and raises when its rank contradicts them; one that declares nothing is named ``<key>_d<i>``.

    *node_coords* is the order the analysis's arguments were moved onto, keyed by the name of each node axis that moved (:func:`_on_one_node_order`), so a returned axis of its length that carries no coordinate holds nodes in an order nothing else records. Such an axis named like one of those node axes takes the order as its coordinate, keyed by name, never by length; one under any other name is refused, naming it, so an axis that only shares the node count is never labelled with nodes, and so is a coordinate-less axis named like a node axis whose length is not the order's.
    """
    import numpy as np
    import xarray as xr

    row_dim, row_index = None, None
    if isinstance(produced, xr.Dataset):
        items = list(produced.data_vars.items())
    elif _is_dataframe(produced):
        row_dim, row_index = f"{name}_row", _row_labels(produced)
        columns = [str(c) for c in produced.columns]
        if len(set(columns)) != len(columns):
            raise ValueError(
                f"analysis {name!r}: the returned table has repeated column names "
                f"({sorted({c for c in columns if columns.count(c) > 1})}) — one column is "
                "one stored array, so a repeat would silently keep only the last."
            )
        items = [(str(c), produced[c].to_numpy()) for c in produced.columns]
    elif isinstance(produced, Mapping):
        items = list(produced.items())
    else:
        items = [(name, produced)]

    dims = [str(d) for d in dims or ()] if len(items) == 1 else []
    data_vars = {}
    for key, value in items:
        key = str(key)
        if isinstance(value, xr.DataArray):
            da = value
        else:
            arr = np.asarray(value)
            if arr.dtype == object:
                arr = _strings_or_raise(name, key, arr)
            if arr.ndim == 0:
                da = xr.DataArray(arr)
            elif row_dim is not None and arr.ndim == 1:
                da = xr.DataArray(arr, dims=[row_dim])
            elif dims:
                if arr.ndim != len(dims):
                    raise ValueError(
                        f"analysis {name!r} declares dims {dims} but its output {key!r} has rank {arr.ndim} "
                        f"with shape {arr.shape}. Correct the analysis's `dims:` to the shape its callable returns."
                    )
                da = xr.DataArray(arr, dims=dims)
            else:
                da = xr.DataArray(arr, dims=[f"{key}_d{i}" for i in range(arr.ndim)])
        data_vars[f"observation__{key}"] = da.rename(f"observation__{key}")
    if not data_vars:
        raise ValueError(f"analysis {name!r}: the callable returned nothing to persist.")
    coords = {row_dim: row_index} if row_index is not None else None
    ds = xr.Dataset(data_vars, coords=coords)
    if not node_coords:
        return ds
    lengths = {len(order) for order in node_coords.values()}
    bare = {d: size for d, size in ds.sizes.items() if d not in ds.coords and (size in lengths or d in node_coords)}
    misnamed = sorted(str(d) for d in bare if d not in node_coords)
    if misnamed:
        raise ValueError(
            f"analysis {name!r}: its arguments name the same {bare[misnamed[0]]} nodes in different orders and were laid out on one, their names sorted, and its return has axis {', '.join(map(repr, misnamed))} of that length with no coordinate, so it would be stored in that order with nothing to say which node is which. "
            f"Return it labelled, name that axis {' or '.join(map(repr, sorted(node_coords)))}, the node axis of those arguments, to take the order, or read them in their stored orders with `reconcile: none`."
        )
    misfit = next((d for d, size in bare.items() if size != len(node_coords[d])), None)
    if misfit is not None:
        outputs = sorted(str(key)[len("observation__") :] for key, da in ds.data_vars.items() if misfit in da.dims)
        raise ValueError(
            f"analysis {name!r}, output {', '.join(map(repr, outputs))}: its axis {str(misfit)!r} is named like the node axis its arguments were laid out on and has {bare[misfit]} entries with no coordinate, where their node order has {len(node_coords[misfit])} labels, so the order cannot label it. "
            "Return it labelled, or give that axis another name."
        )
    return ds.assign_coords({d: node_coords[d] for d in bare})


def _is_dataframe(obj) -> bool:
    """True for a pandas DataFrame, without importing pandas to ask."""
    return type(obj).__name__ == "DataFrame" and hasattr(obj, "columns") and hasattr(obj, "to_numpy")


def _row_labels(frame):
    """A table's index as a coordinate, or ``None`` where it is the plain 0..n-1 counter.

    A table keyed by region, parameter or condition carries its keys in the index; dropping it stores the columns without the names that say which row is which.
    """
    import numpy as np

    idx = np.asarray(frame.index.to_numpy())
    if idx.dtype.kind in "iu" and np.array_equal(idx, np.arange(len(idx))):
        return None
    return idx.astype(str) if idx.dtype == object else idx


def _strings_or_raise(name: str, key: str, arr):
    """An object array of strings becomes a string array; anything else is not storable."""
    flat = arr.ravel()
    if all(isinstance(v, str) for v in flat):  # vacuously true for an empty column, which is storable
        return arr.astype(str)
    raise TypeError(
        f"analysis {name!r}: output {key!r} is not numeric (dtype=object). "
        "Return arrays, DataArrays, strings, or scalars — a result container holds "
        "labelled numeric arrays."
    )

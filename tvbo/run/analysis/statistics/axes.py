"""Finds the axis a statistic runs over and lines up two labelled arrays."""

from __future__ import annotations

import warnings

import numpy as np

MIN_POINTS = 3
"""The fewest points a correlation is stated for; two points always correlate perfectly, so their r and p say nothing."""


def quiet_nan_slices():
    """A context in which a slice of nothing but NaN gives NaN without a ``RuntimeWarning``, as the NaN-skipping reductions of numpy return it."""
    return warnings.catch_warnings(action="ignore", category=RuntimeWarning)


def some(labels, limit: int = 5) -> str:
    """The first *limit* of *labels* as text, with how many more there are."""
    shown = ", ".join(repr(label) for label in list(labels)[:limit])
    return shown if len(labels) <= limit else f"{shown} and {len(labels) - limit} more"


def along_dim(value, dim: str, key: str):
    """*value* as a labelled array running along *dim*: a labelled one as it is, a bare 1-D one with *dim* as its only axis.

    The labels of *dim* name the units and inputs are paired on them, so a labelled array that carries one of them twice is refused.
    """
    import xarray as xr

    if isinstance(value, xr.DataArray):
        if dim not in value.dims:
            raise ValueError(f"`{key}` does not run along {dim!r}; its dimensions are {list(value.dims)}.")
        labels = value.indexes.get(dim)
        if labels is not None and not labels.is_unique:
            raise ValueError(
                f"`{key}` carries {some(labels[labels.duplicated()].unique())} more than once along {dim!r}; its labels name the units, so each occurs once."
            )
        return value
    array = np.asarray(value, dtype=float)
    if array.ndim != 1:
        raise ValueError(
            f"`{key}` is a bare array of rank {array.ndim}; only a labelled array can say which of its axes is {dim!r}."
        )
    return xr.DataArray(array, dims=[dim])


def paired_along(first, second, dim: str, names: tuple[str, str]) -> tuple:
    """*first* and *second*, called *names* in a refusal, as labelled arrays along *dim* (:func:`along_dim`), entry for entry.

    Where both label *dim*, *second* is put in the order of *first*'s labels, and a label only one of them carries is refused (:func:`carry_same_labels`); otherwise the two are paired by position.
    """
    first, second = along_dim(first, dim, names[0]), along_dim(second, dim, names[1])
    if dim in first.indexes and dim in second.indexes:
        carry_same_labels(first, second, dim, names)
        second = second.reindex({dim: first.indexes[dim]})
    return first, second


def carry_same_labels(first, second, dim: str, names: tuple[str, str]) -> None:
    """Refuse the labelled *first* and *second*, called *names* in the message, unless they carry the same labels along *dim*, in any order."""
    unpaired = first.indexes[dim].symmetric_difference(second.indexes[dim])
    if len(unpaired):
        raise ValueError(
            f"`{names[0]}` and `{names[1]}` do not carry the same labels along {dim!r}: {some(unpaired)} {'is' if len(unpaired) == 1 else 'are'} in only one of them."
        )


def paired(values, where) -> tuple:
    """The labelled *values* and the labelled mask *where*, entry for entry.

    Along a dimension both label, the two carry the same labels, in any order, and *where* is put in the order of *values*; a label only one of them has is refused, since a mask says for every entry whether it counts. A dimension only one of them labels is paired by position. *where* may lack a dimension of *values*, and then marks every entry along it; a dimension of its own, which no entry of *values* answers to, is refused.
    """
    import xarray as xr

    own = [d for d in where.dims if d not in values.dims]
    if own:
        raise ValueError(f"`where` runs along {own}, which `values` does not; a mask marks entries of `values`.")
    for d in where.dims:
        if d in values.indexes and d in where.indexes:
            carry_same_labels(values, where, d, ("values", "where"))
    return xr.broadcast(values, where.reindex_like(values))


def flat_pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    """*a* and *b* entry for entry, flattened: two labelled arrays aligned by dimension name, each label carried by both and in the same order (xarray's exact join), and broadcast over the dimensions only one of them has; otherwise the values broadcast by position, numpy's rule.

    Two labelled arrays that share no dimension are refused, since broadcasting them would pair every entry of one with every entry of the other.
    """
    import xarray as xr

    if isinstance(a, xr.DataArray) and isinstance(b, xr.DataArray):
        if a.ndim and b.ndim and not set(a.dims) & set(b.dims):
            raise ValueError(
                f"`a` runs along {list(a.dims)} and `b` along {list(b.dims)}; labelled arrays are paired along the dimensions they share, and these share none."
            )
        a, b = xr.broadcast(*xr.align(a, b, join="exact"))
        b = b.transpose(*a.dims)
    first, second = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return first.ravel(), second.ravel()


def kept_coords(values, others: list) -> dict:
    """The coordinates of *values* that lie on its axes *others* alone, which an output kept on those axes carries."""
    return {name: c for name, c in values.coords.items() if c.dims and set(c.dims) <= set(others)}


def entry(values, dims: list, at: tuple) -> dict:
    """The entry *at*, positions along *dims* of *values*, by the label each axis gives it, or by position along an axis without labels, as a refusal names it."""
    return {d: values[d].values[i].item() if d in values.indexes else i for d, i in zip(dims, at, strict=True)}

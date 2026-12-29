"""The names and labels of a result's axes: which axes an array sits on, and the coordinates each takes."""

import re

import numpy as np

from tvbo.specify.elaboration.shapes import NODE, NODE_AXES, pair_dims


def declared_mode_axis(data: np.ndarray, modes: int | None) -> tuple:
    """*data*, a backend's ``(time, variable, node, mode)`` array or a leading part of it, with its axis names, the ``mode`` axis kept only where the model declares modes (*modes*, its ``number_of_modes``, above one): a result's axes follow the experiment, so a one-mode model has no mode axis on any backend, whatever size the backend's own array gave it. A mode axis wider than the one mode declared is refused; with no declaration to follow (*modes* None, as for keyed models) the axes stay as the backend gave them."""
    dims = ["time", "variable", "node", "mode"][: data.ndim]
    if dims[-1:] != ["mode"] or modes is None or modes > 1:
        return data, dims
    if data.shape[-1] != 1:
        raise ValueError(f"the model declares one mode, and its backend returned {data.shape[-1]} on the mode axis.")
    return data[..., 0], dims[:-1]


PLACEHOLDER_AXIS = re.compile(r"_d\d+$")
"""A placeholder axis name, ``<name>_d<i>`` (:func:`placeholder_dims`), which the container gives an axis no declaration names."""


def fitting_labels(dims, shape, times=None, variables=None, nodes=None) -> dict:
    """The labels of whichever of *dims* are time, variable or node axes, each only where there are as many labels as the axis is wide, so a list is never hung on an axis it does not describe."""
    given = {
        "time": times,
        "variable": variables,
        **dict.fromkeys(NODE_AXES, None if nodes is None else [str(n) for n in nodes]),
    }
    return {
        dim: np.asarray(given[dim])
        for dim, width in zip(dims, shape, strict=True)
        if given.get(dim) is not None and np.shape(given[dim]) == (width,)
    }


def node_array_dims(shape, node_count=None):
    """The node axes an array of *shape* sits on: ``["node"]`` for a per-node vector, the network's edge axes ``["node_i", "node_j"]`` for a per-edge matrix, else ``None``.

    *node_count*, a zero-argument callable answering the network's node count, makes the claim size-checked: the axes are named only when every one has that many entries, so a matrix with a single node-sized axis is never read as per-edge. It is called only for a vector or matrix shape, so an array of any other rank never pays for resolving the labels behind it.
    """
    dims = {1: [NODE], 2: list(pair_dims(NODE))}.get(len(shape))
    if dims is None or node_count is None:
        return dims
    n = node_count()
    return dims if n and all(s == n for s in shape) else None

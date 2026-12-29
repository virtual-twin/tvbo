"""Phase relations between nodes."""

from __future__ import annotations

import numpy as np


def _phase_series(phase, dim: str):
    """*phase* as a labelled array along *dim* and one node dimension, in that order; a bare 2-D array runs along *dim* first and ``node`` second."""
    import xarray as xr

    if not isinstance(phase, xr.DataArray):
        array = np.asarray(phase, dtype=float)
        if array.ndim != 2:
            raise ValueError(
                f"`phase` is a bare array of rank {array.ndim}; a bare phase is 2-D, along {dim!r} first and its nodes second."
            )
        phase = xr.DataArray(array, dims=[dim, "node"])
    nodes = [d for d in phase.dims if d != dim]
    if dim not in phase.dims or len(nodes) != 1:
        raise ValueError(f"`phase` runs along {list(phase.dims)}; it must run along {dim!r} and one node dimension.")
    return phase.transpose(dim, nodes[0])


def _node_pairs(value, phase):
    """*value*, one entry per two nodes of the ``(dim, node)`` *phase*, on the two axes :func:`tvbo.specify.elaboration.shapes.pair_dims` names for the node dimension, both labelled as *phase*'s nodes are: ``(node_i, node_j)``, the network's edge axes, for nodes along ``node``."""
    import xarray as xr

    from tvbo.specify.elaboration.shapes import pair_dims

    node = phase.dims[1]
    labels = phase.indexes.get(node)
    pair = pair_dims(node)
    return xr.DataArray(value, dims=pair, coords={} if labels is None else dict.fromkeys(pair, labels.values))


def phase_locking_value(phase, dim: str = "time"):
    """The phase locking value of every two nodes: the modulus of the mean over *dim* of ``exp(i (phase_j - phase_k))``.

    It is 1 for two nodes whose phase difference stays constant, near 0 for one spread evenly over the circle, and 1 on the diagonal. *phase* is in radians, along *dim* and one node dimension; a bare 2-D array is read with *dim* first. Folded over a run, the same quantity is the ``phase_locking_value`` reducer recipe.

    Returns:
        The node-by-node matrix, labelled as :func:`_node_pairs` labels it.
    """
    phase = _phase_series(phase, dim)
    unit = np.exp(1j * phase.values)
    return _node_pairs(np.abs(unit.T @ unit.conj()) / unit.shape[0], phase)


def phase_lag_index(phase, dim: str = "time"):
    """The phase lag index of every two nodes: the modulus of the mean over *dim* of ``sign(sin(phase_j - phase_k))``.

    It is 1 for two nodes whose phase difference stays strictly inside (0, pi) or strictly inside (-pi, 0), 0 for a zero difference and on the diagonal, and near 0 for a difference spread evenly over the circle. *phase* is read as :func:`phase_locking_value` reads it. One node's row is formed at a time, so the memory is one array of the phase's size rather than one per pair of nodes. Folded over a run, the same quantity is the ``phase_lag_index`` reducer recipe.

    Returns:
        The node-by-node matrix, labelled as :func:`_node_pairs` labels it.
    """
    phase = _phase_series(phase, dim)
    angles = phase.values
    rows = [np.abs(np.mean(np.sign(np.sin(angles[:, [j]] - angles)), axis=0)) for j in range(angles.shape[1])]
    return _node_pairs(np.stack(rows), phase)

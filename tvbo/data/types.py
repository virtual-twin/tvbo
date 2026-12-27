"""Runtime data types for TVBO simulations.

Provides `TimeSeries`, a JAX-pytree-aware, xarray-backed time-series container with domain-specific analysis and visualization helpers, and `SimulationState`, the bundled simulation state (initial conditions, network, noise, parameters, stimulus, and monitor settings) handed to the integration backends.
"""

import copy
import dataclasses
import json
import logging
import os
import re
from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import ClassVar

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import colormaps
from matplotlib.animation import FuncAnimation

import tvbo.jax.xarray_pytrees  # noqa: F401 – registers xr types as JAX pytrees
from tvbo.classes.network import Network
from tvbo.codegen.dims import NODE, NODE_AXES, pair_dims
from tvbo.data.experiment_result_io import RESULT_SECTIONS, container_name, write_container
from tvbo.data.result_units import experiment_units
from tvbo.utils import Bunch, as_list, format_pytree_as_string, keyed_items
from tvbo.utils.pytree import Pytree

logger = logging.getLogger(__name__)


def _to_dataarray(raw_data, raw_time=None, state_names=None, nodes=None):
    """Convert raw ndarray + metadata to xr.DataArray.

    Parameters
    ----------
    raw_data : array-like or None
        Raw simulation data (2D, 3D, or 4D).
    raw_time : array-like or None
        Time coordinate values.
    state_names : list[str] or None
        State variable names for the 'variable' coordinate.

    Returns:
    -------
    xr.DataArray or None
    """
    if raw_data is None:
        return None
    if isinstance(raw_data, xr.DataArray):
        return raw_data
    data_np = np.asarray(raw_data)
    all_dims = ["time", "variable", "node", "mode"]
    dims = all_dims[: data_np.ndim]
    # node and mode dims only exist when they actually carry information (size > 1). Trailing singleton dims are meaningless — drop them so selection always yields a predictable shape without any downstream squeeze() calls.
    while len(dims) > 2 and dims[-1] in ("node", "mode") and data_np.shape[len(dims) - 1] == 1:
        data_np = data_np[..., 0]
        dims = dims[:-1]
    coords = {}
    if raw_time is not None:
        coords["time"] = np.asarray(raw_time)
    if state_names:
        var_axis = dims.index("variable") if "variable" in dims else None
        if var_axis is not None and len(state_names) == data_np.shape[var_axis]:
            coords["variable"] = list(state_names)
    if "mode" in dims:
        coords["mode"] = list(range(data_np.shape[dims.index("mode")]))
    if "node" in dims:
        n_nodes = data_np.shape[dims.index("node")]
        if nodes and len(nodes) == n_nodes:
            coords["node"] = [str(n) for n in nodes]
        else:
            coords["node"] = list(range(n_nodes))
    return xr.DataArray(data=data_np, dims=dims, coords=coords)


def declared_mode_axis(data: np.ndarray, modes: int | None) -> tuple:
    """*data*, a backend's ``(time, variable, node, mode)`` array or a leading part of it, with its axis names, the ``mode`` axis kept only where the model declares modes (*modes*, its ``number_of_modes``, above one): a result's axes follow the experiment, so a one-mode model has no mode axis on any backend, whatever size the backend's own array gave it. A mode axis wider than the one mode declared is refused; with no declaration to follow (*modes* None, as for keyed models) the axes stay as the backend gave them."""
    dims = ["time", "variable", "node", "mode"][: data.ndim]
    if dims[-1:] != ["mode"] or modes is None or modes > 1:
        return data, dims
    if data.shape[-1] != 1:
        raise ValueError(f"the model declares one mode, and its backend returned {data.shape[-1]} on the mode axis.")
    return data[..., 0], dims[:-1]


class _ContainerVariables(dict):
    """The variables of one result container by name, each written once: a second write to a name it already holds is two outputs claiming one name, refused by that name, where a plain dict would keep the later and drop the earlier without a word. :meth:`relabel` replaces a variable by the same output with new labels."""

    def __setitem__(self, name, value):
        if name in self:
            raise ValueError(
                f"two outputs of this run are written to the result container under one name, {name!r}; the second would replace the first. Rename one of the outputs the experiment declares."
            )
        super().__setitem__(name, value)

    def update(self, other=(), /, **named):
        for name, value in dict(other, **named).items():
            self[name] = value

    def relabel(self, name, value):
        """Replace the variable *name* by *value*, the same output with new labels."""
        if name not in self:
            raise KeyError(name)
        super().__setitem__(name, value)


def _unwrap_observation(obs):
    """An observation's array, whatever wrapper it arrived in.

    ``.data`` unwraps an ``ObservationResult``, but xarray spells its raw buffer the same way, so the same expression would strip the dims a labelled observation carries. Every site that reaches for an observation's array goes through here.
    """
    return obs if isinstance(obs, xr.DataArray) else getattr(obs, "data", obs)


def _observation_dataarray(raw_data, dims=None, nodes=None, times=None, name=None):
    """*raw_data* with its observation's DECLARED axes bound to its array, in whatever wrapper it arrived in.

    The axes are never inferred. An observation's output shape is fixed by the reduction that produced it or stated outright by the recipe's ``dims:``, so codegen emits the names (``_OBSERVATION_DIMS``, from ``utils.observation_dims``) and this only binds them, together with the network's node labels the caller already holds. Inferring from shape instead cannot tell an ``(n_freq, n_node)`` spectrum from an ``(n_node, n_node)`` matrix.

    An observation arrives wrapped — in an :class:`ObservationResult` carrying several named outputs, or in the solver's own solution object. Either way its ``.ys`` buffer is labelled in place, so binding the axes never costs the rest of what the wrapper carries, and the wrapper's own ``.ts`` is what stamps the time axis: a pipeline that subsampled reports the grid it actually sampled, which the integration's step grid no longer describes. A wrapper that refuses the assignment — a frozen solution object — keeps its unlabelled buffer rather than failing the run that produced it.

    Raises when a declaration contradicts the array it describes. Applying it would reshape the data and dropping it would leave the author's ``dims:`` silently ignored, which is the failure this declaration exists to end. A value with no axes at all is not a contradiction — the reduction that produced it collapsed them, so there is nothing to name. An observation that declares nothing is passed through unlabelled, and the container falls back to positional names.
    """
    if raw_data is None or not dims:
        return raw_data
    if not isinstance(raw_data, xr.DataArray) and hasattr(raw_data, "ys"):
        own_ts = getattr(raw_data, "ts", None)
        labelled = _observation_dataarray(raw_data.ys, dims, nodes, times if own_ts is None else own_ts, name=name)
        if isinstance(labelled, xr.DataArray):
            try:
                raw_data.ys = labelled
            except (AttributeError, TypeError, dataclasses.FrozenInstanceError):
                pass
        return raw_data
    if isinstance(raw_data, xr.DataArray):
        return raw_data
    try:
        a = np.asarray(raw_data)
    except (ValueError, TypeError):
        return raw_data
    if a.dtype == object or a.ndim == 0 or a.size == 0:
        return raw_data
    if a.ndim != len(dims):
        raise ValueError(
            f"observation {name or '<unnamed>'!r} declares {len(dims)} axis/axes {tuple(dims)} but its "
            f"value has {a.ndim} with shape {a.shape}. Correct the observation's `dims:` to the shape its "
            f"pipeline actually returns, or remove it and let the container fall back to positional names."
        )

    dims = [str(d) for d in dims]
    coords = _node_coords(dims, a.shape, nodes)
    if times is not None and "time" in dims and len(times) == a.shape[dims.index("time")]:
        coords["time"] = np.asarray(times)
    return xr.DataArray(a, dims=dims, coords=coords)


def _jax_array(value):
    """*value* unwrapped to its array when it implements the JAX array protocol, else *value* itself.

    tvboptim's ``Parameter``/``BoundedParameter`` expose their value only through ``__jax_array__``: their ``__array__`` takes no ``dtype``, so ``np.asarray(p, dtype=float)`` raises and a fitted parameter would be dropped as non-numeric rather than saved.
    """
    unwrap = getattr(value, "__jax_array__", None)
    return unwrap() if unwrap is not None else value


def _loss_series(saved):
    """*saved* as the flat float array :attr:`OptimizationResult.loss_trajectory` promises.

    tvboptim records the loss into a pandas DataFrame, so the column arrives as an object Series of 0-d device scalars. That indexes by LABEL, which makes ``[-1]`` a ``KeyError`` rather than the last step, and reaches the container as nothing numeric. Anything that cannot be read as numbers yields None, so an optimization with no usable record reports none rather than a broken one.
    """
    try:
        a = np.asarray(getattr(saved, "values", saved), dtype=float)
    except (ValueError, TypeError):
        return None
    return a if a.ndim else a.reshape(1)


def _known_observation_dims(source) -> dict:
    """The axis names of each of *source*'s observations whose axes are known, keyed by observation name: those it declares, else those tvbo follows through what it computes (:func:`tvbo.templates.tvboptim.utils.observation_dims`), so the container can name them instead of writing an unnamed placeholder dim that no reader can select on.

    Labelling is a convenience over an already-finished compute, so it never costs a run: an observation the follower refuses (a ``ValueError``, as a declared ``dims:`` whose rank contradicts what is computed or a reduction the resolver rejects) yields no names, logged rather than swallowed, and the caller falls back to its positional template rather than throwing out of ``save()`` and discarding the result.
    """
    from tvbo.templates.tvboptim.utils import observation_dims

    try:
        return observation_dims(source)
    except ValueError as exc:
        logger.warning("could not resolve the observations' axes (%s); saving them unlabelled", exc)
        return {}


def declared_observation_coords(source) -> dict:
    """The coordinates each of *source*'s observations declares, keyed by observation name, each evaluated once over literals as :func:`tvbo.data.analysis_io.declared_coordinates` gives them, and refused there by name where one cannot be. An experiment evaluates them at its execution boundary (``SimulationExperiment.configure``), before any simulation, and its result labels each observation's own array with them when it is written."""
    from tvbo.data.analysis_io import declared_coordinates

    return {
        str(n): declared_coordinates(f"observation {str(n)!r}", getattr(o, "coords", None), {})
        for n, o in keyed_items(getattr(source, "observations", None), "observations")
    }


_PLACEHOLDER_AXIS = re.compile(r"_d\d+$")
"""A placeholder axis name, ``<name>_d<i>`` (:func:`placeholder_dims`), which the container gives an axis no declaration names."""


def placeholder_dims(name: str, n: int) -> tuple[str, ...]:
    """The placeholder axis names of *n* axes of *name* that no declaration names, ``<name>_d<i>``, as :data:`_PLACEHOLDER_AXIS` recognises them."""
    return tuple(f"{name}_d{i}" for i in range(n))


def _one_clock(a, b) -> bool:
    """Whether the `time` stamps *a* and *b* are the same but for the rounding of the arithmetic that produced them, two units in the last place of the largest at the coarser of their two precisions."""
    if len(a) != len(b) or not a.dtype.kind == b.dtype.kind == "f":
        return False
    largest = max(np.abs(a).max(), np.abs(b).max())
    return bool(np.abs(a - b).max() <= 2 * max(np.finfo(a.dtype).eps, np.finfo(b.dtype).eps) * largest)


def _node_coords(dims, shape, nodes) -> dict:
    """Node labels as coordinates on whichever of *dims* are node axes.

    A node axis is only selectable by label if it carries one, and a spatial axis is the one a reader always wants to select on by name (``sel: {node: PFC}``). Size-matched so a label list can never be hung on an axis that is not the node axis, and a no-op without labels — every caller holding both a declared ``node`` dim and the network's labels binds them here rather than reimplementing the pairing. Emptiness is tested by length, because labels arrive as a numpy array as often as a list and an array has no truth value.
    """
    if nodes is None or len(nodes) == 0:
        return {}
    labels = [str(n) for n in nodes]
    return {d: labels for i, d in enumerate(dims) if d in NODE_AXES and shape[i] == len(labels)}


def _node_array_dims(shape, node_count=None):
    """The node axes an array of *shape* sits on: ``["node"]`` for a per-node vector, the network's edge axes ``["node_i", "node_j"]`` for a per-edge matrix, else ``None``.

    *node_count*, a zero-argument callable answering the network's node count, makes the claim size-checked: the axes are named only when every one has that many entries, so a matrix with a single node-sized axis is never read as per-edge. It is called only for a vector or matrix shape, so an array of any other rank never pays for resolving the labels behind it.
    """
    dims = {1: [NODE], 2: list(pair_dims(NODE))}.get(len(shape))
    if dims is None or node_count is None:
        return dims
    n = node_count()
    return dims if n and all(s == n for s in shape) else None


def _inner_dims(post_trial_shape, ts_arr, declared=None, name=None):
    """Axis names for one exploration cell's payload, and the coords they carry.

    A DECLARED shape wins outright, and a payload whose rank contradicts it raises, as :func:`_observation_dataarray` does for an unswept one. An observation's axes are declared or followed through what it computes — a stride keeps ``(time, node)``, a co-moment gives ``(node_i, node_j)``, a recurrence gives ``(node,)`` — and are known at codegen. Falling back to matching lengths against a positional ``(time, variable, node, mode)`` template is how a 1,338-frame time axis ends up named ``node``: silently, with every downstream selection then keyed on the wrong axis. A payload with no axes at all is not a contradiction: the reduction collapsed them.

    A payload that declares nothing (a raw swept trajectory, an observable a backend returns unlabelled) is named by the template only behind a time vector that matches its leading axis, which makes that axis ``time``. Without one its axes are positional, ``<name>_d<i>``, as an unswept observation that declares nothing is written: a length is not evidence of what an axis is.
    """
    n = len(post_trial_shape)
    coords = {}
    if declared and n and len(declared) != n:
        raise ValueError(
            f"observation {name or '<unnamed>'!r} declares {len(declared)} axis/axes {tuple(declared)} but one swept "
            f"cell's value has {n} with shape {tuple(post_trial_shape)}. Correct the observation's `dims:` to the shape "
            "its pipeline actually returns, or remove it and let the container fall back to positional names."
        )
    if declared and len(declared) == n:
        dims = [str(d) for d in declared]
        if ts_arr is not None and "time" in dims and ts_arr.size == post_trial_shape[dims.index("time")]:
            coords["time"] = ts_arr
        return dims, coords

    template = ["variable", "node", "mode"]
    if ts_arr is not None and ts_arr.size > 1 and n > 0 and ts_arr.size == post_trial_shape[0]:
        dims = ["time"] + [template[i] if i < len(template) else f"dim_{i}" for i in range(n - 1)]
        coords["time"] = ts_arr
    else:
        dims = list(placeholder_dims(name or "dim", n))
    return dims, coords


def _axis_size(ax) -> int | None:
    """An axis's declared cell count, however the producer shaped it.

    Handles both axis shapes the module accepts (dict or attribute) and falls back to ``len(explored_values)`` for an axis carrying values but no ``n``. Returns ``None`` when neither is available, which callers must distinguish from a real size: an unknown size makes grid completeness undecidable rather than zero.
    """
    n = ax.get("n") if isinstance(ax, dict) else getattr(ax, "n", None)
    if n is not None:
        return int(n)
    vals = ax.get("explored_values") if isinstance(ax, dict) else getattr(ax, "explored_values", None)
    return None if vals is None else int(np.asarray(vals).size)


def _is_partial_shard(expl) -> bool:
    """Whether *expl* holds one HPC array task's slice rather than a whole sweep.

    Prefers the producer's own answer: the generated script has ``kwargs['shard']`` in hand and records it as ``is_shard``. Nothing downstream can re-derive that as reliably, so a declared value always wins.

    The count-based fallback exists for results built before that slot, and asks whether the cells present are fewer than the Cartesian product of the axes. It is genuinely partial — it cannot see a *branch* shard, whose axis ``n`` is taken from the already-sliced index so the slice looks complete — which is exactly why the declared value is preferred rather than merely consulted.

    What it must never do is read ``cell_coords`` as the marker: that field is present on EVERY keyed sweep, sharded or not (see :func:`_stacked_to_dataarray`), and reading it that way silently cost every local sweep its provenance sidecar.

    Undecidable cases count as *not* a shard. One redundant sidecar beside a shard is recoverable; dropping the sidecar of a full run breaks the self-describing contract ``save`` advertises, and does so without a word.
    """
    declared = getattr(expl, "is_shard", None)
    if declared is not None:
        return bool(declared)
    cell_coords = getattr(expl, "cell_coords", None)
    if not cell_coords:
        return False
    sizes = [_axis_size(ax) for ax in (getattr(expl, "axes", None) or [])]
    if not sizes or any(s is None or s <= 0 for s in sizes):
        return False
    counts = [int(np.asarray(v).shape[0]) for v in cell_coords.values() if np.asarray(v).ndim]
    return bool(counts) and max(counts) < int(np.prod(sizes))


def _axis_points_are_arrays(a) -> bool:
    """Whether an axis's POINTS are arrays rather than scalars.

    Keyed on an element, not on the container's dtype: a string axis is object-dtype too, and treating its points as arrays would try to read floats out of "heun". Asks about the point's EXTENT rather than its type, which is why :func:`tvbo.utils.is_array_valued` does not answer this one: a 0-d array is a container but not an axis of matrices.
    """
    if a.ndim > 1:
        return True
    return a.dtype == object and a.size > 0 and np.asarray(a.flat[0]).ndim > 0


def _nearest_index(cell, grid):
    """Index of the grid point nearest each cell value, in O(cells x log points) time and O(cells) memory; a dense cells-by-points distance matrix is 21 GB for a 2.6-million-cell sweep over a 1000-seed axis."""
    if len(grid) == 1:
        return np.zeros(len(cell), dtype=int)
    order = np.argsort(grid, kind="stable")
    ordered = grid[order]
    right = np.clip(np.searchsorted(ordered, cell), 1, len(ordered) - 1)
    left = right - 1
    take_left = np.abs(cell - ordered[left]) <= np.abs(ordered[right] - cell)
    return order[np.where(take_left, left, right)]


def _axis_positions(cell_vals, grid_vals, axis, name):
    """Index of each cell along one grid axis, matched by value.

    A numeric axis matches by nearest value, because a swept float that has round-tripped through a file need not compare equal to the one the grid declares — but only within a round-trip-sized tolerance (relative ``1e-6``, an order above float32 precision). A value farther from every declared point than storage error can explain means the column is paired with the wrong axis or the grid changed under the cells, and snapping it silently would relabel the surface, so it raises instead. Anything else matches exactly: a string axis (``integration.method`` over "heun"/"euler") cannot be subtracted at all, and placing it by position would be the scrambling this whole path exists to prevent.

    ARRAY-VALUED points are REFUSED rather than matched. An axis whose points are whole matrices declares one point INDEX per point as its coordinate, because an xarray coordinate is an index of scalars, so cells carrying the matrices themselves are in a different currency. The producer reads each cell's point index off the sweep's own enumeration (:func:`tvbo.templates.tvboptim.callbacks.cell_coordinates`); matching the matrices here would key the surface on a coordinate the cells do not share.
    """
    cell = np.asarray(cell_vals)
    grid = np.asarray(grid_vals)
    if _axis_points_are_arrays(cell) or _axis_points_are_arrays(grid):
        raise ValueError(
            f"cell_coords for observation {name!r} carry ARRAY-valued points on axis {axis!r}, "
            f"but a grid coordinate holds scalars, so these are in different currencies. The "
            f"producer hands each cell's point index over instead (callbacks.cell_coordinates); the points "
            f"themselves never reach the container."
        )
    if np.issubdtype(cell.dtype, np.number) and np.issubdtype(grid.dtype, np.number):
        pos = _nearest_index(cell, grid)
        snapped = grid[pos]
        err = np.abs(np.asarray(cell, dtype=float) - np.asarray(snapped, dtype=float))
        tol = 1e-6 * np.maximum(np.abs(cell), np.abs(snapped))
        if np.any(err > tol):
            i = int(np.argmax(err - tol))
            raise ValueError(
                f"cell_coords for observation {name!r} carry value {cell[i]!r} on axis {axis!r}, "
                f"too far from every declared grid point (nearest: {snapped[i]!r}) to be a storage "
                f"round-trip. The column is paired with the wrong axis, or the grid changed under "
                f"the cells; snapping it silently would relabel the surface."
            )
        return pos
    index = {v: i for i, v in enumerate(grid.tolist())}
    absent = sorted({v for v in cell.tolist() if v not in index}, key=repr)
    if absent:
        raise ValueError(
            f"cell_coords for observation {name!r} put value(s) {absent} on axis {axis!r}, "
            f"which the grid does not declare (it has {grid.tolist()})."
        )
    return np.asarray([index[v] for v in cell.tolist()])


def _axis_points_dataarray(name, points):
    """The materialised points of an ARRAY-valued axis, keyed by its point index.

    An axis of whole arrays coordinates its grid dimension on the point INDEX (an xarray coordinate is a 1-D index of scalars), and that index is meaningless once the run ends unless the points ride along — recovering WHICH matrix a cell used otherwise needs the builder that produced them. The leading dim takes the axis's own name with ``arange(n)`` coords, so it aligns with the grid dimension when merged into a result Dataset and a cell's coordinate value selects its point directly. Inner dims follow the node-array convention (``node`` for per-node vectors, ``node_i``/``node_j`` for per-edge matrices).
    """
    a = np.asarray(points)
    inner = _node_array_dims(a.shape[1:]) or list(placeholder_dims(name, a.ndim - 1))
    return xr.DataArray(a, dims=[name, *inner], coords={name: np.arange(a.shape[0])}, name=name)


def _host_reduced_to_observations(name, out):
    """Wrap a cross-trial (``reduce: trials``) pipeline result as named ``xr.DataArray``s.

    ``out`` is what the host-side stage returned: an array-like, or a flat dict of array-likes. A single-entry dict stores under the observation's own ``name``; a multi-entry dict stores each entry under ``<name>_<key>``. Nested dicts are refused — the stage contract is arrays.
    """
    if isinstance(out, dict):
        if any(isinstance(v, dict) for v in out.values()):
            raise TypeError(f"reduce: trials stage {name!r} returned a nested dict; return array-likes")
        if len(out) == 1:
            return {name: xr.DataArray(np.asarray(next(iter(out.values()))), name=name)}
        return {f"{name}_{k}": xr.DataArray(np.asarray(v), name=f"{name}_{k}") for k, v in out.items()}
    return {name: xr.DataArray(np.asarray(out), name=name)}


def _stacked_to_dataarray(
    stacked_arr, axes_info, intrinsic_ts=None, n_trials=1, name=None, cell_coords=None, dims=None, nodes=None
):
    """Build an ``xr.DataArray`` from a parameter-grid-stacked array.

    Outer dims correspond to exploration axes (parameter names with their explored values as coords). When ``n_trials > 1`` and the leading inner axis matches, a ``trial`` dim is inserted after the grid dims. Remaining inner dims are the declared ``dims``; undeclared ones follow the simulation convention ``(time, variable, node, mode)`` only when ``intrinsic_ts`` carries a multi-step time vector matching the leading remaining shape, and are otherwise positional (:func:`_inner_dims`).

    ``cell_coords`` (``{axis_name: per_cell_values}``) is each cell's actual parameter values read back from the grid, in the grid's OWN emission order. It keys results by value rather than by position, because a ``Space`` emits cells in pytree-leaf order, which is NOT the ``axes_info`` order whenever the swept axes live on different state sub-objects (dynamics/coupling/graph) — a plain positional reshape would then scramble the surface. Every keyed payload is first built flat, one ``point`` per cell with each axis's value hung on it as a coordinate. A flat subset (one HPC array task's shard) is returned in that form, self-describing, so it reassembles by parameter value across tasks. A full Cartesian product is additionally pivoted into the rectangular grid by ``set_index`` + ``unstack`` — the same idiom shard reassembly uses — after each cell coordinate is snapped onto the declared grid value it names (:func:`_axis_positions`), because a float that round-tripped through a file need not compare equal to the declared one and unstack places by coordinate identity. Cells whose snapped values collide cannot be a grid and raise.

    ``dims`` are the payload's DECLARED per-cell axis names; supply them whenever the spec knows them (see :func:`_inner_dims`). ``nodes`` are the network's node labels, hung on whichever declared dim is the node axis — a swept observation is selected by label the same way an unswept one is, and without them a sweep's node axis is addressable only by index.
    """
    if stacked_arr is None:
        return None
    arr = np.asarray(stacked_arr)
    grid_dims = []
    grid_coords = {}
    grid_sizes = []
    for ax in axes_info:
        ax_name = ax.get("name") if isinstance(ax, dict) else getattr(ax, "name", None)
        if not ax_name:
            continue
        ax_vals = ax.get("explored_values") if isinstance(ax, dict) else getattr(ax, "explored_values", None)
        ax_n = _axis_size(ax)
        grid_dims.append(ax_name)
        grid_sizes.append(int(ax_n) if ax_n is not None else None)
        if ax_vals is not None:
            grid_coords[ax_name] = np.asarray(ax_vals)

    # Keyed payloads are built flat first — one ``point`` per cell, axis values as coordinates. A full Cartesian product is then pivoted into the rectangular grid below; a subset keeps the flat, self-describing form.
    _full_grid = bool(grid_sizes) and all(s is not None for s in grid_sizes) and arr.shape[0] == int(np.prod(grid_sizes))
    _to_grid = cell_coords is not None and _full_grid and bool(grid_dims)
    if _to_grid:
        _missing = [n for n in grid_dims if n not in cell_coords or n not in grid_coords]
        if _missing:
            raise ValueError(
                f"cell_coords cannot place observation {name!r} into its grid: no per-cell "
                f"values for axis(es) {_missing} (have {sorted(cell_coords)}). A positional "
                f"reshape would scramble the surface whenever the Space emission order "
                f"differs from the declared axis order, so this is an error, not a fallback."
            )
        cell_coords = {
            _n: np.asarray(grid_coords[_n])[_axis_positions(cell_coords[_n], grid_coords[_n], _n, name)] for _n in grid_dims
        }
    if cell_coords is not None or (grid_dims and not _full_grid):
        n_points = arr.shape[0]
        coords = {}
        for k, v in (cell_coords or grid_coords).items():
            vv = np.asarray(v)
            if vv.ndim == 1 and vv.shape[0] == n_points:
                coords[k] = ("point", vv)
        arr, payload_dims, payload_coords = _payload_layout(arr, arr.shape[1:], n_trials, intrinsic_ts, dims, nodes, name)
        da = xr.DataArray(data=arr, dims=["point", *payload_dims], coords={**coords, **payload_coords}, name=name)
        return point_grid(da, grid_dims, grid_coords, f"observation {name!r}") if _to_grid else da

    # Multi-axis 'product'-mode explorations come back with a flat leading dim of size prod(grid_sizes). Reshape into per-axis dims so the DataArray gets one named axis per parameter.
    if (
        len(grid_dims) > 1
        and arr.ndim >= 1
        and all(s is not None for s in grid_sizes)
        and arr.shape[0] == int(np.prod(grid_sizes))
    ):
        arr = arr.reshape(tuple(grid_sizes) + arr.shape[1:])

    n_grid = len(grid_dims)
    inner_shape = arr.shape[n_grid:]

    # A trials-only exploration stacks one observable_fn call on a synthetic leading axis, collapsed where the trials follow it or, for one trial, where the payload is one axis longer than its declared dims.
    stacked = inner_shape[1:2] == (n_trials,) if n_trials > 1 else dims is not None and len(inner_shape) == len(dims) + 1
    if n_grid == 0 and inner_shape[:1] == (1,) and stacked:
        arr = arr[0]
        inner_shape = inner_shape[1:]

    arr, payload_dims, payload_coords = _payload_layout(arr, inner_shape, n_trials, intrinsic_ts, dims, nodes, name)
    return xr.DataArray(data=arr, dims=[*grid_dims, *payload_dims], coords={**grid_coords, **payload_coords}, name=name)


def stimulus_waveforms(experiment) -> dict:
    """``{name: expression in t}`` for every stimulus of *experiment* that is one signal in time.

    The candidates are the events the run integrates as time-domain inputs (:func:`~tvbo.templates.tvboptim.utils.active_stimulus_events`), so the target of a ``fisher`` analysis, which is never integrated, is not among them. Of those, a condition-triggered (``continuous``/``discrete``) event fires on the state and a data-driven one (``dataLocation``) is already a file, so both are left out. Each remaining equation has its scalar parameters substituted, and one that still keeps a symbol other than ``t`` (an unset or per-node parameter) has no single signal in ``t`` and is left out too. The waveform is the event's shape before its per-node ``weights``. :func:`stimulus_signals` writes exactly these, and the experiment report shows the same set as display equations.
    """
    from sympy import Symbol

    from tvbo.parse.expression import array_syntax
    from tvbo.parse.text import sympify
    from tvbo.templates.tvboptim.utils import active_stimulus_events, is_data_driven_event

    t = Symbol("t")
    waveforms = {}
    for event in active_stimulus_events(experiment):
        rhs = getattr(getattr(event, "equation", None), "rhs", None)
        if (
            rhs is None
            or is_data_driven_event(event)
            or str(getattr(event, "event_type", "")).lower() in ("continuous", "discrete")
        ):
            continue
        values = {
            str(k): float(p.value)
            for k, p in keyed_items(getattr(event, "parameters", None), "parameters")
            if p.value is not None and np.ndim(p.value) == 0
        }
        expr = sympify(array_syntax(str(rhs)), locals={k: Symbol(k) for k in [*values, "t"]}).subs(values)
        if not expr.free_symbols - {t}:
            waveforms[str(event.name)] = expr
    return waveforms


def stimulus_signals(experiment, time) -> dict:
    """``{"event__<name>": DataArray}``, every stimulus waveform of *experiment* (:func:`stimulus_waveforms`) evaluated on *time*.

    A stimulus is a symbolic equation in ``t`` and its own parameters, so the signal a run was driven with can be recomputed exactly on the recorded clock and kept beside the trajectory it drove; a figure then draws the drive and the response from one container instead of retyping the pulse. *time* is the measurement clock of the recorded trajectory, the clock the backends evaluate the equation on.
    """
    from sympy import Symbol, lambdify

    t = np.asarray(time, dtype=float)
    return {
        f"event__{name}": xr.DataArray(
            np.array(np.broadcast_to(np.asarray(lambdify(Symbol("t"), expr, modules="numpy")(t), dtype=float), t.shape)),
            dims=["time"],
            coords={"time": t},
        )
        for name, expr in stimulus_waveforms(experiment).items()
    }


def _payload_layout(arr, inner_shape, n_trials, intrinsic_ts, dims, nodes, name=None):
    """``(arr, dims, coords)`` for the per-cell payload trailing a stacked exploration array, whatever leads it.

    *inner_shape* is the shape after the leading ``point`` or grid axes. A leading axis of length *n_trials* becomes ``trial``; the rest are named by :func:`_inner_dims` against the time vector *intrinsic_ts* carries (its first row when it is stacked per cell) and the DECLARED *dims*. Trailing singleton inner axes are dropped, so an axis that carries no information (a mode or node of size 1) is not fabricated — but never a declared axis: a single-node observation still has a node axis, because it said so. Node labels ride on whichever inner axis is a node axis (:func:`_node_coords`). Returns *arr* with the dropped axes squeezed out.
    """
    coords = {}
    trial_dims = []
    if n_trials > 1 and len(inner_shape) > 0 and inner_shape[0] == n_trials:
        trial_dims = ["trial"]
        coords["trial"] = np.arange(n_trials)
        inner_shape = inner_shape[1:]
    ts_arr = None
    if intrinsic_ts is not None:
        ts_arr = np.asarray(intrinsic_ts)
        while ts_arr.ndim > 1:
            ts_arr = ts_arr[0]
    inner_dims, inner_coords = _inner_dims(inner_shape, ts_arr, dims, name)
    coords.update(inner_coords)
    while inner_dims and arr.shape[-1] == 1 and inner_dims != list(dims or []):
        arr = arr[..., 0]
        inner_dims = inner_dims[:-1]
    # A recorded trajectory of one state variable arrives with that axis already gone, so the template would hand the node axis the name `variable`; the network's node count tells the two apart, and the axis then carries the node labels like every other node axis.
    if not dims and nodes is not None and len(nodes) and "node" not in inner_dims and "variable" in inner_dims:
        i = inner_dims.index("variable")
        if arr.shape[arr.ndim - len(inner_dims) + i] == len(nodes):
            inner_dims[i] = "node"
    coords.update(_node_coords(inner_dims, arr.shape[-len(inner_dims) :] if inner_dims else (), nodes))
    return arr, trial_dims + inner_dims, coords


def reassemble_shards(source, pattern="*__results.nc", to_grid=False, point_dim="point"):
    """Concatenate sharded exploration outputs into the full sweep result.

    Each HPC array task writes its slice of the sweep as a flat ``point``-dim ``DataArray`` whose per-cell parameter values are coordinates (see :meth:`ExperimentResult.save`). This is the analysis-pass side of the two-stage HPC pattern: it reads every shard file, concatenates them along ``point``, and — with ``to_grid=True`` — pivots ``point`` into one dimension per swept parameter, giving the full rectangular grid addressed by value (order-independent, so it is robust to how tasks were sharded).

    Args:
        source: a directory to scan with *pattern*, or an explicit list of paths.
        pattern: glob for shard files when *source* is a directory.
        to_grid: pivot the flat ``point`` dim onto the swept parameters (:func:`_pivot_points`).
        point_dim: name of the flat cell dimension written by the shards.

    Returns:
        The concatenated ``DataArray`` (flat ``point`` dim), or the pivoted one when ``to_grid`` is set.
    """
    import glob
    import os

    if isinstance(source, (str, os.PathLike)):
        src = os.fspath(source)
        paths = sorted(glob.glob(os.path.join(src, pattern))) if os.path.isdir(src) else sorted(glob.glob(src))
    else:
        paths = list(source)
    if not paths:
        raise FileNotFoundError(f"no part matched {source!r} (pattern {pattern!r})")

    combined = xr.concat([xr.open_dataarray(p) for p in paths], dim=point_dim)
    return _pivot_points(combined, point_dim) if to_grid else combined


def point_grid(cells, grid_dims, grid_coords, what: str):
    """*cells*, laid on a flat ``point`` dim and each carrying its value on every axis of *grid_dims* as a coordinate there, as the grid keyed by value: one dim per axis in *grid_dims* order, each holding *grid_coords* in its declared order.

    The layout an experiment's swept observation and a swept analysis share, so a cell is found by the value it was computed at, never by position.

    Raises:
        ValueError: Two cells of *what* sit at one grid point, so the per-cell values do not identify every cell.
    """
    try:
        if len(grid_dims) > 1:
            grid = cells.set_index(point=list(grid_dims)).unstack("point")
        else:
            grid = cells.swap_dims({"point": grid_dims[0]})
        grid = grid.reindex({n: grid_coords[n] for n in grid_dims}, copy=False)
    except ValueError as e:
        raise ValueError(
            f"the cells of {what} map {cells.sizes['point']} cells onto fewer distinct grid cells — the per-cell values do not identify every cell uniquely."
        ) from e
    return grid.transpose(*grid_dims, ...)


def _one_value_per_point(values, declared=()):
    """*values* with those that differ by no more than rounding, 16 times the precision of their type, set to one of them: jobs on different processors can compute one swept value to a different last bit, which would split its row of the grid in two.

    A value within that precision of its nearest *declared* one, relative to the largest declared, takes the declared value, since a point near zero of an axis that crosses it carries the rounding of the axis's ends. Any others that agree to that precision relative to themselves take the smallest of them.
    """
    values, declared = np.asarray(values), np.asarray(declared)
    if values.dtype.kind != "f":
        return values
    if declared.size and declared.dtype.kind in "iuf":
        nearest = declared[_nearest_index(values, declared)]
        largest = np.abs(declared[np.isfinite(declared)]).max(initial=0)
        near = np.isclose(values, nearest, rtol=0.0, atol=16 * np.finfo(values.dtype).eps * largest)
        values = np.where(near, nearest, values)
    distinct, position = np.unique(values, return_inverse=True)
    starts = np.r_[True, ~np.isclose(distinct[1:], distinct[:-1], rtol=16 * np.finfo(values.dtype).eps, atol=0.0)]
    return distinct[starts][np.cumsum(starts) - 1][position]


def _pivot_points(combined, point_dim, axes=()):
    """Shard cells concatenated along *point_dim*, addressed by the coordinates they carry along it.

    Several coordinates pivot the flat dim into one leading dim per parameter in the order of *axes*, as a run of the whole sweep writes them: the full rectangular grid addressed by value, so shard order does not move a value. A single coordinate (a one-parameter sweep, or a branch restart's ``branch_point`` index) is a flat, ordered sequence rather than a grid: it is sorted by that coordinate and made the dimension, since ``unstack`` needs a multi-index. With none, the cells stay flat.
    """
    coord_names = [c for c in combined.coords if point_dim in combined[c].dims and c != point_dim]
    if len(coord_names) >= 2:
        order = [*(c for c in axes if c in coord_names), *(c for c in coord_names if c not in axes)]
        return combined.set_index({point_dim: order}).unstack(point_dim).transpose(*order, ...)
    if len(coord_names) == 1:
        return combined.sortby(coord_names[0]).swap_dims({point_dim: coord_names[0]})
    return combined


def _recorded_pins(container: str) -> dict[str, float]:
    """Every ``--pin`` assignment in the command the sidecar of *container* records for its run, but those whose value its own parts do not share (:data:`tvbo.data.provenance.VARIED`), which are axes it holds; empty when it records none.

    Raises:
        ValueError: The sidecar cannot be read, does not parse or is not the mapping a run writes, the command it records does not parse, or it pins a parameter at a value that is not a number; it names the container.
    """
    import shlex

    import yaml

    from tvbo.data.provenance import VARIED
    from tvbo.utils.yaml_loader import read_recorded

    sidecar = Path(container).with_suffix(".yaml")
    if not sidecar.exists():
        return {}
    try:
        recorded = read_recorded(sidecar)
        activities = ((recorded or {}).get("provenance") or {}).get("activities") or []
        words = [w for activity in activities for w in shlex.split(str(activity.get("command") or ""))]
        assignments = [w.removeprefix("--pin=") for w in words if w.startswith("--pin=")]
        assignments += [nxt for word, nxt in zip(words, words[1:], strict=False) if word == "--pin"]
        return {p: float(v) for p, _, v in (a.rpartition("=") for a in assignments) if v != VARIED}
    except (AttributeError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"the command {sidecar} records for {container!r} gives no readable --pin: {exc}") from exc


def _pinned_cell(path: str, axes: dict[str, tuple]):
    """The cell at *path*, opened lazily and without its pins, and the value it was pinned at on each axis.

    A pinned run keeps each pin as a scalar coordinate of its container (:meth:`ExperimentResult.save`), so the cell says where it sits whatever its axis declares. A container written before that is placed by the ``--pin`` its sidecar's provenance records (:func:`_recorded_pins`).

    Raises:
        ValueError: The recorded command pins a parameter no axis in *axes* sweeps, or, for a cell that holds no pin of its own, does not parse; it names the cell.
    """
    ds = xr.open_dataset(path, engine="h5netcdf")
    held = {parameter: ds[parameter].item() for parameter in axes if parameter in ds.coords and ds[parameter].ndim == 0}
    try:
        recorded = _recorded_pins(path)
    except ValueError:
        if not held:
            raise
        recorded = {}  # the provenance joins argv unquoted, so a quote in any argument leaves the command unparsable while the container still places the cell
    foreign = sorted(set(recorded) - set(axes))
    if foreign:
        raise ValueError(
            f"cell {path!r} was pinned on {foreign}, which none of the swept axes {sorted(axes)} declares; it is not a cell of this sweep."
        )
    return ds.drop_vars(list(held)), held or recorded


def _lift_axis_tables(paths: list[str], datasets: list, part: str):
    """*datasets* without their ``axis_points__*`` variables, and those tables once.

    Each table is one sweep-wide axis table, not per-part data, so joining parts would repeat it once per part; every part must carry the same one. A shard suffixes a table's dimension (``<axis>__point``) to keep it clear of its flat per-point coordinate, and on the joined grid the axis is a dimension, so the name goes back.

    Raises:
        ValueError: A *part* disagrees with its siblings on a table; it names the file.
    """
    names = sorted({str(k) for ds in datasets for k in ds.data_vars if "axis_points__" in str(k)})
    tables = {k: datasets[0][k] for k in names if k in datasets[0]}
    for path, ds in zip(paths, datasets, strict=True):
        for k in names:
            if k not in ds.data_vars or (k in tables and not ds[k].equals(tables[k])):
                raise ValueError(
                    f"{part} {path!r} disagrees with its siblings on {k!r}; the parts were not produced by one sweep's axis table, so their points do not name the same values and cannot be joined."
                )
    renamed = {
        k: da.rename({d: str(d)[: -len("__point")] for d in da.dims if str(d).endswith("__point")}) for k, da in tables.items()
    }
    return [ds.drop_vars(names) for ds in datasets] if names else datasets, renamed


def _is_shard(path: str) -> bool:
    """Whether the part at *path* is one array task's shard rather than a pinned cell: the container says so (``is_shard``, which :meth:`ExperimentResult.save` writes on every shard), or, for a shard written before that attribute, its name carries the ``split-`` entity ``tvbo run --shard`` gives it. A flat ``point`` dimension is no marker, since a cell still sweeping two vectorised axes has one too."""
    import h5py

    if re.search(r"_split-\d+_", os.path.basename(path)):
        return True
    with h5py.File(path, "r") as h5:
        return bool(h5.attrs.get("is_shard", 0))


def open_pinned_cells(paths: list[str], axes: dict[str, tuple]):
    """The parts at *paths*, each opened lazily without its pins, the value each was pinned at on each axis (:func:`_pinned_cell`), and the parameters of *axes* any of them is pinned on, in the order of *axes*."""
    opened = [_pinned_cell(path, axes) for path in paths]
    pins = [pinned for _, pinned in opened]
    return [ds for ds, _ in opened], pins, [parameter for parameter in axes if any(parameter in pinned for pinned in pins)]


def label_hits(labels, value) -> np.ndarray:
    """The positions among *labels* that name *value*: within a relative 1e-9 where both read as numbers, a label spelled as text such as ``1e-3`` included, since a value that round-tripped through a file or a command line need not compare equal to the label it was written from; by its text otherwise."""
    labels = np.asarray(labels)
    try:
        return np.flatnonzero(np.isclose(labels.astype(float), float(value), rtol=1e-9, atol=0.0))
    except (TypeError, ValueError):
        return np.flatnonzero(labels.astype(str) == str(value))


def place_pinned_cells(paths: list[str], pins: list[dict], fanned: list[str], axes: dict[str, tuple]) -> dict[tuple, int]:
    """``{point: i}``, the part ``paths[i]`` at the point of the grid its pins ``pins[i]`` (:func:`open_pinned_cells`) name, a point being the position of the pinned value among the declared values *axes* gives each *fanned* axis.

    A pin names its declared value as :func:`label_hits` matches them.

    Raises:
        ValueError: A part holds no pin and records none, is pinned on other axes than *fanned* or at a value its axis does not declare, two parts hold one point, or a point of the grid has no part. Each names the part or the point.
    """
    import itertools

    declared = {p: np.asarray(axes[p]) for p in fanned}

    def _position(path, parameter, value) -> int:
        hits = label_hits(declared[parameter], value)
        if hits.size != 1:
            raise ValueError(
                f"cell {path!r} is pinned at {parameter} = {value!r}, which is not one of the axis's declared values {list(axes[parameter])}."
            )
        return int(hits[0])

    cells: dict[tuple, int] = {}
    for at, (path, pinned) in enumerate(zip(paths, pins, strict=True)):
        if not pinned:
            raise ValueError(
                f"{path!r} is pinned on none of the swept axes {sorted(axes)} and its sidecar records no --pin, so it is not a cell of this sweep; gather one sweep's cells at a time."
            )
        if set(pinned) != set(fanned):
            raise ValueError(
                f"cell {path!r} is pinned on {sorted(pinned)}, where the cells together are pinned on {sorted(fanned)} of the swept axes {sorted(axes)}; the cells are not one sweep's."
            )
        point = tuple(_position(path, parameter, pinned[parameter]) for parameter in fanned)
        if point in cells:
            raise ValueError(
                f"cells {paths[cells[point]]!r} and {path!r} both hold the point {pinned}; a grid has one cell per point."
            )
        cells[point] = at
    grid_points = list(itertools.product(*(range(len(axes[parameter])) for parameter in fanned)))
    missing = [point for point in grid_points if point not in cells]
    if missing:
        first = {p: axes[p][i] for p, i in zip(fanned, missing[0], strict=True)}
        raise ValueError(
            f"{len(missing)} of {len(grid_points)} cells are missing, the first at {first}; run them before gathering."
        )
    return cells


def _stack_pinned_cells(paths: list[str], axes: dict[str, tuple], whole_run: frozenset[str] = frozenset(), names=None):
    """The cells at *paths*, each one point of the axes it was pinned on (:func:`open_pinned_cells`, :func:`place_pinned_cells`), joined on those axes into one grid.

    The cells of an exploration whose every cell is a whole run (*whole_run*, the parameters of its axes) are pinned on exactly those axes, each named in the grid by the name its axis states (*names*, by parameter) before anything below reads it, each holding the whole run, and are joined by :func:`_pad_whole_runs`; any other cells must agree on every axis they hold. Cells timed on different machine classes are all kept, the timing record naming each cell's machine over the pinned axes (:func:`tvbo.data.dataref.with_cell_machines`).

    *axes* gives each exploration axis's declared values by parameter, in the order a run of the whole sweep lays them out. A pinned axis is a dimension of the grid, and every point of the grid must be there exactly once. The exploration's outputs and its axis tables are those a run of the whole sweep writes. The base run's variables differ: each cell ran its own base run at its pinned values, so they carry the pinned axes too, one base run per cell, where a run of the whole sweep holds one at the declared values. Each cell's data is read once and joined, so the gather holds the cells and the grid joined from them, about three times the decompressed grid at its peak.

    Raises:
        ValueError: The cells are pinned on every swept axis, or are not pinned on exactly the *whole_run* axes when those are given; a cell is not placed (:func:`place_pinned_cells`); or cells disagree on an axis table. Each names the file or the point.
    """
    datasets, pins, fanned = open_pinned_cells(paths, axes)
    if whole_run and set(fanned) != whole_run:
        raise ValueError(
            f"the cells under {os.path.dirname(paths[0])!r} are pinned on {sorted(fanned)}, and the axes whose every cell is a whole run are {sorted(whole_run)}; only cells pinned on exactly those are gathered as whole runs."
        )
    if fanned and set(fanned) == set(axes) and not whole_run:
        raise ValueError(
            f"the cells under {os.path.dirname(paths[0])!r} are pinned on every swept axis {sorted(axes)}, so each ran its base run alone and holds no exploration output; a run of the whole sweep writes the exploration's, so these cells are not gathered into its container."
        )
    from tvbo.data.dataref import with_cell_machines

    named = names or {}
    datasets = [ds.rename({p: n for p, n in named.items() if p in ds.variables}) for ds in datasets]
    pins = [{named.get(p, p): value for p, value in pin.items()} for pin in pins]
    fanned, axes = [named.get(p, p) for p in fanned], {named.get(p, p): values for p, values in axes.items()}
    cells = place_pinned_cells(paths, pins, fanned, axes)
    positions = [dict(zip(fanned, point, strict=True)) for point, _ in sorted(cells.items(), key=lambda cell: cell[1])]

    datasets, tables = _lift_axis_tables(paths, datasets, "cell")
    datasets, machines = _machines_apart(paths, datasets)
    if whole_run:
        grid = _pad_whole_runs(paths, datasets, cells, fanned, axes)
        return with_cell_machines(grid, machines, positions).assign(tables)
    for dim in sorted({str(d) for ds in datasets for d in ds.dims}):
        lengths = [ds.sizes.get(dim, 0) for ds in datasets]
        if len(set(lengths)) > 1:
            first = next(i for i, n in enumerate(lengths) if n)
            other = next(i for i, n in enumerate(lengths) if n != lengths[first])
            on_it = sorted(str(v) for v in datasets[first].data_vars if dim in datasets[first][v].dims)
            raise ValueError(
                f"cells {paths[first]!r} and {paths[other]!r} hold {dim!r} at lengths {lengths[first]} and {lengths[other]}, so {', '.join(on_it)} cannot be joined into one grid; a base run whose length depends on the pinned value is not gathered."
            )

    for name in sorted({str(n) for ds in datasets for n in ds.indexes}):
        holders = [i for i, ds in enumerate(datasets) if name in ds.indexes]
        other = next((i for i in holders if not datasets[i].indexes[name].equals(datasets[holders[0]].indexes[name])), None)
        if other is not None:
            raise ValueError(
                f"cells {paths[holders[0]]!r} and {paths[other]!r} hold {name!r} at different values, so they cannot be joined into one grid."
            )

    grid = _join_cells(datasets, cells, fanned, axes, join="exact")
    return with_cell_machines(grid, machines, positions).assign(tables)


def _machines_apart(paths: list[str], datasets: list) -> tuple[list, list]:
    """*datasets*, the cells at *paths*, with the machine each one's timing record names taken off it where they name more than one class, and those machines, none where they name one class or none (:func:`tvbo.data.dataref.machines_apart`).

    Raises:
        ValueError: A cell is itself a gather of cells timed on different classes, whose machines it names along axes this gather does not lay its cells on; it names the cell.
    """
    from tvbo.data.dataref import CELL_MACHINE, machines_apart

    nested = next(
        (path for path, ds in zip(paths, datasets, strict=True) if any(str(n).startswith(CELL_MACHINE) for n in ds.coords)),
        None,
    )
    if nested is not None:
        raise ValueError(
            f"cell {nested!r} is itself a gather of cells timed on different machine classes, which names each one's machine along its own axes; gather the runs it was gathered from instead."
        )
    apart = [ds.copy() for ds in datasets]
    return apart, machines_apart([list(ds.data_vars.values()) for ds in apart])


def _join_cells(datasets: list, cells: dict[tuple, int], fanned: list[str], axes: dict[str, tuple], **combine):
    """*datasets* joined on the *fanned* axes, the cell at each point of the grid being ``datasets[cells[point]]``, with the axes laid out in the order of *axes*; *combine* is passed to :func:`xarray.combine_nested`."""

    def _nested(prefix, depth):
        if depth == len(fanned):
            # The declared value, so cells written at values a float apart from it still share one coordinate.
            return datasets[cells[prefix]].expand_dims({p: [axes[p][i]] for p, i in zip(fanned, prefix, strict=True)})
        return [_nested((*prefix, i), depth + 1) for i in range(len(axes[fanned[depth]]))]

    from tvbo.data.dataref import joined_attrs

    grid = xr.combine_nested(_nested((), 0), concat_dim=fanned, combine_attrs=joined_attrs, **combine)
    return grid.transpose(*(parameter for parameter in axes if parameter in grid.dims), ...)


_FREE_PARAMETER = re.compile(r"optimization__.+?__(?:fitted|history|selected|start)__")
"""The name of a variable holding a free parameter of a fit: its fitted value, its path over the steps, or its value in the selected fit and at the starts of a multi-start one."""

_NODE_AXES = frozenset({"node", "node_i", "node_j"})
"""The axes a free parameter takes when each node or edge has a value of its own."""


def _free_parameters_on_shared_axes(datasets: list) -> list:
    """*datasets*, the cells of a whole-run exploration, with a free parameter that some of them fit as one value and others per node or edge laid on the node axes in all of them.

    A parameter fitted as one value holds at every node, so laying it on the nodes of its own cell, or on those of the cell fitting it per node where its own cell stores nothing on nodes, states what the cell fitted. Any other difference of axes is left for the caller to refuse.
    """
    fullest: dict = {}
    for ds in datasets:
        for name in filter(_FREE_PARAMETER.match, map(str, ds.data_vars)):
            if name not in fullest or len(ds[name].dims) > len(fullest[name][name].dims):
                fullest[name] = ds

    def _laid_out(ds, name):
        dims = fullest[name][name].dims
        missing = set(dims) - set(ds[name].dims)
        if not missing or not missing <= _NODE_AXES or not set(ds[name].dims) <= set(dims):
            return ds[name]
        holder = {d: ds if d in ds.dims else fullest[name] for d in missing}
        return (
            ds[name]
            .expand_dims({d: h[d].values if d in h.indexes else h.sizes[d] for d, h in holder.items()})
            .transpose(*dims)
        )

    return [ds.assign({name: _laid_out(ds, name) for name in fullest if name in ds}) for ds in datasets]


def _pad_whole_runs(paths: list[str], datasets: list, cells: dict[tuple, int], fanned: list[str], axes: dict[str, tuple]):
    """The cells of an exploration whose every cell is a whole run, *datasets* at the points *cells* gives on the *fanned* axes, joined into one grid (:func:`_join_cells`).

    Whole runs differ where a run decides its own length: a history a wall-time budget cut short, a stop only some fits reached. An axis the cells hold at different labels is joined on its labels, or on its positions where no cell labels it, and padded with NaN, and what each cell holds is recorded on the grid (:func:`recorded_extents`), so a reference that selects one cell reads back, label by label, what the cell wrote, and a reference that reaches padding, labels some of its cells do not hold or an output some of them never wrote, is refused (:func:`tvbo.data.dataref.trim_to_cell`). Each fanned axis is marked ``each_cell: run`` (:data:`tvbo.data.dataref.WHOLE_RUN_AXIS`), so a reference selects its cells by exact value.

    A free parameter that some cells fit as one value and others per node is laid on the nodes in every cell (:func:`_free_parameters_on_shared_axes`).

    Raises:
        ValueError: A variable is stored on different axes in different cells, or one cell labels an axis that another holds by position; each names the two cells.
    """
    from tvbo.data.dataref import WHOLE_RUN_AXIS

    datasets = _free_parameters_on_shared_axes(datasets)
    for name in sorted({str(n) for ds in datasets for n in ds.data_vars}):
        held = [i for i, ds in enumerate(datasets) if name in ds]
        other = next((i for i in held if datasets[i][name].dims != datasets[held[0]][name].dims), None)
        if other is not None:
            raise ValueError(
                f"cells {paths[held[0]]!r} and {paths[other]!r} store {name!r} on the axes {datasets[held[0]][name].dims} and {datasets[other][name].dims}, so it cannot be gathered into one container."
            )
    for dim in sorted({str(d) for ds in datasets for d in ds.dims}):
        holders = [i for i, ds in enumerate(datasets) if dim in ds.dims]
        indexed = [i for i in holders if dim in datasets[i].indexes]
        if indexed and len(indexed) != len(holders):
            bare = next(i for i in holders if i not in indexed)
            raise ValueError(
                f"cell {paths[indexed[0]]!r} labels {dim!r} and cell {paths[bare]!r} holds it by position, so the two cannot be aligned on it."
            )
    datasets, extents = cell_extents(datasets)
    # A cell's integer encoding would cast the NaN padding back.
    padded = [
        ds.drop_encoding().assign_coords({dim: np.arange(ds.sizes[dim]) for dim in extents.positional if dim in ds.dims})
        for ds in datasets
    ]
    grid = _join_cells(padded, cells, fanned, axes, join="outer", fill_value=np.nan)
    placed = {at: dict(zip(fanned, point, strict=True)) for point, at in cells.items()}
    grid = recorded_extents(grid, extents, [placed[at] for at in range(len(datasets))])
    for parameter in fanned:
        grid[parameter].attrs[WHOLE_RUN_AXIS] = "run"
    return grid


@dataclasses.dataclass(frozen=True)
class CellExtents:
    """What each of several cells holds, read off them before they are padded onto one grid (:func:`cell_extents`), for the grid to record (:func:`recorded_extents`), with what a cell that is itself a grid of padded cells records of its own cells."""

    labels: dict
    """``{axis: [labels]}``, for each axis the cells do not all hold alike, the labels of each cell along it, its positions where no cell labels it, none where it lacks the axis."""
    positional: frozenset
    """The axes among those that no cell labels."""
    written: list
    """The names of the variables each cell holds."""
    dtypes: dict
    """``{variable: dtype}``, the one type every cell holding the variable stored it in, the one its ``cell_dtype`` names where its own padding widened it."""
    holds: list
    """Each cell's own ``cell_holds__<axis>`` records, ``{axis: mask}``."""
    without: list
    """Each cell's own ``cells_without`` records, ``{variable: [cell labels]}``."""


def cell_extents(cells: list) -> tuple[list, CellExtents]:
    """*cells*, datasets about to be padded onto one grid, with the records of their own padding taken off, so that the join neither pads nor drops them, and what each holds (:class:`CellExtents`), those records included."""
    from tvbo.data.dataref import CELL_DTYPE, CELLS_WITHOUT, HOLDS

    holds = [
        {str(n)[len(HOLDS) :]: cell.coords[n].reset_coords(drop=True) for n in cell.coords if str(n).startswith(HOLDS)}
        for cell in cells
    ]
    without = [
        {str(n): json.loads(v.attrs[CELLS_WITHOUT]) for n, v in cell.data_vars.items() if CELLS_WITHOUT in v.attrs}
        for cell in cells
    ]
    stored: dict[str, set] = {}
    for cell in cells:
        for name, variable in cell.data_vars.items():
            stored.setdefault(str(name), set()).add(np.dtype(variable.attrs.get(CELL_DTYPE, variable.dtype)))
    cells = [cell.drop_vars([f"{HOLDS}{axis}" for axis in own]).copy() for cell, own in zip(cells, holds, strict=True)]
    for cell in cells:
        for variable in cell.data_vars.values():
            variable.attrs.pop(CELL_DTYPE, None)
            variable.attrs.pop(CELLS_WITHOUT, None)
    labels = {}
    for dim in sorted({str(d) for cell in cells for d in cell.dims}):
        each = [np.asarray(cell.indexes[dim]) if dim in cell.indexes else np.arange(cell.sizes.get(dim, 0)) for cell in cells]
        if any(len(e) != len(each[0]) or not np.array_equal(e, each[0]) for e in each):
            labels[dim] = each
    return cells, CellExtents(
        labels=labels,
        positional=frozenset(dim for dim in labels if not any(dim in cell.indexes for cell in cells)),
        written=[frozenset(map(str, cell.data_vars)) for cell in cells],
        dtypes={name: dtypes.pop() for name, dtypes in stored.items() if len(dtypes) == 1},
        holds=holds,
        without=without,
    )


def recorded_extents(grid, extents: CellExtents, at: list[dict]):
    """*grid*, the cells *extents* was read from (:func:`cell_extents`) padded and joined into one, each at its position *at* (``{axis: index}``) on the axes they were joined along, with what each cell holds recorded where the join padded it or the cell recorded its own padding.

    For each axis some cell holds only part of, the coordinate ``cell_holds__<axis>`` (:data:`tvbo.data.dataref.HOLDS`) over the joined axes and that axis is true where the cell holds the label, its ``positional`` attribute 1 where the join labelled the axis by its positions; a cell that records what its own cells hold carries that record over the axes it lies on into the grid's, which then lies over the joined axes and those too. An integer or boolean variable the padding widened to float records its stored type as ``cell_dtype`` (:data:`tvbo.data.dataref.CELL_DTYPE`); a variable some cells never wrote names them by their labels on the joined axes in ``cells_without`` (:data:`tvbo.data.dataref.CELLS_WITHOUT`), and a cell's own cells that never wrote it by those labels and their own. :func:`tvbo.data.dataref.trim_to_cell` reads them.
    """
    from tvbo.data.dataref import CELL_DTYPE, CELLS_WITHOUT, HOLDS, cell_labels

    joined = list(at[0])
    for dim in sorted({*extents.labels, *(d for own in extents.holds for d in own)}):
        held = grid[dim].values if dim in grid.coords else np.arange(grid.sizes[dim])
        inner = list(dict.fromkeys(d for own in extents.holds if dim in own for d in own[dim].dims if d != dim))
        mask = np.zeros((*(grid.sizes[d] for d in (*joined, *inner)), held.size), dtype=bool)
        for i, (where, own) in enumerate(zip(at, extents.holds, strict=True)):
            row = np.isin(held, extents.labels[dim][i]) if dim in extents.labels else True
            if dim in own:
                nested = _on_grid(own[dim], grid) & xr.DataArray(np.broadcast_to(row, held.shape), dims=dim)
                row = (
                    nested.expand_dims({d: grid.sizes[d] for d in inner if d not in nested.dims}).transpose(*inner, dim).values
                )
            mask[tuple(where[d] for d in joined)] = row
        if not mask.all():
            attrs = {"positional": int(dim in extents.positional and dim in grid.coords)}
            grid = grid.assign_coords({f"{HOLDS}{dim}": xr.DataArray(mask, dims=(*joined, *inner, dim), attrs=attrs)})
    cells = sorted(zip(at, extents.written, extents.without, strict=True), key=lambda cell: [cell[0][d] for d in joined])
    for name in grid.data_vars:
        dtype = extents.dtypes.get(str(name))
        if dtype is not None and dtype.kind in "iub" and dtype != grid[name].dtype:
            grid[name].attrs[CELL_DTYPE] = str(dtype)
        without = [
            cell_labels(grid, where) | point
            for where, written, own in cells
            for point in ([{}] if name not in written else own.get(str(name), []))
        ]
        if without:
            grid[name].attrs[CELLS_WITHOUT] = json.dumps(without)
    return grid


def _on_grid(mask, grid):
    """*mask*, a cell's own record of what its cells hold, on the axes of *grid* the cell was joined into: by label along an axis both label, by position along any other, false where the join padded the cell."""
    for d in mask.dims:
        if d in mask.indexes and d in grid.indexes:
            mask = mask.reindex({d: grid.indexes[d]}, fill_value=False)
        else:
            mask = mask.pad({d: (0, grid.sizes[d] - mask.sizes[d])}, constant_values=False)
    return mask


def _timed_on_one_machine(paths: list[str], datasets: list) -> None:
    """Refuse, naming both, shards of one gather whose timing records name different machine classes (:func:`tvbo.data.analysis_io.one_machine`): a shard's record is not concatenated, so the gather keeps the first shard's, which would stand for a sweep timed on two."""
    from tvbo.data.analysis_io import machine_of, one_machine

    one_machine(
        f"gathering {os.path.dirname(paths[0])!r}",
        {
            f"shard {path!r}": next((v for v in ds.data_vars.values() if machine_of(v) is not None), None)
            for path, ds in zip(paths, datasets, strict=True)
        },
        "one gathered record names one machine, so every shard of a sweep is timed on one machine class.",
    )


def _gather_shards(paths: list[str], point_dim: str, axes: dict[str, tuple]):
    """The shards at *paths* concatenated along their flat *point_dim* and pivoted by parameter value into the grid of *axes*, the declared values of each swept parameter in the order the exploration declares them (:func:`_one_value_per_point`, :func:`_pivot_points`), with the sweep-wide ``axis_points__*`` tables carried past the concatenation.

    Raises:
        ValueError: Shards disagree on an axis table, or two of them hold the same point.
    """
    datasets, tables = _lift_axis_tables(paths, [xr.open_dataset(p, engine="h5netcdf") for p in paths], "shard")
    _timed_on_one_machine(paths, datasets)
    # Only what varies by point is concatenated; the first shard's base run is kept, as a run of the whole sweep keeps one, since shards on other nodes can differ from it in the last bit.
    combined = xr.concat(datasets, dim=point_dim, data_vars="minimal", coords="minimal", compat="override")
    coord_names = [c for c in combined.coords if point_dim in combined[c].dims and c != point_dim]
    combined = combined.assign_coords(
        {c: combined[c].copy(data=_one_value_per_point(combined[c].values, axes.get(c, ()))) for c in coord_names}
    )
    points = list(zip(*(combined[c].values.tolist() for c in coord_names), strict=True))
    repeated = sorted(point for point, held in Counter(points).items() if held > 1)
    if repeated:
        raise ValueError(
            f"{len(repeated)} point(s) of the sweep are held by more than one shard under {os.path.dirname(paths[0])!r}, the first at {dict(zip(coord_names, repeated[0], strict=True))}; the shards are not one run's."
        )
    return _pivot_points(combined, point_dim, axes).assign(tables)


def write_dataset_description(out_dir, experiment) -> list:
    """Mark *out_dir* as a BIDS derivative dataset of *experiment*, if nothing has already; returns the path written, or nothing.

    ``tvbo study init`` writes this for a scaffolded study; a run or a gather given ``-o`` somewhere else still needs its results directory to declare what it is, so a reader of the bare directory knows what they have.
    """
    from tvbo.adapters.bids import DatasetDescription

    dd = os.path.join(out_dir, "dataset_description.json")
    if os.path.exists(dd):
        return []
    desc = DatasetDescription(
        Name=str(getattr(experiment, "label", None) or getattr(experiment, "id", None) or "tvbo results"),
        DatasetType="derivative",
        GeneratedBy=[{"Name": "tvbo", "Description": "TVB-Ontology simulation result"}],
    )
    with open(dd, "w", encoding="utf-8") as fh:
        fh.write(desc.to_json())
    return [dd]


def part_files(shards_root, gathered, pattern: str = "**/*_result.h5") -> list[str]:
    """The containers of the parts named by *shards_root*, a directory scanned recursively for *pattern* or a list of files and directories, sorted, without *gathered*, the container they are gathered into.

    Raises:
        FileNotFoundError: No part matches *pattern*, or a part named does not exist.
    """
    import glob

    roots = [os.fspath(shards_root)] if isinstance(shards_root, (str, os.PathLike)) else [os.fspath(p) for p in shards_root]
    missing = [root for root in roots if not os.path.exists(root)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} part(s) named do not exist, the first {missing[0]!r}.")
    # A set, since a directory and a part inside it may both be named.
    found = {
        os.path.abspath(p)
        for root in roots
        for p in (glob.glob(os.path.join(root, pattern), recursive=True) if os.path.isdir(root) else [root])
    }
    regather = os.path.exists(gathered)
    paths = sorted(p for p in found if not (regather and os.path.samefile(p, gathered)))
    if not paths:
        src = os.path.commonpath([os.path.abspath(root) for root in roots]) if roots else ""
        raise FileNotFoundError(f"no part matched {pattern!r} under {src!r}")
    return paths


def reassemble_experiment_results(
    shards_root,
    out_dir,
    pattern="**/*_result.h5",
    point_dim="point",
    stem="result",
    *,
    recipe: Callable[[str], str] | None = None,
    compress: bool = True,
    axes: Callable[[], dict[str, tuple]] | None = None,
    whole_run: frozenset[str] = frozenset(),
    names: dict[str, str] | None = None,
):
    """Gather the parts an HPC run wrote, shards or pinned cells, into one keyed ``ExperimentResult`` artifact.

    Follows the same on-disk shape as a :class:`~tvbo.classes.network.Network`: one HDF5 file (``<stem>.h5``) holding the data, plus a YAML sidecar (``<stem>.yaml``) carrying the frozen, fully-overridden experiment spec — so the result is self-describing, provenance-complete and reproducible without any extra flags.

    A part is placed by what it holds, never by where its file sits. A shard (``tvbo run --shard``) is the same ``<prefix>_result.h5`` Dataset with a flat, self-describing ``point`` dimension (see :meth:`ExperimentResult.save`); shards are concatenated along it and pivoted by parameter value into the full rectangular grid. A pinned cell (``tvbo run --pin``, or ``RunOptions(pins=...)``) records each axis it was pinned on as a scalar coordinate; cells are joined on those axes (:func:`_stack_pinned_cells`). Either way the result is one standard xarray ``Dataset`` that opens with a plain ``xarray.open_dataset("<stem>.h5")``.

    Args:
        shards_root: directory holding the parts' ``.h5`` files (scanned recursively), or the parts themselves as a list of files and directories, so a caller that knows its parts gathers no file left from an earlier run; the gathered ``<stem>.h5`` itself is not a part when *out_dir* lies inside it.
        out_dir: where the ``<stem>.h5`` (+ ``<stem>.yaml``) is written.
        pattern: glob for part files.
        point_dim: the flat cell dimension the shards wrote.
        stem: basename of the result artifact (default ``result``).
        recipe: given *out_dir*, writes whatever the recipe references there and returns the recipe's YAML, which is written as ``<stem>.yaml``. It is called before the container is written, so a recipe that fails leaves no container claiming the parts; :func:`tvbo.cli.workflow.finalize` passes the experiment's own ``freeze_yaml``, so the recipe and its frozen network are those a run of the whole sweep writes. Omit to skip the sidecar.
        compress: whether the reassembled artifact is written compressed. A gathered sweep is the archival copy of a run that will not be repeated, so it is worth the write time by default.
        axes: gives each exploration axis's declared values by parameter, which pinned cells are placed on, shards' points are matched to, and whose order the dimensions of a gathered grid take.
        whole_run: the parameters of the axes of an exploration whose every cell is a whole run; pinned cells on exactly those axes are padded where their runs differ in length (:func:`_pad_whole_runs`).
        names: the name each whole-run axis states for its dimension and coordinate (:func:`tvbo.run.cells.axis_names`), by parameter; the gathered grid names it so from the start, where the cells name it by the parameter they were pinned on.

    Returns:
        List of written paths: ``<stem>.h5``, then ``<stem>.yaml`` when *recipe* is given. What *recipe* writes beside it, such as the frozen network, is not listed.

    Raises:
        FileNotFoundError: No part matches *pattern*, or a part named does not exist.
        ValueError: The parts mix shards with other runs, pinned cells come without *axes*, or the parts are not one whole sweep (a missing, repeated or foreign part, named).
    """
    import yaml

    h5_path = os.path.join(out_dir, f"{stem}.h5")
    paths = part_files(shards_root, h5_path, pattern)
    src = os.path.commonpath([os.path.dirname(p) for p in paths])

    sharded = [_is_shard(p) for p in paths]
    if any(sharded) and not all(sharded):
        raise ValueError(
            f"the parts under {src!r} mix shards with other runs, the first of those {paths[sharded.index(False)]!r}; gather one sweep's parts at a time."
        )
    if not any(sharded) and axes is None:
        raise ValueError(
            f"the parts under {src!r} are pinned cells, which are placed on the exploration's axes; name the frozen spec that declares them."
        )
    grid = (
        _gather_shards(paths, point_dim, axes() if axes else {})
        if all(sharded)
        else _stack_pinned_cells(paths, axes(), whole_run, names)
    )
    grid.attrs.pop("is_shard", None)
    grid.attrs["tvbo_class"] = "tvbo:ExperimentResult"
    grid.attrs["gathered_parts"] = len(paths)  # marks the containers below as its inputs
    os.makedirs(out_dir, exist_ok=True)
    recorded = None if recipe is None else recipe(out_dir)
    if recorded is not None:
        grid.attrs["sidecar_file"] = f"{stem}.yaml"
    write_container(grid, h5_path, compress, experiment_units(yaml.safe_load(recorded or "{}")))
    written = [h5_path]

    if recorded is not None:
        yaml_path = os.path.join(out_dir, f"{stem}.yaml")
        Path(yaml_path).write_text(recorded, encoding="utf-8")
        written.append(yaml_path)
    return written


# Result Classes for Simulation Experiments


class SimulationResult:
    """Output from a single simulation run with its computed observations.

    Stores simulation data as an ``xr.DataArray`` with named dimensions (time, variable, node[, mode][, trial]). Observations are bound to the simulation that produced them.

    Accepts both new-style (``data=xr.DataArray``) and legacy (``result=NativeSolution, state_names=[...]``) constructor signatures for backward compatibility with generated template code.

    Attributes:
    ----------
    data : xr.DataArray or None
        Simulation data with named dims and coords.
    observations : dict
        Computed observations from this simulation (BOLD, FC, etc.).
    transient : SimulationResult or None
        The run's own settling window, as a view on the same buffer — never a second run.
    """

    def __init__(
        self,
        data=None,
        observations=None,
        transient=None,
        *,
        result=None,
        state_names=None,
        nodes=None,
        observation_dims=None,
        observation_times=None,
        units=None,
        n_transient=0,
        **kwargs,
    ):
        self._extras = {}
        self._timeseries = None
        self._units = units or {}  # {variable_name: unit_string}
        self._source = None  # back-reference to ExperimentResult (set externally)

        # ── Backward compat: accept old-style result= arg ──
        if result is not None and data is None:
            raw_data = result.data if hasattr(result, "data") else result
            raw_time = result.ts if hasattr(result, "ts") else None
            data = _to_dataarray(raw_data, raw_time, state_names, nodes)
        elif data is not None and not isinstance(data, xr.DataArray):
            data = _to_dataarray(data, None, state_names, nodes)

        # One buffer, cut by the marker: `.data` is the measured window, `.transient` its settling head, `.full` both. The slices are taken on access, so nothing is duplicated to hold them.
        self._n_transient = int(n_transient or 0)
        self._full = data
        self.data = data if self._n_transient <= 0 or data is None else data.isel(time=slice(self._n_transient, None))
        # Normalize observations to Bunch so both JAX and tvboptim results have dot-access: result.observations.BOLD_TVB  (not just dict indexing). Observations carry the axis names their reduction declared at codegen, bound to the SAME node labels the trajectory just got — the one place holding both.
        _odims = observation_dims or {}
        _otimes = observation_times or {}

        if observations:
            self.observations = Bunch(
                {k: _observation_dataarray(v, _odims.get(k), nodes, _otimes.get(k), name=k) for k, v in observations.items()}
            )
        else:
            self.observations = Bunch()
        # A backend that settles separately still hands its window over; it is reported as-is.
        self._explicit_transient = transient
        self._extras.update(kwargs)
        # Store state_names separately for cases with no data yet
        if state_names and not (data is not None and "variable" in getattr(data, "coords", {})):
            self._extras["state_names"] = state_names

    @property
    def units(self):
        """Unit mapping {variable_name: unit_string} for state/derived variables."""
        return self._units

    @property
    def full(self):
        """The whole integrated window, settle included, on the measurement clock (t <= 0 is the settle)."""
        return self._full

    @property
    def transient(self):
        """This run's settling window, or None when none was declared.

        A view on the same buffer `.data` reads, not a second simulation: `transient_time` marks part of ONE integration, and the marked head is cut here rather than integrated separately.
        """
        if self._explicit_transient is not None:
            return self._explicit_transient
        if self._n_transient <= 0 or self._full is None:
            return None
        out = SimulationResult(data=self._full.isel(time=slice(None, self._n_transient)), units=self._units)
        out._source = self._source
        return out

    # ── xarray delegation ─────────────────────────

    def sel(self, **kw):
        """Label-based selection returning a new SimulationResult."""
        out = SimulationResult(data=self.data.sel(**kw), units=self._units)
        out._source = self._source
        return out

    def isel(self, **kw):
        """Integer-based selection returning a new SimulationResult."""
        out = SimulationResult(data=self.data.isel(**kw), units=self._units)
        out._source = self._source
        return out

    @property
    def time(self):
        """Time values as numpy array (backward compatible)."""
        if self.data is not None and "time" in self.data.coords:
            return self.data.coords["time"].values
        return None

    @property
    def state_names(self):
        """State variable names from data coordinates."""
        if self.data is not None and "variable" in self.data.coords:
            v = self.data.coords["variable"].values
            return list(np.atleast_1d(v))
        return self._extras.get("state_names", [])

    @property
    def dims(self):
        """Dimension names of the data array."""
        if self.data is not None:
            return self.data.dims
        return ()

    @property
    def coords(self):
        """Coordinates of the data array."""
        if self.data is not None:
            return self.data.coords
        return {}

    # ── Backward compat: TimeSeries conversion ────

    def to_timeseries(self):
        """Convert to a full TimeSeries object for plotting and analysis.

        Returns:
        -------
        TimeSeries
            4D time series (Time, State Variable, Space, Mode)
        """
        if self._timeseries is not None:
            return self._timeseries

        if self.data is None:
            raise ValueError("No simulation data to convert")

        padded = self.data.expand_dims([d for d in ("node", "mode") if d not in self.data.dims])
        raw = np.asarray(padded.transpose("time", ..., "node", "mode").values)

        labels_dimensions = {}
        names = self.state_names
        if names:
            labels_dimensions["State Variable"] = names
        if self.data is not None and "node" in self.data.coords:
            labels_dimensions["Region"] = list(self.data.coords["node"].values)

        time = np.asarray(self.time) if self.time is not None else np.arange(raw.shape[0])
        dt = float(time[1] - time[0]) if len(time) > 1 else 1.0

        self._timeseries = TimeSeries(
            time=time,
            data=raw,
            sample_period=dt,
            labels_dimensions=labels_dimensions,
        )
        # Propagate extras that animate/plot helpers may need (e.g. graph from NetworkDynamics)
        for key in ("graph", "edge_data", "vertex_data", "node_positions"):
            val = self._extras.get(key)
            if val is not None:
                setattr(self._timeseries, key, val)
        return self._timeseries

    def plot(self, ax=None, type="timeseries", **kwargs):
        """Plot simulation results.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to plot on (single-panel plots only).
        type : str
            Plot type: 'timeseries' (default), 'phase'/'state-space', 'vector_field', 'eeg', 'power_spectrum', 'raster'.
        **kwargs
            Forwarded to the underlying plot function in ``tvbo.plot``.
        """
        if type == "raster":
            return self.data.plot(**kwargs)
        if type in {"phase", "state-space", "trajectory"}:
            from tvbo.plot.phase import plot_phase

            return plot_phase(self, ax=ax, **kwargs)
        if type == "vector_field":
            from tvbo.plot.phase import plot_vector_field

            return plot_vector_field(self, ax=ax, **kwargs)
        if type == "eeg":
            from tvbo.plot.timeseries import plot_eeg

            return plot_eeg(self, ax=ax, **kwargs)
        if type == "power_spectrum":
            from tvbo.plot.timeseries import plot_power_spectrum

            return plot_power_spectrum(self, ax=ax, **kwargs)

        # Default: timeseries
        from tvbo.plot.timeseries import plot_timeseries

        return plot_timeseries(self, ax=ax, **kwargs)

    def animate(self, type=None, **kwargs):
        """Animate simulation results.

        Parameters
        ----------
        type : str or list of str, optional
            Single panel type:
                'network' — nodes colored by state on graph layout. 'phase' — trailing trajectory in phase space. 'timeseries' — evolving time-series traces. 'pendulum' — dual-panel: pendulum bob + timeseries.
                A state variable name — selects that variable, then animates.
            List of panel types for custom multi-panel layout: e.g. ``['pendulum_bob', 'timeseries']``,
                ``['phase', 'timeseries']``
            If None, auto-selects based on available metadata.
        **kwargs
            Forwarded to the animation function.

        Returns:
        -------
        matplotlib.animation.FuncAnimation
        """
        from tvbo.plot.animate import _COMPOSITE_TYPES, _PANEL_REGISTRY, animate_multi

        # List of panels → multi-panel animation
        if isinstance(type, list):
            return animate_multi(self, type, **kwargs)

        # Named composite type (e.g. 'pendulum' → ['pendulum_bob', 'timeseries'])
        if type in _COMPOSITE_TYPES:
            return animate_multi(self, _COMPOSITE_TYPES[type], **kwargs)

        _known_types = {"network", "phase", "timeseries", None}
        result = self
        if type not in _known_types and type not in _PANEL_REGISTRY:
            # Treat as variable name selection
            result = self.sel(variable=type)
            type = None
        if type is None:
            type = result._resolve_animate_type()
        if type == "phase":
            from tvbo.plot.animate import animate_phase

            return animate_phase(result, **kwargs)
        if type == "timeseries":
            from tvbo.plot.animate import animate_timeseries

            return animate_timeseries(result, **kwargs)
        from tvbo.plot.animate import animate_network

        return animate_network(result, **kwargs)

    def _resolve_animate_type(self):
        """Pick the best animation type based on available metadata."""
        if self._extras.get("graph"):
            return "network"
        exp_result = self._source
        if exp_result is not None:
            experiment = getattr(exp_result, "source", None)
            if experiment is not None and getattr(experiment, "network", None) is not None:
                return "network"
        has_nodes = self.data is not None and "node" in getattr(self.data, "coords", {})
        if has_nodes:
            return "network"
        return "timeseries"

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        # Check extras first
        if name in self._extras:
            return self._extras[name]
        # Delegate to xarray DataArray (mean, sum, std, min, max, etc.)
        if self.data is not None and hasattr(self.data, name):
            return getattr(self.data, name)
        # Delegate to TimeSeries for plot_eeg, plot_power_spectrum, etc.
        try:
            ts = self.to_timeseries()
        except (ValueError, AttributeError, RecursionError):
            raise AttributeError(name) from None
        if hasattr(ts, name):
            return getattr(ts, name)
        raise AttributeError(f"SimulationResult has no attribute '{name}'")

    def __repr__(self):
        n_obs = len(self.observations.keys()) if self.observations else 0
        shape = getattr(self, "data", None)
        shape_str = f"{tuple(shape.shape)}" if shape is not None else "empty"
        obs_str = f", {n_obs} observations" if n_obs > 0 else ""
        return f"SimulationResult{shape_str}{obs_str}"


HISTORY_TRACKS = ("stage", "wall_time")
"""The tracks an algorithm's history holds of its own beside the quantities it tracks: ``wall_time``, the wall-clock seconds of each record, and ``stage``, the stage of each record under ``history: all_stages`` (:meth:`AlgorithmResult.join_stages`). No tracked quantity takes one of these names (:func:`tvbo.classes.optimization.refuse_reserved_tracks`), and the convergence summary leaves them out."""


def _first_finite_record(records) -> int:
    """Index of the first record, along the leading axis, whose entries are all finite; zero where fewer than two records are, or where the records are not numbers."""
    try:
        finite = np.isfinite(np.asarray(records, dtype=float))
    except (TypeError, ValueError):
        return 0
    finite = finite.reshape(finite.shape[0], -1).all(axis=1)
    return int(np.argmax(finite)) if int(finite.sum()) >= 2 else 0


class AlgorithmResult:
    """Result of an iterative algorithm (FIC, EIB, etc.).

    Provides structured access to algorithm outputs with consistent naming regardless of which algorithm was run.

    Attributes:
    ----------
    name : str
        Algorithm name
    state : Bunch
        Final state with tuned parameters
    history : Bunch
        Per-iteration tracking: parameters, observations, metrics
    pre_tuning : SimulationResult
        Simulation BEFORE algorithm (for comparison)
    post_tuning : SimulationResult
        Simulation AFTER algorithm with attached observations
    n_iterations : int
        Number of iterations run
    hyperparameters : Bunch
        Algorithm hyperparameters used (eta, window_size, etc.)
    convergence : Bunch
        Convergence metrics (final values, deltas, etc.)
    last_window : Bunch
        Each observation the loop computes over a sliding window, over the window its last iteration read. Absent for an algorithm that has none.
    """

    def __init__(
        self,
        name: str = None,
        state=None,
        history=None,
        pre_tuning=None,
        post_tuning=None,
        post_tuning_observations=None,
        n_iterations: int = None,
        hyperparameters=None,
        state_names=None,
        **kwargs,
    ):
        self.name = name
        self.state = state
        self.history = history or Bunch()

        # Wrap simulations in SimulationResult for consistent access
        if pre_tuning is not None and not isinstance(pre_tuning, SimulationResult):
            self.pre_tuning = SimulationResult(result=pre_tuning, state_names=state_names)
        else:
            self.pre_tuning = pre_tuning

        if post_tuning is not None and not isinstance(post_tuning, SimulationResult):
            self.post_tuning = SimulationResult(
                result=post_tuning,
                observations=post_tuning_observations or Bunch(),
                state_names=state_names,
            )
        elif post_tuning is None and post_tuning_observations:
            # Streaming post-eval yields observations without a trajectory; expose them.
            self.post_tuning = SimulationResult(data=None, observations=post_tuning_observations)
        else:
            self.post_tuning = post_tuning

        self.n_iterations = n_iterations
        self.hyperparameters = hyperparameters or Bunch()
        self._extras = kwargs

        # Compute convergence metrics from history
        self.convergence = self._compute_convergence()

    def _compute_convergence(self):
        """Convergence metrics from history: for every recorded quantity, the history's own tracks (:data:`HISTORY_TRACKS`) aside, its last record as `<quantity>_final` and, with more than one record, `<quantity>_delta`.

        The delta is the last record minus the first finite one. A record that is not a number says the quantity was not defined yet, as a windowed quantity is before its first full window under `window_fill: in_stage`, so the delta spans the stretch over which the quantity is defined. With fewer than two finite records it is not a number, and so is a final record taken before the quantity was defined.
        """
        conv = Bunch()
        if self.history:
            for key, vals in self.history.items():
                if key not in HISTORY_TRACKS and hasattr(vals, "__len__") and len(vals) > 0:
                    conv[f"{key}_final"] = vals[-1] if hasattr(vals, "__getitem__") else vals
                    if len(vals) > 1:
                        conv[f"{key}_delta"] = vals[-1] - vals[_first_finite_record(vals)]
        return conv

    def join_stages(self, stages: list) -> None:
        """Hold the records of every stage in *stages* in place of the last stage's, as `Algorithm.history: all_stages` declares.

        *stages* are the stages the run reached, in their declared order, each with the `history`, the `n_iterations` and, where the algorithm declares `save_every`, the `iterations` its run returned; the last of them is this result's own. Every track is joined along its records in stage order, the track `stage` names the stage of each record, counted from 0, and the iteration numbers are joined the same way, so they count within each stage. `n_iterations` becomes the sum over the stages, and the convergence is computed again over the joined history.
        """
        counts = [len(next(iter(stage.history.values()), ())) for stage in stages]
        self.history = Bunch(
            {track: np.concatenate([np.asarray(stage.history[track]) for stage in stages]) for track in self.history}
        )
        if self.history:
            self.history["stage"] = np.repeat(np.arange(len(stages)), counts)
        if self._extras.get("iterations") is not None:
            self._extras["iterations"] = np.concatenate([np.asarray(stage.iterations) for stage in stages])
        self.n_iterations = sum(int(stage.n_iterations) for stage in stages)
        self.convergence = self._compute_convergence()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._extras[name]
        except KeyError:
            raise AttributeError(f"AlgorithmResult has no attribute '{name}'") from None

    def get(self, key, default=None):
        """Dict-like get for backward compat with Bunch-based code."""
        try:
            return getattr(self, key)
        except AttributeError:
            return default

    def __repr__(self):
        n_iter = self.n_iterations or (len(next(iter(self.history.values()))) if self.history else 0)
        return f"AlgorithmResult(name='{self.name}', n_iterations={n_iter})"


class OptimizationResult:
    """Result of gradient-based optimization.

    Provides structured access to optimization outputs including loss trajectory, parameter evolution, and final simulation.

    Attributes:
    ----------
    name : str
        Optimization/loss function name
    state : Bunch
        Final optimized state (alias: fitted_params)
    history : Bunch
        Per-step tracking: loss values, states, gradients
    simulation : SimulationResult
        Post-optimization simulation with attached observations
    loss_trajectory : jnp.ndarray
        Loss values at each step (convenience accessor)
    n_steps : int
        Number of optimization steps
    final_loss : float
        Final loss value
    hyperparameters : Bunch
        Optimizer settings (learning_rate, algorithm, etc.)
    """

    def __init__(
        self,
        name: str = None,
        state=None,
        history=None,
        simulation=None,
        n_steps: int = None,
        hyperparameters=None,
        **kwargs,
    ):
        self.name = name
        self.state = state
        self.fitted_params = state  # Legacy alias
        self.history = history or Bunch()
        self.fitting_data = history  # Legacy alias

        # Wrap simulation in SimulationResult if needed
        if simulation is not None and not isinstance(simulation, SimulationResult):
            self.simulation = SimulationResult(result=simulation)
        else:
            self.simulation = simulation

        self.n_steps = n_steps
        self.hyperparameters = hyperparameters or Bunch()
        self._extras = kwargs

        # Extract loss trajectory from history
        self._extract_metrics()

    def _extract_metrics(self):
        """Extract convenience metrics from history.

        The history is keyed, not attributed: tvboptim's callbacks write into a plain ``dict``, so ``"loss" in history`` is what finds the loss and ``history.loss`` finds nothing. Reading it by attribute left ``loss_trajectory`` and ``final_loss`` None for every gradient fit, which is why neither reached the container — the sibling ``parameters`` branch below was already keyed and did work.

        Every metric is assigned on every path, including the one where a recorded loss cannot be read as numbers: an attribute left unset is not None here but an ``AttributeError`` from ``__getattr__``, which ``__repr__`` then raises on.
        """
        self.loss_trajectory = None
        self.final_loss = self.initial_loss = self.loss_improvement = None
        if self.history and "loss" in self.history:
            loss_data = self.history["loss"]
            saved = next((v for v in (getattr(loss_data, a, None) for a in ("save", "array")) if v is not None), loss_data)
            self.loss_trajectory = _loss_series(saved)

            if self.loss_trajectory is not None and len(self.loss_trajectory) > 0:
                self.final_loss = float(self.loss_trajectory[-1])
                self.initial_loss = float(self.loss_trajectory[0])
                self.loss_improvement = self.initial_loss - self.final_loss

        # The optimizer step of every saved record, which tvboptim's saving callbacks write beside the loss and a multi-start run records for all its fits.
        starts = self._extras.get("starts")
        recorded = starts if starts is not None else self.history.get("loss") if self.history else None
        try:
            self.steps = np.asarray(recorded["step"], dtype=int)
        except (KeyError, IndexError, TypeError, ValueError):
            self.steps = None

        # Wall-clock seconds at the saved steps (WallTimeCallback, or a multi-start run's shared clock), and the step a wall-time budget stopped the fit at.
        self.wall_time = None
        if self.history and "wall_time" in self.history:
            timed = self.history["wall_time"]
            self.wall_time = _loss_series(getattr(timed, "save", timed))
        stopped = self.history.get("stopped_at") if self.history else None
        self.stopped_at = int(stopped) if stopped is not None else None

        # State trajectory (from SavingParametersCallback)
        if self.history and "parameters" in self.history:
            params_data = self.history["parameters"]
            if hasattr(params_data, "save"):
                traj = params_data.save
                if hasattr(traj, "tolist"):
                    self.state_trajectory = traj.tolist()
                else:
                    self.state_trajectory = list(traj) if hasattr(traj, "__iter__") else traj
            else:
                self.state_trajectory = params_data
        else:
            self.state_trajectory = None

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._extras[name]
        except KeyError:
            raise AttributeError(f"OptimizationResult has no attribute '{name}'") from None

    def __repr__(self):
        loss_str = f", final_loss={self.final_loss:.4f}" if self.final_loss is not None else ""
        return f"OptimizationResult(name='{self.name}', n_steps={self.n_steps}{loss_str})"

    # Plotting

    def plot(self, type="summary", ax=None, figsize=None, **kwargs):
        """Plot optimization results.

        Parameters
        ----------
        type : str
            ``'summary'`` (default) – loss curve + parameter trajectories.
            ``'loss'`` – loss curve only.
            ``'parameters'`` – free-parameter evolution over steps.
            ``'state'`` – final fitted parameter values (bar charts).
        ax : matplotlib.axes.Axes, optional
            Target axes (single-panel plots only, i.e. *type='loss'*).
        figsize : tuple, optional
        **kwargs
            Forwarded to matplotlib plot calls.
        """
        from tvbo.plot.utils import use_tvbo_style

        use_tvbo_style()

        if type == "loss":
            return self._plot_loss(ax=ax, figsize=figsize, **kwargs)
        if type == "parameters":
            return self._plot_parameters(figsize=figsize, **kwargs)
        if type == "state":
            return self._plot_state(figsize=figsize, **kwargs)
        # Default: summary
        return self._plot_summary(figsize=figsize, **kwargs)

    # --- loss curve ---------------------------------------------------

    def _get_loss_values(self):
        """Return loss trajectory as a numpy array, or None."""
        if self.loss_trajectory is not None:
            return np.asarray(self.loss_trajectory)
        # Fallback: try dict-style access on history (plain dict)
        if isinstance(self.history, dict) and "loss" in self.history:
            loss_data = self.history["loss"]
            if hasattr(loss_data, "save"):
                return np.asarray(loss_data["save"])
        return None

    def _plot_loss(self, ax=None, figsize=None, **kwargs):
        loss = self._get_loss_values()
        if loss is None:
            raise ValueError("No loss trajectory available")
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize or (8, 3))
        else:
            fig = ax.get_figure()
        steps = np.arange(len(loss))
        ax.plot(steps, loss, **kwargs)
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title(self.name or "Loss")
        fig.tight_layout()
        plt.close(fig)
        return fig

    # --- parameter trajectories ---------------------------------------

    @staticmethod
    def _flatten_params(state, prefix=""):
        """Flatten a (possibly nested) state to ``{dotted_name: ndarray}``.

        Recurses into containers (dicts, objects) and returns array-like values as leaves. A leaf is anything exposing ``ndim`` — numpy and jax alike; a jax array carries an empty ``__dict__``, so it is detected as a leaf here rather than recursed into as an empty container.
        """
        flat = {}
        if state is None:
            return flat
        # Treat JAX-array-protocol objects (e.g. tvboptim Parameter, BoundedParameter) as leaf nodes — don't recurse into their internal attrs like .low / .high.
        if hasattr(state, "__jax_array__"):
            try:
                arr = np.asarray(_jax_array(state))
                if arr.dtype.kind in ("f", "i", "u"):
                    flat[prefix] = arr
            except (TypeError, ValueError):
                pass
            return flat
        items = None
        if isinstance(state, dict):
            items = state.items()
        elif hasattr(state, "__dict__") and not hasattr(state, "ndim"):
            items = ((k, v) for k, v in vars(state).items() if not k.startswith("_"))
        if items is not None:
            for k, v in items:
                name = f"{prefix}.{k}" if prefix else k
                sub = OptimizationResult._flatten_params(v, name)
                if sub:
                    flat.update(sub)
        else:
            # Leaf node
            try:
                arr = np.asarray(_jax_array(state))
                if arr.dtype.kind in ("f", "i", "u"):
                    flat[prefix] = arr
            except (TypeError, ValueError):
                pass
        return flat

    def _get_param_trajectories(self):
        """Return ``{name: array(n_steps, ...)}`` from *state_trajectory*."""
        if not self.state_trajectory:
            return {}
        all_flat = [self._flatten_params(s) for s in self.state_trajectory]
        if not all_flat or not all_flat[0]:
            return {}
        names = list(all_flat[0].keys())
        result = {}
        for name in names:
            try:
                vals = [f[name] for f in all_flat if name in f]
                if len(vals) != len(all_flat):
                    continue
                result[name] = np.stack(vals)
            except (ValueError, KeyError):
                continue
        return result

    def observe_iterates(self, observe, names, batch_size=None):
        """Store the named observations at every saved iterate as ``trajectory_observations``, each stacked along the step axis.

        The parameter callback saves only the differentiable part of the state, so each iterate is recombined with the static part of the fitted state before ``observe`` maps it to its observations: every iterate is simulated as the fit saw it, with only the free parameters moved. The iterates are stacked into one batch and mapped by ``jax.lax.map``, *batch_size* of them vectorized at a time (``None``: one at a time), so ``observe`` must trace and the batch is compiled once.

        Raises:
            ValueError: If the fit saved no iterate.
        """
        import jax
        from tvboptim.types.stateutils import combine_state, partition_state

        if not self.state_trajectory:
            raise ValueError(
                f"optimization {self.name!r} saved no parameter iterate, so its trajectory_observations have nothing to observe."
            )
        static = partition_state(self.state)[1]
        iterates = jax.tree.map(lambda *leaves: jnp.stack(leaves), *self.state_trajectory)
        observed = jax.lax.map(
            lambda diff: {name: _unwrap_observation(observe(combine_state(diff, static))[name]) for name in names},
            iterates,
            batch_size=batch_size,
        )
        self._extras["trajectory_observations"] = {name: np.asarray(observed[name], dtype=float) for name in names}

    def _plot_parameters(self, figsize=None, **kwargs):
        trajectories = self._get_param_trajectories()
        if not trajectories:
            raise ValueError("No parameter trajectories available")
        n = len(trajectories)
        fig, axes = plt.subplots(
            n,
            1,
            figsize=figsize or (8, 2.5 * n),
            sharex=True,
            squeeze=False,
        )
        axes = axes[:, 0]
        for ax, (name, values) in zip(axes, trajectories.items(), strict=True):
            steps = np.arange(values.shape[0])
            if values.ndim == 1 or (values.ndim == 2 and values.shape[1] == 1):
                ax.plot(steps, values.ravel(), **kwargs)
            else:
                for j in range(values.shape[1]):
                    ax.plot(steps, values[:, j], alpha=0.4, linewidth=0.8, **kwargs)
            ax.set_ylabel(name)
        axes[-1].set_xlabel("Step")
        fig.suptitle(
            f"{self.name}: Parameters" if self.name else "Parameter Evolution",
        )
        fig.tight_layout()
        plt.close(fig)
        return fig

    # --- final state bar charts ---------------------------------------

    def _get_final_params(self):
        if self.state is None:
            return {}
        return self._flatten_params(self.state)

    def _plot_state(self, figsize=None, **kwargs):
        params = self._get_final_params()
        if not params:
            raise ValueError("No fitted parameters available")
        scalar = {k: float(v) for k, v in params.items() if v.ndim == 0}
        arrays = {k: v for k, v in params.items() if v.ndim > 0}
        n_panels = (1 if scalar else 0) + len(arrays)
        if n_panels == 0:
            raise ValueError("No parameters to plot")
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=figsize or (4 * n_panels, 4),
            squeeze=False,
        )
        axes = axes[0]
        idx = 0
        if scalar:
            axes[idx].bar(list(scalar.keys()), list(scalar.values()), **kwargs)
            axes[idx].set_title("Scalar parameters")
            axes[idx].tick_params(axis="x", rotation=45)
            idx += 1
        for name, val in arrays.items():
            axes[idx].bar(np.arange(len(val)), val, **kwargs)
            axes[idx].set_xlabel("Node")
            axes[idx].set_title(name)
            idx += 1
        fig.suptitle(
            f"{self.name}: Fitted State" if self.name else "Fitted State",
        )
        fig.tight_layout()
        plt.close(fig)
        return fig

    # --- summary (loss + params) --------------------------------------

    def _plot_summary(self, figsize=None, **kwargs):
        loss = self._get_loss_values()
        trajectories = self._get_param_trajectories()
        n_panels = (1 if loss is not None else 0) + len(trajectories)
        if n_panels == 0:
            raise ValueError("No optimization data to plot")
        fig, axes = plt.subplots(
            n_panels,
            1,
            figsize=figsize or (8, 2.5 * n_panels),
            sharex=True,
            squeeze=False,
        )
        axes = axes[:, 0]
        idx = 0
        if loss is not None:
            steps = np.arange(len(loss))
            axes[idx].plot(steps, loss)
            axes[idx].set_ylabel("Loss")
            idx += 1
        for name, values in trajectories.items():
            steps = np.arange(values.shape[0])
            if values.ndim == 1 or (values.ndim == 2 and values.shape[1] == 1):
                axes[idx].plot(steps, values.ravel())
            else:
                for j in range(values.shape[1]):
                    axes[idx].plot(
                        steps,
                        values[:, j],
                        alpha=0.4,
                        linewidth=0.8,
                    )
            axes[idx].set_ylabel(name)
            idx += 1
        axes[-1].set_xlabel("Step")
        title = self.name or "Optimization"
        if self.final_loss is not None:
            title += f"  (final loss: {self.final_loss:.4f})"
        fig.suptitle(title)
        fig.tight_layout()
        plt.close(fig)
        return fig


class InferenceResult:
    """Result of Bayesian inference (posterior over parameters).

    Attributes:
    ----------
    name : str
        Inference name (the ``inferences:`` key).
    posterior : dict
        Posterior samples keyed by parameter dotted-name (the ``priors`` keys), each an array of length ``num_samples`` (× ``num_chains``).
    diagnostics : dict
        Sampler diagnostics (per-parameter ``mean``/``std``/``r_hat``/``n_eff`` etc., as returned by ``numpyro.diagnostics.summary``).
    weights : array or None
        Normalised weight of each draw, None where the draws count equally.
    distance : array or None
        Distance to the data of each draw of a likelihood-free sampler.
    history : dict
        What a sampler that works in generations recorded per generation, keyed by quantity.
    """

    def __init__(self, name=None, posterior=None, diagnostics=None, weights=None, distance=None, history=None, **kwargs):
        self.name = name
        self.posterior = posterior or {}
        self.diagnostics = diagnostics or {}
        self.weights = weights
        self.distance = distance
        self.history = history or {}
        self._extras = kwargs

    def mean(self):
        """Posterior mean per parameter, weighted where the draws carry weights."""
        return {k: float(np.average(np.asarray(v), weights=self.weights)) for k, v in self.posterior.items()}

    def std(self):
        """Posterior standard deviation per parameter, weighted where the draws carry weights."""
        mean = self.mean()
        return {
            k: float(np.average((np.asarray(v) - mean[k]) ** 2, weights=self.weights) ** 0.5)
            for k, v in self.posterior.items()
        }

    def __repr__(self):
        return f"InferenceResult(name={self.name!r}, params={list(self.posterior)})"


class ExplorationResult(Bunch):
    """Result of parameter exploration (grid search).

    A thin wrapper around tvboptim exploration outputs that provides:
    - Access to labelled results (flat or grid-shaped)
    - Axis information for parameter values
    - Utility methods for finding optimal points and slicing
    - Time series plotting for parameter sweeps (when observable returns time series)

    Designed to work with tvboptim's Space and ParallelResult directly, while also supporting other exploration backends.

    Supports two result types:
    - **Scalar results**: Each grid point produces a scalar (e.g., loss function).
      Stored flat, reshaped via ``as_grid()``, with ``optimal`` point tracking.
    - **Time series results**: Each grid point produces a time series (e.g., model output). Stored as ``(n_grid, n_time, ...)``, with ``plot()`` support.

    Attributes:
    ----------
    name : str
        Exploration name
    grid : Space
        Parameter grid specification (tvboptim Space object)
    results : xr.DataArray
        Observable values at each grid point (flat for scalars, multi-dim for time series), carrying named dims: the leading run axis (the swept parameter,
        ``trial``, or ``point``) followed by the intrinsic dims (time, variable, node, mode). The payload stays JAX-native — only the labels are materialised — and the shape is unchanged from what the backend emitted, so it is addressed by key rather than by position. ``as_grid()`` reshapes the flat run axis into one dim per exploration axis.
    axes : list
        List of axis info (Bunch with name, lo, hi, n, values)
    observable : str
        Name of observable computed
    optimal : Bunch
        Best point found (parameters, value, index) — only for scalar results
    shape : tuple
        Grid shape derived from axes
    is_timeseries : bool
        True if results contain time series per grid point
    dt : float
        Time step for time series results (optional)
    transient_time : float
        Length of the settle at the head of each cell's recorded trajectory. A sweep records the window it integrated, so ``results`` spans the settle too — the analogue of ``SimulationResult.full`` — and this puts its time axis on the measurement clock, where the settle carries non-positive timestamps. ``results.sel(time=slice(dt, None))`` is the measured window that ``SimulationResult.data`` reports.
    output_names : list[str]
        Names of output variables (e.g., ['v_pyr']) for time series results
    """

    def __init__(
        self,
        name: str = None,
        grid=None,
        results=None,
        axes=None,
        observable: str = None,
        dt: float = None,
        transient_time: float = 0.0,
        output_names: list = None,
        observations=None,
        cell_coords=None,
        is_shard=None,
        axis_points=None,
        cell_count=None,
        observation_dims=None,
        **kwargs,
    ):
        """A sweep's results, labelled against the axes that produced them.

        ``cell_coords`` (``{axis: (n_cell,) array}``) is each cell's actual parameter values, set for EVERY keyed sweep — a whole grid as much as one array task's slice. It drives placement by value in ``as_grid``: into the rectangular grid for a full product, onto a flat ``point`` dim for a subset. It is NOT a shard marker, and reading it as one cost every local sweep its provenance sidecar.

        ``is_shard`` is that marker, declared by the producer — the generated script holds ``kwargs['shard']`` and ``kwargs['limit']`` and the sweep they slice. ``None`` means undeclared, and ``_is_partial_shard`` falls back to counting cells. Nothing downstream can re-derive it reliably: a branch shard's axis ``n`` is taken from the already-sliced index, so the slice looks complete.

        ``cell_count`` (``(run, total)``) is how many cells this result holds and how many the whole sweep has, counted by the producer on the sweep it built, so a run that took a shard or a ``--limit`` sample can say what it took; ``None`` where the producer does not count.

        ``axis_points`` (``{axis: (n_point, ...) array}``) is the materialised points of each ARRAY-valued axis — only the producer holds them, and the point-index coordinate such an axis sweeps on is meaningless without them. Kept as keyed ``DataArray`` sidecars (see :func:`_axis_points_dataarray`); scalar axes carry nothing extra and are dropped here, so the producer may hand over its whole axis table.

        ``observation_dims`` (``{observation: axis names}``) names the axes one cell's value of each observation has, for a producer that hands over plain arrays.
        """
        super().__init__(**kwargs)
        self.name = name
        self.grid = grid
        self.axes = axes or []
        self.observable = observable
        self.dt = dt
        self.transient_time = float(transient_time or 0.0)
        self.output_names = output_names or []
        self.is_shard = is_shard
        self.cell_count = tuple(int(c) for c in cell_count) if cell_count is not None else None
        self.cell_coords = cell_coords
        self.axis_points = {
            str(k): _axis_points_dataarray(str(k), v)
            for k, v in (axis_points or {}).items()
            if v is not None and np.asarray(v).ndim > 1
        }
        # Per-grid-point observations as {name: xr.DataArray} with grid axes prepended to each observation's intrinsic dims (time/variable/node/mode). Grid codegen already hands over labelled DataArrays; the warm-start / adiabatic path hands over plain arrays, so label those here (against the swept axes) — the class honours its own contract regardless of producer, and every consumer (plotting, save, reassembly) sees DataArrays.
        self.observations = {
            k: (
                _stacked_to_dataarray(v, self.axes, name=k, cell_coords=self.cell_coords, dims=(observation_dims or {}).get(k))
                if v is not None and not hasattr(v, "dims")
                else v
            )
            for k, v in (observations or {}).items()
        }

        # Collapse any axis marked ``ExplorationAxis.reduce`` by its statistic. An ensemble axis (e.g. an ``execution.random_seed`` trial ensemble) is reduced in place across every observation carrying its named grid dim, so the reduced observation (mean/sem/…) becomes first-class and the collapsed dim — and its axis metadata — drop out. Keyed by dim name (never positional); observations without the dim are untouched. No reduce axes ⇒ a no-op (behaviour unchanged).
        self._apply_axis_reductions()

        # Compute expected grid shape from axes
        self._grid_shape = tuple(
            ax.get("n", getattr(ax, "n", None)) for ax in self.axes if (isinstance(ax, dict) and "n" in ax) or hasattr(ax, "n")
        )

        # Detect whether results are time series or scalar per grid point
        if results is not None:
            # A producer may hand over an already-labelled payload; take the raw array so the shape detection below sees the same thing either way.
            results_arr = jnp.asarray(self._payload(results))
            # Grid occupies the leading dim(s); anything after is intrinsic (time/node), so an extra dim ⇒ time series. Grid layout is either a flat cell dim (prod of axes, the runner's) or one dim per axis — resolve from the shape (comparing ndim to len(grid_shape) unconditionally mis-flattened >2-axis timeseries sweeps).
            n_grid = int(np.prod(self._grid_shape)) if self._grid_shape else None
            n_axes = len(self._grid_shape) if self._grid_shape else 0
            shp = tuple(results_arr.shape)
            if n_grid is not None and shp and shp[0] == n_grid:
                n_grid_dims = 1  # flat cell product (runner layout)
            elif n_axes and shp[:n_axes] == tuple(self._grid_shape):
                n_grid_dims = n_axes  # one dim per axis
            else:
                n_grid_dims = n_axes or 1  # fallback (prior behaviour)
            if results_arr.ndim > n_grid_dims:
                self.results = results_arr  # time series: preserve structure
                self.is_timeseries = True
            else:
                self.results = results_arr.flatten()  # scalar per grid point
                self.is_timeseries = False

            # Trials-only explorations (no sweep axes) can be emitted as (1, n_trials, n_time, ...). Collapse the synthetic grid axis so plotting interprets axis 1 as time instead of trials.
            n_trials = int(getattr(self, "n_trials", 1) or 1)
            if (
                self.is_timeseries
                and not self.axes
                and n_trials > 1
                and self.results.ndim >= 3
                and self.results.shape[0] == 1
                and self.results.shape[1] == n_trials
            ):
                self.results = self.results[0]
        else:
            self.results = None
            self.is_timeseries = False

        # Label the payload so every result carries named dims, whatever the producer handed over. Consumers then select by key instead of by position, which is what keeps a layout change from silently reading the wrong channel.
        self.results = self._label_payload(self.results)

        # Shape is the expected grid shape from axes
        self.shape = self._grid_shape
        self._find_optimal()

    @staticmethod
    def _payload(data):
        """The raw array behind a labelled payload (JAX-native, no copy)."""
        return data.data if hasattr(data, "dims") else data

    def _has_trial_axis(self, tail_first) -> bool:
        """Whether the dim after the run axis is a per-point ``trial`` ensemble.

        True only for a swept exploration carried *with* trials, where the payload keeps a trial axis between the grid axis and time. A trials-only ensemble already spends its leading axis on ``trial`` and is excluded by the caller.
        """
        n_trials = int(getattr(self, "n_trials", 0) or 0)
        return n_trials > 1 and tail_first == n_trials

    def _intrinsic_dims(self, tail_shape, *, trial_first: bool = False):
        """Names + coords for the intrinsic dims that follow the leading run axis.

        ``tail_shape`` is the payload shape after the run axis (the swept parameter, ``point``, or ``trial``). Returns ``(dims, coords)`` following the TVB convention ``time[, variable][, node][, mode]``, optionally prefixed with a per-point ``trial`` axis. Single home for the labelling rule so :meth:`_label_payload` and :meth:`as_grid` never disagree.
        """
        dims: list = []
        coords: dict = {}
        tail = list(tail_shape)
        if trial_first and tail:
            dims.append("trial")
            coords["trial"] = np.arange(tail[0])
            tail = tail[1:]
        if not tail:
            return dims, coords
        dims.append("time")
        if self.dt:
            # The measurement clock, the one every other result reports on: samples are post-step, so the first sits one dt in, and a declared settle puts the origin at its end.
            coords["time"] = (np.arange(tail[0]) + 1) * self.dt - float(getattr(self, "transient_time", 0.0) or 0.0)
        # tvboptim drops the `variable` dim for a single model output, so only label the leading spatial dim `variable` when it matches the output count; the rest map to (node, mode). Unknown output count → assume `variable` is present.
        spatial = tail[1:]
        n_out = len(self.output_names) if self.output_names else None
        if spatial and (n_out is None or spatial[0] == n_out):
            dims.append("variable")
            if self.output_names and len(self.output_names) == spatial[0]:
                coords["variable"] = list(self.output_names)
            spatial = spatial[1:]
        dims += ["node", "mode"][: len(spatial)]
        return dims, coords

    def _label_payload(self, data):
        """Name the dims of the results payload **without reshaping it**.

        The leading dim is the flat run axis: the swept parameter when exactly one axis is explored, ``trial`` for a trials-only ensemble, otherwise ``point`` (the flattened grid product, which :meth:`as_grid` reshapes into one dim per axis). Intrinsic dims follow the TVB convention (time, variable, node, mode) and pick up coordinates from ``dt`` and ``output_names``.

        Shapes are left untouched, so positional consumers keep working while keyed access becomes possible.
        """
        if data is None or hasattr(data, "dims"):
            return data
        ndim = getattr(data, "ndim", 0)
        if ndim == 0:
            return xr.DataArray(data, name=self.observable or None)

        names = [self._axis_name(ax) for ax in self.axes]
        n_trials = int(getattr(self, "n_trials", 0) or 0)
        coords = {}

        if len(names) == 1 and names[0] and data.shape[0] == (int(self._grid_shape[0]) if self._grid_shape else -1):
            lead = names[0]
            vals = self._axis_values(self.axes[0])
            if vals is not None and len(vals) == data.shape[0]:
                coords[lead] = np.asarray(vals)
        elif not self.axes and n_trials and data.shape[0] == n_trials:
            lead = "trial"
            coords[lead] = np.arange(data.shape[0])
        else:
            lead = "point"
        dims = [lead]

        if self.is_timeseries and ndim > 1:
            tail = data.shape[1:]
            # A trials-only ensemble already spent its leading axis on `trial`; only a swept run carries a separate trial axis in the tail.
            trial_first = lead != "trial" and self._has_trial_axis(tail[0])
            intrinsic, intrinsic_coords = self._intrinsic_dims(tail, trial_first=trial_first)
            dims += intrinsic
            coords.update(intrinsic_coords)

        # Any dim the layout does not account for still gets a name, so the result is labelled even when the producer emits an unexpected rank.
        while len(dims) < ndim:
            dims.append(f"dim_{len(dims)}")
        try:
            return xr.DataArray(data, dims=dims[:ndim], coords=coords, name=self.observable or None)
        except Exception:
            return xr.DataArray(data, name=self.observable or None)

    @staticmethod
    def _axis_name(ax):
        return ax.get("name") if isinstance(ax, dict) else getattr(ax, "name", None)

    @staticmethod
    def _axis_values(ax):
        """Swept coordinate values for one axis (``Bunch`` or plain dict)."""
        return ax.get("explored_values") if isinstance(ax, dict) else getattr(ax, "explored_values", None)

    @staticmethod
    def _axis_reduce(ax):
        """Reduction statistic for one axis (``ExplorationAxis.reduce.statistic``), or ``None``."""
        return ax.get("reduce") if isinstance(ax, dict) else getattr(ax, "reduce", None)

    @staticmethod
    def _reduce_dataarray(da, dim, stat):
        """Collapse ``da`` along the named ``dim`` by ``stat`` (keyed by dim name).

        Supports ``mean``, ``sum``, ``std``, ``median`` and ``sem`` (the standard error of the mean, ``std`` along the dim divided by ``sqrt(n)``).
        """
        stat = str(stat).lower()
        if stat == "mean":
            return da.mean(dim=dim)
        if stat == "sum":
            return da.sum(dim=dim)
        if stat == "std":
            return da.std(dim=dim)
        if stat == "median":
            return da.median(dim=dim)
        if stat == "sem":
            return da.std(dim=dim) / np.sqrt(da.sizes[dim])
        raise ValueError(f"unknown ExplorationAxis.reduce statistic {stat!r}; expected one of: mean, sum, std, sem, median")

    def _apply_axis_reductions(self):
        """Collapse every axis marked ``reduce`` across the observations it labels.

        For each axis whose ``reduce`` statistic is set, the matching named grid dimension is reduced across every observation ``DataArray`` that carries it (keyed by dim name), the reduced observations keep their names, and the axis is dropped from ``self.axes`` so the shape metadata stays consistent.
        Observations without the dim are left untouched. A no-op when no axis sets ``reduce`` (result is byte-identical to a run without the feature).
        """
        if not any(self._axis_reduce(ax) for ax in self.axes):
            return
        for ax in self.axes:
            stat = self._axis_reduce(ax)
            if not stat:
                continue
            dim = self._axis_name(ax)
            if not dim:
                continue
            for k, da in list(self.observations.items()):
                if da is None or not hasattr(da, "dims") or dim not in da.dims:
                    continue  # skip observations that don't carry this dim
                self.observations[k] = self._reduce_dataarray(da, dim, stat)
        # Drop the collapsed axes from the axis metadata so downstream shape computation (``_grid_shape``) and labelling exclude them.
        self.axes = [ax for ax in self.axes if not self._axis_reduce(ax)]

    def best_cells(self, criterion: str, mode: str = "min", count: int | None = None, fraction: float | None = None) -> dict:
        """The swept values of the best cells by *criterion*, best first, as ``{axis name: (k,) array}``, an axis whose points are arrays giving its ``(k, ...)`` points and not their indices.

        *criterion* names the exploration's observable or one of its recorded observations, one number per cell; under *mode* ``min`` the smallest value ranks first and under ``max`` the largest, ties in cell order. *count* cells are taken, or with *fraction* the floor of that share of all cells, at least one. A cell whose value is not a number is never chosen. The values are read off the labelled grid, so each belongs to the cell it was computed in whatever the axis order.

        Raises:
            ValueError: When neither *count* nor *fraction* is given, or *criterion* is neither the observable nor a recorded observation, is not one number per cell, or fewer cells than asked for have a value.
        """
        import xarray as xr

        if criterion == self.observable:
            grid = self.as_grid()
        elif criterion in self.observations:
            grid = self.observations[criterion]
        else:
            raise ValueError(
                f"exploration {self.name!r}: criterion {criterion!r} is neither its observable {self.observable!r} nor one of its recorded observations {sorted(self.observations)}."
            )
        axes = [self._axis_name(ax) for ax in self.axes]
        if grid is None or not set(grid.dims) <= {*axes, "point"} or not all(axis in grid.coords for axis in axes):
            raise ValueError(
                f"exploration {self.name!r}: criterion {criterion!r} is not one number per cell; its axes are {tuple(getattr(grid, 'dims', ()))}."
            )
        cells = xr.DataArray(np.asarray(grid.data, dtype=float), dims=grid.dims, coords=grid.coords).stack(
            _cell=list(grid.dims)
        )
        values = cells.values
        if count is None and fraction is None:
            raise ValueError(
                f"exploration {self.name!r}: the best cells by {criterion!r} are counted by `count` or `fraction`, and neither is given."
            )
        if count is None:
            count = max(1, int(np.floor(float(fraction) * values.size)))
        order = np.argsort(values if str(mode) == "min" else -values, kind="stable")
        order = order[np.isfinite(values[order])]
        if len(order) < count:
            raise ValueError(
                f"exploration {self.name!r}: {count} best cells by {criterion!r} were asked for, and only {len(order)} cells have a value."
            )
        chosen = cells.isel(_cell=order[:count])
        best = {axis: np.asarray(chosen[axis].values) for axis in axes}
        arrays = {axis: points.values for axis, points in self.axis_points.items() if points.ndim > 1}
        return {axis: arrays[axis][value] if axis in arrays else value for axis, value in best.items()}

    def as_grid(self):
        """Reshape the flat results into a grid **labeled by parameter name**.

        Returns an ``xr.DataArray`` with one dimension per exploration axis — named by the swept parameter, coordinates set to the swept values — so grid results are addressed by name (``g.sel(**{"ReducedWongWang.w": 0.5})``) and are **independent of axis order**. The data stays a JAX array (the DataArray is a registered JAX pytree); only the coordinate labels are materialised. A time-series observable keeps its intrinsic dims (time, variable, node, mode) after the grid dims. ``None`` when empty; otherwise always labelled — a payload that cannot be reshaped into the grid is returned with the dim names it already carries (see :meth:`_label_payload`) rather than as a bare array, so no consumer is handed positional data. A set ``cell_coords`` selects the keyed path below, which every sweep takes because every sweep sets it;
        :func:`_stacked_to_dataarray` then decides the shape from whether the cells fill the Cartesian product. A full product is placed into the rectangular grid BY VALUE, so ``sel`` by parameter works as usual. A subset — an HPC array task's slice, or a branch restart — gets a single ``point`` dim carrying each axis's value, so it reassembles across shards by parameter value.

        Do not read a set ``cell_coords`` as "this is a shard". ``_is_partial_shard`` answers that separate question, for provenance rather than labelling, and prefers the producer's declared ``is_shard``.
        """
        if self.results is None:
            return None
        if getattr(self, "cell_coords", None):
            n_trials = int(getattr(self, "n_trials", 1) or 1)
            intrinsic_ts = None
            dims, coords = None, {}
            if self.is_timeseries:
                tail = self.results.shape[1:]
                trial_first = self._has_trial_axis(tail[0])
                intrinsic, coords = self._intrinsic_dims(tail, trial_first=trial_first)
                if len(intrinsic) == len(tail):
                    dims = [d for d in intrinsic if d != "trial"]
                if self.dt and "time" in intrinsic:
                    intrinsic_ts = np.arange(tail[intrinsic.index("time")]) * self.dt
            grid = _stacked_to_dataarray(
                self._payload(self.results),
                self.axes,
                intrinsic_ts=intrinsic_ts,
                n_trials=n_trials,
                name=self.observable or None,
                cell_coords=self.cell_coords,
                dims=dims,
            )
            return grid.assign_coords(variable=coords["variable"]) if dims and "variable" in coords else grid
        labelled = self.results  # already carries named dims
        data = self._payload(labelled)  # keep JAX-native; never np.asarray the payload
        names = [self._axis_name(ax) for ax in self.axes]
        grid_shape = tuple(self._grid_shape or ())
        n_grid = 1
        for _s in grid_shape:
            n_grid *= int(_s)
        if not all(names) or not grid_shape:
            # No named grid to lay out (trials-only, or a nameless axis): the payload is already labelled with its own dims, so hand that back.
            return labelled
        try:
            intrinsic_coords = {}
            if self.is_timeseries:
                if data.shape[0] != n_grid:
                    return labelled
                data = data.reshape(grid_shape + tuple(data.shape[1:]))
                # Intrinsic (post-grid) dims follow the same rule as the flat payload — resolved once in `_intrinsic_dims` so the two agree.
                tail = data.shape[len(names) :]
                trial_first = bool(tail) and self._has_trial_axis(tail[0])
                intrinsic, intrinsic_coords = self._intrinsic_dims(tail, trial_first=trial_first)
                dims = names + intrinsic
            else:
                if data.size != n_grid:
                    return labelled
                data = data.reshape(grid_shape)
                dims = list(names)
            sizes = dict(zip(dims, data.shape, strict=True))
            coords = {}
            for ax, nm in zip(self.axes, names, strict=True):
                vals = self._axis_values(ax)
                if vals is not None and len(vals) == sizes.get(nm):
                    coords[nm] = np.asarray(vals)  # coordinate labels, like TimeSeries' time
            coords.update(intrinsic_coords)
            return xr.DataArray(data, dims=dims, coords=coords, name=self.observable or None)
        except Exception:
            # Never degrade to a bare array — the labelled payload is still correct, just not reshaped into the grid.
            return labelled

    def _find_optimal(self):
        """Find optimal point in the grid (scalar results only)."""
        self.optimal = Bunch()
        if self.is_timeseries or self.results is None or self.results.size == 0:
            return
        # Find argmin in flat results (assumes lower is better for loss functions)
        flat = self._payload(self.results).flatten()
        flat_idx = int(jnp.argmin(flat))
        self.optimal.flat_index = flat_idx
        self.optimal.value = float(flat[flat_idx])

        # Compute grid index if we have valid grid shape
        if self._grid_shape and len(self._grid_shape) > 0:
            expected_size = int(jnp.prod(jnp.array(self._grid_shape)))
            if flat.size == expected_size:
                self.optimal.index = tuple(int(i) for i in jnp.unravel_index(flat_idx, self._grid_shape))
            else:
                self.optimal.index = (flat_idx,)
        else:
            self.optimal.index = (flat_idx,)

        # Extract parameter values at optimal point
        self.optimal.parameters = Bunch()
        for i, ax in enumerate(self.axes):
            ax_name = self._axis_name(ax)
            ax_values = self._axis_values(ax)
            if ax_name and ax_values is not None and i < len(self.optimal.index):
                idx = self.optimal.index[i]
                if idx < len(ax_values):
                    self.optimal.parameters[ax_name] = float(ax_values[idx])

    def _get_time_axis(self):
        """Reconstruct time vector from dt and n_time."""
        if self.results is None or not self.is_timeseries:
            return None
        n_time = self.results.shape[1]  # (n_grid, n_time, ...)
        if self.dt:
            return np.arange(n_time) * self.dt
        return np.arange(n_time)

    def plot(self, figsize=None, sharex=True, ax=None, overlay=False, **kwargs):
        """Plot exploration results.

        For time series results: subplots for each parameter value by default, or a single overlaid axis when ``overlay=True``.
        For scalar results: line plot (1D) or filled-contour heatmap (2D), drawn into ``ax`` if given.
        """
        if not self.is_timeseries:
            return self._plot_scalar(figsize=figsize, ax=ax, **kwargs)
        return self._plot_timeseries(figsize=figsize, sharex=sharex, ax=ax, overlay=overlay, **kwargs)

    def _plot_timeseries(self, figsize=None, sharex=True, ax=None, overlay=False, **kwargs):
        """Plot time series for each parameter value."""
        if self.results is None:
            return None

        ax_info = self.axes[0] if self.axes else None
        n = int(ax_info.n) if ax_info else self.results.shape[0]
        time = self._get_time_axis()
        output_label = self.observable or ", ".join(self.output_names) or "output"

        ax_values = np.asarray(ax_info["explored_values"]) if ax_info else None

        if overlay:
            if ax is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 4))
            else:
                fig = ax.figure

            for i in range(n):
                data = np.asarray(self.results[i]).squeeze()
                label = None
                if ax_values is not None:
                    label = f"{ax_info.name}={float(ax_values[i]):.4g}"
                if data.ndim > 1:
                    for node_idx in range(data.shape[-1]):
                        ax.plot(time, data[:, node_idx], alpha=0.7, label=label if node_idx == 0 else None, **kwargs)
                else:
                    ax.plot(time, data, label=label, **kwargs)

            ax.set_xlabel("Time" + (f" (dt={self.dt})" if self.dt else " (steps)"))
            ax.set_ylabel(output_label)
            ax.set_title(self.name or output_label)
            if ax_values is not None:
                ax.legend(frameon=False)
            fig.tight_layout()
            plt.close(fig)
            return fig

        fig, axes = plt.subplots(
            n,
            1,
            figsize=figsize or (12, 2 * n),
            sharex=sharex,
        )
        if n == 1:
            axes = [axes]

        for i, ax in enumerate(axes):
            data = np.asarray(self.results[i])  # (n_time, ...) or (n_time,)
            # Squeeze trailing singleton dimensions (e.g., single node)
            data = data.squeeze()
            if data.ndim > 1:
                # Multi-node: plot each node
                for node_idx in range(data.shape[-1]):
                    ax.plot(time, data[:, node_idx], alpha=0.7, **kwargs)
            else:
                ax.plot(time, data, **kwargs)

            if ax_values is not None:
                val = float(ax_values[i])
                ax.set_ylabel(f"{ax_info.name}={val:.4g}")

        axes[-1].set_xlabel("Time" + (f" (dt={self.dt})" if self.dt else " (steps)"))
        fig.suptitle(f"{self.name}: {output_label}" if self.name else output_label)
        plt.tight_layout()
        plt.close()
        return fig

    def _plot_scalar(self, figsize=None, ax=None, cmap="viridis", levels=20, colorbar=True, **kwargs):
        """Plot scalar results as line plot (1D) or filled-contour heatmap (2D)."""
        if self.results is None:
            return None
        grid = self.as_grid()
        if grid is None:
            return None

        def _axis_name(axis_info, default):
            return axis_info.get("name", default) if isinstance(axis_info, dict) else getattr(axis_info, "name", default)

        def _axis_values(axis_info, default_size):
            if isinstance(axis_info, dict):
                explored_values = axis_info.get("explored_values")
                lo = axis_info.get("lo")
                hi = axis_info.get("hi")
                n = axis_info.get("n")
            else:
                explored_values = getattr(axis_info, "explored_values", None)
                lo = getattr(axis_info, "lo", None)
                hi = getattr(axis_info, "hi", None)
                n = getattr(axis_info, "n", None)

            if explored_values is not None:
                values = np.asarray(explored_values)
                if values.size > 0:
                    return values

            if lo is not None and hi is not None:
                n_points = int(n) if n is not None else int(default_size)
                return np.linspace(float(lo), float(hi), n_points)

            return np.arange(default_size)

        if len(self._grid_shape) == 1:
            ax_info = self.axes[0]
            values = _axis_values(ax_info, self._grid_shape[0])
            if ax is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 4))
            else:
                fig = ax.figure
            ax.plot(values, np.asarray(grid), "o-", **kwargs)
            ax.set_xlabel(_axis_name(ax_info, "param"))
            ax.set_ylabel(self.observable or "value")
            ax.set_title(self.name or "Exploration")
            return fig
        elif len(self._grid_shape) == 2:
            ax0, ax1 = self.axes[0], self.axes[1]
            xv = _axis_values(ax0, self._grid_shape[0])
            yv = _axis_values(ax1, self._grid_shape[1])
            if ax is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
            else:
                fig = ax.figure
            cs = ax.contourf(xv, yv, np.asarray(grid).T, levels=levels, cmap=cmap, **kwargs)
            ax.set_xlabel(_axis_name(ax0, "axis 0"))
            ax.set_ylabel(_axis_name(ax1, "axis 1"))
            if self.name:
                ax.set_title(self.name)
            if colorbar:
                fig.colorbar(cs, ax=ax, label=self.observable or "value", shrink=0.7)
            return fig
        return None

    def slice(self, **fixed_params):
        """Get a slice of results with some parameters fixed.

        Example: result.slice(G=0.5) returns 1D slice at G=0.5
        """
        grid_results = self.as_grid()
        if grid_results is None:
            return None

        # Find indices for fixed parameters
        indices = [slice(None)] * len(self.axes)
        for param_name, param_value in fixed_params.items():
            for i, ax in enumerate(self.axes):
                ax_name = self._axis_name(ax)
                ax_values = self._axis_values(ax)
                if ax_name == param_name and ax_values is not None:
                    # Find closest index
                    idx = int(jnp.argmin(jnp.abs(jnp.array(ax_values) - param_value)))
                    indices[i] = idx
        return grid_results[tuple(indices)]

    def __repr__(self):
        shape_str = "x".join(str(s) for s in self.shape) if self.shape else "empty"
        if self.is_timeseries:
            ts_shape = tuple(self.results.shape) if self.results is not None else ()
            return f"ExplorationResult(name='{self.name}', grid={shape_str}, timeseries={ts_shape})"
        opt_str = f", optimal={self.optimal.value:.4f}" if hasattr(self.optimal, "value") else ""
        return f"ExplorationResult(name='{self.name}', shape={shape_str}{opt_str})"


class ObservationResult(Bunch):
    """Result from an observation pipeline with named outputs.

    Exposes pipeline outputs as attributes (e.g., result.psd, result.frequencies) while maintaining NativeSolution-like interface (.data, .time, .dt).
    """

    @property
    def data(self):
        """Primary data output (alias for ys)."""
        return getattr(self, "ys", None)

    @property
    def time(self):
        """Time array (alias for ts)."""
        return getattr(self, "ts", None)

    def _pytree_leaves(self) -> dict:
        return {k: v for k, v in self.items() if k != "variable_names"}

    def _pytree_static(self) -> str:
        """The names of the variables a ``[time, variable, node]`` output keeps, static as a tvboptim solution's are, so a result carrying them passes through ``jax.jit``."""
        if "variable_names" not in self:
            return ""
        names = self["variable_names"]
        return json.dumps(None if names is None else list(names))

    @classmethod
    def _pytree_build(cls, static, leaves):
        result = cls(leaves)
        if static:
            names = json.loads(static)
            result["variable_names"] = None if names is None else tuple(names)
        return result


def _algo_tuned_params(source) -> dict:
    """Map each algorithm name to the set of parameters it FITS.

    A parameter counts as fit by an algorithm when an ``update_rule`` targets it — the algorithm's own rules or, recursively, those of an algorithm it ``includes``. Lets ``estimate__<param>`` be sourced from the algorithm that actually tunes a parameter rather than one that merely carries it at its initial value (e.g. a FIC pre-pass that holds ``wLRE``/``wFFI`` fixed must not shadow the EIB pass that fits them). Empty dict when *source* exposes no introspectable algorithms; each present algorithm maps to a (possibly empty) set.
    """
    algos = getattr(source, "algorithms", None)
    if not algos:
        return {}
    by_name = dict(keyed_items(algos, "algorithms"))

    def _targets(algo):
        out = set()
        for rule in as_list(getattr(algo, "update_rules", None)):
            tp = getattr(rule, "target_parameter", None)
            nm = getattr(tp, "name", None) or (str(tp) if tp is not None else None)
            if nm:
                out.add(str(nm))
        return out

    def _tuned(name, seen):
        algo = by_name.get(name)
        if algo is None or name in seen:
            return set()
        seen.add(name)
        out = _targets(algo)
        for inc in as_list(getattr(algo, "includes", None)):
            inc_name = getattr(inc, "algorithm", None)
            inc_name = getattr(inc_name, "name", None) or inc_name
            if inc_name:
                out |= _tuned(str(inc_name), seen)
        return out

    return {name: _tuned(name, set()) for name in by_name}


def _last_window_attrs(name, algo) -> dict:
    """What a ``last_window__`` variable of algorithm *name* states about itself in the container.

    ``iteration`` is ``"last"``: the window is the one the last iteration of the last stage read. A selection restores the tuned parameters and the settled state of its best iterate and leaves the window buffer where the loop ended, so under one the ``estimate__`` values and the evaluation beside the window are the restored iteration's, which need not be the window's. ``selected_iteration`` then names that iteration as the algorithm's own ``selected_iteration`` variable counts it (its last entry under ``scope: stage``; -1 where no iteration was eligible and the last one was kept), and ``description`` says the same in words.
    """
    attrs = {"iteration": "last"}
    selected = getattr(algo, "_extras", {}).get("selected_iteration")
    if selected is not None:
        attrs["selected_iteration"] = int(np.asarray(selected).reshape(-1)[-1])
        attrs["description"] = (
            f"The window the last iteration read, with tuning still running. The tuned values (estimate__*) and the evaluation after tuning (the algorithm__{name}__<observation> variables) are those of the iteration the selection restored: selected_iteration, counted as algorithm__{name}__selected_iteration counts it, and -1 where no iteration was eligible and the last one was kept."
        )
    return attrs


class ExperimentResult:
    """Result from a complete experiment run.

    Mirrors the SimulationExperiment schema structure: integration, algorithms, optimizations, explorations, continuations. Accepts both new-style explicit fields and old-style ``results=Bunch`` constructor for backward compatibility.

    Attributes:
    ----------
    integration : SimulationResult or None
        Primary simulation output with its observations and transient.
    algorithms : dict
        Algorithm results keyed by name.
    optimizations : dict
        Optimization results keyed by name.
    explorations : dict
        Exploration results keyed by name.
    continuations : dict
        Bifurcation/continuation results keyed by name.
    data_sources : dict
        External/empirical data (not from simulations).
    name : str or None
        Experiment name.
    source : SimulationExperiment or None
        Back-reference to input specification.
    """

    _output_sections = frozenset(RESULT_SECTIONS.values())

    def __init__(
        self,
        integration=None,
        explorations=None,
        algorithms=None,
        optimizations=None,
        continuations=None,
        inferences=None,
        data_sources=None,
        name=None,
        source=None,
        **kwargs,
    ):
        self._extras = {}
        sections = {
            "integration": integration,
            "explorations": explorations,
            "algorithms": algorithms,
            "optimizations": optimizations,
            "continuations": continuations,
            "inferences": inferences,
        }
        # A results bunch leaves every key that is not a section (state, model_fn, timings, …) in extras.
        reserved = {*RESULT_SECTIONS.values(), "data_sources"}

        # ── Backward compat: ExperimentResult(results_bunch, experiment_name=...) ──
        experiment_name = kwargs.pop("experiment_name", None)
        if integration is not None and not isinstance(integration, SimulationResult) and hasattr(integration, "keys"):
            results, sections["integration"] = integration, None
            sections = {k: results.get(k, given) for k, given in sections.items()}
            self._extras.update({k: v for k, v in results.items() if k not in reserved})

        # Also handle keyword: ExperimentResult(results=bunch, ...), where an explicitly passed section wins.
        results_kw = kwargs.pop("results", None)
        if results_kw is not None and sections["integration"] is None and hasattr(results_kw, "keys"):
            sections = {k: given or results_kw.get(k) for k, given in sections.items()}
            self._extras.update({k: v for k, v in results_kw.items() if k not in reserved})

        integration = sections.pop("integration")
        self.integration = integration
        for section, value in sections.items():
            setattr(self, section, value or {})
        self.data_sources = data_sources or {}
        self.name = name or experiment_name
        self.source = source
        self._extras.update(kwargs)

        # Link integration back to this ExperimentResult
        if integration is not None:
            integration._source = self

        # Inject variable units from source dynamics into integration result
        if source is not None and integration is not None and not integration._units:
            dynamics = getattr(source, "dynamics", None)
            if dynamics is not None:
                units = {}
                for n, sv in getattr(dynamics, "state_variables", {}).items():
                    u = getattr(sv, "unit", None)
                    if u is not None:
                        units[str(n)] = str(u)
                for n, dv in getattr(dynamics, "derived_variables", {}).items():
                    u = getattr(dv, "unit", None)
                    if u is not None:
                        units[str(n)] = str(u)
                integration._units = units

    # Singular-to-plural aliases for back-compat with docs/notebooks that access result.exploration.X / result.optimization.X / etc.
    _singular_aliases = {singular: plural for singular, plural in RESULT_SECTIONS.items() if singular != plural}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        # Check extras first
        if name in self._extras:
            return self._extras[name]
        # Singular -> plural alias (e.g. result.exploration -> result.explorations)
        plural = self._singular_aliases.get(name)
        if plural is not None:
            val = self.__dict__.get(plural)
            if val is not None:
                return val
        # Delegate to integration for backward compat (result.data, result.time, etc.)
        integration = self.__dict__.get("integration")
        if integration is not None and hasattr(integration, name):
            return getattr(integration, name)
        # Delegate to single continuation (bifurcation results)
        continuations = self.__dict__.get("continuations", {})
        if continuations and len(continuations) == 1:
            cont = next(iter(continuations.values()))
            if hasattr(cont, name):
                return getattr(cont, name)
        raise AttributeError(f"'ExperimentResult' has no attribute '{name}'")

    def __contains__(self, key):
        if key in self._output_sections:
            val = getattr(self, key, None)
            return val is not None and val != {}
        return key in self._extras

    def _recorded_observation_names(self) -> set:
        """Observation names to persist: leaves plus anything flagged ``record``.

        An observation is recorded when it is either explicitly ``record: true`` or *terminal* — not consumed as a ``source`` by another observation or by an optimization loss. ``record: false`` always drops it. This keeps final results (a fitted FC, an effective-frequency map) while omitting intermediates (a raw BOLD feeding an FC, an FC feeding a loss), which are recomputable from the recipe in the sidecar. Falls back to keeping every observation when the experiment carries no observation definitions.
        """
        exp = self.source
        obs_defs = getattr(exp, "observations", None) or {}
        present = set(getattr(self, "observations", None) or {})
        if not obs_defs:
            return present
        consumed: set = set()

        def _mark(ref):
            s = str(getattr(ref, "name", ref))
            if s in obs_defs:  # bare observation name
                consumed.add(s)
            elif s.startswith("observations."):  # observations.<name>[.data]
                base = s.split(".")[1]
                if base in obs_defs:
                    consumed.add(base)

        for o in obs_defs.values():
            for src in getattr(o, "source", None) or []:
                _mark(src)
        for opt in (getattr(exp, "optimizations", None) or {}).values():
            loss = getattr(opt, "loss", None)
            for arg in (getattr(loss, "arguments", None) or {}).values():
                if getattr(arg, "value", None) is not None:
                    _mark(arg.value)

        keep = set()
        for name, o in obs_defs.items():
            rec = getattr(o, "record", None)
            if rec is True:
                keep.add(name)
            elif rec is False:
                continue
            elif name not in consumed:
                keep.add(name)
        return keep & present if present else keep

    def _cohort_subject_states(self):
        """Unstack an on-device cohort into per-subject tuned states, or None.

        The on-device cohort driver (``dataset.batch_mode == on_device``) returns ONE batched tuned state per algorithm — a leading subject axis over the whole cohort — instead of a per-subject :class:`AlgorithmResult`, plus the cohort's ``subject_ids``. Every array leaf carries the subject axis at position 0, so slicing it apart yields one per-subject state, saved exactly like the per-subject fan-out (one result per subject). Returns ``(subject_ids, [{algo_name: per_subject_AlgorithmResult}, ...])``, or ``None`` for an ordinary run so the normal single-result save path runs.
        """
        algos = self.algorithms or {}
        batched = [(n, a) for n, a in algos.items() if getattr(a, "cohort_state", None) is not None]
        if not batched:
            return None
        subject_ids = list(getattr(batched[0][1], "subject_ids", None) or [])
        if not subject_ids:
            raise ValueError(
                "On-device cohort result carries a batched cohort_state but no subject_ids "
                "to split it by. Every leaf is a (n_subjects, ...) batch, so without the "
                "cohort's subject ids it cannot be written as per-subject results."
            )
        per_subject = []
        for i in range(len(subject_ids)):
            algos_i = {}
            for name, algo in batched:
                state_i = jax.tree_util.tree_map(
                    lambda x, _i=i: x[_i] if hasattr(x, "ndim") else x,
                    algo.cohort_state,
                )
                algos_i[name] = AlgorithmResult(name=name, state=state_i)
            per_subject.append(algos_i)
        return subject_ids, per_subject

    def _save_per_subject(self, out_dir, cohort, compress, record_only):
        """Persist an on-device cohort as one ``sub-<id>_..._result`` per subject.

        Mirrors the per-subject fan-out: each subject file carries only that subject's tuned parameters (``estimate__<param>``) — on-device tuning produces per-subject parameters, not a per-subject trajectory, so the shared base run's observations/integration are not duplicated per subject.
        """
        subject_ids, per_subject = cohort
        src = self.source
        if src is None:
            raise ValueError(
                "Cannot save an on-device cohort without a source experiment: the "
                "per-subject result stem (sub-<id>_...) comes from the source's "
                "_active_subject, so every subject would overwrite the same file."
            )
        _saved_active = getattr(src, "_active_subject", None)
        written = []
        try:
            for sid, algos_i in zip(subject_ids, per_subject, strict=True):
                src._active_subject = str(sid)  # drives the sub-<id>_ result stem
                view = copy.copy(self)
                view.algorithms = algos_i
                view.integration = None
                view.observations = Bunch()
                view.explorations = {}
                view.optimizations = {}
                view.continuations = {}
                written += ExperimentResult.save(view, out_dir, compress=compress, record_only=record_only)
        finally:
            src._active_subject = _saved_active
        return written

    def save(self, out_dir, compress: bool = True, record_only: bool = True):
        """Persist the run as one keyed HDF5 result plus a YAML provenance sidecar.

        Writes ``<prefix>_result.h5`` — a single xarray ``Dataset`` where every output is a data-variable and the sweep parameters are shared coordinates (a full run is gridded; a sharded run keeps the flat, self-describing ``point`` dim that reassembles by value) — and ``<prefix>_result.yaml``, the frozen experiment spec. ``<prefix>`` is the experiment's BIDS-style key-value name (``[sub-<id>_][ses-<label>_]exp-<id>_model-<name>``, :meth:`SimulationExperiment.get_result_stem`). The **same** artifact is produced by a local run and by the HPC gather pass, so they are interchangeable. Returns the written paths.

        The sidecar carries the frozen spec plus a connectome companion (``<stem>_network.h5``), so the result reloads without its original data sources. Writing it is not guarded: it is half of what this method promises, and a swallowed failure returned an ``.h5`` with no ``.yaml``, which the caller met much later as an unrelated error.

        An on-device cohort run fans here into one per-subject result (see :meth:`_save_per_subject`), mirroring the per-subject workflow fan-out.
        """
        import os

        _cohort = self._cohort_subject_states()
        if _cohort is not None:
            return self._save_per_subject(out_dir, _cohort, compress, record_only)

        os.makedirs(out_dir, exist_ok=True)

        _san = container_name

        _labels_cache: list = []

        def _node_labels():
            """RESOLVED node labels, shared by every per-node array this method writes.

            Hydrates ``bids:`` placeholders (``region_<i>``) so a consumer reconciles them all the same way. Resolved on FIRST USE and memoized: hydration can hit the filesystem, and a container holding no per-node array must not pay for a lookup it never reads. Emptiness is tested by length, since a label array has no truth value.
            """
            if not _labels_cache:
                _get = getattr(self.source, "_resolve_model_node_labels", None)
                raw = _get() if callable(_get) else None
                if raw is None or len(raw) == 0:
                    raw = getattr(getattr(self.source, "network", None), "node_labels", None)
                _labels_cache.append([str(lbl) for lbl in raw] if raw is not None and len(raw) else None)
            return _labels_cache[0]

        def _with_node_labels(da):
            """*da* with the node labels on whichever of its axes is a node axis (:func:`_node_coords`)."""
            return da.assign_coords(_node_coords([str(d) for d in da.dims], da.shape, _node_labels()))

        def _node_count():
            """How many node labels :func:`_node_labels` resolves, for a size-checked :func:`_node_array_dims`."""
            return len(_node_labels() or ())

        _coords_cache: list = []

        def _observed(obs_name, da):
            """*da*, the array observation *obs_name* returned, with the coordinates the observation declares (:func:`declared_observation_coords`), resolved once."""
            if not _coords_cache:
                _coords_cache.append(declared_observation_coords(self.source))
            from tvbo.data.analysis_io import with_coordinates

            return with_coordinates(f"observation {str(obs_name)!r}", da, _coords_cache[0].get(str(obs_name), {}))

        # ── collect every output as a data-variable ──────────────────────────
        by_output = _ContainerVariables()
        for expl_name, expl in (self.explorations or {}).items():
            # ExplorationResult labels every observation as a DataArray at construction (grid and warm-start alike), so this stays uniform.
            for obs_name, da in (getattr(expl, "observations", None) or {}).items():
                if da is not None and hasattr(da, "dims"):
                    by_output[(_san(expl_name), _san(obs_name))] = _observed(obs_name, da)
            # An array-valued axis's materialised points ride along as ``axis_points__<axis>``, aligned with the grid dim of the same name and labelled on their node axes. Written for every run, shards included — the gather pass recognises the reserved prefix and carries the sidecar past its point-concat — so the reassembled artifact is as self-describing as a local one.
            _shard = _is_partial_shard(expl)
            for ax_label, da in (getattr(expl, "axis_points", None) or {}).items():
                if da is not None and hasattr(da, "dims"):
                    da = _with_node_labels(da)
                    if _shard:
                        # On the flat shard form the axis name is a per-point COORDINATE, and a same-named sidecar dim would silently displace it — the very coordinate reassembly pivots on. The reserved suffix keeps them apart; the gather pass renames it back once the axis is a real dimension.
                        da = da.rename({da.dims[0]: f"{da.dims[0]}__point"})
                    by_output[(_san(expl_name), f"axis_points__{_san(ax_label)}")] = da
            if getattr(expl, "results", None) is not None:
                try:
                    g = expl.as_grid()
                except Exception:
                    g = None
                if g is not None and hasattr(g, "dims"):
                    by_output[(_san(expl_name), "results")] = _with_node_labels(g)
        outputs = [o for _, o in by_output]
        data_vars = _ContainerVariables()
        for (e, o), da in by_output.items():
            data_vars[o if outputs.count(o) == 1 else f"{e}__{o}"] = da

        # Experiments that produce observations/optimizations without an exploration sweep (e.g. a per-subject FC fit) still carry data to persist: the derived observations (simulated + reconciled empirical FC) and the fit outcome (fitted parameters, final loss, loss trajectory). Coerce to float and skip anything non-numeric so the HDF5 write never trips on Python objects.
        def _numeric_da(name, arr, dims=None):
            """*arr* as a float ``DataArray``, or None when it holds nothing numeric.

            ``dims`` are the caller's DECLARED axis names, used when the value carries none of its own: an unnamed axis is only selectable positionally, so a per-node fit result would otherwise arrive keyed on nothing.
            """
            if arr is None:
                return None
            try:
                arr = _jax_array(arr)
                a = np.asarray(getattr(arr, "values", arr), dtype=float)
            except (ValueError, TypeError):
                try:  # jax/0-d scalar wrapped as object
                    a = np.asarray(float(arr), dtype=float)
                except (ValueError, TypeError):
                    return None
            if a.dtype == object or a.size == 0:
                return None
            if a.ndim == 0:
                return xr.DataArray(a)
            # An already-labelled value keeps its own dims and coords: observations are named at construction (`_observation_dataarray`), and re-deriving names here, from shape alone, could only contradict them.
            if getattr(arr, "dims", None) and len(arr.dims) == a.ndim:
                return xr.DataArray(a, dims=[str(d) for d in arr.dims], coords=getattr(arr, "coords", None))
            if dims and len(dims) == a.ndim:
                dims = [str(d) for d in dims]
                # Labels are asked for only when one of the declared axes is a node axis, so an array with none never pays for resolving them.
                nodes = _node_labels() if any(d in NODE_AXES for d in dims) else None
                return xr.DataArray(a, dims=dims, coords=_node_coords(dims, a.shape, nodes))
            # No declared axes: an honest placeholder. A length matching the node count is not evidence of a node axis — a four-sample trace in a four-node network has the same shape — and a guess that lands wrong paints a brain map with the wrong region's value while looking labelled.
            return xr.DataArray(a, dims=placeholder_dims(name, a.ndim))

        # An analysis observation (a Fisher curve, a gradient) is a bare array with no dims, so it goes through _numeric_da rather than being dropped by the labelled-only guard.
        integ_obs = getattr(self.integration, "observations", None) if self.integration is not None else None
        # An observation declared `record: false` is an intermediate the recipe says not to store, on the base run's copy as on the declared one.
        _unrecorded = (
            {
                str(n)
                for n, o in (getattr(self.source, "observations", None) or {}).items()
                if getattr(o, "record", None) is False
            }
            if record_only
            else set()
        )
        if integ_obs and hasattr(integ_obs, "items"):
            for obs_name, obs in integ_obs.items():
                if str(obs_name) in _unrecorded:
                    continue
                da = _unwrap_observation(obs)
                if da is not None and not hasattr(da, "dims"):
                    da = _numeric_da(f"integration__{_san(obs_name)}", da)
                if da is not None and hasattr(da, "dims"):
                    data_vars[f"integration__{_san(obs_name)}"] = da

        def _numeric_leaves(prefix, obj, dims=None):
            """Yield (var_name, DataArray) for the numeric leaves of a nested pytree.

            An underscore-prefixed key is the backend's own scaffolding rather than a result: a solver's parameter pytree carries its step size, its history indices and its stage bookkeeping beside the values it fitted, and writing those into the container states them as outcomes of the run. One of them is a subtree named ``time``, which no group in the result tree can be called, because the container's ``time`` coordinate is inherited by every group.
            """
            leaf = _numeric_da(prefix.rsplit("__", 1)[-1], obj, dims=dims)
            if leaf is not None:
                yield prefix, leaf
                return
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if str(k).startswith("_"):
                        continue
                    yield from _numeric_leaves(f"{prefix}__{_san(k)}", v)
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    yield from _numeric_leaves(f"{prefix}__{i}", v)

        def _numbered(da, dim, numbers):
            """*da* with its counting axis *dim* labelled by *numbers*, the optimizer step or algorithm iteration each of its records was taken at, where the result holds them for exactly its records. Any other array is returned as it is, and its axis is numbered by position when the container is written."""
            if numbers is None or dim not in da.dims or da.sizes[dim] != len(numbers):
                return da
            return da.assign_coords({dim: np.asarray(numbers)})

        def _own_axes(name, array, lead, own=None):
            """The axis names of *array*: *lead*, then *own*, the axes of one of its entries, none where it holds one value per entry of *lead*, which is broadcast over *own*, or a placeholder (:func:`placeholder_dims`) for each axis behind *lead* where *own* is None or, with a warning naming both, where *array*'s rank is neither, so a finished result is still written."""
            if own is not None and np.ndim(array) not in (len(lead), len(lead) + len(own)):
                logger.warning(
                    "%r lies on %s, with %s in front, but its stored value has shape %s; it is stored on placeholder axes.",
                    name,
                    tuple(own),
                    lead,
                    np.shape(array),
                )
                own = None
            if own is None:
                return lead + placeholder_dims(name, np.ndim(array) - len(lead))
            return lead + (tuple(own) if np.ndim(array) > len(lead) else ())

        def _multistart_vars(prefix, starts, parameter_dims):
            """The container variables of a multi-start fit (`tvbo.templates.tvboptim.fitting.starts_result`) and of a refinement from the points of a front (`seeded_fits_result`), every fit on a ``start`` and a ``repetition`` axis.

            Named as a single fit's are, so a reader binds the same keys with two more axes in front: ``loss_trajectory`` (start, repetition, step), ``final_loss`` (start, repetition), ``fitted__<keypath, dotted path joined by __>`` and ``history__<keypath>`` with the parameter's own axes after them, ``start__<keypath>`` (start, ...), with the parameter's own axes or none where one value per start is broadcast over them (`tvbo.templates.tvboptim.fitting.lane_state`), and the position of the fit with the lowest final loss as ``selected_start`` and ``selected_repetition``. That fit's own values are stored again as ``selected__<keypath>`` with the parameter's own axes alone, so another experiment can source them through ``used:``, which selects by name and cannot know the position before the run. A record that holds each fit's observations at its fitted parameters stores them as ``final__<observation>`` (start, repetition, ...). A parameter's own axes are those *parameter_dims* gives its keypath, an observation's those it is declared or followed on.
            """
            lanes = ("start", "repetition")
            named = {
                "loss_trajectory": (starts.loss_trajectory, lanes + ("step",)),
                "final_loss": (starts.final_loss, lanes),
                "selected_start": (starts.selected[0], None),
                "selected_repetition": (starts.selected[1], None),
            }
            fitted = starts.get("fitted", {})
            for group, by_path, lead, separator, own in (
                ("fitted", fitted, lanes, "__", parameter_dims),
                (
                    "selected",
                    {path: np.asarray(values)[tuple(starts.selected)] for path, values in fitted.items()},
                    (),
                    "__",
                    parameter_dims,
                ),
                ("final", starts.get("final", {}), lanes, "__", _known_dims()),
                ("history", starts.get("history", {}), lanes + ("step",), ".", parameter_dims),
                ("start", starts.get("start", {}), ("start",), ".", parameter_dims),
            ):
                for path, values in by_path.items():
                    named[f"{group}__{_san(path).replace('.', separator)}"] = (
                        values,
                        _own_axes(_san(path), values, lead, own.get(path)),
                    )
            out = {}
            for field, (values, dims) in named.items():
                da = _numeric_da(field, values, dims=dims)
                if da is not None:
                    out[f"{prefix}__{field}"] = da
            return out

        keep_obs = self._recorded_observation_names() if record_only else set(getattr(self, "observations", None) or {})
        for obs_name, obs in (getattr(self, "observations", None) or {}).items():
            if obs_name not in keep_obs:
                continue
            key = f"observation__{_san(obs_name)}"
            # Flatten via _numeric_leaves, not _numeric_da: an observation may return a nested pytree (e.g. a per-hemisphere wave metric {lh:{...}, rh:{...}}), which _numeric_da drops whole (np.asarray(dict) raises → None → silently unsaved). For an array value _numeric_leaves yields the single leaf unchanged, so this is a superset — the same flattening already used for optimization fitted params.
            for var, da in _numeric_leaves(key, _unwrap_observation(obs)):
                data_vars[var] = _observed(obs_name, da) if var == key else da
        _dims_cache: list = []

        def _known_dims():
            """The axis names of each observation whose axes are known, resolved once and shared by both fit-outcome writers below."""
            if not _dims_cache:
                _dims_cache.append(_known_observation_dims(self.source))
            return _dims_cache[0]

        def _write_fit_observations(observations, prefix_for, attrs=None, times=None):
            """Persist a fit's observations under ``prefix_for(name)``: what the evaluation achieved (simulated FC + reconciled empirical target) and, for a tuning algorithm, what its loop computed over the window the last iteration read.

            Saving these makes the fit OUTCOME legible from the artifact, not only the tuned parameters. Each keeps the axes it is declared or followed on, so a per-node result lands on a labelled `node` axis like the `estimate__` params beside it rather than an unnamed one. *attrs* is written on every variable of the call, for a group whose name does not say which point of the run it describes.
            """
            for obs_name, obs in (observations or {}).items():
                for var, da in _numeric_leaves(
                    prefix_for(obs_name), _unwrap_observation(obs), dims=_known_dims().get(str(obs_name))
                ):
                    if var == prefix_for(obs_name):
                        da = _observed(obs_name, da)
                        # A labelled array states its own times, and its `.time` counts samples where it has none.
                        stamps = None if isinstance(obs, xr.DataArray) else getattr(obs, "time", (times or {}).get(obs_name))
                        if stamps is not None and "time" not in da.coords and np.shape(stamps) == (da.sizes.get("time"),):
                            da = da.assign_coords(time=np.asarray(stamps))
                    data_vars[var] = da.assign_attrs(attrs) if attrs else da

        for opt_name, opt in (self.optimizations or {}).items():
            opt_prefix = f"optimization__{_san(opt_name)}"
            others = set(data_vars)
            # The loss trajectory and the wall-clock seconds are one value per saved optimization step, on a `step` axis a convergence panel selects on, as the algorithms' `iteration` history is beside them, labelled below with the step each was saved at; `stopped_at` is written only when a wall-time budget stopped the fit.
            for field, field_dims in (
                ("wall_time", ("step",)),
                ("stopped_at", None),
                ("final_loss", None),
                ("loss_trajectory", ("step",)),
            ):
                da = _numeric_da(field, getattr(opt, field, None), dims=field_dims)
                if da is not None:
                    data_vars[f"{opt_prefix}__{field}"] = da
            starts = getattr(opt, "_extras", {}).get("starts")
            fitted = getattr(opt, "fitted_params", None)
            parameter_dims = getattr(opt, "_extras", {}).get("parameter_dims") or {}
            if starts is not None:
                data_vars.update(_multistart_vars(opt_prefix, starts, parameter_dims))
            elif fitted is not None:
                # What the fit fitted, each free parameter on its own axes; the rest of the state it hands back is the start it was given or the solver's scaffolding.
                flat = OptimizationResult._flatten_params(fitted)
                for path in (p for p in parameter_dims if p in flat):
                    da = _numeric_da(_san(path), flat[path], dims=_own_axes(_san(path), flat[path], (), parameter_dims[path]))
                    if da is not None:
                        data_vars[f"{opt_prefix}__fitted__{_san(path).replace('.', '__')}"] = da
            # The path the fit walked, stacked per parameter so the artifact carries the trajectory and not only its endpoint, on the same `step` axis the loss trajectory uses so a panel can draw loss and parameters against each other. It shares `_get_param_trajectories` with the parameter plot — a second walk would name different parameters for one fit, since the state a fit hands back is an object pytree that only that walk descends — and skips the solver's `_`-prefixed bookkeeping, which is scaffolding rather than a fitted result.
            _trajectories = getattr(opt, "_get_param_trajectories", None)
            for traj_name, traj_arr in (_trajectories() if callable(_trajectories) else {}).items():
                if any(seg.startswith("_") for seg in str(traj_name).split(".")):
                    continue
                traj_da = _numeric_da(
                    _san(traj_name),
                    traj_arr,
                    dims=_own_axes(_san(traj_name), traj_arr, ("step",), parameter_dims.get(traj_name)),
                )
                if traj_da is not None:
                    data_vars[f"{opt_prefix}__history__{_san(traj_name)}"] = traj_da
            for obs_name, stacked in (getattr(opt, "trajectory_observations", None) or {}).items():
                followed = _numeric_da(_san(obs_name), stacked, dims=("step",) + tuple(_known_dims().get(str(obs_name)) or ()))
                if followed is not None:
                    data_vars[f"{opt_prefix}__trajectory__{_san(obs_name)}"] = _observed(obs_name, followed)
            for key in set(data_vars) - others:
                data_vars.relabel(key, _numbered(data_vars[key], "step", getattr(opt, "steps", None)))
            # The `__observation__` infix keeps these clear of the sibling `optimization__<name>__final_loss` / `__fitted__*` keys, which share the prefix.
            _sim = getattr(opt, "simulation", None)
            _write_fit_observations(
                getattr(_sim, "observations", None),
                lambda n, _prefix=opt_prefix: f"{_prefix}__observation__{_san(n)}",
            )

        # A posterior joins the container like every other kind, bound as `inference__<name>__posterior__<param>` with its diagnostics per parameter; its parameters share ONE chain of draws, so those axes are bound by name rather than positionally, without which a joint plot of two marginals is an outer product rather than a scatter.
        _draw_dims = {1: ("draw",), 2: ("chain", "draw")}
        of_inference: dict[str, dict] = {name: {} for name in self.inferences or {}}
        for inf_name, inf in (self.inferences or {}).items():
            for param, samples in (getattr(inf, "posterior", None) or {}).items():
                da = _numeric_da(_san(param), samples, dims=_draw_dims.get(np.ndim(samples)))
                if da is not None:
                    of_inference[inf_name][f"posterior__{_san(param)}"] = da
            per_draw = {"weights": getattr(inf, "weights", None), "distance": getattr(inf, "distance", None)}
            for quantity, values in per_draw.items():
                if values is not None:
                    of_inference[inf_name][quantity] = _numeric_da(quantity, values, dims=("draw",))
            for quantity, values in (getattr(inf, "history", None) or {}).items():
                of_inference[inf_name][f"history__{_san(quantity)}"] = _numeric_da(
                    _san(quantity), values, dims=("generation",)
                )
            for param, stats in (getattr(inf, "diagnostics", None) or {}).items():
                if not hasattr(stats, "items"):
                    continue
                for stat, value in stats.items():
                    da = _numeric_da(_san(stat), value)
                    if da is not None:
                        data_vars[f"inference__{_san(inf_name)}__diagnostics__{_san(param)}__{_san(stat)}"] = da
        # Inferences whose axes differ in length keep an axis of their own each, still shared by all variables of one inference, so a draw stays beside its weight.
        lengths = {(dim, size) for arrays in of_inference.values() for da in arrays.values() for dim, size in da.sizes.items()}
        contested = [dim for dim in ("chain", "draw", "generation") if sum(name == dim for name, _ in lengths) > 1]
        for inf_name, arrays in of_inference.items():
            prefix = f"inference__{_san(inf_name)}__"
            for quantity, da in arrays.items():
                data_vars[prefix + quantity] = da.rename({dim: prefix + dim for dim in contested if dim in da.dims})

        def _tracked_dims(shape, declared):
            """Axis names for one per-iteration record: the iteration it was taken at, then the axes of the value itself.

            The value's own axes come from the observation's declaration where it has one, and otherwise from the node axes a per-node vector or per-edge matrix implies — the same convention the ``estimate__`` parameters beside them use. None where neither answers, so the container falls back to positional names rather than naming an axis it cannot know.
            """
            rest = list(declared or ())
            if len(rest) == len(shape) - 1:
                return ("iteration", *rest)
            if len(shape) == 1:
                return ("iteration",)
            trailing = _node_array_dims(shape[1:], _node_count)
            return ("iteration", *trailing) if trailing else None

        for algo_name, algo in (self.algorithms or {}).items():
            post = getattr(algo, "post_tuning", None)
            _write_fit_observations(
                getattr(post, "observations", None) if post is not None else None,
                lambda n, _a=algo_name: f"algorithm__{_san(_a)}__{_san(n)}",
                times=getattr(algo, "_extras", {}).get("observation_times"),
            )
            # An algorithm's `observations:` are what the recipe asks it to TRACK, so the container holds them per iteration and not only at the end: the tuned parameters its update rules write are recorded the same way and land beside them, which is what makes a fit's trajectory legible from the artifact rather than just its endpoint. The `history` segment is what puts them at `/algorithms/<name>/history/<track>` in the tree, one level below the post-tuning outputs they converge to.
            history = getattr(algo, "history", None)
            for track, value in history.items() if hasattr(history, "items") else ():
                key = f"algorithm__{_san(algo_name)}__history__{_san(track)}"
                shape = getattr(value, "shape", None)
                if not shape:
                    continue
                da = _numeric_da(key, value, dims=_tracked_dims(shape, _known_dims().get(str(track))))
                if da is not None:
                    data_vars[key] = _numbered(da, "iteration", getattr(algo, "_extras", {}).get("iterations"))
            # The loop's windowed observations, whole, as the last iteration read them.
            _write_fit_observations(
                getattr(algo, "_extras", {}).get("last_window"),
                lambda n, _a=algo_name: f"algorithm__{_san(_a)}__last_window__{_san(n)}",
                attrs=_last_window_attrs(_san(algo_name), algo),
            )
            for key in [k for k in data_vars if k.startswith(f"algorithm__{_san(algo_name)}__last_window__")]:
                if "time" in data_vars[key].dims and "time" not in data_vars[key].coords:
                    # Its samples were taken while the parameters moved, and one Dataset would lend them the evaluation's times.
                    data_vars.relabel(key, data_vars[key].rename(time=f"{key}__time"))
            # A best-iterate selection (Algorithm.selection) records which iteration the tuned state came from and the criterion value that chose it, a scalar for the run or one per stage under scope: stage; `stopped_at` is the iteration a wall-time budget (Algorithm.wall_time_budget) stopped the loop at, a scalar written only when it did.
            for field in ("selected_iteration", "selected_value", "stopped_at"):
                da = _numeric_da(field, getattr(algo, "_extras", {}).get(field), dims=("stage",))
                if da is not None:
                    data_vars[f"algorithm__{_san(algo_name)}__{field}"] = da

        # Persist each parameter an algorithm's update rules tune as ``estimate__<param>`` so a from_experiment warm-start can reload it as a prior location (point prior). Kept on LABELLED node axes (``node`` for vectors, ``node_i``+``node_j`` for per-edge matrices) — the same convention FC matrices use — so the consumer reconciles by label with the existing `.sel` path, no bespoke reindex. Container-layer only (values already live in AlgorithmResult.state) → no codegen change; parameters only, so it can't shadow a ``<sv>_final`` key; sourced from the algorithm that FITS each param (last-writer among fitting passes, see _algo_tuned_params), and an algorithm without introspectable rules persists nothing.
        tuned_by = _algo_tuned_params(self.source) if self.algorithms else {}
        if any(tuned_by.values()):  # nothing tuned → skip the flatten entirely
            estimates = {}
            for algo_name, algo in self.algorithms.items():
                fits = tuned_by.get(algo_name, set())
                for dotted, arr in OptimizationResult._flatten_params(getattr(algo, "state", None)).items():
                    param = dotted.rsplit(".", 1)[-1]
                    key = f"estimate__{_san(param)}"
                    if param not in fits:
                        continue
                    a = np.asarray(getattr(arr, "values", arr))
                    if a.dtype == object or a.size == 0:
                        continue
                    # Label per-node vectors / per-edge matrices so the consumer reconciles by label with `.sel`; anything else (scalar) stays unlabelled.
                    da = _numeric_da(key, a, dims=_node_array_dims(a.shape, _node_count))
                    if da is not None:
                        estimates[key] = da
            # Keyed by the parameter's last name segment, so a later fitting pass, or another group's parameter of that name, replaces an earlier one.
            data_vars.update(estimates)

        def _storable(da):
            """*da* in a dtype HDF5 accepts: an object column of labels becomes fixed-width text, so fold and Hopf markers survive the round trip.

            A missing entry becomes the empty string rather than the text ``"None"``, which would read back as a special point on every step of the branch, and text rather than bytes, so a consumer's ``== "hopf"`` still matches after the round trip.
            """
            if da.dtype != object:
                return da
            try:
                text = np.array(["" if v is None else str(v) for v in np.ravel(da.values)], dtype=str)
            except (TypeError, ValueError):
                return None
            return da.copy(data=text.reshape(da.shape))

        def _branch_vars(prefix, branch):
            """``(n_steps, variables)`` for one continuation branch stored under *prefix*, or None when it has no stepped dataset.

            The branch keeps its own ``step`` dimension, renamed ``<prefix>__step`` so several branches and the sweep grid coexist, and its coordinates (the continuation parameter, e.g. ``G``) become data variables beside its observables.
            """
            to_ds = getattr(branch, "to_dataset", None)
            bds = to_ds() if callable(to_ds) else None
            if "step" not in getattr(bds, "sizes", {}):
                return None
            step = f"{prefix}__step"
            bds = bds.rename({"step": step}).reset_coords()
            variables = {}
            for vname, da in bds.data_vars.items():
                stored = _storable(da)
                if stored is not None:
                    variables[f"{prefix}__{_san(vname)}"] = stored
            return bds.sizes[step], variables

        def _orbit_profile_vars(prefix, branch, n_steps):
            """The orbit waveforms of a *branch* of periodic solutions stored under *prefix*, as ``{"<prefix>__profile": [step, phase, var]}``; empty where the branch carries none for its *n_steps*.

            A backend that reconstructs the orbits attaches them as ``orbit_profiles``, resampled over one period, so the waveform of every state variable at every step is in the container.
            """
            profiles = getattr(branch, "orbit_profiles", None)
            if profiles is None:
                return {}
            profiles = np.asarray(profiles, dtype=float)
            if profiles.ndim != 3 or profiles.shape[0] != n_steps:
                return {}
            names = list(getattr(getattr(branch, "model", None), "state_variables", None) or ())
            names = (names + [f"v{j}" for j in range(len(names), profiles.shape[2])])[: profiles.shape[2]]
            phase, var = f"{prefix}__phase", f"{prefix}__var"
            return {
                f"{prefix}__profile": xr.DataArray(
                    profiles,
                    dims=[f"{prefix}__step", phase, var],
                    coords={phase: np.linspace(0.0, 1.0, profiles.shape[1]), var: names},
                )
            }

        def _cycle_vars(prefix, branch):
            """The variables of *branch* stored under *prefix* (`_branch_vars`), with its orbit waveforms where it carries them; empty for a branch without a stepped dataset."""
            stepped = _branch_vars(prefix, branch)
            if stepped is None:
                return {}
            n_steps, variables = stepped
            return {**variables, **_orbit_profile_vars(prefix, branch, n_steps)}

        # Continuation branches (bifurcation results) persist through the SAME native Dataset — no per-figure array dump.
        for cont_name, bifres in (self.continuations or {}).items():
            cont_prefix = f"continuation__{_san(cont_name)}"
            branch = _branch_vars(cont_prefix, bifres)
            if branch is None:
                continue
            _, branch_vars = branch
            data_vars.update(branch_vars)

            # Periodic-orbit branches hang off the equilibrium branch in ``periodic_orbits`` and are stored under ``__<po>__``, the cycles continued from one of them under ``__<po>__<name>__``.
            for i, po in enumerate(getattr(bifres, "periodic_orbits", None) or []):
                po_prefix = f"{cont_prefix}__{_san(getattr(po, 'name', None) or f'po{i}')}"
                data_vars.update(_cycle_vars(po_prefix, po))
                for below in getattr(po, "periodic_orbits", None) or []:
                    data_vars.update(_cycle_vars(f"{po_prefix}__{_san(below.name)}", below))

            # Codim-2 curves (fold, Hopf curves from a special point) hang off the equilibrium branch in ``codim2_curves``; each is stored under ``__<curve>__``, the name its backend gives it after its declared branch (`ContinuationAdapter.codim2_curve_name`), with both parameters under their own names.
            for curve in getattr(bifres, "codim2_curves", None) or []:
                data_vars.update(_cycle_vars(f"{cont_prefix}__{_san(curve.name)}", curve))

        # Spiking backends (Brian2) carry a raster in ``_extras["spikes"]`` — persist it so a spiking run reproduces from the container: per-population spike times + neuron indices as flat 1D variables (each population its own length), plus the population firing rates and sizes on a shared ``population`` axis, and the run window in the Dataset attrs. General to any spiking run; guarded on the presence of spikes.
        _spk = self._extras.get("spikes")
        if _spk:
            _rates = self._extras.get("rates") or {}
            _sizes = self._extras.get("sizes") or {}
            _pops = list(_spk)
            # Key the population axis by the same filename-safe token the per-population raster variables use (``spikes__<key>__t/i``), so a consumer can select a rate by name and map it straight to that population's raster — never a positional zip against attrs.
            _pops_key = [_san(p) for p in _pops]
            for pop, key in zip(_pops, _pops_key, strict=True):
                t = np.asarray(_spk[pop].get("t_ms"), dtype=float)
                idx = np.asarray(_spk[pop].get("i"), dtype=float)
                dim = f"spike__{key}"
                data_vars[f"spikes__{key}__t"] = xr.DataArray(t, dims=[dim])
                data_vars[f"spikes__{key}__i"] = xr.DataArray(idx, dims=[dim])
            if _rates:
                data_vars["population__firing_rate"] = xr.DataArray(
                    np.asarray([_rates.get(p, np.nan) for p in _pops], dtype=float),
                    dims=["population"],
                    coords={"population": _pops_key},
                )
            if _sizes:
                data_vars["population__size"] = xr.DataArray(
                    np.asarray([_sizes.get(p, 0) for p in _pops], dtype=float),
                    dims=["population"],
                    coords={"population": _pops_key},
                )
            self._extras.setdefault("_spike_pops", _pops)

        # Recorded synapse-internal state (u, x): the continuous population-mean trace measured by the backend's observation probe, one time series per recorded variable, on its own (coarser) time axis. Keyed by the filename-safe source-population name.
        _syn = self._extras.get("synapse_state")
        if _syn:
            for key, d in _syn.items():
                sk = _san(key)
                dim = f"syntime__{sk}"
                tvals = np.asarray(d["t_ms"], dtype=float)
                for var, arr in d["vars"].items():
                    data_vars[f"synapse__{sk}__{var}"] = xr.DataArray(
                        np.asarray(arr, dtype=float), dims=[dim], coords={dim: tvals}
                    )

        # The trajectory, `integration__trajectory` beside the stimulus signals on its clock, is kept wherever every output is saved (`record_only` off), where the integration declares `record: true`, and, left unset, by a run that writes nothing else (no sweep, observation, continuation or fit), so `tvbo run` reproduces a raw forward run, such as a NeuroML EPSP train, as a native container.
        record = getattr(getattr(self.source, "integration", None), "record", None)
        _idata = getattr(self.integration, "data", None)
        if hasattr(_idata, "dims") and (not record_only or (record if record is not None else not data_vars)):
            data_vars["integration__trajectory"] = _idata
            if "time" in _idata.coords:
                data_vars.update(stimulus_signals(self.source, _idata.coords["time"].values))
        # A timed run (`execution.timing`) carries its record in ``_extras["timing"]``, labelled by `tvbo.run.timing.RunTiming.record`; it joins after the trajectory above, so a timed forward run keeps its trajectory unless its integration declares `record: false`.
        data_vars.update({f"timing__{field}": da for field, da in (self._extras.get("timing") or {}).items()})
        if record is False and not data_vars:
            raise ValueError(
                f"the run of experiment {getattr(self.source, 'label', None) or getattr(self.source, 'id', None)!r} holds nothing to write: its integration declares `record: false` and the run recorded no observation, exploration, fit, spike or timing record. Drop `record: false`, or declare what the run keeps."
            )

        stem = "result"
        if self.source is not None and hasattr(self.source, "get_result_stem"):
            try:
                stem = self.source.get_result_stem()  # BIDS pybids-generated, filename-safe
            except Exception:
                stem = "result"

        # A shard's provenance sidecar is written once by the gather pass, not per task.
        is_shard = any(_is_partial_shard(e) for e in (self.explorations or {}).values())

        # A sweep's or ensemble's copy of an observation is sampled on the clock of the base run, or of the evaluation after tuning, so it takes that copy's `time` stamps wherever the two have as many samples.
        _bases = ("integration__", "observation__", *(f"algorithm__{_san(a)}__" for a in self.algorithms or {}))
        for _vn, _da in list(data_vars.items()):
            _base = next((data_vars[_p + _vn] for _p in _bases if _p + _vn in data_vars), None)
            if (
                _base is not None
                and "time" in _da.dims
                and "time" not in _da.coords
                and "time" in _base.coords
                and _base.sizes["time"] == _da.sizes["time"]
            ):
                data_vars.relabel(_vn, _da.assign_coords(time=_base.coords["time"].values))

        # Several explorations in one experiment each write a `<expl>__results` variable; their sweep dims can share a name (`point`, `K[0]`, …) at different sizes, which `xr.Dataset` rejects. Rename the colliding dim per-variable so they coexist. Fires only on a real conflict, so single-exploration/single-sweep experiments are untouched.
        if len(data_vars) > 1:
            from collections import defaultdict

            _dim_sizes: dict = defaultdict(set)
            _first_stamps: dict = {}
            _conflicting = set()
            for _vn, _da in list(data_vars.items()):
                for _d, _s in zip(_da.dims, _da.shape, strict=True):
                    _dim_sizes[_d].add(int(_s))
                    if _d in _da.coords:
                        _stamps = pd.Index(_da.coords[_d].values)
                        _first = _first_stamps.setdefault(_d, _stamps)
                        if _first.equals(_stamps):
                            continue
                        if _d == "time" and _one_clock(_first, _stamps):
                            data_vars.relabel(_vn, data_vars[_vn].assign_coords(time=_first))
                        else:
                            _conflicting.add(_d)
            # Two axes of one name collide when their lengths differ or their coordinates do, clocks by more than rounding: `xr.Dataset` would outer-join the second kind and pad both variables with NaN.
            _conflicting |= {_d for _d, _sizes in _dim_sizes.items() if len(_sizes) > 1}
            if _conflicting:
                data_vars = {
                    _vn: (
                        _da.rename({_d: f"{_vn}__{_d}" for _d in _da.dims if _d in _conflicting})
                        if any(_d in _conflicting for _d in _da.dims)
                        else _da
                    )
                    for _vn, _da in data_vars.items()
                }

        written = []
        if data_vars:
            _attrs = {"tvbo_class": "tvbo:ExperimentResult", "sidecar_file": f"{stem}.yaml"}
            if is_shard:
                _attrs["is_shard"] = 1  # what places it among the parts a gather concatenates, whatever its file is named
            if self._extras.get("spikes"):
                # The same filename-safe token used for the raster variables and the population coord, so attrs, coord and variable names all agree (no raw-vs-sanitised drift).
                _attrs["populations"] = [_san(p) for p in self._extras["spikes"]]
                for _k in ("duration_ms", "dt_ms", "transient_ms"):
                    if self._extras.get(_k) is not None:
                        _attrs[_k] = float(self._extras[_k])
                # Stated rather than inferred: a raster is on the measurement clock, so its settle carries negative timestamps and t = 0 opens the measured window. A file written before this attribute existed counts from the start of integration instead, and the absence of the attribute is what says so.
                _attrs["spike_time_origin"] = "measurement"
            if self._extras.get("synapse_state"):
                _attrs["synapse_recorded"] = [_san(k) for k in self._extras["synapse_state"]]
            placeholders = [
                f"{name} {da.dims}" for name, da in data_vars.items() if any(_PLACEHOLDER_AXIS.search(str(d)) for d in da.dims)
            ]
            if placeholders:
                logger.warning(
                    "the result container stores %d variable(s) on placeholder axes, `<name>_d<i>`, which no declaration names: %s. Declare `dims:` on the observation, or `output_dims` on the function its pipeline calls.",
                    len(placeholders),
                    "; ".join(placeholders),
                )
            ds = xr.Dataset(data_vars, attrs=_attrs)
            # A run pinned on sweep axes is one point of them, and says which by a scalar coordinate per scalar pin, leaving its dimensions as an unpinned run's.
            pins = {p: v for p, v in (getattr(self.source, "_pinned_axes", None) or {}).items() if np.ndim(v) == 0}
            if clash := sorted(set(pins) & {str(name) for name in ds.data_vars}):
                raise ValueError(
                    f"the run is pinned on the axis {clash[0]!r}, which its result container records as a coordinate of that name, and it also writes the variable {clash[0]!r}, which that coordinate would replace; give the observation another name, or spell the axis by another path to its slot."
                )
            ds = ds.assign_coords(pins)
            # A counting axis with no coordinate is written by h5netcdf as a zero-filled placeholder scale, so a reader that opens the file finds the axis named and its index gone. Numbering it here by position makes an optimizer's step, an algorithm's iteration and a staged selection's stage selectable by name where the result did not hold the numbers themselves, as the continuation branch's own `step` already is.
            ds = ds.assign_coords(
                {
                    dim: np.arange(size)
                    for dim, size in ds.sizes.items()
                    if dim not in ds.coords and dim.rsplit("__", 1)[-1] in ("step", "iteration", "stage")
                }
            )
            h5 = os.path.join(out_dir, f"{stem}.h5")
            write_container(ds, h5, compress, experiment_units(self.source))
            written.append(h5)

        if not is_shard and written and self.source is not None and hasattr(self.source, "freeze_yaml"):
            written += self._write_provenance(out_dir, stem, results=written)
        return written

    def _write_provenance(self, out_dir, stem, results) -> list:
        """Write the re-run recipe and the BIDS sidecars, reporting whatever failed.

        The results are on disk by the time this runs, so one metadata step failing must not skip the others — and must not pass unremarked either, which is how a result set that lost its recipe came to look like a complete one. Every step is attempted and the failures are raised together, naming the results that were written.
        """
        import os

        def _recipe():
            """The spec plus its frozen connectome companion, reproducible on reload with no data sources present."""
            network_stem = (
                self.source.get_network_stem()
                if hasattr(self.source, "get_network_stem")
                else f"{stem.rsplit('_', 1)[0]}_network"
            )
            yaml_text = self.source.freeze_yaml(out_dir, network_stem=network_stem)
            yaml_path = os.path.join(out_dir, f"{stem}.yaml")
            with open(yaml_path, "w", encoding="utf-8") as fh:
                fh.write(yaml_text)
            return [yaml_path]

        written, failures = [], []
        for label, write in (
            ("re-run recipe", _recipe),
            ("BIDS dataset_description", lambda: write_dataset_description(out_dir, self.source)),
        ):
            try:
                written += write()
            except Exception as exc:
                failures.append(f"  {label}: {type(exc).__name__}: {exc}")
        if failures:
            raise RuntimeError(
                "the results were written but their provenance was not:\n"
                + "\n".join(failures)
                + "\nresults on disk:\n"
                + "\n".join(f"  {path}" for path in results + written)
            )
        return written

    def plot(self, **kwargs):
        """Dispatch plot to the most relevant sub-result."""
        if self.integration is not None:
            return self.integration.plot(**kwargs)
        if self.continuations:
            cont = next(iter(self.continuations.values()))
            if hasattr(cont, "plot"):
                return cont.plot(**kwargs)
        if self.explorations:
            expl = next(iter(self.explorations.values()))
            if hasattr(expl, "plot"):
                return expl.plot(**kwargs)
        raise AttributeError("No plottable sub-result found")

    def __repr__(self):
        label = self.name or "Experiment"
        lines = [label]

        sections = []
        if self.integration is not None:
            sections.append(("integration", self.integration))
        if self.algorithms:
            sections.append(("algorithms", self.algorithms))
        if self.optimizations:
            sections.append(("optimizations", self.optimizations))
        if self.explorations:
            sections.append(("explorations", self.explorations))
        if self.continuations:
            sections.append(("continuations", self.continuations))

        for i, (section, val) in enumerate(sections):
            is_last_section = i == len(sections) - 1
            sec_conn = "└── " if is_last_section else "├── "
            sec_ext = "    " if is_last_section else "│   "

            lines.append(f"{sec_conn}{section}")

            if isinstance(val, (SimulationResult, AlgorithmResult, OptimizationResult, ExplorationResult)):
                detail_lines = self._format_details(val, sec_ext + "    ")
                lines.extend(detail_lines)
            elif hasattr(val, "keys"):
                child_keys = [k for k in val.keys() if not str(k).startswith("_")]
                for j, child_key in enumerate(child_keys):
                    is_last_child = j == len(child_keys) - 1
                    child_conn = "└── " if is_last_child else "├── "
                    child_ext = "    " if is_last_child else "│   "
                    child_val = val[child_key]
                    lines.append(f"{sec_ext}{child_conn}{child_key}")
                    detail_lines = self._format_details(child_val, sec_ext + child_ext)
                    lines.extend(detail_lines)

        return "\n".join(lines)

    def _format_details(self, val, prefix):
        """Format details of a result object."""
        details = []

        if isinstance(val, SimulationResult):
            shape = tuple(val.data.shape) if val.data is not None else None
            if shape:
                details.append(f"{prefix}data: {shape}")
            if val.observations:
                obs_keys = list(val.observations.keys())
                details.append(f"{prefix}observations: {obs_keys}")

        elif isinstance(val, AlgorithmResult):
            details.append(f"{prefix}n_iterations: {val.n_iterations}")
            if val.history:
                hist_keys = [k for k in val.history.keys() if not str(k).startswith("_")]
                details.append(f"{prefix}history: {hist_keys}")

        elif isinstance(val, OptimizationResult):
            details.append(f"{prefix}n_steps: {val.n_steps}")
            if val.final_loss is not None:
                details.append(f"{prefix}final_loss: {val.final_loss:.4f}")
            if val.history:
                hist_keys = [k for k in val.history.keys() if not str(k).startswith("_")]
                details.append(f"{prefix}history: {hist_keys}")
            if val.simulation and val.simulation.observations:
                obs_keys = list(val.simulation.observations.keys())
                details.append(f"{prefix}simulation.observations: {obs_keys}")

        elif isinstance(val, ExplorationResult):
            if val.axes:
                axis_names = [(ax.get("name", ax.name) if hasattr(ax, "get") else getattr(ax, "name", "?")) for ax in val.axes]
                details.append(f"{prefix}axes: {axis_names}")
            if val.shape:
                details.append(f"{prefix}shape: {val.shape}")
            if val.observable:
                details.append(f"{prefix}observable: {val.observable}")

        return details

    def _repr_markdown_(self):
        """Rich display for Jupyter notebooks."""
        return f"```\n{self.__repr__()}\n```"

    # ── Export ─────────────────────────────────────

    def export(self, output_dir, subject="01", session=None, description="tvbsim"):
        """Export results and metadata to a BIDS-compatible directory.

        Writes experiment specification as YAML and simulation data as netCDF/HDF5, following BEP034 directory conventions::

            output_dir/
            ├── dataset_description.json
            ├── sub-{subject}/
            │   ├── sub-{subject}_desc-{desc}_experiment.yaml
            │   └── ts/
            │       ├── sub-{subject}_desc-{desc}_ts-sim_State.nc
            │       ├── sub-{subject}_desc-{desc}_ts-sim_State.json
            │       └── sub-{subject}_desc-{desc}_ts-{obs}_BOLD.nc  (per observation)

        Parameters
        ----------
        output_dir : str or Path
            Root output directory (created if it doesn't exist).
        subject : str
            BIDS subject label (default ``"01"``).
        session : str or None
            BIDS session label (optional).
        description : str
            BIDS ``desc-`` entity (default ``"tvbsim"``).

        Returns:
        -------
        pathlib.Path
            Path to the output directory.
        """
        import json
        from pathlib import Path

        output_dir = Path(output_dir)
        sub = f"sub-{subject}"
        ses = f"ses-{session}" if session else None
        desc = f"desc-{description}" if description else ""

        sub_dir = output_dir / sub
        if ses:
            sub_dir = sub_dir / ses
        sub_dir.mkdir(parents=True, exist_ok=True)

        prefix = f"{sub}_{desc}" if desc else sub

        # ── 1. Dataset description ────────────────────
        dd_path = output_dir / "dataset_description.json"
        if not dd_path.exists():
            dd = {
                "Name": self.name or "TVBO Simulation Experiment",
                "BIDSVersion": "1.9.0",
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "tvbo", "Description": "The Virtual Brain Ontology"}],
            }
            dd_path.write_text(json.dumps(dd, indent=2))

        # ── 2. Experiment specification YAML ──────────
        if self.source is not None:
            yaml_path = sub_dir / f"{prefix}_experiment.yaml"
            self.source.to_yaml(str(yaml_path))

        # ── 3. Integration data ───────────────────────
        if self.integration is not None and self.integration.data is not None:
            ts_dir = sub_dir / "ts"
            ts_dir.mkdir(exist_ok=True)
            ts_prefix = f"{prefix}_ts-sim"

            self._write_data(
                self.integration.data,
                ts_dir / f"{ts_prefix}_State",
            )

            # Sidecar
            sidecar = self._build_sidecar(self.integration)
            (ts_dir / f"{ts_prefix}_State.json").write_text(json.dumps(sidecar, indent=2, default=str))

            # Observations
            for obs_name, obs in self.integration.observations.items():
                obs_path = ts_dir / f"{prefix}_ts-{obs_name}"
                if isinstance(obs, xr.DataArray):
                    self._write_data(obs, obs_path)
                elif hasattr(obs, "data"):
                    obs_da = _to_dataarray(
                        np.asarray(obs.data),
                        np.asarray(obs.time) if hasattr(obs, "time") else None,
                    )
                    if obs_da is not None:
                        self._write_data(obs_da, obs_path)

            # Transient
            if self.integration.transient is not None and self.integration.transient.data is not None:
                self._write_data(
                    self.integration.transient.data,
                    ts_dir / f"{prefix}_ts-transient_State",
                )

        # ── 4. Algorithm results ──────────────────────
        for algo_name, algo in self.algorithms.items():
            algo_dir = sub_dir / "ts"
            algo_dir.mkdir(exist_ok=True)
            if isinstance(algo, AlgorithmResult) and algo.post_tuning is not None:
                if algo.post_tuning.data is not None:
                    self._write_data(
                        algo.post_tuning.data,
                        algo_dir / f"{prefix}_ts-{algo_name}_State",
                    )

        # ── 5. Optimization results ───────────────────
        for opt_name, opt in self.optimizations.items():
            opt_dir = sub_dir / "ts"
            opt_dir.mkdir(exist_ok=True)
            if isinstance(opt, OptimizationResult) and opt.simulation is not None:
                if opt.simulation.data is not None:
                    self._write_data(
                        opt.simulation.data,
                        opt_dir / f"{prefix}_ts-{opt_name}_State",
                    )

        return output_dir

    @staticmethod
    def _write_data(da, path_stem):
        """Write an xr.DataArray to netCDF (preferred) or HDF5.

        Tries engines in order: h5netcdf → scipy (netCDF3).
        The file extension is set automatically (.nc).
        """
        from pathlib import Path

        path_stem = Path(path_stem)
        ds = da.to_dataset(name="data")
        nc_path = path_stem.with_suffix(".nc")
        for engine in ("h5netcdf", "scipy"):
            try:
                ds.to_netcdf(nc_path, engine=engine)
                return nc_path
            except ImportError:
                continue
        raise ImportError("netCDF export requires scipy or h5netcdf. Install with: pip install h5netcdf")

    @staticmethod
    def _build_sidecar(sim_result):
        """Build a JSON sidecar dict for a SimulationResult."""
        sidecar = {}
        if sim_result.data is not None:
            sidecar["Shape"] = list(sim_result.data.shape)
            sidecar["Dimensions"] = list(sim_result.data.dims)
            if "variable" in sim_result.data.coords:
                sidecar["StateVariables"] = list(sim_result.data.coords["variable"].values)
            if "node" in sim_result.data.coords:
                sidecar["Regions"] = list(sim_result.data.coords["node"].values)
            if sim_result.time is not None and len(sim_result.time) > 1:
                dt = float(sim_result.time[1] - sim_result.time[0])
                sidecar["SamplingPeriod"] = dt
                sidecar["SamplingPeriodUnit"] = "ms"
        if sim_result.observations:
            sidecar["Observations"] = list(sim_result.observations.keys())
        return sidecar

    # ── Class methods ─────────────────────────────

    @classmethod
    def from_timeseries(cls, ts, source=None, name=None, **extras):
        """Create an ExperimentResult from a TVBO TimeSeries.

        Converts a raw TimeSeries (as returned by JAX, PyRates, NetworkDynamics, etc.) into the standard ExperimentResult wrapper.

        Parameters
        ----------
        ts : TimeSeries
            Simulation output with ``.data``, ``.time``, ``.labels_dimensions``.
        source : SimulationExperiment, optional
            Back-reference to the experiment that produced this result. Its model's ``number_of_modes`` decides whether the result has a mode axis (`declared_mode_axis`).
        name : str, optional
            Experiment label.
        **extras
            Additional attributes to store (e.g. ``sol``, ``graph``).

        Returns:
        -------
        ExperimentResult
        """
        data_np, dims = declared_mode_axis(
            np.asarray(ts.data), getattr(getattr(source, "dynamics", None), "number_of_modes", None)
        )

        ld = ts.labels_dimensions if isinstance(ts.labels_dimensions, dict) else {}
        state_names = ld.get("State Variable", [])
        region_labels = list(ts.space_labels) if hasattr(ts, "space_labels") else ld.get("Region", [])

        coords = {}
        if ts.time is not None:
            coords["time"] = np.asarray(ts.time)
        if state_names:
            coords["variable"] = list(state_names)
        if region_labels and data_np.ndim >= 3:
            coords["node"] = [str(r) for r in region_labels]
        if "mode" in dims:
            coords["mode"] = list(range(data_np.shape[3]))

        da = xr.DataArray(data=data_np, dims=dims, coords=coords)

        # Collect observations from derivatives (TVB-style) or extras
        observations = {}
        if hasattr(ts, "derivatives") and ts.derivatives:
            for d_ts in ts.derivatives:
                obs_name = getattr(d_ts, "title", None) or f"obs_{len(observations)}"
                observations[obs_name] = d_ts

        sim_result = SimulationResult(data=da, observations=observations)
        sim_result._timeseries = ts

        # Continuations (bifurcation results) go in a separate section
        continuations = {}
        if hasattr(ts, "sol") and extras.get("_is_bifurcation", False):
            extras.pop("_is_bifurcation")
            continuation_name = getattr(ts.sol, "name", None)
            if not continuation_name and source is not None:
                source_continuations = getattr(source, "continuations", None) or {}
                if len(source_continuations) == 1:
                    continuation_name = next(iter(source_continuations.keys()))
            continuations[continuation_name or "default"] = ts.sol

        return cls(
            integration=sim_result,
            source=source,
            name=name,
            continuations=continuations or None,
            **extras,
        )

    @classmethod
    def from_tvb(cls, simulator, result=None, transient_time=0.0, start_step=None):
        """Create an ExperimentResult from a TVB simulator and its run output.

        Wraps TVB simulation output into the standard TVBO result structure:

        - ``result.integration`` — primary monitor as SimulationResult (xr.DataArray)
        - ``result.integration.observations['name']`` — one SimulationResult per additional monitor, keyed by `tvb_observation_name`: the declared name of a monitor tvbo generated, the class name of any other

        Every monitor is reported as the run path reports it (`tvb_monitor_results`): on the measurement clock, with its settle on ``.transient``.

        Parameters
        ----------
        simulator : tvb.simulator.simulator.Simulator
            A configured TVB simulator.
        result : list of (time_array, data_array) tuples, optional
            Output of ``simulator.run()``. If *None*, the simulator is run using its ``simulation_length``.
        transient_time : float
            Length of the leading settle inside the run, in the simulator's time unit. TVB integrates it as part of one simulation; it is marked here so the result cuts it at t=0 exactly as every other backend does.
        start_step : int, optional
            The simulator's ``current_step`` before the run that produced *result*. TVB stamps the sample of step k at ``k * dt``, and a configure on an initial history of H rows has already counted H - 1 steps, so the run opens at ``start_step * dt``. Read from the simulator when *result* is *None*; required with *result*.

        Returns:
        -------
        ExperimentResult
        """
        if result is None:
            start_step = simulator.current_step
            result = simulator.run()
        elif start_step is None:
            raise ValueError(
                "ExperimentResult.from_tvb needs `start_step`, the simulator's `current_step` before the run that produced `result`: TVB stamps each sample by its step count, which an initial history advances before the first step, so the result's own time axis does not say where the run opened."
            )
        (_, sim_result), *others = tvb_monitor_results(simulator, result, float(transient_time), start_step)
        sim_result.observations = Bunch({tvb_observation_name(monitor): series for monitor, series in others})
        return cls(integration=sim_result)


def tvb_observation_name(monitor) -> str:
    """The name *monitor*'s results are keyed by: the declared name of the observation tvbo generated it for (its class's ``observation_name``), else, for a monitor tvbo did not generate, its class name."""
    return getattr(monitor, "observation_name", None) or type(monitor).__name__


def tvb_monitor_results(simulator, result, settle: float, start_step: int) -> list:
    """Each of *simulator*'s monitors paired with its part of *result*, a `SimulationResult` on the measurement clock, in the simulator's order.

    TVB stamps a sample by the step that took it, ``k * dt``, and steps from ``current_step + 1``; *start_step* is the ``current_step`` the run started from, so the run opens at ``start_step * dt`` on TVB's axis. Every monitor is moved from there onto the measurement clock and keeps its samples at or before ``t = 0`` on ``.transient`` (`on_the_measurement_clock`), so no sample of a *settle* ms settle stays in ``.data``.

    Each axis takes the simulator's own labels only where the monitor returned that many of them. A monitor is free to reduce an axis or to replace it: `GlobalAverage` collapses the regions to one signal, a projection monitor reports sensors rather than regions, and `AfferentCoupling` reports the coupled variables rather than all of them. An axis whose width does not match is numbered instead of named, which says what it is rather than mislabelling it. TVB's mode axis stays only for a model that declares modes (`declared_mode_axis`).
    """
    from tvbo.adapters.base import on_the_measurement_clock

    dt = float(simulator.integrator.dt)
    modes = int(simulator.model.number_of_modes)
    labels = {
        "variable": list(simulator.model.variables_of_interest),
        "node": [str(r) for r in simulator.connectivity.region_labels],
    }
    recorded = []
    for monitor, (times, values) in zip(simulator.monitors, result, strict=True):
        data, dims = declared_mode_axis(np.asarray(values), modes)
        coords = {"time": np.asarray(times)}
        for axis, dim in enumerate(dims[1:], start=1):
            declared, width = labels.get(dim), data.shape[axis]
            coords[dim] = declared if declared is not None and len(declared) == width else list(range(width))
        series, n_settle = on_the_measurement_clock(xr.DataArray(data, dims=dims, coords=coords), settle, dt, start_step * dt)
        recorded.append((monitor, SimulationResult(data=series, n_transient=n_settle)))
    return recorded


# Time Series Classes


class TimeSeries(Pytree):
    """Time-series dataType with JAX pytree support, domain-specific analysis, and visualization methods.

    `sample_period` is a leaf, not metadata, because it may hold a tracer such as ``state.dt`` inside `jit`; so is the network, a pytree of its own.
    """

    LEAVES: ClassVar[tuple[str, ...]] = ("time", "data", "network", "sample_period")
    STATIC: ClassVar[tuple[str, ...]] = ("title", "labels_dimensions", "units")

    def __init__(
        self,
        time,
        data,
        network=None,
        title="TimeSeries",
        sample_period=None,
        labels_dimensions=None,
        units=None,
    ):
        """labels_dimensions: Specific labels for each dimension for the data stored in this timeseries. A dictionary containing mappings of the form {'dimension_name' : [labels for this dimension] } units: Dictionary mapping dimension names to their units, e.g., {'time': 'ms', 'state': 'mV', 'region': None, 'mode': None}."""
        # 1. Essential Data
        self.time = time
        self.data = data
        self.labels_dimensions = {} if labels_dimensions is None else labels_dimensions

        # 2. Metadata
        self.title = title
        self.network = network

        # 3. Time Settings
        self.sample_period = self.dt = sample_period
        self.sample_period_unit = "ms"  # Default unit is milliseconds (ms)

        # 4. Units for each dimension
        self.units = units or {
            "time": "ms",
            "state": None,  # Typically mV, V, or dimensionless
            "region": None,  # Spatial units
            "mode": None,
        }

        # 5. Internal Configurations
        self.labels_ordering = ("Time", "State Variable", "Space", "Mode")

    @property
    def ndim(self):
        """Number of dimensions of the underlying data array."""
        return self.data.ndim

    @property
    def shape(self):
        """Shape of the underlying data array."""
        return self.data.shape

    def __repr__(self):
        return format_pytree_as_string(self, self.__class__.__name__, "", False, False)

    @property
    def time_unit(self):
        """Unit of the sample period (e.g. `"ms"`)."""
        return self.sample_period_unit

    @property
    def space_labels(self):
        """Labels for the spatial (region) axis as a NumPy array.

        Reads the canonical `"Space"` entry of `labels_dimensions`, falling back to a legacy `"Region"` key, and returns an empty array when neither is present. Scalar or string values are coerced to a one-element array.
        """
        # Robustly handle legacy keys and bad types
        ld = self.labels_dimensions if isinstance(self.labels_dimensions, dict) else {}
        # Prefer canonical "Space" key; fall back to "Region" if present
        vals = ld.get(self.labels_ordering[2])
        if vals is None:
            vals = ld.get("Region", [])
        # Coerce single strings or scalars to a list
        if isinstance(vals, (str, bytes)):
            vals = [vals]
        elif vals is None:
            vals = []
        return np.array(list(vals))

    @property
    def variables_labels(self):
        """Labels for the state-variable axis as a NumPy array.

        Returns an empty array when no state-variable labels are stored; scalar or string values are coerced to a one-element array.
        """
        ld = self.labels_dimensions if isinstance(self.labels_dimensions, dict) else {}
        vals = ld.get(self.labels_ordering[1], [])
        if isinstance(vals, (str, bytes)):
            vals = [vals]
        elif vals is None:
            vals = []
        return np.array(list(vals))

    @property
    def sample_rate(self):
        """:returns samples per second [Hz]"""
        if self.sample_period_unit in ("s", "sec"):
            return 1.0 / self.sample_period
        elif self.sample_period_unit in ("ms", "msec"):
            return 1000.0 / self.sample_period
        elif self.sample_period_unit in ("us", "usec"):
            return 1000000.0 / self.sample_period
        else:
            raise ValueError(f"{self.sample_period_unit} is not a recognized time unit")

    @property
    def sample_period_ms(self):
        """:returns sample_period is ms"""
        if self.sample_period_unit in ("s", "sec"):
            return 1000 * self.sample_period
        elif self.sample_period_unit in ("ms", "msec"):
            return self.sample_period
        elif self.sample_period_unit in ("us", "usec"):
            return self.sample_period / 1000.0
        else:
            raise ValueError(f"{self.sample_period_unit} is not a recognized time unit")

    def get_dt(self):
        """Return the sampling interval.

        Returns:
            The stored `dt` when available, otherwise the mean spacing between successive time points.
        """
        return np.mean(np.diff(self.time)) if self.dt is None else self.dt

    def summary_info(self):
        """Gather scientifically interesting summary information from an instance of this datatype."""
        summary = {
            "Time-series type": self.__class__.__name__,
            "Time-series name": self.title,
            "Dimensions": self.labels_ordering,
            "Time units": self.sample_period_unit,
            "Sample period": self.sample_period,
            # "Start time": self.start_time,
            "Length": self.sample_period * self.data.shape[0],
        }
        return summary

    def _get_index_of_state_variable(self, sv_label):
        if sv_label not in self.variables_labels:
            raise IndexError(f"{sv_label} is not a state variable. Available state variables: {self.variables_labels}")

        sv_index = np.where(self.variables_labels == sv_label)[0][0]
        return sv_index

    def get_state(self, sv_label):
        """Extract one or more state variables by label.

        Args:
            sv_label: A single state-variable label, or a list/tuple/array of labels to select several at once.

        Returns:
            A new `TimeSeries` restricted to the selected state variable(s), with its state-variable labels updated accordingly.
        """
        if isinstance(sv_label, (list, tuple, np.ndarray)):
            indices = [self._get_index_of_state_variable(s) for s in sv_label]
            sv_data = self.data[:, indices, :, :]
            sv_labels = list(sv_label)
        else:
            sv_data = self.data[:, self._get_index_of_state_variable(sv_label), :, :]
            sv_labels = [sv_label]

        subspace_labels_dimensions = deepcopy(self.labels_dimensions)
        subspace_labels_dimensions[self.labels_ordering[1]] = sv_labels
        if sv_data.ndim == 3:
            sv_data = np.expand_dims(sv_data, 1)
        return self.duplicate(data=sv_data, labels_dimensions=subspace_labels_dimensions)

    def _get_indices_for_labels(self, list_of_labels):
        list_of_indices_for_labels = []
        for label in list_of_labels:
            space_index = np.where(self.space_labels == label)[0][0]
            list_of_indices_for_labels.append(space_index)
        return list_of_indices_for_labels

    def _check_space_indices(self, list_of_index):
        n_space = self.data.shape[2]
        for idx in list_of_index:
            if idx < 0 or idx >= n_space:
                raise IndexError(f"Space index {idx} out of range [0, {n_space})")

    def get_subspace_by_index(self, list_of_index, **kwargs):
        """Extract a spatial subset by region index.

        Args:
            list_of_index: Indices along the spatial (region) axis to keep.
            **kwargs: Additional keyword arguments forwarded to `duplicate`.

        Returns:
            A new `TimeSeries` containing only the selected regions, with its spatial labels updated accordingly.

        Raises:
            IndexError: If any index is outside the valid region range.
        """
        self._check_space_indices(list_of_index)
        subspace_data = self.data[:, :, list_of_index, :]
        subspace_labels_dimensions = deepcopy(self.labels_dimensions)
        subspace_labels_dimensions[self.labels_ordering[2]] = self.space_labels[list_of_index].tolist()
        if subspace_data.ndim == 3:
            subspace_data = np.expand_dims(subspace_data, 2)
        return self.duplicate(data=subspace_data, labels_dimensions=subspace_labels_dimensions, **kwargs)

    def get_subspace_by_labels(self, list_of_labels):
        """Extract a spatial subset by region label.

        Args:
            list_of_labels: Region labels to keep.

        Returns:
            A new `TimeSeries` containing only the regions matching the given labels.
        """
        list_of_indices_for_labels = self._get_indices_for_labels(list_of_labels)
        return self.get_subspace_by_index(list_of_indices_for_labels)

    def copy(self):
        """Return a deep copy of the current instance."""
        return deepcopy(self)

    def convert_units(self, dimension, target_unit):
        """Convert units for a specific dimension and return a new TimeSeries.

        Parameters:
        -----------
        dimension : str
            Dimension to convert ('time', 'state', 'region', 'mode')
        target_unit : str
            Target unit to convert to

        Returns:
        --------
        TimeSeries
            New TimeSeries with converted values
        """
        # Define conversion factors (to base units)
        time_conversions = {
            "s": 1.0,
            "ms": 1e-3,
            "us": 1e-6,
            "ns": 1e-9,
            "sec": 1.0,
            "msec": 1e-3,
            "usec": 1e-6,
        }
        voltage_conversions = {"V": 1.0, "mV": 1e-3, "uV": 1e-6, "kV": 1e3}

        current_unit = self.units.get(dimension)
        if current_unit is None:
            raise ValueError(f"No unit specified for dimension '{dimension}'")

        # Select appropriate conversion dict
        if dimension == "time":
            conversions = time_conversions
        elif dimension == "state":
            conversions = voltage_conversions
        else:
            raise NotImplementedError(f"Unit conversion not implemented for dimension '{dimension}'")

        if current_unit not in conversions or target_unit not in conversions:
            raise ValueError(f"Unsupported unit conversion: {current_unit} -> {target_unit}")

        # Convert to base unit then to target unit
        scale_factor = conversions[current_unit] / conversions[target_unit]

        # Create new TimeSeries with converted values
        new_units = self.units.copy()
        new_units[dimension] = target_unit

        if dimension == "time":
            return self.duplicate(
                time=self.time * scale_factor,
                sample_period=(self.sample_period * scale_factor if self.sample_period else None),
                units=new_units,
            )
        elif dimension == "state":
            return self.duplicate(data=self.data * scale_factor, units=new_units)

    def duplicate(self, **kwargs):
        """Fast shallow-copy-based duplication with attribute update."""
        new_time = kwargs.get("time", self.time)
        # Recalculate sample_period if time changed and not explicitly provided
        if "sample_period" in kwargs:
            new_sample_period = kwargs["sample_period"]
        elif "time" in kwargs and len(new_time) > 1:
            # Time was changed, recalculate sample_period
            new_sample_period = float(new_time[1] - new_time[0])
        else:
            new_sample_period = self.sample_period

        new = self.__class__(
            time=new_time,
            data=kwargs.get("data", self.data),
            network=self.network,
            title=self.title,
            sample_period=new_sample_period,
            labels_dimensions=kwargs.get("labels_dimensions", self.labels_dimensions.copy()),
            units=kwargs.get("units", self.units.copy() if self.units else None),
        )
        return new

    # ── Domain-specific methods (analysis, visualization) ─────────────

    def get_state_variable(self, sv_label):
        """Evaluate a state variable or a symbolic expression of state variables.

        When `sv_label` is a list/tuple/array it behaves like `get_state`. When it is a string it is parsed as a symbolic expression whose free symbols are matched against existing state variables, allowing derived quantities such as `"E - I"` to be computed.

        Args:
            sv_label: A state-variable label, a collection of labels, or a symbolic expression string combining state-variable names.

        Returns:
            A new `TimeSeries` holding the evaluated state variable or expression, labelled with `sv_label`.
        """
        if isinstance(sv_label, (list, tuple, np.ndarray)):
            return self.get_state(sv_label)
        import math

        import sympy as sp

        from tvbo.parse.symbols import BUILTIN_SHADOW

        exp = BUILTIN_SHADOW.parse(sv_label, evaluate=False)
        data = {}
        for s in exp.free_symbols:
            data[str(s)] = self.data[:, self._get_index_of_state_variable(str(s)), :, :]
        data.update({"math": math})
        sv_data = eval(sp.pycode(exp), data)
        subspace_labels_dimensions = deepcopy(self.labels_dimensions)
        subspace_labels_dimensions[self.labels_ordering[1]] = [sv_label]
        if sv_data.ndim == 3:
            sv_data = np.expand_dims(sv_data, 1)
        return self.duplicate(data=sv_data, labels_dimensions=subspace_labels_dimensions)

    def plot(self, ax=None, axis_labels=False, legend=True, title=None, **kwargs):
        """Plot the time series, or a state-space trajectory of its variables.

        By default each state variable is drawn against time. Passing `type="statespace"` (or an equivalent alias such as `"phase"` or `"trajectory"`) instead plots one state variable against another for a chosen region and mode.

        Args:
            ax: Existing Matplotlib axes to draw on. When omitted, a new figure and axes are created and the figure is returned.
            axis_labels: Whether to label the x-axis with the time unit.
            legend: Whether to draw a legend (ignored for single-variable plots).
            title: Optional axes title.
            **kwargs: Additional options forwarded to Matplotlib's `plot`, plus recognised keys such as `type`, `region`, `mode`,
                `state_variables`, `labels`, and `label`.

        Returns:
            The created Matplotlib figure when `ax` was not supplied, otherwise
            `None`.

        Raises:
            ValueError: If a state-space plot is requested with fewer than two state variables, or the data shape is unsupported.
        """
        plot_type = kwargs.pop("type", "timeseries")
        if not ax:
            fig, ax = plt.subplots()
            return_fig = True
        else:
            return_fig = False

        if title:
            ax.set_title(title)

        if plot_type in {
            "statespace",
            "state-space",
            "phase",
            "phase_space",
            "trajectory",
        }:
            region = kwargs.pop("region", 0)
            mode = kwargs.pop("mode", 0)
            sv_labels = kwargs.pop("state_variables", None) or kwargs.pop("state_variables_labels", None)

            n_svar = self.data.shape[1] if len(self.data.shape) > 1 else 1
            if sv_labels:
                if isinstance(sv_labels, str):
                    sv_labels = [sv_labels]
                indices = [self._get_index_of_state_variable(s) for s in sv_labels]
            else:
                indices = list(range(min(2, n_svar)))
                sv_labels = (
                    self.labels_dimensions.get("State Variable", None) if isinstance(self.labels_dimensions, dict) else None
                )
                if sv_labels:
                    sv_labels = [sv_labels[i] for i in indices]

            if len(indices) < 2:
                raise ValueError("State-space plot requires at least two state variables")

            data = self.data
            if data.ndim == 4:
                x = data[:, indices[0], region, mode]
                y = data[:, indices[1], region, mode]
            elif data.ndim == 3:
                x = data[:, indices[0], region]
                y = data[:, indices[1], region]
            elif data.ndim == 2:
                x = data[:, indices[0]]
                y = data[:, indices[1]]
            else:
                raise ValueError("Unsupported data shape for state-space plot")
            ax.plot(x, y, **kwargs)

            if sv_labels and len(sv_labels) >= 2:
                ax.set_xlabel(str(sv_labels[0]))
                ax.set_ylabel(str(sv_labels[1]))
            else:
                ax.set_xlabel("x")
                ax.set_ylabel("y")

            if return_fig:
                plt.close()
                return fig
            return None

        n_svar = self.data.shape[1] if len(self.data.shape) > 1 else 1
        uses_modes = len(self.data.shape) > 3 and self.data.shape[3] > 1
        if uses_modes:
            logger.info("Plotting only first mode by default")

        if "labels" in kwargs.keys():
            labels = kwargs.pop("labels")
        else:
            labels = [
                (self.labels_dimensions["State Variable"][i] if "State Variable" in self.labels_dimensions else None)
                for i in range(n_svar)
            ]
        label = kwargs.pop("label", None)
        for i in range(n_svar):
            ax.plot(
                self.time,
                self.data[:, i, :, 0] if len(self.data.shape) > 1 else self.data,
                label=label or labels[i],
                **kwargs,
            )

        ax.set_xlabel(f"time [{self.units['time']}]")

        if n_svar == 1 and self.labels_dimensions:
            ylabel = (
                self.labels_dimensions.get("State Variable", ["X"])[0] if isinstance(self.labels_dimensions, dict) else "X"
            )
            ax.set_ylabel(ylabel)
            legend = False
        else:
            ax.set_ylabel("X")

        if axis_labels:  # ?
            ax.set_xlabel(self.units["time"])
        if legend and any(labels):
            ax.legend(loc="upper right", fontsize="smaller")
            handles, labels = ax.get_legend_handles_labels()
            unique = list(dict(zip(labels, handles, strict=True)).items())  # Keep only the last occurrence of each label
            ax.legend(
                [handle for _, handle in unique],
                [label for label, _ in unique],
                loc="upper right",
            )
        if return_fig:
            plt.close()
            return fig

    def animate(
        self,
        state=0,
        format="dots",
        interval=50,
        cmap="viridis",
        node_size=120,
        figsize=(10, 4),
    ):
        """Animate timeseries on a graph layout.

        Each node is a dot positioned by the graph layout; its color reflects the timeseries value of the selected state variable over time.

        Parameters
        ----------
        state : int or str
            State variable index or name to animate.
        format : str
            Animation format.  Currently only ``'dots'`` is supported.
        interval : int
            Milliseconds between frames.
        cmap : str
            Matplotlib colormap name.
        node_size : int
            Scatter point size.
        figsize : tuple
            Figure size ``(width, height)``.

        Returns:
        -------
        matplotlib.animation.FuncAnimation
            The animation object (render with ``HTML(ani.to_jshtml())`` in Jupyter, or ``ani.save(...)``).
        """
        graph = getattr(self, "graph", None)
        if graph is None:
            raise ValueError("No graph data attached.  Run with format='networkdynamics' to get graph positions.")
        pos = graph["positions"]
        adj = graph["adjacency"]

        # Resolve state index
        if isinstance(state, str):
            sv_list = list(self.labels_dimensions.get("State Variable", []))
            state = sv_list.index(state)

        # Data: (time, nodes) for selected state
        vals = self.data[:, state, :, 0]  # (T, N)
        vmin, vmax = float(vals.min()), float(vals.max())
        x, y = pos[:, 0], pos[:, 1]

        fig, (ax_graph, ax_ts) = plt.subplots(
            1,
            2,
            figsize=figsize,
            gridspec_kw={"width_ratios": [1, 1.2]},
        )

        # Draw edges
        for i in range(adj.shape[0]):
            for j in range(adj.shape[1]):
                if adj[i, j] != 0:
                    ax_graph.plot(
                        [x[i], x[j]],
                        [y[i], y[j]],
                        color="lightgray",
                        linewidth=0.5,
                        zorder=0,
                    )

        sc = ax_graph.scatter(
            x,
            y,
            c=vals[0],
            cmap=cmap,
            s=node_size,
            vmin=vmin,
            vmax=vmax,
            zorder=2,
            edgecolors="k",
            linewidths=0.5,
        )
        ax_graph.set_aspect("equal")
        ax_graph.set_title(f"t = {self.time[0]:.2f}")
        ax_graph.axis("off")
        fig.colorbar(sc, ax=ax_graph, shrink=0.7)

        # Time-series panel: all nodes
        n_nodes = vals.shape[1]
        cm = plt.get_cmap(cmap)
        norm = plt.Normalize(vmin=0, vmax=n_nodes - 1)
        lines = []
        for i in range(n_nodes):
            (ln,) = ax_ts.plot(
                [],
                [],
                color=cm(norm(i)),
                linewidth=0.5,
                alpha=0.6,
            )
            lines.append(ln)
        (avg_ln,) = ax_ts.plot([], [], color="k", linewidth=1.5, label="mean")
        ax_ts.set_xlim(self.time[0], self.time[-1])
        ax_ts.set_ylim(vmin - 0.05 * abs(vmax - vmin), vmax + 0.05 * abs(vmax - vmin))
        sv_labels = list(self.labels_dimensions.get("State Variable", []))
        sv_name = sv_labels[state] if state < len(sv_labels) else f"state {state}"
        ax_ts.set_xlabel("time")
        ax_ts.set_ylabel(sv_name)
        ax_ts.legend(loc="upper right", fontsize="small")
        fig.tight_layout()

        # Subsample for performance
        step = max(1, len(self.time) // 200)
        frames = list(range(0, len(self.time), step))

        def update(frame):
            """Render a single animation frame at the given time index."""
            sc.set_array(vals[frame])
            ax_graph.set_title(f"t = {self.time[frame]:.2f}")
            for i, ln in enumerate(lines):
                ln.set_data(self.time[: frame + 1], vals[: frame + 1, i])
            avg_ln.set_data(
                self.time[: frame + 1],
                vals[: frame + 1].mean(axis=1),
            )
            return [sc] + lines + [avg_ln]

        ani = FuncAnimation(
            fig,
            update,
            frames=frames,
            interval=interval,
            blit=False,
        )
        plt.close(fig)
        return ani

    def plot_eeg(
        self,
        VOI: str | None = None,
        mode: int = 0,
        spacing: float | None = None,
        normalize: bool = False,
        channel_labels: bool = True,
        ax=None,
        linewidth: float = 0.5,
        **kwargs,
    ):
        """Plot each region as a separate channel stacked vertically on a single axes (EEG-like representation).

        Parameters
        ----------
        VOI : str | None
            Variable of interest to plot. If None and multiple variables exist, the first one is used.
        mode : int
            Mode index to select.
        spacing : float | None
            Vertical spacing between channels. If None, computed from data (median std).
        normalize : bool
            If True, z-score each channel before plotting.
        channel_labels : bool
            If True, add region labels at the channel offsets on the y-axis.
        ax : matplotlib.axes.Axes | None
            Axes to plot on. If None, a new figure and axes are created.
        color : str
            Line color for all channels.
        linewidth : float
            Line width for plotted channels.
        **kwargs : dict
            Additional kwargs forwarded to matplotlib plot.

        Returns:
        -------
        matplotlib.figure.Figure | None
            Returns a figure if it creates one; otherwise None.
        """
        # Select variable of interest
        ts = self
        if self.data.shape[1] > 1:
            # Prefer requested VOI; otherwise use 'V' if present; else first
            if VOI is None:
                labels = list(self.variables_labels)
                if len(labels) == 0:
                    VOI = None
                elif "V" in labels:
                    VOI = "V"
                else:
                    VOI = labels[0]
            if VOI is not None:
                ts = self.get_state_variable(VOI)

        # Extract 2D array (time, regions) for the chosen mode
        X = ts.data[:, 0, :, mode]
        X = np.asarray(X)
        t = np.asarray(ts.time)

        # Optional normalization per channel
        if normalize:
            mu = X.mean(axis=0, keepdims=True)
            sigma = X.std(axis=0, keepdims=True)
            sigma[sigma == 0] = 1.0
            X = (X - mu) / sigma

        # Determine spacing
        if spacing is None:
            # Robust spacing based on median std or max abs if std is zero
            stds = np.std(X, axis=0)
            base = np.median(stds)
            if not np.isfinite(base) or base == 0:
                base = np.median(np.max(np.abs(X), axis=0))
            if not np.isfinite(base) or base == 0:
                base = 1.0
            spacing = 2.5 * float(base)

        # Determine number of regions and label characteristics (for layout)
        n_regions = X.shape[1]
        labels_array = self.space_labels
        labels_list = (
            [str(lbl) for lbl in labels_array]
            if labels_array is not None and len(labels_array) == n_regions
            else [str(i) for i in range(n_regions)]
        )
        max_label_len = max((len(lbl) for lbl in labels_list), default=1)

        # Prepare axes with adaptive figure size and left margin when creating a new figure
        created_fig = False
        if ax is None:
            # Height scales with number of channels; clamp between 4 and 20 inches
            per_channel_in = 0.22  # inches per channel
            height = min(20.0, max(4.0, per_channel_in * n_regions))
            width = 10.0
            fig, ax = plt.subplots(figsize=(width, height))
            # Left margin fraction scales with max label length; clamp sensibly
            left_frac = min(0.5, max(0.1, 0.006 * max_label_len))
            fig.subplots_adjust(left=left_frac)
            created_fig = True

        # Plot each region with vertical offset
        offsets = np.arange(n_regions) * spacing
        for i in range(n_regions):
            ax.plot(t, X[:, i] + offsets[i], linewidth=linewidth, **kwargs)

        # Configure axes
        ax.set_xlabel(f"time [{ts.time_unit}]")
        if channel_labels:
            ax.set_yticks(offsets)
            ax.set_yticklabels(labels_list)
            ax.tick_params(axis="y", labelsize=8)
        else:
            ax.set_yticks([])
            ax.set_yticklabels([])

        ax.set_xlim(t[0], t[-1])
        ax.set_title("EEG-like regional channels" + (f" — {VOI}" if VOI else ""))
        ax.grid(False)

        if created_fig:
            plt.close()
            return fig

    def cut_transient(self, start_time):
        """Drop the initial transient before a given time.

        Args:
            start_time: Time value; all samples strictly before it are removed.

        Returns:
            A new `TimeSeries` starting at the first sample at or after
            `start_time`.
        """
        start_index = jnp.searchsorted(self.time, start_time, side="left")

        # Avoid deepcopy to prevent JAX tracer leaks - manually construct new instance
        ts_cut = self.__class__(
            time=self.time[start_index:],
            data=self.data[start_index:],
            network=self.network,
            title=self.title,
            sample_period=self.sample_period,
            labels_dimensions=self.labels_dimensions,
            units=self.units,
        )
        return ts_cut

    def subset(self, start, end):
        """Restrict the time series to a `[start, end]` time window.

        Args:
            start: Start time of the window (inclusive).
            end: End time of the window (inclusive).

        Returns:
            A new `TimeSeries` covering only samples within the window.
        """
        start_index = np.searchsorted(self.time, start, side="left")
        end_index = np.searchsorted(self.time, end, side="right")

        ts_subset = deepcopy(self)
        ts_subset.time = self.time[start_index:end_index]
        ts_subset.data = self.data[start_index:end_index]
        return ts_subset

    def exclude_region(self, region):
        """Return a copy with one region removed.

        Args:
            region: The region to drop, given either as an integer index along the spatial axis or as a region label.

        Returns:
            A new `TimeSeries` without the specified region.
        """
        if isinstance(region, int):
            region_index = region
        else:
            region_index = self.get_region_index(region)
        data = np.delete(self.data, region_index, axis=2)
        labels_dimensions = deepcopy(self.labels_dimensions)
        if "Region" in labels_dimensions:
            labels_dimensions["Region"].remove(region)
        return self.duplicate(data=data, labels_dimensions=labels_dimensions)

    def calculate_frequency(self, state_variable=None, region=0, mode=0) -> float:
        """Calculate the dominant frequency of the time series data using FFT.

        Returns:
            float: Dominant frequency in Hz.
        """
        ts = self
        if ts.data.shape[1] > 1:
            ts = self.get_state_variable(state_variable)
        data = ts.data[:, 0, region, mode]
        if data.ndim != 1:
            raise ValueError("Data must be one-dimensional to calculate frequency.")
        if not hasattr(self, "time"):
            raise AttributeError("Time information is missing in the TimeSeries object.")

        sampling_interval = ts.sample_period_ms / 1000
        fft_result = np.fft.fft(data)
        fft_amplitude = np.abs(fft_result)  # Magnitude of the FFT
        fft_freqs = np.fft.fftfreq(len(data), d=sampling_interval)

        # Only consider positive frequencies
        positive_freqs = fft_freqs[fft_freqs >= 0]
        positive_amplitudes = fft_amplitude[fft_freqs >= 0]

        # Find the dominant frequency
        dominant_frequency = positive_freqs[np.argmax(positive_amplitudes)]

        return dominant_frequency

    def compute_normalised_average_power(self, VOI=None):
        """Compute normalized average power spectrum using FFT.

        Parameters
        ----------
        VOI : str, optional
            Variable of interest to analyze. Required if multiple state variables exist.

        Returns:
        -------
        frequency : ndarray
            Frequency values in Hz
        power : ndarray
            Normalized average power values
        """
        from scipy.fft import fft, fftfreq

        # Select variable of interest
        if len(self.labels_dimensions["State Variable"]) == 1:
            ts = self
        elif len(self.labels_dimensions["State Variable"]) > 1 and VOI:
            ts = self.get_state_variable(VOI)
        else:
            raise ValueError(f"select variable of interest (VOI) from {self.labels_dimensions['State Variable']}")

        # Get data and compute FFT
        data = ts.data
        dt = ts.sample_period_ms / 1000  # Convert to seconds
        n_samples = data.shape[0]

        # Compute FFT for positive frequencies only
        fft_result = fft(data, axis=0)
        fft_power = np.abs(fft_result) ** 2
        frequency = fftfreq(n_samples, d=dt)

        # Take only positive frequencies
        positive_mask = frequency >= 0
        frequency = frequency[positive_mask]
        fft_power = fft_power[positive_mask]

        # Average over regions and modes, normalize
        power = fft_power.mean(axis=(1, 2))  # Average over state vars and regions
        power = power / power.sum()  # Normalize

        return frequency, power

    def compute_dt(self):
        """Recompute `sample_period` from the mean spacing of the time axis.

        Prints a warning and updates `sample_period` in place when it disagrees with the mean of `diff(time)`.
        """
        dt = np.diff(self.time)
        mean_dt = np.mean(dt)
        if self.sample_period != mean_dt:
            logger.warning("Sample period does not match mean dt; setting sample period to mean dt.")
            self.sample_period = mean_dt

    def plot_power_spectrum(
        self,
        VOI=None,
        ROI="mean",
        mode=0,
        bands=None,
        colors=None,
        ax=None,
        label="simulation",
        **kwargs,
    ):
        """Plot the power spectrum with normalized average power computed via FFT.

        Parameters:
        - VOI: Variable of Interest, typically selecting subsets of data.
        - ROI: Region of Interest ("mean" or index).
        - mode: Mode index for selecting data.
        - bands: Dictionary of frequency bands to highlight.
        - colors: Custom colors for frequency bands.
        - ax: Matplotlib Axes object to plot on.
        - label: Label for the plot.
        - kwargs: Additional plotting arguments.

        Returns:
        - Matplotlib figure if ax is None, otherwise None.
        """
        from scipy.fft import fft, fftfreq

        # Extract data
        data = self.data if VOI is None else self.get_state_variable(VOI).data

        # Compute FFT
        dt = self.dt / 1000
        n_samples = data.shape[0]
        frequency = fftfreq(n_samples, d=dt)[: n_samples // 2]
        power = np.abs(fft(data, axis=0)[: n_samples // 2]) ** 2

        # Normalize power
        power /= power.sum(axis=0, keepdims=True)

        # Select mode and aggregate over ROI
        power = power[:, :, mode]
        power = power.mean(axis=2) if ROI == "mean" else power[:, ROI]

        # Set up the plot
        if ax is None:
            fig, ax = plt.subplots()
            return_fig = True
        else:
            return_fig = False

        for i in range(power.shape[1]):
            label = self.labels_dimensions["State Variable"][i]
            ax.plot(frequency, power[:, i], linewidth=1, label=label, **kwargs)
        ax.legend()
        ax.set_xlim([1, 150])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Normalized Power")
        ax.set_title("Power Spectrum")

        # Highlight frequency bands
        if bands is None:
            bands = {
                r"$\delta$": (1, 4),
                r"$\theta$": (4, 8),
                r"$\alpha$": (8, 12),
                r"$\beta$": (12, 30),
                r"$\gamma$": (30, 100),
            }
        if colors is None:
            colors = colormaps["viridis"](np.linspace(0, 1, len(bands)))

        ylim = ax.get_ylim()
        for i, (band, (start, end)) in enumerate(bands.items()):
            mid_point = 10 ** (np.log10(start) + (np.log10(end) - np.log10(start)) / 2)
            ax.axvspan(start, end, color=colors[i], alpha=0.1)
            ax.axvline(x=end, color=colors[i], linestyle="--")
            ax.text(
                mid_point,
                ylim[1] * 0.8,
                band,
                ha="center",
                va="top",
                color="k",
                fontsize=12,
                fontweight="bold",
            )

        if return_fig:
            plt.close()
            return fig

    def check_identity(self, other, select_state_variable=None):
        """Test whether this series' data matches another array or time series.

        Args:
            other: A NumPy array or another `TimeSeries` to compare against.
            select_state_variable: Optional state-variable label (or expression) to compare instead of the full data array.

        Returns:
            `True` if the flattened values are element-wise close (`atol=1e-8`), else `False`.
        """
        if isinstance(other, np.ndarray):
            data = other
        elif isinstance(other, TimeSeries):
            data = other.data

        return np.allclose(
            data.ravel(),
            (
                self.data.ravel()
                if select_state_variable is None
                else self.get_state_variable(select_state_variable).data.ravel()
            ),
            atol=1e-8,
        )

    def get_region_index(self, region_label):
        """Return the spatial-axis index of a region given its label.

        Args:
            region_label: The region label to look up.

        Returns:
            The integer index of the region within the `"Region"` labels.
        """
        return list(self.labels_dimensions["Region"]).index(region_label)

    def get_region(self, region_label):
        """Extract a single region by label.

        Args:
            region_label: The label of the region to keep.

        Returns:
            A new `TimeSeries` containing only the selected region.
        """
        region_index = self.get_region_index(region_label)
        roi_data = self.data[:, :, region_index : region_index + 1, :]

        subspace_labels_dimensions = deepcopy(self.labels_dimensions)
        subspace_labels_dimensions[self.labels_ordering[2]] = [region_label]

        return self.duplicate(data=roi_data, labels_dimensions=subspace_labels_dimensions)


class SimulationState(Pytree):
    """Bundled state passed to the integration backends for one simulation.

    Groups everything a backend needs to advance a run: the initial conditions, the `Network`, the integration step, the noise configuration, model parameters, stimulus, monitor settings, and the number of time steps.
    Registered as a JAX pytree so it can flow through `jit`/`vmap`; `nt` is kept static while the remaining fields are dynamic children.

    Args:
        initial_conditions: Initial state as a `TimeSeries` (history buffer).
        network: The `Network` (connectivity and coupling) to simulate.
        dt: Integration time step.
        noise: Noise configuration, including per-state-variable sigma.
        parameters: Model parameter pytree.
        stimulus: Stimulus specification applied during integration.
        monitor_parameters: Settings controlling recorded outputs.
        nt: Number of integration steps to run.
    """

    def __init__(
        self,
        initial_conditions: TimeSeries,
        network: Network,
        dt,
        noise,
        parameters,
        stimulus,
        monitor_parameters,
        nt,
    ):
        self.initial_conditions = initial_conditions
        self.network = network
        self.dt = dt
        self.noise = noise
        self.parameters = parameters
        self.stimulus = stimulus
        self.monitor_parameters = monitor_parameters
        self.nt = nt

    LEAVES: ClassVar[tuple[str, ...]] = (
        "initial_conditions",
        "network",
        "dt",
        "noise",
        "parameters",
        "stimulus",
        "monitor_parameters",
    )
    STATIC: ClassVar[tuple[str, ...]] = ("nt",)
    """``nt`` stays static so it is concrete where it sizes a scan or an ``arange`` under `jit`/`vmap`; everything else, the noise included, may be traced or batched."""

    def __repr__(self):
        """Return a string representation of the SimulationState object.

        Shows all fields in the pytree structure.
        """
        return format_pytree_as_string(self, "SimulationState", "", False, False)

    # ---------------- Convenience: noise sigma helpers ----------------
    @property
    def n_state_variables(self) -> int:
        """Number of state variables inferred from the initial conditions."""
        try:
            # initial_conditions: (H, S, R, M) or (T, S, R, M)
            return int(self.initial_conditions.data.shape[1])
        except Exception:
            return 0

    @property
    def state_variable_names(self):
        """State-variable names, falling back to positional indices as strings.

        Returns the `"State Variable"` labels from the initial conditions when they are present and match the number of state variables, otherwise a list of stringified indices.
        """
        ld = getattr(self.initial_conditions, "labels_dimensions", {}) or {}
        names = ld.get("State Variable", None)
        if names is not None and len(names) == self.n_state_variables:
            return names
        return [str(i) for i in range(self.n_state_variables)]

    def _ensure_noise_holder(self):
        if getattr(self, "noise", None) is None:
            # Lightweight holder with default seed and sigma_vec
            class _N:  # noqa: N801 - internal simple holder
                def __init__(self):
                    self.seed = 0
                    self.sigma_vec = None

            self.noise = _N()
        if getattr(self.noise, "sigma_vec", None) is None:
            import jax.numpy as jnp

            self.noise.sigma_vec = jnp.zeros((self.n_state_variables,), dtype=jnp.asarray(self.dt).dtype)
        return self.noise

    def get_state_variable_index(self, name_or_index) -> int:
        """Resolve a state variable to its integer index.

        Args:
            name_or_index: A state-variable name or an integer index. Integers are returned unchanged; unknown names fall back to `0`.

        Returns:
            The integer index of the state variable.
        """
        if isinstance(name_or_index, int):
            return int(name_or_index)
        names = self.state_variable_names
        try:
            return int(names.index(str(name_or_index)))
        except Exception:
            return 0

    def set_sigma_for(self, name_or_index, value):
        """Set the noise sigma for one state variable (or all at once).

        Rebuilds `noise.sigma_vec` rather than mutating it in place, so it is safe to call before `jit`/`vmap`.

        Args:
            name_or_index: The state variable to target, by name or index.
            value: A scalar sigma for the selected variable, or a list/tuple giving sigma for every state variable at once.

        Returns:
            `self`, to allow method chaining.

        Raises:
            ValueError: If a list/tuple `value` does not match the number of state variables.
        """
        import jax.numpy as jnp

        idx = self.get_state_variable_index(name_or_index)
        noise = self._ensure_noise_holder()
        # Rebuild sigma_vec to avoid in-place mutation issues
        sv = jnp.zeros((self.n_state_variables,), dtype=jnp.asarray(self.dt).dtype)
        if isinstance(value, (list, tuple)):
            # Allow list to set all values directly
            arr = jnp.asarray(value, dtype=sv.dtype)
            if arr.shape[0] != sv.shape[0]:
                raise ValueError("Length of sigma list must match number of state variables")
            sv = arr
        else:
            sv = sv.at[idx].set(jnp.asarray(value, dtype=sv.dtype))
        noise.sigma_vec = sv
        return self

    def set_sigma_many(self, mapping: dict):
        """Set multiple sigma values using a dict: { 'V': 0.02, 'W': 0.0 }."""
        import jax.numpy as jnp

        noise = self._ensure_noise_holder()
        sv = jnp.zeros((self.n_state_variables,), dtype=jnp.asarray(self.dt).dtype)
        for k, v in (mapping or {}).items():
            idx = self.get_state_variable_index(k)
            sv = sv.at[idx].set(jnp.asarray(v, dtype=sv.dtype))
        noise.sigma_vec = sv
        return self

    class _NoiseSetter:
        def __init__(self, state, index):
            self._state = state
            self._index = int(index)

        @property
        def sigma(self):
            n = self._state._ensure_noise_holder()
            import numpy as _np

            sv = _np.asarray(n.sigma_vec) if getattr(n, "sigma_vec", None) is not None else None
            if sv is None:
                return 0.0
            return float(sv[self._index])

        @sigma.setter
        def sigma(self, value):
            self._state.set_sigma_for(self._index, value)

    class _StateVarProxy:
        def __init__(self, state, index):
            self._state = state
            self._index = int(index)
            self.noise = SimulationState._NoiseSetter(state, index)

    class _StateVariablesProxy:
        def __init__(self, state):
            self._state = state
            self._names = state.state_variable_names

        def __getattr__(self, name):
            idx = self._state.get_state_variable_index(name)
            return SimulationState._StateVarProxy(self._state, idx)

        def __getitem__(self, key):
            idx = self._state.get_state_variable_index(key)
            return SimulationState._StateVarProxy(self._state, idx)

    @property
    def state_variables(self):
        """Ergonomic proxy: state.state_variables.V.noise.sigma = 0.02.

        This updates state.noise.sigma_vec appropriately. Safe to use before jit/vmap.
        """
        return SimulationState._StateVariablesProxy(self)

    def convert_dtype(self, target_dtype=jnp.float32):
        """Convert the dtype of the parameter pytree.

        Useful for converting between 32 and 64 bit types.

        Parameters
        ----------
        pytree : pytree
            The parameter tree whose dtype needs to be converted.
        target_dtype : jnp.dtype, optional
            The target dtype to convert to. Defaults to jnp.float32.

        Returns:
        -------
        converted_pytree : pytree
            The parameter tree with converted dtype.

        Notes:
        -----
        This method recursively traverses the pytree structure and converts all leaf nodes to the specified target dtype.
        It preserves the overall structure of the pytree while changing the dtype of its elements.
        """

        def get_int_dtype(float_dtype):
            """Return the integer dtype paired with the given float dtype."""
            return jnp.int32 if float_dtype == jnp.float32 else jnp.int64

        int_dtype = get_int_dtype(target_dtype)

        def convert_leaf(x):
            """Cast a single pytree leaf to the target float or integer dtype."""
            if isinstance(x, (jax.Array, np.ndarray)):
                if np.issubdtype(x.dtype, np.integer):
                    return jnp.array(x, dtype=int_dtype)
                if np.issubdtype(x.dtype, np.inexact):
                    return jnp.array(x, dtype=target_dtype)
                return x
            elif isinstance(x, float):
                return jnp.array(x, dtype=target_dtype)
            elif isinstance(x, int):
                return x
            else:
                return x  # Keep other types unchanged

        return jax.tree_util.tree_map(convert_leaf, self)

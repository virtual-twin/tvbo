"""The containers of a sweep's parts, slices or pinned cells, gathered into the one container a whole run would have written."""

import os
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import xarray as xr

from tvbo.run.results.container import SHARE
from tvbo.run.results.grid import nearest_index
from tvbo.run.results.io import write_container
from tvbo.run.results.padding import cell_extents, recorded_extents
from tvbo.specify.units.declared import experiment_units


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


def _one_value_per_point(values, declared=()):
    """*values* with those that differ by no more than rounding, 16 times the precision of their type, set to one of them: jobs on different processors can compute one swept value to a different last bit, which would split its row of the grid in two.

    A value within that precision of its nearest *declared* one, relative to the largest declared, takes the declared value, since a point near zero of an axis that crosses it carries the rounding of the axis's ends. Any others that agree to that precision relative to themselves take the smallest of them.
    """
    values, declared = np.asarray(values), np.asarray(declared)
    if values.dtype.kind != "f":
        return values
    if declared.size and declared.dtype.kind in "iuf":
        nearest = declared[nearest_index(values, declared)]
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


def _recorded_commands(container: str) -> list[str]:
    """The commands the sidecar of *container* records for its run, none when it has no sidecar.

    Raises:
        ValueError: The sidecar cannot be read, does not parse or is not the mapping a run writes; it names the sidecar.
    """
    import yaml

    from tvbo.specify.sources.yaml_loader import read_recorded

    sidecar = Path(container).with_suffix(".yaml")
    if not sidecar.exists():
        return []
    try:
        activities = ((read_recorded(sidecar) or {}).get("provenance") or {}).get("activities") or []
        return [str(activity.get("command") or "") for activity in activities]
    except (AttributeError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"the record in {sidecar} cannot be read: {exc}") from exc


def _recorded_pins(container: str) -> dict[str, float]:
    """Every ``--pin`` assignment in the command the sidecar of *container* records for its run, but those whose value its own parts do not share (:data:`tvbo.run.provenance.VARIED`), which are axes it holds; empty when it records none.

    Raises:
        ValueError: The sidecar cannot be read (:func:`_recorded_commands`), the command it records does not parse, or it pins a parameter at a value that is not a number; it names the container.
    """
    import shlex

    from tvbo.run.provenance import VARIED

    try:
        words = [w for command in _recorded_commands(container) for w in shlex.split(command)]
        assignments = [w.removeprefix("--pin=") for w in words if w.startswith("--pin=")]
        assignments += [nxt for word, nxt in zip(words, words[1:], strict=False) if word == "--pin"]
        return {p: float(v) for p, _, v in (a.rpartition("=") for a in assignments) if v != VARIED}
    except ValueError as exc:
        raise ValueError(f"the command recorded for {container!r} gives no readable --pin: {exc}") from exc


def _share(path: str, ds) -> tuple[int, int, int]:
    """The share of its sweep the shard *ds* at *path* took and the number of cells of the whole sweep (:data:`tvbo.run.results.container.SHARE`). A shard written before its container stated them is read by the ``--shard i/N`` of its recorded command, which gives no number of cells: 0.

    Raises:
        ValueError: Neither the container nor its record names a share.
    """
    from tvbo.run.provenance import SHARD

    if all(name in ds.attrs for name in SHARE):
        return tuple(int(ds.attrs[name]) for name in SHARE)
    found = next(filter(None, map(SHARD.search, _recorded_commands(path))), None)
    if found is None:
        raise ValueError(
            f"the shard {path!r} names no share of its sweep, neither in its container nor as --shard i/N in its record; a sweep that pairs its axes (mode: zip) is gathered by the shares."
        )
    return int(found[1]), int(found[2]), 0


def _sweep_positions(paths: list[str], datasets: list, point_dim: str, n_declared: int) -> list[int]:
    """The position in the whole sweep of every cell of the shards *datasets* at *paths*, in the order they hold them: share ``i/N`` of a sweep holds its cells ``i``, ``i + N``, … (:func:`tvbo.generate.backends.tvboptim.callbacks.sweep_slice`).

    The number of cells of the whole sweep is the one the shards state (:func:`_share`), else *n_declared*, the one its axes declare, 0 where they are sized at run time. Where neither tells, a lost last share goes unnoticed.

    Raises:
        ValueError: A shard names no share, or the shares are not those of one whole sweep.
    """
    shares = [_share(path, ds) for path, ds in zip(paths, datasets, strict=True)]
    positions = [i + n * k for (i, n, _), ds in zip(shares, datasets, strict=True) for k in range(ds.sizes[point_dim])]
    n_cells = max(cells for _, _, cells in shares) or n_declared or len(positions)
    if len({n for _, n, _ in shares}) > 1 or sorted(positions) != list(range(n_cells)):
        missing = sorted(set(range(n_cells)) - set(positions))
        raise ValueError(
            f"the shards under {os.path.dirname(paths[0])!r} are not one whole sweep of {n_cells} points: they hold {len(positions)}, as the shares {sorted({f'{i}/{n}' for i, n, _ in shares})}, without the points {missing}."
        )
    return positions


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

    Each table is one sweep-wide axis table, not per-part data, so joining parts would repeat it once per part; every part must carry the same one.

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
    return [ds.drop_vars(names) for ds in datasets] if names else datasets, tables


def _on_grid_axes(tables: dict) -> dict:
    """The axis *tables* of flat points on the dimensions of their grid: a table's own ``<axis>__point``, which keeps it clear of the flat points' coordinate ``<axis>``, is the dimension ``<axis>`` there."""
    return {
        k: da.rename({d: str(d)[: -len("__point")] for d in da.dims if str(d).endswith("__point")}) for k, da in tables.items()
    }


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

    The cells of an exploration whose every cell is a whole run (*whole_run*, the parameters of its axes) are pinned on exactly those axes, each named in the grid by the name its axis states (*names*, by parameter) before anything below reads it, each holding the whole run, and are joined by :func:`_pad_whole_runs`; any other cells must agree on every axis they hold. Cells timed on different machine classes are all kept, the timing record naming each cell's machine over the pinned axes (:func:`tvbo.specify.sources.machines.with_cell_machines`).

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
    from tvbo.specify.sources.machines import with_cell_machines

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
    """*datasets*, the cells at *paths*, with the machine each one's timing record names taken off it where they name more than one class, and those machines, none where they name one class or none (:func:`tvbo.specify.sources.machines.machines_apart`).

    Raises:
        ValueError: A cell is itself a gather of cells timed on different classes, whose machines it names along axes this gather does not lay its cells on; it names the cell.
    """
    from tvbo.specify.sources.labelled import CELL_MACHINE
    from tvbo.specify.sources.machines import machines_apart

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

    from tvbo.specify.sources.machines import joined_attrs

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

    Whole runs differ where a run decides its own length: a history a wall-time budget cut short, a stop only some fits reached. An axis the cells hold at different labels is joined on its labels, or on its positions where no cell labels it, and padded with NaN, and what each cell holds is recorded on the grid (:func:`recorded_extents`), so a reference that selects one cell reads back, label by label, what the cell wrote, and a reference that reaches padding, labels some of its cells do not hold or an output some of them never wrote, is refused (:func:`tvbo.specify.sources.cells.trim_to_cell`). Each fanned axis is marked ``each_cell: run`` (:data:`tvbo.specify.sources.labelled.WHOLE_RUN_AXIS`), so a reference selects its cells by exact value.

    A free parameter that some cells fit as one value and others per node is laid on the nodes in every cell (:func:`_free_parameters_on_shared_axes`).

    Raises:
        ValueError: A variable is stored on different axes in different cells, or one cell labels an axis that another holds by position; each names the two cells.
    """
    from tvbo.specify.sources.labelled import WHOLE_RUN_AXIS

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


def _timed_on_one_machine(paths: list[str], datasets: list) -> None:
    """Refuse, naming both, shards of one gather whose timing records name different machine classes (:func:`tvbo.run.analysis.mapping.one_machine`): a shard's record is not concatenated, so the gather keeps the first shard's, which would stand for a sweep timed on two."""
    from tvbo.run.analysis.mapping import one_machine
    from tvbo.specify.sources.machines import machine_of

    one_machine(
        f"gathering {os.path.dirname(paths[0])!r}",
        {
            f"shard {path!r}": next((v for v in ds.data_vars.values() if machine_of(v) is not None), None)
            for path, ds in zip(paths, datasets, strict=True)
        },
        "one gathered record names one machine, so every shard of a sweep is timed on one machine class.",
    )


def _gather_shards(paths: list[str], point_dim: str, axes: dict[str, tuple], paired: bool = False):
    """The shards at *paths* concatenated along their flat *point_dim* and pivoted by parameter value into the grid of *axes*, the declared values of each swept parameter in the order the exploration declares them (:func:`_one_value_per_point`, :func:`_pivot_points`), with the sweep-wide ``axis_points__*`` tables carried past the concatenation.

    The points of a sweep that pairs several axes (*paired*) are no grid: they stay on *point_dim*, in the order of the whole sweep (:func:`_sweep_positions`), and may repeat.

    Raises:
        ValueError: Shards disagree on an axis table, two of them hold the same point of a grid, or those of a paired sweep are not the whole of it.
    """
    datasets, tables = _lift_axis_tables(paths, [xr.open_dataset(p, engine="h5netcdf") for p in paths], "shard")
    _timed_on_one_machine(paths, datasets)
    # Only what varies by point is concatenated; the first shard's base run is kept, as a run of the whole sweep keeps one, since shards on other nodes can differ from it in the last bit.
    combined = xr.concat(datasets, dim=point_dim, data_vars="minimal", coords="minimal", compat="override")
    coord_names = [c for c in combined.coords if point_dim in combined[c].dims and c != point_dim]
    combined = combined.assign_coords(
        {c: combined[c].copy(data=_one_value_per_point(combined[c].values, axes.get(c, ()))) for c in coord_names}
    )
    if paired and len(coord_names) > 1:
        positions = _sweep_positions(paths, datasets, point_dim, max(map(len, axes.values()), default=0))
        return combined.isel({point_dim: np.argsort(positions)}).assign(tables)
    points = list(zip(*(combined[c].values.tolist() for c in coord_names), strict=True))
    repeated = sorted(point for point, held in Counter(points).items() if held > 1)
    if repeated:
        raise ValueError(
            f"{len(repeated)} point(s) of the sweep are held by more than one shard under {os.path.dirname(paths[0])!r}, the first at {dict(zip(coord_names, repeated[0], strict=True))}; the shards are not one run's."
        )
    return _pivot_points(combined, point_dim, axes).assign(_on_grid_axes(tables))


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
    paired: bool = False,
):
    """Gather the parts an HPC run wrote, shards or pinned cells, into one keyed ``ExperimentResult`` artifact.

    Follows the same on-disk shape as a :class:`~tvbo.specify.datamodel.Network`: one HDF5 file (``<stem>.h5``) holding the data, plus a YAML sidecar (``<stem>.yaml``) carrying the frozen, fully-overridden experiment spec — so the result is self-describing, provenance-complete and reproducible without any extra flags.

    A part is placed by what it holds, never by where its file sits. A shard (``tvbo run --shard``) is the same ``<prefix>_result.h5`` Dataset with a flat, self-describing ``point`` dimension (see :meth:`ExperimentResult.save`); shards are concatenated along it and pivoted by parameter value into the full rectangular grid, or kept as the list of points where the sweep pairs its axes (*paired*). A pinned cell (``tvbo run --pin``, or ``RunOptions(pins=...)``) records each axis it was pinned on as a scalar coordinate; cells are joined on those axes (:func:`_stack_pinned_cells`). Either way the result is one standard xarray ``Dataset`` that opens with a plain ``xarray.open_dataset("<stem>.h5")``.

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
        paired: whether the sweep pairs its axes (``mode: zip``, :func:`tvbo.run.axes.pairs_axes`), so its shards are gathered into the list of its points and not into a grid.

    Returns:
        List of written paths: ``<stem>.h5``, then ``<stem>.yaml`` when *recipe* is given. What *recipe* writes beside it, such as the frozen network, is not listed.

    Raises:
        FileNotFoundError: No part matches *pattern*, or a part named does not exist.
        ValueError: The parts mix shards with other runs, pinned cells come without *axes*, or the parts are not one whole sweep (a missing, repeated or foreign part, named).
    """
    import yaml

    from tvbo.specify.sources.yaml_loader import SAFE_LOADER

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
        _gather_shards(paths, point_dim, axes() if axes else {}, paired)
        if all(sharded)
        else _stack_pinned_cells(paths, axes(), whole_run, names)
    )
    for of_one_part in ("is_shard", *SHARE):
        grid.attrs.pop(of_one_part, None)
    grid.attrs["tvbo_class"] = "tvbo:ExperimentResult"
    grid.attrs["gathered_parts"] = len(paths)  # marks the containers below as its inputs
    os.makedirs(out_dir, exist_ok=True)
    recorded = None if recipe is None else recipe(out_dir)
    if recorded is not None:
        grid.attrs["sidecar_file"] = f"{stem}.yaml"
    write_container(grid, h5_path, compress, experiment_units(yaml.load(recorded or "{}", SAFE_LOADER)))
    written = [h5_path]

    if recorded is not None:
        yaml_path = os.path.join(out_dir, f"{stem}.yaml")
        Path(yaml_path).write_text(recorded, encoding="utf-8")
        written.append(yaml_path)
    return written

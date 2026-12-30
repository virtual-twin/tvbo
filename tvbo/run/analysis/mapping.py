"""An analysis computed for each entry of the axes it maps over."""

from __future__ import annotations

import functools
import itertools
import logging
import numbers
import os
import sys
from collections.abc import Mapping

from tvbo.generate.printing.expressions import EXPRESSION_NAMESPACES, dims_and_values, lowered, parsed
from tvbo.run.analysis.container import as_dataset
from tvbo.run.analysis.declared import mapped_axes, skipped_axes
from tvbo.specify.elaboration.analyses import analysis_name
from tvbo.specify.records import as_list, is_int, slot_of
from tvbo.specify.sources.arguments import padded_to_longest
from tvbo.specify.sources.cells import trim_to_cell
from tvbo.specify.sources.labelled import index_bare_axes
from tvbo.specify.sources.machines import joined_attrs, machine_of, machines_apart, one_class, with_cell_machines

logger = logging.getLogger(__name__)


def per_entry(analysis, invoke, kwargs: dict, mapped: list):
    """*invoke* called once per cell of the axes *mapped*, every combination of their entries, on the arguments :func:`entries` cuts for that cell, the results stacked along *mapped* in the order named (:func:`_stacked_results`); an axis no argument labels stays unlabelled."""
    calls, labels, unlabelled = entries(analysis, kwargs, mapped)
    results = [invoke(**call) for call in calls]
    return {key: value.drop_vars(unlabelled) for key, value in _stacked_results(analysis, results, labels).items()}


def entries(analysis, kwargs: dict, mapped: list) -> tuple:
    """``(calls, labels, unlabelled)``: the arguments *kwargs* of *analysis* at each cell of the axes *mapped*, every combination of their entries, each argument taken at that cell along the mapped axes it carries and whole along every other, cut as the cell is reached; the labels of each mapped axis, its size where no argument labels it; and the mapped axes no argument labels. With no axis *mapped* the one call takes *kwargs* as they are.

    The arguments that carry one axis must label it alike, or hold as many entries along it where none labels it, since their entries are paired by position along it (:func:`axis_carriers`); arguments laid out by label first (``join``) satisfy that. An argument read from a container whose cells were padded onto one grid reaches each call trimmed to what its cell holds, its padding along the axes the analysis's function skips it along left as NaN (:func:`_cut`), and timing records of different machine classes are refused across the arguments of one call (:func:`arguments_on_one_machine`).
    """
    carriers = axis_carriers(analysis, kwargs, mapped)
    firsts = {d: next(iter(carriers[d].values())) for d in mapped}
    skipped = skipped_axes(analysis)

    def at(cell):
        cut = {
            k: _cut(v, entry, skipped) if (entry := {d: i for d, i in cell.items() if k in carriers[d]}) else v
            for k, v in kwargs.items()
        }
        labels = {d: firsts[d][d].values[i] if d in firsts[d].coords else i for d, i in cell.items()}
        arguments_on_one_machine(analysis, cut, f" at {', '.join(f'{d} = {label}' for d, label in labels.items())}")
        return cut

    sizes = [range(firsts[d].sizes[d]) for d in mapped]
    calls = (at(dict(zip(mapped, cell, strict=True))) for cell in itertools.product(*sizes))
    labels = {d: firsts[d][d].values if d in firsts[d].coords else size for d, size in zip(mapped, sizes, strict=True)}
    return calls, labels, [d for d in mapped if d not in firsts[d].coords]


def _cut(value, entry: Mapping, skipped: list):
    """*value* at the cell *entry* gives its position on (``{axis: index}``), trimmed to what that cell holds where its container padded its cells onto one grid, its padding along the axes *skipped* left as NaN, and a timing record whose cells name their machines read on that cell's (:func:`tvbo.specify.sources.cells.trim_to_cell`), the coordinates the cut leaves scalar dropped. An axis without labels is cut at its positions, its labels as a selection reads them (:func:`tvbo.specify.sources.labelled.index_bare_axes`), so a cell of it that never wrote *value* is found by the record that names it so."""
    value = index_bare_axes(value, entry)
    scalar = [name for name, coord in value.coords.items() if coord.dims and set(coord.dims) <= set(entry)]
    return trim_to_cell(value.isel(entry), skipped=skipped).drop_vars(scalar, errors="ignore")


def axis_carriers(analysis, kwargs: dict, dims: list) -> dict:
    """``{dim: {argument: array}}``, the arguments carrying each of the mapped axes *dims*. Refused, naming the analysis: an axis no argument carries, and one the arguments do not label alike (:func:`tvbo.specify.elaboration.axis_labels.labels_agree`), since their entries would be paired by position."""
    from tvbo.specify.elaboration.axis_labels import labels_agree

    name = analysis_name(analysis)
    out = {dim: {k: v for k, v in kwargs.items() if dim in dims_and_values(v)[0]} for dim in dims}
    missing = [dim for dim in dims if not out[dim]]
    if missing:
        raise ValueError(
            f"analysis {name!r}: `apply_on_dimension: {', '.join(missing)}` names {'an axis' if len(missing) == 1 else 'axes'} no argument carries "
            f"(they carry {sorted({d for v in kwargs.values() for d in dims_and_values(v)[0]})}). A mapped axis must exist on at least one input."
        )
    for dim, carriers in out.items():
        if not labels_agree(carriers.values(), dim):
            raise ValueError(
                f"analysis {name!r}: the arguments {sorted(carriers)} carry `apply_on_dimension: {dim}` with different labels or lengths, so their entries would be paired by position. Lay them out on one set of labels with `join` first."
            )
    return out


class Overlay:
    """An analysis read through *overrides*: a slot they name reads from them, every other slot from the analysis, for one cell of a sweep over curated functions (:func:`_curated_cells`), one step of a ``procedure`` or an ``environment`` located."""

    def __init__(self, analysis, **overrides):
        self._analysis, self._overrides = analysis, overrides

    def __getattr__(self, key):
        return self._overrides[key] if key in self._overrides else slot_of(self._analysis, key)


def _stacked_results(analysis, results: list, axes: Mapping):
    """One renderer result per cell of the product of *axes* (``{dim: labels}``, the last axis varying fastest), as a mapping of each output to its array, which leads with those axes, each labelled by its labels.

    Each result is first read as the container would store it (:func:`as_dataset`, with the analysis's declared ``dims`` minus *axes*), so a mapping, a table, a labelled array and a bare one are stacked alike, keyed as they would be stored. The outputs are handed back by name rather than as one ``Dataset``, which could not hold an output beside an axis of its name, such as a test's ``statistic`` mapped over the ``statistic`` a sweep of reductions lies on; the container keeps the two apart as ``observation__statistic`` and ``statistic``.
    """
    name = analysis_name(analysis)
    dims = [str(d) for d in as_list(slot_of(analysis, "dims")) if str(d) not in axes]
    stacked = product_grid([as_dataset(name, produced, dims) for produced in results], axes, f"analysis {name!r}")
    return {str(key)[len("observation__") :]: stacked[key] for key in stacked.data_vars}


def product_grid(cells: list, axes: Mapping, where: str):
    """*cells*, datasets that are the results of one computation at each cell of the product of *axes* (``{dim: labels}``, the last axis varying fastest), as one grid that leads with *axes*, each labelled by its labels in the order given: padded (:func:`padded_cells`), joined by label along any axis they label, keeping the attributes every cell gives alike (:func:`tvbo.specify.sources.machines.joined_attrs`), a coordinate they give different values kept along the axes of *axes* it differs along, and recording what each cell held (:func:`tvbo.run.results.padding.recorded_extents`).

    *cells* is emptied once they are padded, so the grid holds each cell only until it is joined, at its peak about twice the grid.
    """
    import xarray as xr

    from tvbo.run.results.padding import recorded_extents

    padded, extents, machines = padded_cells(cells, list(axes), list(itertools.product(*axes.values())), where)
    cells.clear()
    for dim, labels in reversed(list(axes.items())):
        index = xr.DataArray(list(labels), dims=dim, name=dim)
        padded = [
            xr.concat(padded[i : i + len(index)], dim=index, join="outer", combine_attrs=joined_attrs)
            for i in range(0, len(padded), len(index))
        ]
    (grid,) = padded
    positions = _grid_positions({dim: len(labels) for dim, labels in axes.items()})
    return with_cell_machines(recorded_extents(grid, extents, positions), machines, positions)


def _grid_positions(sizes: Mapping) -> list[dict]:
    """The position (``{axis: index}``) of each cell of the grid of *sizes* (``{axis: length}``), the last axis varying fastest."""
    return [dict(zip(sizes, point, strict=True)) for point in itertools.product(*(range(n) for n in sizes.values()))]


BY_POSITION = "by_position_on"
"""The attribute :func:`padded_cells` gives the labels of an axis it lays out by position, naming the dim (``<axis>_index``) they lie along, by which :func:`on_own_labels` puts a cell back on its labels."""


def padded_cells(cells: list, dims: list, points: list[tuple], where: str) -> tuple:
    """``(padded, extents, machines)``: *cells*, datasets that are the results of one computation at different settings, padded as :func:`padded_to_longest` pads them once the records of their own padding are taken off, what each held before, those records included (:func:`tvbo.run.results.padding.cell_extents`), and the machine each one's timing record names where they name more than one class, taken off the record (:func:`tvbo.specify.sources.machines.machines_apart`), for the grid they are joined into to record (:func:`tvbo.run.results.padding.recorded_extents`, :func:`tvbo.specify.sources.machines.with_cell_machines`), so a result computed per cell from timings of different machines is not attributed to the first cell's.

    An axis they all label with floating-point numbers that differ as sets from cell to cell is a grid each cell samples at its own setting, such as the frequencies of spectra swept over their sampling rate. It is laid out by position on the axis ``<axis>_index``, padded the same way, and its labels stay the coordinate ``<axis>`` along it, marked :data:`BY_POSITION`, so the cells take the room of their own values and never of the union of their labels, and a selection on ``<axis>`` reads the labels of the cell it is made in.
    """
    import numpy as np

    from tvbo.run.results.padding import cell_extents

    axes = list(dict.fromkeys(d for o in cells for d in o.dims))
    grids = [d for d in axes if all(o[d].dtype.kind == "f" for o in cells if d in o.coords)]
    unlike = [
        d
        for d in grids
        if all(d in o.coords for o in cells if d in o.dims)
        and len({np.unique(o[d].values).tobytes() for o in cells if d in o.dims}) > 1
    ]
    clash = sorted({f"{d}_index" for d in unlike} & {str(n) for o in cells for n in (*o.dims, *o.coords)})
    if clash:
        raise ValueError(
            f"{where}: lays its cells' {', '.join(repr(c.removesuffix('_index')) for c in clash)} out by position on {', '.join(map(repr, clash))}, a name a cell already holds; rename it."
        )
    cells = [o.swap_dims({d: f"{d}_index" for d in unlike if d in o.dims}) for o in cells]
    cells = [
        o.assign_coords({d: o[d].assign_attrs({BY_POSITION: f"{d}_index"}) for d in unlike if d in o.coords}) for o in cells
    ]
    cells = [o.copy() for o in cells]
    machines = machines_apart([list(o.data_vars.values()) for o in cells])
    cells, extents = cell_extents(cells)
    return padded_to_longest(cells, dims, points, where), extents, machines


def on_own_labels(cell):
    """*cell*, read out of a grid :func:`padded_cells` laid out, with each axis it laid out by position (the labels it marked :data:`BY_POSITION`) back on its labels and the padding at its end dropped, as the cell was computed."""
    import numpy as np

    for labels in [str(c) for c in cell.coords if BY_POSITION in cell[c].attrs]:
        index = cell[labels].attrs[BY_POSITION]
        cell = cell.isel({index: ~np.isnan(cell[labels].values)}).swap_dims({index: labels})
        del cell[labels].attrs[BY_POSITION]
    return cell


def expression_fn(analysis, names, constants, fmt="jax", dims=None):
    """Compile the declared ``equation:`` into a function of *names*, for backend *fmt*, with each ``(name, value)`` of *constants* bound in as its number: ``(function, printed source, parsed expression)``.

    The RHS is parsed against the same vocabulary a streaming reducer uses — tvbo's array functions plus one symbol per declared argument — and printed by the *fmt* printer (:func:`lowered`), so the one declaration lowers to whichever backend renders it. Nothing about the analysis is hard-coded here; the recipe is the data. *dims* gives the axes each argument carries as the expression reads it, so an axis argument may be a name (``median(x, time)``), and operands are combined by those names (:func:`tvbo.specify.elaboration.axis_pairing.broadcast_by_name`); an argument it does not name is a scalar.
    """
    name = analysis_name(analysis)
    rhs = slot_of(slot_of(analysis, "equation"), "rhs")
    if rhs is None:
        raise ValueError(f"analysis {name!r}: `equation:` needs an `rhs`.")
    if str(fmt) not in EXPRESSION_NAMESPACES:
        raise ValueError(
            f"analysis {name!r}: no expression namespace registered for {fmt!r} "
            f"(known: {sorted(EXPRESSION_NAMESPACES)}). Register the printer's module "
            "bindings alongside it, or render the analysis on a backend that is."
        )
    axes = tuple((key, tuple(value)) for key, value in (dims or {}).items())
    try:
        return lowered(str(rhs), tuple(names), str(fmt), tuple(constants), axes)
    except ValueError as error:
        raise ValueError(f"analysis {name!r}: {error}") from None


@functools.lru_cache(maxsize=256)
def _fixed_positions(rhs: str, symbols: tuple[str, ...], floats: frozenset[str]) -> dict:
    """Each of the arguments *floats* that stands where the generated code of *rhs* needs a fixed value, to the type it takes there and the primitive it stands in (:func:`tvbo.specify.elaboration.axis_calls.fixed_arguments`), *rhs* parsed over *symbols*."""
    from tvbo.specify.elaboration.axis_calls import fixed_arguments

    return fixed_arguments(parsed(rhs, symbols), floats)


def fixed_floats(analysis, kwargs, floats: dict) -> dict:
    """Each 0-d float argument of *floats* (name to value) that stands where the generated code of the equation of *analysis* needs a fixed value (:func:`_fixed_positions`), as the integer that position takes, its value being whole, or as its float.

    Raises:
        ValueError: An argument stands where an integer is needed and its value is no whole number, naming it and the primitive.
    """
    if not floats:
        return {}
    symbols = tuple(sorted({*kwargs, *(str(d) for v in kwargs.values() for d in dims_and_values(v)[0])}))
    fixed = _fixed_positions(str(slot_of(slot_of(analysis, "equation"), "rhs")), symbols, frozenset(floats))
    bound = {}
    for key, (kind, primitive) in fixed.items():
        value = float(floats[key])
        if kind is int and not value.is_integer():
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: argument {key!r} is {value!r}, and it stands where `{primitive}` takes an integer fixed when the code is generated, a length, count, position or flag; give a whole number."
            )
        bound[key] = int(value) if kind is int else value
    return bound


@functools.lru_cache(maxsize=256)
def _jitted(fn, in_axes: tuple):
    """*fn* under ``jax.jit``, mapped over every mapped axis (:func:`_vmapped`): one wrapper per function and mapping, so its compiled executable is reused by every call with the same shapes. Bounded, since each entry holds its executables for as long as it is cached."""
    import jax

    return jax.jit(_vmapped(fn, in_axes))


def _vmapped(fn, in_axes: tuple):
    """*fn* under one ``jax.vmap`` per entry of *in_axes*, the first outermost, each entry the ``in_axes`` of one mapped axis: ``0`` for an argument that carries it, leading the axes it has left there, and ``None`` for one that lacks it, which is broadcast rather than copied."""
    import jax

    for axes in reversed(in_axes):
        fn = jax.vmap(fn, in_axes=axes)
    return fn


def held(value, mapped) -> tuple:
    """The axes the argument *value* carries beside the *mapped* ones, in its own order: the axes it holds as the expression reads it (:func:`mapped_first`)."""
    return tuple(d for d in dims_and_values(value)[0] if d not in mapped)


def labelled_axes(kwargs, names, mapped) -> dict:
    """Each argument's axes as the expression reads them (:func:`held`), each labelled by the argument's own coordinate values, :class:`tvbo.specify.elaboration.axis_labels.Unlabelled` where the argument carries none; none for a scalar, and unknown for a bare array."""
    import numpy as np

    from tvbo.specify.elaboration.axis_labels import Unlabelled

    def labels(value, d):
        return value.coords[d].values if d in value.coords else Unlabelled(value.sizes[d])

    def axes(value):
        if dims_and_values(value)[0]:
            return tuple((d, labels(value, d)) for d in held(value, mapped))
        return () if np.ndim(value) == 0 else None

    return {key: axes(kwargs[key]) for key in names}


def mapped_first(value, mapped):
    """One argument as an array in its own axis order, but for the *mapped* axes it carries, which lead in theirs, as ``jax.vmap`` takes them.

    Two inputs may carry the same axes in different orders, ``(node, time)`` and ``(time, node)``. Neither is laid as the other is: the expression combines its operands by the names of their axes (:func:`tvbo.specify.elaboration.axis_pairing.broadcast_by_name`), so what an argument means never depends on the arguments beside it.
    """
    import numpy as np

    dims, array = dims_and_values(value)
    leading = [d for d in mapped if d in dims]
    return np.asarray(value.transpose(*leading, ...).values if leading else array)


def cell_value(declared, value, axis):
    """*value*, a cell of the sweep *axis* as the axis lists it or a ``--pin`` gives it, as the argument declared with the literal *declared* takes it: a whole number as an int where the axis is an integer one for the argument, since an integer argument is bound into the program (:func:`render_tvboptim`), any other number as a float, so that every cell of an axis takes one type however its pin is spelled, and a string unchanged. The declaration decides where it is a number: an integer *declared* makes the axis an integer one where every value it lists is whole, a float one never; where *declared* is no number, the axis is an integer one where every value it lists is an integer (:func:`tvbo.specify.records.is_int`, :func:`tvbo.run.axes._axis_values`)."""
    if not isinstance(value, numbers.Real):
        return value
    if is_int(declared):
        integer = all(float(v).is_integer() for v in axis.values)
    else:
        integer = not isinstance(declared, numbers.Real) and all(map(is_int, axis.values))
    return int(value) if integer and float(value).is_integer() else float(value)


def elementwise_dims(kwargs, mapped: list) -> tuple:
    """Axis names an elementwise expression over *kwargs* produces, the mapped axes first, in the order the arguments first name them."""
    return (*mapped, *dict.fromkeys(d for value in kwargs.values() for d in held(value, mapped)))


def one_order(kwargs, mapped: list) -> bool:
    """Whether every argument carries its axes in the order of :func:`elementwise_dims`, so an expression whose axes cannot be followed leaves them in it."""
    order = elementwise_dims(kwargs, mapped)[len(mapped) :]
    return all(held(value, mapped) == tuple(d for d in order if d in held(value, mapped)) for value in kwargs.values())


def pin_accelerator(execution) -> None:
    """Pin JAX to the declared ``execution.accelerator``, or say why it could not be.

    Effective only before JAX initialises, which is why it is attempted here rather than at import: an analyses-only run touches JAX for the first time in this renderer, so the declaration still lands. Once JAX is up the platform is fixed for the process and the declaration cannot be honoured retroactively — that is reported, not silently dropped, because the analysis then ran somewhere it did not ask for.
    """
    from tvbo.generate.backends.tvboptim.device import jax_platform

    declared = str(slot_of(execution, "accelerator", "auto") or "auto").strip().lower()
    if declared == "auto":
        return
    if "jax" not in sys.modules:
        os.environ.setdefault("JAX_PLATFORMS", jax_platform(declared))
        return

    import jax

    live = {str(getattr(d, "platform", "")).lower() for d in jax.devices()}
    if declared not in live:
        logger.warning(
            "execution.accelerator=%r cannot be applied: JAX is already initialised on %s. "
            "The platform is process-wide and fixed at first import — set JAX_PLATFORMS=%s "
            "in the environment to run this analysis on %s.",
            declared,
            sorted(live) or ["an unknown platform"],
            jax_platform(declared),
            declared,
        )


def declared_precision(execution):
    """``(dtype, context)`` for the declared ``execution.precision``: the floating type the arguments are cast to and a context in which JAX computes at it.

    JAX computes in 32 bits unless told otherwise and keeps a 32-bit input 32-bit even then, so honouring the declaration takes both. An ``execution`` block that names no precision takes the schema's default, ``float64``; only an analysis with no ``execution`` block at all keeps its arguments' stored type and JAX's process setting.
    """
    import contextlib

    import numpy as np

    declared = slot_of(execution, "precision")
    declared = str(getattr(declared, "text", declared) or "").strip().lower()
    if not declared:
        return None, contextlib.nullcontext()
    from tvbo.common.precision import enable_x64

    dtype = np.dtype(declared)
    return dtype, enable_x64(dtype.itemsize == 8)


def floats_as(value, dtype):
    """*value* cast to *dtype* where it is a floating array, labelled or not, and *dtype* is given; anything else as it is."""
    floating = dtype is not None and getattr(getattr(value, "dtype", None), "kind", None) == "f"
    return value.astype(dtype, copy=False) if floating else value


def _device_plan(analysis, n_items, per_lane_bytes):
    """``(n_pmap, n_vmap)`` for the first mapped axis — how many shards, how wide each batch.

    ``n_workers`` is the shard count, exactly as it is for an experiment: the devices the mapped axis spreads across. It is clamped to the devices that actually exist (and to the item count), and a shortfall is logged rather than raised — a recipe declaring 8 shards must still run on a one-device laptop, just not silently as if it had 8. ``batch_size`` is the per-device vmap width; unset means ``auto``, which resolves against the same per-cell memory budget an exploration's ``n_parallel: auto`` uses. The live batch is ``n_pmap x n_vmap`` lanes in whatever RAM those devices share, which is what :func:`shared_ram_device_count` accounts for on host-replicated CPU devices.
    """
    import jax

    from tvbo.generate.backends.tvboptim.callbacks import resolve_n_vmap, shared_ram_device_count

    execution = slot_of(analysis, "execution")
    workers = max(1, int(slot_of(execution, "n_workers", 1) or 1))
    n_pmap = max(1, min(workers, jax.local_device_count(), int(n_items)))
    if workers > n_pmap:
        logger.warning(
            "analysis %r declares execution.n_workers=%d but only %d device(s) and %d item(s) "
            "are available; sharding the %r axis %d ways.",
            analysis_name(analysis),
            workers,
            jax.local_device_count(),
            int(n_items),
            ", ".join(mapped_axes(analysis)),
            n_pmap,
        )
    per_shard = -(-int(n_items) // n_pmap)
    spec = slot_of(execution, "batch_size") or "auto"
    n_vmap = resolve_n_vmap(spec, per_shard, per_lane_bytes, n_pmap=shared_ram_device_count())
    return n_pmap, max(1, min(int(n_vmap), per_shard))


def map_over(analysis, fn, names, args, in_axes, mapped):
    """Evaluate *fn* over every cell of the mapped axes *mapped*, each axis' *in_axes* those of :func:`_vmapped`, honouring ``execution``.

    One device by default (``jax.vmap`` under ``jit``, one per axis). When the analysis declares ``n_workers`` or ``batch_size``, the first axis instead runs through tvboptim's own :class:`ParallelExecution` — the pmap-of-``lax.map`` an experiment's grid runs on — each of its lanes vmapped over the others, so a cohort-sized analysis spreads across devices and chunks within one instead of holding every lane at once. Reusing that path rather than re-deriving it is what keeps the padding, shard reshape and trim identical to an experiment's.

    Parallelism is declared, never inferred: an analysis with no ``execution`` block takes the single-device path and produces the same array it always did. Only that path reuses one compiled executable across calls (:func:`_jitted`); a ``ParallelExecution`` compiles for each call, so each cell of a sweep compiles anew there.
    """
    import numpy as np

    execution = slot_of(analysis, "execution")
    workers = max(1, int(slot_of(execution, "n_workers", 1) or 1))
    batch = slot_of(execution, "batch_size")

    if not mapped or (workers <= 1 and batch is None):
        if not mapped and (workers > 1 or batch is not None):
            logger.warning(
                "analysis %r declares execution.n_workers/batch_size but no "
                "`apply_on_dimension:` — there is no axis to shard, so the expression "
                "is evaluated whole.",
                analysis_name(analysis),
            )
        return np.asarray(_jitted(fn, in_axes)(*args))

    from tvboptim.execution import ParallelExecution
    from tvboptim.types.spaces import DataAxis, Space

    from tvbo.generate.backends.tvboptim.callbacks import estimate_per_cell_bytes

    outer, per_cell = in_axes[0], _vmapped(fn, in_axes[1:])
    n_items = int(args[outer.index(0)].shape[0])
    lane = tuple(a[0] if ax == 0 else a for a, ax in zip(args, outer, strict=True))
    per_lane = estimate_per_cell_bytes(lambda one: per_cell(*one), lane) if batch is None else None
    n_pmap, n_vmap = _device_plan(analysis, n_items, per_lane)

    space = Space(
        {n: (DataAxis(a) if ax == 0 else a) for n, a, ax in zip(names, args, outer, strict=True)},
        mode="zip",
    )
    logger.debug(
        "analysis %r: %d %r lanes over n_pmap=%d x n_vmap=%d (per-lane %s B)",
        analysis_name(analysis),
        n_items,
        mapped,
        n_pmap,
        n_vmap,
        per_lane,
    )
    result = ParallelExecution(
        lambda lane_state: per_cell(*(lane_state[n] for n in names)),
        space,
        n_vmap=n_vmap,
        n_pmap=n_pmap,
    ).run()
    sharded = np.asarray(result.results)
    return sharded.reshape((-1,) + sharded.shape[2:])[:n_items]


def arguments_on_one_machine(analysis, kwargs: Mapping, cell: str = "") -> None:
    """Refuse timing records of different machine classes among *kwargs*, the arguments of *analysis*, at the *cell* of its mapped axes where one is named (:func:`one_machine`)."""
    one_machine(
        f"analysis {analysis_name(analysis)!r}{cell}",
        {f"argument {key!r}": value for key, value in kwargs.items()},
        "time what is compared on one machine, or compare machines by stacking the records along a declared axis (`stack`), which labels each with its machine.",
    )


def one_machine(where: str, values: Mapping, remedy: str) -> None:
    """Refuse, naming the first two and *remedy*, values of *values* that are timing records of different machine classes (:func:`machine_of`), which may not be set side by side unlabelled; a value that names no machine passes."""
    one_class(where, {label: machine_of(value) for label, value in values.items()}, remedy)

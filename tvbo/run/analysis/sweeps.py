"""An analysis run for every value of the parameters it sweeps."""

from __future__ import annotations

import functools
import itertools
from collections.abc import Mapping

from tvbo.generate.printing.expressions import declared_coordinates
from tvbo.run.analysis.arguments import kwargs_of
from tvbo.run.analysis.container import as_dataset
from tvbo.run.analysis.declared import mapped_axes, read_entries, refuse_beside, refuse_unread, skipped_axes
from tvbo.run.analysis.mapping import Overlay, cell_value, on_own_labels, padded_cells, product_grid
from tvbo.run.analysis.procedures import with_coordinates
from tvbo.run.analysis.record import CURATED_AXIS
from tvbo.run.analysis.renderers import calls, render
from tvbo.specify.elaboration.analyses import analysis_name, arg_items
from tvbo.specify.records import as_list, keyed_items, slot_of
from tvbo.specify.sources.cells import deferred, never_written, trim_to_cell
from tvbo.specify.sources.machines import joined_attrs, with_cell_machines


def swept_axes(analysis) -> list:
    """The axes *analysis* sweeps (:func:`tvbo.run.workflow.axes.extract_axes`, the experiment's own reader), each checked to hold one of its declared literal arguments as ``arguments.<name>``, or to be the axis :data:`CURATED_AXIS` over the curated functions it invokes.

    Raises:
        ValueError: An axis in another scope, one on an argument the analysis does not declare, one on an argument it reads through ``used:``, one with no values declared, an axis over curated functions on an analysis declaring a form or a ``skips_padding_along`` of its own, or more than one exploration, whose cells no one container could hold.
    """
    from tvbo.run.workflow.axes import extract_axes
    from tvbo.specify.datamodel.dialect import ANALYSIS_FORMS

    name = analysis_name(analysis)
    if len(as_list(slot_of(analysis, "explorations"))) > 1:
        raise ValueError(
            f"analysis {name!r} declares more than one exploration; it writes one container, so its axes belong in one exploration's `space`."
        )
    arguments = dict(arg_items(slot_of(analysis, "arguments")))
    axes = extract_axes(analysis)
    for axis in axes:
        scope, _, argument = axis.parameter.partition(".")
        where = f"analysis {name!r} sweeps {axis.parameter!r}"
        if axis.parameter == CURATED_AXIS:
            own = [k for k in (*ANALYSIS_FORMS, "skips_padding_along") if slot_of(analysis, k) not in (None, [])]
            if own:
                raise ValueError(
                    f"{where} and declares {', '.join(f'`{k}`' for k in own)} of its own; each cell invokes the curated function its `{CURATED_AXIS}` names, with the axes that function skips the padding of cells along."
                )
        elif scope != "arguments" or not argument:
            raise ValueError(
                f"{where}, but an analysis sweeps its own arguments only, each written `arguments.<name>`, or the curated functions it invokes, `{CURATED_AXIS}`."
            )
        elif argument not in arguments:
            raise ValueError(
                f"{where}, an argument it does not declare. Declare `{argument}` under `arguments:` with the value an unswept run takes."
            )
        elif slot_of(arguments[argument], "used") is not None:
            raise ValueError(
                f"{where}, and that argument reads its value through `used:`, where a sweep sets its literal `value`."
            )
        if axis.runtime_sized or not axis.values:
            raise ValueError(
                f"{where} over no values it declares (a `builder`, `element_domains` or no domain); list them in `explored_values` or give it a `domain`."
            )
    return axes


def evaluate(analysis, kwargs, node_coords):
    """One invocation of *analysis* on *kwargs*, already on one node order (:func:`_on_one_node_order`, which gave *node_coords*), as the ``Dataset`` its container holds (:func:`as_dataset`), with the coordinates it declares (:func:`declared_coordinates`)."""
    where = f"analysis {analysis_name(analysis)!r}"
    ds = as_dataset(analysis_name(analysis), render(analysis, kwargs), slot_of(analysis, "dims"), node_coords)
    return with_coordinates(where, ds, declared_coordinates(where, slot_of(analysis, "coords"), kwargs))


def _curated_cells(analysis, axes) -> dict:
    """``{iri: (view, defaults)}`` for each curated function the :data:`CURATED_AXIS` of *axes* names (:func:`tvbo.specify.datamodel.dialect.expand_iri`): the analysis read with that function's invocation and the axes it skips the padding of cells along (:class:`Overlay`), and the literal values the function's own arguments carry; empty for a sweep without that axis.

    Refused, naming the analysis: an argument of the analysis that none of the functions reads (:func:`refuse_unread`).
    """
    from tvbo.specify.datamodel.dialect import INVOCATION_FORMS, expand_iri

    curated = {}
    for iri in next((axis.values for axis in axes if axis.parameter == CURATED_AXIS), ()):
        entry = expand_iri("Analysis", {"iri": str(iri)})
        defaults = {str(k): slot_of(a, "value") for k, a in keyed_items(entry.get("arguments"), "arguments")}
        curated[iri] = (
            Overlay(analysis, iri=iri, **{k: entry.get(k) for k in (*INVOCATION_FORMS, "skips_padding_along")}),
            {k: v for k, v in defaults.items() if v is not None},
        )
    if curated:
        refuse_unread(
            analysis, [view for view, _ in curated.values()], [key for key, _ in arg_items(slot_of(analysis, "arguments"))]
        )
    return curated


def _cell(axes, point, invocations):
    """``(view, kwargs, node_coords)`` of one cell at *point* of the sweep *axes*: the entry of *invocations* (:func:`_invocations`) for the function the value on the :data:`CURATED_AXIS` names, ``None`` where the sweep has no such axis, each swept argument set to its value in the type its axis and declaration give it (:func:`cell_value`), and a curated function handed its argument defaults beneath the analysis's own arguments and only the arguments it reads."""
    iri = next((value for axis, value in zip(axes, point, strict=True) if axis.parameter == CURATED_AXIS), None)
    view, defaults, (kwargs, node_coords) = invocations[iri]
    cell_kwargs = {**defaults, **kwargs}
    for axis, value in zip(axes, point, strict=True):
        if axis.parameter != CURATED_AXIS:
            argument = axis.parameter.partition(".")[2]
            cell_kwargs[argument] = cell_value(kwargs[argument], value, axis)
    reads = read_entries(view, list(cell_kwargs)) if iri is not None else None
    return view, cell_kwargs if reads is None else {k: v for k, v in cell_kwargs.items() if k in reads}, node_coords


def _invocations(analysis, axes, read) -> dict:
    """``{iri: (view, defaults, (kwargs, node_coords))}``: for each curated function the sweep *axes* of *analysis* invokes (:func:`_curated_cells`), and under ``None`` for the analysis's own invocation where it invokes none, its view of the analysis, the defaults of its arguments and the arguments *read* gives for that view (:func:`kwargs_of`), read once for all the functions that skip the padding of cells along the same axes and alike run a command or not, since a command takes some of its arguments as paths."""
    readings, invocations = {}, {}
    for iri, (view, defaults) in (_curated_cells(analysis, axes) or {None: (analysis, {})}).items():
        key = (tuple(skipped_axes(view)), slot_of(slot_of(view, "callable"), "command") is not None)
        if key not in readings:
            readings[key] = read(view)
        invocations[iri] = (view, defaults, readings[key])
    return invocations


def prepare_calls(analysis, refs: Mapping, read) -> None:
    """Prepare the arguments of every call the run of *analysis* against the reference context *refs* would hand a renderer (:func:`run_analysis`, :func:`reference_context`), as the run prepares them up to dispatching a call, and make none, which is what ``tvbo validate study`` checks (:func:`tvbo.report.checks.study.binding_problems`).

    In the run's order: a clash of forms is refused (:func:`refuse_beside`); its arguments are handed to *read* as :func:`evaluated_sweep` reads them, once for each way the functions of its sweep read them (:func:`_invocations`, :func:`kwargs_of`), and checked across one another; then the arguments of each cell of its sweep, or of the analysis where it sweeps nothing (:func:`_cell`), have what :func:`render` refuses before it dispatches a call refused, its callable imported to tell which arguments it reads (:func:`read_entries`), and are cut to each cell of the axes it maps over (:func:`calls`). What the run does past that is not done: a renderer's own refusals of the form it is handed, lowering a procedure or an equation and what that refuses, converting a table, and locating an interpreter ``environment`` (:func:`environment_location`). Each read loads the array it selects, so preparing takes the time and memory the run's reads take.
    """
    refuse_beside(analysis)
    axes = swept_axes(analysis)
    invocations = _invocations(analysis, axes, functools.partial(kwargs_of, refs=refs, read=read))
    for point in _points(analysis, axes) if axes else [()]:
        view, kwargs, _ = _cell(axes, point, invocations)
        for _ in calls(view, kwargs):
            pass


def evaluated_sweep(analysis, axes, read):
    """*analysis* evaluated at every cell of its sweep *axes* (:func:`swept_axes`, :func:`_cell`), laid out by value, each cell's arguments read by *read* for the function it invokes, ``(kwargs, node_coords)`` as :func:`kwargs_of` gives them, before any cell is evaluated (:func:`_invocations`).

    The exploration's ``mode`` makes the cells: ``product`` the full grid, its dims the axes in declaration order, each holding its values in the order declared (:func:`product_grid`), as an experiment lays out its grid (:func:`tvbo.run.results.grid.point_grid`); ``zip`` the paired values on one ``point`` dim with each axis's value as a coordinate on it. An axis the cells label alike keeps its coordinate. An axis they label with floating-point numbers that differ between cells, the frequencies of spectra swept over their FFT length or sampling rate (:func:`tvbo.specify.elaboration.axis_rules._frequencies`), is laid out by position on ``<axis>_index`` and padded with NaN at its end to the longest cell, its labels kept as the coordinate ``<axis>`` on that axis and the swept axes they differ along, so the sweep holds the cells' bins and not the union of their frequencies, and a selection on ``<axis>`` in one cell reads that cell's frequencies; any other labelled axis is joined by label. An axis without a coordinate is padded the same way, so an output whose length follows a swept value, a window, is kept whole in every cell, and an axis some cells label and others do not is refused (:func:`_padded`).
    """
    invocations = _invocations(analysis, axes, read)
    points = _points(analysis, axes)
    cells = [evaluate(*_cell(axes, point, invocations)) for point in points]
    return _laid_out(analysis, axes, points, cells)


def sweep_mode(analysis) -> str:
    """How the exploration of *analysis* makes its cells from its axes: ``product`` (the default) or ``zip``."""
    return str(slot_of(as_list(slot_of(analysis, "explorations"))[0], "mode", "product"))


def _points(analysis, axes) -> list[tuple]:
    """The cells of the sweep *axes* of *analysis*, each the tuple of its values in axis order, as its exploration's mode makes them (:func:`evaluated_sweep`).

    Raises:
        ValueError: A zip of axes of different lengths, a value listed twice on an axis of a grid, or a mode that is neither.
    """
    name, mode = analysis_name(analysis), sweep_mode(analysis)
    dims = [axis.name for axis in axes]
    values = [list(axis.values) for axis in axes]
    if mode == "zip":
        if len({len(v) for v in values}) > 1:
            raise ValueError(
                f"analysis {name!r} zips axes of different lengths ({', '.join(f'{d}: {len(v)}' for d, v in zip(dims, values, strict=True))}); a zip pairs one value of each."
            )
        return list(zip(*values, strict=True))
    if mode == "product":
        repeated = [d for d, v in zip(dims, values, strict=True) if len(set(v)) < len(v)]
        if repeated:
            raise ValueError(
                f"analysis {name!r} lists a value twice on axis {', '.join(map(repr, repeated))}; a grid keyed by value holds each value once."
            )
        return list(itertools.product(*values))
    raise ValueError(f"analysis {name!r}: exploration mode {mode!r} is neither 'product' nor 'zip'.")


def _laid_out(analysis, axes, points, cells):
    """The *cells* of the sweep *axes* of *analysis*, one at each of its *points* (:func:`_points`), laid out by value as :func:`evaluated_sweep` describes.

    *cells* is emptied once they are joined, so the sweep holds each cell only until it is joined, at its peak about twice the grid.
    """
    import xarray as xr

    from tvbo.run.results.padding import recorded_extents

    name = analysis_name(analysis)
    dims = [axis.name for axis in axes]
    for cell in cells:
        clash = sorted({*dims, "point"} & set(map(str, cell.dims)))
        if clash:
            raise ValueError(
                f"analysis {name!r} returns an axis named {', '.join(map(repr, clash))}, a name its sweep lays the cells on; rename it."
            )
    if sweep_mode(analysis) == "product":
        return product_grid(cells, {axis.name: list(axis.values) for axis in axes}, f"analysis {name!r}")
    padded, extents, machines = padded_cells(cells, dims, points, f"analysis {name!r}")
    cells.clear()
    # On the point dim even where every cell holds one value, which concat would otherwise keep as a scalar.
    swept = xr.concat(padded, dim="point", join="outer", combine_attrs=joined_attrs).assign_coords(
        {d: ("point", list(column)) for d, column in zip(dims, zip(*points, strict=True), strict=True)}
    )
    del padded
    positions = [{"point": i} for i in range(len(points))]
    return with_cell_machines(recorded_extents(swept, extents, positions), machines, positions)


def gathered_cells(analysis, axes, parts):
    """The sweep *axes* of *analysis* laid out from the containers *parts* its fanned cells wrote (``tvbo run --analysis <name> --pin …``), as a run of the whole sweep lays it out (:func:`_laid_out`).

    A part is placed by the pins it holds, each a scalar coordinate named by the axis's parameter (:func:`run_analysis`), never by where its file sits (:func:`tvbo.run.results.shards.place_pinned_cells`). Where the part still sweeps the axes it was not pinned on, each of its cells is read back out of its grid as it was computed (:func:`_as_written`), so the cells are laid out together as if every one had been computed in this process. The parts are read lazily, so each is held in memory only while it is joined.

    Raises:
        ValueError: An analysis that sweeps nothing, or a ``zip`` exploration, whose pinned cells are no grid; or a part that is not placed (:func:`tvbo.run.results.shards.place_pinned_cells`).
    """
    from tvbo.run.results.shards import open_pinned_cells, place_pinned_cells

    name = analysis_name(analysis)
    if not axes:
        raise ValueError(f"analysis {name!r} sweeps no axis, so it has no cells to gather.")
    if sweep_mode(analysis) != "product":
        raise ValueError(f"analysis {name!r} zips its axes, so its cells are pinned all at once and gathered by no grid.")
    paths = list(map(str, parts))
    declared = {axis.parameter: tuple(axis.values) for axis in axes}
    datasets, pins, fanned = open_pinned_cells(paths, declared)
    placed = place_pinned_cells(paths, pins, fanned, declared)
    swept = [axis for axis in axes if axis.parameter not in fanned]
    mapped = mapped_axes(analysis)
    cells = {}
    for at_pins, at in placed.items():
        part = datasets[at].drop_encoding().drop_attrs(deep=False)
        pinned = dict(zip(fanned, at_pins, strict=True))
        for inner in itertools.product(*(range(len(axis.values)) for axis in swept)):
            within = dict(zip((axis.name for axis in swept), inner, strict=True))
            point = tuple(pinned[axis.parameter] if axis.parameter in pinned else within[axis.name] for axis in axes)
            cells[point] = _as_written(part.isel(within), mapped).drop_vars(list(within)) if swept else part
    grid = itertools.product(*(range(len(axis.values)) for axis in axes))
    return _laid_out(analysis, axes, _points(analysis, axes), [cells.pop(point) for point in grid])


def _as_written(cell, mapped: list):
    """*cell*, one cell read out of the grid of a sweep, as it was computed: each variable trimmed to what the cell holds where the sweep padded it, the records of what its own cells along the axes *mapped* hold kept, as the cell computed them (:func:`tvbo.specify.sources.cells.trim_to_cell`), one the cell never wrote left out, and each axis laid out by position back on its labels (:func:`on_own_labels`)."""
    import xarray as xr

    written = {
        key: trim_to_cell(value, mapped)
        for key, value in cell.data_vars.items()
        if all(deferred(axes, mapped) for _, axes in never_written(value))
    }
    return on_own_labels(xr.Dataset(written, attrs=cell.attrs))

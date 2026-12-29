"""An analysis stated as an equation, computed on its named arguments."""

from __future__ import annotations

from collections.abc import Mapping

from tvbo.generate.printing.expressions import dims_and_values, parsed
from tvbo.run.analysis.declared import first_coordinate, mapped_axes
from tvbo.run.analysis.mapping import (
    Overlay,
    aligned,
    axis_carriers,
    declared_precision,
    elementwise_dims,
    expression_fn,
    fixed_floats,
    floats_as,
    held,
    labelled_axes,
    map_over,
    per_entry,
    pin_accelerator,
)
from tvbo.specify.elaboration.analyses import analysis_name
from tvbo.specify.elaboration.axis_calls import AXIS_ARGUMENTS, text_arguments
from tvbo.specify.elaboration.axis_rules import FLATTENED, ORDER_FREE, by_position, dims_reader
from tvbo.specify.equations.expression import called_names
from tvbo.specify.records import as_list, is_int, slot_of
from tvbo.specify.sources.cells import trim_to_cell
from tvbo.specify.sources.machines import refuse_machines_along


def per_cell(analysis, kwargs) -> dict:
    """The ``equation:`` of *analysis* evaluated once per cell of its mapped axes, each argument trimmed to its cell, and the results stacked as an in-process analysis's are (:func:`per_entry`), shaped as the vectorised evaluation shapes them: each cell takes the declared ``dims`` but the mapped axes, and an ``aggregate`` over a mapped axis reduces the stacked cells, a read across them that reaches their padding refused (:func:`tvbo.specify.sources.cells.trim_to_cell`), and so is one over an argument whose cells along that axis were timed on different machine classes (:func:`refuse_machines_aggregated`)."""
    mapped = mapped_axes(analysis)
    over, reduce = _aggregation(analysis)
    across = over in mapped
    refuse_machines_aggregated(analysis, kwargs)
    declared = [d for d in as_list(slot_of(analysis, "dims")) if str(d) not in mapped]
    view = Overlay(
        analysis, apply_on_dimension=None, dims=declared or None, aggregate=None if across else slot_of(analysis, "aggregate")
    )
    stacked = per_entry(analysis, lambda **cell: render_equation(view, cell)[0], kwargs, mapped)
    if not across or reduce is None:
        return stacked
    rest = [d for d in mapped if d != over]
    return {key: trim_to_cell(value, rest).reduce(reduce, dim=over) for key, value in stacked.items()}


def refuse_machines_aggregated(analysis, kwargs: Mapping) -> None:
    """Refuse an argument of *kwargs* whose cells along the mapped axis the ``aggregate`` of *analysis* reduces were timed on different machine classes (:func:`tvbo.specify.sources.machines.refuse_machines_along`), which :func:`per_cell` would reduce together."""
    over, reduce = _aggregation(analysis)
    if over not in mapped_axes(analysis) or reduce is None:
        return
    for key, value in kwargs.items():
        refuse_machines_along(value, over, f"analysis {analysis_name(analysis)!r}, argument {key!r}, aggregated over {over!r}")


def _aggregation(analysis) -> tuple:
    """``(over, reduce)``: the axis the analysis's ``aggregate`` reduces, by the last part of its name, and the numpy reduction its ``type`` names, ``mean`` unless named; ``reduce`` is ``None`` for ``type: none``, which keeps the axis, and both are ``None`` without an ``aggregate.over``."""
    import numpy as np

    aggregate = slot_of(analysis, "aggregate")
    over = slot_of(aggregate, "over")
    if not over:
        return None, None
    how = str(slot_of(aggregate, "type", "mean")).split(".")[-1]
    return str(over).split(".")[-1], None if how == "none" else getattr(np, how)


def render_equation(analysis, kwargs) -> tuple:
    """The result of the ``equation:`` analysis :func:`render_tvboptim` renders, and whether its expression told the result's axes, so that none of them came from its declared ``dims``."""
    import numpy as np
    import sympy as sp
    import xarray as xr

    from tvbo.specify.elaboration.axis_rules import expression_axes

    name = analysis_name(analysis)
    if slot_of(analysis, "equation") is None:
        raise ValueError(
            f"analysis {name!r}: `execution.backend: tvboptim` renders the declarative "
            "`equation:` and `procedure:` forms. A `callable:` analysis is arbitrary Python, which this "
            "renderer will not trace — declare an `equation:`, or render it `inprocess`."
        )

    scalars = {key: np.asarray(v) for key, v in kwargs.items() if np.ndim(v) == 0}
    constants = (
        {k: int(a) for k, a in scalars.items() if a.dtype.kind in "iu"}
        | {k: v for k, v in kwargs.items() if isinstance(v, str)}
        | fixed_floats(analysis, kwargs, {k: a for k, a in scalars.items() if a.dtype.kind == "f"})
    )
    names = [key for key in kwargs if key not in constants]
    pin_accelerator(slot_of(analysis, "execution"))
    mapped = mapped_axes(analysis)
    axis_carriers(analysis, kwargs, mapped)
    frame = elementwise_dims(kwargs, mapped)
    lane = frame[len(mapped) :]
    fn, src, expr = expression_fn(analysis, names, tuple(constants.items()), dims={k: held(kwargs[k], lane) for k in names})
    _refuse_relaid(analysis, kwargs, constants, mapped, lane)
    floats = {sp.Symbol(key): sp.Rational(float(a)) for key, a in scalars.items() if a.dtype.kind == "f" and np.isfinite(a)}
    axes = expression_axes(expr.xreplace(floats), labelled_axes(kwargs, names, lane))
    if axes is not None:
        axes = tuple((d, first_coordinate(kwargs, names, d)) for d in mapped) + axes
    dims = frame if axes is None else tuple(a for a, _ in axes)

    over, reduce = _aggregation(analysis)
    if over and over not in dims:
        raise ValueError(
            f"analysis {name!r}: `aggregate.over: {over}` names an axis the "
            f"expression does not produce (it produces {list(dims)})."
        )

    precision, at_precision = declared_precision(slot_of(analysis, "execution"))
    args = []
    for key in names:
        arg_dims, array = dims_and_values(kwargs[key])
        args.append(floats_as(aligned(kwargs[key], arg_dims, frame) if arg_dims else np.asarray(array), precision))
    in_axes = tuple(tuple(0 if d in dims_and_values(kwargs[key])[0] else None for key in names) for d in mapped)

    with at_precision:
        produced = map_over(analysis, fn, names, args, in_axes, mapped)

    if reduce is not None:
        produced = reduce(produced, axis=dims.index(over))
        dims = tuple(d for d in dims if d != over)
        axes = None if axes is None else tuple(axis for axis in axes if axis[0] != over)

    declared = tuple(str(d) for d in as_list(slot_of(analysis, "dims")))
    if declared and axes is not None and len(dims) == np.ndim(produced) and dims != declared:
        raise ValueError(
            f"analysis {name!r}: declares the axes {list(declared)} where its expression leaves {list(dims)}; `dims` names the axes of a result whose axes its expression does not tell, and never renames or reorders the axes it does."
        )
    if declared:
        dims = declared
    elif np.ndim(produced) == 0:
        dims = ()  # an expression that reduces every axis leaves none to name, and an empty `dims:` cannot be told from an absent one
    if produced.ndim != len(dims):
        raise ValueError(
            f"analysis {name!r}: the expression returned a rank-{produced.ndim} result "
            f"where its declaration implies {len(dims)} axes {list(dims)}. Axis names are "
            "declared, never read off a shape — if the expression reshapes or reduces on "
            f"its own, name the output axes with `dims:`. Lowered expression: {src}"
        )
    if axes is not None and len(axes) != len(dims):
        axes = None
    coords = _coordinates(kwargs, names, dims, axes, expr, mapped)
    return xr.DataArray(produced, dims=list(dims), coords=coords), axes is not None


def _coordinates(kwargs, names, dims, axes, expr, mapped) -> dict:
    """Each output axis's coordinate: the labels the expression kept along it (:func:`tvbo.specify.elaboration.axis_rules.expression_axes`), by position, where they were followed; an axis whose labels are unknown or name no entry has none.

    Where the axes could not be followed at all, the first argument's coordinate of each name is taken whole, unless the expression moves entries along an axis (:data:`tvbo.specify.elaboration.axis_rules.MOVING`); then only the mapped axes, which the map keeps whole, are labelled.
    """
    import numpy as np
    import sympy as sp

    from tvbo.specify.elaboration.axis_rules import MOVING

    if axes is not None:
        return {d: labels for d, (_, labels) in zip(dims, axes, strict=True) if isinstance(labels, np.ndarray)}
    moving = any(getattr(node.func, "__name__", "") in MOVING for node in sp.preorder_traversal(expr))
    coords = {d: first_coordinate(kwargs, names, d) for d in dims if not moving or d in mapped}
    return {d: c for d, c in coords.items() if c is not None}


def _refuse_relaid(analysis, kwargs, constants: Mapping, mapped: list, lane: tuple) -> None:
    """Refuse an equation of *analysis* that reads an operand by position (:func:`tvbo.specify.elaboration.axis_rules.by_position`) while an argument outside that operand decides the order *lane* its axes are laid in: the position would then mean another entry or axis than the one the operand's own arguments give. The whole numbers and texts among *constants* stand in the equation as their values. Where a whole flattened array goes into a function that does not depend on the order (:data:`ORDER_FREE`), it is no matter; the entries ``take`` picks do depend on it, whatever reads them."""
    import sympy as sp

    rhs = str(slot_of(slot_of(analysis, "equation"), "rhs"))
    if (FLATTENED.keys() | AXIS_ARGUMENTS.keys()).isdisjoint(called_names(rhs)):
        return
    symbols = tuple(sorted({*kwargs, *(str(d) for v in kwargs.values() for d in dims_and_values(v)[0])}))
    expr = parsed(rhs, symbols, evaluate=False)
    texts, _ = text_arguments(expr, constants)
    expr = expr.xreplace(
        {sp.Symbol(k): v for k, v in texts.items()} | {sp.Symbol(k): sp.Integer(v) for k, v in constants.items() if is_int(v)}
    )

    def whole(e):
        return getattr(e.func, "__name__", "") in ORDER_FREE and getattr(e.args[0].func, "__name__", "") == "ravel"

    def laid_in(order):
        return dims_reader({key: held(value, order) for key, value in kwargs.items()})

    expr = expr.replace(whole, lambda e: e.args[0].args[0])
    in_lane = laid_in(lane)
    read = {
        call.args[0]
        for call in expr.atoms(sp.Function)
        if by_position(call, in_lane) and not by_position(call.args[0], in_lane)
    }
    for operand in sorted(read, key=str):
        inside = {key: value for key, value in kwargs.items() if sp.Symbol(key) in operand.free_symbols}
        order = tuple(d for d in elementwise_dims(inside, []) if d not in mapped)
        own, laid = laid_in(order)(operand), in_lane(operand)
        if own is None or laid is None:
            own, laid = order, tuple(d for d in lane if d in order)
        if own != laid:
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: the equation reads `{operand}` by position, whose own axes are {list(own)}, but another argument, declared before, names them in the order {list(laid)}, in which they are laid. "
                "Name the axis, declare the arguments of the operand first, or read it in a step of its own."
            )

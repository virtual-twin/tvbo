"""Explorations whose every cell is a whole run (`Exploration.each_cell: run`).

Such an exploration is not a sweep a backend evaluates in one program: each cell is the experiment run at the cell's point, exactly as a run pinned there (`tvbo run --pin <axis>=<value>`) computes it, so a fit or a tuning keeps its own wall-time budget, histories, timing record and stopping records in every cell. `tvbo run` runs the cells one after another and a Snakemake kit fans them out as jobs; both gather the cells' containers into the experiment's one container through :func:`tvbo.data.types.reassemble_experiment_results`, every output stacked on the swept axes, each axis named by its parameter.
"""

import math
import typing
from itertools import product
from typing import Any

RUN = "run"
"""The `Exploration.each_cell` value that makes every cell a whole run."""

_SWEEP_SLOTS = (
    "observable",
    "record",
    "algorithms",
    "objectives",
    "parameters",
    "execution",
    "average",
    "parallel_mode",
    "parallel_batch_size",
    "block_size",
)
"""Slots that shape a sweep a backend evaluates in one program, which a run cell has no place for."""

_DEFAULTS = {"strategy": "grid", "mode": "product", "sweep_seeding": "independent", "n_trials": 1, "n_parallel": "auto"}
"""Slots a run cell takes only at their default: a search, a zipped grid, a branch-following scan, a trial ensemble and a vectorised batch are all shapes of one program."""

_AXIS_SLOTS = ("builder", "element_domains", "reduce")
"""Axis slots that size or reduce an axis inside the backend's program."""


def runs_each_cell(exploration) -> bool:
    """Whether every cell of *exploration* is a whole run (`each_cell: run`)."""
    cell = getattr(exploration, "each_cell", None)
    return str(getattr(cell, "value", cell) or "") == RUN


def run_explorations(experiment) -> list[tuple[str, Any]]:
    """The explorations of *experiment* whose cells are whole runs, as ``(name, exploration)`` sorted by name."""
    from tvbo.utils import keyed_items

    declared = keyed_items(getattr(experiment, "explorations", None), "explorations")
    return sorted(((str(name), expl) for name, expl in declared if runs_each_cell(expl)), key=lambda item: item[0])


def run_cell_axes(experiment) -> list:
    """The axes of *experiment*'s run explorations as the workflow plan fans them (:func:`tvbo.run.workflow.extract_axes`), sorted by parameter so that no order the author declared them in reaches the cells or the gathered container."""
    from tvbo.run.workflow import extract_axes

    return [axis for axis in extract_axes(experiment) if axis.whole_run]


def run_cells(experiment) -> list[dict]:
    """Every cell of *experiment*'s run explorations as ``{parameter: value}`` over :func:`run_cell_axes`; empty when it declares none."""
    axes = run_cell_axes(experiment)
    if not axes:
        return []
    return [dict(zip((a.parameter for a in axes), combo, strict=True)) for combo in product(*(a.values for a in axes))]


def referenced_pins(experiment, results_root) -> list[tuple[str, Any]]:
    """``(parameter, value)`` for each axis of *experiment*'s run explorations that reads its point from a reference (``values``, :func:`tvbo.behaviour.experiment.axis_values`), the value the reference holds when read against *results_root*, in the type of its slot (:func:`slot_type`): such an axis is one point, counted before the run, which every cell runs at.

    Raises:
        ValueError: A reference holds more than one value, or one its slot cannot take (:func:`_unpinnable`), naming the axis.
    """
    from tvbo.behaviour.experiment import _axis_points, _axis_references

    pins = []
    for name, expl in run_explorations(experiment):
        for parameter, ref in _axis_references([expl])[0]:
            points = _axis_points(parameter, experiment._resolve_ref(ref, results_root))
            if points.shape != (1,):
                raise ValueError(
                    f"exploration axis {parameter!r}: its `values` reference holds {points.shape[0]} point(s) of shape {points.shape[1:]}, and an axis of an exploration whose every cell is a whole run reads one value from a reference, since its cells are counted before the reference is read. Select one value in the reference's `sel`, or list the points under `explored_values`."
                )
            if why := _unpinnable(experiment, parameter, [points.item()]):
                raise ValueError(
                    f"exploration {name!r} runs each cell as a whole run (`each_cell: run`) pinned at what its `values` references hold, so it cannot read {why}."
                )
            pins.append((parameter, slot_type(experiment, parameter)(points.item())))
    return pins


def slot_type(experiment, parameter: str) -> type:
    """The type a pin of *parameter* sets on *experiment*: ``int`` where the dotted path ends on an integer slot of the datamodel (``execution.random_seed``), ``float`` otherwise, as for a model parameter."""
    slot = type(experiment)
    for part in parameter.split("."):
        field = getattr(slot, "model_fields", {}).get(part)
        if field is None:
            return float
        slot = next((arg for arg in typing.get_args(field.annotation) if arg is not type(None)), field.annotation)
    return int if slot is int else float


def _unpinnable(experiment, parameter: str, values) -> str | None:
    """Why the axis *parameter* of *experiment* cannot be pinned at *values*: some are not finite, or fractional where its slot takes integers (:func:`slot_type`); ``None`` where it can at every one."""
    cells = [float(v) for v in values]
    if not_finite := [v for v in cells if not math.isfinite(v)]:
        return f"axis {parameter!r} at values that are not finite ({not_finite})"
    if slot_type(experiment, parameter) is int and (fractional := [v for v in cells if not v.is_integer()]):
        return f"axis {parameter!r}, whose slot takes integers, at {fractional}"
    return None


def refuse_run_cell_slots(experiment) -> None:
    """Raise where a run exploration of *experiment* declares what only a sweep evaluated in one program reads, since each cell is the whole run and nothing else.

    Refused are :data:`_SWEEP_SLOTS`, a slot of :data:`_DEFAULTS` off its default, an axis slot of :data:`_AXIS_SLOTS` or a ``transform``, an axis whose cells exist only at run time, which repeats a value, holds a value it cannot be pinned at (:func:`_unpinnable`), or has no ``domain``, ``explored_values`` or ``values`` reference, an exploration with no axis, and an optimization that starts from the exploration.
    """
    from tvbo.behaviour.experiment import axis_values
    from tvbo.classes.optimization import seed_name
    from tvbo.utils import keyed_items

    explorations = run_explorations(experiment)
    if not explorations:
        return
    cell_axes = {axis.parameter: axis for axis in run_cell_axes(experiment)}
    for name, expl in explorations:
        declared = [slot for slot in _SWEEP_SLOTS if getattr(expl, slot, None) not in (None, [], {})]
        set_off_default = {slot: getattr(getattr(expl, slot, None), "value", getattr(expl, slot, None)) for slot in _DEFAULTS}
        declared += [f"{slot}: {value}" for slot, value in set_off_default.items() if value not in (None, _DEFAULTS[slot])]
        axes = keyed_items(getattr(expl, "space", None), "space")
        for key, axis in axes:
            parameter = str(getattr(axis, "parameter", None) or key)
            declared += [
                f"{slot} on axis {parameter!r}" for slot in _AXIS_SLOTS if getattr(axis, slot, None) not in (None, [])
            ]
            if str(getattr(axis, "transform", None) or "none") != "none":
                declared.append(f"transform on axis {parameter!r}")
            values = list(getattr(axis, "explored_values", None) or [])
            if len(set(values)) != len(values):
                declared.append(f"axis {parameter!r} repeating a value of {values}, which would run one cell twice")
            if why := _unpinnable(experiment, parameter, getattr(cell_axes.get(parameter), "values", ())):
                declared.append(why)
            if getattr(cell_axes.get(parameter), "runtime_sized", False):
                declared.append(
                    f"axis {parameter!r}, whose cells exist only at run time (a per-node parameter or a branch restart), so they cannot be counted as runs of their own: give it `explored_values` or a `domain`"
                )
            elif getattr(axis, "domain", None) is None and not values and axis_values(axis) is None:
                declared.append(f"axis {parameter!r} without `domain` or `explored_values`")
        if not axes:
            declared.append("no axis")
        names = {name, str(getattr(expl, "name", None) or name)}
        declared += [
            f"optimization {opt_name!r} starting from it (`depends_on: {name}`)"
            for opt_name, opt in keyed_items(getattr(experiment, "optimizations", None), "optimizations")
            if seed_name(opt) in names
        ]
        if declared:
            raise ValueError(
                f"exploration {name!r} runs each cell as a whole run (`each_cell: run`), so it cannot declare {'; '.join(declared)}. "
                "Each cell computes what a run pinned at its point computes, and only static axes say which points those are."
            )


def refuse_unexpanded_run_cells(experiment) -> None:
    """Raise where *experiment* still holds a run exploration, which no backend evaluates in one program: the one check rendering and every backend share."""
    names = [name for name, _ in run_explorations(experiment)]
    if names:
        raise ValueError(
            f"exploration {', '.join(map(repr, names))} runs each cell as a run of its own (`each_cell: run`), which no backend evaluates in one program. "
            "Run the experiment with `tvbo run`, which runs the cells one after another and gathers them, or through a Snakemake kit, which fans them out as jobs; "
            "to render or run one cell, pin its axes (`tvbo run --pin <axis>=<value>`)."
        )

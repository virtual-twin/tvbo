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

_AXIS_SLOTS = ("builder", "values", "element_domains", "reduce")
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


def slot_type(experiment, parameter: str) -> type:
    """The type a pin of *parameter* sets on *experiment*: ``int`` where the dotted path ends on an integer slot of the datamodel (``execution.random_seed``), ``float`` otherwise, as for a model parameter."""
    slot = type(experiment)
    for part in parameter.split("."):
        field = getattr(slot, "model_fields", {}).get(part)
        if field is None:
            return float
        slot = next((arg for arg in typing.get_args(field.annotation) if arg is not type(None)), field.annotation)
    return int if slot is int else float


def refuse_run_cell_slots(experiment) -> None:
    """Raise where a run exploration of *experiment* declares what only a sweep evaluated in one program reads, since each cell is the whole run and nothing else.

    Refused are :data:`_SWEEP_SLOTS`, a slot of :data:`_DEFAULTS` off its default, an axis slot of :data:`_AXIS_SLOTS` or a ``transform``, an axis whose cells exist only at run time, which repeats a value, holds a value that is not finite or one its slot cannot take (:func:`slot_type`), an exploration with no axis, and an optimization that starts from the exploration.
    """
    from tvbo.classes.optimization import seed_name
    from tvbo.utils import keyed_items

    cell_axes = {axis.parameter: axis for axis in run_cell_axes(experiment)}
    for name, expl in run_explorations(experiment):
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
            cells = [float(v) for v in getattr(cell_axes.get(parameter), "values", ())]
            if not_finite := [v for v in cells if not math.isfinite(v)]:
                declared.append(f"axis {parameter!r} at values that are not finite ({not_finite})")
            elif slot_type(experiment, parameter) is int and (fractional := [v for v in cells if not v.is_integer()]):
                declared.append(f"axis {parameter!r}, whose slot takes integers, at {fractional}")
            if getattr(cell_axes.get(parameter), "runtime_sized", False):
                declared.append(
                    f"axis {parameter!r}, whose cells exist only at run time (a per-node parameter or a branch restart), so they cannot be counted as runs of their own: give it `explored_values` or a `domain`"
                )
            elif getattr(axis, "domain", None) is None and not values:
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
    """Raise where *experiment* still holds a run exploration, which no backend evaluates in one program: the one check rendering a program and every backend share."""
    names = [name for name, _ in run_explorations(experiment)]
    if names:
        raise ValueError(
            f"exploration {', '.join(map(repr, names))} runs each cell as a run of its own (`each_cell: run`), which no backend evaluates in one program. "
            "Run the experiment with `tvbo run`, which runs the cells one after another and gathers them, or through a Snakemake kit, which fans them out as jobs; "
            "to render or run one cell, pin its axes (`tvbo run --pin <axis>=<value>`)."
        )

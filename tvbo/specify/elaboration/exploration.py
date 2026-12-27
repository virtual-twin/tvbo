"""The slot a sweep axis sets, found on the record, and the runs a whole-run axis asks for."""

import typing
from typing import Any

import numpy as np

from tvbo.specify.elaboration.noise import NOISE_SCOPE
from tvbo.specify.records import as_list, get_func_name, keyed_items

NETWORK_SCOPE = "network."


INITIAL_CONDITIONS_SCOPE = "initial_conditions."


def axis_scope(ref: Any, *, couplings: Any = (), external: Any = (), model: Any = None) -> tuple[str | None, str | None, str]:
    """The scope an exploration axis's dotted *ref* binds in, as ``(scope, key, leaf)``: the one reading of an axis's path that the axis classifier of a rendered sweep and a pin of the axis (:func:`tvbo.specify.elaboration.exploration.pin_scope`) share, so a kit pins every axis a swept grid sweeps.

    The reserved prefixes ``noise.``, ``network.`` and ``initial_conditions.`` are the scopes of that name, *leaf* the rest of the path; ``<prefix>.<leaf>`` is a ``coupling`` where *prefix* is one of *couplings*, an ``external`` input where it is one of the event names *external*, ``execution`` where it is ``execution``, and the ``dynamics`` where *model* answers to it (:func:`tvbo.specify.elaboration.exploration.model_names`), *key* the prefix; a bare name is a parameter of the ``dynamics``, *key* ``None``. A prefix that names none of them has the scope ``None``.
    """
    text = str(ref)
    for scope, prefix in (
        ("noise", NOISE_SCOPE),
        ("network", NETWORK_SCOPE),
        ("initial_conditions", INITIAL_CONDITIONS_SCOPE),
    ):
        if text.startswith(prefix):
            return scope, None, text[len(prefix) :]
    if "." not in text:
        return "dynamics", None, text
    prefix, leaf = text.rsplit(".", 1)
    if prefix in (couplings or ()):
        return "coupling", prefix, leaf
    if prefix in (external or ()):
        return "external", prefix, leaf
    if prefix == "execution":
        return "execution", prefix, leaf
    if model is not None and prefix.lower() in model_names(model):
        return "dynamics", prefix, leaf
    return None, prefix, leaf


RUN = "run"
"""The `Exploration.each_cell` value that makes every cell a whole run."""


def runs_each_cell(exploration) -> bool:
    """Whether every cell of *exploration* is a whole run (`each_cell: run`)."""
    cell = getattr(exploration, "each_cell", None)
    return str(getattr(cell, "value", cell) or "") == RUN


def redraws(exploration) -> bool:
    """Whether *exploration* draws the initial state of each of its points anew, by the point's number in the sweep (`sweep_seeding: redrawn`)."""
    return str(getattr(exploration, "sweep_seeding", None) or "") == "redrawn"


def run_explorations(experiment) -> list[tuple[str, Any]]:
    """The explorations of *experiment* whose cells are whole runs, as ``(name, exploration)`` sorted by name."""
    from tvbo.specify.records import keyed_items

    declared = keyed_items(getattr(experiment, "explorations", None), "explorations")
    return sorted(((str(name), expl) for name, expl in declared if runs_each_cell(expl)), key=lambda item: item[0])


def slot_step(holder, segment: str):
    """What *segment* names on *holder*: a key of a mapping, an attribute, or a key of a keyed collection. A coupling is returned filled from the function it names (`Coupling.fill_function`), so a value set inside it changes that function and leaves its other parts.

    Raises:
        LookupError: *segment* names nothing on *holder*.
    """
    from tvbo.specify.datamodel import Coupling

    if isinstance(holder, dict) and segment in holder:
        held = holder[segment]
    elif hasattr(holder, segment):
        held = getattr(holder, segment)
    else:
        try:
            held = holder[segment]
        except Exception as exc:
            raise LookupError(f"cannot resolve {segment!r} on {type(holder).__name__}") from exc
    return held.fill_function() if isinstance(held, Coupling) else held


def record_class(field, keyed: bool = False):
    """The one record class the datamodel *field* holds, or, *keyed*, that each entry of the keyed collection it holds is; ``None`` for a field of any other type or of several record classes."""
    from pydantic import BaseModel

    hint = field.annotation
    kinds = typing.get_args(hint) or (hint,)
    if keyed:
        kinds = [typing.get_args(kind)[-1] for kind in kinds if typing.get_origin(kind) is dict]
    records = [t for t in kinds if isinstance(t, type) and issubclass(t, BaseModel)]
    return records[0] if len(records) == 1 else None


def fields(holder) -> dict:
    """The datamodel fields of *holder*, a record or a record class; none for anything else."""
    return getattr(holder if isinstance(holder, type) else type(holder), "model_fields", {})


def keyed_collection(steps):
    """The datamodel field declaring the keyed collection whose entry the last segment of *steps* (:func:`slot_path`) names, such as the ``parameters`` of ``dynamics.parameters.a``; ``None`` where that segment names a slot of a record."""
    if len(steps) < 2 or not isinstance(steps[-1][0], dict):
        return None
    owner, collection = steps[-2]
    return fields(owner).get(collection)


def slot_path(experiment, path: str) -> list | None:
    """``[(holder, segment), ...]`` along the dotted *path* into *experiment*: each holder is what the segment before it names (:func:`slot_step`), or, past a slot the experiment leaves unset, the record class the datamodel declares there. ``None`` where the first segment is no slot of the experiment, so the path names a model or coupling parameter.

    Raises:
        LookupError: A segment before the last names nothing on its holder.
    """
    segments = [s for s in str(path).split(".") if s]
    if not segments or segments[0] not in type(experiment).model_fields:
        return None
    steps, holder = [], experiment
    for segment in segments:
        steps.append((holder, segment))
        if len(steps) == len(segments):
            break
        held = None if isinstance(holder, type) else slot_step(holder, segment)
        field = fields(holder).get(segment)
        holder = held if held is not None else (record_class(field) if field is not None else None)
        if holder is None:
            raise LookupError(f"cannot resolve {segments[len(steps)]!r} past {'.'.join(segments[: len(steps)])!r}")
    return steps


def _slot_field(experiment, path: str):
    """The datamodel field the dotted *path* ends on (:func:`slot_path`), that of the keyed collection for an entry of one, ``None`` for a model, coupling or network parameter (``network.<name>``) and for a path that names no slot."""
    try:
        steps = slot_path(experiment, path)
    except LookupError:
        return None
    if steps is None:
        return None
    holder, leaf = steps[-1]
    return keyed_collection(steps) or fields(holder).get(leaf)


def takes_numbers(experiment, parameter: str) -> bool:
    """Whether every value of *parameter* is a number, read off its path alone: a name (:func:`pin_scope`), which sets the value of a parameter or an initial condition, or a slot path ending on the value of a parameter, ``<record>.parameters.<p>.value``, so ``a``, ``Generic2dOscillator.a`` and ``dynamics.parameters.a.value`` all take a number."""
    segments = str(parameter).split(".")
    return pin_scope(experiment, parameter)[0] != "slot" or (segments[-3:-2] == ["parameters"] and segments[-1] == "value")


def slot_type(experiment, parameter: str) -> type:
    """The type a pin of *parameter* sets on *experiment*: ``float`` for the value of a parameter however its path spells it (:func:`takes_numbers`) and for an initial condition, else that of the slot its dotted path ends on (:func:`slot_path`), ``int`` for ``execution.random_seed`` and ``str`` for ``execution.backend``, ``object`` for a record or a slot of any other type."""
    field = None if takes_numbers(experiment, parameter) else _slot_field(experiment, parameter)
    if field is None:
        return float
    kinds = [arg for arg in typing.get_args(field.annotation) if arg is not type(None)] or [field.annotation]
    return kinds[0] if len(kinds) == 1 and kinds[0] in (int, float, bool, str) else object


def pin_scope(experiment, parameter: str) -> tuple[str | None, str | None, str]:
    """Where a pin of *parameter* writes on *experiment*, as ``(scope, key, leaf)``: ``slot`` for a path whose first segment is a slot of the experiment, set as written, except ``network.<p>`` naming no slot of the network, a parameter of the network, scope ``network``, so whether a path is a slot path is read off the path alone; any other path as the axis classifier of a rendered sweep reads it (:func:`tvbo.specify.elaboration.exploration.axis_scope`), over the experiment's couplings, its active external inputs (:func:`tvbo.specify.elaboration.stimuli.active_stimulus_events`) and its dynamics, a coupling's *key* the one the network holds it under, the default coupling named by its key or its name, and an external input's the one the experiment's ``events`` holds it under."""
    from tvbo.specify.elaboration.connections import network_couplings
    from tvbo.specify.elaboration.exploration import axis_scope
    from tvbo.specify.elaboration.stimuli import active_stimulus_events
    from tvbo.specify.records import keyed_items

    segments = str(parameter).split(".")
    network = getattr(experiment, "network", None)
    if (
        segments[0] == "network"
        and len(segments) == 2
        and segments[1] not in fields(record_class(type(experiment).model_fields["network"]))
    ):
        return "network", None, segments[1]
    if segments[0] in type(experiment).model_fields:
        return "slot", None, str(parameter)
    declared = network_couplings(network)
    couplings = {key: key for key in declared}
    if declared:
        default = next(iter(declared))
        couplings.setdefault(str(getattr(declared[default], "name", None) or default), default)
    active = active_stimulus_events(experiment)
    events = {
        str(event.name): str(key)
        for key, event in keyed_items(getattr(experiment, "events", None), "events")
        if any(event is a for a in active)
    }
    scope, key, leaf = axis_scope(parameter, couplings=couplings, external=events, model=getattr(experiment, "dynamics", None))
    keys = {"coupling": couplings, "external": events}.get(scope)
    return scope, keys[key] if keys else key, leaf


def _number(value):
    """*value* as a float where it is text that spells a number, else as it is."""
    if not isinstance(value, str):
        return value
    try:
        return float(value)
    except ValueError:
        return value


def numbers_from_text(experiment) -> None:
    """Read as a float each value an axis of *experiment*'s explorations lists as text that spells a number, as YAML reads ``1e-3``, where the axis's slot is numeric: on every axis of an exploration the backend evaluates in one program, and on a whole-run axis whose slot is a number (:func:`slot_type`), a model, coupling or network parameter among them. Text stays text on any other slot, and a value's label (:func:`axis_labels`) is the value as read."""
    from tvbo.specify.records import keyed_items

    for _, expl in keyed_items(getattr(experiment, "explorations", None), "explorations"):
        whole_run = runs_each_cell(expl)
        for key, axis in keyed_items(getattr(expl, "space", None), "space"):
            values = getattr(axis, "explored_values", None) or []
            parameter = str(getattr(axis, "parameter", None) or key)
            if any(isinstance(v, str) for v in values) and (not whole_run or slot_type(experiment, parameter) in (int, float)):
                axis.explored_values = [_number(v) for v in values]


def refuse_whole_run_values(experiment) -> None:
    """Refuse on an exploration of *experiment* the backend evaluates in one program what only a whole-run exploration sets: a value its axis lists (``explored_values``) that is no number, and ``explored_labels``.

    Raises:
        ValueError: Naming the exploration and the axis.
    """
    from tvbo.specify.records import keyed_items

    for name, expl in keyed_items(getattr(experiment, "explorations", None), "explorations"):
        if runs_each_cell(expl):
            continue
        for key, axis in keyed_items(getattr(expl, "space", None), "space"):
            listed = [v for v in getattr(axis, "explored_values", None) or [] if not isinstance(v, float)]
            if listed or getattr(axis, "explored_labels", None):
                raise ValueError(
                    f"exploration {name!r} sweeps axis {str(getattr(axis, 'parameter', key))!r} in one program, which sets numbers, and it lists {listed or '`explored_labels`'}. Values of any other type are set by an exploration whose every cell is a whole run (`each_cell: run`)."
                )


def refuse_unexpanded_run_cells(experiment) -> None:
    """Raise where *experiment* still holds a run exploration, which no backend evaluates in one program: the one check every backend and every format that integrates share. A format that only states the experiment, its YAML, its openMINDS record or its report, holds the exploration as declared."""
    names = [name for name, _ in run_explorations(experiment)]
    if names:
        raise ValueError(
            f"exploration {', '.join(map(repr, names))} runs each cell as a run of its own (`each_cell: run`), which no backend evaluates in one program. "
            "Run the experiment with `tvbo run`, which runs the cells one after another and gathers them, or through a Snakemake kit, which fans them out as jobs; "
            "to render or run one cell, pin its axes (`tvbo run --pin <axis>=<value>`)."
        )


def model_names(model) -> set[str]:
    """The names, lower-cased, that the prefix of a parameter's path (``<model>.<parameter>``) may call *model* by: its ``name`` and its ``label`` in any case, and the class the tvboptim code binds it to (:func:`tvbo.specify.records.get_func_name`). The axis classifier of the tvboptim template and a pin (:func:`tvbo.run.study.pins._set_axis_parameter`) read this one set."""
    return {
        str(n).lower()
        for n in (model.name, getattr(model, "label", None), get_func_name(model, fallback="GeneratedDynamics"))
        if n
    }


def swept_output(exploration) -> str | None:
    """The one variable the ``observable`` of *exploration* names, which each cell is reduced to; None where it names none, so a cell keeps every variable."""
    observable = getattr(exploration, "observable", None)
    named = (getattr(observable, key, None) for key in ("output", "function", "name"))
    return next((str(name) for name in named if name), None)


def cell_values(axis) -> list:
    """The value of each cell along *axis*: those it lists (``explored_values``), else the numbers its ``domain`` spans, none where it states neither."""
    return list(getattr(axis, "explored_values", None) or []) or list(domain_values(axis))


def domain_values(axis) -> tuple[float, ...]:
    """The numbers the ``domain`` of *axis* spans, as many as `tvbo.specify.elaboration.values.range_point_count` counts; empty without a domain."""
    from tvbo.specify.elaboration.values import range_point_count

    domain = getattr(axis, "domain", None)
    if domain is None:
        return ()
    lo, hi = float(getattr(domain, "lo", 0.0)), float(getattr(domain, "hi", 0.0))
    n = range_point_count(domain)
    if n <= 1:
        return (lo,)
    if getattr(domain, "log_scale", False):
        return tuple(np.logspace(np.log10(lo), np.log10(hi), n).tolist())
    return tuple(np.linspace(lo, hi, n).tolist())


def axis_kind_of(parameter_path: str) -> str:
    """Classify an exploration axis by its dotted parameter path.

    Examples:
        >>> axis_kind_of("ReducedWongWang.G")
        'parameters'
        >>> axis_kind_of("integrator.noise_seed")
        'noise_seed'
        >>> axis_kind_of("initial_conditions.x")
        'initial_conditions'
        >>> axis_kind_of("sample.subject_id")
        'subjects'
    """
    p = parameter_path.lower()
    if "noise_seed" in p or p.endswith(".seed"):
        return "noise_seed"
    if "initial_condition" in p or p.startswith("initial_conditions"):
        return "initial_conditions"
    if "subject" in p or "sample" in p:
        return "subjects"
    return "parameters"


def axis_values(axis):
    """The reference an exploration *axis* reads its points from, its ``values``, else ``None``.

    Refused, naming the axis: ``values`` on the seed axis (``execution.random_seed``), whose seeds are fixed when the code is generated, and ``values`` beside another source of points, ``explored_values``, ``domain``, ``element_domains`` or a ``builder``, one of which would otherwise be dropped.
    """
    values = getattr(axis, "values", None)
    if values is None:
        return None
    where = f"exploration axis {str(axis.parameter)!r}"
    if str(axis.parameter) == "execution.random_seed":
        raise ValueError(
            f"{where} reads its `values` when the experiment runs, but the seeds are fixed when the code is generated. State the seeds with `explored_values` or `domain`."
        )
    beside = [slot for slot in ("explored_values", "domain", "element_domains", "builder") if getattr(axis, slot, None)]
    if beside:
        raise ValueError(
            f"{where} declares `values` beside `{'`, `'.join(beside)}`, and an axis takes its points from one of them. Keep the one meant."
        )
    return values


def axis_references(explorations) -> tuple[list, list]:
    """The ``used:`` references the axes of *explorations* read when the experiment runs, each as ``(key, ref)`` under the key the generated run looks its array up by: the axes' own ``values`` (:func:`axis_values`) under the axis's name, and the builders' arguments under ``<axis>::<argument>``."""
    axes = [axis for expl in as_list(explorations) for axis in as_list(getattr(expl, "space", None))]
    values = [(str(axis.parameter), ref) for axis in axes if (ref := axis_values(axis)) is not None]
    arguments = [
        (f"{axis.parameter}::{key}", item.used)
        for axis in axes
        for key, item in keyed_items(getattr(getattr(axis, "builder", None), "arguments", None), "arguments")
        if getattr(item, "used", None) is not None
    ]
    return values, arguments


def axis_points(name: str, da) -> np.ndarray:
    """The points of the exploration axis *name* in *da*, the array its ``values`` reference reads: one per entry along the leading axis, or one point where the array holds one value.

    Refused: an array whose leading axis carries node labels (:func:`tvbo.specify.sources.node_order.node_axes`) while other axes follow it, which would sweep the nodes.
    """
    from tvbo.specify.sources.node_order import node_axes

    where = f"exploration axis {name!r}: its `values` reference"
    if da.ndim == 0:
        return np.asarray(da.values).reshape(1)
    if da.ndim > 1 and da.dims[0] in node_axes(da):
        raise ValueError(
            f"{where} reads an array on {list(da.dims)} whose leading axis {da.dims[0]!r} is labelled by node, and the leading axis gives the points, so the sweep would run over the nodes. Store the points on the leading axis."
        )
    return np.asarray(da.values)

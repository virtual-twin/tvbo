"""What sets off an event, which nodes a stimulus reaches and how strongly, what a model's events do to its states, and which of them a backend can apply after a step."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from tvbo.specify.records import as_list, keyed_items, normalize_params


def event_kind(event) -> str:
    """What sets off *event*, in one spelling: ``stimulus`` for a stimulation and for an event that states no type, else its type."""
    kind = str(getattr(event, "event_type", None) or "stimulus")
    return "stimulus" if "stimul" in kind else kind


def driving_events(experiment: Any) -> dict[str, Any]:
    """The events of the experiment that act on a state or an input of its model, stimuli and what a condition or a time triggers, by the key each is declared under."""
    events = keyed_items(getattr(experiment, "events", None), "events")
    return {str(key): event for key, event in events if event_kind(event) in ("stimulus", "continuous", "discrete")}


def redraws_its_nodes(event) -> bool:
    """Whether *event* draws the nodes it reaches anew for every trial, which a ``subset`` weight distribution declares."""
    return str(getattr(event.weight_distribution, "name", None) or "").lower() == "subset"


def resolve_events(experiment) -> None:
    """Lower each event that drives the model (`driving_events`) to the fields code generation reads. Lowering a lowered event changes nothing.

    - ``event_type`` takes the one spelling every backend compares against (`event_kind`).
    - ``target_variable`` becomes the event's ``name``, under which the generated code hands the signal to the model's equations.
    - A relative ``dataLocation`` is made absolute from the directory of the recipe, as a network's `data_file` is, since generated code runs from any working directory.
    - ``target_regions``, labels or indices, becomes the node indices ``nodes``; ``all`` leaves them unset, or every node where there are weights to align.
    - ``weights`` it does not state are read from ``weight_parameter``, else drawn from ``weight_distribution`` with the distribution's seed. A ``subset`` distribution stays as declared, since a stimulus draws its nodes anew for every trial.
    - The parameters of its equation join its own.

    Raises:
        ValueError: A ``weight_parameter`` names no value, a ``weight_distribution`` cannot be sampled, or the weights are not one per node.
    """
    from tvbo.specify.elaboration.generators.procedural import draw
    from tvbo.specify.sources import param_io

    events = driving_events(experiment)
    if not events:
        return
    n_nodes = experiment.network.number_of_nodes
    rows = {str(node.label): row for row, node in enumerate(experiment.network.nodes or [])}
    source_file = getattr(experiment, "_source_file", None)
    source_dir = Path(source_file).parent if source_file else None
    for key, event in events.items():
        event.event_type = event_kind(event)
        if event.target_variable:
            event.name = str(event.target_variable)
        if event.dataLocation and not Path(str(event.dataLocation)).is_absolute():
            event.dataLocation = str(((source_dir or Path.cwd()) / str(event.dataLocation)).resolve())
        nodes, weights = list(event.nodes or []), list(event.weights or [])
        targets = [str(target) for target in as_list(event.target_regions)]
        if targets and [target.lower() for target in targets] != ["all"]:
            nodes = [int(rows.get(target, target)) for target in targets]
        if event.weight_parameter is not None and not weights:
            values = param_io.resolve(event.weight_parameter, source_dir=source_dir, context=experiment)
            if values is None:
                raise ValueError(
                    f"event {key!r}: `weight_parameter` {str(event.weight_parameter.name or '<unnamed>')!r} declares no `value`, `source` or `producer`, so there is no weighting to read."
                )
            weights = np.asarray(values).ravel()
        distribution = event.weight_distribution
        if distribution is not None and not redraws_its_nodes(event) and not len(weights):
            try:
                weights = draw(distribution, (len(nodes) or n_nodes,), seed=distribution.seed)
            except ValueError as exc:
                raise ValueError(f"event {key!r}: `weight_distribution` cannot be sampled: {exc}") from exc
        if len(weights):
            nodes = nodes or list(range(n_nodes))
            if len(weights) != len(nodes):
                raise ValueError(
                    f"event {key!r} has {len(weights)} weights and targets {len(nodes)} node(s). A stimulus weighting is aligned with `nodes`, so the two must agree."
                )
            event.weights = [float(weight) for weight in weights]
        if nodes:
            event.nodes = nodes
        if event.parameters is None:
            event.parameters = {}
        for name, parameter in keyed_items(getattr(event.equation, "parameters", None), "parameters"):
            event.parameters.setdefault(name, parameter)  # in place: assigning a mapping turns the slot into a list


def affect_assignments(event) -> list[tuple[str, str]]:
    """The ``(lhs, rhs)`` assignments the affect of *event* makes, in declared order, each side stripped: ``v = c; u = u + d`` gives ``[("v", "c"), ("u", "u + d")]``."""
    affect = getattr(getattr(event, "affect", None), "rhs", None)
    pieces = (piece.split("=", 1) for piece in str(affect or "").split(";") if "=" in piece)
    return [(lhs.strip(), rhs.strip()) for lhs, rhs in pieces]


def pure_resets(assignments) -> set[str]:
    """The variables *assignments* set without reading them (``v = reset``, not ``w = w + b``): the ones a refractory period holds."""
    return {lhs for lhs, rhs in assignments if not re.search(r"\b" + re.escape(lhs) + r"\b", rhs)}


class ModelReset(NamedTuple):
    """One event of a model as a backend applies it after an integration step: its name, its condition and its assignments in declared order."""

    name: str
    condition: str
    assignments: list[tuple[str, str]]


def unapplied_event_reason(event, assignments, states, readable, kinds: str) -> str | None:
    """Why a backend cannot apply *event*, or None where it can: the backend tests a comparison as its condition, has no down-crossing for an ``affect_negative``, assigns only *states*, and evaluates only the names in *readable*, the *kinds* of variable its message names."""
    from sympy.core.relational import Relational

    from tvbo.specify.equations.expression import parse_eq

    condition = getattr(getattr(event, "condition", None), "rhs", None)
    if not condition:
        return "it declares no condition"
    parsed = parse_eq(event.condition, local_dict=readable)
    if not isinstance(parsed, Relational):
        return f"its condition {condition} is not a comparison"
    if getattr(getattr(event, "affect_negative", None), "rhs", None):
        return "it declares an affect_negative, a down-crossing a step has no point for"
    unassignable = [lhs for lhs, _ in assignments if lhs not in states]
    if unassignable:
        return f"it assigns {', '.join(unassignable)}, which is not a state variable"
    read = parsed.free_symbols.union(*(parse_eq(rhs, local_dict=readable).free_symbols for _, rhs in assignments))
    unread = sorted({s.name for s in read} - set(readable))
    if unread:
        return f"it reads {', '.join(unread)}, which is not {kinds}"
    return None


def post_step_resets(dynamics, backend: str) -> list[ModelReset]:
    """The events of *dynamics* that carry an affect, read as a *backend* that applies them after each integration step reads them, or raise naming the event it cannot apply.

    Such a backend tests the condition on the stepped state and, where it holds, makes the assignments in declared order. It applies an event whose condition is a comparison, which declares no ``affect_negative``, and whose assignments set state variables of *dynamics* from its state variables and parameters. Any other event is refused by its declaration, under whatever name the model carries, and so is any such event of a model with more than one mode.
    """
    import sympy as sp

    states = list(getattr(dynamics, "state_variables", None) or {})
    readable = {name: sp.Symbol(name) for name in [*states, *normalize_params(getattr(dynamics, "parameters", None))]}
    resets = []
    for name, event in keyed_items(getattr(dynamics, "events", None), "events"):
        assignments = affect_assignments(event)
        if not assignments:
            continue
        reason = unapplied_event_reason(event, assignments, states, readable, "a state variable or a parameter")
        if reason:
            raise NotImplementedError(
                f"the {backend} backend applies a model's event where its condition holds after an integration step, and cannot apply event {str(name)!r}, which sets {event.affect.rhs}: {reason}."
            )
        resets.append(ModelReset(str(name), str(event.condition.rhs), assignments))
    modes = int(getattr(dynamics, "number_of_modes", None) or 1)
    if modes > 1:
        refuse_model_events(
            resets, backend, f"its model has {modes} modes, and a mode axis gives the condition no one value per node"
        )
    return resets


def refuse_model_events(resets, backend: str, why: str) -> None:
    """Raise naming the first of *resets* where *backend*, in the setting *why* describes, cannot apply events after each step."""
    if resets:
        raise NotImplementedError(
            f"the {backend} backend cannot apply event {resets[0].name!r} ({resets[0].condition}): {why}."
        )


def is_data_driven_event(event: Any) -> bool:
    """True when an event's signal is read from a file and interpolated, rather than evaluated from an equation.

    Such an event is emitted as a ``DataInput`` subclass, so the module that holds it needs that import; a condition-triggered event keeps its own bespoke class whatever it carries.
    """
    return event_kind(event) not in ("continuous", "discrete") and bool(getattr(event, "dataLocation", None))

"""What a model's events do to its states, and which of them a backend can apply after a step."""

from __future__ import annotations

import re
from typing import Any, NamedTuple

from tvbo.specify.records import keyed_items, normalize_params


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
    if str(getattr(event, "event_type", "stimulus")) in ("continuous", "discrete"):
        return False
    return bool(getattr(event, "dataLocation", None))

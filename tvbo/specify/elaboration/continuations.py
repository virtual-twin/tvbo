"""What a continuation refers to: the model it runs on, and the special points its branches start from and its result names."""

from __future__ import annotations

from tvbo.specify.datamodel.dialect_tables import SPECIAL_POINT_CODES


def special_point_code(label) -> str | None:
    """The canonical code (``LP``, ``HB``, ``BP``) of the special point *label* names, in any spelling the bifurcation taxonomy lists (``ontology/tvb-o-bifurcation.ttl``); None for a name it does not."""
    return SPECIAL_POINT_CODES.get(str(label).strip().lower().replace("_", "-"))


def continued_dynamics(experiment, continuation):
    """The `Dynamics` *continuation* of *experiment* runs on: the one it names, which is how it picks one of the several a network holds, else the experiment's.

    Raises:
        ValueError: It names one that is neither the experiment's nor its network's, or names none and the experiment has none.
    """
    named = getattr(continuation, "dynamics", None)
    if named:
        held = dict(getattr(experiment.network, "dynamics", None) or {}) if experiment.network else {}
        if experiment.dynamics is not None:
            held[str(experiment.dynamics.name)] = experiment.dynamics
        if str(named) not in held:
            raise ValueError(
                f"Continuation names dynamics {str(named)!r}, which is neither the experiment's nor one of its network's."
            )
        return held[str(named)]
    if experiment.dynamics is None:
        raise ValueError(f"Cannot resolve dynamics for continuation {continuation!r}.")
    return experiment.dynamics

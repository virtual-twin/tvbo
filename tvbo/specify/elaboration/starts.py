"""How a value that is not a plain number starts: drawn, sourced from a file or computed over time, and which declaration of it holds."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, NamedTuple

import numpy as np

from tvbo.specify.elaboration.connections import network_couplings
from tvbo.specify.elaboration.distributions import (
    distribution_family,
    resolve_distribution,
    samples_over_time,
    samples_per_trial,
)
from tvbo.specify.elaboration.nodes import dynamics_library, node_declared_parameters
from tvbo.specify.elaboration.stimuli import stimulus_of_time
from tvbo.specify.records import keyed_items


class StartKind(StrEnum):
    """What a backend must do to honour a `tvbo.specify.elaboration.starts.ParameterStart`: draw a dynamics parameter per node, draw a coupling parameter per node or per connection, evaluate a parameter's equation once, or draw a start again for each trial of an `n_trials` ensemble; or, for a distribution declared with ``axis: time``, draw again at every step a dynamics parameter (``TIME``), a coupling parameter (``COUPLING_TIME``), the one such parameter of a stimulus whose signal is an equation of time (``STIMULUS_TIME``), or any other event's (``EVENT_TIME``: a state-triggered, recorded or sourced event's, or one of several on one event). ``tuple(StartKind)`` is every kind, and each value is the `BackendCapability` a backend lists under `supports` to honour it."""

    NODE = "ParameterStartNode"
    COUPLING = "ParameterStartCoupling"
    EQUATION = "ParameterStartEquation"
    TRIAL = "ParameterStartTrial"
    TIME = "ParameterStartTime"
    COUPLING_TIME = "ParameterStartCouplingTime"
    STIMULUS_TIME = "ParameterStartStimulusTime"
    EVENT_TIME = "ParameterStartEventTime"


class ParameterStart(NamedTuple):
    """One dynamics, coupling or event parameter whose value is declared by something other than a literal: a distribution, or an equation.

    ``kind`` is the `StartKind` a backend must honour: a dynamics parameter drawn per node, a coupling parameter drawn per node or per connection, or an equation evaluated once from the other parameters of its owner. A draw whose distribution declares ``axis: trial`` is drawn again for each trial of an ``n_trials`` ensemble (`per_trial`), which a backend honours only by listing `StartKind.TRIAL` as well. A distribution declared with ``axis: time`` is drawn again at every step (`per_step`), by the kind its owner gives it.
    """

    owner_kind: str
    owner: str
    name: str
    kind: StartKind
    parameter: Any

    @property
    def per_trial(self) -> bool:
        """Whether the start is a draw redrawn for each trial of an ``n_trials`` ensemble."""
        return self.kind != StartKind.EQUATION and samples_per_trial(self.parameter.distribution)

    @property
    def per_step(self) -> bool:
        """Whether the start is a draw redrawn at every integration step, a stochastic input."""
        return self.kind in (StartKind.TIME, StartKind.COUPLING_TIME, StartKind.STIMULUS_TIME, StartKind.EVENT_TIME)

    @property
    def named(self) -> str:
        """The parameter with its owner, as a message names it."""
        return f"parameter {self.name!r} of {self.owner_kind} {self.owner!r}"

    @property
    def label(self) -> str:
        """The parameter as a message names it, with what it declares."""
        sampled = f"a distribution sampled over {'time' if self.per_step else 'space'}"
        declares = "an equation" if self.kind == StartKind.EQUATION else sampled
        return f"{self.named} ({declares}{', drawn per trial' if self.per_trial else ''})"


def declared_parameters(experiment) -> list[tuple[str, str, str, Any]]:
    """Every parameter of *experiment*'s dynamics and couplings as ``(owner_kind, owner, name, parameter)``, in declaration order."""
    owners = [("dynamics", str(name), dyn) for name, dyn in dynamics_library(experiment).items()]
    owners += [("coupling", str(key), c) for key, c in network_couplings(getattr(experiment, "network", None)).items()]
    return [
        (owner_kind, owner, str(getattr(parameter, "name", None) or key), parameter)
        for owner_kind, owner, holder in owners
        for key, parameter in keyed_items(getattr(holder, "parameters", None), "parameters")
    ]


SPACE_KINDS = {"dynamics": StartKind.NODE, "coupling": StartKind.COUPLING}


TIME_KINDS = {"dynamics": StartKind.TIME, "coupling": StartKind.COUPLING_TIME}


def event_draws_over_time(experiment) -> list[ParameterStart]:
    """Every event parameter of *experiment* whose distribution declares ``axis: time``: `StartKind.STIMULUS_TIME` where it is the only one of a stimulus that is an equation of time (`stimulus_of_time`), else `StartKind.EVENT_TIME`, so that which of several is drawn never rests on declaration order."""
    found = []
    for key, event in keyed_items(getattr(experiment, "events", None), "events"):
        over_time = [
            (str(getattr(p, "name", None) or name), p)
            for name, p in keyed_items(getattr(event, "parameters", None), "parameters")
            if samples_over_time(getattr(p, "distribution", None))
        ]
        kind = StartKind.STIMULUS_TIME if len(over_time) == 1 and stimulus_of_time(event) else StartKind.EVENT_TIME
        found += [ParameterStart("event", str(key), name, kind, p) for name, p in over_time]
    return found


def parameter_starts(experiment) -> list[ParameterStart]:
    """Every parameter of *experiment*'s dynamics and couplings that declares where its value starts, and every event parameter drawn over time (`event_draws_over_time`), in declaration order.

    A parameter with an ``equation`` is listed as ``equation`` whatever else it declares, so a backend that cannot evaluate one refuses it; a parameter with a ``distribution`` is a draw, over space or, declared with ``axis: time``, again at every step (`TIME_KINDS`).
    """
    found = []
    for owner_kind, owner, name, parameter in declared_parameters(experiment):
        distribution = getattr(parameter, "distribution", None)
        if getattr(parameter, "equation", None) is not None:
            found.append(ParameterStart(owner_kind, owner, name, StartKind.EQUATION, parameter))
        elif distribution is not None:
            kind = (TIME_KINDS if samples_over_time(distribution) else SPACE_KINDS)[owner_kind]
            found.append(ParameterStart(owner_kind, owner, name, kind, parameter))
    return found + event_draws_over_time(experiment)


def value_elsewhere(parameter: Any, owner_kind: str, name: str, experiment: Any) -> str | None:
    """Where the network takes the value of the parameter *name* of a dynamics or coupling (*owner_kind*) from, other than its declaration, or None.

    A `source` or `producer`, a `used` reference, a `measure` read under ``initial_state.method: from_experiment``, or, for a dynamics parameter, a value a node of the network declares for it (`node_declared_parameters`). Each replaces whatever `value`, distribution or equation the parameter declares.
    """
    from tvbo.specify.sources import param_io

    initial = getattr(experiment, "initial_state", None)
    if param_io.is_lazy(parameter):
        return "a `source` or `producer`"
    if getattr(parameter, "used", None) is not None:
        return "a `used` reference"
    if getattr(parameter, "measure", None) and str(getattr(initial, "method", "") or "") == "from_experiment":
        return "a `measure` read from the experiment the initial state names"
    if owner_kind == "dynamics" and name in node_declared_parameters(getattr(experiment, "network", None)):
        return "per-node values on the network's nodes"
    return None


def _other_declaration(start: ParameterStart, experiment: Any) -> str | None:
    """What else declares the value of a parameter that declares its start, or None: a parameter has one definition."""
    parameter = start.parameter
    if start.kind == StartKind.EQUATION and getattr(parameter, "value", None) is not None:
        return "a `value`"
    if start.kind == StartKind.EQUATION and getattr(parameter, "distribution", None) is not None:
        return "a `distribution`"
    return value_elsewhere(parameter, start.owner_kind, start.name, experiment)


def refuse_second_definition(start: ParameterStart, experiment: Any) -> None:
    """Raise where a parameter that declares its start declares its value a second time (`_other_declaration`), on every backend that honours the start."""
    also = _other_declaration(start, experiment)
    if also is not None:
        inherited = " `value: null` clears a value inherited through a merge key." if also == "a `value`" else ""
        raise ValueError(
            f"{start.label}: the parameter also declares {also}, and a parameter has one definition. Keep one of the two.{inherited}"
        )


def refuse_state_distribution(state_variables, backend: str, reason: str) -> None:
    """Raise where any of *state_variables*, a mapping by name, declares an initial-state distribution the *backend* has no place for, saying why in *reason*."""
    drawn = [str(name) for name, sv in state_variables.items() if getattr(sv, "distribution", None)]
    if drawn:
        raise NotImplementedError(
            f"the {backend} backend {reason}, so the initial-state distribution declared on {', '.join(map(repr, drawn))} cannot reach the run. "
            "Run the experiment on a backend that draws it for each node (tvb, jax, tvboptim), or declare an initial value instead."
        )


def baked_opening(model, seed: int, backend: str, instances: int = 1) -> dict[str, float]:
    """The state *model* opens on, one number per state variable, for a backend that writes the opening into what it renders: the draw `get_initial_values` makes on *seed*, the run's seed (`run_seed`), as tvb and jax open, each declared distribution drawn and every other variable at its initial value.

    The render gives each of the *instances* it builds of *model* that one opening, so a distribution on a model built more than once, which tvb and jax draw apart for each node, is refused (`refuse_state_distribution`).
    """
    state_variables = model.state_variables or {}
    if instances > 1:
        refuse_state_distribution(
            state_variables,
            backend,
            f"writes one opening per state variable, shared by all {instances} instances of the model",
        )
    values = np.asarray(model.get_initial_values(seed=seed), dtype=float).ravel()
    return dict(zip(state_variables, map(float, values), strict=True))


def start_draw(start: ParameterStart, random_seed: int) -> tuple[str, dict[str, Any]]:
    """The family a drawn parameter start draws from and its resolved distribution (`resolve_distribution`), on every backend that draws one.

    Refused, by name: a name no draw implements, a bound or a moment the family needs and the distribution does not declare, bounds in the wrong order or a spread that is not positive, and a `domain` on a normal, which is unbounded and would ignore it.
    """
    distribution = start.parameter.distribution
    spec = resolve_distribution(distribution, random_seed, bounds=(None, None))
    family = distribution_family(spec["dist"])
    needs = {"uniform": ("lo", "hi"), "normal": ("mean", "std"), "truncated_normal": ("lo", "hi", "mean", "std")}.get(family)
    if needs is None:
        raise ValueError(
            f"{start.label}: no draw is implemented for the distribution {getattr(distribution, 'name', None)!r}. Declare Uniform, Normal (Gaussian) or TruncatedNormal."
        )
    missing = [field for field in needs if spec[field] is None]
    if missing:
        raise ValueError(
            f"{start.label}: a {family.replace('_', ' ')} draw needs {', '.join(needs)}, and the distribution declares no {', '.join(missing)} "
            "(`domain: {lo, hi}` for the bounds, `parameters: {mean, std}` for the moments)."
        )
    if ("lo" in needs and not spec["lo"] < spec["hi"]) or ("std" in needs and not spec["std"] > 0):
        raise ValueError(
            f"{start.label}: the distribution needs lo < hi and std > 0, and declares { ({k: spec[k] for k in needs}) }."
        )
    if family == "normal" and getattr(distribution, "domain", None) is not None:
        raise ValueError(
            f"{start.label}: a normal draw is unbounded, so the `domain` the distribution declares would be ignored. Declare TruncatedNormal to draw inside the domain, or drop the domain."
        )
    return family, spec

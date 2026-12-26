"""The stimuli and other events a tvboptim program integrates as external inputs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from tvbo.generate.backends.tvboptim.literals import shape_ndim
from tvbo.generate.backends.tvboptim.starts import draw_expression
from tvbo.generate.printing.code import render_expression
from tvbo.generate.printing.template_helpers import docstring_text
from tvbo.specify.elaboration.distributions import samples_over_time
from tvbo.specify.elaboration.events import is_data_driven_event
from tvbo.specify.elaboration.starts import StartKind, event_draws_over_time, start_draw
from tvbo.specify.elaboration.stimuli import active_stimulus_events


def external_inputs(experiment) -> dict[str, Any]:
    """The events a run integrates.

    One drawn per step needs the step-time freeze of a stochastic parameter, since a solver of several stages must see one sample per step. ``subset_mask_events`` draw a random set of nodes per trial and ``trial_bank_events`` play one recorded trial per member of an ensemble, both chosen through ``state.external.<name>.trial``.
    """
    events = active_stimulus_events(experiment)
    parameters = [dict(getattr(event, "parameters", None) or {}) for event in events]

    def weighting(event) -> str:
        return str(getattr(getattr(event, "weight_distribution", None), "name", None) or "").lower()

    return {
        "stimulus_events": events,
        "has_stimulus_events": bool(events),
        "has_data_events": any(map(is_data_driven_event, events)),
        "has_stochastic_stimulus": any(
            samples_over_time(getattr(parameter, "distribution", None)) for held in parameters for parameter in held.values()
        ),
        "subset_mask_events": [event for event in events if weighting(event) == "subset"],
        "trial_bank_events": [
            event
            for event, held in zip(events, parameters, strict=True)
            if getattr(held.get("data"), "used", None) is not None
        ],
    }


def input_classes(experiment, model, stimulus_events, state_names, n_nodes, settle, random_seed) -> dict[str, Any]:
    """The class of each event a run integrates (``input_classes``), by what its signal comes from (``kind``): ``triggered`` by a condition on the state, ``recorded`` by another run, read from a ``file``, or an ``equation`` of time.

    A parameter with a value per node repeats its default for each, so a sweep, a fit or a gradient writes each node's. ``mask`` is what each node receives: the weight of a node the event names, 1 where it weights none, and all nodes alike where it names none.

    Raises:
        NotImplementedError: Several events drive one variable.
        ValueError: An event states its signal twice, or a parameter nothing would read.
    """
    driven = [str(event.name) for event in stimulus_events]
    if twice := sorted({name for name in driven if driven.count(name) > 1}):
        raise NotImplementedError(
            f"several stimuli drive {', '.join(twice)}, and tvboptim takes one input per variable. State their sum in one event, or run it on python, jax or tvb."
        )
    functions = {str(name): str(name) for held in (model.functions, experiment.functions) for name in held or {}}
    draws = {
        id(start.parameter): start for start in event_draws_over_time(experiment) if start.kind == StartKind.STIMULUS_TIME
    }

    def code(expr, names) -> str:
        return render_expression(expr, format="jax", user_functions=functions, parameters=names)

    def default(parameter, fallback=0.0) -> str:
        value = fallback if parameter is None or parameter.value is None else float(parameter.value)
        shape = str(getattr(parameter, "shape", None) or "")
        return f"jnp.full(({n_nodes},), {value})" if shape_ndim(shape) == 1 and "n_nodes" in shape else f"{value}"

    def described(event):
        weights, nodes = list(event.weights or []), list(event.nodes or [])
        parameters = dict(event.parameters or {})
        kind, signal = _signal(event, parameters)
        emitted = {
            "triggered": lambda: _triggered(event, parameters, state_names, code, default),
            "recorded": lambda: _played(event, parameters, default, {"data", "channel"}),
            "file": lambda: _played(event, parameters, default, set()),
            "equation": lambda: _of_time(event, parameters, draws, random_seed, code, default),
        }[kind]()
        drawn = _drawn_nodes(event, nodes, weights, n_nodes, experiment)
        if drawn and kind != "equation":
            raise ValueError(
                f"event {str(event.name)!r} declares a `subset` weight_distribution, which is implemented for a stimulus that is an equation of time, and its signal is {signal}."
            )
        return SimpleNamespace(
            name=str(event.name),
            kind=kind,
            description=docstring_text(event.description or event.label or _DESCRIPTIONS[kind]),
            mask=_node_mask(nodes, weights),
            nodes=nodes,
            drawn_nodes=drawn,
            **emitted,
        )

    return {
        "input_classes": [described(event) for event in stimulus_events],
        "input_steps": round((settle["transient_time"] + settle["duration"]) / settle["dt"]) + 2,
        "input_steps_per_time": 1.0 / settle["dt"],
    }


_DESCRIPTIONS = {
    "triggered": "Condition-triggered input.",
    "recorded": "Sourced data-driven stimulus.",
    "file": "Data-driven stimulus.",
    "equation": "Time-dependent external input.",
}
"""What the class of an event that describes itself nowhere says of it, by its kind."""


def _signal(event, parameters) -> tuple[str, str]:
    """What the signal of *event* comes from, as its kind and in words."""
    if str(event.event_type or "stimulus") in ("continuous", "discrete"):
        return "triggered", "triggered by a condition"
    recorded = parameters.get("data")
    if recorded is not None and getattr(recorded, "used", None) is None:
        raise ValueError(
            f"event {str(event.name)!r} declares a `data` parameter without `used:`; a data-driven stimulus reads its samples either from `dataLocation` (a file) or from a `data` parameter sourcing another run's output."
        )
    if recorded is not None and event.dataLocation:
        raise ValueError(
            f"event {str(event.name)!r} declares both `dataLocation` and a sourced `data` parameter; the samples must come from one."
        )
    if recorded is not None:
        return "recorded", "another run's recording"
    return ("file", f"read from {event.dataLocation!r}") if event.dataLocation else ("equation", "an equation of time")


def _node_mask(nodes, weights) -> str:
    """The emitted weight of each node of an event that names *nodes*."""
    if not nodes:
        return "jnp.ones(network.graph.n_nodes)"
    named, given = ", ".join(map(str, nodes)), ", ".join(str(float(w)) for w in weights or [1.0] * len(nodes))
    return f"jnp.zeros(network.graph.n_nodes).at[jnp.array([{named}])].set(jnp.array([{given}]))"


def _number(parameters, name, fallback) -> float:
    """The value the event parameter *name* states, else *fallback*."""
    value = getattr(parameters.get(name), "value", None)
    return fallback if value is None else float(value)


def _triggered(event, parameters, state_names, code, default) -> dict[str, Any]:
    """An event that starts where its condition crosses zero, upward unless ``crossing`` is negative, within its window, and then runs its affect over ``tau``, the time since."""
    affect, condition = event.affect or event.equation, event.condition
    states = [str(state) for state in event.condition_states or []]
    if unknown := [state for state in states if state not in state_names]:
        raise ValueError(
            f"event {str(event.name)!r} tests a condition on {', '.join(unknown)}, which the model has no state variable for."
        )
    defaults = {k: default(p) for k, p in parameters.items() if k not in ("window_lo", "window_hi", "crossing")}
    waveform, tested = str(affect.rhs) if affect else "0.0", str(condition.rhs) if condition else "0.0"
    return {
        "waveform_text": waveform,
        "condition_text": tested,
        "defaults": defaults,
        "window": (_number(parameters, "window_lo", 0.0), _number(parameters, "window_hi", 1e30)),
        "direction": _number(parameters, "crossing", 1.0),
        "condition_rows": {state: state_names.index(state) for state in states},
        "waveform": code(waveform, [*defaults, "tau"]),
        "condition": code(tested, states) if states else "0.0",
    }


def _played(event, parameters, default, further) -> dict[str, Any]:
    """An event that plays samples, from a file or from another run's recording, where ``onset`` puts their start on the clock, ``amplitude`` is their gain, and, of a recording, ``channel`` is the column each node plays.

    Raises:
        ValueError: Nothing implements its interpolation, or it declares a parameter other than these and *further*, which no equation would read.
    """
    interpolation = str(event.interpolation or "linear")
    kinds = ("linear",) if further else ("linear", "cubic")
    if interpolation not in kinds:
        raise ValueError(
            f"event {str(event.name)!r} declares interpolation {interpolation!r}; a stimulus that plays {'a recording' if further else 'a file'} takes {' or '.join(kinds)} interpolation."
        )
    read = {"onset", "amplitude", *further}
    if unread := sorted(set(parameters) - read):
        raise ValueError(
            f"event {str(event.name)!r} plays samples and declares parameter(s) {', '.join(unread)}, which nothing evaluates. It takes {', '.join(sorted(read))}; a parameter its signal depends on belongs in an `equation:` stimulus."
        )
    channel = getattr(parameters.get("channel"), "value", None)
    return {
        "location": event.dataLocation,
        "sampling_rate": float(event.sampling_rate or 1.0),
        "interpolation": interpolation,
        "onset": _number(parameters, "onset", 0.0),
        "amplitude": default(parameters.get("amplitude"), 1.0),
        "channel": None
        if channel is None
        else [float(v) for v in (channel if isinstance(channel, (list, tuple)) else [channel])],
    }


def _of_time(event, parameters, draws, random_seed, code, default) -> dict[str, Any]:
    """An event whose signal is an equation of time. ``draw`` is its one parameter drawn afresh at every step, as its name and the emitted draw of the whole sequence under the run's seed, which a study rebuilds from the same seed and moments; the others are its defaults."""
    drawn = next((name for name, parameter in parameters.items() if id(parameter) in draws), None)
    draw = None
    if drawn is not None:
        family, spec = start_draw(draws[id(parameters[drawn])], random_seed)
        moments = {field: spec[field] for field in ("lo", "hi", "mean", "std")}
        draw = drawn, draw_expression(family, f"jax.random.key({spec['seed']})", "(self.STOCH_N_STEPS,)", **moments)
    defaults = {name: default(parameter) for name, parameter in parameters.items() if name != drawn}
    return {
        "text": str(event.equation.rhs) if event.equation else "0.0",
        "defaults": defaults,
        "draw": draw,
        "signal": code(event.equation or "0.0", [*defaults, *([drawn] if drawn else []), "t"]),
    }


def _drawn_nodes(event, nodes, weights, n_nodes, experiment) -> SimpleNamespace | None:
    """The nodes a ``subset`` weight distribution draws anew in each trial, without replacement from *nodes* or from all: how many, under which seed and for how many trials."""
    distribution = event.weight_distribution
    if str(getattr(distribution, "name", None) or "").lower() != "subset":
        return None
    if weights:
        raise ValueError(
            f"event {str(event.name)!r} declares both `weights` and a `subset` weight_distribution; the per-trial mask is uniform over the drawn regions, so the declared weighting would be discarded. Declare one or the other."
        )
    pool = [int(node) for node in nodes]
    fraction = _number(dict(distribution.parameters or {}), "fraction", 0.1)
    return SimpleNamespace(
        pool=pool,
        count=max(1, round(fraction * (len(pool) or n_nodes))),
        seed=int(distribution.seed or 0),
        n_trials=max([int(sweep.n_trials or 1) for sweep in (experiment.explorations or {}).values()], default=1),
    )

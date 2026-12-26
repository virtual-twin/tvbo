"""A stimulus written into the equations of the model it drives, for a backend that integrates equations and no inputs."""

from __future__ import annotations

import copy
import re
from typing import Any

from tvbo.specify.elaboration.distributions import samples_over_time
from tvbo.specify.records import keyed_items


def write_out_stimuli(experiment):
    """*experiment* with every stimulus event that is an equation of time (`is_equation_of_time`) stated by the models it drives, in a new record; the same object where it declares none.

    The event ``pulse`` becomes the derived variable ``pulse_signal`` of each driven model, over the event's parameters as ``pulse_<parameter>``. Where it does not reach every node alike, it is multiplied by the parameter ``pulse_weight``, which the network's nodes set: the event's weight at the nodes it names, zero elsewhere. A name a driven model already declares gains underscores. The event's name, which `target_variable` replaces, says what it drives: a state variable gains the signal in its derivative, a coupling input gains it on top of what the network sends, and any other name an equation reads, declared as a parameter or not at all, is the signal. Several events of one name add up.

    An event that follows a state, plays a recording, or draws a parameter at each step or its regions for each trial stays an event, for a backend that integrates it as one.
    """
    from tvbo.specify.elaboration.elaborate import shared_copy
    from tvbo.specify.elaboration.nodes import dynamics_library
    from tvbo.specify.elaboration.stimuli import active_stimulus_events

    if not any(map(is_equation_of_time, active_stimulus_events(experiment))):
        return experiment
    experiment = shared_copy(experiment)
    models = dynamics_library(experiment)
    driven: dict[str, list] = {}
    for event in filter(is_equation_of_time, active_stimulus_events(experiment)):
        driven.setdefault(str(event.name), []).append(event)
    for name, events in driven.items():
        reached = [model for model in models.values() if drives(events[0], model)]
        signals = [_state_signal(experiment, event, reached, next(iter(models))) for event in events]
        for model in reached:
            _drive(model, name, " + ".join(signals))
    written = {id(event) for events in driven.values() for event in events}
    for key in [key for key, event in experiment.events.items() if id(event) in written]:
        del experiment.events[key]
    return experiment


def drives(event, model) -> bool:
    """Whether the stimulus *event* reaches *model*: its name is a state variable of the model or is read by one of its equations."""
    name = str(event.name)
    return name in model.state_variables or any(re.search(_read(name), text) for _, _, text in _equations(model))


def refuse_unread_stimuli(experiment) -> None:
    """Raise where a stimulus event of *experiment* names nothing the models read (`drives`), which would run as if it were not declared, or a variable a model computes itself.

    Raises:
        ValueError: Such an event, by its name and that of each model.
    """
    from tvbo.specify.elaboration.nodes import dynamics_library
    from tvbo.specify.elaboration.stimuli import active_stimulus_events

    models = dynamics_library(experiment).values()
    for event in active_stimulus_events(experiment) if models else ():
        if "stimul" not in str(event.event_type):
            continue
        for model in models:
            if event.name in model.derived_variables or event.name in model.derived_parameters:
                raise ValueError(
                    f"the stimulus {event.name!r} drives a variable {model.name!r} computes by an equation of its own. Add a name to that equation and drive that one, or drive a state variable."
                )
        if not any(drives(event, model) for model in models):
            raise ValueError(
                f"the stimulus {event.name!r} drives nothing: no equation of {', '.join(repr(model.name) for model in models)} reads {event.name!r}, and it is no state variable. An event drives what it is named after, or its `target_variable`."
            )


def is_equation_of_time(event) -> bool:
    """Whether the signal of *event* is one equation of the time, the same in every trial and with no parameter drawn at each step."""
    redrawn = str(getattr(event.weight_distribution, "name", None) or "").lower() == "subset"
    drawn = any(samples_over_time(parameter.distribution) for parameter in event.parameters.values())
    return stimulus_of_time(event) and event.equation is not None and not redrawn and not drawn


def _weights(event, network) -> list[float]:
    """What the signal of *event* is multiplied by at each node of *network*, in declaration order."""
    from tvbo.specify.elaboration.nodes import declared_node_count

    count = declared_node_count(network)
    if not event.nodes:
        return [1.0] * count
    weights = [0.0] * count
    for row, weight in zip(event.nodes, event.weights or [1.0] * len(event.nodes), strict=True):
        weights[int(row)] = float(weight)
    return weights


def _state_signal(experiment, event, models: list, default: str) -> str:
    """State the signal of *event* in each of *models* as `write_out_stimuli` describes it, and return the expression that reads it."""
    from tvbo.specify.datamodel import DerivedVariable, Parameter
    from tvbo.specify.elaboration.elaborate import texts
    from tvbo.specify.records import declared_names

    key = next(str(key) for key, declared in experiment.events.items() if declared is event)
    taken = {name for model in models for name in declared_names(model)}

    def named(suffix):
        name = f"{key}_{suffix}"
        while name in taken:
            name += "_"
        taken.add(name)
        return name

    signal = named("signal")
    own = {str(parameter): named(parameter) for parameter in event.parameters}
    equation = copy.deepcopy(event.equation)
    equation.parameters = {}
    for part, slot, text in texts(equation):
        setattr(part, slot, re.sub(r"(?<![\w.])[A-Za-z_]\w*\b(?!\s*\()", lambda symbol: own.get(symbol[0], symbol[0]), text))
    called = {name: f for name, f in experiment.functions.items() if any(_calls(name, text) for *_, text in texts(equation))}
    weights = _weights(event, experiment.network)
    weight = named("weight") if set(weights) != {1.0} else None
    for model in models:
        for parameter, renamed in own.items():
            stated = copy.deepcopy(event.parameters[parameter])
            stated.name, stated.shape = renamed, None
            model.parameters[renamed] = stated
        if weight:
            model.parameters[weight] = Parameter(name=weight, value=weights[0] if len(set(weights)) == 1 else 0.0)
        model.functions.update({name: f for name, f in called.items() if name not in model.functions})
        stated = DerivedVariable(name=signal, equation=copy.deepcopy(equation), description=event.description)
        model.derived_variables[signal] = stated
    if len(set(weights)) > 1:
        _weigh_nodes(experiment.network, weight, weights, {model.name for model in models}, default)
    return f"{weight} * {signal}" if weight else signal


def _drive(model, name: str, signal: str) -> None:
    """Add *signal*, an expression, to what *name* is in the equations of *model*, as `write_out_stimuli` describes it."""
    from tvbo.specify.elaboration.elaborate import texts

    if name in model.state_variables:
        for part, slot, text in texts(model.state_variables[name].equation):
            if slot != "condition":
                setattr(part, slot, f"{text} + {signal}")
    else:
        added = f"({name} + {signal})" if name in model.coupling_inputs else f"({signal})"
        for part, slot, text in _equations(model):
            setattr(part, slot, re.sub(_read(name), added, text))
    model.__dict__.pop("_symbolic_system", None)


def _weigh_nodes(network, name: str, weights: list[float], driven: set[str], default: str) -> None:
    """Set the parameter *name* on each node of *network* that runs one of the *driven* models and has a weight."""
    from tvbo.specify.datamodel import Node, Parameter
    from tvbo.specify.elaboration.nodes import node_dynamics_name

    network.nodes += [Node(id=row) for row in range(len(network.nodes), len(weights))]
    for node, weight in zip(network.nodes, weights, strict=True):
        if weight and node_dynamics_name(node, default) in driven:
            node.parameters[name] = Parameter(name=name, value=weight)


def _equations(model) -> list[tuple]:
    """The texts of *model*'s functions, derived variables and state equations, as `tvbo.specify.elaboration.elaborate.texts` gives them."""
    from tvbo.specify.elaboration.elaborate import texts

    stated = [*model.functions.values(), *model.derived_variables.values(), *model.state_variables.values()]
    return [text for variable in stated if variable.equation is not None for text in texts(variable.equation)]


def _read(name: str) -> str:
    """A pattern that finds *name* as a symbol of an expression, not as a function it calls."""
    return rf"(?<![\w.]){re.escape(name)}(?![\w(])"


def _calls(name: str, text: str) -> bool:
    """Whether the expression *text* calls the function *name*."""
    return re.search(rf"(?<![\w.]){re.escape(name)}\s*\(", text) is not None


def stimulus_of_time(event) -> bool:
    """Whether *event* is a stimulus whose signal is an equation of time: not triggered by a state condition, and read neither from a recording (`dataLocation`) nor from another run's output (a `data` parameter)."""
    kind = str(getattr(event, "event_type", None) or "stimulus").lower()
    names = {str(getattr(p, "name", None) or key) for key, p in keyed_items(getattr(event, "parameters", None), "parameters")}
    return "stimul" in kind and not getattr(event, "dataLocation", None) and "data" not in names


def driving_events(experiment: Any) -> list:
    """The events of the experiment that act on a state or an input of its model: stimuli, and what a condition or a time triggers."""

    def drives(event) -> bool:
        kind = str(getattr(event, "event_type", None) or "stimulus").lower()
        return "stimul" in kind or kind in ("continuous", "discrete")

    return [event for _, event in keyed_items(getattr(experiment, "events", None), "events") if drives(event)]


def active_stimulus_events(experiment: Any) -> list:
    """Return the events this experiment integrates as time-domain external inputs.

    Selects stimulus/continuous/discrete events from ``experiment.events``, excluding any event that a ``fisher`` analysis observation names as its ``target``: that event is metadata for the linear-response computation (stimulated variable, node mask, swept amplitude) and is never integrated in time, so it must not emit an ExternalInput class.
    Raises ``ValueError`` when an active event's name cannot spell the ``<name>Input`` class the stimulus template emits for it, which would otherwise land as a syntax error in the generated module rather than as a message about the recipe.
    """
    targets = set()
    for _name, obs in keyed_items(getattr(experiment, "observations", None), "observations"):
        an = getattr(obs, "analysis", None)
        if an is not None and str(getattr(an, "type", "") or "") == "fisher":
            t = getattr(an, "target", None)
            if t:
                targets.add(str(t))

    active = [event for event in driving_events(experiment) if str(event.name) not in targets]

    for ev in active:
        cn = str(ev.name) + "Input"
        if not cn.isidentifier():
            raise ValueError(
                f"stimulus event {str(ev.name)!r} emits input class {cn!r}, which is not a "
                f"Python identifier. Name the event so that '<name>Input' is one."
            )
    return active

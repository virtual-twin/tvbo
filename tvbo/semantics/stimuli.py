"""A stimulus written into the equations of the model it drives, for a backend that integrates equations and no inputs."""

from __future__ import annotations

import copy
import re


def write_out_stimuli(experiment):
    """*experiment* with every stimulus event that is an equation of time (`stimulus_of_time`) stated by the models it drives, in a new record; the same object where it declares none.

    The event ``pulse`` becomes the derived variable ``pulse_signal`` of each driven model, over the event's parameters as ``pulse_<parameter>``. Where it does not reach every node alike, it is multiplied by the parameter ``pulse_weight``, which the network's nodes set: the event's weight at the nodes it names, zero elsewhere. The event's name, which `target_variable` replaces, says what it drives: a state variable gains the signal in its derivative, a coupling input gains it on top of what the network sends, and any other name an equation reads, declared as a parameter or not at all, is the signal.

    An event that follows a state, plays a recording, or draws a parameter at each step or its regions for each trial stays an event, for a backend that integrates it as one.

    Raises:
        ValueError: A model declares a name the written-out stimulus needs.
    """
    from tvbo.adapters.base import dynamics_library
    from tvbo.codegen.code import refuse_declared_names
    from tvbo.semantics.elaborate import shared_copy
    from tvbo.templates.tvboptim.utils import active_stimulus_events

    if not any(map(_is_equation_of_time, active_stimulus_events(experiment))):
        return experiment
    experiment = shared_copy(experiment)
    models = dynamics_library(experiment)
    written = {id(event) for event in active_stimulus_events(experiment) if _is_equation_of_time(event)}
    for key, event in [(str(key), event) for key, event in experiment.events.items() if id(event) in written]:
        driven = [model for model in models.values() if drives(event, model)]
        weights = _weights(event, experiment.network)
        for model in driven:
            stated = {f"{key}_signal", f"{key}_weight", *(f"{key}_{name}" for name in event.parameters)}
            refuse_declared_names([model], stated, f"the stimulus {key!r} written into its equations")
            _write_into(model, key, event, weights)
        if len(set(weights)) > 1:
            _weigh_nodes(experiment.network, key, weights, {model.name for model in driven}, next(iter(models)))
        del experiment.events[key]
    return experiment


def drives(event, model) -> bool:
    """Whether the stimulus *event* reaches *model*: its name is a state variable of the model or is read by one of its equations."""
    name = str(event.name)
    return name in model.state_variables or any(re.search(_read(name), text) for _, _, text in _equations(model))


def refuse_unread_stimuli(experiment) -> None:
    """Raise where a stimulus event of *experiment* names nothing the models have (`drives`), which would run as if it were not declared.

    Raises:
        ValueError: Such an event, by its name and that of each model.
    """
    from tvbo.adapters.base import dynamics_library
    from tvbo.templates.tvboptim.utils import active_stimulus_events

    models = dynamics_library(experiment).values()
    for event in active_stimulus_events(experiment) if models else ():
        if "stimul" in str(event.event_type) and not any(drives(event, model) for model in models):
            raise ValueError(
                f"the stimulus {event.name!r} drives nothing: no equation of {', '.join(repr(model.name) for model in models)} reads {event.name!r}, and it is no state variable. An event drives what it is named after, or its `target_variable`."
            )


def _is_equation_of_time(event) -> bool:
    """Whether the signal of *event* is one equation of the time, the same in every trial and with no parameter drawn at each step."""
    from tvbo.adapters.base import samples_over_time, stimulus_of_time

    redrawn = str(getattr(event.weight_distribution, "name", None) or "").lower() == "subset"
    drawn = any(samples_over_time(parameter.distribution) for parameter in event.parameters.values())
    return stimulus_of_time(event) and event.equation is not None and not redrawn and not drawn


def _weights(event, network) -> list[float]:
    """What the signal of *event* is multiplied by at each node of *network*, in declaration order."""
    from tvbo.adapters.base import declared_node_count

    count = declared_node_count(network)
    if not event.nodes:
        return [1.0] * count
    weights = [0.0] * count
    for row, weight in zip(event.nodes, event.weights or [1.0] * len(event.nodes), strict=True):
        weights[int(row)] = float(weight)
    return weights


def _write_into(model, key: str, event, weights: list[float]) -> None:
    """State the stimulus *event* in *model* as `write_out_stimuli` describes it, under names that start with *key*."""
    from tvbo.datamodel import DerivedVariable, Parameter
    from tvbo.semantics.elaborate import _texts

    name, signal = str(event.name), f"{key}_signal"
    own = {str(parameter): f"{key}_{parameter}" for parameter in event.parameters}
    for parameter, renamed in own.items():
        stated = copy.deepcopy(event.parameters[parameter])
        stated.name, stated.shape = renamed, None
        model.parameters[renamed] = stated
    equation = copy.deepcopy(event.equation)
    equation.parameters = {}
    for part, slot, text in _texts(equation):
        setattr(part, slot, re.sub(r"(?<![\w.])[A-Za-z_]\w*", lambda symbol: own.get(symbol[0], symbol[0]), text))
    drive = signal
    if set(weights) != {1.0}:
        weight = f"{key}_weight"
        model.parameters[weight] = Parameter(name=weight, value=weights[0] if len(set(weights)) == 1 else 0.0)
        drive = f"{weight} * {signal}"
    if name in model.state_variables:
        for part, slot, text in _texts(model.state_variables[name].equation):
            if slot != "condition":
                setattr(part, slot, f"{text} + {drive}")
    else:
        added = f"({name} + {drive})" if name in model.coupling_inputs else f"({drive})"
        for part, slot, text in _equations(model):
            setattr(part, slot, re.sub(_read(name), added, text))
    model.derived_variables[signal] = DerivedVariable(name=signal, equation=equation, description=event.description)
    model.__dict__.pop("_symbolic_system", None)


def _weigh_nodes(network, key: str, weights: list[float], driven: set[str], default: str) -> None:
    """Set ``<key>_weight`` on each node of *network* that runs one of the *driven* models and has a weight."""
    from tvbo.adapters.smallscale.lowering import node_dynamics_name
    from tvbo.datamodel import Node, Parameter

    if not network.nodes:
        network.nodes = [Node(id=row) for row in range(len(weights))]
    name = f"{key}_weight"
    for node, weight in zip(network.nodes, weights, strict=True):
        if weight and node_dynamics_name(node, default) in driven:
            node.parameters[name] = Parameter(name=name, value=weight)


def _equations(model) -> list[tuple]:
    """The texts of *model*'s derived variables and state equations, as `tvbo.semantics.elaborate._texts` gives them."""
    from tvbo.semantics.elaborate import _texts

    stated = [*model.derived_variables.values(), *model.state_variables.values()]
    return [text for variable in stated if variable.equation is not None for text in _texts(variable.equation)]


def _read(name: str) -> str:
    """A pattern that finds *name* as a symbol of an expression."""
    return rf"(?<![\w.]){re.escape(name)}(?![\w(])"

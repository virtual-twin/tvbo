"""The elaborated form of an experiment: the same schema, with what the canonical record leaves implicit stated.

`elaborate` never changes the record it is given. It resolves a copy that holds the original's arrays, so an experiment over a large network or cohort is elaborated without copying its data.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np

from tvbo.specify.elaboration.nodes import parse_node_parameters


class DeviatingCouplingWarning(UserWarning):
    """A network couples a model through another function than the one the model's equations are defined against (`Dynamics.requires_coupling`). A study of other couplings filters this category."""


def elaborate(experiment):
    """A new experiment with *experiment*'s observations, couplings, integrator, events and delay flags resolved, as every render and run reads them; *experiment* is left as it was.

    An equation stated in LaTeX is written as the expression it states. An observation naming a curated model by ``iri`` takes that model's pipeline, parameters and class reference where it states none of its own, and the helper functions the model ships join the experiment's. A model whose coupling inputs need a coupling gets the one it requires, else `Linear`, and one coupled through another function than it requires is reported (`DeviatingCouplingWarning`), each coupling is filled from the function it names, and each takes the default post-expression and reads the states the model flags where it declares none (`_resolve_coupling`). The integrator is populated from the ontology. Declarative stimulus events are lowered, turning `target_variable` into a name and `target_regions` into node indices, the fields code generation reads. A network observation an observation reads, an optimization's ``trajectory_observations``, its loss and its fit controls are checked, so one the record gets wrong is refused before any backend renders it. The delay flags are switched off where the network has no delays (`_resolve_delay_flags`). Elaborating an elaborated experiment changes nothing.

    Raises:
        ValueError: A LaTeX formula cannot be read, a transform is aimed at a layer the network does not have, a declared stimulus, network observation or optimization does not resolve, a stimulus drives nothing any model reads, or the delays of a network that declares them cannot be read.
    """
    from tvbo.specify.elaboration.stimuli import refuse_unread_stimuli

    elaborated = shared_copy(experiment)
    _spell_out_latex(elaborated)
    elaborated._fill_curated_observations()
    _resolve_coupling(elaborated)
    elaborated.integration.enrich()
    _fill_parameters_only_nodes_state(elaborated)
    elaborated._resolve_events()
    refuse_unread_stimuli(elaborated)
    elaborated._validate_network_observations()
    elaborated._validate_trajectory_observations()
    elaborated._validate_optimization_losses()
    elaborated._validate_fit_controls()
    _resolve_delay_flags(elaborated)
    return elaborated


def default_coupling(model=None):
    """The coupling a network gets that needs one and names none, the one *model* requires, else ``Linear``: filled in, because backends need its expressions and parameters and not just its name."""
    from tvbo.specify.datamodel import Coupling

    return (copy.deepcopy(getattr(model, "requires_coupling", None)) or Coupling(iri="tvbo:Linear")).enrich()


def is_default_coupling(coupling) -> bool:
    """Whether *coupling* computes what `default_coupling` does without a model, beside the slots `elaborate` resolves from the model and the network."""
    resolved = {"incoming_states", "local_states", "delayed", "post_expression"}
    return coupling.model_dump(exclude=resolved) == default_coupling().model_dump(exclude=resolved)


def _resolve_coupling(experiment) -> None:
    """Give a network that needs a coupling one, fill each coupling from the function it names, and tell each what it reads.

    A coupling acts over a connectivity, so ``network.coupling`` is the only place one is declared: a model whose ``coupling_inputs`` declare coupling targets needs a coupling to compute them, and a network that names none gets the one the model requires (``requires_coupling``), else ``Linear``. Each is filled from the function it names (`Coupling.fill_function`), and a curated function's own post-expression is the one its coupling takes. A parameter nothing reads is refused where a backend reads the couplings (`BaseAdapter.resolve_couplings`), so an experiment or result saved with one still loads. Each coupling that declares no post-expression takes the default (`Coupling.fill_post_expression`). Each coupling that declares no incoming states transmits the states `transmitted_states` names, and each that declares no local states reads the target states `local_states` names. Where its pre-expression names other states than the model flags ``coupling_variable`` (`overridden_flags`), a warning says so, since one of the two may be a mistake. On a single node, which has no connection to transmit through, and over a model without a network coupling input, which reads no coupling, a coupling of a model that names none is left without states. On a single node an input that names no row of the coupling's output reads the first (`_state_rows_read`).

    Raises:
        ValueError: A coupling declares an incoming state that no model of the experiment has (`refuse_undeclared_states`), or one of a network of several nodes declares none over a model of several states that flags none and has a network coupling input, so which of them it transmits is not stated.
    """
    from tvbo.specify.elaboration.connections import network_couplings
    from tvbo.specify.elaboration.coupling import (
        get_coupling_terms,
        local_states,
        overridden_flags,
        refuse_undeclared_states,
        transmitted_states,
    )
    from tvbo.specify.elaboration.nodes import declared_node_count

    dynamics = getattr(experiment, "dynamics", None)
    network = experiment.network
    for coupling in network_couplings(network).values():
        coupling.fill_function()
    if getattr(dynamics, "coupling_inputs", None) and not getattr(network, "coupling", None):
        default = default_coupling(dynamics)
        network.coupling[default.name] = default
    for coupling in network_couplings(network).values():
        coupling.post_expression = coupling.fill_post_expression().post_expression
    _report_deviating_couplings(experiment)
    if not dynamics:
        return
    isolated = declared_node_count(network) < 2
    for key, coupling in network_couplings(network).items():
        if flagged := overridden_flags(dynamics, coupling):
            warnings.warn(
                f"the pre-expression `{coupling.pre_expression.rhs}` of the coupling {key!r} reads {transmitted_states(dynamics, coupling)} at the source, but {dynamics.name!r} flags {flagged} `coupling_variable`. The states the expression names are transmitted; one of the two may be a mistake. Declare `incoming_states` on the coupling to state which is meant.",
                stacklevel=2,
            )
        refuse_undeclared_states(coupling, key, [dynamics, *(getattr(network, "dynamics", None) or {}).values()])
        states = transmitted_states(dynamics, coupling)
        coupling.local_states = local_states(dynamics.state_variables, states, coupling)
        if getattr(coupling, "incoming_states", None):
            continue
        if not states and (isolated or not get_coupling_terms(dynamics)[1]):
            continue
        if not states:
            raise ValueError(
                f"the coupling {key!r} declares no `incoming_states`, and {dynamics.name!r} flags none of its states {', '.join(dynamics.state_variables)} `coupling_variable`, nor does its pre-expression say it, which reads the placeholder `x_j` or no state at the source, so which of them the coupling transmits is not stated. Declare `incoming_states` on the coupling or flag the transmitted states `coupling_variable: true`."
            )
        coupling.incoming_states = states
    if isolated:
        _state_rows_read(dynamics, network_couplings(network))


def _state_rows_read(model, couplings) -> None:
    """State, as its ``state``, the first row of a network's one coupling for each input of *model* that names none: on an isolated node no row receives anything from another node, so which one an input reads is no question to its author."""
    from tvbo.specify.elaboration.coupling import bind, is_local_coupling

    if len(couplings) != 1:
        return
    rows = bind(model, *couplings.values()).row_names
    for name, coupling_input in (getattr(model, "coupling_inputs", None) or {}).items():
        if len(rows) > 1 and name not in rows and not coupling_input.state and not is_local_coupling(name, coupling_input):
            coupling_input.state = rows[0]


def _fill_parameters_only_nodes_state(experiment) -> None:
    """Give a parameter its model leaves without a value the first node's, where every node running the model sets one: the nodes' values are read as departures from the model's, which a parameter without one has nothing to depart from."""
    from tvbo.specify.elaboration.nodes import dynamics_library, group_nodes_by_dynamics

    models = dynamics_library(experiment)
    for name, nodes in group_nodes_by_dynamics(
        getattr(experiment.network, "nodes", None) or [], next(iter(models), None)
    ).items():
        stated = [parse_node_parameters(node) for node in nodes]
        for key, parameter in models[name].parameters.items() if name in models else ():
            values = [own.get(key) for own in stated]
            if None not in values and parameter.value is None:
                parameter.value = values[0]


def _report_deviating_couplings(experiment) -> None:
    """Warn for each model of *experiment*, its nodes' own ones included, that a network of several nodes couples only through other functions than the one the model requires."""
    from tvbo.specify.elaboration.connections import network_couplings
    from tvbo.specify.elaboration.coupling import coupling_function
    from tvbo.specify.elaboration.nodes import declared_node_count, dynamics_library

    declared = network_couplings(experiment.network)
    if not declared or declared_node_count(experiment.network) < 2:
        return
    for model in dynamics_library(experiment).values():
        if model.requires_coupling is None:
            continue
        required = copy.deepcopy(model.requires_coupling).fill_function()
        function = coupling_function(model, required)
        if any(coupling_function(model, coupling) == function for coupling in declared.values()):
            continue
        through = ", ".join(repr(str(coupling.iri or key)) for key, coupling in declared.items())
        studies = f" ({', '.join(model.references)})" if model.references else ""
        warnings.warn(
            f"{model.name!r} is coupled through {through}, and its equations are defined against {required.name!r}{studies}. "
            "The run uses the declared coupling; filter `tvbo.specify.elaboration.elaborate.DeviatingCouplingWarning` where that is the point of the experiment.",
            DeviatingCouplingWarning,
            stacklevel=2,
        )


def _resolve_delay_flags(experiment) -> None:
    """Switch the integration's and every coupling's ``delayed`` off where the network has no delays or they are all zero, as with an infinite conduction speed.

    The delays are those `Network.integrated_delays` gives for this experiment's integration step and clock. Tract lengths or a delay layer that depend on a ``used:`` reference, their own or an argument's of a transform on them (`Network.reads_references`), have no values until a run binds the network's references (`Network.bind_references`), and those an exploration axis or a fit writes (`network_writers`) none until the run writes them, so until then the declared delay flags stand, and once they are bound an error reading them is raised. So is an error reading the delays of a network that declares them (`Network.declares_delays`): a delay layer in a unit that is no time is refused, not answered with an undelayed run. Any other network is read best-effort, and its declared flags stand where the read fails. A transform aimed at a layer the network does not have is refused (`Network.refuse_transforms_without_a_layer`).
    """
    from tvbo.specify.datamodel import Network
    from tvbo.specify.elaboration.connections import network_couplings
    from tvbo.specify.methods.network.delays import NoDelays

    network = experiment.network
    conn = network if isinstance(network, Network) else Network.from_datamodel(network)
    conn.refuse_transforms_without_a_layer()

    must_read = False
    try:
        step, clock = experiment._delay_step(), experiment._clock()
        if conn.delays_await_binding() or network_writers(experiment, ("length", "delay")):
            return
        integrates_delays = any(coup.delayed for coup in network_couplings(network).values())
        must_read = conn.delays_read_references() or (integrates_delays and conn.delay_source() is not None)
        try:
            delays = conn.integrated_delays(step, clock)
        except NoDelays:
            delays = None
        except Exception:
            if must_read:
                raise
            delays = None
        if delays is None or np.allclose(np.nan_to_num(delays, nan=0.0), 0):
            experiment.integration.delayed = False
            for coup in network_couplings(network).values():
                coup.delayed = False
    except Exception as e:
        if must_read:
            raise
        warnings.warn(f"Could not configure delays: {e}", stacklevel=2)


def network_writers(experiment, attributes: tuple[str, ...], sweeps=lambda exploration: True) -> list[str]:
    """The exploration axes and fitted parameters of *experiment* that write one of the network's *attributes*, an edge attribute such as ``length`` or a network scalar such as ``conduction_speed``, each named for a message; the axes only of the explorations *sweeps* admits."""
    from tvbo.specify.elaboration.connections import edge_label
    from tvbo.specify.records import as_list, keyed_items

    def writes(ref) -> bool:
        ref = str(ref)
        return ref.startswith("network.") and (edge_label(ref) or ref.removeprefix("network.")) in attributes

    named = []
    for name, exploration in keyed_items(getattr(experiment, "explorations", None), "explorations"):
        if sweeps(exploration):
            for key, axis in keyed_items(getattr(exploration, "space", None), "space"):
                ref = getattr(axis, "parameter", None) or key
                if writes(ref):
                    named.append(f"the exploration axis {ref} of {name}")
    for name, optimization in keyed_items(getattr(experiment, "optimizations", None), "optimizations"):
        for stage in [optimization, *as_list(getattr(optimization, "stages", None))]:
            for free in as_list(getattr(stage, "free_parameters", None)):
                ref = free if isinstance(free, str) else getattr(free, "parameter", None) or getattr(free, "name", None)
                if writes(ref):
                    named.append(f"the free parameter {ref} of {name}")
    return named


def shared_copy(record):
    """A deep copy of *record* that holds the same arrays as *record*: a NumPy array, a JAX array or an xarray object it reaches through records, mappings and sequences is the copy's as well, everything else is copied."""
    return copy.deepcopy(record, {id(value): value for value in _reached(record) if _is_array(value)})


def _reached(record):
    """Every value *record* reaches through records, mappings and sequences, itself included, once each."""
    from pydantic import BaseModel

    seen: set[int] = set()
    pending = [record]
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        yield value
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            pending.extend(value)
        elif isinstance(value, BaseModel):
            pending.extend(vars(value).values())
            pending.extend((value.__pydantic_private__ or {}).values())


def _spell_out_latex(experiment) -> None:
    """Write every equation of *experiment* that is stated in LaTeX as the expression it states (`from_latex`), so what reads an equation's text after this reads one language. A model's equations are read against the names that model declares, every other equation against all the names of the experiment."""
    from tvbo.specify.datamodel import Dynamics, Equation, Function, StateVariable
    from tvbo.specify.elaboration.coupling import PLACEHOLDERS
    from tvbo.specify.equations.latex import from_latex, states_latex

    def stated_in_latex(value) -> bool:
        return isinstance(value, Equation) and bool(value.latex or any(states_latex(text) for *_, text in texts(value)))

    everything = list(_reached(experiment))
    if not any(stated_in_latex(value) for value in everything):
        return
    for scope in (*(value for value in everything if isinstance(value, Dynamics)), experiment):
        reached = list(_reached(scope))
        functions = {str(value.name) for value in reached if isinstance(value, Function)}
        states = {str(value.name) for value in reached if isinstance(value, StateVariable)}
        names = {key for value in reached if isinstance(value, dict) for key in value if isinstance(key, str)} - functions
        names |= {f"{state}{end}" for state in states for end in ("_i", "_j")} | {*PLACEHOLDERS, "gx", "t"}
        for equation in filter(stated_in_latex, reached):
            for part, slot, text in texts(equation):
                setattr(part, slot, from_latex(text, names, functions))
            equation.latex = False


def texts(equation) -> list[tuple]:
    """The texts *equation* states, its right-hand side and those of its conditionals, each as the record that holds it, the slot and the text."""
    return [
        (part, slot, text)
        for part in (equation, *(equation.conditionals or []))
        for slot in ("rhs", "expression", "condition")
        if (text := getattr(part, slot, None))
    ]


def _is_array(value) -> bool:
    """Whether *value* is array data that a copy shares rather than duplicates."""
    if isinstance(value, np.ndarray):
        return True
    module = type(value).__module__
    return module.startswith(("jax", "jaxlib", "xarray"))

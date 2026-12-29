"""The capabilities an experiment needs of a backend, and the refusal of a backend that lacks one.

A capability is a value of the schema's `BackendCapability`. A backend lists the ones it provides under `supports` in its tool's record (`tvbo/database/software`), and an experiment that needs another is refused before anything is rendered or run, by the name of the capability and of what declares the need.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator

EXECUTION_OWNERS = ("explorations", "optimizations", "algorithms", "inferences", "continuations")
"""The collections of an experiment whose members carry an `execution` of their own."""


def features(experiment) -> dict[str, list[str]]:
    """The capabilities *experiment* needs of a backend, each with the declarations that need it, in the order they are found.

    A model rendered on its own carries only its own events, which are part of the model, so the events it names need nothing; an event without an affect, a condition that only marks a spike, changes no trajectory and needs nothing either.
    """
    from tvbo.adapters.base import dynamics_library, nodes_stating_values, parameter_starts
    from tvbo.classes.network import realised_per_trial
    from tvbo.export.registry import StartKind
    from tvbo.semantics.stimuli import is_equation_of_time
    from tvbo.utils import keyed_items

    needed: dict[str, list[str]] = {}

    def need(capability: str, declared_by: str) -> None:
        needed.setdefault(str(capability), []).append(declared_by)

    for start in parameter_starts(experiment):
        need(start.kind, start.label)
        if start.per_trial:
            need(StartKind.TRIAL, start.label)
    for label, names in nodes_stating_values(experiment).items():
        need("NodeValues", f"node {label!r}, which sets {', '.join(names)}")
    if realised_per_trial(getattr(experiment, "network", None)):
        need(StartKind.TRIAL, "`network.realisation: trial`")
    if hasattr(experiment, "dynamics"):
        for name, event in keyed_items(getattr(experiment, "events", None), "events"):
            kind = str(event.event_type or "stimulus").lower()
            capability = "Stimuli" if "stimul" in kind else "PresetTimeEvents" if kind == "preset_time" else "ExperimentEvents"
            stated = "" if capability != "Stimuli" or is_equation_of_time(event) else ", whose signal is no equation of time"
            need(capability, f"event {str(name)!r}{stated}")
        if getattr(experiment, "stimulation", None):
            need("Stimulation", "`stimulation`, which an event of type `stimulus` states for every backend")
    for model in dynamics_library(experiment).values():
        for name, event in keyed_items(getattr(model, "events", None), "events"):
            if getattr(getattr(event, "affect", None), "rhs", None):
                need("ModelEvents", f"event {str(name)!r}, which sets {event.affect.rhs}")
    if getattr(getattr(experiment, "execution", None), "timing", None) is not None:
        need("RunTiming", "`execution.timing`")
    _run_needs(experiment, need)
    return needed


RUN_NEEDS = frozenset(
    {
        "Noise",
        "NoisePerState",
        "MultiplicativeNoise",
        "ColouredNoise",
        "CorrelatedNoise",
        "DefinedNoise",
        "Observations",
        "NetworkSimulation",
        "MixedDynamics",
        "DelayedCoupling",
        "DeclaredDelays",
    }
)
"""What an experiment needs of a backend only because it is integrated in time: a backend whose record names no integration task (a continuation, the text of one model, the stochastic simulation of one population) reads the model alone and is not held to these, and neither is a format without a record."""


def noise_needs(model, noise) -> Iterator[tuple[str, str]]:
    """Each capability the noise of *model* asks for under the integration's *noise*, with what in the declaration asks for it; none where no state variable is driven."""
    from tvbo.utils import noise_processes, noise_sigmas

    driven = {name: sigma for name, sigma in noise_sigmas(model, noise).items() if sigma > 0}
    if not driven:
        return
    yield "Noise", f"the noise on {', '.join(driven)}"
    processes = {name: process for name, process in noise_processes(model, noise).items() if name in driven}
    # Amplitudes are folded into a covariance over the states, so the noise is driven at one amplitude.
    folded = any(process.covariance and str(process.correlated_over) == "state" for process in processes.values())
    if len(set(driven.values())) > 1 and not folded:
        yield "NoisePerState", "the noise " + ", ".join(f"{sigma:g} on {name}" for name, sigma in driven.items())
    for name, process in processes.items():
        if process.covariance:
            yield "CorrelatedNoise", f"the covariance of the noise on {name}"
        if not process.additive:
            yield "MultiplicativeNoise", f"`additive: false` of the noise on {name}"
        if process.correlation_time:
            yield "ColouredNoise", f"the correlation time {process.correlation_time:g} of the noise on {name}"
        if process.distribution or process.function or process.pycode or getattr(process.equation, "rhs", None):
            yield "DefinedNoise", f"the noise on {name}"


def _run_needs(experiment, need) -> None:
    """Tell *need* each of `RUN_NEEDS` that *experiment* declares."""
    from tvbo.adapters.base import declared_node_count, delay_declaration, dynamics_library
    from tvbo.adapters.smallscale.lowering import node_dynamics_name
    from tvbo.utils import keyed_items, network_couplings

    noise = getattr(getattr(experiment, "integration", None), "noise", None)
    for model in dynamics_library(experiment).values():
        for capability, what in noise_needs(model, noise):
            need(capability, what)
    for name, _ in keyed_items(getattr(experiment, "observations", None), "observations"):
        need("Observations", f"observation {str(name)!r}")
    network = getattr(experiment, "network", None)
    nodes = declared_node_count(network)
    if nodes > 1:
        need("NetworkSimulation", f"the network of {nodes} nodes")
    models = dynamics_library(experiment)
    shared = next(iter(models), None)
    other = {node_dynamics_name(node, shared) for node in getattr(network, "nodes", None) or []} & {*models} - {shared}
    if other:
        need("MixedDynamics", f"the nodes that run {', '.join(sorted(other))} beside {shared}")
    delayed = [str(key) for key, coupling in network_couplings(network).items() if getattr(coupling, "delayed", False)]
    for key in delayed:
        need("DelayedCoupling", f"coupling {key!r}")
    if delayed and (declared := delay_declaration(network)):
        need("DeclaredDelays", f"the delays the network declares, by {declared}")


def refuse_unsupported(experiment, backend: str, supports: Collection[str] | None = None) -> None:
    """Raise where *experiment* needs a capability the backend *backend* does not list, naming each one, what needs it and the backends that list it: the one check a render and a run share.

    A name no curated tool declares as a backend supports nothing, and is not asked for `RUN_NEEDS`. *supports* replaces the backend's own list, for an engine that provides less than the backend it belongs to, and holds a name without a record to `RUN_NEEDS` too. A timing record declared on the `execution` of one part of the experiment is refused on every backend, because the record is the run's.

    Raises:
        NotImplementedError: The experiment needs a capability the backend lacks, or times one of its parts.
    """
    from tvbo.classes.software import Backend
    from tvbo.utils import keyed_items

    nested = [
        f"{owner}.{name}"
        for owner in EXECUTION_OWNERS
        for name, member in keyed_items(getattr(experiment, owner, None), owner)
        if getattr(getattr(member, "execution", None), "timing", None) is not None
    ]
    if nested:
        raise NotImplementedError(
            f"`execution.timing` is declared on {', '.join(nested)}, and a timing record is the run's: no backend times one part of an experiment by its own setting. "
            "Declare it under the experiment's own `execution`."
        )
    declared = Backend.find(backend)
    integrates = supports is not None if declared is None else declared.integrates
    if declared is not None:
        backend = declared.key
    if supports is None:
        supports = () if declared is None else declared.supports
    needed = features(experiment)
    if not integrates:
        needed = {capability: needs for capability, needs in needed.items() if capability not in RUN_NEEDS}
    lacking = {capability: needs for capability, needs in needed.items() if capability not in supports}
    if not lacking:
        return
    clauses = []
    for capability, needs in lacking.items():
        able = ", ".join(b.key for b in Backend.every() if capability in b.supports) or "none"
        clauses.append(f"{capability}, needed by {'; '.join(dict.fromkeys(needs))} (backends that support it: {able})")
    raise NotImplementedError(
        f"the {backend} backend does not support {' and '.join(clauses)}. Run the experiment on a backend that does, or remove the declaration."
    )


def refuse_unoffered_method(experiment, backend: str, solver: str | None = None) -> None:
    """Raise where *backend* does not integrate by the method *experiment* declares, or takes by the schema's default (`Backend.steps_by`), or by the *solver* a run asks for in its place: the one check the planner, a render and a run share. An experiment that writes its scheme out (`Integrator.states_own_scheme`) passes on a backend that steps by it, and a name no curated tool declares as a backend is not checked.

    Raises:
        NotImplementedError: The backend steps by other methods than the one asked for.
    """
    from tvbo.adapters.base import BaseAdapter
    from tvbo.classes.software import Backend

    declared = Backend.find(backend)
    if declared is None:
        return
    integration = getattr(experiment, "integration", None)
    method = BaseAdapter.canonical_integration_method(solver or BaseAdapter.declared_integration(integration, "method"))
    if declared.steps_by(method) or (
        integration and "DeclaredScheme" in declared.supports and integration.states_own_scheme()
    ):
        return
    if solver:
        stated = "the solver this run asks for"
    elif getattr(integration, "method", None) and "method" in integration.model_fields_set:
        stated = "the method this experiment declares"
    else:
        stated = "the method this experiment takes by default"
    others = ", ".join(sorted(other.key for other in Backend.every() if method in other.integrates_by))
    raise NotImplementedError(
        f"the {declared.key} backend integrates by {', '.join([*sorted(declared.integrates_by), *sorted(declared.solvers)])}, and not by {method}, {stated}. "
        f"Declare a method it offers under `integration`{f', or run the experiment on a backend that integrates by {method} ({others})' if others else ''}."
    )

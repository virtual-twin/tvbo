"""The capabilities an experiment needs of a backend, and the refusal of a backend that lacks one.

A capability is a value of the schema's `BackendCapability`. A backend lists the ones it provides under `supports` in its tool's record (`tvbo/explore/database/software`), and an experiment that needs another is refused before anything is rendered or run, by the name of the capability and of what declares the need.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator

EXECUTION_OWNERS = ("explorations", "optimizations", "algorithms", "inferences", "continuations")
"""The collections of an experiment whose members carry an `execution` of their own."""

TASKS = {
    "explorations": "ParameterExploration",
    "optimizations": "GradientBasedOptimization",
    "algorithms": "ParameterTuning",
    "inferences": "BayesianInference",
}
"""The task (`SimulationTask`) a backend performs to run the members of a collection of an experiment."""

STRATEGIES = {"nsga2": "ParetoSearch", "adiabatic_scan": "AdiabaticScan", "continuation": "ParameterRamp"}
"""The capability an exploration needs whose `strategy` is not a grid."""


def features(experiment) -> dict[str, list[str]]:
    """The capabilities *experiment* needs of a backend, each with the declarations that need it, in the order they are found.

    A model rendered on its own carries only its own events, which are part of the model, so the events it names need nothing; an event without an affect, a condition that only marks a spike, changes no trajectory and needs nothing either.
    """
    from tvbo.specify.elaboration.events import event_kind
    from tvbo.specify.elaboration.nodes import dynamics_library, nodes_stating_values
    from tvbo.specify.elaboration.starts import StartKind, parameter_starts
    from tvbo.specify.elaboration.stimuli import is_equation_of_time
    from tvbo.specify.elaboration.trials import realised_per_trial
    from tvbo.specify.records import keyed_items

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
            kind = event_kind(event)
            capability = (
                "Stimuli" if kind == "stimulus" else "PresetTimeEvents" if kind == "preset_time" else "ExperimentEvents"
            )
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
    for name, exploration in keyed_items(getattr(experiment, "explorations", None), "explorations"):
        if capability := STRATEGIES.get(str(exploration.strategy)):
            need(capability, f"exploration {str(name)!r}, whose strategy is {exploration.strategy}")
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
    from tvbo.specify.elaboration.noise import noise_processes, noise_sigmas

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
    from tvbo.specify.elaboration.connections import network_couplings
    from tvbo.specify.elaboration.nodes import declared_node_count, dynamics_library, node_dynamics_name
    from tvbo.specify.records import keyed_items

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
    if delayed and (declared := network.delay_declaration()):
        need("DeclaredDelays", f"the delays the network declares, by {declared}")


def refuse_unsupported(experiment, backend: str, supports: Collection[str] | None = None) -> None:
    """Raise where *experiment* needs a capability the backend *backend* does not list, naming each one, what needs it and the backends that list it: the one check a render and a run share.

    A name no curated tool declares as a backend supports nothing, and is not asked for `RUN_NEEDS`. *supports* replaces the backend's own list, for an engine that provides less than the backend it belongs to, and holds a name without a record to `RUN_NEEDS` too. A timing record declared on the `execution` of one part of the experiment is refused on every backend, because the record is the run's.

    Raises:
        NotImplementedError: The experiment needs a capability the backend lacks, or times one of its parts.
    """
    from tvbo.specify.datamodel import Backend
    from tvbo.specify.records import keyed_items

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


def refuse_unperformed(experiment, backend: str, owners: Collection[str] = tuple(TASKS)) -> None:
    """Raise where *experiment* declares a member of *owners*, collections of `TASKS`, whose task *backend* does not perform: a run there would return the simulation without it.

    A backend that follows branches reads the model alone and is not asked, and neither is a ramp (`strategy: continuation`), which is a protocol within one run that a backend supports or refuses by name (:func:`features`). A name no curated tool declares as a backend performs nothing.

    Raises:
        NotImplementedError: The backend leaves out what the experiment declares.
    """
    from tvbo.specify.datamodel import Backend
    from tvbo.specify.records import keyed_items

    declared = Backend.find(backend)
    performs = () if declared is None else declared.performs
    if "NumericalContinuation" in performs:
        return
    for owner in owners:
        task = TASKS[owner]
        left_out = [
            str(name)
            for name, member in keyed_items(getattr(experiment, owner, None), owner)
            if STRATEGIES.get(str(getattr(member, "strategy", None))) != "ParameterRamp"
        ]
        if task in performs or not left_out:
            continue
        able = ", ".join(other.key for other in Backend.every() if task in other.performs)
        kit = (
            f", or emit a workflow kit (`tvbo workflow snakemake|nextflow --backend {declared.key}`), whose tasks run each cell as a run of its own"
            if owner == "explorations" and declared is not None
            else ""
        )
        raise NotImplementedError(
            f"the {backend if declared is None else declared.key} backend runs no {owner} in-process, and {experiment.label!r} declares {', '.join(left_out)}. Run the experiment on a backend that does ({able}){kit}."
        )


def refuse_unoffered_method(experiment, backend: str) -> None:
    """Raise where *backend* does not integrate by the method *experiment* declares, or takes by the schema's default (`Backend.steps_by`): the one check the planner, a render and a run share. An experiment that writes its scheme out (`Integrator.states_own_scheme`) passes on a backend that steps by it, and a name no curated tool declares as a backend is not checked.

    Raises:
        NotImplementedError: The backend steps by other methods than the one asked for.
    """
    from tvbo.specify.datamodel import Backend
    from tvbo.specify.elaboration.integration import canonical_integration_method, declared_integration

    declared = Backend.find(backend)
    if declared is None:
        return
    integration = getattr(experiment, "integration", None)
    method = canonical_integration_method(declared_integration(integration, "method"))
    if declared.steps_by(method) or (
        integration and "DeclaredScheme" in declared.supports and integration.states_own_scheme()
    ):
        return
    if getattr(integration, "method", None) and "method" in integration.model_fields_set:
        stated = "the method this experiment declares"
    else:
        stated = "the method this experiment takes by default"
    others = ", ".join(sorted(other.key for other in Backend.every() if method in other.integrates_by))
    raise NotImplementedError(
        f"the {declared.key} backend integrates by {', '.join([*sorted(declared.integrates_by), *sorted(declared.solvers)])}, and not by {method}, {stated}. "
        f"Declare a method it offers under `integration`{f', or run the experiment on a backend that integrates by {method} ({others})' if others else ''}."
    )


def effective_backend(experiment, requested: str | None = None) -> str:
    """The backend that runs *experiment*: *requested* when given, else its declared ``execution.backend``, else ``tvboptim``.

    An explicit ``--backend`` wins for the whole run; otherwise each experiment self-selects (a spiking network declares ``brian2``), so one study can mix a mean-field sweep and a spiking column and run each on the right engine.
    """
    return requested or getattr(getattr(experiment, "execution", None), "backend", None) or "tvboptim"

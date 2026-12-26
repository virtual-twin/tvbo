"""What each backend can do, as the workflow planner reads it.

`BACKENDS` is the table `tvbo.run.workflow.plan` consults: `BackendSpec.vectorize_axes` decides which sweep axes stay inside one backend invocation (vmap, EnsembleProblem, batched solve) and which a workflow engine fans out as separate tasks, and `tvbo run --shard` slices only the axes a backend vectorises. It is a plain Python table, so importing it pulls in neither ``rdflib`` nor ``owlready2``.

Task, capability and method names are the ``tvbo:SimulationTask``, ``tvbo:BackendCapability`` and ``tvbo:Integrator`` individuals of ``ontology/tvb-o-axioms.ttl`` (section 4.1). The table is written by hand rather than read from that file, which declares no vectorisable axes; tasks, capabilities and methods are held to its statements by ``tests/test_backend_methods.py``, so a backend that gains one states it in both.
"""

from __future__ import annotations

from dataclasses import dataclass

# Sweep-axis kinds the planner understands. These are intentionally coarse: a study may declare richer axes (e.g. specific parameter names) but at the planner level we only care about *what kind* of axis it is so we can match it against backend capabilities.
AXIS_KINDS = (
    "parameters",  # any model / coupling / integrator parameter
    "initial_conditions",
    "noise_seed",
    "subjects",  # subject / sample axis (per-subject sims)
)


@dataclass(frozen=True)
class BackendSpec:
    """Static description of a backend's capabilities.

    *methods* are the integration methods it steps by (``tvbo:integratesBy``) under their canonical names, none for a backend that integrates nothing forward, and *solvers* its engine's own solvers that no tvbo method names, taken by the engine's name.
    """

    name: str  # canonical key, lowercase
    label: str  # human label
    tasks: frozenset[str]  # tvbo:SimulationTask member labels
    capabilities: frozenset[str]  # tvbo:BackendCapability member labels
    vectorize_axes: frozenset[str] = frozenset()  # axes the backend can pack inside one job
    aliases: tuple[str, ...] = ()
    methods: frozenset[str] = frozenset()
    solvers: frozenset[str] = frozenset()

    def integrates_by(self, method: str) -> bool:
        """Whether this backend steps by *method*, a canonical name: one of `methods` or `solvers`, any solver where it provides DifferentialEquations.jl's, and any at all where it states none."""
        return not self.methods or method in self.methods | self.solvers or "DiffEqIntegrators" in self.capabilities

    def can_vectorize(self, axis_kind: str) -> bool:
        """Whether a sweep axis of *axis_kind* (one of `AXIS_KINDS`) can stay inside one invocation of this backend."""
        return axis_kind in self.vectorize_axes

    def supports_task(self, task: str) -> bool:
        """Whether this backend performs *task*, a ``tvbo:SimulationTask`` name."""
        return task in self.tasks


FIXED_STEP = frozenset({"Euler", "Heun", "RungeKutta4thOrder"})

# Task, capability and method names are ontology/tvb-o-axioms.ttl §4.1 individuals; vectorize_axes are the planner's own.
BACKENDS: dict[str, BackendSpec] = {
    "jax": BackendSpec(
        name="jax",
        label="JAX",
        tasks=frozenset(
            {
                "ODEIntegration",
                "DDEIntegration",
                "SDEIntegration",
                "SDDEIntegration",
            }
        ),
        capabilities=frozenset(
            {
                "Autodiff",
                "JITCompilation",
                "GPUSupport",
                "VectorizedRNG",
                "DelayHistoryBuffer",
                "CodeGeneration",
                "DeclaredScheme",
            }
        ),
        aliases=("autodiff",),
        methods=FIXED_STEP,
    ),
    "tvboptim": BackendSpec(
        name="tvboptim",
        label="tvboptim",
        tasks=frozenset(
            {
                "ODEIntegration",
                "DDEIntegration",
                "SDEIntegration",
                "SDDEIntegration",
                "ParameterExploration",
                "GradientBasedOptimization",
                "ConductionSpeedInference",
            }
        ),
        capabilities=frozenset(
            {
                "Autodiff",
                "JITCompilation",
                "StochasticSolver",
                "DelayHistoryBuffer",
                "InterpolatedDelays",
                "StaticDelayBuffer",
                "CodeGeneration",
            }
        ),
        vectorize_axes=frozenset({"parameters", "initial_conditions", "noise_seed", "subjects"}),
        aliases=("tvb-optim",),
        methods=FIXED_STEP | {"Dopri5", "Tsit5"},
    ),
    "pyrates": BackendSpec(
        name="pyrates",
        label="PyRates",
        tasks=frozenset({"ODEIntegration", "DDEIntegration", "ParameterExploration"}),
        capabilities=frozenset({"CodeGeneration", "NetworkXTopology", "DelayHistoryBuffer"}),
        vectorize_axes=frozenset({"parameters"}),
        methods=frozenset({"Euler", "Heun"}),
        solvers=frozenset({"scipy"}),
    ),
    "tvb": BackendSpec(
        name="tvb",
        label="TVB",
        tasks=frozenset({"ODEIntegration", "DDEIntegration", "SDEIntegration", "SDDEIntegration"}),
        capabilities=frozenset(
            {"NumPyExecution", "BuiltinModelLibrary", "DelayHistoryBuffer", "StochasticSolver", "DeclaredScheme"}
        ),
        vectorize_axes=frozenset(),  # everything fans out
        methods=FIXED_STEP,
    ),
    "networkdynamics": BackendSpec(
        name="networkdynamics",
        label="NetworkDynamics.jl",
        tasks=frozenset({"ODEIntegration", "SDEIntegration"}),
        capabilities=frozenset({"JuliaJIT", "DiffEqIntegrators", "StochasticSolver", "StiffSolver"}),
        aliases=("nd", "networkdynamics.jl"),
        methods=FIXED_STEP | {"Dopri5", "Dopri853", "VODE", "Identity", "Tsit5"},
    ),
    "bifurcationkit": BackendSpec(
        name="bifurcationkit",
        label="BifurcationKit.jl",
        tasks=frozenset({"NumericalContinuation", "BifurcationAnalysis"}),
        capabilities=frozenset({"ContinuationSolver", "JuliaJIT"}),
        vectorize_axes=frozenset({"parameters"}),
    ),
    "python": BackendSpec(
        name="python",
        label="Python (NumPy)",
        tasks=frozenset({"ODEIntegration", "DDEIntegration"}),
        capabilities=frozenset({"NumPyExecution", "DelayHistoryBuffer", "DeclaredScheme"}),
        vectorize_axes=frozenset(),
        aliases=("numpy",),
        methods=FIXED_STEP,
    ),
    "brian2": BackendSpec(
        name="brian2",
        label="Brian2",
        tasks=frozenset({"ODEIntegration", "SDEIntegration", "EventDrivenIntegration"}),
        capabilities=frozenset({"SpikingSimulation", "NumPyExecution", "CodeGeneration"}),
        vectorize_axes=frozenset(),  # a sweep fans out into per-cell runs
        aliases=("brian",),
        methods=frozenset({"Euler"}),
    ),
    "neuroml": BackendSpec(
        name="neuroml",
        label="jNeuroML",
        tasks=frozenset({"ODEIntegration", "EventDrivenIntegration"}),
        capabilities=frozenset({"SpikingSimulation", "CodeGeneration"}),
        vectorize_axes=frozenset(),
        aliases=("nml", "lems"),
        methods=frozenset({"Euler"}),
    ),
}


def resolve_backend(name: str) -> BackendSpec:
    """Look up a backend by canonical key or alias."""
    key = name.lower()
    if key in BACKENDS:
        return BACKENDS[key]
    for spec in BACKENDS.values():
        if key in spec.aliases:
            return spec
    raise ValueError(f"Unknown backend {name!r}. Known: {', '.join(sorted(BACKENDS))}.")


def backend_name(name: str) -> str:
    """The canonical key of the backend *name* names or is an alias of, or *name* itself where `BACKENDS` does not hold it."""
    try:
        return resolve_backend(name).name
    except ValueError:
        return name


def refuse_unoffered_method(experiment, backend: str, solver: str | None = None) -> None:
    """Raise where *backend* does not integrate by the method *experiment* declares, or takes by the schema's default (`BackendSpec.integrates_by`), or by the *solver* a run asks for in its place: the one check the planner, `render` and the run path share. An experiment that writes its scheme out (`IntegratorBehaviour.states_own_scheme`) passes on a backend that steps by it, and a backend `BACKENDS` does not hold is not checked."""
    from tvbo.adapters.base import BaseAdapter

    spec = BACKENDS.get(backend_name(backend))
    if spec is None:
        return
    integration = getattr(experiment, "integration", None)
    method = BaseAdapter.canonical_integration_method(solver or BaseAdapter.declared_integration(integration, "method"))
    if spec.integrates_by(method) or (
        integration and "DeclaredScheme" in spec.capabilities and integration.states_own_scheme()
    ):
        return
    if solver:
        stated = "the solver this run asks for"
    elif getattr(integration, "method", None) and "method" in integration.model_fields_set:
        stated = "the method this experiment declares"
    else:
        stated = "the method this experiment takes by default"
    others = ", ".join(sorted(other.name for other in BACKENDS.values() if method in other.methods))
    raise NotImplementedError(
        f"the {spec.name} backend integrates by {', '.join([*sorted(spec.methods), *sorted(spec.solvers)])}, and not by {method}, {stated}. "
        f"Declare a method it offers under `integration`{f', or run the experiment on a backend that integrates by {method} ({others})' if others else ''}."
    )


def refuse_unrun_explorations(experiment, backend: str) -> None:
    """Raise where *experiment* declares an exploration that a run on *backend* would leave out and return the base simulation alone. One runs where `BackendSpec.tasks` holds ``ParameterExploration`` and beside a continuation, and on brian2 where its strategy is ``continuation``, the ramp that backend steps through."""
    from tvbo import export
    from tvbo.utils import keyed_items

    name = backend_name(backend)
    beside_a_continuation = export.has(backend) and export.resolve(backend).events == "continuation"
    if beside_a_continuation or _performs(name, "ParameterExploration"):
        return
    unrun = [
        str(key)
        for key, exploration in keyed_items(getattr(experiment, "explorations", None), "explorations")
        if not (name == "brian2" and str(getattr(exploration, "strategy", None)) == "continuation")
    ]
    if unrun:
        kit = f"emit a workflow kit (`tvbo workflow snakemake|nextflow --backend {name}`), whose tasks run each cell as a run of its own, or "
        raise NotImplementedError(
            f"the {name} backend runs no exploration in-process, and {experiment.label!r} declares {', '.join(unrun)}. "
            f"To sweep, {kit if name in BACKENDS else ''}use a backend that runs explorations ({_performing('ParameterExploration')})."
        )


def refuse_unrun_optimizations(experiment, backend: str) -> None:
    """Raise where *experiment* declares an optimization and `BackendSpec.tasks` of *backend* holds no ``GradientBasedOptimization``: a run there would return the base simulation alone, and so would every task of a workflow kit, which the planner therefore refuses too."""
    from tvbo.utils import keyed_items

    name = backend_name(backend)
    unrun = [str(key) for key, _ in keyed_items(getattr(experiment, "optimizations", None), "optimizations")]
    if unrun and not _performs(name, "GradientBasedOptimization"):
        raise NotImplementedError(
            f"the {name} backend fits no parameter, and {experiment.label!r} declares the optimization {', '.join(unrun)}. "
            f"Run it on a backend that fits by gradient descent ({_performing('GradientBasedOptimization')})."
        )


def _performs(name: str, task: str) -> bool:
    """Whether the backend *name* performs *task*; one `BACKENDS` does not hold performs none."""
    return name in BACKENDS and BACKENDS[name].supports_task(task)


def _performing(task: str) -> str:
    """The backends that perform *task*, for a message that names where a refused one runs."""
    return ", ".join(sorted(spec.name for spec in BACKENDS.values() if spec.supports_task(task)))


def effective_backend(experiment, requested: str | None = None) -> str:
    """The backend that runs *experiment*: *requested* when given, else its declared ``execution.backend``, else ``tvboptim``.

    An explicit ``--backend`` wins for the whole run; otherwise each experiment self-selects (a spiking network declares ``brian2``), so one study can mix a mean-field sweep and a spiking column and run each on the right engine.
    """
    return requested or getattr(getattr(experiment, "execution", None), "backend", None) or "tvboptim"


def list_backends() -> list[BackendSpec]:
    """Every registered backend, in registration order."""
    return list(BACKENDS.values())


def axis_kind_of(parameter_path: str) -> str:
    """Classify an exploration axis by its dotted parameter path.

    Examples:
        >>> axis_kind_of("ReducedWongWang.G")
        'parameters'
        >>> axis_kind_of("integrator.noise_seed")
        'noise_seed'
        >>> axis_kind_of("initial_conditions.x")
        'initial_conditions'
        >>> axis_kind_of("sample.subject_id")
        'subjects'
    """
    p = parameter_path.lower()
    if "noise_seed" in p or p.endswith(".seed"):
        return "noise_seed"
    if "initial_condition" in p or p.startswith("initial_conditions"):
        return "initial_conditions"
    if "subject" in p or "sample" in p:
        return "subjects"
    return "parameters"

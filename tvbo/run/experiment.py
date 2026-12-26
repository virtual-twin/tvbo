"""Runs an experiment on the tool asked for, in three steps that are the same for every tool.

`tvbo.generate` writes the experiment as a program of that tool, the runtime of the program's language executes it (`RUNTIMES`), and `tvbo.run.results.build` makes the result from what it recorded. The tools in `ENGINES` integrate in this process from the experiment itself and record the same way.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import jax
import numpy as np

from tvbo.generate.backends.auto7p.adapter import NumContAdapter
from tvbo.generate.backends.bifurcationkit.adapter import BifurcationKitAdapter
from tvbo.generate.backends.gillespie.adapter import GillespieAdapter
from tvbo.generate.backends.pyrates.bifurcation import PyRatesBifurcationAdapter
from tvbo.generate.backends.rateml.cuda import run_cuda
from tvbo.generate.backends.tvboptim.adapter import is_heterogeneous, record_heterogeneous
from tvbo.generate.formats import refuse_code_in_record, resolve
from tvbo.run import inputs, integrate
from tvbo.run.results.build import experiment_result
from tvbo.run.results.types import ExperimentResult, TimeSeries
from tvbo.run.runtimes import julia, lems, python
from tvbo.specify.elaboration.features import refuse_unoffered_method
from tvbo.specify.elaboration.integration import as_integrated, declared_integration
from tvbo.specify.records import keyed_items


def run(
    experiment, backend: str, /, code=None, results_root=None, initial_conditions=None, solver=None, **options
) -> ExperimentResult:
    """The result of *experiment* on *backend*.

    Args:
        experiment: The experiment, as declared.
        backend: The key of the backend's record (`tvbo.specify.datamodel.Backend`).
        code: The program to execute, where it was rendered before; rendered here otherwise.
        results_root: Directory the results of the experiments this one reads are searched in.
        initial_conditions: The history or state a program that takes one opens on, in place of the declared one.
        solver: The integration method to run by, in place of the declared one.
        **options: Handed to the program or the engine, over what the experiment declares.

    Raises:
        ValueError: The backend writes code and has no way to run it here.
        NotImplementedError: The backend cannot run what the experiment declares.
    """
    if solver:
        experiment = experiment.model_copy(update={"integration": _by_method(experiment.integration, solver)})
    elaborated = experiment.elaborate()
    integrated = as_integrated(elaborated, backend)
    refuse_unoffered_method(integrated, backend)
    refuse_code_in_record(integrated, backend)
    _refuse_unrun_explorations(integrated, backend)
    bound = {} if backend == "tvboptim" else inputs.bound_observations(integrated)
    recorded = record(integrated, backend, code, results_root, initial_conditions, **options)
    if bound and "data" in recorded:
        recorded = {**recorded, "observations": bound | dict(recorded.get("observations") or {})}
    result = experiment_result(recorded, integrated)
    result.source = elaborated
    return result


def record(experiment, backend: str, /, code=None, results_root=None, initial_conditions=None, **options) -> Mapping:
    """What *backend* records of the elaborated *experiment*, before it is labelled: by its engine, or by the runtime of its program."""
    if backend == "tvboptim" and is_heterogeneous(experiment):
        return _heterogeneous_tvboptim(experiment, results_root, **options)
    if backend in ENGINES:
        return ENGINES[backend](experiment, **options)
    runtime = RUNTIMES.get(resolve(backend).language) if backend not in WRITTEN_OUT else None
    if runtime is None:
        raise ValueError(
            f"the {backend} backend renders code and has no run path; write the code out with `render({backend!r})` and run it where its tool is installed."
        )
    return runtime.run(
        experiment.render(backend) if code is None else code,
        experiment,
        results_root=results_root,
        initial_conditions=initial_conditions,
        **options,
    )


def _by_method(integration, method: str):
    """*integration* with *method* in place of its own, whose step it may write out."""
    from tvbo.specify.datamodel import Integrator

    stated = {"method": method, "update_expression": None, "intermediate_expressions": {}}
    return Integrator(method=method) if integration is None else integration.model_copy(update=stated)


def executable(experiment, backend: str, code=None, **options):
    """The object the program of *backend* builds for the elaborated *experiment*, before anything is run: TVB's configured `Simulator`, with *options* for its constructor; the names a tvboptim or PDE program defines; or JAX's compiled kernel, uncompiled with ``jit=False``.

    Raises:
        ValueError: *backend*'s program builds no such object.
    """
    if backend not in ("tvb", "tvboptim", "jax", "pde"):
        raise ValueError(
            f"the {backend} backend builds no executable object here; `execute` builds one for tvb, tvboptim, jax and pde."
        )
    program = python.load(experiment.render(backend) if code is None else code)
    if backend == "tvb":
        simulator = program.define_simulation(inputs.INPUTS["connectivity"](experiment), **options)
        simulator.configure()
        return simulator
    if backend == "jax":
        return jax.jit(program.kernel) if options.get("jit", True) else program.kernel
    return program


def run_model(model, backend: str = "python", continuation=None, integration=None, duration=None, dt=None, **options):
    """The course of *model* by itself on *backend*, a `TimeSeries`, or, on a backend that continues equilibria, the branch of *continuation*, a `BifurcationResult`.

    Every backend but tvbo's own integrator runs the experiment that declares the model and nothing else. The window is *duration* in steps of *dt*, by default those of *integration*, else the schema's, and one step per unit of time for a model in discrete time.
    """
    from tvbo.specify.datamodel import Backend, Continuation, Integrator, SimulationExperiment

    key = Backend.of(backend).key
    if key in CONTINUATIONS:
        continuation = continuation or Continuation(name=f"{model.name}_eq")
        experiment = SimulationExperiment(name=model.name, dynamics=model, continuations={continuation.name: continuation})
        return experiment.run(key, **options).continuations[continuation.name]
    if dt is None:
        discrete = getattr(model, "system_type", "continuous") == "discrete"
        dt = 1.0 if discrete else declared_integration(integration, "step_size")
    duration = declared_integration(integration, "duration") if duration is None else duration
    if key != "python":
        window = Integrator(method=declared_integration(integration, "method"), duration=duration, step_size=dt)
        experiment = SimulationExperiment(name=model.name, dynamics=model, integration=window)
        return experiment.run(key, **options).integration.to_timeseries()
    t = options.pop("t", None)
    course = integrate.integrate(model, np.arange(0, duration, dt) if t is None else t, integration=integration, **options)
    return TimeSeries(
        time=course["time"],
        data=course["data"],
        title=model.name,
        sample_period=float(course["time"][1] - course["time"][0]) if len(course["time"]) > 1 else dt,
        labels_dimensions={"State Variable": list(model.state_variables)},
    )


def _refuse_unrun_explorations(experiment, backend: str) -> None:
    """Refuse the explorations *experiment* declares on a *backend* that runs none itself (`EXPLORING`), rather than run the experiment without them."""
    declared = [str(name) for name, _ in keyed_items(experiment.explorations, "explorations")]
    if declared and backend not in EXPLORING:
        raise ValueError(
            f"Backend {backend!r} runs no exploration in-process, and {experiment.label!r} declares {', '.join(declared)}. Emit a workflow kit (`tvbo workflow snakemake|nextflow|slurm --backend {backend}`), whose tasks run each cell as a run of its own, or run the sweep on a backend that runs explorations ({', '.join(sorted(EXPLORING - CONTINUATIONS.keys()))})."
        )


def _heterogeneous_tvboptim(experiment, results_root, **options):
    """A network of different dynamics per node on tvboptim's own engine for one, which opens at the network's declared state and reads no other run."""
    sourced = [name for name in inputs.SOURCED if inputs.INPUTS[name](experiment, results_root, None) is not None]
    if sourced or experiment._loss_references():
        raise NotImplementedError(
            f"tvboptim integrates a network of different dynamics per node in process, from the network's own values, and this experiment reads {', '.join(sourced) or 'the arguments of its losses'} from other runs. Declare one dynamics for every node, or state the values in the experiment."
        )
    if getattr(experiment.execution, "timing", None) is not None:
        raise NotImplementedError(
            "`execution.timing` is declared on a network of different dynamics per node, which tvboptim integrates in process through its HeterogeneousNetwork engine, and that path times nothing. Time a network of one dynamics, or remove `execution.timing`."
        )
    return record_heterogeneous(experiment, **options)


def _continued(adapter, experiment, exploration_kwargs=None, **options):
    """Every continuation *experiment* declares on the tool of *adapter*, beside the explorations tvbo's own integrator runs, with *exploration_kwargs*."""
    return {
        "continuations": adapter(experiment).run(**options),
        "explorations": integrate.record_explorations(experiment, **(exploration_kwargs or {})),
    }


RUNTIMES = {"python": python, "julia": julia, "xml": lems}
"""Language of a program (`ExportFormat.language`) → the runtime that executes it."""

WRITTEN_OUT = frozenset({"rateml", "rateml-driver"})
"""Backends whose Python is written out for another program to import, and defines no `run_experiment`."""

CONTINUATIONS = {
    "bifurcationkit": BifurcationKitAdapter,
    "pyrates-bifurcation": PyRatesBifurcationAdapter,
    "numcont": NumContAdapter,
}
"""Backend → the adapter that runs the continuations of an experiment."""

EXPLORING = frozenset({"tvboptim", "python", "pyrates", "brian2", *CONTINUATIONS})
"""Backends that run the explorations of an experiment beside it; any other runs a sweep as a workflow kit does, one run per cell."""

ENGINES = {
    "python": lambda experiment: {
        **integrate.record(experiment),
        "explorations": integrate.record_explorations(experiment),
    },
    "gillespie": lambda experiment: GillespieAdapter(experiment).record(),
    "rateml-cuda": run_cuda,
    **{backend: partial(_continued, adapter) for backend, adapter in CONTINUATIONS.items()},
}
"""Backend → the engine that integrates an experiment in this process, given the options of the run."""

"""The ways an analysis is computed: a function called in this process or in JAX, an equation, a procedure, a program, a tool's own environment."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from tvbo.run.analysis.declared import (
    call_output,
    invocation_reads,
    invoked_callable,
    mapped_axes,
    refuse_beside,
    refuse_unread,
)
from tvbo.run.analysis.digests import interpreter_environment
from tvbo.run.analysis.equations import per_cell, refuse_machines_aggregated, render_equation
from tvbo.run.analysis.mapping import axis_carriers, declared_precision, entries, floats_as, per_entry
from tvbo.run.analysis.procedures import procedure_plan, render_procedure
from tvbo.specify.elaboration.analyses import analysis_name, arg_items
from tvbo.specify.records import slot_of
from tvbo.specify.sources.cells import carries_padding


def render_inprocess(analysis, kwargs):
    """Renderer that performs the declared invocation in this interpreter.

    ``callable:`` calls the function with the resolved arguments. ``class_call:`` instantiates the class with its ``constructor_args`` afresh for every call and calls the instance with the resolved arguments, so an analysis carried by a class (a fitted estimator, a stateful reduction) declares the same way a monitor does. Every other form an analysis can declare (:data:`tvbo.specify.datamodel.dialect.ANALYSIS_FORMS`) is refused by name rather than half-executed — ``function:`` and ``equation:`` describe a step inside an observation pipeline, whose inputs come from a running solve, not a container, equations and procedures over containers are lowered by the ``tvboptim`` renderer, and a ``table`` is converted by its importer.

    ``apply_on_dimension`` calls the invocation once per cell of the axes it names (:func:`per_entry`), as the ``tvboptim`` renderer vmaps an equation over them.

    A declared ``execution.precision`` is honoured as that renderer honours it (:func:`declared_precision`): the floating arguments are cast to it, their labels kept, and JAX computes at it during the calls, so a curated JAX function such as ``FCDMatrix`` gives the same values whatever precision the process runs at.

    It imposes no array library: whatever the declared code uses is what runs. The written container is xarray either way.
    """
    name = analysis_name(analysis)

    call = slot_of(analysis, "callable")
    if slot_of(call, "command") is not None:
        raise ValueError(f"analysis {name!r}: declares a `callable.command`, which `execution.backend: command` runs.")
    declared_call = invoked_callable(analysis)
    if declared_call is None:
        from tvbo.specify.datamodel.dialect import ANALYSIS_FORMS

        declared = [k for k in ANALYSIS_FORMS if slot_of(analysis, k) is not None]
        raise ValueError(
            f"analysis {name!r}: declares "
            + (f"only `{declared[0]}:`" if declared else "no invocation")
            + ". An analysis over saved data needs a `callable:` (module + name) or a "
            "`class_call:`; the `function:`/`equation:` forms belong to an observation "
            "pipeline, which is evaluated inside a run, and an `equation:` or `procedure:` "
            "over saved data is rendered by `execution.backend: tvboptim`."
        )
    invoked, is_class = declared_call
    if is_class:
        ctor = {
            key: slot_of(a, "value")
            for key, a in arg_items(slot_of(slot_of(analysis, "class_call"), "constructor_args"), "constructor_args")
        }

        def invoke(**call_kwargs):
            return invoked(**ctor)(**call_kwargs)
    else:
        invoke = invoked
        if not callable(invoke):
            raise TypeError(f"analysis {name!r}: {slot_of(call, 'name')} is not callable.")
    precision, at_precision = declared_precision(slot_of(analysis, "execution"))
    kwargs = {k: floats_as(v, precision) for k, v in kwargs.items()}
    mapped = mapped_axes(analysis)
    with at_precision:
        return per_entry(analysis, invoke, kwargs, mapped) if mapped else invoke(**kwargs)


def render_tvboptim(analysis, kwargs):
    """Renderer that lowers a declarative ``equation:`` analysis to JAX and vmaps it.

    This is the metadata-native form: instead of pointing at arbitrary ``code/`` Python, the analysis states an expression over its named arguments and the axis to map it over, and tvbo emits the realization — so the framework, not the study, owns the parallelism. ``apply_on_dimension`` becomes one ``jax.vmap`` per axis it names, over that axis of every argument carrying it (arguments without it are broadcast, not copied per element), and ``aggregate`` reduces a named axis of the result.

    Output axes are followed by name and label through the expression (:func:`tvbo.specify.elaboration.axis_rules.expression_axes`): ``apply_on_dimension`` first, then the axes the expression leaves, minus ``aggregate.over``, so a primitive that names what it keeps, as ``welch`` puts ``frequency`` in place of the leading axis, needs no help, and a slice keeps the coordinates of the entries it keeps (:func:`_coordinates`). An expression whose axes cannot be followed is read as ELEMENTWISE over the inputs' axes. Either is cross-checked against the result's rank, never read off its shape, and an expression that reshapes or reduces on its own (an outer product, a correlation) fails that check and must declare ``dims:``, which name the axes its expression does not tell; declared ``dims`` that name the axes it does tell otherwise, renamed or reordered, are refused.

    An integer argument, a literal or a 0-d integer array a ``used:`` reads, is a compile-time constant, bound into the expression as its number as an observation step binds a literal, since it may set the shape of the result (``WelchPSD``'s segment and FFT lengths), which a traced value cannot. So is a 0-d float that stands where the generated code needs a fixed value (:data:`tvbo.specify.elaboration.axis_calls.FIXED_ARGUMENTS`): as the integer a length, count, position or flag takes, a float that is no whole number there being refused by name, and as its float where it decides which formula runs, as ``tukey``'s ``alpha``; a sweep over one compiles one kernel per value. Every other argument is traced, so the cells of a sweep over a gain share one compiled kernel. A 0-d float's exact value is still read where the result's axes are followed, as the frequencies a spectrum lies on (:func:`tvbo.specify.elaboration.axis_rules._frequencies`), without being bound into the kernel.

    How that map is spread is declared too. By default it is one ``jit``-ed vmap on one device; ``execution.n_workers`` shards the first mapped axis across devices and ``execution.batch_size`` bounds how many lanes are live per device, both through the same tvboptim machinery an experiment's grid uses (see :func:`map_over`).
    ``execution.accelerator`` pins the platform when JAX has not yet initialised.

    Host-only work stays host-only: a sparse eigensolve, a CIFTI read or a spin-permutation generator is not JAX-expressible and belongs on the ``inprocess`` renderer. This renderer refuses a ``callable:``/``class_call:`` analysis rather than silently jitting code that was never written to be traced.

    A ``procedure:`` is a sequence of such equations, each lowered here in turn (:func:`render_procedure`).

    An argument whose cells along the mapped axes hold an axis at different extents (:func:`tvbo.specify.sources.cells.carries_padding`) cannot be laid on one array with its cells without their padding, so the equation is then evaluated one cell at a time (:func:`per_cell`).
    """
    if slot_of(analysis, "procedure") is not None:
        return render_procedure(analysis, kwargs)
    if _padded_arguments(kwargs):
        return per_cell(analysis, kwargs)
    return render_equation(analysis, kwargs)[0]


def _padded_arguments(kwargs: Mapping) -> bool:
    """Whether an argument of *kwargs* carries the marks of cells padded onto one grid or timed on different machine classes (:func:`tvbo.specify.sources.cells.carries_padding`), on which :func:`render_tvboptim` evaluates an equation one cell at a time."""
    return any(carries_padding(value) for value in kwargs.values() if hasattr(value, "coords"))


def render_command(analysis, kwargs):
    """Renderer that runs the analysis's ``callable.command`` as a process (:func:`tvbo.run.runtimes.command.render_command`), imported on call because that module imports this one's helpers."""
    from tvbo.run.runtimes.command import render_command as run

    return run(analysis, kwargs)


def render_environment(analysis, kwargs):
    """Renderer that makes the analysis's library calls in its ``environment``, located (:func:`environment_location`) as :func:`run_analysis` states it, through tvbo's driver (:func:`tvbo.run.runtimes.environment.run_in_environment`): the ``call`` steps of its ``procedure`` in order, each output stored under its key, or its one ``callable`` with every argument, stored as an in-process callable's return is. Under ``execution.timing`` the driver evaluates the calls ``warmup + repeats`` times in one process and the record has one part per call, timed from its start until what it returned is ready, the peak of the driver's process as ``peak_memory`` and that peak once its imports and inputs were in as ``baseline_memory``.

    Refused, naming the analysis: an equation step, which the driver does not lower, and an analysis with neither a procedure nor a library ``callable``.
    """
    from tvbo.run.runtimes.environment import run_in_environment
    from tvbo.run.timing import RunTiming, all_finite

    name, where = analysis_name(analysis), f"analysis {analysis_name(analysis)!r}"
    call = slot_of(analysis, "callable")
    if slot_of(analysis, "procedure") is not None:
        plan = procedure_plan(analysis, list(kwargs))
        equations = [key for _, key, _, _, _, step_call in plan if step_call is None]
        if equations:
            raise ValueError(
                f"{where}: runs in an `environment` and declares the equation step {', '.join(f'`{k}`' for k in equations)}; there every step is a library call, and an equation over what they return is a further analysis."
            )
        steps = [{"name": key, **step_call} for _, key, _, _, _, step_call in plan]
        outputs = {key: (at, step) for kind, key, at, step, _, _ in plan if kind == "output"}
    elif call is not None and slot_of(call, "module") and slot_of(call, "command") is None:
        arguments = {key: {"name": key} for key in kwargs}
        steps = [
            {
                "name": name,
                "module": str(slot_of(call, "module")),
                "function": str(slot_of(call, "name")),
                "arguments": arguments,
            }
        ]
        outputs = {}
    else:
        raise ValueError(
            f"{where}: runs in an `environment`, which makes library calls: a `procedure` of `call` steps or one `callable` with its `module`."
        )
    timing = RunTiming.declared(analysis)
    evaluations = 1 if timing is None else timing.warmup + timing.repeats
    environment = slot_of(analysis, "environment")
    returned, timed, peak = run_in_environment(where, environment, steps, list(outputs) or [name], kwargs, evaluations)
    if outputs:
        produced = {key: call_output(at, step, returned[key]) for key, (at, step) in outputs.items()}
    else:
        produced = returned[name] if isinstance(returned[name], dict) else {name: returned[name]}
    if timing is None:
        return produced
    finite = all_finite(produced)
    for part, seconds in timed["seconds"].items():
        timing.add(part, seconds, finite)
    record = timing.record(peak, timed["baseline_memory"])
    return produced | {f"timing__{key}": value for key, value in record.items()}


RENDERERS = {
    "inprocess": render_inprocess,
    "tvboptim": render_tvboptim,
    "command": render_command,
    "environment": render_environment,
}
"""Backend name -> renderer ``fn(analysis, kwargs) -> produced``.

``Analysis.execution.backend`` selects one, exactly as it selects an experiment's engine. A backend that renders experiments does not automatically render analyses: this registry is what makes the difference explicit, so an unrendered backend raises instead of being silently run by another.
"""


TIMED_RENDERERS = frozenset({"command", "environment"})
"""The backends of :data:`RENDERERS` that time what they run under ``execution.timing``; every other refuses the declaration."""


_DEFAULT_RENDERER = "inprocess"


def render(analysis, kwargs):
    """Dispatch the declared invocation to the renderer its ``execution.backend`` names (:func:`_renderer`), once what no renderer is handed is refused (:func:`_refuse_before_dispatch`), handing it its operands (:func:`_operands`)."""
    _refuse_before_dispatch(analysis, list(kwargs))
    return _renderer(analysis)(analysis, _operands(analysis, kwargs))


def _refuse_before_dispatch(analysis, names: list) -> None:
    """Refuse, in this order, an ``execution.timing`` on a backend that does not time what it runs (:data:`TIMED_RENDERERS`), a clash of forms (:func:`refuse_beside`) and an argument of *names* that nothing reads (:func:`refuse_unread`): what :func:`render` refuses before it dispatches a call, and ``tvbo validate study`` before it prepares one (:func:`calls`)."""
    if slot_of(slot_of(analysis, "execution"), "timing") is not None and analysis_backend(analysis) not in TIMED_RENDERERS:
        raise NotImplementedError(
            f"analysis {analysis_name(analysis)!r} declares `execution.timing`, and only an analysis that runs a command (`execution.backend: command`) or in an `environment` times what it runs: any other timing record is a run's, declared under an experiment's `execution`."
        )
    refuse_beside(analysis)
    refuse_unread(analysis, [analysis], names)


def _operands(analysis, kwargs: dict) -> dict:
    """The entries of *kwargs* the invocation of *analysis* reads (:func:`invocation_reads`), a curated function's and a ``callable`` or ``class_call`` of its own alike: one only the analysis's own ``coords`` read labels the result (:func:`declared_coordinates`) and is no operand."""
    reads = invocation_reads(analysis, list(kwargs)) if slot_of(analysis, "coords") else None
    return kwargs if reads is None else {k: v for k, v in kwargs.items() if k in reads}


def calls(analysis, kwargs: dict) -> Iterable[dict]:
    """The arguments of each call the renderer of *analysis* would make on *kwargs* (:func:`render`), none made, once what :func:`render` refuses before it dispatches is refused (:func:`_refuse_before_dispatch`, :func:`_renderer`): its operands (:func:`_operands`) at each cell of the axes it maps over, cut as the cell is reached (:func:`entries`), as in process and where the ``tvboptim`` renderer evaluates an equation one cell at a time (:func:`per_cell`), there once an ``aggregate`` over cells of different machine classes is refused (:func:`refuse_machines_aggregated`); and whole, for the one vectorised call of an equation or procedure that renderer lowers on arguments that carry no padding, once its mapped axes are checked as that call checks them (:func:`axis_carriers`). The renderer's own refusals of the form it is handed, and what lowering an equation or a procedure refuses, are not made."""
    _refuse_before_dispatch(analysis, list(kwargs))
    tvboptim = _renderer(analysis) is render_tvboptim
    operands, mapped = _operands(analysis, kwargs), mapped_axes(analysis)
    if tvboptim:
        if not _padded_arguments(operands):
            axis_carriers(analysis, operands, mapped)
            return [operands]
        refuse_machines_aggregated(analysis, operands)
    return entries(analysis, operands, mapped)[0]


def analysis_backend(analysis) -> str:
    """The key of :data:`RENDERERS` the analysis's ``execution.backend`` names, lower-cased, ``environment`` for an analysis whose ``environment`` names an interpreter (:func:`interpreter_environment`), else the default renderer's; an ``execution.backend`` beside such an ``environment`` is refused, its interpreter being what runs the calls."""
    backend = slot_of(slot_of(analysis, "execution"), "backend")
    if interpreter_environment(analysis) is not None:
        if backend:
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: declares `execution.backend: {backend}` beside an `environment`, whose interpreter makes its calls; it declares no backend."
            )
        return "environment"
    return str(backend).lower() if backend else _DEFAULT_RENDERER


def _renderer(analysis):
    """The renderer the analysis's ``execution.backend`` names (:data:`RENDERERS`)."""
    backend = slot_of(slot_of(analysis, "execution"), "backend")
    renderer = RENDERERS.get(analysis_backend(analysis))
    if renderer is None:
        raise NotImplementedError(
            f"analysis {analysis_name(analysis)!r} declares `execution.backend: {backend}`, which "
            f"has no analysis renderer (have {sorted(RENDERERS)}). An analysis is not run "
            "by a different backend than the one it asks for — either register a renderer "
            "for it or declare one that exists."
        )
    return renderer

"""The monitors of a tvboptim program: the class that computes each observation from a run, and the arrays and modules they read."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np

from tvbo.generate.backends.tvboptim.equations import equation_step_code, observation_scalars, resolve_tail_samples
from tvbo.generate.backends.tvboptim.graph import (
    collect_network_edge_arrays,
    collect_network_node_arrays,
    collect_used_argument_arrays,
    edge_const,
    node_const,
    node_label,
    used_const,
)
from tvbo.generate.backends.tvboptim.kernels import kernel_arguments, kernel_sample_count, kernel_support_steps
from tvbo.generate.backends.tvboptim.literals import observed_code, render_jax_default
from tvbo.generate.backends.tvboptim.monitors import adapt_class_reference_for_tvboptim, monitor_class_name
from tvbo.generate.backends.tvboptim.program.reducers import reducer
from tvbo.generate.backends.tvboptim.reductions import reduction_has_memory
from tvbo.generate.backends.tvboptim.stream_periods import (
    assert_measured_window_is_stable,
    assert_transient_on_sample_grid,
    emission_time_period,
)
from tvbo.generate.printing.template_helpers import docstring_text
from tvbo.specify.elaboration.connections import edge_label
from tvbo.specify.elaboration.observation_axes import called_name
from tvbo.specify.elaboration.observations import canonical_observation_ref, last_sampling_kind, tvb_iround
from tvbo.specify.elaboration.pipeline import (
    declared_aggregation,
    equation_constants,
    functions_by_name,
    literal_arguments,
    obs_equation,
    obs_sources,
    observations_read,
    pipeline_step_name,
    renders_equation,
    spells_literal,
    step_input,
    step_output_names,
)
from tvbo.specify.elaboration.values import iter_parameter_values, to_numeric
from tvbo.specify.records import slot_of


class _Program(NamedTuple):
    """What every monitor of one program is resolved against."""

    experiment: Any
    settle: dict[str, Any]
    recorded: list[str]
    observations: dict[str, Any]
    functions: dict[str, Any]
    axes: Any
    reads: dict[str, set[str]]
    has_bids_folder: bool


def monitors(
    experiment, settle, recorded_variable_names, observations, all_observations, reductions, observation_axes, bids_dir
) -> dict[str, Any]:
    """The monitor of each observation computed from a run, in the order they are declared, and what the program defines for them.

    ``monitors`` holds each by its ``kind``: ``bound`` is handed over by the run, ``edges`` is a connectome matrix and ``bids`` a measure of the network's BIDS folder, ``external`` wraps a class the observation names, ``observer`` folds its reducer over the whole window, and ``pipeline`` runs its steps. ``streamed_reducers`` are those a sweep and a streamed run fold through too, and ``folded`` what each reports beside its values: the variable it observes, None where its axes hold none, and the steps between two samples, None where it folds time away. ``memory_monitors`` read history from before the window they are handed, over at most ``kernel_reach`` steps where a kernel does. ``embedded_arrays`` are the arrays of the network and of ``used:`` arguments the monitors name.
    """
    functions = functions_by_name(experiment)
    declared = [_Declared.of(name, obs, functions, all_observations, settle["dt"]) for name, obs in observations.items()]
    read = [{"name": held.name, "pipeline": [step.read for step in held.steps]} for held in declared]
    program = _Program(
        experiment,
        settle,
        list(recorded_variable_names),
        observations,
        functions,
        observation_axes,
        observations_read(read, observations, recorded_variable_names),
        bids_dir is not None,
    )
    resolved = [_monitor(held, reductions[held.name], program) for held in declared]
    folding = [monitor for monitor in resolved if monitor.reducer]
    external = [monitor for monitor in resolved if monitor.kind == "external"]
    return {
        "monitors": resolved,
        "streamed_reducers": [monitor.reducer for monitor in folding],
        "folded": {
            held.name: _folded(held, reductions[held.name], observation_axes) for held in declared if reductions[held.name]
        },
        "memory_monitors": {monitor.name for monitor in resolved if monitor.has_memory},
        "kernel_reach": [monitor.warmup for monitor in resolved if monitor.kind == "pipeline" and monitor.has_memory],
        "embedded_arrays": _embedded_arrays(experiment),
        "bids_observations": sorted({monitor.measure for monitor in resolved if monitor.kind == "bids"}),
        "monitor_modules": _called_modules(declared, functions),
        "monitor_classes": sorted({(monitor.module, monitor.wraps) for monitor in external if monitor.module}),
    }


class _Step(NamedTuple):
    """A step of a pipeline as declared, with what the function it names gives it: the values of its arguments, those bound to an array (``used``), and how it computes. Its ``outputs`` go by its own name where it states none (``names_output``), and reach the result only where it does."""

    name: str
    outputs: list[str]
    names_output: bool
    input: str | None
    arguments: dict[str, Any]
    used: dict[str, str]
    callable: Any
    equation: Any
    source_code: str | None
    per_node: bool
    is_kernel: bool

    @classmethod
    def of(cls, call, index, functions, all_observations) -> _Step:
        """The step *call* at *index*: its body is its own where it states one and names no function, else that of the function it names or is named after."""
        name = pipeline_step_name(call, index)
        function = functions.get(name)
        states_body = any(slot_of(call, slot) for slot in ("source_code", "callable", "equation"))
        body = call if function is None or (states_body and not slot_of(call, "function")) else function

        def given(holder) -> dict:
            values = {str(key): slot_of(held, "value") for key, held in (slot_of(holder, "arguments") or {}).items()}
            return {k: to_numeric(canonical_observation_ref(v, all_observations)) for k, v in values.items() if v is not None}

        reads = canonical_observation_ref(slot_of(call, "input") or slot_of(body, "input"), all_observations)
        output = slot_of(call, "output") or slot_of(body, "output")
        over = slot_of(call, "apply_on_dimension") or slot_of(body, "apply_on_dimension")
        return cls(
            name=name,
            outputs=step_output_names(output, name),
            names_output=bool(output),
            input=str(reads) if reads else None,
            arguments=given(body) | given(call),
            used={
                str(key): used_const(held.used)
                for key, held in (slot_of(call, "arguments") or {}).items()
                if slot_of(held, "value") is None and slot_of(held, "used") is not None
            },
            callable=slot_of(body, "callable"),
            equation=slot_of(body, "equation"),
            source_code=slot_of(body, "source_code"),
            per_node=str(over).split(".")[-1] == "node",
            is_kernel=bool(slot_of(function, "time_range")),
        )

    @property
    def read(self) -> dict[str, Any]:
        """The step as `observations_read` takes it."""
        return {"name": self.name, "output": ",".join(self.outputs), "arguments": self.arguments}

    @property
    def variable(self) -> str:
        """The local its last output is held in."""
        return f"_{self.outputs[-1]}"


class _Declared(NamedTuple):
    """An observation as declared: its record, its sources and equation, its steps, the constants its equations bind, and the class it names, as its reference states it."""

    name: str
    record: Any
    sources: list[str]
    equation: Any
    steps: list[_Step]
    constants: dict[str, Any]
    scalars: dict[str, Any]
    wrapped: dict[str, Any] | None

    @classmethod
    def of(cls, name, record, functions, all_observations, dt) -> _Declared:
        reference = slot_of(record, "class_reference")
        return cls(
            name=str(name),
            record=record,
            sources=obs_sources(record),
            equation=obs_equation(record),
            steps=[_Step.of(call, i, functions, all_observations) for i, call in enumerate(slot_of(record, "pipeline") or [])],
            constants=dict(iter_parameter_values(slot_of(record, "parameters"))),
            scalars=observation_scalars(dt, slot_of(record, "period"), slot_of(record, "downsample_period")),
            wrapped=_wrapped_class(reference, record, dt) if reference else None,
        )

    @property
    def variable_pattern(self) -> str:
        """The pattern the name of each variable it keeps is written through."""
        return slot_of(self.record, "output_variable_name") or "{name}"

    @property
    def label(self) -> str:
        return str(slot_of(self.record, "label") or self.name)


def _wrapped_class(reference, record, dt) -> dict[str, Any] | None:
    """The class *reference* names, as tvboptim's own where the reference names one of TVB; None where the observation's pipeline computes it instead. The steps of history it consumes are declared (``warmup``), never read off the length of its output, since a class that pads or trims would make that wrong and still return a plausible series."""
    warmup = slot_of(reference, "warmup")
    given = {
        str(slot_of(argument, "name")): to_numeric(slot_of(argument, "value"))
        for argument in slot_of(reference, "constructor_args") or []
        if slot_of(argument, "name")
    }
    return adapt_class_reference_for_tvboptim(
        {
            "name": slot_of(reference, "name"),
            "module": slot_of(reference, "module"),
            "constructor_args": given,
            "constructor_arg_codes": {name: repr(value) for name, value in given.items() if value is not None},
            "warmup_steps": tvb_iround(float(to_numeric(warmup)) / dt) if warmup is not None and dt else 0,
        },
        record,
        dt,
    )


def _monitor(held: _Declared, reduction, program: _Program) -> SimpleNamespace:
    """How the program computes the observation *held*, and its reducer where it has one."""
    source = next(iter(held.sources), "")
    label = edge_label(source.split(".", 1)[1]) if source.startswith("network.") else None
    columns = _source_columns(held, program.recorded)
    folds = None
    if reduction is not None:
        if len(columns) > 1 or held.equation:
            raise ValueError(
                f"Observation {held.name!r} reads the sources {held.sources} together or through an equation, but it is computed by a streamed reducer, which reads one recorded variable as recorded. Declare it without the reduction, so its monitor computes it."
            )
        # A reducer folds every step, so its trailing window is counted in steps whatever period the observation records at.
        dt = program.settle["dt"]
        folds = reducer(reduction, held.name, columns[0], dt, resolve_tail_samples(held.record, dt, per_step=True))
    if source.startswith("dataset.subject."):
        kind, given = "bound", {}
    elif label is not None and not held.steps:
        kind, given = "edges", {"value": edge_const(label)}
    elif source.startswith("network.observations."):
        kind, given = "bids" if program.has_bids_folder else "bound", {"measure": source.split("network.observations.")[1]}
    elif held.wrapped:
        kind, given = "external", _external(held, columns, program)
    elif reduction is not None:
        kind, given = "observer", _folding(held, reduction, columns[0], program)
    else:
        kind, given = "pipeline", _pipeline(held, label, columns, program)
    given = {"has_memory": False, "description": slot_of(held.record, "description"), **given}
    return SimpleNamespace(
        name=held.name,
        kind=kind,
        source=source,
        title=" ".join(held.label.splitlines()),
        label=docstring_text(held.label),
        class_name=monitor_class_name(held.name),
        columns=columns,
        reducer=folds,
        **(given | {"description": docstring_text(given["description"] or "Auto-generated observation class.")}),
    )


def _source_columns(held: _Declared, recorded: list[str]) -> tuple[int, ...]:
    """The columns of the recorded trajectory the sources of an observation name, in the order it lists them; the first where it names none or reads the network or data."""
    if not held.sources or (len(held.sources) == 1 and held.sources[0].startswith(("network.", "dataset."))):
        return (0,)
    if missing := [source for source in held.sources if source not in recorded]:
        raise ValueError(
            f"Observation '{held.name}' source {missing} not in recorded variables {recorded}. Add it to model.output or reference it from an observation so the solver records it."
        )
    return tuple(recorded.index(source) for source in held.sources)


def _external(held: _Declared, columns, program: _Program) -> dict[str, Any]:
    """A class the observation names, which the program cannot look into, so its reference says which of two conventions holds for the settle.

    With a declared ``warmup`` the class reads history: that many steps stay in front of the measured window for it to consume, and its output is measured from the first sample on. Without one it returns a sample per period with nothing behind it, and the samples of the settle are dropped, which needs the settle to span whole periods.
    """
    if held.equation:
        raise ValueError(
            f"Observation {held.name!r} declares an equation over the sources {held.sources}, but it is computed by its class_reference, which reads the recorded variables as recorded. Declare the class's computation as pipeline steps instead, which run on the equation's value."
        )
    wrapped, settle = held.wrapped, program.settle
    codes = dict(wrapped["constructor_arg_codes"])
    takes_variable = wrapped["accepts_voi"] or "voi" in codes
    if wrapped["accepts_voi"]:
        codes.setdefault("voi", "voi")
    period = to_numeric(wrapped["constructor_args"].get("period") or slot_of(held.record, "period"))
    grid = max(1, round(float(period) / settle["dt"])) if isinstance(period, (int, float)) else 1
    warmup = int(wrapped["warmup_steps"] or 0)
    if warmup:
        assert_measured_window_is_stable(program.experiment, held.name)
    elif settle["n_transient"]:
        assert_transient_on_sample_grid(program.experiment, held.name, grid, "monitor")
    name, module = wrapped["name"], wrapped["module"]
    return {
        "description": slot_of(held.record, "description") or f"Wraps external class {name} from {module}.",
        "wraps": name,
        "module": module,
        "arguments": ", ".join(f"'{key}': {code}" for key, code in codes.items()),
        "takes_variable": takes_variable,
        # Without a source it records every variable, as `voi=None` means to these classes and to TVB's own monitors.
        "variable": repr((columns[0] if len(columns) == 1 else columns) if held.sources else None),
        "grid": grid,
        "warmup": warmup,
        "has_memory": bool(warmup or wrapped.get("reads_history")),
    }


def _folding(held: _Declared, reduction, column, program: _Program) -> dict[str, Any]:
    """An observation its reducer folds from the whole window, so its value is the one a sweep streams. Where the reducer has a memory, that is the ring of a kernel or the states of an observer, carried from one window to the next across whole periods of ``memory_period`` steps, each of which takes one input in ``input_stride``."""
    convolves, reports = reduction.get("kind") == "convolution", reduction.get("kind") == "monitor"
    has_memory = reduction_has_memory(reduction)
    return {
        "period": repr(float(to_numeric(slot_of(held.record, "period")))) if reports else "dt",
        "has_memory": has_memory,
        "convolves": convolves,
        "memory": "_acc[0]" if convolves else "tuple(_acc[:-2])",
        "memory_period": int(reduction["ds_steps"]) * int(reduction["tr_stride"])
        if convolves
        else int(reduction.get("period_steps") or 1),
        "input_stride": int(reduction.get("stride") or 1) if reports else 1,
        "stamps": _time_stamps(held, program),
        "stamp_period": held.scalars["period"],
        "variable_names": f"_kept_variable_names(result, slice({column}, {column} + 1), {held.variable_pattern!r})",
    }


def _equation(held: _Declared, equation, variable, what, bound, program: _Program) -> str:
    """The code of an *equation* of the observation itself over *variable*, its symbols read from the locals *bound* names, in the order it is written."""
    literals, derived = equation_constants(equation)
    where = f"Observation {held.name!r} {what}"
    constants = {**held.constants, **literals}
    rhs = slot_of(equation, "rhs")
    return equation_step_code(rhs, variable, constants, derived, held.scalars, where, program.functions, bound=bound)


def _time_stamps(held: _Declared, program: _Program) -> str | None:
    """The code of the time stamps the observation declares for its output, over the measured window's ``_time`` and the length ``_n_out`` of the output; None where it declares none."""
    equation = slot_of(held.record, "time_stamps")
    if not slot_of(equation, "rhs"):
        return None
    return _equation(held, equation, "_final", "time_stamps", {"t": "_time", "n": "_n_out"}, program)


def _pipeline(held: _Declared, label, columns, program: _Program) -> dict[str, Any]:
    """An observation computed by the steps of its pipeline and its aggregation, as the lines the monitor runs.

    A kernel convolves against its own history, so its support of ``warmup`` steps stays in front of the measured window: the end of the settle where the window carries one, else what the window before it handed on, else zeros. A pipeline without one, and an observation without a pipeline, never sees the settle. Joined per segment (``segment``), the steps before the kernel's consumer run on the history and on the window apart and meet at its input, as tvboptim's ``HRFBold`` joins its history: ``segment_lines`` end in ``joined``, and the history is held at the rate the kernel is sampled, ``held_rows`` of it.
    """
    record, steps, settle = held.record, held.steps, program.settle
    integration = [str(v) for s in steps for v in (s.input, *s.arguments.values()) if str(v).startswith("integration.")]
    if any("transient" in reference for reference in integration):
        raise ValueError(
            f"Observation {held.name!r} references `integration.transient` in its pipeline. The settle runs as its own scan and hands its endpoint on through `update_history`, so its trajectory is not in the window this pipeline is handed. A kernel's warm-up is supplied from it automatically, at the input, so drop the history reference (and any `prepend_history` step) and read `integration.result`."
        )
    reads_run = label is None and (not steps or any("result" in reference for reference in integration))
    kernels = [step for step in steps if step.is_kernel]
    warmup = kernel_support_steps(kernels[0].name, kernels[0].arguments, program.functions, settle["dt"]) if kernels else 0
    has_memory = bool(reads_run and warmup)
    takes_settle = bool(reads_run and (settle["n_transient"] or warmup))
    if takes_settle:
        assert_measured_window_is_stable(program.experiment, held.name)

    produced = {name for kernel in kernels for name in (kernel.name, kernel.outputs[-1])}
    consumer = next(
        (i for i, s in enumerate(steps) if not s.is_kernel and produced & set(map(str, s.arguments.values()))), None
    )
    joins = str(slot_of(record, "history_join") or "per_segment") == "per_segment"
    segmented = has_memory and joins and consumer is not None
    before = [step for step in steps[:consumer] if not step.is_kernel] if segmented else []
    _refuse_reads_before_the_join(held, before, program)
    joined = before[-1].variable if before else "_data"
    inside = {name for step in before for name in step.outputs} - {joined[1:]}
    named = [name for step in steps if step.names_output for name in step.outputs]

    lines = [(step, _line(held, i, columns, program)) for i, step in enumerate(steps)]
    period = to_numeric(slot_of(record, "period"))
    reported = float(period) if isinstance(period, (int, float)) and period > settle["dt"] else None
    axes = program.axes.dims.get(held.name) or ()
    time_axis = axes.index("time") if "time" in axes else 0
    observed, names = _observed_variables(held, columns, program)
    return {
        "steps": " -> ".join(step.name for step in steps),
        "kernels": [kernel.name for kernel in kernels],
        "reads": {name: monitor_class_name(name) for name in sorted(program.reads[held.name])},
        "variable": repr(columns[0] if len(columns) == 1 else columns),
        "observed": edge_const(label) if label else observed,
        "variable_names": None if label else names,
        "n_observed": 1 if held.equation else len(columns) if held.sources else len(program.recorded),
        "equation": _equation_over_sources(held, columns, program) if held.equation else None,
        "has_memory": has_memory,
        "takes_settle": takes_settle,
        "warmup": warmup,
        "segmented": segmented,
        "held_rows": kernel_sample_count(kernels[0].name, kernels[0].arguments, program.functions, held.scalars)
        if segmented
        else 0,
        "joined": joined,
        "segment_lines": [line for step, line in lines if step in before],
        "kernel_lines": [line for step, line in lines[:consumer] if step.is_kernel] if segmented else [],
        "lines": [line for _, line in (lines[consumer:] if segmented else lines)],
        "outputs": [name for name in named if name not in inside],
        "result": steps[-1].variable if steps else "_data",
        "tail": resolve_tail_samples(record, settle["dt"]),
        "aggregated": _aggregated(held, steps[-1].variable if steps else "_data"),
        "time_axis": time_axis,
        "n_samples": f"_final.shape[{time_axis}]" if time_axis else "len(_final)",
        "stamps": _time_stamps(held, program),
        "stamp_period": held.scalars["period"],
        "reported_period": reported,
        "stamped_in_window": last_sampling_kind(slot_of(step.equation, "rhs") for step in steps) == "window",
    }


def _refuse_reads_before_the_join(held: _Declared, before, program: _Program) -> None:
    """Refuse a step that runs on the history apart from the window and reads what only the window has."""
    for step in before:
        for value in step.arguments.values():
            if isinstance(value, str) and (value in program.recorded or value.split(".")[0] in program.reads[held.name]):
                raise ValueError(
                    f"Observation {held.name!r} step {step.name!r} reads {value!r}, but joined per segment (history_join: per_segment) the steps before the kernel run on the history as well as the window, so they may read only the source and earlier steps. Read it after the kernel, or declare history_join: continuous."
                )


def _observed_variables(held: _Declared, columns, program: _Program) -> tuple[str, str]:
    """What a monitor reads of a run and the names it keeps: its source columns, every recorded variable where it names none, or the one variable its equation makes of them."""
    if held.equation:
        return "self._observe(result.data)", repr((held.variable_pattern.format(name=held.name),))
    kept = "self.voi" if held.sources else "slice(None)"
    names = f"_kept_variable_names(result, {kept}, {held.variable_pattern!r})"
    return ("result.data[:, self.voi, :]" if held.sources else "result.data"), names


def _equation_over_sources(held: _Declared, columns, program: _Program) -> SimpleNamespace:
    """The equation an observation computes over its sources in every step. Each source binds by its name, and a generic name of an input (``X``, ``data``) only where there is one source."""
    alone = f"_{held.sources[0]}" if len(held.sources) == 1 else None
    bound = {source: f"_{source}" for source in held.sources}
    return SimpleNamespace(
        text=docstring_text(slot_of(held.equation, "rhs")),
        sources=list(zip(held.sources, columns, strict=True)),
        value=_equation(held, held.equation, alone, "equation", bound, program),
    )


_AGGREGATIONS: dict[str, Callable[[str], str]] = {
    "mean": "jnp.mean({}, axis=0)".format,
    "median": "jnp.median({}, axis=0)".format,
    "variance": "jnp.var({}, axis=0)".format,
    "std": "jnp.std({}, axis=0)".format,
    "last": "{}[-1]".format,
    "first": "{}[0]".format,
}
"""The code that folds time out of a variable, by the aggregation an observation declares."""


def _aggregated(held: _Declared, variable: str) -> str | None:
    """The value of *variable* with its time folded as the observation's ``aggregation`` says, None where it declares none. A first passage is the first sample at its ``threshold``, or the number of samples where none is.

    Raises:
        ValueError: The aggregation is none a monitor computes, or a first passage names no threshold.
    """
    aggregation = declared_aggregation(held.record)
    if not aggregation:
        return None
    if aggregation in _AGGREGATIONS:
        return _AGGREGATIONS[aggregation](variable)
    if aggregation != "first_passage":
        raise ValueError(
            f"Observation {held.name!r} declares aggregation: {aggregation}, which the tvboptim backend does not compute; it takes {', '.join([*_AGGREGATIONS, 'first_passage'])}."
        )
    threshold = held.constants.get("threshold")
    if threshold is None:
        raise ValueError(
            f"Observation '{held.name}' uses aggregation: first_passage but has no parameters.threshold to cross."
        )
    crossed = f"{variable} >= {threshold}"
    return f"jnp.where(jnp.any({crossed}, axis=0), jnp.argmax({crossed}, axis=0), {variable}.shape[0])"


def _line(held: _Declared, index: int, columns, program: _Program) -> tuple[str, str]:
    """The line of the step at *index*: the locals it assigns, and its call or expression.

    Raises:
        ValueError: The step states no way to compute it, which passed on unchanged would have the right shape and the wrong values.
    """
    step, earlier = held.steps[index], held.steps[:index]
    read = step_input(step.input, [s.name for s in earlier], [s.outputs for s in earlier])
    given = "_data" if read is None else f"_{read}"
    outputs = ", ".join(f"_{name}" for name in step.outputs)
    dims, laid = None, None
    if held.name in program.axes.reads:
        dims, laid = program.axes.reads[held.name][index], program.axes.laid[held.name][index]
    if step.is_kernel:
        # Called where the monitor runs and never in its constructor, so it is traced with its caller: evaluated eagerly it differs in the last bit.
        values = kernel_arguments(program.functions[step.name], step.arguments, held.scalars)
        return outputs, f"{step.name}({', '.join(f'{name}={value!r}' for name, value in values.items())})"
    if slot_of(step.callable, "name"):
        module, name = slot_of(step.callable, "module"), slot_of(step.callable, "name")
        called = f"{module}.{name}" if module else name
        if step.per_node:
            return outputs, _per_node(called, step, given)
        return outputs, _call(called, step, given, held, program, repr)
    if step.name in program.functions:
        # An equation computes on its arguments as arrays, so a list is handed to it as one.
        literal = render_jax_default if renders_equation(program.functions[step.name]) else repr
        return outputs, _call(called_name(laid, step.name, held.name, index), step, given, held, program, literal)
    if step.source_code:
        return outputs, step.source_code.replace("_input", given)
    if slot_of(step.equation, "rhs"):
        literals, derived = equation_constants(step.equation)
        local = {name for s in held.steps for name in (s.name, *s.outputs)}
        bound = {name: f"_{value}" for name, value in step.arguments.items() if isinstance(value, str) and value in local}
        return outputs, equation_step_code(
            slot_of(step.equation, "rhs"),
            given,
            {**held.constants, **literal_arguments(step.arguments), **literals},
            derived,
            held.scalars,
            f"Observation {held.name!r} step {step.name!r}",
            program.functions,
            dims,
            bound={**bound, **step.used},
            laid_axes=getattr(laid, "env", None),
        )
    raise ValueError(
        f"Observation {held.name!r} step {step.name!r} declares no equation, callable or source_code, so there is nothing to emit for it. A step that cannot be resolved must not be emitted as a pass-through: the monitor would return its input unchanged, with the right shape and the wrong values."
    )


def _call(called, step: _Step, given, held: _Declared, program: _Program, literal) -> str:
    """The call of *called* with the arguments of *step*, or with its input alone where it has none."""
    arguments = [f"{name}={_argument(value, given, held, program, literal)}" for name, value in step.arguments.items()]
    arguments += [f"{name}={constant}" for name, constant in step.used.items()]
    return f"{called}({', '.join(arguments) or given})"


def _argument(value, given, held: _Declared, program: _Program, literal) -> str:
    """The code of an argument's *value*, which names a recorded variable, a source, an output of a step, the step's input (``data``), the run (``integration.*``), another observation or one of its named outputs, an array of the network or of the observation's ``data_source``; any other value is itself."""
    if not isinstance(value, str) or spells_literal(value):
        return literal(value) if not isinstance(value, str) else value
    prefix, _, key = value.partition(".")
    if value in program.recorded:
        return f"result.data[:, {program.recorded.index(value)}, :]"
    if value in {name for step in held.steps for name in (step.name, *step.outputs)}:
        return f"_{value}"
    if value == "data":
        return given
    if value in held.sources or prefix == "integration":
        return "_data"
    if value in program.observations:
        return observed_code(f"_{value}_result")
    if prefix in program.observations:
        return observed_code(f"_{prefix}_result", key)
    if node := node_label(value):
        return node_const(node)
    if edge := edge_label(value):
        return edge_const(edge)
    return f"_DATA_SOURCES[{key!r}]" if prefix == "data_source" else repr(value)


def _per_node(called, step: _Step, given) -> str:
    """The convolution *called* of every variable and node of the input with a kernel, along time."""
    kernel = next((f"_{step.arguments[name]}" for name in ("in2", "kernel") if name in step.arguments), "_kernel")
    mode = repr(step.arguments.get("mode", "valid"))
    over_nodes = f"jax.vmap(lambda x: {called}(x, {kernel}, {mode}), in_axes=1, out_axes=1)"
    return f"jax.vmap(lambda y: {over_nodes}(y), in_axes=1, out_axes=1)({given})"


def _folded(held: _Declared, reduction, axes) -> tuple[str | None, int | None]:
    """The name of the variable a reduced observation observes, and the steps between two of its samples."""
    has_variable = "variable" in (axes.dims.get(held.name) or ())
    return (held.variable_pattern.format(name=held.sources[0]) if has_variable else None), emission_time_period(reduction)


def _embedded_arrays(experiment) -> list[tuple[str, str]]:
    """The arrays the program holds as constants, by name: matrices of the connectome, values of its nodes, and what ``used:`` arguments read. Text, such as the labels of regions, stays a numpy array, since jax has none."""
    held = {edge_const(label): values for label, values in sorted(collect_network_edge_arrays(experiment).items())}
    held |= {node_const(label): values for label, values in sorted(collect_network_node_arrays(experiment).items())}
    held |= dict(sorted(collect_used_argument_arrays(experiment).items()))
    return [
        (name, f"{'np' if np.asarray(values).dtype.kind in 'OSU' else 'jnp'}.array({values!r})")
        for name, values in held.items()
    ]


def _called_modules(declared: list[_Declared], functions) -> set[str]:
    """The modules the callables of the pipelines and of the declared functions live in, but for those every program imports."""
    callables = [step.callable for held in declared for step in held.steps]
    callables += [slot_of(function, "callable") for function in functions.values()]
    return {slot_of(call, "module") for call in callables if call} - {None, "", "jax", "numpy", "np", "jnp", "equinox", "eqx"}

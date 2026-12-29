"""What an observation computes, step by step: its sources, the steps of its pipeline, and what each of them reads, is called and returns."""

from collections.abc import Mapping, Sequence
from typing import Any

from tvbo.specify.elaboration.connections import edge_label
from tvbo.specify.elaboration.values import iter_parameter_values, to_numeric
from tvbo.specify.records import as_list, keyed_items, slot_of

# Import roots whose callables are JAX-traceable, so a pipeline stage calling one still fits inside a jitted/vmapped observable; anything else is host code (numpy/scipy/sklearn/...).
_JAX_TRACEABLE_MODULE_ROOTS = ("jax", "jnp", "jaxlib", "tvboptim", "tvbo", "equinox", "optax", "diffrax")

TVB_MONITORS = "tvb.simulator.monitors"
"""The module of TVB's monitor classes, which a ``class_reference`` names for every backend: the tvb backend runs the class, the tvboptim backend its own equivalent."""


def pipeline_stage_is_host(stage: Any) -> bool:
    """True when an observation pipeline stage calls code that cannot trace under ``jit``.

    A stage's ``callable`` is emitted as ``<module>.<name>(...)`` inside the observation monitor, so whether the whole observable can be jitted/vmapped is decided by the code it names. ``Callable.traceable`` states that outright and wins when set; otherwise the import root decides, a JAX-native one (``jax.scipy.signal.fftconvolve``, ``tvboptim.observations.observation.compute_fc``) tracing and a host one (``scipy.signal``, ``numpy``) not. Inference by import root cannot see a study-local module written against the backend's array API — ``code/`` is never a library root — so a study that writes its observations in ``jax.numpy`` must say ``traceable: true`` to be believed. A wrong claim is not caught here: a host NumPy/SciPy callable declared traceable fails inside the trace instead. A stage with no ``callable`` is a rendered equation and always traces.
    """
    call = getattr(stage, "callable", None)
    declared = getattr(call, "traceable", None) if call is not None else None
    if declared is not None:
        return not bool(declared)
    module = str(getattr(call, "module", "") or "") if call is not None else ""
    if not module:
        return False
    return module.split(".", 1)[0] not in _JAX_TRACEABLE_MODULE_ROOTS


def data_source_arrays(experiment: Any) -> dict:
    """Every array an observation declares through ``data_source``, keyed by the name a pipeline argument uses to reach it (``data_source.<key>``).

    A ``data_source`` naming a Network YAML is a projection: an EEG/MEG gain, a sensor array, any matrix that links the simulated nodes to something else. Each entry records the path and the edge to read, never the numbers -- the generated module loads them once at run time, so the array is a traced constant inside the observable instead of a file the pipeline opens per cell. Paths stay as declared and are resolved against the spec directory at run time, which is what lets the same module run from the study and from an emitted kit whose ``spec/`` holds the frozen companion.

    Returns ``{key: {"path": str, "edge": str, "observation": str}}``. Keyed by edge label, so two observations projecting through the same gain share one bound array; two naming the same edge of *different* networks are a name collision the pipeline reference ``data_source.<key>`` cannot resolve, and raise here rather than binding whichever came last. The collection is read through :func:`tvbo.specify.records.keyed_items`, so either spelling of it is read.
    """
    out: dict[str, dict] = {}
    for name, obs in keyed_items(getattr(experiment, "observations", None), "observations"):
        ds = getattr(obs, "data_source", None)
        path = str(getattr(ds, "path", "") or "") if ds is not None else ""
        if not path or not path.endswith((".yaml", ".yml")):
            continue
        edge = str(getattr(ds, "key", "") or "gain")
        entry = {"path": path, "edge": edge, "observation": str(name or getattr(obs, "name", ""))}
        prior = out.get(edge)
        if prior is not None and prior["path"] != path:
            raise ValueError(
                f"observations {prior['observation']!r} and {entry['observation']!r} both declare "
                f"data_source key {edge!r} but name different networks ({prior['path']!r} vs {path!r}); "
                f"`data_source.{edge}` would be ambiguous — give one of them its own `key`."
            )
        out[edge] = entry
    return out


def forward_traced_observations(observations: dict, functions: Mapping | None = None) -> set[str]:
    """Names of the raw observations a forward run evaluates under ``jax.jit``, as a loss evaluates them.

    Traced and eager evaluation differ in the last bit wherever XLA folds a constant, a kernel generated from the monitor's own parameters for one, so a monitor evaluated eagerly after the run would not give the value a fit sees. A pipeline monitor whose every stage is JAX code is traced; a class reference, a dynamics observer, a streaming reduction and a pipeline with a host stage are evaluated as they are. A stage is a host stage through its own callable or through the callable of the declared Function it names in *functions*, the experiment's functions by name.
    """
    functions = functions or {}

    def is_host(index, stage):
        return pipeline_stage_is_host(stage) or pipeline_stage_is_host(functions.get(pipeline_step_name(stage, index)))

    return {
        str(name)
        for name, obs in observations.items()
        if getattr(obs, "pipeline", None)
        and not getattr(obs, "class_reference", None)
        and not getattr(obs, "dynamics", None)
        and not getattr(obs, "reduce", None)
        and not any(is_host(index, stage) for index, stage in enumerate(obs.pipeline))
    }


def has_host_pipeline(observations: Any) -> bool:
    """True when any of *observations* reaches a host callable in its pipeline.

    The collection is read through :func:`tvbo.specify.records.keyed_items`, so either spelling of it is read.
    """
    return any(
        pipeline_stage_is_host(stage)
        for _name, obs in keyed_items(observations, "observations")
        for stage in (getattr(obs, "pipeline", None) or [])
    )


def spells_literal(value: Any) -> bool:
    """Whether an argument *value* is a literal, passed as written: a number, boolean or list, or a string spelling a number. Any other string names an observation or is a string of its own."""
    if not isinstance(value, str):
        return True
    try:
        float(value)
    except ValueError:
        return False
    return True


def pipeline_equation_parameters(pipeline: Any) -> dict[str, Any]:
    """Collect equation parameters from all observation pipeline steps."""
    values = {}
    for step in pipeline or []:
        equation = getattr(step, "equation", None)
        if equation is None:
            continue
        for parameter_name, value in iter_parameter_values(getattr(equation, "parameters", None)):
            values[parameter_name] = value
    return values


def obs_sources(obs: Any) -> list[str]:
    """Every ``source`` entry of an observation as a string, in the order it lists them."""
    return [str(s) for s in as_list(slot_of(obs, "source"))]


def obs_source(obs: Any) -> str | None:
    """An observation's first ``source`` entry as a string, or None when it declares none."""
    return next(iter(obs_sources(obs)), None)


def obs_equation(obs: Any) -> Any:
    """The ``equation`` an observation computes over its sources, or None when it declares none with a right-hand side."""
    equation = slot_of(obs, "equation")
    return equation if slot_of(equation, "rhs") else None


def monitor_computed(obs: Any) -> bool:
    """True when only *obs*'s generated monitor computes it: a ``pipeline``, an ``equation`` or a second ``source`` stands between its value and one recorded column, so no shortcut that reads that column may stand in for it."""
    return bool(as_list(slot_of(obs, "pipeline")) or obs_equation(obs) is not None or len(obs_sources(obs)) > 1)


def is_streaming(obs: Any) -> bool:
    """True when an observation opts into streaming with ``reduce: streaming``."""
    rm = slot_of(obs, "reduce")
    return rm is not None and str(getattr(rm, "value", rm)) == "streaming"


def declared_aggregation(obs: Any) -> str:
    """The ``aggregation`` over time *obs* declares, in lower case; empty where it declares none, or ``none``."""
    declared = slot_of(obs, "aggregation")
    text = str(getattr(declared, "value", declared) or "").lower()
    return "" if text == "none" else text


def pipeline_step_name(func_call: Any, index: int) -> str:
    """The name the pipeline step at position *index* goes by: the function it references, else its inline callable's output or name, else its own name, else ``step<index>``, its place in the pipeline."""
    func_ref = slot_of(func_call, "function")
    if func_ref:
        return str(func_ref) if isinstance(func_ref, str) else str(slot_of(func_ref, "name", func_ref))
    inline_callable = slot_of(func_call, "callable")
    if inline_callable:
        return str(slot_of(func_call, "output") or slot_of(inline_callable, "name") or "callable_step")
    return slot_of(func_call, "name") or f"step{index}"


def parse_reference(
    val: Any,
    observations: Any = (),
    var_names: Sequence[str] = (),
    step_names: Any = None,
    current_obs_name: str | None = None,
) -> tuple[str, Any]:
    """What a pipeline argument's value or a step's declared input *val* refers to, as ``(kind, reference)``.

    The kinds are ``input``, a pipeline local, ``integration``, the simulation's result or settle, ``network``, a network property, and ``data_source``, an array the observation declares through ``data_source`` and binds at run time, each read from ``<kind>.<key>`` as ``key``; ``step``, an earlier step's output among *step_names*, or ``<current_obs_name>.<key>``; ``observation``, a named output ``<observation>.<key>`` of one of *observations*, as ``(observation, key)``; ``source_data``, one of *observations* itself; ``statevar``, one of the recorded *var_names*, as its column; and ``literal``, the value itself, a number where text spells one.
    """
    if not isinstance(val, str):
        return ("literal", val)
    if "." in val and not val.replace(".", "").replace("-", "").replace("_", "").isdigit():
        prefix, key = val.split(".", 1)
        if prefix in ("input", "integration", "network", "data_source"):
            return (prefix, key)
        if current_obs_name and prefix == current_obs_name:
            return ("step", key)
        if prefix in observations:
            return ("observation", (prefix, key))
    if step_names and val in step_names:
        return ("step", val)
    if val in observations:
        return ("source_data", val)
    if val in var_names:
        return ("statevar", var_names.index(val))
    try:
        return ("literal", float(val) if "." in val else int(val))
    except ValueError:
        return ("literal", val)


def step_output_names(output: Any, name: str) -> list[str]:
    """The names a pipeline step's outputs go by, in order: those its declared *output* lists, comma-separated, else *name*, the name the step goes by (:func:`pipeline_step_name`)."""
    return [o.strip() for o in str(output or name).split(",")]


def observations_read(obs_list: Sequence[Mapping], observations: Any, var_names: Sequence[str]) -> dict[str, set[str]]:
    """The observations each of *obs_list*'s pipeline steps read through their arguments (:func:`parse_reference`), by bare name or by a named output (``psd.frequencies``), keyed by the reading observation's name; a monitor builds the monitors of those it reads.

    Raises:
        ValueError: Observations read one another in a ring, one reading itself included, so none of them can be computed first; naming the ring.
    """
    from graphlib import CycleError, TopologicalSorter

    reads = {}
    for info in obs_list:
        pipeline = info["pipeline"]
        steps = {s["name"] for s in pipeline} | {o for s in pipeline for o in step_output_names(s.get("output"), s["name"])}
        refs = [
            parse_reference(v, observations, var_names, steps, info["name"])
            for s in pipeline
            for v in (s.get("arguments") or {}).values()
        ]
        reads[info["name"]] = {
            ref if kind == "source_data" else ref[0] for kind, ref in refs if kind in ("observation", "source_data")
        }
    try:
        TopologicalSorter(reads).prepare()
    except CycleError as exc:
        raise ValueError(
            f"Observations {' -> '.join(map(repr, exc.args[1]))} read one another's values through their step arguments, so none of them can be computed first; read the source or an earlier step instead."
        ) from exc
    return reads


def step_input(declared: Any, names: Sequence[str], outputs: Sequence[Sequence[str]]) -> str | None:
    """The output a pipeline step reads, of the steps before it, which go by *names* and write *outputs* (:func:`step_output_names`), or None where it reads the pipeline's own input.

    A *declared* ``input`` names an earlier step, whose last output it reads, ``integration.*``, the pipeline's own input, or an output by its name. Without one the first step reads the pipeline's own input and every later one the last output of the step before it.
    """
    if not declared:
        return outputs[-1][-1] if outputs else None
    if str(declared) in names:
        return outputs[list(names).index(str(declared))][-1]
    return None if parse_reference(declared)[0] == "integration" else str(declared).strip()


def observations_by_name(experiment: Any) -> dict[str, Any]:
    """The experiment's observations keyed by name, whichever form the slot holds."""
    return {str(k): v for k, v in keyed_items(slot_of(experiment, "observations"), "observations")}


def functions_by_name(experiment: Any) -> dict[str, Any]:
    """The experiment's functions keyed by name, whichever form the slot holds."""
    return {str(k): v for k, v in keyed_items(slot_of(experiment, "functions"), "functions")}


def step_identity(step: Any) -> str:
    """What a pipeline *step* computes, the one key the streaming-reducer registry (:mod:`tvbo.generate.backends.tvboptim.streaming_reducers`) and :data:`_PIPELINE_STEP_KINDS` are looked up by: ``module.name`` for a ``callable``, the ``iri`` of the curated function a step without one names, else the name of its operation (:func:`step_reducer_name`). A table falls back from the identity to its bare name, the part after the last dot (:func:`tvbo.specify.elaboration.pipeline.by_identity`)."""
    call = slot_of(step, "callable")
    if slot_of(call, "name"):
        module = slot_of(call, "module")
        return f"{module}.{call.name}" if module else str(call.name)
    return str(slot_of(step, "iri") or step_reducer_name(step))


def step_reducer_name(step: Any) -> str:
    """Name of a pipeline step's operation.

    A step names its operation in one of three ways and all three occur in curated observation models: a ``callable`` reference, a ``function`` reference, or — for a step that carries its own ``equation`` — the step's own ``name``.
    """
    for slot in ("callable", "function"):
        ref = slot_of(step, slot)
        if ref is not None:
            return str(slot_of(ref, "name", ref))
    return str(slot_of(step, "name", "") or "")


def source_names(obs: Any) -> list[str]:
    """The names *obs* declares in its ``source``, in order."""
    return [str(slot_of(s, "name", s)) for s in as_list(slot_of(obs, "source"))]


def step_holder(step: Any, functions: Mapping[str, Any]) -> Any:
    """What a pipeline *step* computes by: the step itself where it carries an ``equation``, a ``callable`` or ``output_dims`` (an ``iri:`` step carries its curated function's, merged into it), else the experiment function its ``function:`` names, else None."""
    if any(slot_of(step, slot) is not None for slot in ("equation", "callable", "output_dims")):
        return step
    ref = slot_of(step, "function")
    return functions.get(str(slot_of(ref, "name", ref))) if ref else None


def is_defined(call: Any, functions: Mapping[str, Any] | None = None) -> bool:
    """Whether something defines what *call*, a pipeline step or a function, computes: an ``equation``, its ``source_code`` or a ``callable`` that names its ``module``, its own or those of the one of *functions* a step calls by its ``function``, its ``callable``'s name or its own."""
    if slot_of(call, "equation") or slot_of(call, "source_code") or slot_of(slot_of(call, "callable"), "module"):
        return True
    named = slot_of(call, "function") or slot_of(slot_of(call, "callable"), "name") or slot_of(call, "name")
    function = (functions or {}).get(str(slot_of(named, "name", named)))
    return function is not None and is_defined(function)


def is_network_observation(obs: Any) -> bool:
    """Check if observation is bound from data rather than the simulation state.

    True when the source starts with ``network.observations`` or ``dataset.subject`` (data targets), or when a PIPELINE-LESS observation sources a connectome matrix (``network.weight`` / ``network.edges.<label>``, resolved through ``edge_label`` — matching the observation template's network-edge branch). These are materialized into a module-level constant and bound at ``run_experiment`` time, not recorded from the solver. A matrix source WITH a pipeline stays a simulation-side monitor class whose callable receives the matrix as an argument, so it is NOT classified here. The slot is multivalued; accept both scalar and list forms.
    """
    if not obs:
        return False
    source = getattr(obs, "source", None)
    if not source:
        return False
    if isinstance(source, (list, tuple)):
        items = source
    else:
        items = [source]
    has_pipeline = bool(getattr(obs, "pipeline", None))
    for item in items:
        name = item.name if hasattr(item, "name") else item
        s = str(name)
        if s.startswith("network.observations") or s.startswith("dataset.subject"):
            return True
        if not has_pipeline and s.startswith("network.") and edge_label(s) is not None:
            return True
    return False


def is_external_observation(obs: Any) -> bool:
    """Check if observation is external (has data_source or network.observations source)."""
    if not obs:
        return False
    # Explicit data_source
    if getattr(obs, "data_source", None):
        return True
    # Source pointing to network.observations.*
    return is_network_observation(obs)


SOURCE_ARG_NAMES = ("data", "X", "x", "input", "timeseries", "a")
"""Names by which a pipeline step's first argument refers to the series it is handed rather than to a constant."""


def argument_values(arguments: Any) -> dict[str, Any]:
    """Each of a pipeline stage's *arguments* by name, to its ``value``, ``None`` where it declares none."""
    return {str(name): slot_of(argument, "value") for name, argument in keyed_items(arguments, "arguments")}


def names_read(obs: Any, functions: Mapping[str, Any]) -> set[str]:
    """Every text *obs* may read something by: its sources and the values its steps' arguments carry, those a step states and the defaults of the experiment function it names or is named after (:func:`pipeline_step_name`)."""
    read = set(source_names(obs))
    for index, step in enumerate(as_list(slot_of(obs, "pipeline"))):
        for holder in (step, functions.get(pipeline_step_name(step, index))):
            read |= {v for v in argument_values(slot_of(holder, "arguments")).values() if isinstance(v, str)}
    return read


def literal_arguments(values: Mapping) -> dict[str, Any]:
    """The entries of *values*, an argument name to its value, whose value is a number, a boolean or an array bound with ``used:`` (:class:`tvbo.specify.sources.matrix_io.StagedArray`, which spells itself as the module constant it is read into): the constants a pipeline stage's literal arguments give its equation by name."""
    from tvbo.specify.sources.matrix_io import StagedArray

    return {str(name): value for name, value in values.items() if isinstance(value, (int, float, StagedArray))}


def equation_constants(equation: Any) -> tuple[dict[str, Any], dict[str, str]]:
    """The constants an equation binds by name, as ``(literals, derived)``.

    A parameter declared with a ``value`` is that number; one declared with an ``equation`` is derived from the experiment's own scalars (its ``rhs``), which is how a stride stays right on an integration grid it was not written for. A parameter with neither binds nothing here.
    """
    literals, derived = {}, {}
    for name, parameter in (slot_of(equation, "parameters") or {}).items():
        rhs = slot_of(slot_of(parameter, "equation"), "rhs")
        if rhs is not None:
            derived[str(name)] = str(rhs)
        elif slot_of(parameter, "value") is not None:
            literals[str(name)] = to_numeric(parameter.value)
    return literals, derived


def get_source_code(func):
    """Backend-ready source text a function supplies directly, or ``None``.

    A ``Function`` states its body either as an ``equation`` (symbolic, printed per backend) or as ``source_code`` (already written in the target language). A generator that reads only the first emits nothing for the second — which is how the JAX observation for ``kuramoto_order`` came out as ``data = 0.0``.
    """
    if getattr(func, "source_code", None):
        return func.source_code
    equation = getattr(func, "equation", None)
    if equation is not None and getattr(equation, "pycode", None):
        return equation.pycode
    return None


def renders_equation(func) -> bool:
    """Whether *func*'s body is printed from its ``equation``, which computes on its arguments as arrays: it has one, and no code of its own (:func:`get_source_code`), time range or callable."""
    equation = getattr(func, "equation", None)
    return (
        bool(getattr(equation, "rhs", equation))
        and get_source_code(func) is None
        and not getattr(func, "time_range", None)
        and getattr(func, "callable", None) is None
    )


def by_identity(table: dict, identity: str):
    """The entry *table* keys under a pipeline step's *identity*, else under its bare name, the part after the last dot, else ``None``."""
    return table.get(identity) or table.get(identity.rpartition(".")[2])

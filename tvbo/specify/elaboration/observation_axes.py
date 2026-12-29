"""The named axes every observation's value carries, followed through its pipeline step by step."""

import re
from collections import ChainMap
from collections.abc import Callable, Container, Iterable, Mapping
from typing import Any, NamedTuple

from tvbo.specify.elaboration.axis_calls import text_arguments
from tvbo.specify.elaboration.axis_pairing import PositionalPairing, broadcast_by_name
from tvbo.specify.elaboration.axis_rules import axis_symbols, expression_dims
from tvbo.specify.elaboration.observations import canonical_observation_ref
from tvbo.specify.elaboration.pipeline import (
    SOURCE_ARG_NAMES,
    TVB_MONITORS,
    argument_values,
    declared_aggregation,
    functions_by_name,
    is_network_observation,
    is_streaming,
    names_read,
    observations_by_name,
    parse_reference,
    pipeline_step_name,
    renders_equation,
    source_names,
    spells_literal,
    step_holder,
    step_identity,
    step_input,
    step_output_names,
    step_reducer_name,
)
from tvbo.specify.elaboration.shapes import EDGE_DIMS, declared_output_dims
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.equations.text import sympify
from tvbo.specify.records import as_list, keyed_items, slot_of


def step_kind(step: Any) -> str | None:
    """The reduction kind :data:`_PIPELINE_STEP_KINDS` records for the pipeline *step* (:func:`step_identity`), else ``None``."""
    from tvbo.specify.elaboration.pipeline import by_identity

    return by_identity(_PIPELINE_STEP_KINDS, step_identity(step))


# The canonical symbol an observer's expressions use for the signal it observes, bound to whatever the observation's `source` names. It is what lets an observation model be curated once and pointed at any model's state variable, the same role `x_j` plays in a curated coupling's pre_expression.
OBSERVER_INPUT = "x"


TRAJECTORY_DIMS = ("time", "variable", "node")
"""The axes of the trajectory window a monitor reads, ``data[:, voi, :]``: a mode-coupled model's modes are folded into the variable axis, so the rank is three whatever the model."""


_REDUCTION_DIMS = {
    "convolution": TRAJECTORY_DIMS,  # HRF-Volterra BOLD: one kept sample per TR
    "stride": TRAJECTORY_DIMS,  # decimation: every k-th sample
    "comoment": EDGE_DIMS,  # cumulative co-moment FC: a node-by-node matrix
    "recurrence": TRAJECTORY_DIMS[1:],  # a folded statistic: one value per node
    "monitor": TRAJECTORY_DIMS,  # a co-integrated observer emitting at its period
    "wave": ("group", "metric"),  # grouped wave detector: per-group scalar metrics
}


def reduction_dims(red: dict[str, Any] | None) -> tuple:
    """The axis names a reduction's output carries.

    A reduction's output shape is fixed by its kind, so its axes are named here — where the reducer is chosen — and travel with it to the result container. Naming them at the point of production is what keeps a reduced observation keyed like every other tvbo array without anyone re-deriving the axes from shape afterwards, which cannot distinguish (say) a frequency-by-node spectrum from a node-by-node matrix. A reduction of a model variable keeps the variable axis of :data:`TRAJECTORY_DIMS`, streamed or materialised; an observer whose readout is one number over all nodes keeps only its times.
    """
    if not red:
        return ()
    dims = _REDUCTION_DIMS.get(str(red.get("kind")), ())
    return tuple(d for d in dims if d == "time") if red.get("scalar") else dims


_PIPELINE_STEP_KINDS = {
    "compute_fc": "comoment",
    "tvbo:functions/FCMatrix": "comoment",
}
"""Reduction kind a pipeline step computes, keyed by its :func:`step_identity`, for the steps that do not preserve their input's axes.

Keyed to a KIND rather than to axis names, so a step and the streaming reducer that replaces it (``compute_fc`` / ``windowed_fc``, which declares ``comoment``) cannot end up naming the same node-by-node matrix's axes differently. :data:`_REDUCTION_DIMS` stays the one place a kind's axes are spelled.

A step carrying only an ``equation`` has the axes :func:`equation_dims` follows by name through its expression, unless its identity has a kind here, as the curated ``FCMatrix`` has. A named step (``callable``/``function``, or a bare ``name``) is an opaque operation of the same rank or another: ``compute_fc`` turns a ``(time, node)`` trajectory into a node-by-node matrix, so propagating the source's axes through it would hang the node labels on the column axis and call the row axis ``time``. A named step absent from this table has the axes its function declares in ``output_dims`` (:func:`tvbo.specify.elaboration.shapes.declared_output_dims`), and one that declares none leaves the observation unlabelled rather than guessed.
"""


def _transformed_after_pipeline(obs: Any) -> bool:
    """Whether something beyond its pipeline transforms *obs*'s value: an ``aggregation``, a ``reduce``, an observer's ``dynamics`` or an external ``class_reference`` monitor. A ``tail_samples`` slices the leading axis and keeps every axis, so it is not among them."""
    transforms = (slot_of(obs, slot) for slot in ("reduce", "dynamics", "class_reference"))
    return bool(declared_aggregation(obs)) or any(t is not None for t in transforms)


def _reads_model(obs: Any, obs_by_name: Mapping[str, Any]) -> bool:
    """Whether *obs* sources model variables only: no other observation and no dotted reference. One named after the variable it records sources that variable, as in :func:`tvbo.specify.elaboration.observations.source_observations`."""
    sources, others = source_names(obs), set(obs_by_name) - {slot_of(obs, "name")}
    return bool(sources) and not any(s in others or "." in s for s in sources)


def _input_axes(inputs: list) -> tuple | None:
    """The axes of what a step reads as its one input, of the *inputs* it is handed: those of its one input, or of several equal ones, ``None`` where they differ or there are none."""
    return inputs[0] if len(set(inputs)) == 1 else None


_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
"""A name as an equation's text writes it."""


class LaidEquation(NamedTuple):
    """A pipeline step's equation whose operands :func:`laid_equation` lays on one set of axes by name: the axes each symbol it reads carries, in the order :func:`laid_equation` lists them, the text each argument the step gives as text binds where it stands in an axis or a name position, and the experiment function the step calls for it, ``None`` for the step's own equation."""

    env: dict
    texts: dict
    function: str | None


def laid_function_name(function: str, observation: str, index: int) -> str:
    """The name of experiment *function* specialised to step *index* of *observation*, its equation laid on the axes its arguments carry there (:class:`LaidEquation`)."""
    return f"{function}__{observation}_s{index}"


def called_name(laid: LaidEquation | None, name: str, observation: str, index: int) -> str:
    """The name by which step *index* of *observation* calls its function *name*: the copy :func:`laid_functions` defines for that step where *laid*, the step's :class:`LaidEquation`, lays an experiment function, else *name*."""
    return name if laid is None or laid.function is None else laid_function_name(laid.function, observation, index)


def laid_functions(laid: Mapping[str, list], functions: Mapping[str, Any]) -> list[tuple[Any, dict]]:
    """Each experiment function of *functions* a pipeline step calls on arguments whose axes its equation lays by name, *laid* as :func:`observation_axes` gives it: a copy named for that step (:func:`laid_function_name`), with the axes its :class:`LaidEquation` lays it on.

    The copy computes the call the step makes: each argument the step gives as text in an axis or a name position (:attr:`LaidEquation.texts`) is written there in the copy's equation, as :func:`laid_equation` reads it.

    Raises:
        ValueError: A copy would be named as an experiment function or another copy is, naming the step and what else goes by the name.
    """
    copies: dict[str, str] = {}
    out = []
    for observation, steps in laid.items():
        for i, equation in enumerate(steps):
            if equation is None or equation.function is None:
                continue
            function = functions[equation.function]
            name = laid_function_name(equation.function, observation, i)
            copy = f"copy of function {equation.function!r} laid for step {i} of observation {observation!r}"
            taken = "an experiment function" if name in functions else f"the {copies[name]}" if name in copies else None
            if taken:
                raise ValueError(
                    f"The {copy} would be named {name!r}, as {taken} already is; rename the function or the observation."
                )
            copies[name] = copy
            rhs = _IDENTIFIER.sub(lambda m, texts=equation.texts: texts.get(m[0], m[0]), str(function.equation.rhs))
            written = function.equation.model_copy(update={"rhs": rhs})
            out.append((function.model_copy(update={"name": name, "equation": written}), equation.env))
    return out


def _signature(function: Any) -> tuple[list[str], dict[str, Any]]:
    """The arguments of an experiment *function* in the order its printed signature takes them, those without a value first, and the value each declares."""
    values = argument_values(slot_of(function, "arguments"))
    return sorted(values, key=lambda k: values[k] is not None), values


def call_axes(functions: Mapping[str, Any]) -> dict[str, Callable]:
    """The axes a call to each of *functions*, the experiment's by name, leaves where it stays a call (:func:`followed_calls`), given the axes of what it passes (:data:`tvbo.specify.elaboration.axis_calls.Calls`): those its ``output_dims`` declares (:func:`tvbo.specify.elaboration.shapes.declared_output_dims`) on its arguments bound as its printed signature binds them (:func:`_signature`), an argument it leaves out unknown, and unknown where it declares none or is passed more arguments than it takes. A function its ``callable`` imports may list no arguments, so any number is passed to it and its ``output_dims`` can only name axes to ``add``."""

    def axes(function):
        declared, formals = slot_of(function, "output_dims"), _signature(function)[0]
        unlisted = bool(slot_of(function, "callable")) and not formals

        def called(passed):
            if declared is None or (len(passed) > len(formals) and not unlisted):
                return None
            return declared_output_dims(declared, {**dict.fromkeys(formals), **dict(zip(formals, passed, strict=False))})

        return called

    return {name: axes(function) for name, function in functions.items()}


def followed_calls(expr, functions: Mapping[str, Any], seen: frozenset = frozenset()):
    """*expr* with each call to one of *functions* whose body prints from its equation (:func:`renders_equation`) replaced by that body on the call's arguments, so the call computes, and its axes are followed, by name on what it is passed.

    The call's arguments bind as the printed signature binds them (:func:`_signature`), each it does not pass taking the value it declares. A call to any other function stays a call, with the axes its function declares (:func:`call_axes`), and so does one that passes more arguments than its function declares, one that leaves out an argument whose declared value is not a number, and one met again inside its own body.
    """
    from sympy import Symbol
    from sympy.core.function import AppliedUndef

    def inlined(call):
        name = call.func.__name__
        formals, values = _signature(functions[name])
        unpassed = formals[len(call.args) :]
        if len(call.args) > len(formals) or not all(_bound_axes(values[k], {}, {}) == () for k in unpassed):
            return call
        rhs = slot_of(slot_of(functions[name], "equation"), "rhs")
        body = parse_eq(str(rhs), parameters=formals, functions=list(functions))
        given = zip(formals, [*call.args, *(sympify(values[k]) for k in unpassed)], strict=True)
        return followed_calls(body.xreplace({Symbol(k): v for k, v in given}), functions, seen | {name})

    def followed(node) -> bool:
        name = getattr(node.func, "__name__", None) if isinstance(node, AppliedUndef) else None
        return name in functions and name not in seen and renders_equation(functions[name])

    return expr.replace(followed, inlined)


def laid_equation(
    rhs,
    src_dims: tuple | None,
    sources: Iterable[str] = (),
    bound: Mapping | None = None,
    texts: Mapping | None = None,
    functions: Mapping[str, Any] | None = None,
) -> tuple[Any, dict, bool, dict[str, str]]:
    """An ``equation`` as tvbo follows and renders it: ``(expression, axes, laid, texts)``, the parsed expression with each call to an experiment function it makes followed into that function's body (:func:`followed_calls`) and the operands of each elementwise combination laid on one set of axes by name (:func:`tvbo.specify.elaboration.axis_pairing.broadcast_by_name`), the axes each symbol it reads carries, whether laying changed it, and the text each of *texts* binds where it stands in an axis or a name position.

    *functions* are the experiment's functions by name, which the equation calls as functions; a call to one whose body is an equation computes that body on what it is passed, laid by name like the rest of the expression, and a call that stays a call has the axes its function declares (:func:`call_axes`), unknown where it declares none.

    The input carries *src_dims* under a generic source name (:data:`SOURCE_ARG_NAMES`) and under each of its *sources*' own names, and *bound* gives other names their own axes, ``None`` where unknown. Each of *texts*, an argument whose value is text, stands as that text where it is in an axis or a name position (:func:`tvbo.specify.elaboration.axis_calls.text_arguments`) and reads as unknown anywhere else. Every other free symbol is a scalar constant, and a name standing in an axis position is an axis, not a variable. An expression that combines an operand whose axes cannot be followed with one whose axes are known is left as written, numpy pairing the two by position, since no name says how they meet; one that combines an operand carrying an axis name more than once with others it would be laid beside raises.

    The axes come keyed by symbol in the order the equation's text first names each, the symbols it does not name after them, so a combination's operands are laid on their axes in the order the equation first names an operand that carries each, whatever the order of *sources* or of *bound*: ``freqs - level`` over a ``(frequency,)`` and a ``(node,)`` operand lies on ``(frequency, node)`` whichever of the two is sourced first.
    """
    carriers = {str(s): src_dims for s in [*SOURCE_ARG_NAMES, *sources]}
    carriers.update({str(k): v for k, v in (bound or {}).items()})
    texts = {str(k): v for k, v in (texts or {}).items() if str(k) not in carriers}
    functions = functions or {}
    calls = call_axes(functions)
    expr = followed_calls(parse_eq(str(rhs), parameters=[*carriers, *texts], functions=list(functions)), functions)
    named, elsewhere = text_arguments(expr, texts)
    expr = expr.xreplace({s: named[str(s)] for s in expr.free_symbols if str(s) in named})
    env = {**{k: None if v is None else tuple(v) for k, v in carriers.items()}, **dict.fromkeys(elsewhere)}
    axes = axis_symbols(expr, env, calls)
    env.update({str(s): () for s in expr.free_symbols if str(s) not in axes and str(s) not in env})
    named_at = {name: i for i, name in enumerate(dict.fromkeys(_IDENTIFIER.findall(str(rhs))))}
    env = dict(sorted(env.items(), key=lambda item: named_at.get(item[0], len(named_at))))
    written = {k: str(v) for k, v in named.items()}
    try:
        laid = broadcast_by_name(expr, env, calls)
    except PositionalPairing:
        return expr, env, False, written
    return laid, env, laid is not expr, written


def equation_dims(
    rhs,
    src_dims: tuple | None,
    sources: Iterable[str] = (),
    bound: Mapping | None = None,
    texts: Mapping | None = None,
    functions: Mapping[str, Any] | None = None,
) -> tuple | None:
    """The axes an ``equation`` leaves, followed by name (:func:`tvbo.specify.elaboration.axis_rules.expression_dims`) through the expression :func:`laid_equation` lays on the same arguments, a call that stays a call on the axes its function declares (:func:`call_axes`); ``None`` where it reads an operand whose axes are unknown, or leaves them unknowable."""
    return expression_dims(*laid_equation(rhs, src_dims, sources, bound, texts, functions)[:2], call_axes(functions or {}))


_TEXT = object()
"""What :func:`_bound_axes` returns for text that names nothing followed, which reads as a literal in an axis or a name position."""


def _bound_axes(value: Any, env: Mapping[str, Any], obs_by_name: Mapping[str, Any]) -> Any:
    """The axes of what a pipeline argument's *value* binds, ``None`` where unknown and :data:`_TEXT` for text that names nothing followed.

    A number, or text spelling one, is a scalar, and any other value that is not text (a list, a mapping) is unknown. A name, with ``observations.<name>`` read as ``<name>``, is looked up in *env*, which holds every recorded model variable on its own column of the window, the step's input as ``data``, every earlier step's output by each name it goes by, every followed observation and each observation's named outputs as ``<observation>.<output>``. Any other reference is read as :func:`parse_reference` reads it: ``integration.<x>`` is the model trajectory, text that refers to nothing is text, and a reference to anything else (an observation, a pipeline local, the network, a ``data_source`` array) is unknown.
    """
    if not isinstance(value, str):
        return () if isinstance(value, (bool, int, float)) else None
    if spells_literal(value):
        return ()
    value = canonical_observation_ref(value, obs_by_name)
    if value in env:
        return env[value]
    kind = parse_reference(value, obs_by_name)[0]
    if kind == "integration":
        return TRAJECTORY_DIMS
    return _TEXT if kind == "literal" else None


def step_axes(
    step: Any,
    holder: Any,
    inputs: list,
    env: Mapping[str, Any],
    obs_by_name: Mapping[str, Any],
    read_as_input: Iterable[str],
    carriers: Mapping[str, Any],
    functions: Mapping[str, Any],
) -> tuple[tuple | None, LaidEquation | None]:
    """The axes pipeline *step* leaves, computed by *holder* (:func:`step_holder`), with *inputs* the axes of what it is handed: its one input, or each source in order at the first step of an observation over several; and its equation where :func:`laid_equation` lays its operands by name and the code prints it from that equation (:func:`renders_equation`), else ``None``.

    A step whose reduction kind :func:`step_kind` finds has that kind's axes. Otherwise each argument carries the axes of what its value binds (:func:`_bound_axes`) in *env*, the step's own value over its function's default and a ``used:`` array unknown, and each argument with no value takes the next of *inputs*. An equation is followed by name (:func:`laid_equation`) on the input *env* holds as ``data``, also read under each of *read_as_input*, with *carriers* giving other names their own axes and each parameter its equation declares, unless an argument goes by its name, a scalar under that name, as the rendered code reads it, not the SymPy constant of the name (``I``, ``E``), each call it makes to one of *functions*, the experiment's by name, followed through that function's body; a callable, and an equation that cannot be followed, has the axes its ``output_dims`` declares (:func:`tvbo.specify.elaboration.shapes.declared_output_dims`), an argument with no value left over being unknown there. A kernel (``time_range``), a step that states its axes in neither way and one with no definition are unknown.
    """
    kind = step_kind(step)
    if kind:
        return reduction_dims({"kind": kind}) or None, None
    if holder is None or slot_of(holder, "time_range") is not None:
        return None, None
    values = {} if holder is step else argument_values(slot_of(holder, "arguments"))
    used = set()
    for k, a in keyed_items(slot_of(step, "arguments"), "arguments"):
        if slot_of(a, "used") is not None:
            used.add(str(k))
        elif slot_of(a, "value") is not None or str(k) not in values:
            values[str(k)] = slot_of(a, "value")
    bound, texts, leftover = dict.fromkeys(used), {}, []
    pending = list(inputs)
    for k, v in values.items():
        if k in used:
            continue
        if v is None:
            if pending:
                bound[k] = pending.pop(0)
            else:
                leftover.append(k)
        elif (axes := _bound_axes(v, env, obs_by_name)) is _TEXT:
            texts[k] = v
        else:
            bound[k] = axes
    equation, printed = slot_of(holder, "equation"), None
    if equation is not None:
        parameters = (str(k) for k, _ in keyed_items(slot_of(equation, "parameters"), "parameters"))
        constants = {k: () for k in parameters if k not in texts}
        rhs = slot_of(equation, "rhs")
        expr, axes, laid, named = laid_equation(
            rhs, env["data"], read_as_input, {**carriers, **constants, **bound}, texts, functions
        )
        function = None if holder is step else step_reducer_name(step)
        printed = LaidEquation(axes, named, function) if laid and renders_equation(holder) else None
        if (followed := expression_dims(expr, axes, call_axes(functions))) is not None:
            return followed, printed
    declared = slot_of(holder, "output_dims")
    return None if declared is None else declared_output_dims(declared, {**dict.fromkeys(leftover), **bound}, texts), printed


def pipeline_axes(
    obs: Any,
    first_inputs: list,
    env: Mapping[str, Any],
    obs_by_name: Mapping[str, Any],
    functions: Mapping[str, Any],
    read_as_input: Iterable[str],
    carriers: Mapping[str, Any],
) -> tuple[tuple | None, dict[str, Any], list, list]:
    """The axes *obs*'s pipeline leaves, each step's output by every name it goes by, the axes each step reads as its input (:func:`_input_axes`), and each step's equation where its operands are laid by name (:class:`LaidEquation`), ``None`` for any other step.

    Steps are followed in order (:func:`step_axes`), each reading the output :func:`step_input` resolves, as the generated code does, else the pipeline's own input: *first_inputs* at the first step, their common axes at a later one. A step declares its ``input`` and ``output`` as the code generator reads them: those of the experiment function its ``function:`` names, the step's own ``output`` overriding, else its own. A step with several outputs leaves each unknown. *env* maps every recorded model variable, every observation followed so far and each of their named outputs to its axes; *read_as_input* and *carriers* are as :func:`step_axes` reads them.
    """
    outputs: dict[str, Any] = {}
    reads: list = []
    laid: list = []
    names: list[str] = []
    written: list[list[str]] = []
    axes = x = _input_axes(first_inputs)
    for i, step in enumerate(as_list(slot_of(obs, "pipeline"))):
        name = pipeline_step_name(step, i)
        definition = (functions.get(name) if slot_of(step, "function") else None) or step
        read = step_input(canonical_observation_ref(slot_of(definition, "input"), obs_by_name), names, written)
        inputs = [outputs.get(read)] if read is not None else first_inputs if i == 0 else [x]
        reads.append(_input_axes(inputs))
        try:
            axes, equation = step_axes(
                step,
                step_holder(step, functions),
                inputs,
                ChainMap({"data": reads[-1]}, outputs, env),
                obs_by_name,
                read_as_input,
                carriers,
                functions,
            )
        except ValueError as error:
            raise ValueError(f"Observation {slot_of(obs, 'name', '?')!r} step {step_reducer_name(step)!r}: {error}") from None
        laid.append(equation)
        names.append(name)
        written.append(step_output_names(slot_of(step, "output") or slot_of(definition, "output"), name))
        axes = None if len(written[-1]) > 1 else axes
        outputs.update(dict.fromkeys({name, *written[-1]}, axes))
    return axes, outputs, reads, laid


def followed_axes(
    name: str,
    obs: Any,
    obs_by_name: Mapping[str, Any],
    env: dict[str, Any],
    functions: Mapping[str, Any],
    reads: dict[str, list],
    laid: dict[str, list],
) -> tuple | None:
    """The axes observation *name* leaves, followed through its pipeline (:func:`pipeline_axes`) or its own equation (:func:`equation_dims`) from what it sources, its named outputs added to *env* as ``<name>.<output>``, the axes each of its steps reads to *reads* and each step's equation its operands are laid by name in to *laid*; ``None`` where unknown.

    One over model variables (:func:`_reads_model`) is handed :data:`TRAJECTORY_DIMS`, which its sources' names also read; a derived one is handed its source observations' axes as *env* holds them, each source's name reading its own, its one source's or several equal ones' standing for the input. One that sources nothing is followed from what its steps or its equation compute alone. A bare monitor is the trajectory window and a derived observation without a pipeline its sources' common axes. An observation that sources anything but model variables or observations is unknown, and so is the value of one that something beyond its pipeline transforms (:func:`_transformed_after_pipeline`), whose steps are still followed.
    """
    sources = source_names(obs)
    if _reads_model(obs, obs_by_name):
        inputs, read_as_input, carriers = [TRAJECTORY_DIMS], sources, {}
    elif all(s.split(".", 1)[0] in obs_by_name for s in sources):
        inputs = [env.get(s) for s in sources]
        read_as_input, carriers = (), dict(zip(sources, inputs, strict=True))
    else:
        return None
    rhs = slot_of(slot_of(obs, "equation"), "rhs")
    if as_list(slot_of(obs, "pipeline")):
        axes, outputs, reads[name], laid[name] = pipeline_axes(
            obs, inputs, env, obs_by_name, functions, read_as_input, carriers
        )
        env.update({f"{name}.{k}": v for k, v in outputs.items()})
    elif rhs:
        try:
            axes = equation_dims(rhs, _input_axes(inputs), read_as_input, carriers, functions=functions)
        except ValueError as error:
            raise ValueError(f"Observation {name!r}: {error}") from None
    else:
        axes = _input_axes(inputs) if sources and slot_of(obs, "analysis") is None else None
    return None if _transformed_after_pipeline(obs) else axes


def observations_read(obs: Any, obs_by_name: Mapping[str, Any], functions: Mapping[str, Any]) -> set[str]:
    """The observations *obs* reads: those it sources and those an argument of one of its steps names, by itself or by one of its outputs."""
    refs = (canonical_observation_ref(name, obs_by_name) for name in names_read(obs, functions))
    return {r.split(".", 1)[0] for r in refs} & set(obs_by_name)


def observation_closure(experiment: Any, roots: Iterable[str], stop_at: Container[str] = ()) -> set:
    """*roots* and every observation of *experiment* they reach through what each reads (:func:`observations_read`), so an observable traces only what it reads. What an observation named in *stop_at* reads is not followed."""
    observations = observations_by_name(experiment)
    functions = functions_by_name(experiment)
    needed: set = set()
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in needed:
            continue
        needed.add(name)
        if name in observations and name not in stop_at:
            stack.extend(observations_read(observations[name], observations, functions) - needed)
    return needed


def network_dims(obs: Any) -> tuple:
    """The axes of an observation bound from the network without a pipeline (:func:`is_network_observation`), a BEP017 relational matrix or an edge layer: the network's edge axes, :data:`tvbo.specify.elaboration.shapes.EDGE_DIMS`."""
    sources = source_names(obs)
    network = is_network_observation(obs) and not as_list(slot_of(obs, "pipeline"))
    return EDGE_DIMS if network and all(s.startswith("network.") for s in sources) else ()


_COLLAPSING_AGGREGATIONS = frozenset({"mean", "variance", "std", "first_passage", "last", "first"})


def aggregation_dims(obs: Any, obs_by_name: dict[str, Any]) -> tuple:
    """The axes a post-scan aggregation over a model variable leaves: a length-one variable axis, one column per node.

    The materialised path reads the trajectory as ``data[:, voi:voi + 1, :]``, the source's own column kept as an axis, and collapses time, so the value is ``(variable, node)``, as its ``reduce: streaming`` twin's is (:func:`reduction_dims`). A pipeline, an observer, an external ``class_reference`` monitor (which returns its own series and ignores ``aggregation``), a streamed observation and a source that is itself an observation or a network constant each have a shape of their own and are not named here.
    """
    if (
        declared_aggregation(obs) not in _COLLAPSING_AGGREGATIONS
        or is_streaming(obs)
        or as_list(slot_of(obs, "pipeline"))
        or slot_of(obs, "dynamics") is not None
        or slot_of(obs, "class_reference") is not None
    ):
        return ()
    if not _reads_model(obs, obs_by_name):
        return ()
    return ("variable", "node")


def monitor_dims(obs: Any) -> tuple:
    """The axes a TVB monitor (``class_reference``) records on every backend, those of the trajectory it samples: a monitor that averages the nodes or projects them onto sensors keeps the axis at its own width."""
    monitor = slot_of(obs, "class_reference")
    records = str(slot_of(monitor, "module")) == TVB_MONITORS and not is_streaming(obs)
    return TRAJECTORY_DIMS if records else ()


def observable_dims(exploration: Mapping[str, Any], experiment: Any, dims: Mapping[str, tuple]) -> tuple | None:
    """The axes of the ``observable:`` of *exploration*, as the template parses it: those *dims* gives the observation it names, None where it gives none, else those the scoring function it calls leaves on the observations passed to it, followed through its equation, or those its ``output_dims`` declares where the equation cannot be followed.

    Raises:
        ValueError: Nothing states the axes of the scoring function's output.
    """
    from sympy import Function, Symbol

    if not exploration.get("observable_func"):
        return dims.get(exploration.get("observable"))
    name, functions = str(exploration["observable_func"]), functions_by_name(experiment)
    env = {
        a["name"]: () if "literal" in a else dims.get(a["obs"]) if a["key"] == "data" else None
        for a in exploration["observable_args"]
    }
    call = Function(name)(*map(Symbol, env))
    calls = call_axes(functions)
    axes = expression_dims(followed_calls(call, functions), env, calls)
    axes = expression_dims(call, env, calls) if axes is None else axes
    if axes is None:
        raise ValueError(
            f"exploration {exploration['name']!r} scores its cells by {name!r}, and neither its equation nor `output_dims` states the axes of what it returns. Declare them on the function, `output_dims: {{}}` for one number."
        )
    return axes

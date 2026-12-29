"""An equation of an observation as the code of one step."""

import ast
import re
from collections.abc import Iterable, Mapping
from typing import Any

from tvbo.specify.elaboration.axis_calls import text_arguments
from tvbo.specify.elaboration.axis_pairing import broadcast_by_name
from tvbo.specify.elaboration.axis_rules import axis_symbols
from tvbo.specify.elaboration.observation_axes import call_axes, followed_calls
from tvbo.specify.elaboration.pipeline import SOURCE_ARG_NAMES, argument_values, literal_arguments
from tvbo.specify.elaboration.values import iter_parameter_values, to_numeric
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.equations.text import mathematical_values
from tvbo.specify.records import slot_of


def resolve_tail_samples(obs: Any, step_size: float, *, per_step: bool = False) -> int | None:
    """Trailing-window length of ``obs`` in samples, from ``tail_samples`` or ``tail_duration``.

    ``tail_duration`` states the window as a length of simulated time and is divided here by the spacing of the samples it is cut from, so the window covers the same duration at any step. That spacing is the observation's own sample period (its ``period``/``downsample_period``, else the integration ``step_size``) for a recorded trajectory, and ``step_size`` with *per_step*, for a reducer that folds every integration step whatever period the observation records at. ``tail_samples`` states the count directly and is returned unchanged; with *per_step* and a recording period other than the step it counts samples the reducer never sees, so it is refused.

    Raises:
        ValueError: if both slots are set (the two would disagree the moment the step changes), if ``tail_duration`` is shorter than one sample, or if *per_step* meets a ``tail_samples`` of a recording period other than the step.
    """
    count = slot_of(obs, "tail_samples", None)
    duration = slot_of(obs, "tail_duration", None)
    recorded = slot_of(obs, "period", None) or slot_of(obs, "downsample_period", None)
    if duration is None:
        if per_step and count is not None and recorded and float(recorded) != float(step_size):
            raise ValueError(
                f"Observation '{slot_of(obs, 'name', '?')}' sets tail_samples {count} of its {recorded} period, but its trailing window is folded every {step_size} step; state the window as a tail_duration."
            )
        return count
    if count is not None:
        raise ValueError(
            f"Observation '{slot_of(obs, 'name', '?')}' sets both tail_samples ({count}) and tail_duration ({duration}); declare one."
        )
    period = step_size if per_step else (recorded or step_size)
    samples = int(round(float(duration) / float(period)))
    if samples < 1:
        raise ValueError(
            f"Observation '{slot_of(obs, 'name', '?')}' has tail_duration {duration} shorter than its {period} sample period, so the window holds no samples."
        )
    return samples


def derived_equation_sample_period(dobs: Any, all_observations: Any, step_size: float) -> float | None:
    """Sample period to bind as ``dt`` inside a derived observation's ``equation``.

    A sample-indexed aggregation (``first_passage``) returns an index, so any equation turning it into a time has to multiply by the spacing of those samples. Binding that spacing here is what keeps the step size out of the recipe: ``Min(t_A, t_B) * dt`` stays correct when the experiment's ``step_size`` changes, where a literal silently rescales the result.

    The spacing is the integration ``step_size`` when no source declares a recording ``period``, or that period when every source declares the same one. Sources that disagree return None, leaving ``dt`` unbound so the render fails on the unknown symbol rather than picking one source's clock for all of them.

    Substituted as a render-time constant, which is what the emitted module does with the step everywhere else (the solver call carries a literal ``dt=``, not a runtime argument), so the equation cannot drift from the step the rest of the module integrates at.
    """
    periods = set()
    for so in getattr(dobs, "source", None) or []:
        name = str(getattr(so, "name", so))
        src = (all_observations or {}).get(name)
        if src is None:
            continue
        period = slot_of(src, "period", None) or slot_of(src, "downsample_period", None)
        try:
            periods.add(float(period) if period is not None else float(step_size))
        except (TypeError, ValueError):
            return None
    if len(periods) > 1:
        return None
    return periods.pop() if periods else float(step_size)


def derived_equation_arguments(obs_name: str, expr: Any, values: Mapping, params: dict, sources: list, canonical: Any) -> dict:
    """The names a derived observation's ``equation`` stage, parsed as *expr* (:func:`stage_expression`), reads beyond its sources' own names, each mapped to the source observation that holds it; *values* are the stage's arguments by name (:func:`argument_values`).

    A curated function named by ``iri`` merges its equation and its argument declarations into the stage, so the equation speaks of its own parameters (``x``, ``psd``, ``beta``, ``skip``) and the stage gives them as argument values. A literal argument value is added to *params* as a constant, an equation parameter of the same name taking precedence, and so is a text value whose argument stands only in an axis or a name position of the equation, as that literal (:func:`tvbo.specify.elaboration.axis_calls.text_arguments`: ``scaling: spectrum`` in ``welch(x, w, fs, o, n, 1, scaling)``); any other text names a source observation, through *canonical*, and maps to that source, whatever the text says; and the conventional input names of :data:`SOURCE_ARG_NAMES` the equation uses map to the sole source. An argument naming anything else, and an input name over several sources, is refused by name, since either would otherwise reach the generated monitor undefined.
    """
    where = f"Observation {obs_name!r}"
    names = {}
    texts, _ = text_arguments(expr, values)
    literals = {**literal_arguments(values), **texts}
    for arg_name, value in literals.items():
        params.setdefault(arg_name, value)
    for arg_name, value in values.items():
        if value is None or arg_name in literals:
            continue
        ref = canonical(value)
        if ref not in sources:
            raise ValueError(
                f"{where}: argument {str(arg_name)!r} names {str(value)!r}, which is neither a number nor one of the observation's sources {list(sources)}. List the observation it reads under `source:`."
            )
        if str(arg_name) != ref:
            names[str(arg_name)] = ref
    used = {str(s) for s in expr.free_symbols}
    for alias in SOURCE_ARG_NAMES:
        if alias not in used or alias in params or alias in names or alias in sources:
            continue
        if len(sources) != 1:
            raise ValueError(
                f"{where}: the equation reads its input as {alias!r}, but the observation has {len(sources)} sources {list(sources)}. Name the source it means, or give {alias!r} as an argument naming one."
            )
        names[alias] = sources[0]
    return names


def stage_expression(rhs: Any, names: Iterable[str], user_functions: Iterable[str] = ()) -> Any:
    """*rhs* parsed as its renderer reads it (`tvbo.generate.printing.code.render_expression`): each of *names* a symbol, even one SymPy knows as a function, and a call to one of the experiment's *user_functions* or to a JAX array function a call, not the product of an unbound name such as ``cumsum``."""
    from tvbo.generate.printing.array_names import ARRAY_FUNCTION_MAPPINGS

    functions = [*user_functions, *ARRAY_FUNCTION_MAPPINGS["jax"]]
    return parse_eq(str(rhs), parameters=sorted(map(str, names)), functions=functions, evaluate=False)


def equation_stage_bindings(
    obs_name: str,
    stage: Any,
    sources: list,
    canonical: Any,
    defaults: Mapping | None = None,
    user_functions: Iterable[str] = (),
    node_arrays: Iterable[str] = (),
) -> tuple[Any, Any, dict, dict]:
    """A derived observation's ``equation`` stage as it is rendered: its ``rhs``, that parsed once (:func:`stage_expression`, with the experiment's *user_functions*, every name the stage may bind a symbol), the constants it is rendered with and the names it reads beyond its sources' own, each bound to the source holding it.

    The constants are the equation's own parameters, then each of *defaults* the equation does not set, such as the sampling period ``dt``, then the stage's literal arguments (:func:`derived_equation_arguments`, which also binds the names, *canonical* resolving an argument value to an observation). *node_arrays* are the per-node network arrays the stage reads by name beside its *sources*.
    """
    equation = slot_of(stage, "equation")
    rhs = slot_of(equation, "rhs")
    params = dict(iter_parameter_values(slot_of(equation, "parameters")))
    for name, value in (defaults or {}).items():
        params.setdefault(name, value)
    values = argument_values(slot_of(stage, "arguments"))
    expr = stage_expression(rhs, {*values, *params, *sources, *node_arrays, *SOURCE_ARG_NAMES}, user_functions)
    return rhs, expr, params, derived_equation_arguments(obs_name, expr, values, params, sources, canonical)


def per_node_equation_stage(obs_name: str, stage: Any, node_arrays: Any, call: str | None = None) -> bool:
    """Whether a derived observation's stage is evaluated once per node, as its ``apply_on_dimension: node`` declares.

    A curated function such as ``SoftPeakFrequency`` takes one spectrum, and a monitor's spectrum carries its variable and node axes behind the frequency axis, so an ``equation`` stage maps over both and leaves them last. A stage that calls *call*, a callable or a declared Function, is called once on the whole array and cannot map, so ``apply_on_dimension`` on it is refused by name, as are any other axis and a per-node network array beside the mapping, rather than evaluated over the whole array.
    """
    axis = getattr(stage, "apply_on_dimension", None)
    if axis is None:
        return False
    axis = str(axis).split(".")[-1]
    if call is not None:
        raise ValueError(
            f"Observation {obs_name!r}: the stage calling {call!r} declares `apply_on_dimension: {axis}`, and only an equation stage of a derived observation maps per node; a callable or function stage is called once on the whole array. Drop `apply_on_dimension` from the stage and map inside the function it calls, or write the stage as an equation."
        )
    if axis != "node":
        raise ValueError(f"Observation {obs_name!r}: an equation stage maps over `node` only, not {axis!r}.")
    if node_arrays:
        raise ValueError(
            f"Observation {obs_name!r}: an equation stage applied per node cannot also read the per-node network arrays {sorted(node_arrays)}, whose node axis the mapping would not follow."
        )
    return True


def refuse_unbound_equation_names(expr: Any, bound: Any, dims: Any = None) -> None:
    """Refuse an equation that reads a name nothing binds, naming it, rather than emitting a monitor that raises ``NameError`` on its first call.

    *expr* is the equation as its renderer reads it (:func:`stage_expression`), so a call such as ``cumsum(x)`` is a call and not the product of an unbound ``cumsum``. A name in an axis or a name position is no variable (:func:`tvbo.specify.elaboration.axis_rules.axis_symbols`), in a module reduction's only where it names one of the operand's axes, as *dims* tells them: the axes of each name as the renderer sees it, ``()`` for a scalar, a name it lacks having axes not known.
    """
    free = {str(s) for s in expr.free_symbols} - {str(b) for b in bound} - axis_symbols(expr, dims)
    if free:
        raise ValueError(
            f"{sorted(free)} left unresolved in {str(expr)!r}. Give each a `value` among the stage's arguments or as an equation parameter, or name a source observation."
        )


def refuse_argument_expression(where: str, arg_name: str, value: str, bound: Any) -> None:
    """Refuse a pipeline argument value written as an expression over names the pipeline binds, such as ``fcd[upper]``, naming it.

    An argument value is a literal or names one observation or earlier stage output, with an optional ``.<key>`` (``Argument.value``), so an expression would otherwise reach the callable as a string. Only a value that subscripts or calls is taken for an expression: a path (``results/fc.csv``) and a hyphenated label (``bold-fc``) also parse as Python and read bound names, and they are string literals. A value that does not parse, or reads none of the *bound* names, passes as well.
    """
    try:
        nodes = list(ast.walk(ast.parse(value, mode="eval")))
    except SyntaxError:
        return
    read = sorted({node.id for node in nodes if isinstance(node, ast.Name)} & {str(b) for b in bound})
    if read and any(isinstance(node, (ast.Subscript, ast.Call)) for node in nodes):
        raise ValueError(
            f"{where}: argument {arg_name!r} is the expression {value!r} over {read}, but an argument value is a literal or names one observation or earlier stage output. Compute the expression in a stage of its own and give that stage's `output:` name here."
        )


def resolve_step_expression(
    rhs,
    input_var,
    literals=None,
    derived=None,
    scope=None,
    where="a pipeline step",
    bound=None,
    preserve_order=False,
    dims=None,
    laid_axes=None,
    functions=None,
):
    """A pipeline step's declared equation, bound to the locals the monitor emits around it.

    A monitor states what it computes as an equation over its input, and this is what makes that statement generatable instead of decorative. The source binds to whichever local holds the previous step's output; the experiment's own scalars bind to their values; a constant declared with a ``value`` binds to it; and a constant declared as an EXPRESSION -- ``window_size = period / dt`` -- is evaluated here against the experiment's own scalars. That last case is the one that matters: without it the relationship can only be written as a number, correct for one integration grid and silently wrong on every other, or as a ``description`` no code reads, which is how these monitors came to need a Python class to stand in for their own declaration.

    ``bound`` maps further symbols to the locals the monitor emits for them, as a time equation's ``t`` binds to the measured window's time stamps. An *input_var* of None binds no generic input name, for an equation over several sources each named on its own. *dims* are the input's axes, which tell a module reduction's axis name (``mean(x, node)``) from a variable there (:func:`tvbo.specify.elaboration.axis_rules.axis_symbols`). *laid_axes* gives the axes each symbol of an equation whose operands are laid by name carries (:class:`LaidEquation`), and its operands are laid on them (:func:`tvbo.specify.elaboration.axis_pairing.broadcast_by_name`) once its names are bound. *functions* are the experiment's functions by name, which the equation calls as functions: a call to one whose body is an equation computes that body on what it is passed (:func:`followed_calls`), as :func:`laid_equation` follows it, so an axis named around the call is one of the axes the call leaves, and a call that stays a call has the axes its function declares (:func:`call_axes`).

    Returns a backend-independent sympy expression. How ``window_mean`` is spelled is the printer's decision, not this one, which is what lets the same declaration emit for tvboptim, TVB or anything else. With ``preserve_order`` it is instead the equation's own Python-syntax text with every binding in place, for :func:`~tvbo.generate.printing.verbatim.render_verbatim` to print in the authored operation order; the derived constants are still folded to numbers. An equation that is not plain Python arithmetic falls back to the sympy expression, parsed and bound unevaluated, as does one that names an axis (``sum_axis(X, node)``), since only the sympy expression carries an axis name to the printer.
    """
    import sympy as sp

    from tvbo.specify.elaboration.observations import tvb_iround
    from tvbo.specify.equations.expression import parse_eq

    class _IRound(sp.Function):
        """TVB's step-count rounding, foldable at codegen.

        A monitor's stride is ``iround(period / dt)`` in TVB and in tvboptim alike, and a declaration that says `period / dt` instead is a different monitor at every ratio that is not already whole. Declared with the same helper the backends share (:func:`~tvbo.specify.elaboration.observations.tvb_iround`, which is TVB's own body), and folded to an integer here, so the expression a printer sees carries no rounding at all.
        """

        nargs = 1

        @classmethod
        def eval(cls, arg):
            if arg.is_number:
                return sp.Integer(tvb_iround(float(arg)))

    scope = mathematical_values({str(k): v for k, v in (scope or {}).items() if v is not None})
    literals, derived = mathematical_values(dict(literals or {})), dict(derived or {})

    subs = {}
    for pname, pexpr in derived.items():
        expr = parse_eq(str(pexpr), parameters=sorted(scope), functions={"iround": _IRound})
        unknown = {str(s) for s in expr.free_symbols} - set(scope)
        if unknown:
            raise ValueError(
                f"{where}: derived constant {str(pname)!r} references {sorted(unknown)}, which the "
                f"experiment does not define here. Available: {sorted(scope)}."
            )
        subs[sp.Symbol(str(pname))] = expr.subs({sp.Symbol(k): v for k, v in scope.items()})
    for pname, value in literals.items():
        subs[sp.Symbol(str(pname))] = value
    for pname, value in scope.items():
        subs.setdefault(sp.Symbol(pname), value)

    bound = {str(k): str(v) for k, v in (bound or {}).items()}
    generic = () if input_var is None else SOURCE_ARG_NAMES
    resolved = {*bound.values(), *([] if input_var is None else [str(input_var)])}

    def unresolved_error(unresolved):
        return ValueError(
            f"{where}: {sorted(unresolved)} left unresolved in {str(rhs)!r}. Give each a `value`, or an "
            "`equation` deriving it from the experiment (e.g. `window_size: {equation: {rhs: period / dt}}`)."
        )

    known = sorted({*scope, *literals, *derived, *SOURCE_ARG_NAMES, *bound})
    renames = {**dict.fromkeys(generic, str(input_var)), **bound}
    functions = functions or {}
    called = {"iround": _IRound, **{name: sp.Function(name) for name in functions}}
    expr = parse_eq(str(rhs), parameters=known, functions=called, evaluate=not preserve_order)
    with sp.evaluate(not preserve_order):
        expr = followed_calls(expr, functions)
    calls = call_axes(functions)
    scalars = dict.fromkeys(map(str, (*scope, *literals, *derived)), ())
    axes = axis_symbols(
        expr, {**scalars, **dict.fromkeys(generic, tuple(dims))} if dims else scalars, calls
    )  # a named axis is the printer's to resolve, which only the sympy path carries
    if preserve_order and not axes and laid_axes is None:
        from tvbo.generate.printing.verbatim import bind_names

        values = {str(k): (int(v) if v.is_Integer else float(v)) if isinstance(v, sp.Basic) else v for k, v in subs.items()}
        bound_source = bind_names(str(rhs), {**dict.fromkeys(generic, str(input_var)), **values, **bound})
        if bound_source is not None:
            text, free = bound_source
            if free - resolved:
                raise unresolved_error(free - resolved)
            return text

    with sp.evaluate(not preserve_order):
        expr = expr.subs(subs)
        expr = expr.subs({sp.Symbol(n): sp.Symbol(v) for n, v in renames.items()})

    unresolved = {str(s) for s in expr.free_symbols} - resolved - axes
    if unresolved:
        raise unresolved_error(unresolved)
    if laid_axes is not None:
        expr = broadcast_by_name(expr, {renames.get(k, k): v for k, v in laid_axes.items()}, calls)
    return expr


def observation_scalars(dt: Any, period: Any = None, downsample_period: Any = None) -> dict[str, Any]:
    """The scalars an observation's equations and kernels bind by name: the integration step *dt*, the reporting *period* (*dt* when it declares none), and the intermediate *downsample_period* when it declares one."""
    scalars = {"dt": dt, "period": to_numeric(period) if period is not None else dt}
    if downsample_period is not None:
        scalars["downsample_period"] = to_numeric(downsample_period)
    return scalars


def equation_step_code(
    rhs, input_var, constants, derived, scalars, where, functions=None, dims=None, bound=None, laid_axes=None
) -> str:
    """The code an ``equation`` pipeline step emits over *input_var*: the equation in its authored operation order over the observation's *scalars* and *constants* (its declared parameters, the step's own taking precedence), via :func:`resolve_step_expression`.

    The one rendering of such a step, which the materialised monitor and a streaming reducer that folds the same step both emit, so the two compute the same bits. *functions* are the experiment's functions by name, which the equation calls by name, *dims* are the input's axes, for an equation that names one, *bound* maps a symbol to the local that holds it, as an argument naming an earlier step's output does, and *laid_axes* the axes each symbol carries where the step's operands are laid by name (:class:`LaidEquation`).
    """
    from tvbo.generate.printing.code import render_expression
    from tvbo.generate.printing.verbatim import render_verbatim

    functions = functions or {}
    expr = resolve_step_expression(
        rhs,
        input_var,
        constants,
        derived,
        scalars,
        where,
        bound=bound,
        preserve_order=True,
        dims=dims,
        laid_axes=laid_axes,
        functions=functions,
    )
    printed = {name: name for name in functions}
    try:
        return (isinstance(expr, str) and render_verbatim(expr, format="jax", user_functions=printed)) or render_expression(
            expr,
            format="jax",
            user_functions=printed,
            preserve_order=True,
            dims={input_var: dims} if dims else None,
            calls=call_axes(functions),
        )
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from None


def _unvalued_arguments(step: Any) -> list[str]:
    """The arguments of a pipeline *step* that declare no value: no ``value``, no ``used:``, and no binding on the step's own equation, whose parameter of the same name gives it a literal ``value`` or an ``equation`` over the experiment's scalars."""
    args = getattr(step, "arguments", None) or {}
    items = args.items() if hasattr(args, "items") else [(getattr(a, "name", None), a) for a in args]
    on_equation = getattr(getattr(step, "equation", None), "parameters", None) or {}
    unvalued = []
    for name, arg in items:
        if not name or getattr(arg, "value", None) is not None or getattr(arg, "used", None) is not None:
            continue
        named = on_equation.get(name) if hasattr(on_equation, "get") else None
        if named is None or (getattr(named, "equation", None) is None and getattr(named, "value", None) is None):
            unvalued.append(str(name))
    return unvalued


def _handed_series(obs: Any, index: int) -> bool:
    """Whether step *index* of the observation *obs*'s pipeline is handed a series: a later step the output of the step before, the first step the observation's source where it has one."""
    return index > 0 or bool(getattr(obs, "source", None) or getattr(obs, "source_observation", None))


def obs_has_all_args(obs: Any) -> bool:
    """Whether every argument of the observation's pipeline steps has a value, reads data through ``used:``, which the generated code embeds (:func:`collect_used_argument_arrays`), or is the series the step is handed: a data-named argument (:data:`SOURCE_ARG_NAMES`) of the first step when the observation has a source, and of a later step, each of which :func:`refuse_unbound_stage_arguments` holds to its one input."""
    if getattr(obs, "class_reference", None):
        return True
    return all(
        name in SOURCE_ARG_NAMES and _handed_series(obs, index)
        for index, step in enumerate(getattr(obs, "pipeline", None) or [])
        for name in _unvalued_arguments(step)
    )


def refuse_unbound_stage_arguments(name: str, obs: Any) -> None:
    """Refuse an ``equation`` step of the observation *name*'s pipeline that leaves an argument without a value besides its input.

    A step is handed one series, the observation's source for the first step and the output of the step before for a later one, and its input names it: a data-named symbol (:data:`SOURCE_ARG_NAMES`) its equation reads without declaring it as an argument, else its one data-named argument without a value. The equation would bind any other data-named argument without a value to the same series and leave any other unresolved, so each is refused by name. The refusal names a step before the one before it to bind, where one is named, since the step before is the series the input already takes. A first step without a source is handed nothing, a step that calls a function binds an argument without a value to the function's default, and an observation a class realises (``class_reference``) binds its own.
    """
    if getattr(obs, "class_reference", None):
        return
    pipeline = list(getattr(obs, "pipeline", None) or [])
    for index, step in enumerate(pipeline):
        if slot_of(step, "equation") is None or not _handed_series(obs, index):
            continue
        unvalued = _unvalued_arguments(step)
        args = getattr(step, "arguments", None) or {}
        declared = {str(key) for key in args} if hasattr(args, "items") else {str(getattr(a, "name", None)) for a in args}
        read = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", str(slot_of(slot_of(step, "equation"), "rhs") or "")))
        implicit = read & set(SOURCE_ARG_NAMES) - declared
        inputs = [arg for arg in unvalued if arg in SOURCE_ARG_NAMES]
        refused = unvalued if implicit or len(inputs) != 1 else [arg for arg in unvalued if arg != inputs[0]]
        if not refused:
            continue
        handed = (
            "a step after the first is handed one series, the output of the step before"
            if index
            else "the first step is handed one series, the observation's source"
        )
        earlier = [n for before in pipeline[: max(index - 1, 0)] if (n := getattr(before, "name", None))]
        hint = (
            f"; an earlier step's output is bound by naming it, as in `{refused[-1]}: {{value: {earlier[-1]}}}`"
            if earlier
            else ""
        )
        raise ValueError(
            f"Observation {name!r}, step {getattr(step, 'name', None) or index!r}: {refused} declare no value, but {handed}, which its one input takes, and every other argument needs a value of its own{hint}. Give each of them a value."
        )

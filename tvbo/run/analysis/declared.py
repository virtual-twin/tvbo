"""What an analysis declares: the function it calls and what that takes, the steps of its procedure, and the axes it maps over."""

from __future__ import annotations

import importlib
import inspect

from tvbo.generate.printing.expressions import dims_and_values, names_read
from tvbo.run.analysis.digests import interpreter_environment
from tvbo.specify.elaboration.analyses import analysis_name, analysis_refs, arg_items, argument_refs
from tvbo.specify.records import as_list, slot_of
from tvbo.specify.sources.arguments import as_plain
from tvbo.specify.sources.quantities import quantity_readings
from tvbo.specify.sources.selection import with_label_references


def _import_attr(module: str, attr: str, name: str):
    """``module.attr``, with an error that says how a study makes its code importable."""
    if not module or not attr:
        raise ValueError(f"analysis {name!r}: needs both `module` and `name` (got module={module!r}, name={attr!r}).")
    try:
        mod = importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"analysis {name!r}: cannot import module {module!r} ({e}). The study's code "
            "directory is put on the path when the recipe loads — check `code_source:`, "
            "or that the module sits in `code/` beside the recipe."
        ) from e
    obj = getattr(mod, attr, None)
    if obj is None:
        raise AttributeError(f"analysis {name!r}: {module} has no {attr!r}.")
    return obj


def mapped_axes(analysis) -> list[str]:
    """The axes ``apply_on_dimension`` names, as the containers name them: a swept parameter by its whole path."""
    return [str(d) for d in as_list(slot_of(analysis, "apply_on_dimension"))]


def skipped_axes(analysis) -> list[str]:
    """The axes along which the analysis's function skips the padding of cells itself, as its ``skips_padding_along`` names them, less the axes the analysis maps over, whose cells reach each call one at a time, trimmed (:func:`_per_entry`).

    An entry naming an argument the function is handed, the analysis's own or else one of the curated function whose call it makes (:func:`_own_curated_entry`), stands for the axis name its ``value`` writes; any other entry is an axis name, which an argument has to carry (:func:`_kwargs_of`).

    Refused, naming the analysis: an entry naming an argument whose text its ``value`` does not write, one read through ``used:``, swept or left to the callable's default, since the axis would be known only once the argument is read.
    """
    from tvbo.run.axes import extract_axes

    declared = [str(entry) for entry in as_list(slot_of(analysis, "skips_padding_along"))]
    if not declared:
        return []
    curated = arg_items((_own_curated_entry(analysis) or {}).get("arguments"))
    arguments = {**dict(curated), **dict(arg_items(slot_of(analysis, "arguments")))}
    swept = {axis.parameter for axis in extract_axes(analysis)}
    mapped = mapped_axes(analysis)
    axes = []
    for entry in declared:
        if entry in arguments:
            text = slot_of(arguments[entry], "value")
            if not isinstance(text, str) or f"arguments.{entry}" in swept:
                raise ValueError(
                    f"analysis {analysis_name(analysis)!r}: `skips_padding_along` names the argument {entry!r}, whose `value` writes no axis name{' every cell shares, since it is swept' if isinstance(text, str) else ''}, so the axis its function skips the padding along is known only once it is read. Write the axis name as its `value`."
                )
            entry = text
        if entry not in mapped:
            axes.append(entry)
    return axes


def first_coordinate(kwargs, names, d):
    """The coordinate values of axis *d* on the first argument that labels it, or ``None``."""
    return next(
        (kwargs[k].coords[d].values for k in names if d in dims_and_values(kwargs[k])[0] and d in kwargs[k].coords), None
    )


def procedure_steps(analysis):
    """``(kind, key, step)`` for each step and then each output of the analysis's ``procedure``, in order."""
    procedure = slot_of(analysis, "procedure")
    for kind in ("steps", "output"):
        for key, step in arg_items(slot_of(procedure, kind), kind):
            yield kind, key, step


def named_like_a_call(analysis, names: list) -> list[tuple[str, str]]:
    """``(what, key)`` for each of *names*, the analysis's arguments and swept axes, and each step and output of its ``procedure``, named like a function an expression of the procedure applies (:func:`tvbo.specify.equations.expression.called_names`), a step's, an output's or one of their coordinates'."""
    from tvbo.specify.equations.expression import called_names

    rhs = [
        slot_of(slot_of(holder, "equation"), "rhs")
        for _, _, step in procedure_steps(analysis)
        for holder in (step, *(c for _, c in arg_items(slot_of(step, "coords"), "coords")))
    ]
    called = set().union(*(called_names(str(r)) for r in rhs if r is not None))
    named = [("argument", key) for key in names] + [(f"procedure {k}", key) for k, key, _ in procedure_steps(analysis)]
    return [(what, key) for what, key in named if key in called]


def step_reads(step, env: list) -> set:
    """The names among *env* a procedure step takes as operands: those its equation's expression names, or those its call's arguments read (``of``), a string ``value`` equal to one counted too, so that :func:`_step_call` refuses it by name rather than the argument going unread. What its coordinates read (:func:`coordinate_reads`) only labels its result."""
    if slot_of(step, "callable") is not None:
        named = (
            slot_of(a, "of") if slot_of(a, "of") is not None else as_plain(slot_of(a, "value"))
            for _, a in arg_items(slot_of(step, "arguments"))
        )
        return {str(n) for n in named if isinstance(n, str)} & set(env)
    return set(names_read(slot_of(slot_of(step, "equation"), "rhs"), tuple(env)))


def coordinate_reads(holder, names: list) -> set:
    """The entries of *names* the expressions of *holder*'s ``coords`` read."""
    return {
        n
        for _, c in arg_items(slot_of(holder, "coords"), "coords")
        for n in names_read(slot_of(slot_of(c, "equation"), "rhs"), tuple(names))
    }


def call_output(where: str, step, value):
    """What a ``call`` output returned (:func:`tvbo.run.runtimes.driver.output`), one array, under the ``dims`` the step declares, whose number must match the array's, a scalar declaring none. Refused, naming the output: a mapping, which an analysis with one ``callable`` stores one array per entry, and an array whose dims contradict those declared, an array of one dim or more declaring none included, dims being never inferred from a shape."""
    import numpy as np
    import xarray as xr

    dims = [str(d) for d in as_list(slot_of(step, "dims"))]
    if isinstance(value, dict):
        raise ValueError(
            f"{where}: returns a mapping; a `call` output is one array, and an analysis with one `callable` stores a mapping one array per entry."
        )
    if np.ndim(value) != len(dims):
        raise ValueError(
            f"{where}: returns an array of {np.ndim(value)} dims where it declares the dims {dims}; a `call` output states the dims of what it returns, never inferred from its shape."
        )
    return xr.DataArray(value, dims=dims)


def read_entries(analysis, names: list):
    """The entries of *names* the analysis reads: those its invocation reads (:func:`invocation_reads`) and those its own ``coords`` read (:func:`coordinate_reads`), or ``None`` where its invocation's reads cannot be told."""
    reads = invocation_reads(analysis, names)
    return None if reads is None else reads | coordinate_reads(analysis, names)


def output_sources(analysis, output, targets=None) -> tuple[list, list]:
    """What one *output* of *analysis* is computed by, as the declarations and the references they read: of a ``procedure`` the steps and arguments the output leads back to, and of every other form the whole analysis (:func:`analysis_refs`)."""
    arguments = dict(arg_items(slot_of(analysis, "arguments")))
    steps = [(kind, key, step) for kind, key, step in procedure_steps(analysis)]
    if not any(kind == "output" and key == output for kind, key, _ in steps):
        return [analysis], analysis_refs(analysis, targets)
    names, needed, parts = [*arguments, *(key for _, key, _ in steps)], set(), []
    for kind, key, step in reversed(steps):
        if key == output if kind == "output" else key in needed:
            needed |= step_reads(step, names) | coordinate_reads(step, names)
            parts.append(step)
    read = {name: argument for name, argument in arguments.items() if name in needed}
    refs = [ref for argument in read.values() for ref in argument_refs(argument)]
    return [*parts, read], with_label_references(quantity_readings(refs, targets))


def _invoked(form):
    """What an invocation form calls: a ``function`` by its name, a ``callable`` or ``class_call`` by its module and name."""
    return form if isinstance(form, str) else (slot_of(form, "module"), slot_of(form, "name"))


def _own_curated_entry(analysis) -> dict | None:
    """The curated function the analysis's ``iri`` names, where the analysis makes that function's own call, ``None`` where it does not: its ``iri`` names no curated function, or the analysis states a ``callable``, ``class_call`` or ``function`` of its own, which takes its own arguments."""
    from tvbo.explore.database import curated_key
    from tvbo.specify.datamodel.dialect import INVOCATION_FORMS, curated_entry

    iri = slot_of(analysis, "iri")
    key = curated_key(str(iri), "Function") if iri is not None else None
    entry = curated_entry("Function", key) if key is not None else None
    own = entry is not None and all(_invoked(slot_of(analysis, f)) == _invoked(entry.get(f)) for f in INVOCATION_FORMS)
    return entry if own else None


def _curated_arguments(analysis) -> set[str] | None:
    """The arguments the curated function whose own call the analysis makes declares (:func:`_own_curated_entry`), ``None`` where it makes none or the function declares none."""
    arguments = (_own_curated_entry(analysis) or {}).get("arguments")
    return {name for name, _ in arg_items(arguments)} if arguments else None


def invocation_reads(analysis, names: list):
    """The entries of *names* the analysis's ``equation``, any step or output of its ``procedure`` (its ``coords`` included), a placeholder of its ``callable.command``, the curated function its ``iri`` names (:func:`_curated_arguments`) or a ``callable`` or ``class_call`` of its own (:func:`_callable_parameters`) read, every entry where that callable takes any keyword (``**kwargs``), or ``None`` for an invocation whose reads cannot be told (a callable whose signature cannot be read or that runs in an interpreter ``environment``, a procedure with an equation step that has no expression, a call step reading a name not in scope, or an argument, step or output named like a function its expressions call, which :func:`_procedure_plan` refuses by name)."""
    command = slot_of(slot_of(analysis, "callable"), "command")
    if command is not None:
        from tvbo.run.runtimes.command import placeholders

        return placeholders(command) & set(names)
    if slot_of(analysis, "procedure") is not None:
        if named_like_a_call(analysis, names):
            return None
        env, read = list(names), set()
        for _, key, step in procedure_steps(analysis):
            calls = str(slot_of(step, "type") or "equation") == "call"
            if not calls and slot_of(slot_of(step, "equation"), "rhs") is None:
                return None
            if calls and any(
                str(slot_of(a, "of")) not in env
                for _, a in arg_items(slot_of(step, "arguments"))
                if slot_of(a, "of") is not None
            ):
                return None
            read |= step_reads(step, env) | coordinate_reads(step, env)
            env.append(key)
        return read & set(names)
    rhs = slot_of(slot_of(analysis, "equation"), "rhs")
    if rhs is not None:
        return set(names_read(rhs, tuple(names)))
    declared = _curated_arguments(analysis)
    if declared is not None:
        return declared & set(names)
    parameters = _callable_parameters(analysis)
    if parameters is None:
        return None
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return set(names)
    return {p.name for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)} & set(names)


def invoked_callable(analysis) -> tuple | None:
    """``(invoked, is_class)``: the ``callable`` or ``class_call`` *analysis* declares, as imported, and whether it is the class; ``None`` where it declares neither."""
    call = slot_of(analysis, "callable")
    form = call if call is not None else slot_of(analysis, "class_call")
    if form is None:
        return None
    return _import_attr(
        str(slot_of(form, "module", "")), str(slot_of(form, "name", "")), analysis_name(analysis)
    ), call is None


def _callable_parameters(analysis) -> list | None:
    """The parameters of the ``callable`` *analysis* declares, or of the ``__call__`` of its ``class_call`` as an instance is called, without the ``self`` a plain method takes and a ``staticmethod`` or ``classmethod`` does not, each as its own signature states them, a ``functools.wraps`` wrapper's and not the function it wraps (:func:`invoked_callable`); ``None`` where it declares neither, its ``callable`` runs a ``command``, it runs in an interpreter ``environment`` (:func:`interpreter_environment`), which imports it there, or its signature cannot be read."""
    if slot_of(slot_of(analysis, "callable"), "command") is not None or interpreter_environment(analysis) is not None:
        return None
    declared = invoked_callable(analysis)
    if declared is None:
        return None
    invoked, is_class = declared
    takes_self = is_class and not isinstance(inspect.getattr_static(invoked, "__call__", None), (staticmethod, classmethod))
    try:
        parameters = list(
            inspect.signature(invoked.__call__ if is_class else invoked, follow_wrapped=False).parameters.values()
        )
    except (TypeError, ValueError):
        return None
    return parameters[1:] if takes_self else parameters


def _taken_by_position(views: list, unread: list) -> str:
    """The sentence naming why a callable of *views* (:func:`_callable_parameters`) may not be handed the entries of *unread*, an analysis handing every argument by keyword: that it takes them by position only (``/``), or, where it takes positional arguments (``*args``), that they cannot reach those if meant for them, said as a condition since a misspelt name is not; empty where neither holds."""
    for view in views:
        parameters = _callable_parameters(view) or []
        by_position = [p.name for p in parameters if p.kind is p.POSITIONAL_ONLY and p.name in unread]
        if by_position:
            return f" Its callable takes {', '.join(f'`{k}`' for k in by_position)} by position only (`/`), and an analysis hands every argument by keyword: make {'it a keyword parameter' if len(by_position) == 1 else 'them keyword parameters'}."
        starred = next((p.name for p in parameters if p.kind is p.VAR_POSITIONAL), None)
        if starred is not None:
            return f" If {', '.join(f'`{k}`' for k in unread)} {'is' if len(unread) == 1 else 'are'} meant for its positional arguments (`*{starred}`): an analysis hands every argument by keyword, so name each as a parameter."
    return ""


def refuse_unread(analysis, views: list, names: list) -> None:
    """Refuse an argument of *names* that none of *views*, the analysis or the function each cell of its ``iri`` sweep invokes, reads (:func:`read_entries`), so a misspelt name cannot pass unnoticed; one view whose reads cannot be told accepts every name."""
    reads = [read_entries(view, names) for view in views]
    if any(r is None for r in reads):
        return
    unread = sorted(set(names).difference(*reads))
    if unread:
        raise ValueError(
            f"analysis {analysis_name(analysis)!r}: reads no argument named {', '.join(f'`{k}`' for k in unread)}; every declared argument and swept axis is read by its equation, by a step or output of its procedure, by a placeholder of its command, by the curated function its `iri` names, which declares the arguments it takes, by a keyword parameter of its own `callable` or `class_call`, by one of the functions its `iri` sweep invokes, or by one of its `coords`.{_taken_by_position(views, unread)}"
        )


_TAKES_NONE = {
    "table": ("arguments", "explorations", "dims", "coords", "aggregate", "apply_on_dimension", "execution", "environment"),
    "procedure": ("dims", "coords", "aggregate", "apply_on_dimension"),
    "callable.command": ("aggregate", "apply_on_dimension"),
    "environment": ("aggregate", "apply_on_dimension"),
}
"""The slots a form of :data:`tvbo.specify.datamodel.dialect.ANALYSIS_FORMS` takes none of, a form inside one spelled as its slot path: a table is converted as its mapping declares it, by no renderer, a procedure's outputs are each lowered on their own, under their own ``dims`` and ``coords``, and a command's process reads each argument whole and writes its outputs as they are, so nothing maps it over an axis or reduces what it wrote; an analysis run in an interpreter ``environment`` (:func:`interpreter_environment`), which is no form but a slot beside one, hands its calls their arguments whole in another process, so nothing maps or reduces there either. A table's ``environment`` is likewise one that names an interpreter; one that lists packages only is no clash."""


def _declares(analysis, slot: str):
    """What the analysis declares under *slot*, an ``environment`` counting only where it names an interpreter (:func:`interpreter_environment`)."""
    return interpreter_environment(analysis) if slot == "environment" else slot_of(analysis, slot)


def refuse_beside(analysis) -> None:
    """Refuse an analysis declaring two of :data:`tvbo.specify.datamodel.dialect.ANALYSIS_FORMS`, or one, or an interpreter ``environment``, beside a slot it takes none of (:data:`_TAKES_NONE`), before any renderer or importer could run one and drop the other."""
    from tvbo.specify.datamodel.dialect import ANALYSIS_FORMS

    declared = [k for k in ANALYSIS_FORMS if slot_of(analysis, k) is not None]
    forms = ", ".join(f"`{k}`" for k in ANALYSIS_FORMS)
    if declared:
        form = next(
            (path for path in _TAKES_NONE if path.startswith(f"{declared[0]}.") and _at(analysis, path) is not None),
            declared[0],
        )
        clashing = declared[1:] + [k for k in _TAKES_NONE.get(form, ()) if _declares(analysis, k)]
        if clashing:
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: declares `{form}:` beside {', '.join(f'`{k}`' for k in clashing)}. An analysis computes its container one way, one of {forms}"
                + (
                    f", and a `{form}` takes no {', '.join(f'`{k}`' for k in _TAKES_NONE[form])}."
                    if form in _TAKES_NONE
                    else "."
                )
            )
    if interpreter_environment(analysis) is not None:
        clashing = [k for k in _TAKES_NONE["environment"] if slot_of(analysis, k)]
        if clashing:
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: runs in its `environment` and declares {', '.join(f'`{k}`' for k in clashing)}; its calls take their arguments whole in another process, so it takes no {', '.join(f'`{k}`' for k in _TAKES_NONE['environment'])}."
            )


def _at(obj, path: str):
    """The slot a dotted *path* names below *obj*, read with :func:`~tvbo.specify.records.slot_of` at each step."""
    for slot in path.split("."):
        obj = slot_of(obj, slot)
    return obj

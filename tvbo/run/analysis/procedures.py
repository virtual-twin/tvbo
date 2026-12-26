"""An analysis stated as a procedure: its steps, each a function of what the steps before it left."""

from __future__ import annotations

from collections.abc import Mapping

from tvbo.generate.printing.expressions import declared_coordinates
from tvbo.run.analysis.declared import _call_output, _coordinate_reads, _named_like_a_call, _procedure_steps, _step_reads
from tvbo.run.analysis.equations import _render_equation
from tvbo.run.analysis.mapping import _Overlay
from tvbo.specify.elaboration.analyses import analysis_name, arg_items
from tvbo.specify.records import as_list, slot_of
from tvbo.specify.sources.arguments import _plain


def _render_procedure(analysis, kwargs) -> dict:
    """The outputs of the analysis's ``procedure``, keyed by name, evaluated in order in this process (:func:`_procedure_plan`): an equation step lowered as an ``equation:`` analysis (:func:`render_tvboptim`) over the arguments and earlier steps its expression reads, on the axes its own ``dims`` declare, else the ones its expression leaves, a ``call`` step calling its library function (:func:`tvbo.run.runtimes.driver.call`), each result a name the later steps read. A procedure beside another invocation, and an argument no step or output reads, are refused before dispatch (:func:`_refuse_beside`, :func:`_refuse_unread`)."""
    from tvbo.run.runtimes import driver

    name = analysis_name(analysis)
    env, outputs, unlabelled_by_declaration = dict(kwargs), {}, {}
    for kind, key, where, step, reads, call in _procedure_plan(analysis, list(kwargs)):
        _refuse_unlabelled_beside_labelled(where, sorted(reads), env, unlabelled_by_declaration)
        if call is None:
            equation = slot_of(step, "equation")
            produced, told = _render_equation(
                _Overlay(analysis, name=f"{name}.{key}", procedure=None, equation=equation, dims=slot_of(step, "dims")),
                {n: value for n, value in env.items() if n in reads},
            )
        else:
            produced, told = driver.call(call, env), True
            if kind != "steps":
                produced = _call_output(where, step, driver.output(key, produced))
        produced = with_coordinates(where, produced, declared_coordinates(where, slot_of(step, "coords"), env))
        if kind == "steps":
            env[key] = produced
            given = set(() if told else as_list(slot_of(step, "dims"))).union(
                *(unlabelled_by_declaration.get(n, ()) for n in reads)
            )
            unlabelled_by_declaration[key] = {
                d for d in getattr(produced, "dims", ()) if d in given and d not in produced.coords
            }
        else:
            outputs[key] = produced
    return outputs


def _refuse_unlabelled_beside_labelled(where: str, reads: list, env: Mapping, unlabelled_by_declaration: Mapping) -> None:
    """Refuse, naming them, an earlier step's result read among *reads* whose axis was given by declaration (*unlabelled_by_declaration*: each step's axes its declared ``dims`` named where its expression did not tell them, or that it kept unlabelled from a step whose axes were so given), beside an operand that labels that axis: its entries were given that axis by declaration, not by the labels of what they were computed from, so they would be paired by position. An axis a step's expression left unlabelled itself (``sort(x, a) - x``) is paired by position as the expression says."""
    for bare in reads:
        for dim in sorted(unlabelled_by_declaration.get(bare, ())):
            labelled = next((n for n in reads if dim in getattr(env[n], "coords", {})), None)
            if labelled is not None:
                raise ValueError(
                    f"{where}: `{bare}` carries no labels along `{dim}`, which `{labelled}` labels, so the two would be paired by position; combine it with operands that leave `{dim}` unlabelled too, or compute it by an expression that keeps the labels."
                )


def _procedure_plan(analysis, names: list) -> list[tuple]:
    """``(kind, key, where, step, reads, call)`` for each step and then each output of the analysis's ``procedure``, in order, *names* being its arguments and swept axes: what the step reads among them and the earlier steps, and the library call a ``call`` step makes (:func:`_step_call`), ``None`` for an equation step.

    Refused, naming it: an argument, step or output named like a function an expression of the procedure calls (:func:`_named_like_a_call`), a step of another type than ``equation`` or ``call``, a ``call`` step without a ``callable`` or with an ``equation``, an equation step with a ``callable`` or ``arguments``, ``dims`` or ``coords`` on a ``call`` step that is no output, a step named like an argument or an earlier step or output, and a step no later step or output reads.
    """
    name = analysis_name(analysis)
    procedure, env, taken, plan, read = slot_of(analysis, "procedure"), list(names), set(names), [], set()
    clashing = _named_like_a_call(analysis, names)
    if clashing:
        what, key = clashing[0]
        raise ValueError(
            f"analysis {name!r}, {what} {key!r}: is named like the function `{key}`, which an expression of the procedure calls, so its expressions' names would be ambiguous; rename it."
        )
    for kind, key, step in _procedure_steps(analysis):
        where = f"analysis {name!r}, procedure {kind} {key!r}"
        operation = str(slot_of(step, "type") or "equation")
        if operation not in ("equation", "call"):
            raise ValueError(
                f"{where}: is of type `{operation}`; an analysis procedure's steps are equations and library calls (`type: call`)."
            )
        calls = operation == "call"
        wrong = (
            ["`equation`"] * (slot_of(step, "equation") is not None)
            if calls
            else [f"`{s}`" for s in ("callable", "arguments") if slot_of(step, s)]
        )
        if calls and slot_of(step, "callable") is None or wrong:
            raise ValueError(
                f"{where}: is {'a `call` step' if calls else 'an equation step'} and declares {', '.join(wrong) or 'no `callable`'}; a `call` step calls its `callable` with its `arguments`, an `equation` step evaluates its `equation`."
            )
        described = [f"`{s}`" for s in ("dims", "coords") if slot_of(step, s)]
        if described and calls and kind != "output":
            raise ValueError(
                f"{where}: declares {' and '.join(described)}, which state what a `call` output returns; a `call` step that is no output is never stored, and the steps after it read its result as the call returns it."
            )
        if key in taken:
            raise ValueError(
                f"{where}: is named like an argument or an earlier step, so its expression's names would be ambiguous."
            )
        call = _step_call(where, step, env) if calls else None
        reads = _step_reads(step, env)
        read |= reads | _coordinate_reads(step, env)
        plan.append((kind, key, where, step, reads, call))
        taken.add(key)
        if kind == "steps":
            env.append(key)
    unread = [key for key, _ in arg_items(slot_of(procedure, "steps"), "steps") if key not in read]
    if unread:
        raise ValueError(
            f"analysis {name!r}: declares the procedure step {', '.join(f'`{k}`' for k in unread)}, which no later step or output reads."
        )
    return plan


def _step_call(where: str, step, names: list) -> dict:
    """The library call a ``call`` step makes, as :func:`tvbo.run.runtimes.driver.call` reads it: its ``module`` and function ``name``, and each argument as ``{"name": n}`` where it reads the name *n* in scope (``of``) and ``{"value": v}`` where it passes a ``value``.

    Refused, naming the step and the argument: a callable with no ``module``; an argument with a ``used:``, which the analysis's own arguments read; one with both or neither of ``of`` and ``value``, ``value: null`` counting as none, since a ``None`` is not passed; an ``of`` naming nothing in *names*, the analysis's arguments, its swept axes and the earlier steps; and a string ``value`` equal to one of *names*, which reads as a reference that was not written as one.
    """
    call = slot_of(step, "callable")
    if not slot_of(call, "module"):
        raise ValueError(f"{where}: its `callable` names no `module`; a step calls a function of an installed package.")
    arguments = {}
    for key, arg in arg_items(slot_of(step, "arguments")):
        at, reads, value = f"{where}, argument {key!r}", slot_of(arg, "of"), _plain(slot_of(arg, "value"))
        if slot_of(arg, "used") is not None:
            raise ValueError(
                f"{at}: reads a `used:`; a step's argument reads a name in scope (`of`) or passes a `value`, and data is read by the analysis's own `arguments`."
            )
        if reads is not None and value is not None:
            raise ValueError(f"{at}: declares both of `of` and `value`; it takes one.")
        if reads is None and value is None:
            raise ValueError(
                f"{at}: declares neither `of` nor a `value`; `value: null` is none, a `None` not being passable, so leave the argument out to have the function's own default."
            )
        if reads is not None and str(reads) not in names:
            raise ValueError(
                f"{at}: reads `{reads}`, which names no argument, swept axis or earlier step of the analysis (have {sorted(names)})."
            )
        if isinstance(value, str) and value in names:
            raise ValueError(
                f"{at}: passes the text {value!r}, the name of an argument, swept axis or earlier step; read that one with `of: {value}`, or rename it."
            )
        arguments[key] = {"value": value} if reads is None else {"name": str(reads)}
    return {"module": str(slot_of(call, "module")), "function": str(slot_of(call, "name")), "arguments": arguments}


def with_coordinates(where: str, value, coords: Mapping):
    """*value*, an array or a dataset, with each coordinate of *coords* (:func:`declared_coordinates`): an axis's labels by position, and a coordinate that is no dimension joined on the labels of its axis. Refused, naming *where* and the coordinate: an axis *value* does not carry, one it labels already, labels of another length than the axis, and a coordinate that is no dimension along an axis *value* does not label or that lacks one of its labels."""
    import xarray as xr

    for name, (dim, labels, values) in coords.items():
        at = f"{where}, coordinate {name!r}"
        if dim not in value.dims:
            raise ValueError(f"{at}: labels an axis no output carries (they carry {sorted(map(str, value.dims))}).")
        if dim != name:
            if dim not in value.coords:
                raise ValueError(f"{at}: lies along `{dim}`, which the output carries without labels to join it on.")
            known = set(labels.tolist())
            missing = [label for label in value[dim].values.tolist() if label not in known]
            if missing:
                raise ValueError(f"{at}: holds no value for the labels {missing[:5]} of `{dim}`.")
            joined = xr.DataArray(values, dims=[dim], coords={dim: labels}).sel({dim: value[dim].values})
            value = value.assign_coords({name: (dim, joined.values)})
            continue
        if name in value.coords:
            raise ValueError(
                f"{at}: labels an axis its inputs already label; a coordinate is declared for an axis without one."
            )
        if len(values) != value.sizes[name]:
            raise ValueError(f"{at}: holds {len(values)} labels where the axis has {value.sizes[name]}.")
        value = value.assign_coords({name: values})
    return value

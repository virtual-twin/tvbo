"""The record of how an analysis was made, stored beside its container."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from tvbo.run.analysis.declared import mapped_axes
from tvbo.run.analysis.renderers import analysis_backend
from tvbo.specify.elaboration.analyses import analysis_name, arg_items
from tvbo.specify.records import as_list, keyed_items, slot_of
from tvbo.specify.sources.arguments import as_plain


def _step_record(step):
    """A procedure step as the sidecar states it: an equation by its right-hand side, a library call by its module, function and arguments, a value as written and a name it reads as ``{of: name}``."""
    call = slot_of(step, "callable")
    if call is None:
        return str(slot_of(slot_of(step, "equation"), "rhs"))
    arguments = {
        key: {"of": str(slot_of(a, "of"))} if slot_of(a, "of") is not None else as_plain(slot_of(a, "value"))
        for key, a in arg_items(slot_of(step, "arguments"))
    }
    return {"callable": f"{slot_of(call, 'module')}.{slot_of(call, 'name')}", "arguments": arguments}


def _invocation_record(analysis, call, cls_ref, invoked) -> dict:
    """What the analysis invoked, as its sidecar states it: nothing for a ``table``, which the sidecar states with its digest, the right-hand side of every step and output of a ``procedure``, the ``equation`` with its mapped and aggregated axes for the declarative form, a ``callable.command`` by its templates and outputs, else the ``callable`` or ``class_call`` by module and name."""
    if slot_of(analysis, "table") is not None:
        return {}
    procedure = slot_of(analysis, "procedure")
    if procedure is not None:
        return {
            "procedure": {
                kind: {key: _step_record(step) for key, step in arg_items(slot_of(procedure, kind), kind)}
                for kind in ("steps", "output")
            }
        }
    equation = slot_of(analysis, "equation")
    if call is None and cls_ref is None and equation is not None:
        aggregate = slot_of(analysis, "aggregate")
        mapped = mapped_axes(analysis)
        return {
            "equation": {"rhs": str(slot_of(equation, "rhs"))},
            **({"apply_on_dimension": ", ".join(mapped)} if mapped else {}),
            **(
                {"aggregate": {"over": str(slot_of(aggregate, "over")), "type": str(slot_of(aggregate, "type", "mean"))}}
                if aggregate is not None
                else {}
            ),
        }
    command = slot_of(call, "command")
    if command is not None:
        record = {
            "name": slot_of(call, "name"),
            **{k: as_plain(slot_of(command, k)) for k in ("argv", "container", "binds") if slot_of(command, k)},
        }
        outputs = arg_items(slot_of(command, "outputs"), "outputs")
        record["outputs"] = {
            key: {k: as_plain(slot_of(o, k)) for k in ("file", "stdout", "key", "dims") if slot_of(o, k)} for key, o in outputs
        }
        return {"command": record}
    key = "class_call" if call is None and cls_ref is not None else "callable"
    return {key: {"module": slot_of(invoked, "module"), "name": slot_of(invoked, "name")}}


def ref_record(used) -> dict:
    """A ``used:`` reference as a sidecar records it: where, which output, and the cohort query, each only when declared."""
    ref = {k: slot_of(used, k) for k in ("experiment", "analysis", "cohort", "quantity", "iri", "output", "transform")}
    query = slot_of(used, "query")
    if query is not None:
        from tvbo.specify.sources.cohort import query_entities

        ents, suffix = query_entities(query)
        ref["query"] = {**ents, **({"suffix": suffix} if suffix else {})}
    return {k: v for k, v in ref.items() if v is not None}


def provenance(analysis, produced_keys: Iterable[str], cohorts: Mapping | None = None, axes=()) -> dict:
    """The sidecar record: what was called, with what, producing which arrays, over which *cohorts* (:func:`used_cohorts`), and the values of each swept axis of *axes* (:func:`swept_axes`) by parameter; a sweep over curated functions records them there in place of an invocation of its own."""
    call = slot_of(analysis, "callable")
    args = {}
    for key, arg in arg_items(slot_of(analysis, "arguments")):
        used, stack, join = slot_of(arg, "used"), slot_of(arg, "stack"), slot_of(arg, "join")
        if stack is not None:
            entries = [
                {
                    "labels": {
                        str(k): as_plain(slot_of(v, "value")) for k, v in keyed_items(slot_of(item, "labels"), "labels")
                    },
                    "used": ref_record(slot_of(item, "used")),
                }
                for item in as_list(slot_of(stack, "entries"))
            ]
            args[key] = {"stack": {"dims": [str(d) for d in as_list(slot_of(stack, "dims"))], "entries": entries}}
        else:
            args[key] = {"value": as_plain(slot_of(arg, "value"))} if used is None else {"used": ref_record(used)}
        if join is not None:
            args[key]["join"] = {k: slot_of(join, k) for k in ("dim", "to", "tolerance") if slot_of(join, k) is not None}
    cls_ref = slot_of(analysis, "class_call")
    invoked = call if call is not None else cls_ref
    backend = analysis_backend(analysis)
    swept = {axis.parameter: as_plain(list(axis.values)) for axis in axes}
    return {
        "name": analysis_name(analysis),
        "label": slot_of(analysis, "label"),
        "description": slot_of(analysis, "description"),
        **({} if CURATED_AXIS in swept else _invocation_record(analysis, call, cls_ref, invoked)),
        **({"explorations": swept} if swept else {}),
        "backend": str(backend),
        "arguments": args,
        "outputs": sorted(str(k) for k in produced_keys),
        **(
            {"cohorts": {cid: {"dataset": c["dataset"], "n_members": len(c["members"])} for cid, c in cohorts.items()}}
            if cohorts
            else {}
        ),
    }


CURATED_AXIS = "iri"
"""The parameter of an analysis's sweep axis over curated functions: each value is the ``iri`` of the function its cell invokes (:func:`_curated_cells`)."""

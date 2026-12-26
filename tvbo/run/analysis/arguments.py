"""The arguments an analysis is called with, read from what the study names and put on one order of nodes."""

from __future__ import annotations

import functools
from collections.abc import Mapping

from tvbo.run.analysis.declared import mapped_axes, skipped_axes
from tvbo.run.analysis.digests import command_path, taken_as_path
from tvbo.run.analysis.mapping import arguments_on_one_machine
from tvbo.specify.elaboration.analyses import analysis_name, arg_items, argument_refs
from tvbo.specify.records import slot_of
from tvbo.specify.sources import dataref as _dref
from tvbo.specify.sources.arguments import argument_value, as_plain
from tvbo.specify.sources.cells import uncarried
from tvbo.specify.sources.node_order import node_axes, reconcile_by_label, reconcile_mode
from tvbo.specify.sources.references import reference_text


def _joined(analysis, kwargs: dict) -> dict:
    """*kwargs* with every argument that declares a ``join`` laid out on the labels of the argument it names, under the rules ``ArgumentJoin`` states."""
    import numpy as np
    import xarray as xr

    out = dict(kwargs)
    arguments = dict(arg_items(slot_of(analysis, "arguments")))
    for key, arg in arguments.items():
        join = slot_of(arg, "join")
        if join is None:
            continue
        dim, to, tolerance = str(slot_of(join, "dim")), str(slot_of(join, "to")), slot_of(join, "tolerance")
        where = f"analysis {analysis_name(analysis)!r}, argument {key!r}"
        if to == key or to not in kwargs:
            raise ValueError(
                f"{where}: `join.to: {to}` names no other argument of this analysis (have {sorted(k for k in kwargs if k != key)})."
            )
        if slot_of(arguments.get(to), "join") is not None:
            raise ValueError(
                f"{where}: joins {to!r}, which is joined to another argument itself; join both to the same argument."
            )
        for name, value in ((key, kwargs[key]), (to, kwargs[to])):
            if not isinstance(value, xr.DataArray) or dim not in value.coords or dim not in value.dims:
                raise ValueError(
                    f"{where}: `join` matches labels along {dim!r}, and argument {name!r} carries no {dim!r} axis with a coordinate."
                )
            if len(set(value[dim].values.tolist())) != value.sizes[dim]:
                raise ValueError(
                    f"{where}: argument {name!r} repeats a label along {dim!r}, so a label names no single entry."
                )
        mine, theirs = kwargs[key][dim].values, kwargs[to][dim].values
        if tolerance is None:
            unmatched = sorted(set(mine.tolist()) ^ set(theirs.tolist()), key=str)
            if unmatched:
                raise ValueError(
                    f"{where}: the labels {unmatched[:5]} along {dim!r} are carried by one of {key!r} and {to!r} only; `join` without `tolerance` matches labels as written."
                )
            out[key] = kwargs[key].sel({dim: theirs})
            continue
        distance = np.abs(theirs.astype(float)[:, None] - mine.astype(float)[None, :])
        nearest = distance.argmin(axis=1)
        far = theirs[distance[np.arange(len(theirs)), nearest] > float(tolerance)]
        if len(mine) != len(theirs) or len(set(nearest.tolist())) != len(nearest) or len(far):
            raise ValueError(
                f"{where}: along {dim!r} the {len(mine)} labels of {key!r} do not match the {len(theirs)} of {to!r} one to one within {tolerance}"
                + (f" (no label within it of {far[:5].tolist()})" if len(far) else "")
                + "."
            )
        out[key] = kwargs[key].isel({dim: nearest}).assign_coords({dim: theirs})
    return out


def reference_context(results_root=None, datasets=None, source_dir=None, targets=None) -> dict:
    """What an analysis reads its references against (:func:`tvbo.specify.sources.dataref.resolve_dataref`): the results under *results_root*, the study's *datasets*, where a ``cohort`` reference finds its members, its folder *source_dir*, which a relative ``bids_root`` resolves against, and its *targets*, whose quantities a ``quantity`` reference reads; each reference is read in its source's node order, since the analysis lays its arguments out on one itself (:func:`_on_one_node_order`)."""
    return {
        "results_root": results_root,
        "datasets": datasets,
        "source_dir": source_dir,
        "targets": targets,
        "reconcile": False,
    }


def _read_in_turn(readers: Mapping) -> dict:
    """``{name: value}``: each argument of *readers*, ``{name: reader}``, read by its reader in declaration order, the first read that fails raising."""
    return {key: value_of() for key, value_of in readers.items()}


def kwargs_of(analysis, refs: Mapping, read=_read_in_turn) -> tuple[dict, dict]:
    """``(kwargs, node_coords)``: the analysis's arguments as kwargs — literals as written, ``used:`` refs resolved against *refs* (:func:`argument_value`, :func:`reference_context`) — and the node order those that name the same nodes were laid out on (:func:`_on_one_node_order`).

    Its arguments are read by *read*, handed ``{name: reader}``, each reader taking nothing and giving its argument, and giving ``{name: value}``: in turn by the run (:func:`_read_in_turn`), and by ``tvbo validate study`` every one it can, each failure kept, before any check across them (:func:`prepare_calls`). A sourced argument arrives as a labelled ``xarray.DataArray`` (sliced by :func:`tvbo.specify.sources.dataref.resolve_dataref`), never a bare positional array, so the callable selects by name, the marks of a container whose cells were padded onto one grid kept along the axes the analysis maps over for each cell to be trimmed as it is taken (:func:`argument_value`), and one that declares a ``join`` on the labels of the argument it names (:func:`_joined`). Along the axes the analysis's function skips that padding along itself (:func:`skipped_axes`) the marks are taken off and the padding left as NaN; an axis among those that no argument carries as an axis or a coordinate is refused, by the read where it reaches the padding along another axis (:func:`tvbo.specify.sources.cells.trim_to_cell`), since which axes an argument carries is known only once it is read, and else once every argument is read. It arrives in its source's node order, whatever its ``reconcile``, which :func:`_on_one_node_order` lays out with the analysis's other arguments. An argument a command takes as a path arrives as that path, read by its own reader (:func:`command_path`). Timing records of different machine classes are refused across arguments (:func:`arguments_on_one_machine`), and those the analysis maps over across the arguments of each cell (:func:`per_entry`); a ``stack`` labels its entries with theirs.
    """
    name, mapped, skipped = analysis_name(analysis), mapped_axes(analysis), skipped_axes(analysis)
    readers = {}
    for key, arg in arg_items(slot_of(analysis, "arguments")):
        where = f"analysis {name!r}, argument {key!r}"
        readers[key] = (
            functools.partial(command_path, arg, where, refs["source_dir"])
            if taken_as_path(analysis, arg)
            else functools.partial(argument_value, arg, where, mapped, skipped, **refs)
        )
    kwargs = read(readers)
    unknown, carried = uncarried(skipped, *kwargs.values())
    if unknown:
        raise ValueError(
            f"analysis {name!r}: `skips_padding_along` names {', '.join(map(repr, unknown))}, neither an axis or coordinate an argument carries (they carry {carried}) nor an argument whose `value` writes one."
        )
    arguments_on_one_machine(analysis, kwargs)
    return _on_one_node_order(analysis, _joined(analysis, kwargs), refs)


def _on_one_node_order(analysis, kwargs: dict, refs: dict) -> tuple[dict, dict]:
    """*kwargs*, the analysis's arguments (:func:`kwargs_of`, given the same *refs*), with those that name the same nodes differently or in different orders laid out on one set of names in one order (:func:`tvbo.specify.sources.node_order.reconcile_by_label`), and that order keyed by the name of each node axis that moved, an empty mapping where none did.

    A labelled argument takes part unless a reference it reads declares ``reconcile: none``. Its node axes are :func:`tvbo.specify.sources.node_order.node_axes`, and names are matched through the region aliases of the networks the arguments are read from (:func:`_shared_names`). The order is the names sorted, so it never depends on the order the arguments are declared in, nothing moves where the axes already agree, and an axis that agrees in order alone is only renamed. An argument that declares ``by_label`` is refused where it cannot be matched, naming the analysis and the argument: one with no labelled axis; one with an axis that carries no coordinate (a node axis beside a labelled ``band``, the unlabelled half of a matrix), which can only be paired by position; one that lacks a name another ``by_label`` argument carries; and one whose nodes no other argument names. Any argument is refused that would be paired by position with those that moved (:func:`_refuse_left_behind`).
    """
    import xarray as xr

    where = f"analysis {analysis_name(analysis)!r}"
    modes = {
        key: {reconcile_mode(ref) for ref in argument_refs(arg)} for key, arg in arg_items(slot_of(analysis, "arguments"))
    }
    stored = {key for key, stated in modes.items() if "none" in stated}
    insisting = [key for key, stated in modes.items() if "by_label" in stated and key not in stored]
    names = {
        key: {d: tuple(map(str, value.coords[d].values)) for d in node_axes(value)}
        for key, value in kwargs.items()
        if isinstance(value, xr.DataArray) and key not in stored
    }
    for key in insisting:
        _refuse_unlabelled(kwargs[key], f"{where}, argument {key!r}")
    out, node_order, matched = dict(kwargs), {}, set()
    aliases = _shared_names(analysis, names, refs)
    groups = _named_nodes(
        {key: {d: tuple(aliases.get(n, n) for n in held) for d, held in axes.items()} for key, axes in names.items()},
        insisting,
    )
    for nodes, axes in groups.items():
        if len(axes) == 1:
            continue
        matched |= axes.keys()
        stated = {names[key][d] for key, dims in axes.items() for d in dims}
        if len(stated) == 1:
            continue
        orders = {tuple(aliases.get(n, n) for n in held) for held in stated}
        moves = len(orders) > 1
        if moves:
            _refuse_left_behind(
                {key: value for key, value in kwargs.items() if key not in stored}, axes, nodes, aliases, where
            )
        order = sorted(nodes) if moves else next(iter(orders))
        for key, dims in axes.items():
            out[key] = reconcile_by_label(out[key], aliases, order, dims, f"{where}, argument {key!r}")
            for d in dims if moves else ():
                if node_order.setdefault(d, order) != order:
                    raise ValueError(
                        f"{where}, argument {key!r}: its arguments hold two sets of nodes along {d!r}, each in several orders, so the axis has no one node order. Rename the axis of one set, or declare `reconcile: none` on its arguments."
                    )
    alone = next((key for key in insisting if key not in matched), None)
    if alone is not None:
        raise ValueError(
            f"{where}, argument {alone!r}: `reconcile: by_label` lays an analysis's arguments out on one node order, matched by label, and no other argument of it names the same nodes, so there is nothing to lay this one against. Name them on each argument this one is matched with, or drop it."
        )
    return out, node_order


def _shared_names(analysis, names: dict, refs: dict) -> dict[str, str]:
    """The one name each node label of *names* (``{argument: {axis: labels}}``) goes by among the arguments of *analysis*, its own where it is left out.

    Two spellings of a region are one name where a network an argument is read from, against *refs*, gives them as aliases (:func:`tvbo.specify.sources.dataref.source_aliases`), and so are two that a third one carried here links, each to it in another network. The networks are applied in an order of their own, so the names do not depend on the order the arguments are declared in. They are read only for arguments that name equally many nodes differently, since no others can come out on one set. An axis on which two entries would go by one name is refused, and so is a network whose aliases are ambiguous, naming the reference that reads it.
    """
    sets: dict[int, dict] = {}
    for key, axes in names.items():
        for held in map(frozenset, axes.values()):
            sets.setdefault(len(held), {}).setdefault(held, set()).add(key)
    asked = {key for spelled in sets.values() if len(spelled) > 1 for keys in spelled.values() for key in keys}
    if len(asked) < 2:
        return {}
    arguments = dict(arg_items(slot_of(analysis, "arguments")))
    sources = {
        tuple(str(slot_of(ref, where)) for where in ("cohort", "query", "iri", "experiment", "analysis")): ref
        for key in asked
        for ref in argument_refs(arguments[key])
    }
    maps = []
    for ref in sources.values():
        try:
            maps.append(_dref.source_aliases(ref, **refs))
        except ValueError as e:
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: its arguments name equally many entries differently, and the region aliases that could match them cannot be read from the network behind {reference_text(ref)}: {e} `reconcile: none` on that reference reads it in its stored order and asks for no aliases."
            ) from e
    shared = {label: label for axes in names.values() for held in axes.values() for label in held}
    for aliases in sorted(maps, key=lambda aliases: sorted(aliases.items())):
        shared = {label: aliases.get(name, name) for label, name in shared.items()}
    known_as: dict[str, list] = {}
    for label, name in shared.items():
        known_as.setdefault(name, []).append(label)
    for aliases in maps:
        spellings: dict[str, list] = {}
        for label in shared:
            spellings.setdefault(aliases.get(label, label), []).append(label)
        for spelled in spellings.values():
            linked = {shared[label] for label in spelled}
            kept = min(linked)
            for name in linked - {kept}:
                known_as[kept] += known_as[name]
                shared.update(dict.fromkeys(known_as.pop(name), kept))
    for key, axes in names.items():
        for d, held in axes.items():
            if len({shared[label] for label in held}) < len(set(held)):
                raise ValueError(
                    f"analysis {analysis_name(analysis)!r}, argument {key!r}: two of its entries along {d!r} name one region by the region aliases its arguments are matched through, so a name picks no single one. `reconcile: none` on its `used:` reads the array in its stored order instead."
                )
    return shared


def _named_nodes(names: dict, insisting: list) -> dict[frozenset, dict[str, list]]:
    """The axes of an analysis's arguments (*names*, ``{argument: {axis: labels}}``) grouped by the set of nodes they are matched within, ``{nodes: {argument: [axis]}}``: an axis's own names. The sets of *insisting* arguments, those that declare ``by_label``, that share a name are one, so an argument lacking a name of another is found out. An axis of any other argument that repeats a name holds something other than one entry per node and is left out."""
    of = {
        (key, d): frozenset(labels)
        for key, axes in names.items()
        for d, labels in axes.items()
        if key in insisting or len(set(labels)) == len(labels)
    }
    insisted = [axis for axis in of if axis[0] in insisting]
    for axis in insisted:
        sharing = [other for other in insisted if of[other] & of[axis]]
        of.update(dict.fromkeys(sharing, frozenset().union(*(of[other] for other in sharing))))
    groups: dict[frozenset, dict[str, list]] = {}
    for (key, d), nodes in of.items():
        groups.setdefault(nodes, {}).setdefault(key, []).append(d)
    return groups


def _refuse_unlabelled(value, where: str) -> None:
    """Refuse *value*, an argument that declares ``reconcile: by_label``, where it has no axis labelled with names or one that carries no coordinate at all, *where* naming it."""
    if not node_axes(value):
        raise ValueError(f"{where}: `reconcile: by_label` matches nodes by label, and it carries no axis labelled with names.")
    bare = [d for d in value.dims if d not in value.coords]
    if bare:
        raise ValueError(
            f"{where}: `reconcile: by_label` aligns its axes by key, and its axis {', '.join(map(repr, bare))} carries no coordinate, so it could only be paired by position. Give that axis a coordinate (the node names, or numbers on an axis that holds no nodes), or select it away with `sel`."
        )


def _refuse_left_behind(kwargs: dict, moving: dict, nodes: frozenset, aliases: dict, where: str) -> None:
    """Refuse, *where* naming the analysis, an argument of *kwargs* that would stay in its own order while the axes *moving* names (``{argument: axes}``) are laid out on *nodes* sorted: one with an axis as long as *nodes* that carries no labels (a per-node literal, the unlabelled half of a matrix), only some of the names (*aliases* applied), or other labels under the name of an axis that moves, which could only be paired with them by position."""
    import numpy as np

    moved = {d for dims in moving.values() for d in dims}
    for key, value in kwargs.items():
        if hasattr(value, "dims"):
            still = [d for d in value.dims if value.sizes[d] == len(nodes) and d not in moving.get(key, ())]
            astray = any(
                d not in value.coords or d in moved or nodes & {aliases.get(str(v), str(v)) for v in value.coords[d].values}
                for d in still
            )
        else:
            astray = len(nodes) in (
                value.shape if hasattr(value, "shape") else np.asarray(as_plain(value), dtype=object).shape
            )
        if astray:
            raise ValueError(
                f"{where}, argument {key!r}: the arguments {', '.join(map(repr, moving))} name the same {len(nodes)} nodes in different orders and are laid out on one, their names sorted, and this argument has an axis of that length that does not name them, so it would be paired with them by position. "
                f"Label that axis with the nodes, give it no axis of {len(nodes)} entries, or read each argument in its stored order with `reconcile: none` on its `used:`."
            )

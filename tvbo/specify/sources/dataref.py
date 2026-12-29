"""Resolve a :class:`DataRef` to a labelled array — the one cross-container reference path.

A ``DataRef`` (``schema/common.yaml``) points at one labelled array in another experiment's result, a dataset, or a curated entity: WHERE (``experiment`` id, ``analysis`` name, ``cohort`` id or ``iri``), WHICH (``output``), SLICE (``sel``), and an optional node ``reconcile``.
It is the single primitive behind four authoring surfaces — a figure ``Layer.used``, a sourced ``Argument.used``, a sourced ``Parameter.used``, and (via the same container + label semantics) the ``initial_state.from_experiment`` seed. This module is their shared resolver, so "find the source container, take the array, slice it, reconcile it by label" lives in exactly one place.

The resolver is deliberately backend-independent and free of JAX: it returns a plain ``xarray.DataArray`` and takes its reader's nodes (their labels in order and the alias map) by injection, so both the run-time experiment resolvers and the figure codegen adapter can reuse the same primitives without dragging in each other's dependencies.
Every selection is keyed by label, never positional.
"""

from __future__ import annotations

from collections.abc import Callable, Collection

from tvbo.specify.sources.array_transforms import apply_transform
from tvbo.specify.sources.cells import trim_to_cell
from tvbo.specify.sources.containers import (
    SUBJECT_DIM,
    container_at,
    exp_candidates,
    shards_by_subject,
)
from tvbo.specify.sources.files import names_a_network
from tvbo.specify.sources.labelled import (
    CELL_MACHINE,
    resolve_dim,
)
from tvbo.specify.sources.machines import joined_attrs, machines_apart, with_cell_machines, with_own_machines
from tvbo.specify.sources.node_order import on_node_order, reconcile_mode
from tvbo.specify.sources.references import is_local_ref, place_named, reference_text
from tvbo.specify.sources.result_records import (
    frozen_network,
    network_companion_path,
    network_trial,
    output_array,
)
from tvbo.specify.sources.selection import Label, label_references, plain_label, sel_dict, sel_items, select_labeled

# --------------------------------------------------------------------------- WHERE


def network_reference_array(ref, network, where: str, **context):
    """The array the reference *ref* reads from a network, or ``None`` where it names none.

    A reference whose ``iri`` names a network (:func:`names_a_network`) reads it through :func:`resolve_dataref` with *context*. A local one (:func:`is_local_ref`) whose ``output`` is ``network.<name>`` names this run's network, as it does from the network a saved run froze (:func:`_run_network`), so it reads what *network*, the network of the experiment that declares it, delivers as *name* (:func:`tvbo.specify.sources.cohort.network_array`). Its ``sel`` picks by node label, a label read from a reference read first (:func:`with_referenced_labels`) against *context*; a label the network does not hold, and a selection on a dimension the array has no labels on, are refused, *where* naming the reference and the labels it holds.
    """
    if names_a_network(ref, context.get("source_dir")) is not None:
        return resolve_dataref(ref, **context)
    output = str(getattr(ref, "output", None) or "")
    if network is None or not is_local_ref(ref) or not output.startswith("network."):
        return None
    from tvbo.specify.sources.cohort import network_array

    name = output.removeprefix("network.")
    da = network_array(network, name, where)
    ref = with_referenced_labels(ref, lambda used: resolve_dataref(used, **{**context, "node_order": None}))
    sel = sel_dict(ref)
    for dim, value in sel.items():
        value = plain_label(value)
        if dim not in da.coords:
            raise ValueError(
                f"{where}: `sel` selects on `{dim}`, on which the network's `{name}` has no labels; it has labels on {list(da.coords)}."
            )
        held = [str(label) for label in da.coords[dim].values]
        missing = [label for label in (value if isinstance(value, (list, tuple)) else [value]) if str(label) not in held]
        if missing:
            raise ValueError(f"{where}: `sel` names {missing} on `{dim}`, which the network does not hold; it holds {held}.")
    return _finish(select_labeled(da, sel), ref)


# --------------------------------------------------------------------------- WHICH


# --------------------------------------------------------------------------- SLICE


# --------------------------------------------------------------------------- RECONCILE


def source_aliases(ref, *, results_root=None, datasets=None, source_dir=None, **context) -> dict[str, str]:
    """The region aliases of the network that names the nodes of what *ref* reads (:meth:`tvbo.specify.datamodel.Network.region_alias_map`), and none where no network does.

    That network is a cohort's member file, the network an ``iri`` names, or the one the run of a result froze beside it. Where it declares no ``parcellation``, the atlas its ``bids:`` block states is the one its regions are named in. The arguments are what :func:`resolve_dataref` read *ref* against, the rest of them in *context*.
    """
    from tvbo.specify.methods.network.bids import name_atlas

    read_against = dict(results_root=results_root, datasets=datasets, source_dir=source_dir, **context)
    ref = with_referenced_labels(ref, lambda used: resolve_dataref(used, **read_against))
    if getattr(ref, "quantity", None) is not None:
        return {}
    if getattr(ref, "cohort", None) is not None:
        from tvbo.specify.sources.cohort import cohort_network

        network = cohort_network(ref, datasets, source_dir)
    elif (path := names_a_network(ref, source_dir)) is not None:
        from tvbo.specify.sources.network_io import load_declared_network

        network = load_declared_network(path)
    else:
        container = container_at(place_named(ref, results_root), transient=True)
        if not network_companion_path(container).is_file():
            return {}
        network = frozen_network(container)
    name_atlas(network, getattr(network.bids, "atlas", None))
    return network.region_alias_map()


# --------------------------------------------------------------------------- sel extraction


def with_referenced_labels(ref, read):
    """*ref* with each ``sel`` entry that reads its label from a reference replaced by that label (:class:`Label`), the one value *read* gives for the reference where it gives a scalar, or the array of them, its axes kept however many it holds; *ref* itself where no entry reads one. Refused, naming the dim: a reference holding no value."""
    import numpy as np

    if not label_references(ref):
        return ref
    sel = {}
    for dim, arg in sel_items(ref):
        used = getattr(arg, "used", None)
        if used is None:
            sel[dim] = arg
            continue
        value = read(used)
        if np.size(value) == 0:
            raise ValueError(
                f"`sel` of {reference_text(ref)}: {dim!r} takes its label from {reference_text(used)}, which holds no value; select one or more with that reference's own `sel`."
            )
        sel[dim] = Label(np.asarray(value).item() if np.ndim(value) == 0 else value, reference_text(used))
    return ref.model_copy(update={"sel": sel})


# --------------------------------------------------------------------------- full pipeline


def resolve_dataref(
    ref,
    *,
    results_root=None,
    fallback_experiment=None,
    node_order: Callable[[], tuple] | None = None,
    subject=None,
    session=None,
    datasets=None,
    source_dir=None,
    transient: bool = True,
    reconcile: bool = True,
    cells: Collection[str] = (),
    labels: bool = False,
    skipped: Collection[str] = (),
    targets=None,
):
    """Resolve a container-backed ``DataRef`` to a labelled :class:`xarray.DataArray`.

    Runs the four steps in order — WHERE (:func:`locate_container`), WHICH (:func:`match_output`), SLICE (:func:`select_labeled`), RECONCILE (:func:`on_node_order`, by name unless the reference asks for ``none``) — and returns the array detached from the source file. A ``sel`` entry that reads its label from a reference (``sel: {repetition: {used: {analysis: drawn, output: seed}}}``) is resolved first, against the same context, and selects by that label exactly in the SLICE step, as a label written there does, a reference of several values at each of them along its own axes (:func:`with_referenced_labels`). *node_order* is the consuming network's (:meth:`tvbo.specify.datamodel.Network.node_order`), injected so this stays network-agnostic. Without one the array is returned in its source's order, and a ``by_label`` reference raises, naming it, since that would pass for an alignment that never happened; *reconcile* False leaves the step to a caller that lays several references out on one node order itself, as a study analysis does with its arguments (:mod:`tvbo.run.analysis.execute`). The reference a ``sel`` label is read from is given no node order, since it holds labels and no nodes.

    An ``output`` naming a DataFrame-backed container as a whole returns the frame instead (:func:`as_table`). SLICE and RECONCILE do not apply to a table, so a reference that declares one of them against that shape raises rather than returning something the directive was never applied to.

    A reference to a per-subject COHORT is read per subject. ``subject`` (the reading run's own, e.g. a per-subject experiment sourcing its fitted parameters) selects that subject's shard. Without one (a study analysis) the reference means the whole cohort: the selected array of every shard, stacked along a leading ``subject`` dimension whose coordinate is the ``sub-`` entity of each shard, so the reader never sees one subject posing as the cohort. The stack keeps the attributes every subject's array gives alike (:func:`joined_attrs`), and timing records of subjects timed on different machine classes are stacked with each subject's machine named along ``subject`` (:func:`machines_apart`), and those of subjects whose own containers name each cell's machine with every cell's named along ``subject`` and the axes they name them along (:func:`with_own_machines`), and read as a gather's cells are (:func:`trim_to_cell`). ``session`` is the reading run's own session of its subject: it selects that session's shard of a subject run by session, and that session's file of a cohort member the run follows. A cohort whose subjects were run by session is not stacked (:func:`shards_by_subject`).

    A reference to a dataset ``cohort`` follows the same rule one level down, on the members' own files instead of result shards (:func:`tvbo.specify.sources.cohort.read_cohort`): *datasets* are the study's, where the cohort is declared, and *source_dir* resolves a relative ``bids_root``.

    A reference whose ``iri`` names a network (:func:`network_file`) reads ``output`` as that network delivers it, an edge layer with its declared transforms applied or a per-node quantity, and follows the cohort rule when the network itself reads per subject (:func:`tvbo.specify.sources.cohort.read_network`).

    An ``output`` under ``network.`` or ``dynamics.`` reads what the run of an experiment used, from what it wrote beside its container (:func:`output_array`), and a per-subject cohort's from beside each shard.

    An analysis reference reads a transient analysis this process computed (:func:`locate_analysis_container`) unless *transient* is False, which a reader of kept results (a report's number) passes to be refused it by name.

    *cells* names the axes an analysis maps over: a container whose cells were padded onto one grid keeps its marks along them for the analysis to trim cell by cell (:func:`trim_to_cell`), unless the reference declares a ``transform`` or a ``coordinate``, which read the array whole. *labels* reads the array for its labels alone, as a sheet's index does (:func:`tvbo.run.analysis.table_import._index_labels`), every mark kept, since no value is read. *skipped* names the axes the analysis's function skips that padding along itself (``skips_padding_along``): the marks along them are taken off, the padding left as NaN where a cell did not write, before a ``transform`` or a ``coordinate`` reads the array too.

    A reference to a target ``quantity`` reads its published side among *targets*, the study's ``targets:``, as a 0-d array (:func:`tvbo.specify.sources.quantities.published`), and is refused by name where *targets* is None, a reader not handed them.

    A *local* reference (no WHERE) raises, as it does in :func:`locate_container`; callers test :func:`is_local_ref` first and route those to the in-run resolver.
    """
    import xarray as xr

    if getattr(ref, "quantity", None) is not None:
        from tvbo.specify.sources.quantities import published

        return published(ref, targets, results_root, source_dir)

    context = dict(
        results_root=results_root,
        fallback_experiment=fallback_experiment,
        subject=subject,
        session=session,
        datasets=datasets,
        source_dir=source_dir,
        transient=transient,
        reconcile=reconcile,
        targets=targets,
    )
    ref = with_referenced_labels(ref, lambda used: resolve_dataref(used, **context))

    if getattr(ref, "cohort", None) is not None:
        from tvbo.specify.sources.cohort import read_cohort

        clashing = [w for w in ("experiment", "analysis", "iri") if getattr(ref, w, None) is not None]
        if clashing:
            raise ValueError(f"a reference names cohort {ref.cohort!r} and also `{clashing[0]}`; a reference has one WHERE.")
        sel = sel_dict(ref)
        sel.pop(SUBJECT_DIM, None)  # the members a `sel` names are the ones `read_cohort` reads
        da = select_labeled(read_cohort(ref, datasets, subject=subject, session=session, source_dir=source_dir), sel)
        return _finish(da, ref, node_order, reconcile)

    network = names_a_network(ref, source_dir)
    if network is not None:
        from tvbo.specify.sources.cohort import read_network

        sel = sel_dict(ref)
        sel.pop(SUBJECT_DIM, None)  # the members a `sel` names are the ones `read_network` reads
        da = read_network(
            ref,
            network,
            subject=subject,
            session=session,
            datasets=datasets,
            results_root=results_root,
            source_dir=source_dir,
        )
        return _finish(select_labeled(da, sel), ref, node_order, reconcile)

    where = place_named(ref, results_root, fallback_experiment)
    candidates = exp_candidates(where[1], where[2]) if where[0] == "exp" else None
    shards = shards_by_subject(*candidates) if candidates and subject is None else None
    whole = getattr(ref, "transform", None) or getattr(ref, "coordinate", None)
    if shards:
        parts, names = with_own_machines(
            [_read_one(xr, path, ref, stacking=True, skipped=skipped, labels=labels) for path in shards.values()]
        )
        machines = machines_apart([[part] for part in parts])
        da = xr.concat(
            parts, dim=SUBJECT_DIM, coords=names or "minimal", compat="override", join="outer", combine_attrs=joined_attrs
        )
        da = da.assign_coords({SUBJECT_DIM: list(shards)})
        if machines:
            da = with_cell_machines(da, machines, [{SUBJECT_DIM: at} for at in range(len(parts))])
            da = trim_to_cell(da, da.dims if labels else () if whole else cells, skipped, reads_values(ref))
        return _finish(da, ref, node_order, reconcile)

    out = _read_one(
        xr,
        container_at(where, subject, candidates, session=session, transient=transient),
        ref,
        cells=() if whole else cells,
        skipped=skipped,
        labels=labels,
    )
    if not isinstance(out, xr.DataArray):
        return out
    return _finish(out, ref, node_order, reconcile)


def _finish(da, ref, node_order=None, reconcile=True):
    """TRANSFORM then RECONCILE, the two steps a resolved array takes after it leaves its container, then the ``coordinate`` it hands over in its place where it names one (:func:`_coordinate`). RECONCILE runs when *reconcile* is set (:func:`on_node_order`) and lays out the node axes only, so a stacked cohort keeps its members in their order."""
    da = apply_transform(da, getattr(ref, "transform", None))
    if reconcile:
        da = on_node_order(da, reconcile_mode(ref), node_order, reference_text(ref))
    return _coordinate(da, ref)


def _coordinate(da, ref):
    """*da*, or the coordinate *ref*'s ``coordinate`` names, found as a ``sel`` key is (:func:`resolve_dim`), as a labelled array along the dimensions it runs along; a name *da* carries no coordinate of is refused, naming those it carries, or, for a ``cell_machine__`` name on an array that carries none of those coordinates, saying where a gather keeps them (:data:`CELL_MACHINE`)."""
    name = getattr(ref, "coordinate", None)
    if name is None:
        return da
    found = resolve_dim(da, str(name))
    machines = [c for c in da.coords if str(c).startswith(CELL_MACHINE)]
    if found not in da.coords and str(name).startswith(CELL_MACHINE) and not machines:
        raise ValueError(
            f"{reference_text(ref)}: `coordinate: {name}` names the machine each cell was timed on, which a gather names cell by cell only where its cells name more than one machine class, or some name none; the cells read named one, which the timing record's own attributes name."
        )
    if found not in da.coords:
        raise ValueError(
            f"{reference_text(ref)}: `coordinate: {name}` names no coordinate of the array, which carries {sorted(map(str, da.coords))}."
        )
    return da[found].reset_coords(drop=True)


def reads_values(ref) -> bool:
    """Whether a read of *ref* takes the values of the array it names, and not only a ``coordinate`` of it, which reads no timing and so no machine a timing record was taken on (:func:`trim_to_cell`)."""
    return getattr(ref, "coordinate", None) is None or getattr(ref, "transform", None) is not None


def _read_one(
    xr, path, ref, *, stacking=False, cells: Collection[str] = (), skipped: Collection[str] = (), labels: bool = False
):
    """WHICH and SLICE on one container: the selected array loaded and detached, its padding marks kept along *cells* and taken off along *skipped* (:func:`select_labeled`), kept along every axis for a read of its *labels* alone, the machines of its cells kept unread for a ``coordinate`` alone (:func:`reads_values`), or a whole table.

    A table cannot be stacked into a cohort, so a cohort read that meets one raises rather than returning one subject's table. The `trial` a reference's `sel` names for a ``network.`` output goes to the per-trial check (:func:`output_array`) rather than to the selection, since the network a run froze has no trial axis.
    """
    ds = xr.open_dataset(path, engine="h5netcdf")
    try:
        output = getattr(ref, "output", None)
        trial, sel = network_trial(output, sel_dict(ref))
        try:
            da = output_array(ds, path, output, trial)
        except KeyError:
            table = as_table(ds, output)
            if table is None:
                raise
            if stacking:
                raise ValueError(
                    f"reference to output {output!r} of a per-subject cohort resolves to a whole table in "
                    f"{path.name}, which cannot be stacked across subjects; name a single column in `output:`."
                ) from None
            unapplied = [name for name in ("sel", "transform") if getattr(ref, name, None)]
            if reconcile_mode(ref) == "by_label":
                unapplied.append("reconcile")
            if unapplied:
                raise ValueError(
                    f"reference to output {output!r} resolves to a whole table, and the array "
                    f"pipeline's {', '.join(unapplied)} has no meaning on one — name a single "
                    "column in `output:` to get a sliceable array, or do the slicing in the "
                    "consuming callable."
                ) from None
            return table
        da = select_labeled(da, sel, da.dims if labels else cells, skipped, reads_values(ref))
        return da.load()
    finally:
        ds.close()


def as_table(ds, output=None):
    """A container written from a ``DataFrame`` read back as that table, or ``None``.

    An analysis that returns a ``DataFrame`` is persisted as one variable per column over a single row dimension named ``<analysis>_row``, so ``output:`` naming the analysis itself has no one variable to match. That spelling means "the whole thing", and for this shape the whole thing is a table — returned with the storage prefix stripped and the written index restored, so the consumer sees the frame it wrote.

    The row dimension has to be *this* ``output``'s, which is what keeps a mistyped column name an error: any other container, and any other name, returns ``None`` and the caller's original lookup failure stands.
    """
    import pandas as pd

    dims = {d for v in ds.data_vars.values() for d in v.dims}
    if len(dims) != 1 or not ds.data_vars:
        return None
    dim = str(next(iter(dims)))
    if dim != (f"{output}_row" if output else dim) or not dim.endswith("_row"):
        return None
    if any(v.dims != (dim,) for v in ds.data_vars.values()):
        return None
    index = ds[dim].values if dim in ds.coords else None
    return pd.DataFrame({str(k).split("__", 1)[-1]: v.values for k, v in ds.data_vars.items()}, index=index)

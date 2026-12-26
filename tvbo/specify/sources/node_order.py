"""Puts the nodes of an array into the order of a network, by label."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence

from tvbo.specify.sources.containers import SUBJECT_DIM


def node_axes(da) -> list:
    """The axes of ``da`` that can carry node labels: every dimension with string coordinates, except the one a whole cohort is stacked along (:data:`SUBJECT_DIM`), whose labels are member identifiers even where they coincide with node labels."""
    return [d for d in da.dims if d != SUBJECT_DIM and d in da.coords and da.coords[d].dtype.kind in "USO"]


def reconcile_by_label(
    da,
    alias_map: Mapping[str, str],
    model_labels: Sequence[str],
    node_dims: Sequence[str] | None = None,
    what: str | None = None,
):
    """Align every labelled node axis of ``da`` (:func:`node_axes`) to the model's node order, by label.

    Each is relabelled source -> canonical through ``alias_map`` (alias-aware, so a divergent nomenclature or a hemisphere-swapped convention still matches) then restricted to ``model_labels`` in the model's order — on *both* axes of a per-edge matrix. Unlabelled axes are left untouched (assumed already in model order). Pass ``node_dims`` to restrict reconciliation to a known set of node axes (so a labelled *non-node* dimension is not mistaken for one); the default reconciles every node axis that shares a label with the model. Whether a reference is laid out at all is :func:`on_node_order`'s decision.

    An axis that already carries the model's labels in the model's order stays where it is, a label the model itself repeats included. Otherwise a model label a node axis does not carry, or carries more than once, raises a ``ValueError`` that names the labels, the axis, *what* is being reconciled and the labels the axis offers: all of them on a short axis, the nearest by spelling on a long one (:func:`tvbo.specify.elaboration.connections.labels_offered`). Labels the model does not have are left out, repeated or not. An axis that has to move beside an unlabelled one as long that is named as a node axis (:data:`~tvbo.specify.elaboration.shapes.NODE_AXES`), the other half of a per-edge matrix, raises too, since only its own half would be reordered. An empty ``model_labels``, a network with no nodes, raises naming *what*, since there is no order to lay anything out on.
    """
    from tvbo.specify.elaboration.shapes import NODE_AXES

    where = what or "an array"
    if len(model_labels) == 0:
        raise ValueError(
            f"`reconcile: by_label` on {where} lays it out on the network's node order by label, and the network has no nodes to lay it out against. "
            "Give the network its `nodes`, or drop `reconcile`."
        )
    order = [str(m) for m in model_labels]
    model_set = set(order)
    for d in node_axes(da):
        if node_dims is not None and d not in node_dims:
            continue
        mapped = [alias_map.get(str(v), str(v)) for v in da.coords[d].values]
        offered = set(mapped)
        if node_dims is None and not (model_set & offered):
            continue  # an axis sharing no label with the model is not a node axis
        if mapped == order:
            da = da.assign_coords({d: mapped})
            continue
        absent = [m for m in order if m not in offered]
        if absent:
            from tvbo.specify.elaboration.connections import labels_offered

            raise ValueError(
                f"{where}: its nodes are matched by name, and no entry along {d!r} is labelled {absent[:6]}{', ...' if len(absent) > 6 else ''}. "
                f"The axis carries {len(mapped)} label(s): {labels_offered(absent, mapped)}. `reconcile: none` reads the array in its stored order instead."
            )
        repeated = [m for m, count in Counter(mapped).items() if count > 1 and m in model_set]
        if repeated:
            raise ValueError(
                f"{where}: its nodes are matched by name, and {repeated[:6]}{', ...' if len(repeated) > 6 else ''} label more than one entry along {d!r}, so a name picks no single one. `reconcile: none` reads the array in its stored order instead."
            )
        unlabelled = [o for o in da.dims if o in NODE_AXES and o not in da.coords and da.sizes[o] == da.sizes[d]]
        if unlabelled:
            raise ValueError(
                f"{where}: its nodes are matched by name, and {d!r} names them in another order than the network while its node axis {unlabelled[0]!r} carries no labels, so only one of the two would be reordered. Label {unlabelled[0]!r} with its nodes; `reconcile: none` reads the array in its stored order instead."
            )
        position = {label: at for at, label in enumerate(mapped)}
        da = da.assign_coords({d: mapped}).isel({d: [position[m] for m in order]})
    return da


def on_node_order(da, mode: str | None, node_order: Callable[[], tuple] | None, what: str):
    """*da* laid out on its reader's nodes by name (:func:`reconcile_by_label`): the one rule every reader of a ``DataRef`` applies, *mode* being the reference's (:func:`reconcile_mode`) and *what* naming it in an error.

    *node_order* gives the reader's ``(node labels, region alias map)``, asked for only where *da* carries names to match, or is ``None`` for a reader with no nodes to lay anything out on. Unset, every axis that shares a name with the reader's nodes is laid out on them, and an unlabelled one, or one that shares none, is read as stored. ``by_label`` asks for the same and refuses a reader that gives no nodes. ``none`` reads the stored order.
    """
    by_label = mode == "by_label"
    if mode == "none" or not (by_label or node_axes(da)):
        return da
    if node_order is None:
        if not by_label:
            return da
        raise ValueError(
            f"`reconcile: by_label` on {what} lays it out on a node order by label, and nothing gave it one, so it would come back in its source's order. "
            "An experiment and its network give one to what they read, and a study analysis lays its labelled arguments out on one order between them; anywhere else, drop `reconcile`."
        )
    labels, aliases = node_order()
    if not (labels or by_label):
        return da
    return reconcile_by_label(da, aliases, labels, what=what)


def reconcile_mode(ref) -> str | None:
    """How the reference states its nodes are matched, as a plain string (``'by_label'`` / ``'none'``), or ``None`` where it leaves that to the default (:func:`on_node_order`)."""
    mode = getattr(ref, "reconcile", None)
    return None if mode is None else str(mode)

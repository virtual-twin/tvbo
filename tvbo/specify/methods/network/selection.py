"""The nodes a network keeps of those its source holds, by a declared selection or a stated count."""

import warnings
from pathlib import Path

import numpy as np

from tvbo.specify.methods._runtime import datamodel_module
from tvbo.specify.methods.network.edges import is_listed_edge, is_route
from tvbo.specify.methods.network.trials import random_seed
from tvbo.specify.records import slot_of
from tvbo.specify.sources.csv_arrays import declared_arrays


class NodeSelection:
    """The nodes a network keeps of those its source holds, by a declared selection or a stated count."""

    def _take_written_count(self) -> None:
        """Take a ``number_of_nodes`` written on this network since its resolution or its invalidation last set it, such as a ``--set`` of it, as the count it states beside its source (:meth:`_keep_stated_count`); a network neither has set yet, such as one a study constructs as written, states the count it holds, whatever is written there before its first resolution. A network that lists its nodes counts them, so a count written on it states nothing."""
        if not getattr(self, "_declares_its_nodes", False) and self.number_of_nodes != getattr(self, "_count_set", None):
            object.__setattr__(self, "_stated_count", self.number_of_nodes or None)

    def _draws_a_subset(self) -> bool:
        """Whether this network's ``node_selection`` is the random subset of its source's nodes it drew for the count it states (:meth:`_keep_stated_count`), unchanged since, so a rebuild draws it again from the seed it is then given."""
        drawn = getattr(self, "_drawn", None)
        selection = getattr(self, "node_selection", None)
        return drawn is not None and selection is drawn[0] and list(selection.keep or []) == drawn[1] and not selection.drop

    def _check_stored_node_count(self) -> None:
        """Refuse a node list whose length is not the side of a layer the companion stores for these nodes (:meth:`_stored_square_layers`).

        A sidecar that lists fewer nodes than its matrices have rows would otherwise load, and a run on it would integrate every stored node under the shorter list. A network that lists no node is not checked, and one whose nodes are placeholders (made up from a count or the one-node default) is told that it lists none.
        """
        n = len(self.nodes or [])
        if not n:
            return
        for name, side in self._stored_square_layers():
            if side != n:
                listed = (
                    f"lists no node of its own ({n} placeholder node(s))"
                    if getattr(self, "_placeholder_nodes", False)
                    else f"lists {n} node(s)"
                )
                held = (
                    " Its `node_selection` is marked applied, so the stored layers have to be the selected ones already: `save` writes them."
                    if getattr(getattr(self, "node_selection", None), "applied", None)
                    else ""
                )
                raise ValueError(
                    f"This network {listed} and its companion {Path(self._store._path).name} stores the layer {name!r} as {side} x {side}. A node list and the layers it indexes have one length; to take some of a stored network's nodes, declare `node_selection`.{held}"
                )

    def _keep_stated_count(self) -> None:
        """Take the ``number_of_nodes`` this network states beside its source as the number of the source's nodes it keeps.

        All of them when the count is the source's, or states none. A random subset of that many when it is smaller, drawn here from the ``execution.random_seed`` of the experiment building the network (:func:`drawing_from`), and kept as the ``node_selection`` that names the drawn nodes, so a save lists their labels and its reload keeps the same nodes. A rebuild draws again (:meth:`_draws_a_subset`), from the count and the seed it is given then, so a ``--set`` of either draws the subset it names. A larger count is refused, naming both. Beside a ``node_selection`` the network declares, or a drawn one changed since, nothing is drawn: the selection names the nodes itself.
        """
        selection, count = getattr(self, "node_selection", None), getattr(self, "_stated_count", None)
        if (selection is None and count is None) or (selection is not None and not self._draws_a_subset()):
            return
        carried = [str(label) for label in self.node_labels]
        count = count or len(carried)
        if count > len(carried):
            raise ValueError(
                f"This network states `number_of_nodes: {count}`, and {self._source_spelling()} has {len(carried)} nodes. Beside a source a count is the number of its nodes the network keeps, so it can be at most {len(carried)}."
            )
        keep = None
        if count < len(carried):
            drawn = np.sort(np.random.default_rng(random_seed()).choice(len(carried), size=count, replace=False))
            keep = [carried[i] for i in drawn]
        self.node_selection = datamodel_module().NodeSelection(keep=keep) if keep else None
        object.__setattr__(self, "_drawn", (self.node_selection, keep) if keep else None)

    def _check_kept_count(self) -> None:
        """Refuse a ``number_of_nodes`` this network states beside its source when its ``node_selection`` keeps another number of the source's nodes, naming both: beside a source each is the number of the source's nodes the network keeps."""
        count = getattr(self, "_stated_count", None)
        if count is None or count == self.number_of_nodes:
            return
        held = getattr(self, "_selected_from", None)
        of = f" of the {held[1]} nodes" if held else ""
        raise ValueError(
            f"This network states `number_of_nodes: {count}`, and its `node_selection` keeps {self.number_of_nodes}{of} of {self._source_spelling()}. Beside a source both are the number of its nodes the network keeps, so they agree: state {self.number_of_nodes}, or leave the count out."
        )

    def _labels_beside_applied_selection(self) -> list[str] | None:
        """The labels of the nodes this record lists beside a ``node_selection`` it marks applied, which are the nodes the resolution that wrote it kept; ``None`` without such a selection or beside placeholder nodes."""
        selection = getattr(self, "node_selection", None)
        if selection is None or not selection.applied or not self.nodes or getattr(self, "_placeholder_nodes", False):
            return None
        return [str(label) for label in self.node_labels]

    def _companion_holds_dropped_nodes(self) -> bool:
        """Whether this record marks its ``node_selection`` applied beside a ``data_file`` companion that stores layers over more nodes than it lists: a dumped record naming the companion it was selected from, whose own nodes are then read again (:meth:`_resolve_from_data_file`) and selected from."""
        selection = getattr(self, "node_selection", None)
        if selection is None or not selection.applied or not getattr(self, "data_file", None):
            return False
        n = len(self.nodes or [])
        return any(side > n for _, side in self._stored_square_layers())

    def _carried_names(self, labels, carried: list[str]) -> list:
        """Each of *labels* as the label of the node it names among *carried*: itself when a node carries it, else the node it names through :meth:`region_alias_map`, as a ``by_label`` reconciliation matches it, else ``None``."""
        known = set(carried)
        aliases = self.region_alias_map() if any(label not in known for label in labels) else {}
        return [label if label in known else aliases.get(label) for label in labels]

    def _selected_positions(self, selection, carried: list[str]) -> list[int]:
        """The positions among *carried*, this network's node labels in order, of the nodes *selection* keeps.

        A label is matched as :meth:`_carried_names` matches it. Raises for a selection that states both or neither of ``keep`` and ``drop``, a label that names no node (with the labels the network carries, or the nearest ones on a large network), a label listed twice or naming several nodes, and a selection that leaves no node.
        """
        from collections import Counter

        from tvbo.specify.elaboration.connections import labels_offered

        keep, drop = [str(k) for k in selection.keep or []], [str(k) for k in selection.drop or []]
        if bool(keep) == bool(drop):
            stated = "both `keep` and `drop`" if keep else "neither `keep` nor `drop`"
            raise ValueError(f"`node_selection` states {stated}; a selection names the nodes to keep or the nodes to drop.")
        slot, listed = ("keep", keep) if keep else ("drop", drop)
        named = self._carried_names(listed, carried)
        unknown = [label for label, node in zip(listed, named, strict=True) if node is None]
        if unknown:
            raise ValueError(
                f"`node_selection.{slot}` names {unknown}, which this network does not carry. It carries {len(carried)} node(s): {labels_offered(unknown, carried)}."
            )
        times_named, times_carried = Counter(named), Counter(carried)
        repeated = sorted({label for label, node in zip(listed, named, strict=True) if times_named[node] > 1})
        if repeated:
            raise ValueError(f"`node_selection.{slot}` lists {repeated} more than once.")
        shared = sorted(node for node in named if times_carried[node] > 1)
        if shared:
            raise ValueError(
                f"`node_selection.{slot}` names {shared}, a label several nodes of this network carry, so it selects no one node."
            )
        chosen = set(named)
        positions = [i for i, label in enumerate(carried) if (label in chosen) == bool(keep)]
        if not positions:
            raise ValueError(f"`node_selection` leaves no node of the {len(carried)} this network carries.")
        return positions

    def _apply_node_selection(self, generated: bool = False, recorded: list[str] | None = None) -> None:
        """Restrict this network to the nodes its ``node_selection`` keeps, once (``NodeSelection``).

        Runs after the source has delivered nodes and arrays and before a declared node, a template, a transform or a reference reads them, so everything downstream sees the selected network only; nothing has been read through ``used:`` or computed by a ``producer:`` yet, since both are read on first access. The kept nodes stay in their order and are renumbered from 0 on copies, so node and edge objects a caller passed in keep their own numbering; an edge listed between two nodes is renumbered with them and goes when either of its nodes goes; every resident edge matrix, edge-parameter matrix and ``nodes/<name>`` array is cut to the kept nodes, but an array the network declares as a network parameter (a vocabulary, :func:`~tvbo.specify.sources.csv_arrays.declared_arrays`), and the companion store is read through :class:`~tvbo.specify.sources.companion_store.NodeSelectedStore` from here on.

        The selection is then marked ``applied`` and stays on the record, so a save, a kit or a dump states how the network was derived. One that arrives marked ``applied`` beside nodes that are already the selected ones (a save, a kit) selects nothing again; beside a source that delivers the nodes it drops (a dumped record naming the unselected companion, a curated network, an atlas) it is applied again by label, and the nodes it then keeps have to be *recorded*, the ones the record lists: a record that lists a node the selection leaves out is refused as marked ``applied`` by hand, and any other difference as written from a source that has changed since. On a graph *generated* by this resolution it is refused: a generator builds as many nodes as ``number_of_nodes`` states, which after a selection is the kept count, so the graph that was selected from cannot be built again. Refused, beside what :meth:`_selected_positions` refuses: a network carrying a mesh or a route to another network, whose arrays run over more than these nodes, and a node declared by label that the selection drops.
        """
        selection = getattr(self, "node_selection", None)
        if selection is None:
            return
        carried = [str(label) for label in self.node_labels]
        if selection.applied and generated:
            raise ValueError(
                f"`node_selection` is marked applied on a generated graph. The graph is generated again on load with `number_of_nodes` ({self.number_of_nodes}), the count the selection kept, so the graph it selected from cannot be built again. `Network.save` writes the selected network with its arrays; a dumped record of a selected generated graph does not load back."
            )
        if selection.applied:
            listed = [str(label) for label in [*(selection.keep or []), *(selection.drop or [])]]
            named = self._carried_names(listed, carried)
            present = {node for node in named if node is not None}
            if (None not in named and present == set(carried)) if selection.keep else not present:
                self._check_recorded_nodes(recorded)
                return
        if not carried:
            raise ValueError("`node_selection` is declared on a network that carries no node to select from.")
        positions = self._selected_positions(selection, carried)
        resident, store = self._resident(), getattr(self, "_store", None)
        routed = [str(slot_of(edge, "label")) for edge in self.edges or [] if is_route(edge)]
        if routed:
            raise ValueError(
                f"`node_selection` cannot restrict a network with a route to another network ({routed[0]!r}): its matrix runs over that network's nodes as well."
            )
        if getattr(self, "mesh", None) is not None or any(key.startswith("mesh/") for key in [*resident, *self._lazy_paths()]):
            raise ValueError(
                "`node_selection` cannot restrict a network that carries a mesh: its vertices and faces are not per-node arrays."
            )
        dropped = {carried[i] for i in set(range(len(carried))) - set(positions)}
        declared = [
            spec["label"] for spec in getattr(self, "_declared_node_specs", None) or [] if str(spec["label"]) in dropped
        ]
        if declared:
            raise ValueError(
                f"Nodes {declared} are declared by label and dropped by `node_selection`; a node that is left out takes no declaration."
            )
        import copy

        from tvbo.specify.sources.companion_store import NodeSelectedStore, select_edge_nodes, select_node_entries

        nodes, edges, n = list(self.nodes), list(self.edges or []), len(carried)
        undo = {"nodes": nodes, "edges": edges, "number_of_nodes": self.number_of_nodes}
        was_at, now_at = self.node_index_map(), {old: new for new, old in enumerate(positions)}
        kept_edges = []
        for edge in edges:
            if is_listed_edge(edge) and edge.source is not None and edge.target is not None:
                ends = [now_at.get(was_at.get(end, end)) for end in (edge.source, edge.target)]
                if None in ends:
                    continue
                edge = copy.copy(edge)
                edge.source, edge.target = ends
            kept_edges.append(edge)
        kept_nodes = [copy.copy(nodes[old]) for old in positions]
        for new, node in enumerate(kept_nodes):
            node.id = new
        self.nodes, self.edges, self.number_of_nodes = kept_nodes, kept_edges, len(positions)
        whole = {path for path, (scope, _) in declared_arrays(self).items() if scope == "network"}
        for key in list(resident):
            if key.startswith("edges/"):
                resident[key] = select_edge_nodes(resident[key], positions, n, f"the array `{key}`")
            elif key not in whole:
                resident[key] = select_node_entries(resident[key], positions, n, f"the array `{key}`")
        if store is not None:
            self._store = NodeSelectedStore(store, positions, n)
        selection.applied = True
        warnings.warn(f"{self._display_name()}: keeps {len(positions)} of its {n} nodes.", stacklevel=2)
        object.__setattr__(self, "_node_selection_undo", undo)
        object.__setattr__(self, "_selected_from", (positions, n))
        self._check_recorded_nodes(recorded, dropped)

    def _check_recorded_nodes(self, recorded: list[str] | None, left_out=frozenset()) -> None:
        """Refuse a selection marked applied whose kept nodes are not the *recorded* ones the record lists; nothing to check when it lists none. A record that lists a node the selection leaves out (*left_out*) holds no node to apply it to: ``applied`` set by hand, or a selection changed on a network read from a saved selection. Any other difference means the source has changed since the record was written. Either is named."""
        kept = [str(label) for label in self.node_labels]
        if recorded is None or kept == recorded:
            return
        listed_left_out = [label for label in recorded if label in left_out]
        if listed_left_out:
            raise ValueError(
                f"`node_selection` is marked applied, and this record lists {listed_left_out[:6]}, which the selection leaves out. The nodes listed beside `applied: true` are the selected ones, so the selection cannot be changed on them: a recipe leaves `applied` unset, and a saved selected network is selected again from its source network."
            )
        lost, gained = [k for k in recorded if k not in kept], [k for k in kept if k not in recorded]
        raise ValueError(
            f"`node_selection` is marked applied beside the {len(recorded)} node(s) this record lists, and applied to what its source delivers now it keeps {len(kept)}: {len(lost)} listed and no longer given {lost[:6]}, {len(gained)} given and not listed {gained[:6]}. The record was written from a source that has changed since."
        )

    def _undo_node_selection(self) -> None:
        """Put back the node and edge lists a selection applied on this object replaced, and mark it unapplied. A network that was loaded with its selection already applied holds nothing to put back and is left as it is."""
        undo = getattr(self, "_node_selection_undo", None)
        if undo is None:
            return
        self.nodes, self.edges, self.number_of_nodes = undo["nodes"], undo["edges"], undo["number_of_nodes"]
        if getattr(self, "node_selection", None) is not None:
            self.node_selection.applied = None
        object.__setattr__(self, "_node_selection_undo", None)
        object.__setattr__(self, "_selected_from", None)

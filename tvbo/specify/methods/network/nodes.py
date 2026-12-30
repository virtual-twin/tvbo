"""The nodes a network lists or declares by a template, by label, with their parameters, positions and hemispheres."""

import math
import numbers
import warnings
from pathlib import Path

import numpy as np

from tvbo.specify.elaboration.nodes import label_or_id
from tvbo.specify.methods._runtime import datamodel_module
from tvbo.specify.records import is_unset, normalize_params, slot_of, to_dict
from tvbo.specify.sources.csv_arrays import declared_arrays, named_entries


def same_node_data(a, b) -> bool:
    """Whether two values of a node record (:meth:`NetworkMethods._node_record`) agree: numbers to a relative 1e-9, so a record frozen on one machine equals its rebuild on another whose math library rounds the last bit differently, and everything else exactly."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_node_data(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(map(same_node_data, a, b))
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return math.isclose(a, b, rel_tol=1e-9) or (math.isnan(a) and math.isnan(b))
    return bool(np.all(a == b))


def _merge_partial_node(node, spec: dict, *, override: bool) -> None:
    """Merge the partial node *spec* into the materialised *node*.

    The spec is constructed first, so every value is the typed object the datamodel builds, never its raw mapping, and each call builds its own, so no two nodes share one. A ``subnetwork`` is the exception: it stays a copy of its mapping, which :meth:`Network._resolve_subnetworks` builds into a tvbo ``Network``. Keyed collections (``parameters``, ``state``, ``events``) merge key by key and other fields as a whole. *override* says which spec it is: a node declared by label is constructed as a ``Node`` and replaces a value the node holds, and a template is constructed as a ``NodeTemplate``, which refuses a per-node slot, and yields to it.
    """
    import copy

    fields = {k: v for k, v in spec.items() if k != "subnetwork"}
    partial = datamodel_module().Node(**{**fields, "id": node.id}) if override else datamodel_module().NodeTemplate(**fields)
    for field in (k for k in spec if k not in ("id", "label")):
        current = getattr(node, field, None)
        value = spec[field] if field == "subnetwork" else getattr(partial, field)
        if field != "subnetwork" and isinstance(value, dict) and isinstance(current, dict):
            current.update(value if override else {k: v for k, v in value.items() if k not in current})
        elif override or is_unset(current):
            setattr(node, field, copy.deepcopy(value) if field == "subnetwork" else value)


def generated_positions(positions, n_nodes: int) -> list:
    """The ``Coordinate`` of each of *n_nodes* generated nodes, from a graph builder's ``node_positions``: an ``(n_nodes, 2)`` or ``(n_nodes, 3)`` array in the network's ``distance_unit``, row ``i`` the position of the node whose weights are row ``i``. A 2-D position lies at ``z`` = 0, so every reader of ``Node.position`` (:meth:`Network.node_positions`, :meth:`Network.get_centers`, the companion's ``nodes/coordinates``) finds three numbers. Any other number of rows or columns is refused, naming ``node_positions``."""
    arr = np.asarray(positions, dtype=float)
    if arr.shape[:1] != (n_nodes,):
        raise ValueError(
            f"graph_generator returned node_positions of shape {arr.shape} for a {n_nodes}-node weight matrix; one position per node is required."
        )
    if arr.shape[1:] not in ((2,), (3,)):
        raise ValueError(
            f"graph_generator returned node_positions of shape {arr.shape}; each position is (x, y) or (x, y, z), 2 or 3 columns."
        )
    xyz = arr if arr.shape[1] == 3 else np.column_stack([arr, np.zeros(n_nodes)])
    return [datamodel_module().Coordinate(x=float(x), y=float(y), z=float(z)) for x, y, z in xyz]


class NodeList:
    """The nodes of a network in order, with what each declares."""

    @property
    def number_of_regions(self) -> int:
        """Deprecated alias for number_of_nodes."""
        return self.number_of_nodes

    @number_of_regions.setter
    def number_of_regions(self, value: int) -> None:
        """Set `number_of_nodes` through the deprecated `number_of_regions` alias."""
        self.number_of_nodes = value

    def _one_placeholder_node(self) -> None:
        """Make this network, which lists no node and states no count, the one-node network a run can still use, its node a placeholder."""
        self.number_of_nodes = 1
        self.nodes = [datamodel_module().Node(id=0, label="node_0")]
        object.__setattr__(self, "_placeholder_nodes", True)
        object.__setattr__(self, "_count_set", 1)

    def _nodes_declared_by_label(self) -> bool:
        """Whether the ``nodes`` list is keyed by ``label`` rather than being the graph.

        A node list is keyed either by ``id``, when the list *is* the graph, or by ``label``, when it attaches values to the nodes the network's data materialises (a ``bids_dir``, ``data_file``, ``iri``, parcellation or graph generator). A label-keyed list names no index, so a per-region value cannot land on another region when the data's node order changes. Such a node carries the unassigned id the dialect gives it so the record constructs. Mixing the two keys, a node with neither, and a label named twice are errors.
        """
        from tvbo.specify.datamodel.dialect import UNASSIGNED_NODE_ID

        nodes = self.nodes or []
        unassigned = [node.id in (None, UNASSIGNED_NODE_ID) for node in nodes]
        if not any(unassigned):
            return False
        if not all(unassigned):
            raise ValueError("A network's `nodes` are keyed either all by `id` or all by `label`; this list mixes the two.")
        labels = [node.label for node in nodes]
        if not all(labels):
            raise ValueError(
                "A node declared without an `id` is matched to the network's nodes by its `label`, so it must carry one."
            )
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        if repeated:
            raise ValueError(f"Nodes {repeated} are declared more than once.")
        return True

    def _take_declared_nodes(self) -> list[dict]:
        """The nodes declared by ``label``, taken off the record for `_apply_declared_nodes` to attach to the nodes the network's data materialises; an id-keyed list is the graph, so nothing is taken. A record read as written keeps the declaration as its nodes until it is settled."""
        if not self._nodes_declared_by_label():
            return []
        specs = [to_dict(node) for node in self.nodes]
        self.nodes = []
        return specs

    def _stash_declared_nodes(self) -> None:
        """Take the nodes declared by ``label`` off the record and hold them for `_apply_declared_nodes`; a no-op where none is declared so."""
        declared = self._take_declared_nodes()
        if declared:
            object.__setattr__(self, "_declared_node_specs", declared)

    def _sync_node_count(self) -> None:
        """``number_of_nodes`` is the length of the nodes list where the network lists its nodes; a count alone, or beside nodes declared by ``label``, makes up that many placeholder nodes, which a source or a graph generator may name and the declared nodes are then applied to."""
        placeholder = False
        if self.nodes and not self._nodes_declared_by_label():
            n_nodes = len(self.nodes)
            if self.number_of_nodes and self.number_of_nodes != n_nodes:
                warnings.warn(
                    f"number_of_nodes={self.number_of_nodes} doesn't match len(nodes)={n_nodes}. Using {n_nodes} from nodes list.",
                    stacklevel=3,
                )
            if self.number_of_nodes != n_nodes:
                self.number_of_nodes = n_nodes
        elif self.number_of_nodes:
            self._stash_declared_nodes()
            self.nodes = [datamodel_module().Node(id=i, label=f"node_{i}") for i in range(self.number_of_nodes)]
            placeholder = True
        object.__setattr__(self, "_placeholder_nodes", placeholder)

    def _node_record(self) -> list[tuple]:
        """Each node's label, position and parameter values: the node data every realisation per trial shares (:meth:`trial_realisations`)."""
        return [
            (
                node.label,
                None if node.position is None else (node.position.x, node.position.y, getattr(node.position, "z", None)),
                {str(k): getattr(p, "value", p) for k, p in normalize_params(node.parameters).items()},
            )
            for node in self.nodes or []
        ]

    def _listed_labels(self) -> list[tuple] | None:
        """The ``(label, id)`` of each node this network lists itself, each with an ``id``, before a source delivers its own, the label ``None`` where the node states none; ``None`` when it lists none (placeholders made up from a count, or no node at all)."""
        if not getattr(self, "_declares_its_nodes", False) or getattr(self, "_placeholder_nodes", False) or not self.nodes:
            return None
        return [(node.label, node.id) for node in self.nodes]

    def _source_spelling(self) -> str:
        """The source of this network's nodes as a message names it: the slot it names, as the recipe spells it, else the curated network of its parcellation."""
        return self._named_source() or "the curated network of its `parcellation`"

    def _display_name(self) -> str:
        """The name a message gives this network: its ``label``, else its atlas's name, else the source it names."""
        atlas = getattr(getattr(self, "parcellation", None), "atlas", None)
        return str(getattr(self, "label", None) or getattr(atlas, "name", None) or self._named_source() or "This network")

    def _check_listed_nodes(self, listed: list[tuple] | None) -> None:
        """Refuse a node list, each node with an ``id``, that this network wrote beside the source it read (:meth:`_listed_labels`), unless it is the nodes the network holds now: the source's, or the ones its ``node_selection`` keeps. Named with both counts and the first node that differs, by its label, or by its id where it states no label. A list keyed by label sets values on the source's nodes instead and is not checked here."""
        kept = [str(label) for label in self.node_labels]
        if listed is None or [label_or_id(*node) for node in listed] == kept:
            return
        at = next(
            (i for i, (node, theirs) in enumerate(zip(listed, kept, strict=False)) if label_or_id(*node) != theirs), None
        )
        differs = ""
        if at is not None:
            label, node_id = listed[at]
            mine = f"{str(label)!r}" if label is not None else f"the node with id {node_id} and no label"
            differs = f"; node {at} is {mine} in the list and {kept[at]!r} in the source"
        raise ValueError(
            f"This network lists {len(listed)} node(s) beside {self._source_spelling()}, which gives {len(kept)}{differs}. A node list beside a source has to be the source's nodes, or the ones its `node_selection` keeps; to set values on some of the source's nodes, key them by label."
        )

    def _attach_node_attributes(self, bids_dir) -> None:
        """Attach per-node attributes from ``*_desc-regionSize.tsv`` sidecars as Node parameters, keyed by label.

        Every column beyond ``label`` becomes a node parameter of that name — so a symbolic weight transform can reference it (e.g. ``W / roi_size`` to normalise each target region by its size). Silent when no such sidecar or no matching labels.
        """
        import csv

        nodes = self.nodes or []
        by_label = {str(getattr(n, "label", "")): n for n in nodes}
        for f in sorted(Path(bids_dir).glob("*_desc-regionSize.tsv")):
            with open(f) as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                cols = [c for c in (reader.fieldnames or []) if c != "label"]
                for row in reader:
                    node = by_label.get(row.get("label", ""))
                    if node is None:
                        continue
                    if node.parameters is None:
                        node.parameters = {}
                    for c in cols:
                        try:
                            node.parameters[c] = datamodel_module().Parameter(name=c, value=float(row[c]))
                        except (TypeError, ValueError):
                            pass

    def _template_parameters(self) -> dict:
        """The parameters of this network's ``node_template``, which is made when the network has none."""
        if self.node_template is None:
            self.node_template = datamodel_module().NodeTemplate()
        if self.node_template.parameters is None:
            self.node_template.parameters = {}
        return self.node_template.parameters

    def _declare_hemispheres(self) -> None:
        """Declare each node's hemisphere, from the entity of its atlas's terminology its label names, among that entity's ``alternateName`` entries as well: the categorical ``hemisphere`` on ``node_template``, whose codes ``nodes/hemisphere`` holds, into the vocabulary ``hemispheres``, the hemispheres a terminology entity can have (``left``, ``right``, ``both``). Nothing is declared when a node names no entity with a hemisphere, or when the network has a parameter ``hemisphere`` or ``hemispheres`` already."""
        from tvbo.specify.datamodel.pydantic import Hemisphere

        template = self.node_template.parameters if self.node_template is not None else None
        if "hemispheres" in self.parameters or "hemisphere" in (template or {}):
            return
        named = {}
        for key, entity in self._atlas_terminology_entities().items():
            for name in [getattr(entity, "name", None) or key, *(getattr(entity, "alternateName", None) or [])]:
                named.setdefault(str(name), getattr(entity, "hemisphere", None))
        sides = [named.get(str(label)) for label in self.node_labels]
        if not sides or None in sides:
            return
        vocabulary = [side.value for side in Hemisphere]
        self.set_array("nodes/hemisphere", np.array([vocabulary.index(str(side)) for side in sides], dtype="int32"))
        self.parameters["hemispheres"] = datamodel_module().Parameter(
            name="hemispheres", value=vocabulary, description="The hemispheres a region of the atlas lies in."
        )
        self._template_parameters()["hemisphere"] = datamodel_module().Parameter(
            name="hemisphere",
            measure="nodes/hemisphere",
            levels="hemispheres",
            description="The hemisphere the region lies in, as its atlas's terminology gives it.",
        )

    def _check_levels(self) -> None:
        """Refuse a parameter whose ``levels`` names no network parameter, naming both, since its values are codes into nothing, and then each ``parent`` that gives the entries of its vocabulary no parents (:meth:`_check_parents`)."""
        for param in self._categorical_parameters():
            levels = getattr(param, "levels", None)
            if levels and levels not in (self.parameters or {}):
                raise ValueError(
                    f"The parameter {param.name!r} gives its values as codes into the vocabulary {levels!r} (`levels`), and the network has no parameter {levels!r}. A vocabulary is a network parameter whose `value` or `measure` lists its entries."
                )
        self._check_parents()

    def check_node_parameters(self) -> None:
        """Refuse an array declared per node whose length is not the node count, and a vocabulary whose ``parent`` or codes do not fit it."""
        self._check_per_node_lengths()
        self._check_parents()

    def _check_parents(self) -> None:
        """Refuse a vocabulary's ``parent`` that names no network parameter with ``levels``, or whose codes are not one per entry of the vocabulary, each ``-1`` or an entry of the vocabulary their ``levels`` names, naming the parameters, the counts and the codes outside, and a code that is no finite number with the entry it is given to. Entries listed by an array the network does not hold are left to whatever reads them; a network is checked when it is resolved and when it is saved."""
        params = self.parameters or {}
        for vocabulary in self._categorical_parameters():
            if not getattr(vocabulary, "parent", None):
                continue
            codes = params.get(vocabulary.parent)
            if codes is None or not getattr(codes, "levels", None):
                raise ValueError(
                    f"The vocabulary {vocabulary.name!r} names {vocabulary.parent!r} as the parameter giving its entries their parents (`parent`), and the network has no parameter {vocabulary.parent!r} with `levels`, the vocabulary those parents are entries of."
                )
            entries, given, parents = (self._entries(param) for param in (vocabulary, codes, params[codes.levels]))
            if entries is None or given is None or parents is None:
                continue
            if len(given) != len(entries):
                raise ValueError(
                    f"The parameter {codes.name!r} gives {len(given)} parents to the {len(entries)} entries of the vocabulary {vocabulary.name!r} (`parent`); it holds one code per entry, -1 for an entry with no parent."
                )
            for i, code in enumerate(given):
                if not isinstance(code, numbers.Real) or not np.isfinite(code):
                    entry = entries[i].decode() if isinstance(entries[i], bytes) else str(entries[i])
                    value = code.item() if isinstance(code, np.generic) else code
                    raise ValueError(
                        f"The parameter {codes.name!r} gives the entry {entry!r} ({i}) of the vocabulary {vocabulary.name!r} the parent {value!r}, which is no code; a parent is a code from 0 to {len(parents) - 1}, or -1 for none."
                    )
            outside = sorted({float(code) for code in given if code != int(code) or not -1 <= code < len(parents)})
            if outside:
                raise ValueError(
                    f"The parameter {codes.name!r} holds the codes {outside}, which name no entry of the {len(parents)} of its vocabulary {codes.levels!r}; a parent is a code from 0 to {len(parents) - 1}, or -1 for none."
                )

    def _categorical_parameters(self) -> list:
        """The network's parameters and its ``node_template``'s, where ``levels`` and ``parent`` are declared."""
        template = self.node_template.parameters if self.node_template is not None else None
        return [param for _, param in [*named_entries(self.parameters), *named_entries(template)]]

    def _entries(self, param) -> list | None:
        """The entries of the network parameter *param*: its ``value`` when that is a list, else the array its ``measure`` names, ``None`` when the network holds no such array."""
        value = getattr(param, "value", None)
        if isinstance(value, (list, tuple, np.ndarray)):
            return list(value)
        held = self.array(param.measure) if getattr(param, "measure", None) else None
        return None if held is None else list(np.asarray(held))

    def _check_per_node_lengths(self) -> None:
        """Refuse an array declared on ``node_template`` (:func:`~tvbo.specify.sources.csv_arrays.declared_arrays`) whose length, from the array in hand or the companion's header, is not the node count, naming the array, its length and the count. Node ``i`` takes its entry ``i``, so an array of another length gives some node another's value or none. An array the network declares on itself, such as a vocabulary, runs over no nodes and has no length rule, and a declared array the network does not hold is left to whatever reads it."""
        n = len(self.nodes or [])
        for path, (scope, param) in declared_arrays(self).items():
            if scope != "node":
                continue
            try:
                shape = self.matrix_info(path).shape
            except (KeyError, OSError):
                continue
            if not shape or shape[0] != n:
                raise ValueError(
                    f"The array {path}, which `node_template` declares as `{param.name}`, holds {shape[0] if shape else 0} values, and the network has {n} nodes. An array on `node_template` gives node i its entry i, so it has one entry per node; declare it as a network parameter if it does not run over the nodes."
                )

    # Multi-scale resolution                                               #
    def _apply_declared_nodes(self) -> None:
        """Apply the nodes declared by ``label``, as `_take_declared_nodes` took them off the record, to the nodes this network materialised.

        The declaration is constructed as a ``Node`` first, so every value is the typed object the datamodel builds. Its collections (``parameters``, ``state``, ``events``) then update the materialised node's own in place, so a value the data already attached (a region size) survives beside the declared ones, and its other fields replace the node's. The node keeps the ``id`` its data gave it. A declared label the network does not carry raises, naming the labels it does carry, rather than being dropped.
        """
        specs = getattr(self, "_declared_node_specs", None)
        if not specs:
            return
        by_label = {str(node.label): node for node in self.nodes or []}
        unknown = [spec["label"] for spec in specs if spec["label"] not in by_label]
        if unknown:
            carried = ", ".join(list(by_label)[:6]) + (", ..." if len(by_label) > 6 else "")
            raise ValueError(
                f"Nodes {unknown} are declared by label, but this network materialised no node so labelled; "
                f"it carries {len(by_label)} node(s): {carried or 'none'}."
            )
        for spec in specs:
            _merge_partial_node(by_label[spec["label"]], spec, override=True)

    def _expand_node_template(self) -> None:
        """Apply ``node_template`` to every materialized node.

        The template is a ``NodeTemplate``, merged into each node by :func:`_merge_partial_node` with the node's own values winning: a keyed collection (``parameters``, ``state``, ``events``) receives each template key the node does not declare, and any other field (``subnetwork``, ``dynamics`` …) is filled only where the node leaves it unset, so heterogeneous variants can override individual regions. A parameter that names its array by ``measure`` is not merged: its array runs over the nodes, node ``i`` taking entry ``i``, and is read as ``network.nodes.<name>``, not copied onto each node. A no-op when no template was authored.
        """
        if self.node_template is None or not self.nodes:
            return
        spec = to_dict(self.node_template)
        sub = self.node_template.subnetwork
        if sub is not None and sub._holds_arrays() and sub._named_source() is None:
            spec["subnetwork"] = sub  # built in Python: no record rebuilds the arrays it holds
        if spec.get("parameters"):
            kept = [(name, p) for name, p in named_entries(spec["parameters"]) if not (slot_of(p, "measure"))]
            spec = {**spec, "parameters": dict(kept) if isinstance(spec["parameters"], dict) else [p for _, p in kept]}
        for node in self.nodes:
            _merge_partial_node(node, spec, override=False)

    def node_index_map(self) -> dict[int, int]:
        """``{Node.id: row/column index}`` for the connectome matrices.

        ``Node.id`` is a *unique identifier* (``dcterms:identifier``), not a position: a network may declare ``[{id: 0}, {id: 2}]`` and its edges then address nodes by those ids, while the matrices are indexed by declaration order. Matrix-only networks (no ``nodes``) address rows directly, so the map is the identity there.
        """
        return {(i if getattr(nd, "id", None) is None else int(nd.id)): i for i, nd in enumerate(self.nodes or [])}

    @property
    def node_parameter_vectors(self) -> dict[str, np.ndarray]:
        """Per-node parameters as ``{name: (n_nodes,) array}``, in declared node order; a parameter whose value on each node is a vector of ``k`` numbers, such as the ``orientation`` `from_tvb` stores, is an ``(n_nodes, k)`` array.

        Only parameters that *every* node declares are returned (a partial vector has no well-defined value for the gaps). Consumed by symbolic weight/length transforms, which expose each as an ``(n, 1)`` column so an expression like ``W / roi_size`` normalises per target region.
        """
        nodes = self.nodes or []
        if not nodes:
            return {}
        names = set.intersection(*[set((getattr(nd, "parameters", None) or {}).keys()) for nd in nodes])
        out: dict[str, np.ndarray] = {}
        for name in names:
            vals = [getattr(nd.parameters[name], "value", None) for nd in nodes]
            if all(v is not None for v in vals):
                out[str(name)] = np.asarray(vals, dtype=np.float64)
        return out

    def node_positions(self) -> np.ndarray:
        """Node coordinates as an ``(n_nodes, 3)`` array, in declared node order.

        A missing ``z`` defaults to 0; a node with no position at all raises, since a partial coordinate matrix (a mesh, a distance calc) is silently wrong rather than merely incomplete. Use ``_get_node_position`` for a tolerant per-node lookup.
        """
        out = []
        for node in self.nodes or []:
            pos = getattr(node, "position", None)
            if pos is None:
                raise ValueError(
                    f"node {getattr(node, 'id', '?')!r} has no position; a full (n_nodes, 3) coordinate array cannot be built."
                )
            out.append([pos.x, pos.y, getattr(pos, "z", 0.0) or 0.0])
        return np.asarray(out, dtype=float)

    def _get_node_position(self, node_id: int) -> tuple[float, float, float] | None:
        """Get (x, y, z) position for a node by ID."""
        if not self.nodes:
            return None
        for node in self.nodes:
            if getattr(node, "id", None) == node_id:
                pos = getattr(node, "position", None)
                if pos is not None:
                    x = getattr(pos, "x", None)
                    y = getattr(pos, "y", None)
                    z = getattr(pos, "z", 0.0)  # default z=0 if not specified
                    if x is not None and y is not None:
                        return (float(x), float(y), float(z) if z else 0.0)
        return None

    @property
    def node_labels(self) -> list[str]:
        """Node labels derived from nodes: each node's label, or ``node_<id>``, `graph`'s name for it, where the node declares none.

        Returns:
        -------
        list of str
            Labels for each node in the network

        Examples:
        --------
        ```python
        net = Network.from_matrix(weights, lengths, labels=["A", "B", "C"])
        print(net.node_labels)  # ['A', 'B', 'C']
        ```
        """
        if not self.nodes:
            return []
        return [label_or_id(n.label, n.id) for n in self.nodes]  # type: ignore[union-attr]

    def node_order(self) -> tuple[list[str], dict[str, str]]:
        """This network's node labels in its own order with every alias that names one of them (:meth:`region_alias_map`): what a sourced array is laid out on by name (:func:`tvbo.specify.sources.node_order.on_node_order`)."""
        return self.node_labels, self.region_alias_map()

    @property
    def labels(self) -> dict[str, int]:
        """Each node's label (:attr:`node_labels`) with its id, read from the network's own record, so no atlas file is needed.

        A network whose record numbers its nodes by its atlas's lookup labels, as the curated Desikan-Killiany, Destrieux and Yeo17 networks do, gives each region's lookup label.

        Returns:
        -------
        dict of str to int
            Mapping from node labels to node ids

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        labels = sc.labels
        print(f"Number of labeled regions: {len(labels)}")
        ```
        """
        return {label: node.id for label, node in zip(self.node_labels, self.nodes or [], strict=True)}

    def get_centers(self) -> dict[int, tuple[float, float, float]]:
        """Get 3D spatial coordinates of brain region centers.

        Resolution order:
        1. ``Node.position`` on ``self.nodes`` (in-memory)
        2. ``nodes/coordinates`` dataset in the HDF5/Zarr companion
        3. Atlas metadata (``terminology.entities[*].center``)

        Returns:
        -------
        dict of int to tuple of float
            Mapping from region index to (x, y, z) coordinates in mm

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        centers = sc.get_centers()
        for idx, (x, y, z) in centers.items():
            print(f"Region {idx}: ({x:.1f}, {y:.1f}, {z:.1f})")
        ```
        """
        # --- Source 1: Node.position on self.nodes ---
        nodes = getattr(self, "nodes", None) or []
        if nodes:
            coords = {}
            for i, node in enumerate(nodes):
                pos = getattr(node, "position", None)
                if pos is not None:
                    coords[i] = (float(pos.x), float(pos.y), float(pos.z))
            if coords:
                return coords

        # --- Source 2: nodes/coordinates in companion file ---
        store = getattr(self, "_store", None)
        if store is not None:
            try:
                arr = store.read_dataset("nodes/coordinates")
                return {i: tuple(row) for i, row in enumerate(arr)}
            except (KeyError, FileNotFoundError):
                pass

        # --- Source 3: Atlas metadata ---
        entities = self.get_atlas().terminology.entities
        # Handle both dict and list formats
        if hasattr(entities, "items"):
            entity_items = list(entities.items())
        elif isinstance(entities, list):
            entity_items = list(enumerate(entities))
        else:
            # Empty or unknown format - return default
            return {0: (0, 0, 0)}

        def _entity_coord(entity, region):
            if isinstance(entity, dict):
                center = entity.get("center", {}) or {}
                coord = (center.get("x", 0), center.get("y", 0), center.get("z", 0))
                return coord, entity.get("lookupLabel", region)
            center = getattr(entity, "center", None)
            coord = (center.x, center.y, center.z) if center else (0, 0, 0)
            return coord, getattr(entity, "lookupLabel", region)

        # Build a coord index keyed by every label an entity is known by (name + abbreviation, hemisphere-qualified where two entities share it, + alternateName), plus an ordered list for the lookupLabel fallback. The abbreviation is often a bare region notation both hemispheres carry ("LOG"), so a SHARED one is keyed only qualified ("L.LOG") — keying it bare would let the right hemisphere overwrite the left and hand back the wrong centre. An abbreviation only one entity carries stays reachable bare, because dropping it would lose a connectome's only spelling for that region and drop the match rate below the threshold that keeps this off the positional fallback.
        def _get(entity):
            return entity.get if isinstance(entity, dict) else lambda k, _e=entity: getattr(_e, k, None)

        abbrev_counts: dict[str, int] = {}
        for _, entity in entity_items:
            abbreviation = _get(entity)("abbreviation")
            if abbreviation:
                abbrev_counts[str(abbreviation)] = abbrev_counts.get(str(abbreviation), 0) + 1

        by_label = {}
        ordered = []
        for region, entity in entity_items:
            coord, lookup_label = _entity_coord(entity, region)
            ordered.append((lookup_label if isinstance(lookup_label, int) else region, coord))
            get = _get(entity)
            abbreviation, hemisphere = get("abbreviation"), get("hemisphere")
            side = {"left": "L", "right": "R"}.get(str(hemisphere)) if hemisphere else None
            names = [get("name"), *(get("alternateName") or [])]
            if abbreviation:
                if side:
                    names.append(f"{side}.{abbreviation}")
                if abbrev_counts.get(str(abbreviation), 0) == 1:
                    names.append(abbreviation)
            for nm in names:
                if nm:
                    by_label[str(nm)] = coord

        # (3a) Match this network's node labels to atlas entities by label, so centres line up with node order regardless of the atlas's own ordering.
        if nodes and by_label:
            node_labels = [getattr(node, "label", None) for node in nodes]
            matched = {i: by_label[str(label)] for i, label in enumerate(node_labels) if label and str(label) in by_label}
            n_labelled = sum(1 for label in node_labels if label)
            if matched and len(matched) >= max(1, n_labelled // 2):
                if len(matched) < n_labelled:
                    # A partial dict is indistinguishable from a complete one downstream, and the gap is always a naming-convention mismatch the atlas could absorb as an alternateName. Name the offenders rather than silently dropping them.
                    import warnings

                    unmatched = [str(lbl) for i, lbl in enumerate(node_labels) if lbl and i not in matched]
                    warnings.warn(
                        f"get_centers(): only {len(matched)}/{n_labelled} node labels matched "
                        f"atlas {getattr(self.get_atlas(), 'name', '?')!r}; no centre for "
                        f"{unmatched[:5]}{' …' if len(unmatched) > 5 else ''}. Add these "
                        f"spellings as alternateName on the atlas entities.",
                        stacklevel=2,
                    )
                return matched

        # (3b) Fallback: key centres by the atlas's own lookupLabel order.
        if not ordered:
            return {0: (0, 0, 0)}
        ids = [o[0] for o in ordered]
        centers = np.array([o[1] for o in ordered])
        if all(isinstance(i, (int, float)) for i in ids):
            order = np.argsort(ids)
            center_mapping = {int(ids[j]) - 1: tuple(centers[j]) for j in order}
        else:
            center_mapping = {i: tuple(center) for i, center in enumerate(centers)}

        return center_mapping or {0: (0, 0, 0)}

    def set_node_mapping(
        self,
        mapping,
        parent_network=None,
        dataset_path: str = "/nodes/parent_index",
    ) -> None:
        """Set the node-to-parent mapping array.

        This stores the mapping data internally so that :func:`save` writes it into the HDF5 companion automatically — no manual ``h5py`` code required.

        Parameters
        ----------
        mapping : array-like of int
            Int32 array of shape ``(N,)`` where entry *i* is the parent node index that node *i* maps to (e.g. a region mapping that assigns each cortical vertex to a parcellation region).
        parent_network : str or Network, optional
            Path/URI of the parent Network YAML sidecar, **or** the parent Network object itself.  When a Network is passed its reference string is derived automatically (see :func:`_network_ref_string`).
        dataset_path : str
            HDF5 dataset path written into ``self.node_mapping`` (default ``"/nodes/parent_index"``).

        Examples:
        --------
        >>> surface_net.set_node_mapping(region_mapping,
        ...                             parent_network="dk_sc.yaml")
        >>> # or pass the Network object directly:
        >>> surface_net.set_node_mapping(region_mapping,
        ...                             parent_network=sc)
        >>> surface_net.save(tmpdir / "surface_rh.yaml")
        """
        self.set_array(dataset_path.lstrip("/"), np.asarray(mapping, dtype=np.int32))
        self.node_mapping = dataset_path
        if parent_network is not None:
            self.parent_network = parent_network  # __setattr__ handles Network→str

    @property
    def node_mapping_data(self):
        """The node-to-parent mapping array, or ``None``.

        The dataset ``node_mapping`` names, resident if :meth:`set_node_mapping` put it there and read from the companion otherwise.
        """
        path = getattr(self, "node_mapping", None) or "/nodes/parent_index"
        return self.array(path.lstrip("/"))

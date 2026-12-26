"""A network as a graph: the NetworkX graphs built from its nodes, edges and matrices, and the views of it drawn by `tvbo.report.plot`."""

import networkx as nx
import numpy as np

from tvbo.explore.database.networks import NETWORK_DIR
from tvbo.specify.elaboration.connections import connections_delayed, edge_param
from tvbo.specify.methods._runtime import datamodel_module


def _projection_node(graph: nx.MultiDiGraph, node, kind: str, color: str) -> str:
    """Add *node* to a sensor-region *graph* at its position, the origin when it has none, and return the name it is held by."""
    name = f"{kind[0].upper()}:{node.label}"
    at = node.position
    pos = np.array([at.x, at.y, getattr(at, "z", 0) or 0]) if at else np.zeros(3)
    graph.add_node(name, pos=pos, x=pos[0], y=pos[1], z=pos[2], color=color, node_type=kind, label=str(node.label))
    return name


class Graphs:
    """A network as a graph, and the views of it."""

    @property
    def observations(self) -> dict[str, np.ndarray]:
        """Observational-measure matrices carried by the network.

        Returns a ``{measure_name: matrix}`` dict for every entry in ``self.observational_measures`` (e.g. ``BoldCorrelation`` — the empirical FC target). Each is one more edge matrix, read through :meth:`array` — resident if `from_bids` or `set_array` put it there, read from the companion otherwise — so experiments consume network observations the same way they consume ``weights``/``distances``.

        Returns:
        -------
        dict of str to np.ndarray
            Empty dict when the network declares no observational measures.
        """
        from scipy import sparse as _sp

        measures = list(self.observational_measures or [])
        if not measures:
            return {}

        def _dense(arr):
            if arr is None:
                return None
            arr = arr.toarray() if _sp.issparse(arr) else np.asarray(arr)
            return arr

        out: dict[str, np.ndarray] = {}
        for name in measures:
            m = _dense(self.array(f"edges/{name}"))
            if m is not None:
                out[name] = m
        return out

    @property
    def graph(self) -> nx.MultiDiGraph:
        """Build NetworkX MultiDiGraph from network nodes and edges.

        Priority:
        1. Use explicit nodes if available (with their properties)
        2. Use explicit edges if available
        3. Generate edges from weight/length matrices if no explicit edges
        4. Fall back to matrix-only representation if no nodes defined

        Returns:
        -------
        nx.MultiDiGraph
            Graph with node/edge attributes from schema.
            Nodes have: id, label, dynamics, region, position, parameters
            Edges have: weight, delay, distance, directed, source_var, target_var, coupling
        """
        G = nx.MultiDiGraph()

        W = self.matrix("weight", format="dense")

        # Step 1: Add nodes (prefer explicit nodes, fall back to matrix size)
        if self.nodes:
            for node in self.nodes:
                node_id = node.id if node.id is not None else 0
                node_attrs = {
                    "label": node.label or f"node_{node_id}",
                    "dynamics": node.dynamics,
                    "region": node.region,
                }
                if node.position:
                    x = node.position.x
                    y = node.position.y
                    z = getattr(node.position, "z", 0) or 0
                    node_attrs["x"] = x
                    node_attrs["y"] = y
                    node_attrs["z"] = z
                    node_attrs["pos"] = np.array([x, y, z])
                if node.parameters:
                    for name, param in node.parameters.items():
                        node_attrs[f"param_{name}"] = param.value
                G.add_node(node_id, **node_attrs)
        elif W is not None:
            # No explicit nodes - create from matrix dimensions
            n = W.shape[0]
            for i in range(n):
                G.add_node(i, label=f"node_{i}")

        # Step 2: Add edges (prefer explicit edges, fall back to matrix) Filter out template edges (no source/target) — those represent matrix measures stored in the HDF5 companion, not graph edges.
        explicit_edges = [e for e in (self.edges or []) if getattr(e, "source", None) is not None]
        # Only the matrix fallback needs this: there ``i``/``j`` really are positions, whereas an explicit ``edge.source`` is already a ``Node.id`` (see :meth:`node_index_map`).
        index_to_id = {i: (node.id if node.id is not None else i) for i, node in enumerate(self.nodes or [])}
        if explicit_edges:
            # Use explicit edges
            for edge in explicit_edges:
                edge_attrs = {
                    "directed": edge.directed,
                    "source_var": edge.source_var,
                    "target_var": edge.target_var,
                    "coupling": edge.coupling,
                }
                if edge.parameters:
                    for name, param in edge.parameters.items():
                        edge_attrs[name] = param.value
                        if param.unit:
                            edge_attrs[f"{name}_unit"] = param.unit

                G.add_edge(edge.source, edge.target, **edge_attrs)

                if not edge_attrs["directed"]:
                    G.add_edge(edge.target, edge.source, **edge_attrs)

        else:
            # No explicit edges - generate from stored matrices. Build edges from the union of all stored matrices, attaching each matrix's values as named edge attributes.
            from scipy import sparse as _sp

            # Each layer once, from in-memory arrays and template-edge metadata, under `weight` or `length` when it is the weights or the length and else the first name it is held by (_layer_names).
            held = set(self.edge_arrays()) | {"weight", "length"}
            for e in self.edges or []:
                lbl = getattr(e, "label", None) or getattr(e, "name", None)
                if lbl:
                    held.add(lbl)
            layers = {}
            for name in sorted(held, key=lambda n: (n not in ("weight", "length"), n)):
                layers.setdefault(self.layer_names(name), name)
            matrix_names = layers.values()

            # Materialize all available matrices as dense arrays.
            dense = {}
            for name in matrix_names:
                mat = self.matrix(name)
                if mat is None:
                    continue
                dense[name] = mat.toarray() if _sp.issparse(mat) else np.asarray(mat)

            if dense:
                n = next(iter(dense.values())).shape[0]
                if self.nodes and len(self.nodes) != n:
                    raise ValueError(f"Matrix dimensions ({n}) don't match number of nodes ({len(self.nodes)})")
                for i in range(n):
                    for j in range(n):
                        edge_attrs = {"directed": True}
                        any_nonzero = False
                        for name, mat in dense.items():
                            val = float(mat[i, j])
                            edge_attrs[name] = val
                            if val != 0:
                                any_nonzero = True
                        if any_nonzero:
                            # Ensure "weight" exists for networkx compatibility
                            if "weight" not in edge_attrs:
                                edge_attrs["weight"] = next(
                                    (v for v in edge_attrs.values() if isinstance(v, float) and v != 0),
                                    1.0,
                                )
                            # Receiver-row matrices: emit j -> i (signal direction, matching create_graph); index_to_id maps positions onto node ids.
                            G.add_edge(
                                index_to_id.get(j, j),
                                index_to_id.get(i, i),
                                **edge_attrs,
                            )

        return G

    def _build_networkx_graph(
        self,
        target=None,
        threshold_percentile: float = 85,
    ) -> nx.MultiDiGraph:
        """Build a NetworkX graph, optionally bipartite for projection networks.

        When the network contains a rectangular gain matrix and a *target* network is provided, a bipartite graph is built with sensor nodes from ``self`` and region nodes from *target*.

        If *target* is ``None``, the method looks for a ``target_network`` reference on the gain edge and loads it automatically.  Failing that, it falls back to ``dimension_labels`` stored on the edge to create label-only region nodes (no positions).

        Parameters
        ----------
        target : Network, optional
            Target brain network whose nodes receive the projection columns.
        threshold_percentile : float, default=85
            Keep only gain edges above this percentile of nonzero values.
        """
        gain = self.matrix("gain")
        if gain is None:
            return self.graph

        gain = np.asarray(gain)

        # Auto-resolve target from edge metadata when not provided
        if target is None:
            gain_edge = next(
                (e for e in (self.edges or []) if getattr(e, "label", None) == "gain"),
                None,
            )
            if gain_edge is not None:
                ref = getattr(gain_edge, "target_network", None)
                if ref:
                    target = datamodel_module().Network.from_file(str(NETWORK_DIR / ref))

        if target is not None:
            return self._build_projection_graph(
                target,
                gain,
                threshold_percentile,
            )

        return self.graph

    def _build_projection_graph(
        self,
        target,
        gain: np.ndarray,
        threshold_percentile: float = 85,
    ) -> nx.MultiDiGraph:
        """Build a bipartite sensor-region projection graph from a gain matrix."""
        G = nx.MultiDiGraph()

        sensor_labels = [_projection_node(G, node, "sensor", "red") for node in self.nodes]

        # --- region nodes (from target, cortical subset) ---
        n_sensors, n_cols = gain.shape
        target_nodes = list(target.nodes)
        # If gain columns < total target nodes, select cortical subset
        if len(target_nodes) > n_cols:
            cortical = [n for n in target_nodes if n.label and str(n.label).startswith("ctx-")]
            if len(cortical) == n_cols:
                target_nodes = cortical
            else:
                target_nodes = target_nodes[-n_cols:]

        region_labels = [_projection_node(G, node, "region", "blue") for node in target_nodes[:n_cols]]

        # --- gain edges (thresholded) ---
        vals = np.abs(gain)
        nonzero = vals[vals > 0]
        threshold = np.percentile(nonzero, threshold_percentile) if nonzero.size > 0 and threshold_percentile > 0 else 0.0
        for i in range(n_sensors):
            for j in range(n_cols):
                v = float(vals[i, j])
                if v > threshold:
                    G.add_edge(
                        region_labels[j],
                        sensor_labels[i],
                        gain=v,
                        weight=v,
                    )

        return G

    def create_graph(
        self, weight_threshold: float = 0, dt: float | None = None, time_unit: str | None = None
    ) -> nx.MultiDiGraph:
        """Create NetworkX graph from network structure.

        Prioritizes explicit nodes/edges representation over weight matrices.
        This allows proper visualization of heterogeneous networks with labeled nodes and typed edges.

        Parameters
        ----------
        weight_threshold : float, default=0
            Minimum weight for including an edge in the graph
        dt : float, optional
            The integration step of the run the graph is built for.
        time_unit : str, optional
            The clock *dt* is in. Both are passed on to `integrated_delays`, through which every delay is read that no explicit edge states itself. Tract lengths give a delay only where the connections are delayed (`connections_delayed`).

        Returns:
        -------
        networkx.MultiDiGraph
            Directed multigraph with 'weight' and 'delay' edge attributes, each edge's delay the one a run integrates (`integrated_delays`): a declared delay, a per-edge value, or tract length over conduction speed.
            Nodes have 'label' and 'dynamics' attributes when available.
            Edges have 'source_var', 'target_var' attributes when available.
            Edges point in signal direction (source to target). Stored matrices are receiver-row (``W[i, j]`` couples node ``j`` into node ``i``), so matrix entries are emitted as edges ``j -> i``.
            Explicit pair edges declared with ``directed: false`` (the schema default) are mirrored into both directions, matching their expansion in ``edge_matrix``; an explicitly declared reverse edge takes precedence over the mirror.

        Examples:
        --------
        ```python
        # From explicit nodes/edges
        network = Network(nodes=[...], edges=[...])
        G = network.create_graph()

        # From weight matrix
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        G = sc.create_graph(weight_threshold=0.1)
        print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
        ```
        """
        G = nx.MultiDiGraph()

        # Priority 1: explicit nodes, unless the connections are in a matrix and no edge names two nodes, as a generated or stored connectome has them.
        nodes = getattr(self, "nodes", None)
        pair_edges = self.placed_edges()
        tracts = connections_delayed(self) and self.lengths_matrix is not None
        D = self.integrated_delays(dt, time_unit) if tracts or self.declares_delays() else None

        if nodes and (pair_edges or all(part is None for part in self._stored("weight"))):
            # Build graph from explicit node/edge representation
            for node in nodes:
                node_id = getattr(node, "id", None)
                if node_id is None:
                    continue
                node_attrs = {
                    "label": getattr(node, "label", None) or f"node_{node_id}",
                    "dynamics": getattr(node, "dynamics", None),
                }
                G.add_node(node_id, **node_attrs)

            # Only surviving edges count as declared: a reverse edge dropped for being too weak must not suppress the mirror and leave the pair one-directional.
            kept = [e for e in pair_edges if (edge_param(e, "weight") or 0.0) > weight_threshold]
            declared_pairs = {(e.source, e.target) for e in kept}
            delays = None if D is None else np.nan_to_num(np.asarray(D))
            on_clock = self.edge_delay_clock_factor(time_unit) if D is None and self.delay_source() == "edges" else 1.0
            index = self.node_index_map()
            for edge in kept:
                source = edge.source
                target = edge.target
                weight = edge_param(edge, "weight") or 0.0
                if delays is None:
                    delay = (edge_param(edge, "delay") or 0.0) * on_clock
                else:
                    delay = float(delays[index.get(target, target), index.get(source, source)])

                edge_attrs = {
                    "weight": weight,
                    "delay": delay,
                    "distance": edge_param(edge, "distance") or 0.0,
                    "directed": edge.directed,
                    "source_var": edge.source_var,
                    "target_var": edge.target_var,
                }
                G.add_edge(source, target, **edge_attrs)
                if not edge.directed and source != target and (target, source) not in declared_pairs:
                    if delays is not None:
                        edge_attrs = {
                            **edge_attrs,
                            "delay": float(delays[index.get(source, source), index.get(target, target)]),
                        }
                    G.add_edge(target, source, **edge_attrs)

            return G

        # Priority 2: Fall back to weight matrix representation
        W = self.matrix("weight", format="dense")
        N_regions = self.number_of_regions

        if N_regions is None or W is None:
            return G

        label_list = self.node_labels

        for i in range(N_regions):
            lab = label_list[i] if i < len(label_list) else f"node_{i}"
            G.add_node(i, label=lab, **({"dynamics": getattr(nodes[i], "dynamics", None)} if nodes else {}))

        # Receiver-row W: emit j -> i so edges point in signal direction (see docstring).
        for i in range(N_regions):
            for j in range(N_regions):
                if W[i, j] > weight_threshold:
                    delay = D[i, j] if D is not None else 0.0
                    G.add_edge(j, i, weight=W[i, j], delay=delay)

        return G

    def plot_weights(self, ax, **kwargs):
        """The weights as a heatmap on *ax*: `tvbo.report.plot.network_overview.plot_weights`."""
        from tvbo.report.plot.network_overview import plot_weights

        return plot_weights(self, ax, **kwargs)

    def plot_lengths(self, ax, **kwargs):
        """The tract lengths as a heatmap on *ax*: `tvbo.report.plot.network_overview.plot_lengths`."""
        from tvbo.report.plot.network_overview import plot_lengths

        return plot_lengths(self, ax, **kwargs)

    def plot_matrix(self, **kwargs):
        """Weights and tract lengths side by side: `tvbo.report.plot.network_overview.plot_matrix`."""
        from tvbo.report.plot.network_overview import plot_matrix

        return plot_matrix(self, **kwargs)

    def plot_graph(self, ax=None, **kwargs):
        """The network as nodes and links: `tvbo.report.plot.network.plot_graph`."""
        from tvbo.report.plot.network import plot_graph

        return plot_graph(self, ax=ax, **kwargs)

    def plot_brain_surface(self, ax=None, **kwargs):
        """The network on the cortical surface: `tvbo.report.plot.network.plot_graph_brain`."""
        from tvbo.report.plot.network import plot_graph_brain

        return plot_graph_brain(self, ax=ax, **kwargs)

    def plot_overview(self, **kwargs):
        """Every edge property as a graph or brain surface beside its matrix: `tvbo.report.plot.network_overview.plot_overview`."""
        from tvbo.report.plot.network_overview import plot_overview

        return plot_overview(self, **kwargs)

"""A network as a graph and as a picture."""

from typing import Any

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from tvbo.explore.database.networks import NETWORK_DIR
from tvbo.specify.elaboration.connections import connections_delayed, edge_param
from tvbo.specify.methods._runtime import datamodel_module
from tvbo.specify.records import normalize_params


class Drawn:
    """A network as a graph and as a picture."""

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

        W = self._weights_matrix()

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
                layers.setdefault(self._layer_names(name), name)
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

        # --- sensor nodes (from self) ---
        sensor_labels = []
        for node in self.nodes:
            lbl = f"S:{node.label}"
            sensor_labels.append(lbl)
            if node.position:
                pos = np.array(
                    [
                        node.position.x,
                        node.position.y,
                        getattr(node.position, "z", 0) or 0,
                    ]
                )
            else:
                pos = np.zeros(3)
            G.add_node(
                lbl,
                pos=pos,
                x=pos[0],
                y=pos[1],
                z=pos[2],
                color="red",
                node_type="sensor",
                label=str(node.label),
            )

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

        region_labels = []
        for node in target_nodes[:n_cols]:
            lbl = f"R:{node.label}"
            region_labels.append(lbl)
            if node.position:
                pos = np.array(
                    [
                        node.position.x,
                        node.position.y,
                        getattr(node.position, "z", 0) or 0,
                    ]
                )
            else:
                pos = np.zeros(3)
            G.add_node(
                lbl,
                pos=pos,
                x=pos[0],
                y=pos[1],
                z=pos[2],
                color="blue",
                node_type="region",
                label=str(node.label),
            )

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

    def plot_weights(self, ax: Axes, cmap: str = "magma", log: bool = False) -> Any:
        """Plot connection weights matrix as heatmap.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to plot on
        cmap : str, default="magma"
            Matplotlib colormap name
        log : bool, default=False
            If True, use logarithmic color scale

        Returns:
        -------
        matplotlib.image.AxesImage
            Image object for adding colorbar

        Examples:
        --------
        ```python
        import matplotlib.pyplot as plt
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        fig, ax = plt.subplots()
        im = sc.plot_weights(ax, log=True)
        plt.colorbar(im, ax=ax)
        ```
        """
        import numpy as np
        from matplotlib.colors import LogNorm

        weights = self._weights_matrix()
        if weights is None:
            weights = np.zeros((1, 1))

        if log:
            # Use LogNorm with vmin set to smallest non-zero value to avoid white holes
            nonzero_weights = weights[weights > 0]  # type: ignore[index,operator]
            vmin = float(nonzero_weights.min()) if nonzero_weights.size > 0 else 1e-10  # type: ignore[attr-defined]
            vmax = float(weights.max()) if weights.max() > 0 else 1.0  # type: ignore[attr-defined]
            norm = LogNorm(vmin=vmin, vmax=vmax)
        else:
            norm = None
        im = ax.imshow(weights, cmap=cmap, interpolation="none", norm=norm)  # type: ignore[arg-type]
        ax.set_title("weight")
        ax.set_box_aspect(1)
        return im

    def plot_lengths(self, ax: Axes, cmap: str = "magma") -> Any:
        """Plot tract lengths matrix as heatmap.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to plot on
        cmap : str, default="magma"
            Matplotlib colormap name

        Returns:
        -------
        matplotlib.image.AxesImage
            Image object for adding colorbar

        Examples:
        --------
        ```python
        import matplotlib.pyplot as plt
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        fig, ax = plt.subplots()
        im = sc.plot_lengths(ax)
        plt.colorbar(im, ax=ax, label="mm")
        ```
        """
        lengths = self.lengths_matrix
        if lengths is None:
            lengths = np.zeros((1, 1))
        im = ax.imshow(lengths, cmap=cmap, interpolation="none")  # type: ignore[arg-type]
        ax.set_title("length")
        ax.set_box_aspect(1)
        return im

    def plot_matrix(self, log_weights: bool = False, cmap: str = "magma") -> Figure:
        """Plot both weights and lengths matrices side by side.

        Parameters
        ----------
        log_weights : bool, default=False
            If True, use log scale for weights colormap
        cmap : str, default="magma"
            Matplotlib colormap name

        Returns:
        -------
        matplotlib.figure.Figure
            Figure containing both matrix plots

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        sc.plot_matrix(log_weights=True)
        ```
        """
        fig, axs = plt.subplots(ncols=2, sharey=True)

        w = self.plot_weights(axs[0], cmap=cmap, log=log_weights)
        fig.colorbar(w, ax=axs[0], shrink=0.5)

        lengths_im = self.plot_lengths(axs[1], cmap=cmap)
        fig.colorbar(lengths_im, ax=axs[1], shrink=0.5)

        plt.close()
        return fig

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
            Explicit pair edges declared with ``directed: false`` (the schema default) are mirrored into both directions, matching their expansion in ``_edge_matrix``; an explicitly declared reverse edge takes precedence over the mirror.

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
        pair_edges = self._placed_edges()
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
        W = self._weights_matrix()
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

    def plot_graph(
        self,
        ax: Axes | None = None,
        node_cmap: str | Any = "viridis",
        edge_cmap: str | Any = "viridis",
        node_colors: str = "in-strength",
        node_size: str | float = 8,
        threshold_percentile: float = 0,
        pos_scaling: float = 1,
        node_labels: bool = True,
        edge_labels: bool = True,
        log_in_strength: bool = True,
        node_size_scaling: float = 0,
        edge_color: str = "weight",
        pos: str | dict[int, list[float]] = "spring",
        plot_brain: str | None = None,
        edge_kwargs: dict[str, Any] | None = None,
        node_kwargs: dict[str, Any] | None = None,
        fontsize: float = 12,
        format: str = "networkx",
    ) -> Figure | cm.ScalarMappable:
        """Visualize connectome as network graph.

        Delegates to :func:`tvbo.report.plot.network.plot_graph_networkx` or :func:`tvbo.report.plot.network.plot_graph_bsplot` depending on *format*.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If None, creates new figure
        node_cmap : str or Colormap, default="viridis"
            Colormap for node colors
        edge_cmap : str or Colormap, default="viridis"
            Colormap for edge colors
        node_colors : str, default="in-strength"
            Node coloring scheme: "in-strength" or "node"
        node_size : str or float, default="in-strength"
            Node size scheme: "in-strength" or numeric value
        threshold_percentile : float, default=0
            Only show edges above this percentile of weights
        pos_scaling : float, default=1
            Scaling factor for spring layout positions
        node_labels : bool, default=True
            Whether to show node index labels
        edge_labels : bool, default=True
            Whether to show edge weight labels
        log_in_strength : bool, default=True
            Use log scale for in-strength calculations
        node_size_scaling : float, default=100
            Scaling factor for node sizes
        edge_color : str, default="weight"
            Edge attribute to use for coloring
        pos : str or dict, default="spring"
            Node positions: "spring" for automatic layout or dict of positions
        plot_brain : str, optional
            Brain view for anatomical layout: "horizontal", "sagittal", or "coronal"
        edge_kwargs : dict, optional
            Additional arguments passed to nx.draw_networkx_edges
        node_kwargs : dict, optional
            Additional arguments passed to nx.draw_networkx_nodes
        fontsize : float, default=8
            Font size for labels
        format : str, default="networkx"
            Plotting format: "networkx" for standard plotting, "bsplot" for fancy node/edge plotting with text boxes and curved edges.

        Returns:
        -------
        Figure or ScalarMappable
            Figure if ax is None, otherwise ScalarMappable for colorbar

        Examples:
        --------
        ```python
        import matplotlib.pyplot as plt
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})

        # Simple graph
        fig, ax = plt.subplots(figsize=(10, 10))
        mappable = sc.plot_graph(ax, threshold_percentile=75)
        plt.colorbar(mappable, ax=ax)

        # Anatomical layout
        fig, ax = plt.subplots()
        sc.plot_graph(ax, plot_brain="horizontal", node_labels=False)
        ```

        See Also:
        --------
        plot_brain_surface : 3-D brain surface rendering with bsplot tvbo.report.plot.network.plot_graph_networkx : NetworkX backend tvbo.report.plot.network.plot_graph_bsplot : bsplot backend
        """
        from tvbo.report.plot.network import (
            plot_graph_bsplot,
            plot_graph_networkx,
            resolve_positions,
            threshold_graph,
        )

        G = self.graph

        # Threshold edges
        if threshold_percentile > 0:
            threshold_graph(G, self._weights_matrix(), threshold_percentile)

        # Resolve node positions
        resolved_pos = resolve_positions(
            G,
            pos,
            network=self,
            plot_brain=plot_brain,
        )

        if format == "bsplot":
            return plot_graph_bsplot(
                G,
                ax=ax,
                node_cmap=node_cmap,
                edge_cmap=edge_cmap,
                node_color_by=node_colors,
                log_in_strength=log_in_strength,
                pos=resolved_pos,
                node_labels=node_labels,
                edge_labels=edge_labels,
                fontsize=fontsize,
            )

        else:
            fig = plot_graph_networkx(
                G,
                ax=ax,
                node_cmap=node_cmap,
                edge_cmap=edge_cmap,
                node_color_by=node_colors,
                node_size_by=node_size,
                node_size_scaling=node_size_scaling,
                log_in_strength=log_in_strength,
                edge_color_by=edge_color,
                pos=resolved_pos,
                node_labels=node_labels,
                edge_labels=edge_labels,
                fontsize=fontsize,
                edge_kwargs=edge_kwargs,
                node_kwargs=node_kwargs,
            )
            if ax is not None:
                ax.axis("off")
            return fig

    def plot_brain_surface(self, ax=None, weight_matrix=None, **kwargs):
        """Render the network on the cortical brain surface.

        Nodes are rendered as coloured spheres at their MNI coordinates (from atlas metadata); edges as tubes.  Requires ``bsplot``.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            If *None*, a new figure is created.
        weight_matrix : ndarray, optional
            Custom matrix for edge colouring.  If *None*, uses the default weights matrix.
        **kwargs
            Forwarded to :func:`tvbo.report.plot.network.plot_graph_brain`.

        Returns:
        -------
        fig : Figure ax : Axes mappables : dict
            ``ScalarMappable`` objects (keys ``"nodes"`` / ``"edges"``).

        See Also:
        --------
        tvbo.report.plot.network.plot_graph_brain : Full parameter list
        """
        from tvbo.report.plot.network import plot_graph_brain

        return plot_graph_brain(self, ax=ax, weight_matrix=weight_matrix, **kwargs)

    def plot_overview(
        self,
        edge_properties: list[str] | None = None,
        weights_kwargs: dict[str, Any] | None = None,
        lengths_kwargs: dict[str, Any] | None = None,
        graph_kwargs: dict[str, Any] | None = None,
        log_weights: bool = False,
        plot_brain: bool | None = None,
        brain_kwargs: dict[str, Any] | None = None,
        cmap: str | dict[str, str] = "magma",
        edge_percentile: float = 0,
        show_nodes: bool = True,
        show_edges: bool = True,
        max_edge_labels: int = 15,
    ) -> Figure:
        """Create comprehensive visualization with brain surface and matrices.

        Produces a multi-panel figure with one row per edge property.
        Each row contains either a brain surface + matrix heatmap (when *plot_brain* is True) or just a matrix heatmap, both coloured by the same property.

        Parameters
        ----------
        edge_properties : list of str, optional
            Names of edge matrices to plot (e.g. ``["weight", "length"]`` or ``["weight", "length", "fc"]``).  Each name must match a matrix stored in the network (see ``set_matrix`` / ``matrix``).  If *None*, auto-discovers all available edge properties.
        weights_kwargs : dict, optional
            *Deprecated* — use ``edge_properties`` instead.
        lengths_kwargs : dict, optional
            *Deprecated* — use ``edge_properties`` instead.
        graph_kwargs : dict, optional
            Keyword arguments passed to `plot_graph`
        log_weights : bool, default=False
            Use logarithmic scale for the ``"weight"`` panel
        plot_brain : bool, optional
            If *True*, render on brain surface (requires ``bsplot``).
            If *False*, use matrix-only layout.  If *None* (default), auto-detect: use brain surface when ``bsplot`` is installed and atlas coordinates are available.
        brain_kwargs : dict, optional
            Keyword arguments passed to `plot_brain_surface` when the brain surface panel is used.
        cmap : str or dict, default="magma"
            Colormap of every row, or one per edge property (``{"weight": "viridis", "length": "magma"}``) so two quantities are not read on one scale; a property the dict leaves out takes ``"magma"``.
        edge_percentile : float, default=0
            Only show edges above this percentile of weights in the brain surface and graph panels.  ``0`` (default) plots all connections.
        show_nodes : bool, default=True
            Show node spheres on the brain surface panel.
        show_edges : bool, default=True
            Show edge tubes on the brain surface panel.
        max_edge_labels : int, default=15
            In graph panels (``plot_brain=False``), automatically hide edge labels when the number of visible edges exceeds this value.
            Set to a negative value to always show edge labels.

        Returns:
        -------
        matplotlib.figure.Figure
            Figure with subplots

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        sc.plot_overview(log_weights=True)
        ```

        See Also:
        --------
        plot_graph : Network graph visualization plot_brain_surface : 3-D brain surface rendering plot_matrix : Side-by-side matrix visualization
        """
        from matplotlib.colors import LogNorm

        # Auto-discover all edge properties when not specified
        if edge_properties is None:
            seen = dict()  # preserve insertion order, deduplicate
            for e in self.edges or []:
                # Template edges: keyed by label/name
                lbl = getattr(e, "label", None) or getattr(e, "name", None)
                if lbl:
                    seen[lbl] = True
                # Explicit edges (source/target): collect parameter names
                params = getattr(e, "parameters", None)
                if params and getattr(e, "source", None) is not None:
                    for pname in normalize_params(params):
                        seen[pname] = True
            # Also include stored matrices
            for pname in self.edge_arrays():
                seen[pname] = True
            edge_properties = list(seen.keys())

        # Auto-detect brain surface capability
        if plot_brain is None:
            try:
                import bsplot  # noqa: F401

                centers = self.get_centers()
                has_coords = any(not (c[0] == 0 and c[1] == 0 and c[2] == 0) for c in centers.values())
                plot_brain = has_coords
            except (ImportError, Exception):
                plot_brain = False

        n_props = len(edge_properties)
        n_cols = 2
        fig, axs = plt.subplots(
            nrows=n_props,
            ncols=n_cols,
            layout="tight",
            figsize=(5 * n_cols, 5 * n_props),
            squeeze=False,
        )

        if brain_kwargs is None:
            brain_kwargs = {}
        if graph_kwargs is None:
            graph_kwargs = {}

        # Build edge label → metadata lookup from template edges
        edge_meta = {}
        for e in self.edges or []:
            lbl = getattr(e, "label", None) or getattr(e, "name", None)
            if lbl:
                edge_meta[lbl] = e

        for row, prop in enumerate(edge_properties):
            mat = self.matrix(prop, format="dense")
            if mat is None:
                mat = self._matrix_from_explicit_edges(prop)
            if mat is None:
                mat = np.zeros((1, 1))

            use_log = prop == "weight" and log_weights
            prop_cmap = cmap.get(prop, "magma") if isinstance(cmap, dict) else cmap
            norm = None
            if use_log:
                nonzero = mat[mat > 0]
                vmin = float(nonzero.min()) if nonzero.size > 0 else 1e-10
                vmax = float(mat.max()) if mat.max() > 0 else 1.0
                norm = LogNorm(vmin=vmin, vmax=vmax)

            # Colorbar label from edge metadata unit
            emeta = edge_meta.get(prop)
            unit = getattr(emeta, "unit", None) if emeta else None
            if use_log:
                label = f"log({unit})" if unit else f"log({prop})"
            else:
                label = str(unit) if unit else prop

            col = 0

            # --- Brain surface panel ---
            if plot_brain:
                brain_defaults = {
                    "view": "top",
                    "surface_alpha": 0.25,
                    "node_radius": 1.5,
                    "node_color": "auto",
                    "node_data_key": "strength",
                    "node_scale": {"strength": 2},
                    "edge_radius": 0.12,
                    "edge_color": "auto",
                    "edge_data_key": "weight",
                    "edge_cmap": prop_cmap,
                    "node_cmap": prop_cmap,
                    "edge_scale": {"weight": 6},
                    "threshold_percentile": edge_percentile,
                    "show_nodes": show_nodes,
                    "show_edges": show_edges,
                }
                brain_defaults.update(brain_kwargs)
                _, _, mappables = self.plot_brain_surface(
                    ax=axs[row, 0],
                    weight_matrix=mat,
                    log_weights=use_log,
                    **brain_defaults,
                )
                axs[row, 0].axis("off")

                # Add colorbars for available mappables
                edge_sm = mappables.get("edges")
                if edge_sm is not None:
                    cb = fig.colorbar(
                        edge_sm,
                        ax=axs[row, 0],
                        shrink=0.4,
                        label=label,
                        location="right",
                    )
                    cb.outline.set_visible(False)
                col = 1
            else:
                # --- Graph panel (networkx) ---
                graph_obj = self.graph
                if edge_percentile > 0:
                    edge_weights = np.array(
                        [abs(d.get("weight", 1.0)) for _, _, _, d in graph_obj.edges(keys=True, data=True)],
                        dtype=float,
                    )
                    if edge_weights.size > 0:
                        cutoff = np.percentile(edge_weights, edge_percentile)
                        n_visible_edges = int(np.sum(edge_weights >= cutoff))
                    else:
                        n_visible_edges = 0
                else:
                    n_visible_edges = graph_obj.number_of_edges()

                auto_edge_labels = True if max_edge_labels < 0 else n_visible_edges <= max_edge_labels
                graph_defaults = {
                    "node_labels": True,
                    "edge_labels": auto_edge_labels,
                    "threshold_percentile": edge_percentile,
                    "edge_color": prop,
                }
                graph_defaults.update(graph_kwargs)
                self.plot_graph(ax=axs[row, 0], **graph_defaults)
                axs[row, 0].set_title(prop)
                col = 1

            # --- Matrix panel ---
            ax_mat = axs[row, col]
            im = ax_mat.imshow(mat, cmap=prop_cmap, interpolation="none", norm=norm)
            ax_mat.set_title(prop)
            ax_mat.set_box_aspect(1)
            cb = fig.colorbar(im, ax=ax_mat, shrink=0.5, label=label)
            cb.outline.set_visible(False)

        # --- Font scaling ---
        fontsize_scaler = 1.5
        for ax in axs.flat:
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontsize(lbl.get_fontsize() * fontsize_scaler)
            ax.title.set_fontsize(ax.title.get_fontsize() * fontsize_scaler)
            ax.xaxis.label.set_fontsize(ax.xaxis.label.get_fontsize() * fontsize_scaler)
            ax.yaxis.label.set_fontsize(ax.yaxis.label.get_fontsize() * fontsize_scaler)

        plt.close()
        return fig

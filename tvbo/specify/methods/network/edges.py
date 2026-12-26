"""The edges a network lists: which kind each is, the matrix they make and the slots each states."""

import numpy as np
from jax import Array as JaxArray

from tvbo.specify.elaboration.connections import edge_param
from tvbo.specify.methods._runtime import _dm, fill_unstated
from tvbo.specify.methods.network.names import _array_key


def _holds_tract(lengths) -> bool:
    """Whether *lengths* hold a tract: some length above zero. An array that is not NumPy's cannot be looked at here and counts as holding one."""
    return lengths is not None and not (isinstance(lengths, np.ndarray) and not np.any(lengths > 0))


def _precision_of(M):
    """A context in which JAX computes at *M*'s precision: 64-bit JAX for a concrete 64-bit matrix, the caller's own setting otherwise.

    JAX computes in 32 bits unless told otherwise, so a transform of a float64 connectome would come back rounded to float32. A traced *M* keeps the precision its trace was built with.
    """
    import contextlib

    from tvbo.common.precision import enable_x64

    concrete_64 = not isinstance(M, JaxArray) and getattr(getattr(M, "dtype", None), "itemsize", 0) == 8
    return enable_x64(True) if concrete_64 else contextlib.nullcontext()


def _declares_its_matrix(edge) -> bool:
    """Whether a template edge states where its whole matrix comes from: read through ``used:`` or computed by ``producer:``."""
    return getattr(edge, "used", None) is not None or getattr(edge, "producer", None) is not None


def _edge_slot(edge, slot):
    """The value an edge holds in *slot*, read from its record or from the mapping a recipe wrote."""
    return edge.get(slot) if isinstance(edge, dict) else getattr(edge, slot, None)


def _is_template_edge(edge) -> bool:
    """Whether *edge* has no endpoints, so it names a matrix layer of the network and connects no two nodes."""
    return _edge_slot(edge, "source") is None and _edge_slot(edge, "target") is None


def _is_route(edge) -> bool:
    """Whether *edge* runs to or from another network (``source_network`` / ``target_network``), so it is no connectivity of the network that lists it."""
    return bool(_edge_slot(edge, "source_network") or _edge_slot(edge, "target_network"))


def _is_listed_edge(edge) -> bool:
    """Whether *edge* connects two of the network's own nodes: it has an endpoint and names no other network."""
    return not _is_template_edge(edge) and not _is_route(edge)


def _read_or_listed(source: str, listed: list) -> str:
    """The refusal of a network that names *source* for its connectivity and lists edges between its own nodes beside it."""
    first = listed[0]
    return (
        f"This network names {source} as the source of its connectivity and also lists {len(listed)} edge(s) between its own nodes "
        f"(the first: {_edge_slot(first, 'source')} -> {_edge_slot(first, 'target')}). A graph is either read or listed: drop one of the two, "
        "or write the edge as a layer entry (no `source`/`target`) or as a route to another network (`source_network`/`target_network`)."
    )


def _two_sources(first: str, second: str) -> str:
    """The refusal of a network that names both *first* and *second* as the source of its connectivity."""
    return f"This network names {first} and {second} as the source of its connectivity. A network is read from one source: drop one of the two."


def _edge_name(key: str) -> str | None:
    """The edge a companion path names, or ``None`` where it names something else — the inverse of :func:`_array_key`.

    ``edges/weight`` is the ``weight`` edge; ``mesh/vertices`` and ``edges/weight/edge_parameters/length`` are not edge matrices, and a caller that reads the resident keys as edge names offers them as matrices nothing can serve.
    """
    return key[len("edges/") :] if key.startswith("edges/") and key.count("/") == 1 else None


class EdgeList:
    """The edges a network lists, added, read as a matrix and kept beside a source."""

    def _keep_authored_edges(self, authored: list) -> None:
        """Put the edges this network *wrote* back over what its source loaded.

        A source that replaces the edge list (a companion, a generator returning a network) would otherwise erase every entry beside it. Each entry is read by its kind. A layer entry that states where its matrix comes from (``used:`` / ``producer:``) is the network's layer of that name under every spelling (:meth:`_declares_layer`), so the source's entry of it is dropped, and so is the array the source made resident for it, which every lookup would otherwise serve first. A layer entry that only names its layer takes the place of the source's entry of that layer (:meth:`_answers_to`), keeping the slots it states and taking the others from it (:func:`~tvbo.specify.methods._runtime.fill_unstated`); the matrix is the source's. A route is kept as written. The source keeps every other layer. An entry the source has no counterpart for keeps its place in ``edges``, or follows the source's edges where the source replaced the list.
        """
        if not authored:
            return
        mine = {id(edge) for edge in authored}
        declared = [edge for edge in authored if _declares_its_matrix(edge)]
        named = [edge for edge in authored if not _declares_its_matrix(edge)]
        edges, placed = [], set()
        for edge in self.edges or []:
            if id(edge) in mine:
                edges.append(edge)
            elif _is_template_edge(edge) and self._declares_layer(declared, edge.label):
                continue
            elif (owner := next((own for own in named if self._answers_to(own, edge)), None)) is None:
                edges.append(edge)
            elif id(owner) not in placed:
                fill_unstated(owner, edge, [slot for slot in type(owner).model_fields if slot != "label"])
                edges.append(owner)
                placed.add(id(owner))
        held = {id(edge) for edge in edges}
        self.edges = edges + [edge for edge in authored if id(edge) not in held]
        resident = self._resident()
        for key in [k for k in resident if self._declares_layer(declared, _edge_name(k))]:
            del resident[key]

    def _placed_edges(self) -> list:
        """The edges that connect two nodes. An edge with no endpoints is a template edge naming a companion matrix, not a connection."""
        return [e for e in (self.edges or []) if e.source is not None and e.target is not None]

    def _edge_matrix(self, value_of, fill: float = 0.0) -> np.ndarray | None:
        """Build one connectome matrix from the explicit edges.

        The single place where an edge becomes matrix entries: endpoints are resolved from ``Node.id`` through :meth:`node_index_map` and bounds-checked once here, so every connectome matrix reads the same connectome.
        ``value_of(edge, i, j)`` supplies the entry (``None`` skips the edge) and receives the resolved indices; the raw ids stay on ``edge`` for callers that need them. Matrices are target-by-source — an edge source -> target is stored at ``[target, source]``, the coupling convention backends expect — and undirected edges are mirrored. ``None`` when the network declares no edge that actually connects two nodes.
        """
        # Endpointless entries are TEMPLATE edges: they name a matrix carried in the companion file, they are not connections. Select before allocating, or a template-only network (any connectome loaded from `data_file:`) builds a dense N x N of `fill` and then scans it — 8.4 GB and a 1e9-element pass for a 32k-vertex mesh, to return a matrix with nothing in it.
        placed = self._placed_edges()
        if not placed:
            return None
        n = self.number_of_nodes or self.number_of_regions or 1
        index_map = self.node_index_map()
        M = np.full((n, n), fill, dtype=np.float64)
        for edge in placed:
            i, j = edge.source, edge.target
            i, j = index_map.get(i, i), index_map.get(j, j)
            if not (0 <= i < n and 0 <= j < n):
                continue
            value = value_of(edge, i, j)
            if value is None:
                continue
            M[j, i] = value
            if not edge.directed:
                M[i, j] = value
        return M

    def _weights_from_edges(self) -> np.ndarray | None:
        """Connectome weights from the explicit edges; an edge with no weight counts as 1."""
        return self._edge_matrix(lambda edge, i, j: edge_param(edge, "weight", 1.0))

    def _compute_euclidean_distance(self, i: int, j: int) -> float | None:
        """Compute Euclidean distance between two nodes from their positions."""
        pos_i = self._get_node_position(i)
        pos_j = self._get_node_position(j)
        if pos_i is None or pos_j is None:
            return None
        dx = pos_j[0] - pos_i[0]
        dy = pos_j[1] - pos_i[1]
        dz = pos_j[2] - pos_i[2]
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    def _lengths_from_edges(self) -> np.ndarray | None:
        """Tract lengths from the explicit edges.

        Reads ``length``, then ``distance``; with neither declared, falls back to the Euclidean distance between the two nodes' positions (in ``distance_unit``).
        """

        def length(edge, i, j):
            d = edge_param(edge, "length")
            if d is None:
                d = edge_param(edge, "distance")
            if d is None or d == 0:
                # Positions are keyed by Node.id, so look up the edge's own endpoints.
                d = self._compute_euclidean_distance(edge.source, edge.target)
            return 0.0 if d is None else d

        return self._edge_matrix(length)

    def _matrix_from_explicit_edges(self, param_name: str) -> np.ndarray | None:
        """Build a dense N×N matrix from explicit (source/target) edge parameters.

        Returns None if no explicit edges carry the requested parameter.
        """
        explicit = [
            e for e in (self.edges or []) if getattr(e, "source", None) is not None and getattr(e, "target", None) is not None
        ]
        if not explicit:
            return None
        n = self.number_of_nodes or 0
        if n == 0:
            return None
        mat = np.zeros((n, n))
        found_any = False
        for e in explicit:
            params = getattr(e, "parameters", None) or {}
            p = params.get(param_name) if hasattr(params, "get") else None
            if p is None:
                continue
            val = getattr(p, "value", None)
            if val is None:
                continue
            mat[int(e.source), int(e.target)] = float(val)
            if not e.directed:
                mat[int(e.target), int(e.source)] = float(val)
            found_any = True
        return mat if found_any else None

    def edge_parameter_arrays(self) -> dict[str, dict]:
        """``{edge: {parameter: matrix}}`` for every edge-parameter matrix, resident or in the companion.

        These are kept under ``edges/<edge>/edge_parameters/<parameter>``, the path the companion writes them at.
        """
        out: dict[str, dict] = {}
        for key, value in self._resident().items():
            parts = key.split("/")
            if len(parts) == 4 and parts[0] == "edges" and parts[2] == "edge_parameters":
                out.setdefault(parts[1], {})[parts[3]] = value
        store = getattr(self, "_store", None)
        for name in getattr(store, "names", None) or []:
            if name in out:
                continue
            try:
                params = store.edge_params_of(name)
            except (KeyError, OSError, AttributeError):
                continue
            if params:
                out[name] = dict(params)
        return out

    def add_edge(
        self,
        source: int,
        target: int,
        symmetric: bool = True,
        **params: float,
    ) -> None:
        """Add a single edge with named parameter values.

        Convenience wrapper around :meth:`add_edges` for one edge.

        Parameters
        ----------
        source, target : int
            Node indices.
        symmetric : bool
            If ``True`` (default), also adds the reverse edge.
        **params : float
            Named parameter values. Each name becomes a matrix name (e.g. ``weight=0.5`` → stored in the ``"weight"`` matrix, ``length=30.0`` → stored in ``"length"``).

        Examples:
        --------
        >>> net.add_edge(0, 1, weight=0.5, length=30.0)
        """
        # Other spellings of the length and delay matrices, as template edges name them
        _NORMALIZE = {
            "lengths": "length",
            "delays": "delay",
            "distance": "length",
            "distances": "length",
        }
        mapped = {_NORMALIZE.get(k, k): np.array([v]) for k, v in params.items()}
        self.add_edges(
            np.array([source]),
            np.array([target]),
            symmetric=symmetric,
            **mapped,
        )

    def add_edges(
        self,
        sources,
        targets,
        symmetric: bool = True,
        **matrices,
    ) -> None:
        """Add edges in bulk using COO-style index arrays.

        Each keyword argument is a named matrix (e.g. ``weights=vals``) whose entries are being added at the given ``(source, target)`` positions. Internally the data is kept in COO format for fast incremental building; call :meth:`matrix` with ``format="csr"`` when you need efficient row-slicing.

        Parameters
        ----------
        sources, targets : array-like of int
            Source and target node index arrays (same length).
        symmetric : bool
            If ``True`` (default), each ``(i, j)`` entry is mirrored to ``(j, i)``, producing a symmetric matrix.
        **matrices : array-like of float
            Named value arrays, one per matrix to update. Length must match ``sources`` and ``targets``.

        Examples:
        --------
        >>> # Build local connectivity from index pairs + kernel weights
        >>> net.add_edges(pairs[:, 0], pairs[:, 1],
        ...              symmetric=True, weight=kernel_vals)
        """
        from scipy import sparse
        from scipy.sparse import coo_matrix

        sources = np.asarray(sources, dtype=np.int32)
        targets = np.asarray(targets, dtype=np.int32)

        arrays = self._get_arrays()

        n = self.number_of_nodes or int(max(sources.max(), targets.max())) + 1

        for name, values in matrices.items():
            values = np.asarray(values, dtype=np.float64)

            if symmetric:
                new_rows = np.concatenate([sources, targets])
                new_cols = np.concatenate([targets, sources])
                new_data = np.concatenate([values, values])
            else:
                new_rows, new_cols, new_data = sources, targets, values

            existing = arrays.get(_array_key(name))

            if existing is None:
                mat = coo_matrix((new_data, (new_rows, new_cols)), shape=(n, n))
            else:
                # Convert existing to COO for fast append
                if not sparse.issparse(existing):
                    existing = coo_matrix(existing)
                elif existing.format != "coo":
                    existing = existing.tocoo()
                rows = np.concatenate([existing.row, new_rows])
                cols = np.concatenate([existing.col, new_cols])
                data = np.concatenate([existing.data, new_data])
                mat = coo_matrix((data, (rows, cols)), shape=existing.shape)

            arrays[_array_key(name)] = mat

            self._ensure_template_edge(name)

    def _get_edge(self, name: str):
        """Return the template Edge with the given label, or None."""
        for e in self.edges or []:
            lbl = getattr(e, "label", None) or getattr(e, "name", None)
            if lbl == name:
                return e
        return None

    def _ensure_template_edge(self, name: str) -> None:
        """Ensure a template edge (no source/target) exists for *name*.

        Template edges are the link between the ``edges`` list visible in the YAML sidecar and the HDF5 datasets under ``edges/<name>/``.
        """
        from scipy import sparse

        mat = self._get_arrays().get(_array_key(name))

        for e in self.edges or []:
            lbl = getattr(e, "label", None) or getattr(e, "name", None)
            if lbl == name:
                # Update format hint
                if mat is not None:
                    if sparse.issparse(mat):
                        from tvbo.specify.sources.matrix_io import auto_format

                        e.format = auto_format(mat)
                    elif isinstance(mat, np.ndarray):
                        from tvbo.specify.sources.matrix_io import auto_format

                        e.format = auto_format(mat)
                return

        # Create new template edge
        fmt = "dense"
        if mat is not None:
            from tvbo.specify.sources.matrix_io import auto_format

            fmt = auto_format(mat)

        edge = _dm().Edge(label=name, format=fmt, weighted=True)
        if not self.edges:
            self.edges = []
        self.edges.append(edge)

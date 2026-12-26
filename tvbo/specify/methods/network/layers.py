"""The edge layers a network holds, weights and lengths first: how each is named, where it is stored and the matrix it reads as."""

import warnings
from contextlib import nullcontext
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from jax import Array as JaxArray

from tvbo.specify.elaboration.connections import edge_param
from tvbo.specify.methods._runtime import _dm
from tvbo.specify.methods.network.edges import _declares_its_matrix, _edge_name, _edge_slot, _is_route, _is_template_edge
from tvbo.specify.methods.network.names import (
    _FORMER_WEIGHT_NAMES,
    _alias_group,
    _array_key,
    _companion_name,
    _is_delay_name,
    _is_length_name,
    _is_weight_name,
)
from tvbo.specify.methods.network.sources import _reading


def _unheld_weight(name, store) -> KeyError:
    """The error for a weight the sidecar declares as *name* and the companion *store* does not hold, which `matrix` raises rather than serve zeros and `save` rather than write a network without it."""
    return KeyError(f"The sidecar declares the layer {name!r}, and {_companion_name(store)} does not hold it.")


def _read_held(store, name):
    """The layer *name* from the companion *store*, which holds it.

    A layer the companion holds and cannot read, such as a group without its ``data``, raises ``OSError`` naming the layer and the companion, chained to the reader's error. h5py raises a ``KeyError`` for it, which a caller that takes a ``KeyError`` for an absent layer would read as one.
    """
    try:
        return store[name]
    except KeyError as exc:
        raise OSError(f"{_companion_name(store)} holds the layer {name!r}, and it cannot be read: {exc}") from exc


class LazyMaterializationWarning(UserWarning):
    """A `Network` entered a JAX transformation with arrays its companion offers still unread.

    The solver then traces nothing and reads the connectome as a constant inside the trace. Set ``TVBO_JAX_STRICT`` to make it an error.
    """


def _resident_form(data):
    """``data`` as the resident set holds it: a scipy sparse matrix stays sparse, anything else becomes an ndarray.

    Callers pass loaded matrices through this rather than ``np.asarray``, which wraps a sparse matrix in a 0-d object array.
    """
    from scipy import sparse

    return data if sparse.issparse(data) else np.asarray(data)


def _warn_superseded_accessor(old: str, new: str) -> None:
    """Emit the deprecation for a connectivity accessor superseded by `Network.matrix`."""
    warnings.warn(
        f"Network.{old} is deprecated; use Network.{new} instead.",
        DeprecationWarning,
        stacklevel=3,
    )


if TYPE_CHECKING:
    from tvbo.specify.datamodel import Matrix, Network


class Layers:
    """The matrices of a network by the name of their layer, read when they are asked for."""

    def _stored_square_layers(self) -> list[tuple[str, int]]:
        """The name and the side of each square layer the companion's header reports, which reads no value; a route to another network is left out, since its matrix runs over that network's nodes as well, and so is a layer that is not square. Empty without a companion that reports shapes."""
        store = getattr(self, "_store", None)
        if store is None or not hasattr(store, "info"):
            return []
        routes = {str(_edge_slot(edge, "label")).lower() for edge in self.edges or [] if _is_route(edge)}
        try:
            names = [name for name in store.names if str(name).lower() not in routes]
        except (AttributeError, OSError, KeyError):
            return []
        layers = []
        with store if hasattr(store, "__enter__") and names else nullcontext():
            for name in names:
                try:
                    shape = tuple(store.info(name).shape)
                except (KeyError, OSError):
                    continue
                if len(shape) == 2 and shape[0] == shape[1]:
                    layers.append((name, shape[0]))
        return layers

    def _matrix_from_array(self, arr: np.ndarray | JaxArray) -> "Matrix":
        arr = jnp.array(arr)
        N0, N1 = arr.shape
        x = _dm().BrainRegionSeries(values=[str(i) for i in range(N0)])
        y = _dm().BrainRegionSeries(values=[str(i) for i in range(N1)])
        return _dm().Matrix(x=x, y=y, values=arr.reshape(-1).astype(jnp.float32).tolist())

    @property
    def weights_matrix(self) -> np.ndarray | JaxArray | None:
        """Deprecated: use ``matrix("weight")``."""
        _warn_superseded_accessor("weights_matrix", 'matrix("weight")')
        return self._weights_matrix(apply_transforms=True)

    @property
    def raw_weights_matrix(self) -> np.ndarray | JaxArray | None:
        """Deprecated: use ``matrix("weight", apply_transforms=False)``."""
        _warn_superseded_accessor("raw_weights_matrix", 'matrix("weight", apply_transforms=False)')
        return self._weights_matrix(apply_transforms=False)

    def _weights_matrix(self, apply_transforms: bool = True) -> np.ndarray | JaxArray | None:
        """Connection weights as a dense array — a thin wrapper over ``matrix("weight")``.

        It adds nothing: the pytree payload, the edge-derived fallback and the unconnected zeros all live in `matrix` now. Kept only because the deprecated properties route through it; new callers should use `matrix` directly.
        """
        return self.matrix("weight", format="dense", apply_transforms=apply_transforms)

    @property
    def weights(self):
        """Deprecated: use ``matrix("weight")``."""
        _warn_superseded_accessor("weights", 'matrix("weight")')
        return self._weights_matrix(apply_transforms=True)

    @property
    def lengths_matrix(self) -> np.ndarray | JaxArray | None:
        """Tract length matrix as numpy/JAX array.

        Returns the (N x N) matrix of physical distances (tract lengths) between brain regions in millimeters.

        Returns:
        -------
        np.ndarray or jax.Array, optional
            Tract lengths matrix (N x N) in mm, or None if no matrix/edges

        Examples:
        --------
        ```python
        net = Network.from_matrix(weights, lengths)
        L = net.lengths_matrix
        print(f"Mean length: {L.mean():.1f} mm")
        ```
        """
        if len(self.nodes) == 1:
            return np.zeros((1, 1))
        # None, not zeros: "no tract lengths" is not "every tract has length zero", and standing in a dense N x N of zeros defeats every `is not None` delay guard downstream.
        return self.matrix("length", format="dense")

    @property
    def lengths(self):
        """Tract-length matrix in millimetres (alias for `lengths_matrix`)."""
        return self.lengths_matrix

    @property
    def distances(self):
        """Tract-length matrix in millimetres (alias of `lengths`)."""
        return self.lengths_matrix

    def normalize_weights(self, equation_rhs: str | None = None) -> None:
        """Add a normalization transform for connection weights.

        Convenience wrapper for ``add_transform("weight", ...)``.

        Parameters
        ----------
        equation_rhs : str, optional
            Right-hand side of the normalization equation, written over the network's edge attributes. Defaults to min-max normalisation of ``weight``.

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        sc.normalize_weights("weight / max(weight)")  # Normalize to [0, 1]
        normalized = sc.matrix("weight")  # Returns normalized weights
        ```

        See Also:
        --------
        add_transform : Add a transform on any edge property
        """
        self.add_transform("weight", equation_rhs)

    def normalize(self) -> None:
        """Add min-max normalization of connection weights.

        Appends a transform to scale weights to [0, 1] range.
        Equivalent to ``add_transform("weight")``, whose default is that normalisation.

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        sc.normalize()
        normalized_weights = sc.matrix("weight")  # Now in [0, 1] range
        ```

        See Also:
        --------
        add_transform : Add a transform on any edge property normalize_weights : Set custom normalization equation
        """
        self.add_transform("weight")

    def hold_stored_layers(self) -> list[str]:
        """Drop the ``used:`` reference of each layer the companion holds a matrix for, and return the labels of those layers.

        For a network a run froze. The run writes each layer it read into the companion and leaves the reference on the edge, and a reference is read before the companion. Where the cohort, analysis or experiment the reference names is not at hand, as in a dataset exported on its own, this makes the layer the matrix the run read. On a network authored over a companion that stores another matrix under the label of a referenced edge, it would put that matrix in place of the reference.
        """
        store = getattr(self, "_store", None)
        if store is None:
            return []
        held = []
        for edge in self.edges or []:
            label = str(getattr(edge, "label", "") or "")
            if getattr(edge, "used", None) is not None and label in store:
                edge.used = None
                held.append(label)
        return held

    def _resident(self) -> dict:
        """The arrays held in memory, keyed by companion dataset path. Consulting it resolves nothing."""
        try:
            d = object.__getattribute__(self, "_arrays")
            if isinstance(d, dict):
                return d
        except AttributeError:
            pass
        d = {}
        object.__setattr__(self, "_arrays", d)
        return d

    def _lazy_paths(self) -> list[str]:
        """Every dataset path the companion offers, without reading one."""
        store = getattr(self, "_store", None)
        if store is None:
            return []
        # A companion that has moved or gone is a thing `repr` reports, not a thing it raises over.
        try:
            paths = [f"edges/{n}" for n in (getattr(store, "names", None) or [])]
        except (AttributeError, OSError, KeyError):
            paths = []
        for group in ("nodes", "mesh"):
            try:
                paths.extend(store.dataset_keys(group))
            except (AttributeError, OSError, KeyError):
                pass
        return paths

    @property
    def arrays(self) -> dict:
        """The materialised arrays, keyed by companion dataset path — ``edges/weight``, ``mesh/vertices``.

        This and only this is what a JAX transformation traces. What the companion offers but has not been read is listed by `repr` and reached through :meth:`materialize`.
        """
        return self._get_arrays()

    def edge_arrays(self) -> dict:
        """The resident edge matrices alone, keyed by edge name rather than companion path.

        `arrays` is keyed by path and carries meshes and edge parameters besides, so every caller that means "the matrices this network holds" reads this instead of filtering the paths itself.
        """
        return {name: value for key, value in self._get_arrays().items() if (name := _edge_name(key)) is not None}

    def set_array(self, path: str, data) -> None:
        """Hold ``data`` as the array at ``path`` (a bare name means an edge matrix).

        The one write into the resident set. A scipy sparse matrix is kept sparse; anything else becomes an ndarray. Declares no template edge — :meth:`set_matrix` does, for an edge matrix that should reach the sidecar.
        """
        self._resident()[_array_key(path)] = _resident_form(data)

    def array(self, path: str):
        """The array at ``path``, resident or read from the companion on first use; ``None`` when there is neither.

        A bare name is an edge matrix; ``mesh/vertices`` or ``nodes/coordinates`` is any dataset the companion carries. What this reads is kept, so the residency `repr` reports is exactly what has been paid for. Reads come back in their stored format. A companion matrix of a layer an edge declares with ``used:`` or ``producer:``, under any spelling of its name (:meth:`_declares_layer`), is not this network's and is not read from the companion. A layer the companion holds and cannot read raises (:func:`_read_held`), and so does a dataset it holds, such as one whose CSV is missing; a companion that cannot be opened holds nothing.
        """
        key = _array_key(path)
        if (name := _edge_name(key)) is not None:
            self._read_sourced_layers([name])
        resident = self._get_arrays()
        if key in resident:
            return resident[key]
        store = getattr(self, "_store", None)
        if store is None or self._declares_layer(self.edges, name):
            return None
        try:
            held = store.holds(key) if name is None else name in store
        except (KeyError, OSError, AttributeError):
            return None
        if not held:
            return None
        # Outside the try, so what the companion holds and cannot read raises.
        value = store.read_dataset(key) if name is None else _read_held(store, name)
        resident[key] = value
        return value

    def materialize(self, *paths: str) -> "Network":
        """A copy of this network with ``paths`` resident, and nothing else newly read.

        The explicit point at which arrays are read: ``net.materialize("weight", "length")`` reads two datasets of however many the companion holds, and the copy's `arrays` then holds exactly what a solver or a gradient will see. A bare name is an edge matrix; ``mesh/vertices`` names any dataset. An edge matrix only the explicit edges declare is built from them, untransformed, because the edges are not part of the pytree and would otherwise leave the network unconnected inside a JAX transformation. A ``delay`` the network derives from its tract lengths is not one of them: held as a matrix it would be a ``delay`` layer the network never declared (`declares_delays`). The copy shares the arrays already resident here (references, not copies) and the lazy store; its residency is its own.

        Raises ``KeyError`` for a path neither resident, in the companion, nor declared by the edges, so a typo is a typo and not an absent leaf.
        """
        import copy as _copy

        out = _copy.copy(self)
        object.__setattr__(out, "_arrays", dict(self._resident()))
        object.__setattr__(out, "_sourced_array_keys", set(self._sourced_keys()))  # what the copy reads is not read here
        for path in paths:
            if out.array(path) is not None:
                continue
            derived = _is_delay_name(path) and out.delay_source() == "lengths"
            declared = None if "/" in path or derived else out.matrix(path, apply_transforms=False)
            if declared is None:
                raise KeyError(f"{path!r} is neither resident, in the companion, nor declared by the edges of {self}")
            out.set_array(path, declared)
        return out

    def _get_arrays(self) -> dict:
        """The resident arrays, with every ``producer:`` edge resolved into them once."""
        d = self._resident()
        try:
            resolved = object.__getattribute__(self, "_producers_resolved")
        except AttributeError:
            resolved = False
        if not resolved:
            object.__setattr__(self, "_producers_resolved", True)
            try:
                self._fill_produced_matrices(d)
            except Exception:
                object.__setattr__(self, "_producers_resolved", False)  # only success latches
                raise
        return d

    def set_matrix(
        self,
        name: str,
        data,
    ) -> None:
        """Set a named edge matrix.

        Accepts dense NumPy arrays, scipy sparse matrices (CSR, COO, etc.), or any array-like that can be converted. The matrix is stored internally and a template edge is created/updated automatically so that ``save()`` writes it to the HDF5 companion. ``weight`` sets the edge ``primary_weight`` names when the network declares one, the edge `matrix("weight")` serves.

        Parameters
        ----------
        name : str
            Matrix name (e.g. ``"weight"``, ``"length"``, ``"local_connectivity"``). Used as the HDF5 group name under ``edges/``.
        data : array-like or scipy.sparse matrix
            The edge matrix to store.

        Examples:
        --------
        >>> net.set_matrix("weight", W_dense)
        >>> net.set_matrix("local_connectivity", LC_sparse_csr)
        """
        if _is_weight_name(name) and self.primary_weight:
            name = self.primary_weight
        self._get_arrays()
        self.set_array(name, data)
        self._ensure_template_edge(name)

    @property
    def matrix_names(self) -> list[str]:
        """Every edge matrix this network can serve, without reading one.

        User-set arrays first, then what the companion file declares. A name here answers ``matrix(name)``; the residency of each is a separate question, which is the point.
        """
        names = list(self.edge_arrays())
        store = getattr(self, "_store", None)
        for n in getattr(store, "names", None) or []:
            if n not in names:
                names.append(n)
        return names

    def carries(self, name: str) -> bool:
        """Whether ``matrix(name)`` would answer, decided from the header and the declaration without reading a value.

        A resident array or a companion dataset under any spelling of *name* answers. So do the explicit edges, from which ``weight`` (an edge with none counts as 1), ``length`` (declared as ``length`` or ``distance``, or the Euclidean distance between two positioned nodes) and a positive ``delay`` are built; any other name is a per-edge parameter the edges declare. ``weight`` also answers on a bare node set, where `matrix` returns zeros, because an unconnected network is a legitimate one — `has_connectome` is the question of whether anything is connected. What a backend asks before it lowers, so a missing attribute is named at the declaration rather than met as a ``None`` in the middle of a build.

        ``delay`` is the one name for which this is narrower than `matrix`: it answers for the delays a network states, as a stored layer or per edge, and not for the delay `matrix` derives from tract lengths, which is carried as ``length``. A backend that reads per-edge delays and one that reads tract lengths ask different questions of the same network, and this keeps them apart.
        """
        spellings = set(self._matrix_names(name))
        if spellings & {str(n).lower() for n in self.matrix_names}:
            return True
        placed = self._placed_edges()
        if "weight" in spellings:
            return bool(placed) or bool(self.nodes) or (self.number_of_nodes or 0) >= 1
        if not placed:
            return False
        if _is_length_name(name):
            if any(edge_param(e, "length") or edge_param(e, "distance") for e in placed):
                return True
            return any(self._compute_euclidean_distance(e.source, e.target) is not None for e in placed)
        if _is_delay_name(name):
            return self.delay_source() == "edges"
        return any(edge_param(e, name) is not None for e in placed)

    def stored_format(self, name: str) -> str | None:
        """The storage format of the matrix ``matrix(name)`` would serve — ``dense``, ``csr``, ``coo`` — from the header alone, or ``None`` when the network carries none by any spelling."""
        spellings = set(self._matrix_names(name))
        for candidate in self.matrix_names:
            if str(candidate).lower() in spellings:
                return str(self.matrix_info(candidate).format)
        return None

    @property
    def has_connectome(self) -> bool:
        """Whether anything is connected: a weight matrix in hand or on file, or explicit edges between nodes. A node set `matrix("weight")` answers with zeros is not."""
        spellings = set(self._matrix_names("weight"))
        return bool(spellings & {str(n).lower() for n in self.matrix_names}) or bool(self._placed_edges())

    def matrix_info(self, name: str):
        """Shape, dtype and storage format of one array, from the companion's header alone.

        ``name`` is an edge matrix (``"weight"``) or any dataset path the companion carries (``"mesh/vertices"``). A user-set array answers from the object in hand. Raises ``KeyError`` when nothing by that name exists.
        """
        from tvbo.specify.sources.matrix_io import ArrayInfo

        key = _array_key(name)
        arrays = self._get_arrays()
        if key in arrays:
            a = arrays[key]
            data = getattr(a, "data", a)
            return ArrayInfo(
                key,
                tuple(a.shape),
                np.dtype(getattr(a, "dtype", float)),
                str(getattr(a, "format", "dense")),
                int(getattr(data, "nbytes", 0)),
            )
        store = getattr(self, "_store", None)
        if store is None or not hasattr(store, "info"):
            raise KeyError(name)
        return store.info(name)

    def _layer_names(self, name) -> tuple:
        """The names the layer *name* goes by on this network, most specific first.

        The weights are the edge ``primary_weight`` names, then ``weight``, and that edge answers to ``weight`` as well, so one sidecar can carry several connectivity variants (band-specific reweightings, shuffled controls) and present one of them as the weights. Any other layer is spelled as :func:`_alias_group` spells it. Every lookup of a layer goes through this: a matrix and its transforms (:meth:`_matrix_names`), a layer an edge declares or sources (:meth:`_declares_layer`, :meth:`sources_layer`) and a source's entry of a layer (:meth:`_answers_to`).
        """
        primary = str(self.primary_weight or "").lower()
        if str(name).lower() not in {"weight", primary} - {""}:
            return _alias_group(name)
        return tuple(dict.fromkeys((primary or "weight", "weight")))

    def _answers_to(self, mine, theirs) -> bool:
        """Whether the layer entry *mine* this network wrote and the entry *theirs* its source loaded are one layer: both template edges, both routes or neither, and one layer under any name it goes by (:meth:`_layer_names`)."""
        if not (_is_template_edge(mine) and _is_template_edge(theirs)) or _is_route(mine) != _is_route(theirs):
            return False
        return bool(mine.label) and str(getattr(theirs, "label", "") or "").lower() in self._layer_names(mine.label)

    def _declares_layer(self, edges, name) -> bool:
        """Whether one of *edges* states where the layer *name* comes from (``used:`` / ``producer:``) under any name the layer goes by (:meth:`_layer_names`), so a source's own layer of that name yields to it."""
        if not name:
            return False
        names = self._layer_names(name)
        return any(_declares_its_matrix(e) and str(getattr(e, "label", "") or "").lower() in names for e in edges or [])

    def _matrix_names(self, name: str) -> tuple:
        """Spellings to try for a named edge matrix, most specific first: the names its layer goes by (:meth:`_layer_names`). Without a ``primary_weight`` the weights are ``weight``, and a network that holds no ``weight`` and an edge of a name a weight is often given (:data:`_FORMER_WEIGHT_NAMES`) is refused naming it."""
        if _is_weight_name(name) and not self.primary_weight:
            self._refuse_undeclared_weights()
        return self._layer_names(name)

    def _refuse_undeclared_weights(self) -> None:
        """Refuse a network that holds no ``weight`` edge, declares no ``primary_weight`` and holds an edge of a name a weight is often given (:data:`_FORMER_WEIGHT_NAMES`), which nothing would read as its weights."""
        held = {str(n).lower(): str(n) for n in self.matrix_names}
        spelled = next((held[n] for n in _FORMER_WEIGHT_NAMES if n in held), None)
        if spelled is not None and "weight" not in held:
            raise ValueError(
                f"This network holds the edge {spelled!r} and no 'weight', and declares no `primary_weight`: tvbo reads a network's weights "
                f"from its 'weight' edge, or from the edge `primary_weight` names. Declare `primary_weight: {spelled}` if {spelled!r} is its weights, "
                "or name the edge 'weight'."
            )

    def matrix(
        self,
        name: str,
        format: str | None = None,
        apply_transforms: bool = True,
        dt: float | None = None,
    ):
        """Get a named edge matrix, optionally in a specific format.

        The single canonical connectivity accessor. Resolution order: the resident `arrays`, a JAX array among them kept a JAX array whatever *format* asks (the live leaf under a transformation, transformed in ``jnp``) → the companion file, whose matrix is then kept resident → the explicit edges → ``None``. Each SOURCE is exhausted across every alias spelling before the next is consulted — precedence is between sources, and a spelling is not a precedence, so a companion file holding ``weight`` cannot shadow a user-set ``weights``.

        Being canonical means subsuming what the deprecated properties returned, so a WEIGHT target on a node set with no edges yields zeros rather than ``None``: an unconnected network is a legitimate one, and every consumer of this builds an ``(n, n)`` array from the result.

        ``delay`` is a layer like the others with one more source behind the explicit edges: a network that stores none and declares none per edge answers with tract length over conduction speed (`calculate_delays` states the order and the units).

        Two layers that are each computed from the other are refused, naming the chain (`_reading`). A declared transform whose target names no layer of this network is not looked for here: `SimulationExperiment.elaborate` refuses it once (`refuse_transforms_without_a_layer`).

        Parameters
        ----------
        name : str
            Matrix name (e.g. ``"weight"``, ``"length"``, ``"delay"``). ``weight`` and the edge ``primary_weight`` names are the weights; the spellings of a length (``lengths``, ``tractLength``) and of a delay (``delays``) resolve to the same matrix.
        format : str, optional
            Return format: ``"dense"``, ``"csr"``, ``"coo"``, ``"lil"``.
            If ``None``, returns the matrix in whatever format it is currently stored in.
        apply_transforms : bool
            Apply the declared ``transforms:`` targeting this matrix. Pass ``False`` for the raw matrix — the tvboptim codegen path does, so a frozen kit keeps raw SC in the network file and the declared op visible in the rendered script rather than hidden in this runtime.
        dt : float, optional
            The integration step a transform on ``delay`` may name as ``dt``; no other layer reads it.

        Returns:
        -------
        np.ndarray or scipy.sparse matrix or None
        """
        delay = _is_delay_name(name)
        if apply_transforms or delay:
            with _reading(self, "delay" if delay else self._layer_names(name)[0]):
                return self._matrix(name, format, apply_transforms, dt)
        return self._matrix(name, format, apply_transforms, dt)

    def _matrix(self, name: str, format: str | None, apply_transforms: bool, dt: float | None):
        """`matrix` behind its guard against a layer computed from itself."""
        from scipy import sparse
        from scipy.sparse import coo_matrix, csr_matrix, lil_matrix

        delay = _is_delay_name(name)
        weights = "weight" in self._layer_names(name)
        mat, unheld = (self._delays(dt=dt, apply_transforms=apply_transforms)[0], None) if delay else self._stored(name)
        if mat is None:
            if weights:
                mat = self._weights_from_edges()
            elif _is_length_name(name):
                mat = self._lengths_from_edges()

        # No edges is zero weights, not absent ones: a single-node model and an uncoupled ensemble are both legitimate, and every consumer builds an (n, n) array from this.
        _unconnected = False
        if mat is None and weights:
            if unheld is not None:
                raise _unheld_weight(unheld, getattr(self, "_store", None))
            n = len(self.nodes) if self.nodes else (self.number_of_nodes or self.number_of_regions or 0)
            if n > 0:
                mat, _unconnected = np.zeros((n, n), dtype=np.float64), True

        if mat is None:
            return None
        live = isinstance(mat, JaxArray)

        # A declared transform describes real connectivity; over an all-zero stand-in a normalisation like `W / mean(W[W > 0])` yields nan rather than zeros.
        if apply_transforms and not _unconnected and not delay:
            for t in self.transforms_for(name):
                mat = self._apply_transform(
                    mat if live else mat.toarray() if sparse.issparse(mat) else np.asarray(mat),
                    t,
                )

        if format is None or live:
            return mat
        elif format == "dense":
            return mat.toarray() if sparse.issparse(mat) else np.asarray(mat)
        elif format == "csr":
            return csr_matrix(mat)
        elif format == "coo":
            return coo_matrix(mat)
        elif format == "lil":
            return lil_matrix(mat)
        else:
            raise ValueError(f"Unknown format: {format!r}")

    def _stored(self, name: str):
        """``(matrix, unheld)``: the matrix *name* as the network holds it, resident or in the companion file, under any name its layer goes by, or ``None``, and the name of a layer the companion declares without holding it, or ``None``. `matrix`'s first two sources, with no fallback to the explicit edges and no transform applied."""
        candidates = self._matrix_names(name)
        self._read_sourced_layers(candidates)
        arrays = self._get_arrays()
        store = getattr(self, "_store", None)

        def _spelled(names):
            """The first candidate among ``names``, exact match before case-folded.

            The case-folded pass is what makes a sidecar spelling lengths ``tractLength`` resolvable at all.
            """
            names = list(names)
            for cand in candidates:
                if cand in names:
                    return cand
            folded = {}
            for k in names:
                folded.setdefault(str(k).lower(), k)
            for cand in candidates:
                if cand in folded:
                    return folded[cand]
            return None

        found = _spelled(self.edge_arrays())
        if found is not None:
            return arrays[_array_key(found)], None
        if store is None:
            return None, None
        found = _spelled(getattr(store, "names", None) or getattr(store, "arrays", {}).keys())
        if found is None:
            return None, None
        # A declared layer the companion does not hold reads as it would in memory, and only a weight that would be served as zeros raises, in `matrix`; a layer it holds is read, and an error reading it is raised.
        if found not in store:
            return None, found
        mat = arrays[_array_key(found)] = _read_held(store, found)
        return mat, None

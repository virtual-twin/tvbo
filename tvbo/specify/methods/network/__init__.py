"""The behaviour of a `Network`: the structural connectivity (weights and tract lengths), parcellation, nodes, edges and declarative transforms of a virtual brain, with the loaders that read one from the curated database, a sidecar and its companion, or BIDS derivatives, the JAX pytree registration that lets it flow through a differentiable simulation, and the graph-Laplacian coupling primitives.

Attached to the generated ``Network`` by ``hatch_build``, so every construction path — a recipe, a nested member of an experiment, a hand-built object — yields the one class. The public import location stays `tvbo.specify.datamodel.Network`.
"""

import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from pydantic import model_validator

from tvbo import configure_jax_backend as _cfg_jax
from tvbo.explore.database import (
    record_name,
)
from tvbo.explore.database.networks import (
    no_curated_network_at,
)
from tvbo.specify.methods._runtime import Shared, datamodel_module
from tvbo.specify.methods.network.atlases import AtlasRegions
from tvbo.specify.methods.network.bids import (
    BidsFiles,
    parcellation_spec,
)
from tvbo.specify.methods.network.catalogue import (
    Catalogue,
)
from tvbo.specify.methods.network.delays import Delays
from tvbo.specify.methods.network.edges import (
    EdgeList,
    is_template_edge,
    two_sources,
)
from tvbo.specify.methods.network.generated import Generated
from tvbo.specify.methods.network.graph import Graphs
from tvbo.specify.methods.network.layers import (
    Layers,
    LazyMaterializationWarning,
    resident_form,
)
from tvbo.specify.methods.network.nodes import (
    NodeList,
)
from tvbo.specify.methods.network.references import References
from tvbo.specify.methods.network.selection import NodeSelection
from tvbo.specify.methods.network.sources import (
    Sources,
    backfill_name_from_iri,
    network_ref_string,
)
from tvbo.specify.methods.network.transforms import Transforms
from tvbo.specify.methods.network.trials import (
    Trials,
    realised_per_trial,
)
from tvbo.specify.pytree import Pytree, static_record, static_spec
from tvbo.specify.records import keyed_items
from tvbo.specify.sources.origin import constructing_as_written, current_source_dir
from tvbo.specify.sources.yaml_loader import resolve_edge_var_aliases

_cfg_jax()

if TYPE_CHECKING:
    from tvbo.specify.datamodel import Network


try:
    from bids.layout import BIDSLayout  # noqa: F401  # optional dep probe

    connectome_data = None
    available_connectomes = []
except ImportError:
    connectome_data = None
    available_connectomes = []


class NetworkMethods(
    EdgeList,
    Layers,
    Transforms,
    Delays,
    NodeList,
    NodeSelection,
    Trials,
    Sources,
    Generated,
    References,
    BidsFiles,
    Catalogue,
    AtlasRegions,
    Graphs,
    Shared,
    Pytree,
):
    """A brain network: parcellation, connectome, per-node dynamics, and coupling.

    The spatial substrate of a `SimulationExperiment`. A `Network` ties an atlas/parcellation to a tractogram (structural connectivity matrix + optional path lengths) and, optionally, per-node `Dynamics` overrides and node-level coupling parameters.

    Construct inline, by IRI (resolved against the curated database), or from a NumPy / pandas matrix via [`Network.from_matrix`](#tvbo.specify.datamodel.Network.from_matrix).

    Examples:
        ```python
        net = Network(
            parcellation={"atlas": {"iri": "tvbo:DesikanKilliany"}},
            tractogram={"iri": "tvbo:dTOR"},
        )
        ```

    See the [Network specification](/2-specify/Networks/Network.qmd) for the slot-by-slot reference.
    """

    COLLECTION = "networks"

    @model_validator(mode="before")
    @classmethod
    def _spellings(cls, data):
        """The spellings only a network's own constructor can read, folded before the dialect.

        A top-level ``iri`` names a curated network as this network's source: the class has no ``iri`` slot, so it becomes the ``data_file`` reference `_resolve_from_data_file` loads. An ``iri`` that addresses no curated network is refused, and so is one beside a file source the network names itself (``data_file``, ``edge_matrix_files``, ``bids_dir``). A string ``parcellation`` is the atlas of that name, and a parcellation or tractogram naming an atlas by ``iri`` takes the curated record's name, which the generated classes require. The edge-variable aliases fold under ``edges`` and ``edge_template`` only, where ``target_variable`` means the edge's variable rather than an event's. A per-node ``dynamics`` entry takes the conveniences every load path applies to a model.
        """
        if not isinstance(data, dict):
            return data
        data = dict(data)
        iri = data.pop("iri", None)
        if iri:
            path = cls._resolve_network_iri(iri)
            if path is None:
                raise FileNotFoundError(no_curated_network_at(iri))
            beside = next((slot for slot in ("data_file", "edge_matrix_files", "bids_dir") if data.get(slot)), None)
            if beside:
                raise ValueError(two_sources(f"`iri: {iri}`", f"`{beside}: {data[beside]}`"))
            data["data_file"] = path
        if isinstance(data.get("parcellation"), str):
            data["parcellation"] = parcellation_spec(data["parcellation"])
        if isinstance(data.get("edge_matrix_files"), list):
            data["edge_matrix_files"] = [{"path": e} if isinstance(e, str) else e for e in data["edge_matrix_files"]]
        if isinstance(data.get("parcellation"), dict):
            parc = data["parcellation"] = dict(data["parcellation"])
            if parc.get("iri") and not parc.get("atlas"):
                parc["atlas"] = {"name": record_name(parc["iri"], "BrainAtlas")}
            backfill_name_from_iri(parc, "BrainAtlas", nested_key="atlas")
        if isinstance(data.get("tractogram"), dict):
            data["tractogram"] = dict(data["tractogram"])
            backfill_name_from_iri(data["tractogram"])
        resolve_edge_var_aliases(data.get("edges"))
        resolve_edge_var_aliases(data.get("edge_template"))
        if isinstance(data.get("dynamics"), dict):
            from tvbo.specify.sources.yaml_loader import resolve_dynamics_aliases

            for member in data["dynamics"].values():
                if isinstance(member, dict):
                    resolve_dynamics_aliases(member)
        return data

    def model_post_init(self, context) -> None:
        """Settle a network built in Python. One a document loader builds is settled by the loader once the whole document is in hand, so until then the record reads as written."""
        if not constructing_as_written():
            self.settle()

    @classmethod
    def from_matrix(
        cls,
        weights: np.ndarray | None = None,
        lengths: np.ndarray | None = None,
        labels: list[str] | None = None,
        **kwargs: Any,
    ) -> "Network":
        """Create a Network from named edge-property matrices.

        This is a convenience constructor for creating networks from matrix representations. For performance, matrices are stored directly and edges are generated lazily only when needed.

        Any keyword argument whose value is array-like (ndarray, sparse matrix, or nested sequence) is treated as a named edge-property matrix and stored via ``set_matrix``. All other keyword arguments are forwarded to the ``Network`` constructor.

        Parameters
        ----------
        weights : np.ndarray, optional
            Connection weight matrix (N x N). Stored as ``"weight"``.
        lengths : np.ndarray, optional
            Tract length matrix (N x N). Stored as ``"length"``.
        labels : list of str, optional
            Node labels. If not provided, uses "node_0", "node_1", etc.
        **kwargs : Any
            Keyword arguments that are array-like are stored as named edge matrices (e.g. ``sc=mat`` → ``set_matrix("sc", mat)``).
            Everything else is passed to the Network constructor.

        Returns:
        -------
        Network
            New Network with nodes derived from labels and matrices stored for efficient access.

        Examples:
        --------
        ```python
        import numpy as np
        from tvbo import Network

        # Simple 3-node network
        W = np.array([[0, 0.5, 0.3],
                      [0.2, 0, 0.4],
                      [0.1, 0.6, 0]])
        network = Network.from_matrix(W, labels=["A", "B", "C"])
        network.plot_graph()

        # With tract lengths
        L = np.array([[0, 10, 15],
                      [10, 0, 8],
                      [15, 8, 0]])
        network = Network.from_matrix(W, lengths=L)

        # Arbitrary named edge properties
        sc = np.array([[0, 1], [1, 0]])
        fc = np.array([[1, 0.8], [0.8, 1]])
        network = Network.from_matrix(sc=sc, fc=fc, primary_weight="sc", labels=["L", "R"])
        network.plot_overview()
        ```
        """
        from scipy import sparse

        def _is_matrix(v):
            """Check if value is array-like (ndarray, sparse, or nested list)."""
            if isinstance(v, np.ndarray) or sparse.issparse(v):
                return True
            if isinstance(v, (list, tuple)) and len(v) > 0:
                return isinstance(v[0], (list, tuple, np.ndarray))
            return False

        # Separate matrix kwargs from constructor kwargs
        matrix_kwargs = {}
        ctor_kwargs = {}
        for k, v in kwargs.items():
            if _is_matrix(v):
                matrix_kwargs[k] = v
            else:
                ctor_kwargs[k] = v

        # Collect all matrices to infer n_nodes
        all_matrices = {}
        if weights is not None:
            all_matrices["weight"] = weights
        if lengths is not None:
            all_matrices["length"] = lengths
        all_matrices.update(matrix_kwargs)

        if not all_matrices:
            raise ValueError("At least one matrix must be provided.")

        # Infer n_nodes from the first matrix
        first = next(iter(all_matrices.values()))
        if sparse.issparse(first):
            n_nodes = first.shape[0]
        else:
            first = np.asarray(first)
            n_nodes = first.shape[0]

        if labels is None:
            labels = [f"node_{i}" for i in range(n_nodes)]

        # Create explicit nodes (cheap - only N objects)
        nodes = [datamodel_module().Node(id=i, label=labels[i]) for i in range(n_nodes)]

        # Build the network with nodes only - matrices stored separately for performance
        instance = cls(
            nodes=nodes,
            edges=[],  # Don't create Edge objects - too slow for large networks
            number_of_nodes=n_nodes,
            **ctor_kwargs,
        )

        # Store all matrices via set_matrix for unified storage
        for name, data in all_matrices.items():
            instance.set_matrix(name, data)

        return instance

    # NOTE: the canonical `observations` property is defined later in this class (source-agnostic: resolves BIDS-loaded and inline-store data, keyed by `observational_measures`).

    @staticmethod
    def _read_edge_matrix_file(edge_files) -> np.ndarray:
        """The weight matrix an ``edge_matrix_files`` entry holds, receiver-row like every matrix a Network takes (``W[i, j]`` is the weight of the edge j -> i).

        The entry is a `File` (a bare path is spelled as one by the constructor); its path resolves against the recipe being loaded, its ``dims`` orient the matrix by name and its ``delimiter`` overrides the one the suffix means. One file is the weight matrix; more than one, a file without a path, a keyed file with no ``weight`` at its root, a non-square or non-finite matrix, or an asymmetric one with no dims declared is refused by name rather than read partially (`tvbo.specify.sources.array_formats.read_array`).
        """
        from tvbo.specify.sources.array_formats import read_array

        files = list(edge_files if isinstance(edge_files, (list, tuple)) else [edge_files])
        if len(files) != 1:
            raise ValueError(f"`edge_matrix_files` holds the one weight matrix; got {len(files)} files: {files}.")
        entry = files[0]
        if not entry.path:
            raise ValueError(f"`edge_matrix_files` entry {entry!r} names no `path`.")
        fpath = entry.path
        source_dir = current_source_dir()
        if source_dir and not os.path.isabs(fpath):
            fpath = os.path.join(source_dir, fpath)
        try:
            return read_array(fpath, "weight", dims=entry.dims or None, delimiter=entry.delimiter).values
        except KeyError as e:
            raise ValueError(f"`edge_matrix_files` {fpath!r}: {e.args[0]}") from None

    def load_matrix(
        self,
        weights: np.ndarray,
        lengths: np.ndarray | None = None,
        labels: list[str] | None = None,
    ) -> "Network":
        """Load weight/length matrices into existing network (preserves coupling).

        Use this instead of from_matrix when you need to update connectivity data while keeping the network's coupling definitions intact.

        Parameters
        ----------
        weights : np.ndarray
            Connection weight matrix (N x N).
        lengths : np.ndarray, optional
            Tract length matrix (N x N).
        labels : list of str, optional
            Node labels. Updates nodes if provided.

        Returns:
        -------
        Network
            Self (for chaining).
        """
        weights = resident_form(weights)
        n_nodes = weights.shape[0]

        self.set_array("edges/weight", weights)
        if lengths is not None:
            self.set_array("edges/length", lengths)

        # Update node count
        self.number_of_nodes = n_nodes
        self.number_of_regions = n_nodes

        # Update nodes if labels provided
        if labels is not None:
            self.nodes = [datamodel_module().Node(id=i, label=labels[i]) for i in range(n_nodes)]

        return self

    @classmethod
    def from_string(cls, yaml_string: str, **kwargs: Any) -> "Network":
        """Create a Network from a YAML string.

        This is a convenience constructor for creating networks directly from YAML specifications, commonly used in notebooks and scripts.

        Parameters
        ----------
        yaml_string : str
            YAML string defining the network with nodes and edges.
        **kwargs : Any
            Additional keyword arguments passed to Network constructor.

        Returns:
        -------
        Network
            New Network parsed from the YAML string.

        Examples:
        --------
        ```python
        from tvbo import Network

        network = Network.from_string('''
        label: MyNetwork
        nodes:
          - id: 0
            label: NodeA
            dynamics: Oscillator
          - id: 1
            label: NodeB
            dynamics: Excitable
        edges:
          - source: 0
            target: 1
            weight: 0.5
        ''')
        print(network.label)
        ```
        """
        from tvbo.specify.sources import yaml_loader

        network = yaml_loader.loads(yaml_string, cls)
        network.settle()
        return network

    # ── File I/O (§12.4) ─────────────────────────────────────────

    @classmethod
    def from_file(cls, path: str | Path, **kwargs) -> "Network":
        """Load from YAML/JSON sidecar with lazy binary companion.

        The sidecar goes through the loader ``SimulationExperiment.from_file`` and ``SimulationStudy.from_file`` use, so ``!include`` fragments, ``<<:`` merge keys and anchors work here exactly as in a recipe, and relative paths resolve against the sidecar's own directory.
        Supports HDF5, Zarr, and CSV companions, and a self-describing ``.h5``/``.zarr`` on its own.
        Arrays are NOT loaded into memory — loaded lazily on first access.

        Parameters
        ----------
        path : str or Path
            Path to a YAML or JSON sidecar, or to a self-describing ``.h5``/``.zarr``.

        Returns:
        -------
        Network
            Network with lazy array references.

        Examples:
        --------
        >>> net = Network.from_db("dk87")
        >>> net.number_of_nodes       # metadata: instant, no I/O
        87
        >>> net.matrix("weight").shape  # arrays: loaded on first access
        (87, 87)
        """
        from tvbo.specify.sources.network_io import load_network

        return load_network(path)

    @classmethod
    def from_tvb_zip(cls, zip_path: str | Path) -> "Network":
        """Import from TVB connectivity ZIP (weights.txt + tract_lengths.txt).

        Parameters
        ----------
        zip_path : str or Path
            Path to TVB connectivity ZIP file.

        Returns:
        -------
        Network
            Network with arrays loaded, ready for ``save()``.

        Examples:
        --------
        >>> net = Network.from_tvb_zip("connectivity_76.zip")
        >>> net.number_of_nodes
        76
        """
        from tvbo.generate.backends.tvb.connectivity import from_tvb_zip

        return from_tvb_zip(zip_path)

    @classmethod
    def from_tvb(cls, connectivity) -> "Network":
        """Import a live TVB Connectivity object.

        Lossless conversion preserving all TVB fields (weights, lengths, centres, cortical flags, areas, hemispheres, conduction speed).

        Parameters
        ----------
        connectivity : tvb.datatypes.connectivity.Connectivity
            Configured TVB Connectivity instance.

        Returns:
        -------
        Network
            Network with arrays loaded, ready for ``save()``.

        Examples:
        --------
        >>> from tvb.datatypes.connectivity import Connectivity
        >>> conn = Connectivity.from_file()
        >>> net = Network.from_tvb(conn)
        >>> net.number_of_nodes
        76
        """
        from tvbo.generate.backends.tvb.connectivity import from_tvb

        return from_tvb(connectivity)

    @classmethod
    def from_tvb_surface(cls, connectivity, surface, region_mapping):
        """Create a multi-level Network from TVB surface simulation data.

        Produces two linked networks:

        1. **Region-level** (parent): from TVB Connectivity
        2. **Vertex-level** (child): mesh + region_mapping linking vertices to regions via hierarchical ``node_mapping``

        Parameters
        ----------
        connectivity : tvb.datatypes.connectivity.Connectivity
            Configured TVB Connectivity (region-level).
        surface : tvb.datatypes.surfaces.Surface
            TVB CorticalSurface with vertices and triangles.
        region_mapping : tvb.datatypes.region_mapping.RegionMapping
            TVB RegionMapping (vertex → region).

        Returns:
        -------
        tuple[Network, Network]
            ``(region_network, surface_network)``

        Examples:
        --------
        >>> from tvb.datatypes.connectivity import Connectivity
        >>> from tvb.datatypes.surfaces import CorticalSurface
        >>> from tvb.datatypes.region_mapping import RegionMapping
        >>> conn = Connectivity.from_file()
        >>> surf = CorticalSurface.from_file()
        >>> rmap = RegionMapping.from_file()
        >>> region_net, surface_net = Network.from_tvb_surface(conn, surf, rmap)
        """
        from tvbo.generate.backends.tvb.connectivity import from_tvb_surface

        return from_tvb_surface(connectivity, surface, region_mapping)

    # ── Save / Export ─────────────────────────────────────────────

    def save(
        self,
        path: str | Path,
        binary_format: str = "h5",
        sidecar_format: str = "yaml",
    ):
        """Save as sidecar + binary companion.

        Sidecar is written via LinkML yaml_dumper or json_dumper — always schema-valid output, no manual serialization.

        Parameters
        ----------
        path : str or Path
            Output path for sidecar.
        binary_format : str
            "h5" (default) or "zarr".
        sidecar_format : str
            "yaml" (default) or "json".

        Examples:
        --------
        >>> net.save("output/")                                     # dir → BIDS filename
        >>> net.save("output/dk87.yaml")                           # YAML + HDF5
        >>> net.save("output/dk87.yaml", sidecar_format="json")     # JSON + HDF5
        >>> net.save("output/dk87.yaml", binary_format="zarr")      # YAML + Zarr
        """
        from tvbo.specify.sources.network_io import save_network

        path = Path(path)
        if path.is_dir() or str(path).endswith("/"):
            sidecar_ext = ".json" if sidecar_format == "json" else ".yaml"
            bids_name = self.bids_filename
            if bids_name is None:
                label = getattr(self, "label", None) or "network"
                bids_name = f"{label}{sidecar_ext}"
            bids_stem = Path(bids_name).with_suffix("").with_suffix("")
            path = path / bids_stem.with_suffix(sidecar_ext)

        save_network(self, path, binary_format, sidecar_format)
        # Remember save path so it can be used as a reference string
        object.__setattr__(self, "_save_path", str(Path(path).name))

    # ── BIDS filename ─────────────────────────────────────────────

    # ── Platform retrieval (§12.8) ────────────────────────────────

    # Keep nodes and regions synchronized on assignment
    def __setattr__(self, name: str, value: Any) -> None:
        # Accept Network objects for parent_network
        if name == "parent_network" and value is not None:
            if isinstance(value, datamodel_module().Network):
                object.__setattr__(self, "_parent_network_obj", value)
                value = network_ref_string(value)

        super_setattr = super().__setattr__

        super_setattr(name, value)

    def to_yaml(self, filepath: str | None = None) -> str:
        """This network as YAML, written to *filepath* where one is given, whose path is then returned. The files it names are named from there."""
        with self._naming_files_from(Path(filepath).parent if filepath else None):
            return super().to_yaml(filepath)

    # ---- JAX pytree: flatten/unflatten ----
    _STATIC_SPEC_HELD_OUT: ClassVar[tuple[str, ...]] = ("weight", "length", "parcellation", "edges", "data_file", "bids_dir")
    """Slots the static spec omits: the matrices travel as leaves, the edge declarations hold non-deterministic `Parameter` strings, and the loading slots would make `_pytree_build` re-resolve from disk."""

    def _pytree_leaves(self) -> dict:
        """The resident arrays, keyed by companion path: this network's JAX children.

        JAX flattens a dict by sorted key, so the order arrays were materialised in never retraces and the key set is the treedef: `materialize("weight", "gain")` and `materialize("gain", "weight")` compile once, `materialize("weight")` compiles again. Every resident array is a leaf whatever its shape or dtype — a `(276, 16384)` leadfield and a `(327684, 3)` vertex array as much as the connectome — so `jax.grad` returns a cotangent for each float one and, with ``allow_int=True``, a `float0` for integer topology.

        Nothing is read here. A network whose companion offers arrays it has not materialised flattens to an empty set and warns, because the solver would then trace nothing and read the connectome as a constant inside the trace; under ``TVBO_JAX_STRICT`` that is an error. A scipy sparse matrix is refused by name: it is not a JAX type, and converting it here would decide a treedef the caller never asked for.
        """
        from scipy import sparse

        arrays = self.arrays
        for key, value in arrays.items():
            if sparse.issparse(value):
                raise TypeError(
                    f"{self}: arrays[{key!r}] is a scipy sparse matrix, which is not a JAX type. Materialise it as a BCOO or a dense array before entering a JAX transformation."
                )
        if not arrays and self._lazy_paths():
            message = f"{self} flattens with nothing materialised; its companion offers {', '.join(self._lazy_paths())}. Call materialize() before entering a JAX transformation, or the connectome is read as a constant inside the trace."
            if os.environ.get("TVBO_JAX_STRICT"):
                raise RuntimeError(message)
            warnings.warn(message, LazyMaterializationWarning, stacklevel=3)
        return arrays

    def _pytree_static(self) -> str:
        """The spec as canonical JSON, without the slots `_STATIC_SPEC_HELD_OUT` names — compared as a string, which is what keeps treedef equality cheap."""
        return static_spec(self, self._STATIC_SPEC_HELD_OUT)

    @classmethod
    def _pytree_build(cls, static: str, leaves: dict) -> "Network":
        """The spec rebuilt from its JSON, the children installed as the resident arrays.

        The arrays are installed as they arrive — tracers under a transformation — and `matrix` keeps a JAX array a JAX array, its declared transforms applied in ``jnp``, so what a traced computation reads is the leaf JAX gave it and never a pre-trace attribute.
        """
        obj = static_record(cls, static)
        object.__setattr__(obj, "_arrays", dict(leaves))
        return obj

    def as_data_file_reference(self, data_file: str):
        """A compact datamodel ``Network`` that points at *data_file* and still IS this network.

        Freezing a connectome writes its matrices to a companion file and replaces the network in the rendered spec with this reference, so what travels beside ``data_file`` has to be everything the reloaded network needs in order to behave identically: the inline coupling / transforms / parameters, the scalar identity, the measure declarations — ``Network.observations`` and the structural resolution gate on those, so a companion holding ``BoldCorrelation`` data is invisible unless the reference also declares ``observational_measures: [BoldCorrelation]`` — and the ``parcellation``, which names the atlas that a ``by_label`` node crosswalk resolves against. Carrying the parcellation cannot re-expand the node set, because ``data_file`` makes the loader defer connectivity to the companion store. The ``realisation`` travels too, and on a network realised per trial so does its ``graph_generator``: the companion holds trial 0's realisation, and each trial's realisation builds from the generator and the seeded transforms again (:meth:`trial_realisations`), so a kit run from the frozen spec integrates the realisations the recipe does.

        Note that ``observations`` is deliberately NOT copied: it is a runtime view over the companion's measures, not a schema slot, and ``observational_measures`` is what reconstructs it.

        A layer this network reads through ``used:`` and has not read under its current binding (:meth:`unread_sourced_layers`) has no values in the companion, so the reference keeps the declared template edges and the reloaded network reads that layer per run again. One that was read is in the companion as the bound subject's array, as a result's provenance needs it. An explicit edge between two nodes is never copied: it comes back from the companion's sidecar, and beside ``data_file`` it would read as connectivity already in hand, so the companion would not be opened.

        The reference is built as written: it names a companion that may not exist yet, and resolving it is the reloaded network's job.
        """
        from tvbo.specify.sources.origin import as_written

        with as_written():
            ref = datamodel_module().Network(data_file=data_file)
        for key, value in keyed_items(getattr(self, "coupling", None), "coupling"):
            ref.coupling[key] = value
        if getattr(self, "transforms", None):
            ref.transforms = list(self.transforms)
        unread = set(self.unread_sourced_layers())
        if unread:
            ref.edges = [
                edge
                for edge in self.edges
                if is_template_edge(edge)
                and getattr(edge, "producer", None) is None
                and (getattr(edge, "used", None) is None or str(edge.label) in unread)
            ]
        if getattr(self, "parameters", None):
            for key, value in dict(self.parameters).items():
                ref.parameters[key] = value
        for field in (
            "label",
            "descriptor",
            "number_of_nodes",
            "distance_unit",
            "time_unit",
            "structural_measures",
            "observational_measures",
            "parcellation",
            "realisation",
        ):
            value = getattr(self, field, None)
            if value is not None:
                setattr(ref, field, list(value) if isinstance(value, (list, tuple)) else value)
        if realised_per_trial(self):
            ref.graph_generator = self.graph_generator
        return ref

    def __str__(self) -> str:
        parc = getattr(self, "parcellation", None)
        if parc and hasattr(parc, "atlas") and hasattr(parc.atlas, "name"):  # type: ignore[attr-defined]
            return f"Network-{parc.atlas.name}({self.number_of_regions})"  # type: ignore[attr-defined]
        return f"Network(N={self.number_of_regions})"

    def __repr__(self) -> str:
        """The network, and which of its arrays are resident and which are still on disk.

        The difference between the two lists is the answer to "why did this script use 40 GB" — or why it did not.
        """
        resident = sorted(self._resident())
        lazy = sorted(set(self._lazy_paths()) - set(resident))
        parts = [self.__str__()]
        if resident:
            parts.append("resident: " + ", ".join(resident))
        if lazy:
            parts.append("lazy: " + ", ".join(lazy))
        return " | ".join(parts)

    def execute(
        self,
        format: str = "tvb",
        target=None,
        threshold_percentile: float = 85,
        **kwargs,
    ) -> Any:
        """Convert connectome to simulator-specific format.

        Parameters
        ----------
        format : str, default="tvb"
            Target format: ``"tvb"``, ``"networkx"``, or ``"tvboptim"``.
        target : Network, optional
            Target network for bipartite projection graphs (used with ``format="networkx"`` when a gain matrix exists).
        threshold_percentile : float, default=85
            Keep only gain edges above this percentile (networkx only).
        **kwargs
            Extra arguments forwarded to the adapter. For tvboptim:

            - ``delays=False`` — force a ``DenseGraph`` without delays.
            - ``return_type="graph"`` — return only the graph object.
            - ``return_type="network"`` (default) — return a full tvboptim
              ``Network`` (requires ``dynamics`` and ``coupling`` kwargs).
            - ``dynamics`` — tvboptim dynamics instance.
            - ``coupling`` — tvboptim coupling instance(s).
            - ``noise`` — tvboptim noise instance (optional).

            For tvb, ``time_unit`` is the clock of the run the connectivity is built for (`tvbo.generate.backends.tvb.connectivity.to_tvb`), ms unless given.

        Returns:
        -------
        Any
            Connectivity object in the specified format.
        """
        if format == "tvb":
            from tvbo.generate.backends.tvb.connectivity import to_tvb

            return to_tvb(self, **kwargs)
        elif format == "networkx":
            return self._build_networkx_graph(
                target=target,
                threshold_percentile=threshold_percentile,
            )
        elif format.lower() in ("tvboptim", "tvb-optim"):
            from tvbo.generate.backends.tvboptim.adapter import to_tvboptim

            return to_tvboptim(self, **kwargs)
        raise ValueError(f"Format {format!r} not supported. Valid formats: tvb, networkx, tvboptim.")

    # ── Node mapping (hierarchical composition) ─────────────────────

    # ── Generalized edge / matrix API ─────────────────────────────

"""Where a network that names a source takes its nodes and layers from: a file, a BIDS folder, a parcellation, another network."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from tvbo.explore.database import curated_key, local_name, record_name
from tvbo.explore.database.networks import NETWORK_DIR
from tvbo.specify.methods._runtime import _dm
from tvbo.specify.methods.network.catalogue import _normative_layers, _normative_network
from tvbo.specify.methods.network.delays import _default_conduction_speed, _ensure_conduction_speed
from tvbo.specify.methods.network.edges import _is_listed_edge, _read_or_listed
from tvbo.specify.methods.network.trials import _TRIAL, realised_per_trial
from tvbo.specify.records import is_unset, to_dict
from tvbo.specify.sources.matrix_io import csv_link_slots, declared_arrays, file_slots, is_csv
from tvbo.specify.sources.origin import current_source_dir

if TYPE_CHECKING:
    from tvbo.specify.datamodel import Network


_READING: ContextVar[tuple] = ContextVar("tvbo_network_reading", default=())


@contextmanager
def _reading(network, layer: str):
    """Mark the transformed *layer* of *network* as being read for the block, and raise where it already is.

    A transform may read any other layer, and a derived ``delay`` reads the tract lengths, so two layers can each be computed from the other (a transform on ``length`` that reads a ``delay`` derived from the lengths). Such a read never ends; the error names the chain of layers instead.
    """
    chain, key = _READING.get(), (id(network), layer)
    if key in chain:
        cycle = " → ".join([name for _, name in chain[chain.index(key) :]] + [layer])
        raise ValueError(
            f"`{layer}` of {network} is computed from itself ({cycle}): a transform reads a layer that is derived from the one it rewrites. Store the layer the transform reads as a matrix of its own, or write the transform over the layers it is derived from."
        )
    token = _READING.set((*chain, key))
    try:
        yield
    finally:
        _READING.reset(token)


@contextmanager
def _source_dir_on_path(source_dir):
    """Temporarily prepend ``source_dir`` to ``sys.path`` so modules living beside a study YAML (graph builders, transform callables) import by bare name.

    Skips insertion when ``source_dir`` is falsy or already on the path, and only removes what it added.
    """
    src = str(Path(source_dir).resolve()) if source_dir else None
    added = bool(src) and src not in os.sys.path
    if added:
        os.sys.path.insert(0, src)
    try:
        yield
    finally:
        if added:
            try:
                os.sys.path.remove(src)
            except ValueError:
                pass


def _reference_from(folder: Path, target: Path) -> str:
    """*target* as a record in *folder* names it: relative to *folder*, or absolute when the two share no directory below the filesystem root, as on another volume or drive."""
    try:
        shared = os.path.commonpath([target, folder])
    except ValueError:
        return str(target)
    return str(target) if shared == target.anchor else os.path.relpath(target, folder)


def _vocabularies_from(name: str | None, parameters: dict) -> list[str]:
    """*name* and each parameter of *parameters* it reaches up a hierarchy of vocabularies: a vocabulary's ``parent``, the codes giving its entries their parents, then those codes' ``levels``, the vocabulary above, and so on, each once."""
    reached = []
    while name in parameters and name not in reached:
        reached.append(name)
        name = getattr(parameters[name], "parent", None) or getattr(parameters[name], "levels", None)
    return reached


def _network_ref_string(net: "Network") -> str:
    """Extract a serializable reference string from a Network object.

    Resolution order:
    1. ``_save_path`` — filename from the most recent ``save()`` call
    2. ``data_file`` — companion filename (strip extension, add ``.yaml``)
    3. ``label`` — human-readable label
    4. Raise ``ValueError`` — can't derive a reference
    """
    # 1. Explicit save path (set by save())
    try:
        sp = object.__getattribute__(net, "_save_path")
        if sp:
            return str(sp)
    except AttributeError:
        pass
    # 2. data_file companion (dk_sc.h5 → dk_sc.yaml)
    df = getattr(net, "data_file", None)
    if df:
        return str(Path(df).with_suffix(".yaml").name)
    # 3. Label
    lbl = getattr(net, "label", None)
    if lbl:
        return str(lbl)
    raise ValueError(
        "Cannot derive a reference string for the parent Network. "
        "Either save it first (net.save(...)), set its label, or pass "
        "a string path instead."
    )


def _backfill_name_from_iri(obj: Any, cls_name: str | None = None, nested_key: str | None = None) -> None:
    """If ``obj`` (or ``obj[nested_key]``) is a dict with ``iri`` but no ``name``, set ``name`` to the :func:`~tvbo.explore.database.record_name` of the curated *cls_name* record the IRI addresses. Mutates in place."""
    if obj is None:
        return
    target = obj
    if nested_key is not None:
        target = obj.get(nested_key) if isinstance(obj, dict) else getattr(obj, nested_key, None)
    if not isinstance(target, dict):
        return
    if target.get("name"):
        return
    iri = target.get("iri")
    if not iri:
        return
    target["name"] = record_name(iri, cls_name)


class Sources:
    """The resolution of a network's nodes and layers from the source it names."""

    def settle(self, source_dir: str | Path | None = None) -> None:
        """Give this network what it runs with, from what it declares; idempotent, and a no-op once resolved.

        ``number_of_nodes`` and the nodes list are made to agree, a count alone making up placeholder nodes; an ``edge_matrix_files`` matrix fixes the count and loads as the weight layer; a network declaring no ``conduction_speed`` takes the default; the connectivity is materialised by `_resolve` against *source_dir*, the directory of the recipe being loaded when none is given, which also applies the nodes declared by ``label``; and a network with no nodes, no count and no source is a single node, a runtime default the record itself never states. A network a loader read with a companion attached takes that single node before resolving, so a sidecar that lists no node beside a companion storing more is refused as listing none. The count the network states beside its source, unless it lists its own nodes, is kept as the number of the source's nodes it keeps (`_keep_stated_count`).
        """
        if getattr(self, "_resolved", False):
            return
        declares_its_nodes = bool(self.nodes) and not self._nodes_declared_by_label()
        object.__setattr__(self, "_declares_its_nodes", declares_its_nodes)
        object.__setattr__(self, "_stated_count", None if declares_its_nodes else self.number_of_nodes or None)
        weights = self._weights_from_edge_matrix_files()
        self._sync_node_count()
        if getattr(self, "_store", None) is not None and not self.nodes and not self.number_of_nodes:
            self._one_placeholder_node()
        if weights is not None and not self._declares_layer(self.edges, "weight"):
            self.set_matrix("weight", weights)
        _ensure_conduction_speed(self)
        source_dir = str(source_dir) if source_dir else current_source_dir()
        if source_dir:
            object.__setattr__(self, "_source_dir", source_dir)
        self._resolve(source_dir=source_dir)
        if not self.nodes and not self.number_of_nodes:
            self._one_placeholder_node()

    def _weights_from_edge_matrix_files(self):
        """The matrix ``edge_matrix_files`` names, with ``number_of_nodes`` set from it; ``None`` when none is named. It is a source: it loads beside layer entries and routes, and not beside a listed graph."""
        if not self.edge_matrix_files:
            return None
        listed = [e for e in self.edges or [] if _is_listed_edge(e)]
        if listed:
            raise ValueError(_read_or_listed(f"`edge_matrix_files: {self.edge_matrix_files}`", listed))
        weights = self._read_edge_matrix_file(self.edge_matrix_files)
        self.number_of_nodes = weights.shape[0]
        return weights

    # Canonical resolver                                                   #
    def _is_materialized(self) -> bool:
        """Return True when this Network already carries connectivity data.

        A Network is "materialized" if it has cached weight matrices, a lazy array store (h5 companion), or an edge it lists between two of its own nodes. A layer entry only names, sources or produces a layer and a route runs to another network, so a network whose edges are all of those holds no connectivity and its source still loads. Used by ``_resolve`` to short-circuit when no further loading is required.
        """
        return self._holds_arrays() or any(_is_listed_edge(e) for e in getattr(self, "edges", None) or [])

    def _holds_arrays(self) -> bool:
        """Whether connectivity is already attached: a resident edge matrix or a lazy array store."""
        return any(k.startswith("edges/") for k in self._resident()) or getattr(self, "_store", None) is not None

    def _named_source(self) -> str | None:
        """The source this network names for its connectivity, as the recipe spells it, or None.

        A ``parcellation`` is not one here: beside a listed graph it says which atlas the listed nodes are from, and loads nothing.
        """
        if self.data_file and Path(str(self.data_file)).resolve().is_relative_to(NETWORK_DIR):
            return f"`iri: {Path(str(self.data_file)).stem}`"
        for slot in ("data_file", "bids_dir"):
            if getattr(self, slot, None):
                return f"`{slot}: {getattr(self, slot)}`"
        if self._has_graph_generator():
            return f"`graph_generator: {getattr(self.graph_generator, 'type', None) or getattr(self.graph_generator, 'name', None)}`"
        return None

    def _resolve(self, source_dir: str | Path | None = None) -> None:
        """Materialise this Network's connectivity from its declarative spec.

        Single source of truth for "given the YAML, populate the matrices".
        Idempotent: a successful resolution sets ``self._resolved = True`` and subsequent calls are no-ops. Safe to call from ``Network.__init__``, ``Network.from_file``, and from ``SimulationExperiment.from_datamodel`` via a one-line hook.

        Resolution order (first match wins):

        1. Already materialised (cached weights / store / explicit edges): mark resolved and return.
        2. ``data_file`` companion (.h5 / .zarr + .yaml sidecar): load lazily via `tvbo.specify.sources.network_io.load_network`.
        3. ``bids_dir`` BEP017 directory: route through ``from_bids`` and copy matrices onto self.
        4. ``graph_generator.builder`` Callable: invoke (added in A2). While a network realised per trial builds the realisation of one trial (:meth:`trial_realisations`), its generator comes first, ahead of a ``data_file`` that holds trial 0's.
        5. ``parcellation``, with its ``tractogram`` and the network's ``bids`` entities, on a network that lists no node of its own: the curated network they name (:meth:`_resolve_from_parcellation`), refused when none matches. On a network that lists its nodes, a ``parcellation`` and a ``bids`` block are metadata and load nothing.
        6. None of the above: no-op (Network must have been constructed via explicit ``nodes``/``edges`` or ``Network.from_matrix``).

        Once the source has delivered, a node list whose length is not the side of the layers stored for it is refused (:meth:`_check_stored_node_count`), a ``number_of_nodes`` the network states is the number of the source's nodes it keeps (:meth:`_keep_stated_count`), and a declared ``node_selection`` restricts the network to the nodes it keeps (:meth:`_apply_node_selection`) before anything below reads a node or an array. A node list the network wrote beside the source has to be the nodes it then holds (:meth:`_check_listed_nodes`).

        Whichever source loads, what the network lists beside it is read by its kind (:meth:`_keep_authored_edges`). A layer entry that states where its matrix comes from (``used:`` / ``producer:``) replaces the source's layer of that name under any spelling, and the source fills the nodes and every other layer. A layer entry that only names its layer keeps the slots it states on the source's matrix. A route to another network is kept. An edge between two of the network's own nodes is a listed graph, and beside a source it is refused, naming both.

        Parameters
        ----------
        source_dir
            Directory used to resolve relative paths in ``data_file`` or ``bids_dir``. When ``None``, paths are taken as absolute or resolved against ``cwd``. Callers loading from a YAML file should pass the YAML's parent directory.
        """
        if getattr(self, "_resolved", False):
            return
        self._stash_declared_nodes()
        self._take_written_count()
        # 1. Macro connectivity: skip when already materialised.
        listed = [e for e in self.edges or [] if _is_listed_edge(e)]
        if listed and not self._holds_arrays() and self._named_source():
            raise ValueError(_read_or_listed(self._named_source(), listed))
        recorded, listed = self._labels_beside_applied_selection(), self._listed_labels()
        generated = sourced = False
        if not self._is_materialized() or self._companion_holds_dropped_nodes():
            authored = list(self.edges or [])
            if _TRIAL.get() is not None and realised_per_trial(self) and self._has_graph_generator():
                generated = True  # a trial builds from its generator, ahead of a frozen companion that holds trial 0's
                self._resolve_from_graph_generator(source_dir)
            elif getattr(self, "data_file", None):
                self._resolve_from_data_file(source_dir)
                sourced = True
            elif getattr(self, "bids_dir", None):
                self._resolve_from_bids_dir(source_dir)
                sourced = True
            elif self._has_graph_generator():
                generated = True
                self._resolve_from_graph_generator(source_dir)
            elif getattr(self, "parcellation", None) and not getattr(self, "_declares_its_nodes", False):
                self._resolve_from_parcellation()
                sourced = True
            self._keep_authored_edges(authored)
        self._check_stored_node_count()
        if sourced:
            self._keep_stated_count()
        self._apply_node_selection(generated=generated, recorded=recorded)
        if sourced:
            self._check_kept_count()
        if sourced and recorded is None:
            self._check_listed_nodes(listed)
        # 2. Multi-scale resolution (idempotent no-ops when unused). Runs whether or not macro connectivity was already materialised so a DB-loaded network still gets its node_template / subnetworks / sourced parameters expanded.
        self._apply_declared_nodes()
        self._expand_node_template()
        self._resolve_subnetworks(source_dir)
        self._resolve_parameter_sources(source_dir)
        self._check_levels()
        self._check_per_node_lengths()
        self._resolved = True
        object.__setattr__(self, "_count_set", self.number_of_nodes)

    def invalidate_resolution(self) -> None:
        """Drop everything ``_resolve`` materialised, so the next access rebuilds it.

        Resolution is idempotent and latches, which is what stops a network being rebuilt on every access — and what makes a spec edited AFTER load silently inert. A caller that changes the declaration (a ``--set`` on a graph_generator parameter, a swapped parcellation) has to say so, or the run reports the new value and integrates the old matrix. A node selection this object applied is taken back (:meth:`_undo_node_selection`), so the rebuild selects again from what the source delivers; a random subset it drew leaves the count the network states, from which the rebuild draws again (:meth:`_keep_stated_count`). What the ``used:`` references read is dropped with the rest, so they are read again for the nodes the rebuild keeps. A ``number_of_nodes`` written on the network since it was resolved, before or after this call, is the count the rebuild keeps (:meth:`_take_written_count`).
        """
        self._take_written_count()
        drawn = self._draws_a_subset()
        self._undo_node_selection()
        if drawn:
            self.number_of_nodes = self._stated_count  # the count it states, from which the rebuild draws again
        for attr in ("_resolved", "_producers_resolved"):
            object.__setattr__(self, attr, False)
        object.__setattr__(self, "_store", None)
        object.__setattr__(self, "_arrays", {})
        object.__setattr__(self, "_sourced_array_keys", set())
        object.__setattr__(self, "_reference_cache", {})
        object.__setattr__(self, "_count_set", self.number_of_nodes)

    @staticmethod
    def _resolve_network_iri(iri: str) -> str | None:
        """Resolve a curated-network IRI to its YAML sidecar path.

        Resolves the network the IRI addresses (:func:`tvbo.explore.database.curated_key`: an unscoped name or a ``networks/`` one, while a scope of another folder addresses none) against the network registry. Returns the absolute sidecar path, or ``None`` when the IRI addresses no curated network; a network named by such an IRI is refused (:func:`no_curated_network_at`). Only the registry's ``FileNotFoundError`` means no curated network: an IRI that several networks answer to raises, and so does a missing database.
        """
        local = curated_key(iri, "Network")
        if local is None:
            return None
        from tvbo.explore.database import resolve as registry_resolve

        try:
            return str(registry_resolve("Network", local))
        except FileNotFoundError:
            return None

    def _resolve_from_data_file(self, source_dir: str | Path | None) -> None:
        """Populate self from a companion .h5/.zarr sidecar referenced by ``self.data_file``."""
        data_file = Path(self.data_file)
        base = Path(source_dir) if source_dir else Path.cwd()
        if not data_file.is_absolute():
            data_file = (base / data_file).resolve()
        from tvbo.specify.sources.network_io import CONNECTIVITY_SLOTS, load_network, read_embedded_metadata

        # A self-describing companion carries its own metadata, so it needs no sidecar.
        if data_file.suffix in (".h5", ".zarr") and read_embedded_metadata(data_file) is None:
            sidecar = data_file.with_suffix(".yaml")
            if not sidecar.exists():
                raise FileNotFoundError(f"No YAML sidecar found for {data_file}")
        else:
            sidecar = data_file

        loaded = load_network(sidecar)
        for attr in CONNECTIVITY_SLOTS:  # the file's connectivity wins; what the record states in any other slot stays
            val = getattr(loaded, attr, None)
            if val is not None:
                setattr(self, attr, val)
        store = getattr(loaded, "_store", None)
        if store is not None:
            self._store = store
        self._take_unstated(loaded)
        self._resident().update(loaded._resident())
        self._take_declarations(loaded, with_arrays=False)
        for _, record, slot, _ in csv_link_slots(self):
            setattr(record, slot, None)  # the record data_file names holds its CSV links, and the store reads them
        self._read_files_from(base)

    def _read_files_from(self, folder: Path) -> None:
        """Note that ``data_file``, as it names it now, and each CSV this network's records name were read relative to *folder*, which a record of this network written into another folder then names (:meth:`_naming_files_from`)."""
        object.__setattr__(self, "_files_read", (str(self.data_file), Path(folder).resolve()))

    @contextmanager
    def _naming_files_from(self, folder: Path | None):
        """Within the block, ``data_file`` and each file of one array this network's records name (:func:`~tvbo.specify.sources.matrix_io.file_slots`) name the file they were read at as a record written into *folder* names it (:func:`_reference_from`). Nothing changes for *folder* ``None``, for a network read from no file or whose ``data_file`` was assigned since, and for a name that is absolute."""
        read = getattr(self, "_files_read", None)
        named = []
        if folder is not None and read is not None and read[0] == str(self.data_file):
            named = file_slots(self)
        written = [getattr(record, slot) for record, slot in named]
        for (record, slot), name in zip(named, written, strict=True):
            if not Path(str(name)).is_absolute():
                setattr(record, slot, _reference_from(Path(folder).resolve(), (read[1] / str(name)).resolve()))
        try:
            yield
        finally:
            for (record, slot), name in zip(named, written, strict=True):
                setattr(record, slot, name)

    def _take_unstated(self, source: "Network") -> None:
        """Take each slot of *source*'s record that this network leaves unset or at its default, and each entry of a keyed slot (``parameters``, ``coupling``, ...) that it does not hold or holds as the default conduction speed, so a network read through a record keeps what the record states: its ``label``, ``bids``, ``parcellation``, ``tractogram``, a surface's ``mesh``, ``parent_network`` and ``node_mapping``. ``data_file`` stays this network's own reference."""
        import copy

        defaults = {"conduction_speed": _default_conduction_speed()}
        for name, field in _dm().Network.model_fields.items():
            theirs = getattr(source, name, None)
            if name == "data_file" or is_unset(theirs):
                continue
            mine = getattr(self, name, None)
            if isinstance(mine, dict):
                for key, value in theirs.items():
                    if mine.get(key) in (None, defaults.get(key)):
                        mine[key] = copy.deepcopy(value)
            elif is_unset(mine) or mine == field.get_default(call_default_factory=True):
                setattr(self, name, copy.deepcopy(theirs))

    def _resolve_from_bids_dir(self, source_dir: str | Path | None) -> None:
        """Populate self from a BEP017 BIDS directory at ``self.bids_dir``: its nodes and its matrices. The directory declares no edges, so the ones this network authored stay."""
        bids_dir = Path(self.bids_dir)
        if not bids_dir.is_absolute():
            base = Path(source_dir) if source_dir else Path.cwd()
            bids_dir = (base / bids_dir).resolve()
        # Reuse the from_bids classmethod, then copy its state onto self.
        atlas = None
        if self.parcellation:
            parc = self.parcellation
            atlas_obj = parc.get("atlas") if isinstance(parc, dict) else getattr(parc, "atlas", None)
            atlas = atlas_obj.get("name") if isinstance(atlas_obj, dict) else getattr(atlas_obj, "name", None)
        loaded = type(self).from_bids(
            bids_dir,
            atlas=atlas,
            structural_measures=list(self.structural_measures) if self.structural_measures else None,
            observational_measures=list(self.observational_measures) if self.observational_measures else None,
            primary_weight=self.primary_weight,
        )
        for attr in ("nodes", "number_of_nodes"):
            val = getattr(loaded, attr, None)
            if val is not None:
                setattr(self, attr, val)
        for cache in ("_bids_dir", "_store"):
            v = getattr(loaded, cache, None)
            if v is not None:
                object.__setattr__(self, cache, v)
        self._resident().update(loaded._resident())
        # Carry over the parcellation that from_bids inferred from the BIDS filenames, so the atlas resolves (and centres can be looked up by label) even when the source YAML named no parcellation.
        if getattr(self, "parcellation", None) is None:
            loaded_parc = getattr(loaded, "parcellation", None)
            if loaded_parc is not None:
                try:
                    self.parcellation = loaded_parc
                except Exception:  # noqa: BLE001
                    object.__setattr__(self, "parcellation", loaded_parc)

        self._attach_node_attributes(bids_dir)

    def _resolve_from_parcellation(self) -> None:
        """Populate self from a parcellation + tractogram normative DB lookup.

        The curated network the database holds for them and the network's other BIDS entities (:func:`_normative_network`) gives the weights, the lengths and the labelled, positioned nodes, and each array it declares as its own, with its declaration (:meth:`_take_declarations`), such as each Schaefer2018 parcel's functional network. Each node's hemisphere then comes from its atlas's terminology (:meth:`_declare_hemispheres`). So the network describes itself as the atlas does, and a save of it reads back without the atlas. A lookup that matches no curated network is refused, naming the entities and what the database holds nearest (:func:`no_curated_network_with`), and so is one that matches several, naming them and the entities that tell them apart (:func:`_several_curated_networks_with`), and a parcellation that names no atlas. It runs only on a network that lists no nodes of its own (:meth:`_resolve`), so the nodes it finds are at most the placeholders of a count, which the curated network's replace.
        """
        parc = self.parcellation
        atlas = parc.get("atlas") if isinstance(parc, dict) else getattr(parc, "atlas", None)
        atlas_name = None
        if atlas is not None:
            atlas_name = atlas.get("name") if isinstance(atlas, dict) else getattr(atlas, "name", None)
            if not atlas_name:
                iri = atlas.get("iri") if isinstance(atlas, dict) else getattr(atlas, "iri", None)
                if iri:
                    atlas_name = record_name(iri, "BrainAtlas")
        if not atlas_name:
            raise ValueError(
                "This network names a parcellation with no atlas, so it names no curated network, and lists no nodes of its own: name the atlas (`parcellation: {atlas: {name: ...}}`), or list the nodes (`nodes`)."
            )

        tractogram = self.tractogram
        trk_name = None
        if tractogram is not None:
            trk_name = tractogram.get("name") if isinstance(tractogram, dict) else getattr(tractogram, "name", None)
            if not trk_name:
                iri = tractogram.get("iri") if isinstance(tractogram, dict) else getattr(tractogram, "iri", None)
                if iri:
                    trk_name = local_name(iri)
        trk_name = trk_name or "dTOR"

        from tvbo.specify.sources.cohort import short_entities

        # The network's other BIDS entities (seg-, scale-, desc-, ...) tell apart the curated networks of one atlas and tractogram.
        bids_meta = getattr(self, "bids", None)
        entities = {
            **(short_entities(bids_meta) if bids_meta is not None else {}),
            "atlas": str(atlas_name),
            "rec": str(trk_name),
        }
        normative = _normative_network(entities)
        w_arr, l_arr = _normative_layers(normative)
        sc_nodes = normative.nodes or None

        n_nodes = w_arr.shape[0]
        if l_arr is not None and l_arr.shape[0] != n_nodes:
            import warnings

            warnings.warn(
                f"Weight matrix ({n_nodes}x{n_nodes}) and length matrix "
                f"({l_arr.shape[0]}x{l_arr.shape[1]}) have different sizes. "
                f"Using minimum size.",
                stacklevel=2,
            )
            n_nodes = min(n_nodes, l_arr.shape[0])
            w_arr = w_arr[:n_nodes, :n_nodes]
            l_arr = l_arr[:n_nodes, :n_nodes]

        if sc_nodes and len(sc_nodes) >= n_nodes:
            # Preserve the sidecar's region labels + MNI positions so the network is keyed by region (alignment by label, never by position) for downstream by_label / crosswalk consumers. Slice in case a weight/length size mismatch truncated n_nodes above.
            self.nodes = sc_nodes[:n_nodes]
        else:
            self.nodes = [_dm().Node(id=i, label=f"region_{i}") for i in range(n_nodes)]
        if not self.edges:
            self.edges = []
        self.number_of_nodes = n_nodes
        self.set_array("edges/weight", w_arr)
        if l_arr is not None:
            self.set_array("edges/length", l_arr)
        self._take_declarations(normative, with_arrays=True)
        self._declare_hemispheres()

    def _take_declarations(self, source: "Network", *, with_arrays: bool) -> None:
        """Declare here each array *source* declares as its own (:func:`~tvbo.specify.sources.matrix_io.declared_arrays`), and the vocabulary each one's ``levels`` names with the vocabularies above it (:func:`_vocabularies_from`), wherever this network declares no parameter of that name; with *with_arrays*, also hold each such array, read from *source*, for a network that keeps none of *source*'s store."""
        import copy

        vocabularies = source.parameters or {}
        for path, (scope, param) in declared_arrays(source).items():
            owner = self._template_parameters() if scope == "node" else self.parameters
            owner.setdefault(param.name, copy.deepcopy(param))
            for name in _vocabularies_from(getattr(param, "levels", None), vocabularies):
                self.parameters.setdefault(name, copy.deepcopy(vocabularies[name]))
            if with_arrays and (value := source.array(path)) is not None:
                self.set_array(path, value)

    def _resolve_subnetworks(self, source_dir: str | Path | None) -> None:
        """Materialize each node's ``subnetwork`` into a resolved ``Network``.

        For every node carrying a subnetwork spec (dict or partially built object), construct a `Network` and resolve it — which runs the subnetwork's own ``graph_generator`` (e.g. RandomReservoir → the recurrent matrix W_int). Idempotent: already-resolved Network instances are left untouched.
        """
        for node in self.nodes or []:
            sub = getattr(node, "subnetwork", None)
            if sub is None:
                continue
            if isinstance(sub, _dm().Network) and getattr(sub, "_resolved", False):
                continue
            if isinstance(sub, _dm().Network):
                sub._resolve(source_dir=source_dir)
                continue
            # dict or datamodel Network → build the enhanced subclass, which resolves its graph_generator during construction; `to_dict` states an enum by its text, which the constructor reads back.
            spec = sub if isinstance(sub, dict) else to_dict(sub)
            node.subnetwork = _dm().Network(**spec)

    def _resolve_parameter_sources(self, source_dir: str | Path | None) -> None:
        """Populate network ``parameters`` declared via ``source`` + ``measure``.

        A parameter such as ``cortical_gradient`` may point at a curated Network (``source``: an IRI / path) and name a per-node ``measure`` carried by that network's nodes (``measure``: e.g. ``megalpha``). This loads the referenced network and gathers the per-node measure values into a 1-D array on this network's nodes (:meth:`_measure_on_own_nodes`), stored on ``parameter.value``. A no-op for ordinary scalar parameters, and for a parameter whose ``source`` is the CSV a CSV save wrote for its array, which is this network's own and is read through its companion.
        """
        params = getattr(self, "parameters", None)
        if not params:
            return
        for name, param in params.items():
            source = getattr(param, "source", None)
            measure = getattr(param, "measure", None)
            if not source or not measure or is_csv(str(source)):
                continue
            if isinstance(getattr(param, "value", None), (list, np.ndarray)):
                continue  # already materialised
            found = self._load_measure_from_source(source, measure, source_dir)
            if found is not None:
                param.value = self._measure_on_own_nodes(
                    *found, what=f"network parameter {name!r} (`source: {source}`)", measure=measure
                )

    @classmethod
    def _load_measure_from_source(
        cls,
        source: str,
        measure: str,
        source_dir: str | Path | None = None,
    ) -> tuple[list, np.ndarray] | None:
        """Load a per-node ``measure`` array from a referenced network ``source``.

        ``source`` is resolved as (1) a curated-network IRI via the registry, (2) a path relative to ``source_dir``, or (3) an absolute path. The named measure is read from each node's ``parameters[measure]`` value.
        Returns the referenced network's node labels and the 1-D ``ndarray`` of their values, in its node order, or ``None`` when the source cannot be resolved.
        """
        path = cls._resolve_network_iri(source)
        if path is None:
            cand = Path(source)
            if not cand.is_absolute() and source_dir is not None:
                cand = (Path(source_dir) / cand).resolve()
            path = str(cand) if cand.exists() else None
        if path is None:
            return None

        # from_file → load_network already resolves the network on construction; the explicit _resolve() is a harmless idempotent guard.
        net = cls.from_file(path)
        net._resolve()
        vals = []
        for node in net.nodes or []:
            node_params = getattr(node, "parameters", None) or {}
            p = node_params.get(measure) if hasattr(node_params, "get") else None
            # Per the docstring, return None (don't crash) when any node lacks a usable scalar value for the measure: missing parameter, None value, or a non-scalar (e.g. vector) value that float() can't accept.
            val = getattr(p, "value", None) if p is not None else None
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                return None
            vals.append(float(val))
        return (net.node_labels, np.asarray(vals)) if vals else None

    def _measure_on_own_nodes(self, labels, values, *, what: str, measure: str) -> np.ndarray:
        """*values*, one per node of the referenced network labelled *labels*, on this network's nodes.

        By label, as written, when the referenced network carries every label of this one once, whatever the two counts: a network that carries some of its source's nodes (``node_selection``) or the same nodes in another order reads each node's own value. The values are taken in the referenced network's order only from a network with as many nodes that shares no label with this one (another nomenclature for the same nodes). Any other source is refused: one that lacks a label of this network, with both counts and the labels it lacks, also when it shares the others, and one that carries a label more than once.
        """
        own = [str(label) for label in self.node_labels]
        at = {str(label): i for i, label in enumerate(labels)}
        lacking = [label for label in own if label not in at]
        if not lacking and len(at) == len(labels):
            return np.asarray([values[at[label]] for label in own])
        if len(values) == len(own) and not at.keys() & set(own):
            return values
        if lacking:
            raise ValueError(
                f"{what} reads {len(values)} values of {measure!r} for a network of {len(own)} nodes, and the referenced network has no node labelled {lacking[:6]}{', ...' if len(lacking) > 6 else ''}. A measure is read in the source's order only from a network with as many nodes that shares no label with this one; otherwise it is aligned by label."
            )
        raise ValueError(
            f"{what} reads {len(values)} values of {measure!r} for a network of {len(own)} nodes, and the referenced network carries a label more than once, so the values cannot be aligned by label."
        )

    @property
    def parent_network_obj(self) -> Optional["Network"]:
        """The parent Network object, if assigned via object reference.

        Returns ``None`` when ``parent_network`` was set as a plain string path or was never set.
        """
        try:
            return object.__getattribute__(self, "_parent_network_obj")
        except AttributeError:
            return None

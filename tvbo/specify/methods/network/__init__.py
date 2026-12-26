"""The behaviour of a `Network`: the structural connectivity (weights and tract lengths), parcellation, nodes, edges and declarative transforms of a virtual brain, with the loaders that read one from the curated database, a sidecar and its companion, or BIDS derivatives, the JAX pytree registration that lets it flow through a differentiable simulation, and the graph-Laplacian coupling primitives.

Attached to the generated ``Network`` by ``hatch_build``, so every construction path — a recipe, a nested member of an experiment, a hand-built object — yields the one class. The public import location stays `tvbo.specify.datamodel.Network`.
"""

import math
import numbers
import os
import warnings
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Optional, Union

import jax.numpy as jnp
import jax.scipy as jsp
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from jax import Array as JaxArray
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pydantic import model_validator

from tvbo import _configure_jax_backend as _cfg_jax
from tvbo.explore.database import (
    carries,
    curated_key,
    database_dir,
    iri_for,
    list_entries,
    local_name,
    record_iri,
    record_name,
    refuse_archived,
    renamed_stems,
    stem_entities,
    told_apart,
)
from tvbo.specify.elaboration.connections import edge_param, transform_target
from tvbo.specify.equations.text import mathematical_values
from tvbo.specify.methods._runtime import YamlDocument, _dm
from tvbo.specify.pytree import Pytree, static_record, static_spec
from tvbo.specify.records import is_unset, keyed_items, normalize_params, to_dict
from tvbo.specify.sources.matrix_io import csv_link_slots, declared_arrays, file_slots, is_csv, named_entries
from tvbo.specify.sources.origin import constructing_as_written, current_source_dir
from tvbo.specify.sources.yaml_loader import resolve_edge_var_aliases

_cfg_jax()

if TYPE_CHECKING:
    from tvbo.specify.datamodel import Matrix, Network


NETWORK_DIR = database_dir("Network")

_RANDOM_SEED: ContextVar[int | None] = ContextVar("tvbo_network_random_seed", default=None)
_TRIAL: ContextVar[int | None] = ContextVar("tvbo_network_trial", default=None)
_READING: ContextVar[tuple] = ContextVar("tvbo_network_reading", default=())


def _holds_tract(lengths) -> bool:
    """Whether *lengths* hold a tract: some length above zero. An array that is not NumPy's cannot be looked at here and counts as holding one."""
    return lengths is not None and not (isinstance(lengths, np.ndarray) and not np.any(lengths > 0))


class NoDelays(ValueError):
    """A network holds neither a delay nor a tract length to read delays from; a reader that integrates such a network without delays catches this and no other error."""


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
def drawing_from(seed: int | None):
    """Within the block, a network that keeps a random subset of its source's nodes draws it from *seed*, the ``execution.random_seed`` of the experiment building it. ``None`` states nothing, so the block sees whatever an enclosing one stated."""
    if seed is None:
        yield
        return
    token = _RANDOM_SEED.set(int(seed))
    try:
        yield
    finally:
        _RANDOM_SEED.reset(token)


def _random_seed() -> int:
    """The seed a network's random subset is drawn from: the one :func:`drawing_from` states, else the ``random_seed`` an experiment's ``execution`` defaults to."""
    seed = _RANDOM_SEED.get()
    return _dm().ExecutionConfig.model_fields["random_seed"].default if seed is None else seed


def realised_per_trial(network) -> bool:
    """Whether *network* is built anew for each trial of an ``n_trials`` ensemble (``realisation: trial``)."""
    return "trial" in str(getattr(network, "realisation", None) or "")


def _same_node_data(a, b) -> bool:
    """Whether two values of a node record (:meth:`NetworkMethods._node_record`) agree: numbers to a relative 1e-9, so a record frozen on one machine equals its rebuild on another whose math library rounds the last bit differently, and everything else exactly."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_node_data(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(map(_same_node_data, a, b))
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return math.isclose(a, b, rel_tol=1e-9) or (math.isnan(a) and math.isnan(b))
    return bool(np.all(a == b))


def trial_seed(seed: int, trial: int) -> int:
    """The seed a seeded part of a network realised per trial is called with for trial *trial*: numpy's `SeedSequence` of the declared *seed* and the trial index, a 32-bit integer that depends on that pair alone, never on the other trials or the order they run in."""
    return int(np.random.SeedSequence([int(seed), int(trial)]).generate_state(1)[0])


@contextmanager
def _realising(trial: int):
    """Within the block, a network realised per trial builds the realisation of trial *trial*."""
    token = _TRIAL.set(int(trial))
    try:
        yield
    finally:
        _TRIAL.reset(token)


def _realised_trial(network) -> int | None:
    """The trial whose realisation *network* builds: the one :func:`_realising` names, else trial 0, which the base run integrates and a result freezes beside it; None on a network built once per run."""
    return (_TRIAL.get() or 0) if realised_per_trial(network) else None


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


def _fill_unstated(mine, theirs) -> None:
    """Give the layer entry *mine* every slot it does not state from *theirs*, the source's entry of the same layer; a keyed collection (``parameters``, ``events``) gains the keys it lacks.

    The entry states the slots in its ``model_fields_set``, so a slot written at its default still wins. A slot filled here is left out of that set, as nobody wrote it, so the next source a rebuild loads fills it again.
    """
    for name in type(mine).model_fields:
        own, other = getattr(mine, name), getattr(theirs, name)
        if name == "label":
            continue
        if isinstance(own, dict) and isinstance(other, dict):
            for key, value in other.items():
                own.setdefault(key, value)
            continue
        if name not in mine.model_fields_set:
            setattr(mine, name, other)
            mine.__pydantic_fields_set__.discard(name)


_LENGTH_TARGETS = ("length", "lengths")
_DELAY_TARGETS = ("delay", "delays")
_FORMER_WEIGHT_NAMES = ("weights", "sc", "streamlinecount", "streamlinedensity")
"""Names a weight is often given that tvbo does not read as the weights (register WT1): a network that holds an edge of one of them and neither a ``weight`` edge nor a ``primary_weight`` is refused naming it, and so is a transform aimed at one no layer of the network has, since either would otherwise read as an unconnected network."""


def _is_weight_name(name) -> bool:
    """Whether *name* is ``weight``, the edge a network's weights are read from unless its ``primary_weight`` names another (:meth:`Network._matrix_names`)."""
    return str(name).lower() == "weight"


def _companion_name(store) -> str:
    """The file name of the companion *store* reads, for an error to name."""
    return getattr(getattr(store, "_path", None), "name", "its companion")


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


def _array_key(name: str) -> str:
    """The companion dataset path an array is kept under: ``weight`` is ``edges/weight``, a path is itself."""
    return name if "/" in name else f"edges/{name}"


def _resident_form(data):
    """``data`` as the resident set holds it: a scipy sparse matrix stays sparse, anything else becomes an ndarray.

    Callers pass loaded matrices through this rather than ``np.asarray``, which wraps a sparse matrix in a 0-d object array.
    """
    from scipy import sparse

    return data if sparse.issparse(data) else np.asarray(data)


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


def _default_conduction_speed():
    """The conduction speed a network holds when it states none."""
    return _dm().Parameter(name="conduction_speed", label="v", value=3.0, unit="mm_per_ms")


def _merge_partial_node(node, spec: dict, *, override: bool) -> None:
    """Merge the partial node *spec* into the materialised *node*.

    The spec is constructed first, so every value is the typed object the datamodel builds, never its raw mapping, and each call builds its own, so no two nodes share one. A ``subnetwork`` is the exception: it stays a copy of its mapping, which :meth:`Network._resolve_subnetworks` builds into a tvbo ``Network``. Keyed collections (``parameters``, ``state``, ``events``) merge key by key and other fields as a whole. *override* says which spec it is: a node declared by label is constructed as a ``Node`` and replaces a value the node holds, and a template is constructed as a ``NodeTemplate``, which refuses a per-node slot, and yields to it.
    """
    import copy

    fields = {k: v for k, v in spec.items() if k != "subnetwork"}
    partial = _dm().Node(**{**fields, "id": node.id}) if override else _dm().NodeTemplate(**fields)
    for field in (k for k in spec if k not in ("id", "label")):
        current = getattr(node, field, None)
        value = spec[field] if field == "subnetwork" else getattr(partial, field)
        if field != "subnetwork" and isinstance(value, dict) and isinstance(current, dict):
            current.update(value if override else {k: v for k, v in value.items() if k not in current})
        elif override or is_unset(current):
            setattr(node, field, copy.deepcopy(value) if field == "subnetwork" else value)


def _generated_positions(positions, n_nodes: int) -> list:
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
    return [_dm().Coordinate(x=float(x), y=float(y), z=float(z)) for x, y, z in xyz]


def _edge_name(key: str) -> str | None:
    """The edge a companion path names, or ``None`` where it names something else — the inverse of :func:`_array_key`.

    ``edges/weight`` is the ``weight`` edge; ``mesh/vertices`` and ``edges/weight/edge_parameters/length`` are not edge matrices, and a caller that reads the resident keys as edge names offers them as matrices nothing can serve.
    """
    return key[len("edges/") :] if key.startswith("edges/") and key.count("/") == 1 else None


def _is_length_name(name) -> bool:
    """Whether *name* spells the tract-length property."""
    low = str(name).lower()
    return low in _LENGTH_TARGETS or low in _LENGTH_MEASURES


def _is_delay_name(name) -> bool:
    """Whether *name* spells the conduction-delay property."""
    return str(name).lower() in _DELAY_TARGETS


def _alias_group(name) -> tuple:
    """Every spelling of the edge property *name* names, canonical spellings first: the tract length has several, the delay has two, and every other name, ``weight`` among them, is its own.

    The ONE place spellings are grouped. `Network.matrix` resolves a matrix through it and `Network.transforms_for` selects transforms through it, so a lookup and its transform cannot disagree about whether two names mean the same property. Which edge a network's weights are is the network's own declaration (:meth:`Network._matrix_names`).
    Names are lowercase; callers match source keys case-insensitively.
    """
    if _is_length_name(name):
        return _LENGTH_TARGETS + tuple(sorted(_LENGTH_MEASURES.difference(_LENGTH_TARGETS)))
    if _is_delay_name(name):
        return _DELAY_TARGETS
    return (str(name).lower(),)


def _warn_superseded_accessor(old: str, new: str) -> None:
    """Emit the deprecation for a connectivity accessor superseded by `Network.matrix`."""
    warnings.warn(
        f"Network.{old} is deprecated; use Network.{new} instead.",
        DeprecationWarning,
        stacklevel=3,
    )


def graph_laplacian(M):
    """Combinatorial graph Laplacian ``L = W - diag(rowsum(W))`` of a weight matrix.

    A standard network primitive (diffusive coupling operator): every row of ``L`` sums to zero. Referenced declaratively from a `Network.transforms` entry via ``callable: {module: tvbo.specify.methods.network, name: graph_laplacian}`` — e.g. for a delay/diffusion-coupled Hopf network whose coupling matrix is the Laplacian of the (normalised) connectome. Cannot be expressed in the elementwise symbolic transform path because it needs a diagonal built from the row sums.
    """
    return M - jnp.diag(M.sum(axis=1))


def normalized_graph_laplacian(M):
    """Graph Laplacian of the max-normalised weight matrix: ``L(W / max(W))``.

    The coupling operator for a diffusion-coupled network whose global coupling strength ``G`` is expressed in the max-normalised connectome scale (so ``G`` stays O(0.01–0.1) regardless of the raw streamline-count magnitude). Referenced via ``callable: {module: tvbo.specify.methods.network, name: normalized_graph_laplacian}``.
    Equivalent to the reference two-liner ``W = W / W.max(); L = W - diag(W.sum(1))``.
    """
    return graph_laplacian(M / jnp.max(M))


def max_row_sum_normalized(M):
    """The weight matrix divided by its largest row sum, ``W / max(rowsum(W))``.

    The normalisation the multiscale DBS network models used: the strongest total input any node receives becomes 1, so the global coupling ``G`` is expressed against the largest afferent load rather than against the largest single edge. Referenced via ``callable: {module: tvbo.specify.methods.network, name: max_row_sum_normalized}``. A row sum is not expressible in the elementwise symbolic transform path, which is why this is a callable.
    """
    return M / jnp.max(M.sum(axis=1))


try:
    from bids.layout import BIDSLayout  # noqa: F401  # optional dep probe

    connectome_data = None
    available_connectomes = []
except ImportError:
    connectome_data = None
    available_connectomes = []


_LEGACY_ATLAS_NAMES = {
    "Schaefer1000": {"atlas": "Schaefer2018", "seg": None, "scale": "1000"},
    "Schaefer100017Networks": {"atlas": "Schaefer2018", "seg": "17Networks", "scale": "1000"},
    "hcpmmp1": {"atlas": "HCPMMP1", "seg": None},
    "hcpmmp1ordered": {"atlas": "HCPMMP1", "seg": "ordered"},
    "DesikanKillianyranked": {"atlas": "DesikanKilliany"},
    "Destrieuxranked": {"atlas": "Destrieux"},
}
"""Atlas spellings older records use, to the BIDS entities of the curated networks each named when the files were renamed to BEP017 (``scripts/rename_networks.py``); ``None`` is an entity those file names do not carry. The ``ranked`` spellings named the ``seg-ranked`` networks, which duplicated the networks without ``seg-`` and were removed. ``Schaefer1000`` and ``hcpmmp1ordered`` name networks the BIDS rename archived, so a lookup by either, ``Network.from_db``, ``Network.from_platform`` and ``Network.list_platform_networks`` included, is refused as a lookup of each archived network's stem is, naming the network that replaced it (:func:`_retired_network`)."""


def _older_spelling(entities: dict[str, str]) -> dict[str, str | None] | None:
    """*entities* with an atlas spelled as older records spell it read as the entities that spelling names (:data:`_LEGACY_ATLAS_NAMES`), or ``None`` when the atlas is no such spelling or *entities* state one of those entities otherwise."""
    named = _LEGACY_ATLAS_NAMES.get(entities.get("atlas"))
    if named is None or any(entities.get(key, value) != value for key, value in named.items() if key != "atlas"):
        return None
    return {**entities, **named}


def _find_network_sidecar(entities: dict[str, str]) -> Path | None:
    """The curated sidecar in tvbo/explore/database/networks/ whose BIDS entities include each of *entities* exactly (:func:`_filter_networks_by_entities`), so ``atlas-Lobar`` never matches ``atlas-Lobar8`` nor ``scale-100`` ``scale-1000``, and an entity *entities* leave out matches any value or none. *entities* maps short keys (:data:`~tvbo.specify.sources.cohort.BIDS_ENTITY_SHORT_KEYS`) to values. When none matches, an atlas spelled as older records spell it is looked up by the entities that spelling names (:func:`_older_spelling`), and refused when those name networks the BIDS rename archived (:func:`_retired_network`); ``None`` is returned when they name none either. When several match, raises ``ValueError`` naming them (:func:`_several_curated_networks_with`)."""
    found = _filter_networks_by_entities(entities)
    if len(found) > 1:
        raise ValueError(_several_curated_networks_with(entities, found))
    if found:
        return found[0]
    spelled = _older_spelling(entities)
    if spelled is None:
        return None
    return _find_network_sidecar(spelled) or _retired_network(spelled)


def _retired_network(entities: dict[str, str | None]) -> None:
    """Refuses a lookup of *entities* that networks the BIDS rename archived carry, since tvbo hands out no archived data (register AR1), with the refusal a lookup of their stems gets, which says of each that it was archived and names the network that replaced it (:func:`~tvbo.explore.database.refuse_archived`). Returns ``None`` when no archived network carries *entities*."""
    refuse_archived("Network", NETWORK_DIR.name, lambda old: carries(old, entities))


_PLATFORM_ENTITIES = {"atlas": "atlas", "tractogram": "rec"}
"""The platform API's query parameters, to the BIDS entities they name."""


def _platform_listing(api: str, query: dict[str, str]) -> list[dict]:
    """The networks the platform API *api* lists for *query*, as it lists them."""
    import requests

    resp = requests.get(api, params=query)
    resp.raise_for_status()
    return resp.json()


def _listed_stems(entry: dict) -> set[str]:
    """The names a platform's listing gives the network *entry*: its id and the stem of its ``bids_filename``."""
    file_name = entry.get("bids_filename")
    return {str(entry["id"]), *([Path(file_name).stem] if file_name else [])}


def _archived_listed(entry: dict) -> set[str]:
    """The names, in lower case, under which a platform lists the network *entry* that are stems of networks the BIDS rename archived."""
    archived = {old.lower() for old in renamed_stems()["archived"].get(NETWORK_DIR.name, {})}
    return {name.lower() for name in _listed_stems(entry)} & archived


def _platform_networks(api: str, query: dict[str, str | None]) -> list[dict]:
    """The networks the platform API *api* lists for *query*, those the BIDS rename archived left out, whether the platform lists them by their stems or by their ``bids_filename`` (register AR1-a); ``[]`` when it lists none.

    *query*'s atlas is read as :meth:`Network.from_db` reads one: an older spelling that names archived networks is refused before the platform is asked (:func:`_older_spelling`, :func:`_retired_network`), and any other spelling is matched as written. A query the platform answers with archived networks alone is refused as a lookup of their stems is (:func:`~tvbo.explore.database.refuse_archived`).
    """
    asked = {key: value for key, value in query.items() if value}
    entities = {_PLATFORM_ENTITIES.get(key, key): value for key, value in asked.items()}
    if (spelled := _older_spelling(entities)) is not None:
        _retired_network(spelled)
    listed = _platform_listing(api, asked)
    kept = [entry for entry in listed if not _archived_listed(entry)]
    if asked and not kept:
        archived = set().union(*map(_archived_listed, listed))
        refuse_archived("Network", NETWORK_DIR.name, lambda old: old.lower() in archived)
    return kept


def _no_platform_network(api: str, query: dict[str, str | None]) -> str:
    """The refusal of a *query* the platform API *api* lists no network for, naming each atlas or tractogram the platform's names spell that matches the one asked for in any case."""
    asked = {key: value for key, value in query.items() if value}
    meant = sorted(
        {
            f"{key}={held}"
            for entry in _platform_listing(api, {})
            for stem in _listed_stems(entry)
            for key, value in asked.items()
            if (held := stem_entities(stem).get(_PLATFORM_ENTITIES.get(key, key)))
            and held != value
            and held.lower() == value.lower()
        }
    )
    return f"No network found for {', '.join(f'{key}={value}' for key, value in asked.items())}" + (
        f"; did you mean {', '.join(meant)}?" if meant else "."
    )


def _networks_of(entities: dict[str, str]) -> list[Path]:
    """The curated sidecars of the atlas *entities* name, and of its tractogram (``rec``) when they name one, whatever their other entities, those of the current name of a legacy spelling of the atlas (:data:`_LEGACY_ATLAS_NAMES`) included."""
    atlas = entities["atlas"]
    names = dict.fromkeys([atlas, _LEGACY_ATLAS_NAMES.get(atlas, {}).get("atlas", atlas)])
    tractogram = {"rec": entities["rec"]} if "rec" in entities else {}
    return [f for name in names for f in _filter_networks_by_entities({"atlas": name, **tractogram})]


def _no_curated_network_with(entities: dict[str, str]) -> str:
    """The refusal of a lookup of BIDS *entities* that no curated network carries, naming them and what the database holds nearest: the curated networks of the atlas and the tractogram, by their IRIs, else the tractograms the atlas has curated networks with, else the curated atlases closest to its name."""
    import difflib

    atlas, rec = entities["atlas"], entities["rec"]
    if offered := _networks_of(entities):
        held = f"the curated networks of the atlas {atlas!r} and the tractogram {rec!r} are: {_iris(offered)}"
    elif of_atlas := _networks_of({"atlas": atlas}):
        tractograms = sorted({stem_entities(f.stem).get("rec", "") for f in of_atlas} - {""})
        held = f"the atlas {atlas!r} has curated networks of the tractograms {', '.join(tractograms)} only"
    else:
        atlases = sorted({stem_entities(f.stem).get("atlas", "") for f in NETWORK_DIR.glob("*.yaml")} - {""})
        close = difflib.get_close_matches(atlas, atlases, n=3)
        held = f"no curated network is of the atlas {atlas!r}" + (
            f"; the closest curated atlases are: {', '.join(close)}" if close else ""
        )
    return f"No curated network has the BIDS entities {_spelled(entities)}; {held}."


def _several_curated_networks_with(entities: dict[str, str], found: list[Path]) -> str:
    """The refusal of a lookup of BIDS *entities* that the curated networks *found* all carry, naming each by its IRI and the entities that tell them apart with the values they take, ``none`` for a network whose file name carries no such entity."""
    return (
        f"Several curated networks have the BIDS entities {_spelled(entities)}, told apart by {told_apart(found)}: "
        f"{_iris(found)}; state a further entity of the one meant, or name it by its `iri`."
    )


def _iris(sidecars: list[Path]) -> str:
    """The IRIs of the curated networks *sidecars* describe, as a refusal lists them."""
    return ", ".join(record_iri(NETWORK_DIR.name, f) for f in sidecars)


def _label_or_id(label, node_id) -> str:
    """The label a node goes by: its own, else ``node_<id>``."""
    return str(label) if label is not None else f"node_{node_id}"


def _spelled(entities: dict[str, str]) -> str:
    """BIDS *entities* as a file name spells them, ``atlas-Lobar, rec-dTOR``, and an entity given as ``None`` as ``no seg-``."""
    return ", ".join(f"no {key}-" if value is None else f"{key}-{value}" for key, value in entities.items())


def _no_curated_network_at(iri: str) -> str:
    """The refusal of a network ``iri`` that addresses no curated network, naming the curated networks whose names are closest to the name it ends in."""
    import difflib

    close = [iri_for("Network", name) for name in difflib.get_close_matches(local_name(iri), list_entries("Network"), n=3)]
    return f"No curated network has the IRI {iri!r}" + (f"; the closest are: {', '.join(close)}." if close else ".")


def _filter_networks_by_entities(entities: dict[str, str | None]) -> list:
    """Return network YAML paths whose BIDS entities match all given filters (:func:`~tvbo.explore.database.carries`)."""
    return [f for f in sorted(NETWORK_DIR.glob("*.yaml")) if carries(f.stem, entities)]


# BEP017 measure names of a tract length, for auto-classification
_LENGTH_MEASURES = {
    "tractlength",
    "tractlengths",
    "length",
    "lengths",
    "tract_length",
    "tract_lengths",
}


def _discover_bids_measures(bids_dir, primary_weight: str | None = None) -> list[str]:
    """The structural measures of a BEP017 folder that states none, from the ``meas-<name>`` of its relmat files: the weights, then a tract length (:data:`_LENGTH_MEASURES`) when the folder holds one.

    The weights are the measure *primary_weight* names, else ``meas-weight``, matched without regard to case and taken in the folder's spelling, so a folder with measures and none of them the weights is refused, naming its measures and the declarations that name the weights.
    """
    import re

    bids_dir = Path(bids_dir)
    relmat_files = list(bids_dir.glob("*_relmat.dense.tsv")) + list(bids_dir.glob("*_relmat.tsv"))
    # Extract unique measure names
    measures = []
    seen = set()
    for f in relmat_files:
        m = re.search(r"meas-([^_]+)", f.name)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            measures.append(m.group(1))

    if not measures:
        return ["weight", "tract_length"]  # default canonical names

    wanted = primary_weight or "weight"
    weights = next((m for m in measures if m.lower() == wanted.lower()), None)
    if weights is None:
        declared = (
            "the measure its `primary_weight` names"
            if primary_weight
            else "and the network states neither `primary_weight` nor `structural_measures`"
        )
        raise ValueError(
            f"{bids_dir} holds the measures {', '.join(sorted(measures))} and no {wanted!r}, {declared}: "
            "tvbo reads a network's weights from 'weight' unless `primary_weight` names the measure that holds them, or `structural_measures` names them, weights first and the tract length second."
        )
    length_names = [m for m in measures if m.lower() in _LENGTH_MEASURES]
    return [weights, *length_names[:1]]


def _bids_measure_units(bids_dir, measures) -> dict:
    """`MeasureUnits` from each measure's BEP017 sidecar, normalised onto `UnitEnum`.

    `to_bids` has always *written* this field from an edge's `unit`; nothing read it back, so a connectome that round-tripped through BIDS came home unitless and fell to the `mm` default no matter what its sidecar said.

    Entries whose spelling does not normalise are kept verbatim rather than dropped: the value is what the dataset claims, and reporting an unrecognised unit is a better answer than reporting none.
    """
    import json

    from tvbo.specify.units import normalize_unit

    bids_dir = Path(bids_dir)
    units = {}
    for measure in measures:
        for sidecar in sorted(bids_dir.glob(f"*meas-{measure}_relmat*.json")):
            try:
                declared = json.loads(sidecar.read_text()).get("MeasureUnits")
            except (OSError, ValueError):
                continue
            if declared:
                units[measure] = normalize_unit(declared) or declared
            break
    return units


class _BidsRead(NamedTuple):
    """What a BEP017 directory holds for a network, read once for `Network.from_bids` and `Network.load_from_bids`."""

    atlas: str | None
    labels: list[str] | None
    structural: list[str]
    weights: np.ndarray | None
    lengths: np.ndarray | None
    observations: dict
    measure_units: dict


def _read_bids(bids_dir: Path, atlas, structural_measures, observational_measures, primary_weight=None) -> _BidsRead:
    """The atlas a BEP017 directory's filenames name, its node labels, the first structural measure as weights and the second as lengths (the folder's own when none are named, the weights being the measure *primary_weight* names, :func:`_discover_bids_measures`), and every observational measure, each relmat read through `tvbo.specify.sources.array_formats.read_array`.

    A relmat states no orientation, so each matrix is read undeclared and is accepted only when symmetric.
    """
    from tvbo.specify.sources.array_formats import read_array

    structural = (
        list(structural_measures) if structural_measures is not None else _discover_bids_measures(bids_dir, primary_weight)
    )
    observational = list(observational_measures or [])
    relmat_files = list(bids_dir.glob("*_relmat.dense.tsv")) + list(bids_dir.glob("*_relmat.tsv"))
    if not relmat_files:
        raise ValueError(f"No BEP017 relmat files found in {bids_dir}")
    if atlas is None:
        atlas = next((f.name.split("atlas-")[1].split("_")[0] for f in relmat_files if "atlas-" in f.name), None)

    def measure(name):
        matches = list(bids_dir.glob(f"*meas-{name}_relmat*.tsv"))
        return read_array(matches[0]).values if matches else None

    read = [measure(name) for name in structural]
    labels = None
    nodeindices = list(bids_dir.glob(f"*atlas-{atlas}*_nodeindices.tsv"))
    if nodeindices:
        df = pd.read_csv(nodeindices[0], sep="\t")
        if "label" in df.columns:
            labels = df["label"].tolist()
    observations = {name: data for name in observational if (data := measure(name)) is not None}
    return _BidsRead(
        atlas,
        labels,
        structural,
        read[0] if read else None,
        read[1] if len(read) > 1 else None,
        observations,
        _bids_measure_units(bids_dir, [*structural, *observational]),
    )


def _parcellation_spec(atlas: str) -> dict:
    """The parcellation an atlas name alone states: labelled by the name, over the atlas of that name."""
    return {"label": atlas, "atlas": {"name": atlas}}


def _name_atlas(network, atlas: str | None) -> None:
    """Record the atlas a BIDS connectome was read with as its parcellation, once the network holds the nodes read, so centres resolve from the atlas's entities by label; given at construction, a parcellation would resolve that atlas's normative connectome in place of the files read."""
    if atlas and network.parcellation is None:
        network.parcellation = _parcellation_spec(atlas)


def _declared_length_unit(measure_units: dict, length_measure) -> str | None:
    """The length measure's declared unit, if it really is a length.

    A network's `distance_unit` divides its `conduction_speed` to give delays, so accepting a non-length here would produce delays in a unit that means nothing — worse than the `mm` default, which is at least wrong in a known direction.
    `streamlineCount` is declared `arbitrary` in the shipped sidecars and is the second structural measure in datasets that ship no tract lengths, so this is reached in practice rather than defensively.
    """
    from tvbo.specify.units import unit_dimensions

    declared = measure_units.get(length_measure) if length_measure else None
    if declared is None:
        return None
    return declared if unit_dimensions(declared) == {"meter": 1} else None


def get_normative_connectome_data(
    atlas: str | None = None,
    tractogram: str | None = None,
    segmentation: str | None = None,
    scale: str | None = None,
    with_nodes: bool = False,
    *,
    iri: str | None = None,
    **bids: str,
):
    """Load normative connectivity matrices from tvbo/explore/database/networks/ HDF5 files.

    The curated network is named by its BIDS entities, as a network names it (:func:`_find_network_sidecar`), or by its *iri*. Entities that several curated networks carry are refused, naming each network by its IRI and the entities that tell them apart, so a further entity (*segmentation*, *scale*, or one of *bids*) or the IRI names the one meant; entities none carries are refused, naming the nearest.

    Parameters
    ----------
    atlas : str, optional
        Name of the brain parcellation atlas (e.g., "DesikanKilliany", "Destrieux"); required unless *iri* names the network.
    tractogram : str, optional
        Tractogram/reconstruction pipeline (e.g., "dTOR", "MghUscHcp32", "PPMI85"); ``dTOR`` when not stated.
    segmentation, scale : str, optional
        BIDS ``seg-`` and ``scale-`` entity values used to disambiguate sub-resolutions of the same atlas (e.g. Schaefer2018 7Networks/1000).
    iri : str, optional
        The curated network's IRI (``tvbo:networks/<file stem>``), which names it however many networks share its entities, such as a network without ``seg-`` beside networks with one. No entity is stated beside it.
    **bids
        The network's other BIDS entities, by the names a network's ``bids`` block gives them: ``template``, ``cohort``, ``acquisition``, ``hemi`` and ``desc`` (``desc="SC"`` tells the Lobar connectome from its surface network).

    Returns:
    -------
    weights : np.ndarray or scipy.sparse matrix
        Connection strength matrix (N x N), in the format the database stores it.
    lengths : np.ndarray, scipy.sparse matrix or None
        Tract length matrix (N x N) in its stored format, or None if not available
    nodes : list of Node, optional
        Only when ``with_nodes=True``: the sidecar's labelled + positioned region nodes, so the network is keyed by region (alignment by label, never by position). ``None`` if the sidecar declares no nodes.

    Examples:
    --------
    ```python
    weights, lengths = get_normative_connectome_data("DesikanKilliany", "dTOR")
    weights, lengths = get_normative_connectome_data(
        "Schaefer2018", "dTOR", segmentation="7Networks", scale="1000"
    )
    ```
    """
    from tvbo.specify.sources.cohort import BIDS_ENTITY_SHORT_KEYS, short_entities

    others = set(BIDS_ENTITY_SHORT_KEYS) - {"atlas", "reconstruction", "segmentation", "scale"}
    if unknown := sorted(set(bids) - others):
        raise TypeError(f"get_normative_connectome_data() takes the BIDS entities {sorted(others)} by name, not {unknown}.")
    stated = {"atlas": atlas, "rec": tractogram, "seg": segmentation, "scale": scale}
    entities = {**{key: str(value) for key, value in stated.items() if value is not None}, **short_entities(bids)}
    if iri is None and atlas is None:
        raise TypeError("get_normative_connectome_data() names a curated network by its `atlas` or by its `iri`.")
    if iri is not None:
        if entities:
            raise ValueError(
                f"`iri={iri!r}` names the curated network on its own; drop the BIDS entities beside it: {_spelled(entities)}."
            )
        sidecar = _dm().Network._resolve_network_iri(iri)
        if sidecar is None:
            raise FileNotFoundError(_no_curated_network_at(iri))
        net = _curated_network(Path(sidecar))
    else:
        net = _normative_network({**entities, "rec": entities.get("rec", "dTOR")})
    weights, lengths = _normative_layers(net)
    if with_nodes:
        return weights, lengths, (getattr(net, "nodes", None) or None)
    return weights, lengths


def _normative_network(entities: dict[str, str]):
    """The curated network tvbo/explore/database/networks/ holds with the BIDS *entities* (:func:`_find_network_sidecar`), loaded with its companion attached; raises ``FileNotFoundError`` when it holds none, naming what it holds nearest (:func:`_no_curated_network_with`), or one with no companion, and ``ValueError`` when it holds several, naming them (:func:`_several_curated_networks_with`)."""
    sidecar = _find_network_sidecar(entities)
    if sidecar is None:
        raise FileNotFoundError(_no_curated_network_with(entities))
    return _curated_network(sidecar)


def _curated_network(sidecar: Path):
    """The curated network *sidecar* describes, loaded with its companion attached; raises ``FileNotFoundError`` for one with no companion."""
    from tvbo.specify.sources.network_io import load_network

    net = load_network(sidecar)
    if getattr(net, "_store", None) is None:
        raise FileNotFoundError(f"No companion data file for {sidecar.name}")
    return net


def _normative_layers(net) -> tuple:
    """The weights and the lengths, ``None`` without them, of a curated network :func:`_normative_network` loaded, in their stored format and without its transforms, read as :meth:`Network.matrix` reads them, so the weights are the edge its ``primary_weight`` names, else ``weight``; raises ``ValueError`` when it holds no weights, naming a surface mesh as one and the network whose nodes are its regions."""
    if not net.has_connectome:
        data_file = Path(net._store._path).name
        if net.mesh is None:
            raise ValueError(f"No 'weight' edge found in {data_file}")
        regions = (
            f"; its regions are the nodes of {record_iri(NETWORK_DIR.name, Path(net.parent_network))}"
            if net.parent_network
            else ""
        )
        raise ValueError(f"{data_file} holds a surface mesh of {net.number_of_nodes} vertices and no connectome{regions}.")
    lengths = net.matrix("length", apply_transforms=False) if net.carries("length") else None
    return net.matrix("weight", apply_transforms=False), lengths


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


def _ensure_conduction_speed(network) -> None:
    """Give *network* the default `conduction_speed` parameter where it declares none."""
    if network.parameters is None:
        network.parameters = {}
    if "conduction_speed" not in network.parameters:
        network.parameters["conduction_speed"] = _default_conduction_speed()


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


class NetworkMethods(YamlDocument, Pytree):
    """A brain network: parcellation, connectome, per-node dynamics, and coupling.

    The spatial substrate of a `SimulationExperiment`. A `Network` ties an atlas/parcellation to a tractogram (structural connectivity matrix + optional path lengths) and, optionally, per-node `Dynamics` overrides and node-level coupling parameters.

    Construct inline, by IRI (resolved against the curated database), or from a NumPy / pandas matrix via [`Network.from_array`](#tvbo.specify.datamodel.Network.from_array).

    Examples:
        ```python
        net = Network(
            parcellation={"atlas": {"iri": "tvbo:DesikanKilliany"}},
            tractogram={"iri": "tvbo:dTOR"},
        )
        ```

    See the [Network specification](/2-specify/Networks/Network.qmd) for the slot-by-slot reference.
    """

    @property
    def number_of_regions(self) -> int:
        """Deprecated alias for number_of_nodes."""
        return self.number_of_nodes

    @number_of_regions.setter
    def number_of_regions(self, value: int) -> None:
        """Set `number_of_nodes` through the deprecated `number_of_regions` alias."""
        self.number_of_nodes = value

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
                raise FileNotFoundError(_no_curated_network_at(iri))
            beside = next((slot for slot in ("data_file", "edge_matrix_files", "bids_dir") if data.get(slot)), None)
            if beside:
                raise ValueError(_two_sources(f"`iri: {iri}`", f"`{beside}: {data[beside]}`"))
            data["data_file"] = path
        if isinstance(data.get("parcellation"), str):
            data["parcellation"] = _parcellation_spec(data["parcellation"])
        if isinstance(data.get("edge_matrix_files"), list):
            data["edge_matrix_files"] = [{"path": e} if isinstance(e, str) else e for e in data["edge_matrix_files"]]
        if isinstance(data.get("parcellation"), dict):
            parc = data["parcellation"] = dict(data["parcellation"])
            if parc.get("iri") and not parc.get("atlas"):
                parc["atlas"] = {"name": record_name(parc["iri"], "BrainAtlas")}
            _backfill_name_from_iri(parc, "BrainAtlas", nested_key="atlas")
        if isinstance(data.get("tractogram"), dict):
            data["tractogram"] = dict(data["tractogram"])
            _backfill_name_from_iri(data["tractogram"])
        resolve_edge_var_aliases(data.get("edges"))
        resolve_edge_var_aliases(data.get("edge_template"))
        if isinstance(data.get("dynamics"), dict):
            from tvbo.specify.sources.yaml_loader import _resolve_dynamics_aliases

            for member in data["dynamics"].values():
                if isinstance(member, dict):
                    _resolve_dynamics_aliases(member)
        return data

    def model_post_init(self, context) -> None:
        """Settle a network built in Python. One a document loader builds is settled by the loader once the whole document is in hand, so until then the record reads as written."""
        if not constructing_as_written():
            self.settle()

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

    def _one_placeholder_node(self) -> None:
        """Make this network, which lists no node and states no count, the one-node network a run can still use, its node a placeholder."""
        self.number_of_nodes = 1
        self.nodes = [_dm().Node(id=0, label="node_0")]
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
            self.nodes = [_dm().Node(id=i, label=f"node_{i}") for i in range(self.number_of_nodes)]
            placeholder = True
        object.__setattr__(self, "_placeholder_nodes", placeholder)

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
        2. ``data_file`` companion (.h5 / .zarr + .yaml sidecar): load lazily via ``tvbo.specify.sources.network_io.attach_lazy_store``.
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

    def _keep_authored_edges(self, authored: list) -> None:
        """Put the edges this network *wrote* back over what its source loaded.

        A source that replaces the edge list (a companion, a generator returning a network) would otherwise erase every entry beside it. Each entry is read by its kind. A layer entry that states where its matrix comes from (``used:`` / ``producer:``) is the network's layer of that name under every spelling (:meth:`_declares_layer`), so the source's entry of it is dropped, and so is the array the source made resident for it, which every lookup would otherwise serve first. A layer entry that only names its layer takes the place of the source's entry of that layer (:meth:`_answers_to`), keeping the slots it states and taking the others from it (:func:`_fill_unstated`); the matrix is the source's. A route is kept as written. The source keeps every other layer. An entry the source has no counterpart for keeps its place in ``edges``, or follows the source's edges where the source replaced the list.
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
                _fill_unstated(owner, edge)
                edges.append(owner)
                placed.add(id(owner))
        held = {id(edge) for edge in edges}
        self.edges = edges + [edge for edge in authored if id(edge) not in held]
        resident = self._resident()
        for key in [k for k in resident if self._declares_layer(declared, _edge_name(k))]:
            del resident[key]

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

    def _take_written_count(self) -> None:
        """Take a ``number_of_nodes`` written on this network since its resolution or its invalidation last set it, such as a ``--set`` of it, as the count it states beside its source (:meth:`_keep_stated_count`); a network neither has set yet, such as one a study constructs as written, states the count it holds, whatever is written there before its first resolution. A network that lists its nodes counts them, so a count written on it states nothing."""
        if not getattr(self, "_declares_its_nodes", False) and self.number_of_nodes != getattr(self, "_count_set", None):
            object.__setattr__(self, "_stated_count", self.number_of_nodes or None)

    def _draws_a_subset(self) -> bool:
        """Whether this network's ``node_selection`` is the random subset of its source's nodes it drew for the count it states (:meth:`_keep_stated_count`), unchanged since, so a rebuild draws it again from the seed it is then given."""
        drawn = getattr(self, "_drawn", None)
        selection = getattr(self, "node_selection", None)
        return drawn is not None and selection is drawn[0] and list(selection.keep or []) == drawn[1] and not selection.drop

    def trial_realisations(self, n_trials: int) -> dict[str, np.ndarray | None]:
        """The weights and tract lengths of this network as realised for each trial ``0 .. n_trials - 1``, stacked on a leading trial axis, as an exploration hands them to its trials.

        Each realisation is this network resolved again within :func:`_realising`, so its generator and its seeded transforms run as the network's own build runs them, each with the seed :func:`trial_seed` derives from its declared one and the trial. Outside that block the network is trial 0's realisation, and it is resolved once more afterwards to be that again. ``weights`` holds the matrix the graph integrates, transforms applied. ``lengths`` is ``None`` when every realisation keeps trial 0's tract lengths, so a stack that would repeat one matrix is not held.

        Raises:
            ValueError: The network is built once per run; nothing in it is seeded, so every trial would integrate one network; or a realisation changes a node's label, position or parameters, which every trial shares.
        """
        if not realised_per_trial(self):
            raise ValueError("The network is built once per run; declare `realisation: trial` to build it for each trial.")
        if not self._trial_seeded_parts():
            raise ValueError(
                "network.realisation: trial, but the network has no seeded part to build again for each trial (a graph_generator with a `seed`, or a callable transform with a `seed` argument), so every trial would integrate one network. Declare the seed, or drop `realisation: trial`."
            )
        source_dir = getattr(self, "_source_dir", None)
        nodes = self._node_record()
        weights, lengths = [], []
        try:
            for trial in range(n_trials):
                with _realising(trial):
                    self.invalidate_resolution()
                    self._resolve(source_dir=source_dir)
                    record = self._node_record()
                    if record != nodes and not _same_node_data(record, nodes):
                        changed = next(
                            (new[0] for new, old in zip(record, nodes, strict=False) if not _same_node_data(new, old)),
                            "the node count",
                        )
                        raise ValueError(
                            f"network.realisation: trial: the realisation of trial {trial} changes the node data of {changed!r}, which every trial shares with trial 0; a realisation per trial varies the weights and tract lengths only. Make the node labels, positions and parameters independent of the seed."
                        )
                    weights.append(np.asarray(self.matrix("weight", format="dense"), dtype=float))
                    lengths.append(self.matrix("length", format="dense"))
        finally:
            self.invalidate_resolution()
            self._resolve(source_dir=source_dir)
        varied = lengths[0] is not None and any(not np.array_equal(np.asarray(m), np.asarray(lengths[0])) for m in lengths[1:])
        return {
            "weights": np.stack(weights),
            "lengths": np.stack([np.asarray(m, dtype=float) for m in lengths]) if varied else None,
        }

    def varies_per_trial(self, name: str) -> bool:
        """Whether ``network.<name>`` can differ between the trials of an ensemble: on a network realised per trial, its weights and tract lengths under any name a matrix answers to (``weight``, ``edges.length``), and the in-strength the weights give. Its node data is the same in every trial (:meth:`trial_realisations`)."""
        if not realised_per_trial(self):
            return False
        label = str(name).removeprefix("edges.")
        return label == "instrength" or label.lower() in self._matrix_names("weight") or _is_length_name(label)

    def _trial_seeded_parts(self) -> list[str]:
        """What a realisation per trial builds again, by name: the graph generator when it declares a seed, and each callable transform with a ``seed`` argument."""
        gg = getattr(self, "graph_generator", None)
        declared = normalize_params(getattr(gg, "parameters", None)) if gg is not None else {}
        seeded = (
            ["graph_generator"]
            if gg is not None
            and (getattr(gg, "seed", None) is not None or getattr(declared.get("seed"), "value", None) is not None)
            else []
        )
        return seeded + [
            f"transform {transform_target(t)!r}"
            for t in self.transforms or []
            if getattr(t, "callable", None) is not None
            and "seed" in {str(n) for n, _ in keyed_items(t.arguments, "arguments")}
        ]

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

    def _has_graph_generator(self) -> bool:
        """True if this Network has a resolvable GraphGenerator.

        A GraphGenerator is resolvable when *any* of:

        * `graph_generator.builder` is an explicit Callable (inline Python builder);
        * `graph_generator.type` matches a curated entry whose symbolic `procedure:` block the generic engine can evaluate (the standard path for built-in generators like RandomReservoir, WeightShuffle, …);
        * that curated entry declares a `bindings.python.callable` (the library-wrapper escape hatch);
        * that curated entry declares a `bindings.networkx` constructor (a library generator such as Cycle or Watts–Strogatz, built by `tvbo.specify.methods.network.generators.catalog.library_weights`).
        """
        gg = getattr(self, "graph_generator", None)
        if gg is None:
            return False
        if getattr(gg, "builder", None) is not None:
            return True
        if self._db_procedure_for(gg) is not None:
            return True
        return self._db_python_binding_for(gg) is not None or self._db_networkx_binding_for(gg) is not None

    @staticmethod
    def _resolve_network_iri(iri: str) -> str | None:
        """Resolve a curated-network IRI to its YAML sidecar path.

        Resolves the network the IRI addresses (:func:`tvbo.explore.database.curated_key`: an unscoped name or a ``networks/`` one, while a scope of another folder addresses none) against the network registry. Returns the absolute sidecar path, or ``None`` when the IRI addresses no curated network; a network named by such an IRI is refused (:func:`_no_curated_network_at`). Only the registry's ``FileNotFoundError`` means no curated network: an IRI that several networks answer to raises, and so does a missing database.
        """
        local = curated_key(iri, "Network")
        if local is None:
            return None
        from tvbo.explore.database import resolve as registry_resolve

        try:
            return str(registry_resolve("Network", local))
        except FileNotFoundError:
            return None

    # Cache the curated GraphGenerator YAML entry by type so `_is_materialized` / `_resolve` don't re-read+parse the same generator from disk on every network (a reservoir net resolves one per subnetwork). A missing entry is cached as None to avoid repeat lookups.
    _GG_ENTRY_CACHE: ClassVar[dict[str, dict[str, Any] | None]] = {}

    @classmethod
    def _db_generator_entry(cls, gg) -> dict[str, Any] | None:
        """Load and memoise the curated GraphGenerator YAML entry for `gg`.

        Returns the raw entry dict (carrying ``procedure``, ``parameters``, ``bindings``, …), or None when the type matches no curated entry — so codegen-only / unknown generators don't trigger resolver errors at load. A type several entries answer to raises and caches nothing.
        """
        import yaml

        from tvbo.explore.database import resolve as registry_resolve

        gtype = getattr(gg, "type", None)
        if not gtype:
            return None
        key = str(gtype)
        if key in cls._GG_ENTRY_CACHE:
            return cls._GG_ENTRY_CACHE[key]
        try:
            entry_path = registry_resolve("GraphGenerator", key)
        except FileNotFoundError:
            cls._GG_ENTRY_CACHE[key] = None
            return None
        with open(entry_path) as f:
            entry = yaml.safe_load(f) or {}
        cls._GG_ENTRY_CACHE[key] = entry
        return entry

    @classmethod
    def _db_python_binding_for(cls, gg) -> dict[str, Any] | None:
        """The `bindings.python` block of `gg`'s curated entry, if any.

        The legacy / escape-hatch path: most generators are now interpreted from their symbolic ``procedure:`` block (see ``_db_procedure_for`` and the generic engine), and only genuine library wrappers keep a python binding.
        """
        entry = cls._db_generator_entry(gg) or {}
        return ((entry.get("bindings") or {}).get("python")) or None

    @classmethod
    def _db_networkx_binding_for(cls, gg) -> dict[str, Any] | None:
        """The `bindings.networkx` block of `gg`'s curated entry, which makes it a library generator (`tvbo.specify.methods.network.generators.catalog.library_weights`), if any."""
        entry = cls._db_generator_entry(gg) or {}
        return ((entry.get("bindings") or {}).get("networkx")) or None

    @staticmethod
    def _callable_kwargs(fn, kwargs, defaults):
        """Drop declared defaults a builder's signature cannot accept.

        A curated entry's declared defaults describe the generator's interface, so they apply to whichever route builds it. A Callable builder, though, may implement only part of that interface — and passing it a default it never declared is a TypeError at the call, blaming the recipe for something the database supplied.

        Only DEFAULT-sourced keys are filtered. A parameter the recipe states explicitly is passed through even when the signature has no place for it, so a typo or a parameter the builder genuinely does not support still fails loudly instead of being dropped on the floor.
        """
        import inspect

        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return kwargs  # builtins / C callables expose no signature
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kwargs
        return {name: value for name, value in kwargs.items() if name in params or name not in defaults}

    @classmethod
    def _db_procedure_for(cls, gg):
        """The typed ``procedure:`` DAG of `gg`'s curated entry, if any.

        Read from the raw curated YAML and resolved by ``tvbo/specify/methods/network/generators/procedural.py``, which builds the SymPy tree and renders it through the printer tables — the same expressions every other backend emits from.
        """
        entry = cls._db_generator_entry(gg) or {}
        return entry.get("procedure") or None

    def _resolve_from_graph_generator(self, source_dir: str | Path | None) -> None:
        """Materialise the GraphGenerator and copy its result onto self.

        On a network realised per trial, a generator that declares a `seed` is called with the seed :func:`trial_seed` derives from it and the trial it builds, trial 0 outside :meth:`trial_realisations`, and a library generator that declares one is refused, since it draws from that seed itself.

        Four routes, in priority order:

        * **Typed `procedure:` DAG** (preferred) — the curated entry's backend-independent steps, resolved to SymPy and rendered through the printer tables. No per-generator Python.
        * **Explicit `graph_generator.builder`** — a user-supplied inline Callable.
        * **`bindings.python.callable`** — the library-wrapper / documented escape hatch for constructions the primitive set cannot express, handed the network's size as `n_nodes` when it takes that argument.
        * **`bindings.networkx`** — a library generator (Cycle, Watts–Strogatz, …), built by `tvbo.specify.methods.network.generators.catalog.library_weights`, the construction every backend integrates.

        Each route yields a `Network`, a dict with a `weights` key and optionally `lengths`, `node_parameters`, `node_labels` and `node_positions`, or a tuple `(weights, lengths)` / `(weights, lengths, node_params)`.
        `source_dir` is forwarded so Python builders can load companion artefacts.

        The generator supplies the connectome, never the nodes a recipe declares: declared nodes keep their dynamics, parameters, labels and positions, a builder's `node_labels` fills only a label a declared node leaves unset, its `node_positions` only a position, and its per-node parameters only those a node does not declare. `node_positions` is an `(n_nodes, 2)` or `(n_nodes, 3)` array in the network's `distance_unit`, row `i` the position of the node whose weights are row `i`; a 2-D position lies at `z` = 0, and any other shape is refused (:func:`_generated_positions`). Without declared nodes, a generated node keeps a positional label (`node_<i>`) unless the builder names it through a `node_labels` key. A motif whose nodes ARE particular regions (a PPC-PFC pair) has to be able to say so: every keyed selection downstream — an observation's node coord, a figure's `sel: {node: ...}` — resolves against these labels, and `node_0` forces the reader back to binding by index.
        """
        from tvbo.specify.methods.network.generators.catalog import declared_defaults, library_weights

        gg = self.graph_generator
        entry = self._db_generator_entry(gg) or {}

        # Flatten the GraphGenerator's Parameter list to a plain kwargs dict, shared by the DAG and the Python-callable routes. The curated entry's declared defaults sit underneath, so an optional parameter a recipe omits resolves to the value the generator documents rather than to a NameError deep inside a step.
        defaults = declared_defaults(entry)
        kwargs: dict[str, Any] = dict(defaults)
        for p in (gg.parameters or {}).values():
            pname = getattr(p, "name", None)
            if pname is None:
                continue
            val = getattr(p, "value", None)
            if val is None:
                # Distribution-valued parameters (e.g. weight_distribution) carry their spec in the `distribution` slot.
                val = getattr(p, "distribution", None)
            # A Parameter entry carrying neither a value nor a distribution states no value, so the declared default stands. The datamodel cannot distinguish that from an explicit null, and "unset means default" is the reading that matches how a curated entry documents its parameters.
            if val is not None:
                kwargs[pname] = val
        seed = getattr(gg, "seed", None)
        if seed is not None:
            kwargs.setdefault("seed", seed)

        cb = getattr(gg, "builder", None)
        procedure = None if cb is not None else self._db_procedure_for(gg)
        library = (
            cb is None
            and procedure is None
            and self._db_python_binding_for(gg) is None
            and self._db_networkx_binding_for(gg) is not None
        )
        trial = _realised_trial(self)
        if trial is not None and kwargs.get("seed") is not None:
            if library:
                raise ValueError(
                    f"GraphGenerator {gg.type!r} is a library generator, which draws from the `seed` it declares itself, so it cannot be built anew for each trial (`realisation: trial`). Build it through a `builder:` that takes `seed`."
                )
            kwargs["seed"] = seed = trial_seed(kwargs["seed"], trial)

        def size() -> int:
            # Size is the network's, never the generator's: a generator parameter for it would be a second source of truth that can disagree with the network it builds. `_resolve` sets number_of_nodes before reaching here. `not` rather than `is None`: a declared 0 would otherwise fail deep inside the construction on an empty matrix, naming the step rather than the empty network that caused it.
            if not self.number_of_nodes:
                raise ValueError(
                    f"GraphGenerator {gg.type!r} builds an n_nodes x n_nodes network, so "
                    f"`network.number_of_nodes` must be set to a positive count "
                    f"(got {self.number_of_nodes!r})."
                )
            return int(self.number_of_nodes)

        if procedure is not None:
            # Preferred path: resolve the typed DAG (no per-generator Python).
            from tvbo.specify.methods.network.generators.procedural import materialize

            kwargs["n_nodes"] = size()
            result = materialize(procedure, kwargs, seed=seed)
        elif library:
            result = {"weights": library_weights(gg, size())}
        else:
            # Escape hatch: inline Callable or curated python binding.
            if cb is not None:
                module_name = getattr(cb, "module", None)
                func_name = getattr(cb, "name", None)
            else:
                binding = self._db_python_binding_for(gg) or {}
                lib = binding.get("library") or ""
                callable_name = binding.get("callable")
                if not callable_name:
                    raise ValueError(
                        f"GraphGenerator type {gg.type!r} has neither a `procedure:` "
                        f"block nor a `bindings.python.callable` in its database entry, "
                        f"and no inline `builder:` was provided."
                    )
                if not lib:
                    raise ValueError(
                        f"GraphGenerator type {gg.type!r} declares a `bindings.python."
                        f"callable` but no `library` — a library-wrapper binding must "
                        f"name its fully-qualified module."
                    )
                module_name = lib
                func_name = callable_name
            if not module_name or not func_name:
                raise ValueError(
                    "graph_generator builder must resolve to both `module` and `name` "
                    f"(got module={module_name!r}, name={func_name!r})"
                )

            import importlib
            import inspect

            # Make the YAML source directory importable so builders can live next to the study YAML.
            with _source_dir_on_path(source_dir):
                mod = importlib.import_module(module_name)
                fn = getattr(mod, func_name)
                if cb is None and "n_nodes" in inspect.signature(fn).parameters:
                    kwargs["n_nodes"] = size()
                result = fn(**self._callable_kwargs(fn, kwargs, defaults))

        # Accept a Network, a dict, or a (weights, lengths[, node_params]) tuple.
        if isinstance(result, _dm().Network):
            for attr in ("nodes", "edges", "number_of_nodes", "descriptor", "mesh"):
                val = getattr(result, attr, None)
                if val is not None:
                    setattr(self, attr, val)
            store = getattr(result, "_store", None)
            if store is not None:
                self._store = store
            self._get_arrays().update(result._get_arrays())
        else:
            # Two shapes accepted: dict with `weights` (and optional `lengths`, `node_parameters`, `node_labels`, `node_positions`), or tuple `(weights, lengths[, node_params])`.
            node_labels = node_positions = None
            if isinstance(result, dict):
                if "weights" not in result:
                    raise TypeError("graph_generator materialiser dict must include a `weights` key.")
                weights = _resident_form(result["weights"])
                lengths = _resident_form(result["lengths"]) if result.get("lengths") is not None else None
                node_params = result.get("node_parameters") or result.get("node_params") or None
                node_labels = result.get("node_labels")
                if node_labels is not None and len(node_labels) == 0:  # emptiness by length: a label array has no truth value
                    node_labels = None
                node_positions = result.get("node_positions")
            elif isinstance(result, tuple) and len(result) in (2, 3):
                weights = _resident_form(result[0])
                lengths = _resident_form(result[1]) if result[1] is not None else None
                node_params = result[2] if len(result) == 3 else None
            else:
                raise TypeError(
                    "graph_generator builder must return a Network, a dict with "
                    "a `weights` key, or a (weights, lengths) / (weights, lengths, "
                    "node_params) tuple."
                )
            n_nodes = weights.shape[0]
            self.number_of_nodes = n_nodes
            if node_labels is not None and len(node_labels) != n_nodes:
                raise ValueError(
                    f"graph_generator returned {len(node_labels)} node_labels for a "
                    f"{n_nodes}-node weight matrix; one label per node is required."
                )
            positions = None if node_positions is None else _generated_positions(node_positions, n_nodes)
            labels = [str(lbl) for lbl in node_labels] if node_labels is not None else [f"node_{i}" for i in range(n_nodes)]
            authored = [] if getattr(self, "_placeholder_nodes", False) else list(self.nodes or [])
            if authored and len(authored) != n_nodes:
                raise ValueError(
                    f"graph_generator {getattr(self.graph_generator, 'type', None)!r} built {n_nodes} nodes for a network that declares {len(authored)}; the declared nodes are the network's."
                )
            for node, label in zip(authored, labels, strict=False):
                if node.label is None and node_labels is not None:
                    node.label = label
            self.nodes = authored or [_dm().Node(id=i, label=labels[i]) for i in range(n_nodes)]
            if positions is not None:
                for node, position in zip(self.nodes, positions, strict=True):
                    if node.position is None:
                        node.position = position
            # The generator supplies the internal weight matrix only. Preserve any declared edges (e.g. cross-layer routing edges on a subnetwork); only default to empty when none were authored.
            if not getattr(self, "edges", None):
                self.edges = []
            self.set_array("edges/weight", weights)
            if lengths is not None:
                self.set_array("edges/length", lengths)
            if node_params:
                # Builder may attach per-node parameters as a dict of {param_name: array of len n_nodes}. Materialise these onto each Node so downstream codegen can consume them.
                for pname, arr in node_params.items():
                    arr = np.asarray(arr)
                    for i in range(n_nodes):
                        if self.nodes[i].parameters is None:
                            self.nodes[i].parameters = {}
                        if pname not in normalize_params(self.nodes[i].parameters):
                            self.nodes[i].parameters[pname] = _dm().Parameter(name=pname, value=float(arr[i]))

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
            drawn = np.sort(np.random.default_rng(_random_seed()).choice(len(carried), size=count, replace=False))
            keep = [carried[i] for i in drawn]
        self.node_selection = _dm().NodeSelection(keep=keep) if keep else None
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

    def _check_listed_nodes(self, listed: list[tuple] | None) -> None:
        """Refuse a node list, each node with an ``id``, that this network wrote beside the source it read (:meth:`_listed_labels`), unless it is the nodes the network holds now: the source's, or the ones its ``node_selection`` keeps. Named with both counts and the first node that differs, by its label, or by its id where it states no label. A list keyed by label sets values on the source's nodes instead and is not checked here."""
        kept = [str(label) for label in self.node_labels]
        if listed is None or [_label_or_id(*node) for node in listed] == kept:
            return
        at = next(
            (i for i, (node, theirs) in enumerate(zip(listed, kept, strict=False)) if _label_or_id(*node) != theirs), None
        )
        differs = ""
        if at is not None:
            label, node_id = listed[at]
            mine = f"{str(label)!r}" if label is not None else f"the node with id {node_id} and no label"
            differs = f"; node {at} is {mine} in the list and {kept[at]!r} in the source"
        raise ValueError(
            f"This network lists {len(listed)} node(s) beside {self._source_spelling()}, which gives {len(kept)}{differs}. A node list beside a source has to be the source's nodes, or the ones its `node_selection` keeps; to set values on some of the source's nodes, key them by label."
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

        Runs after the source has delivered nodes and arrays and before a declared node, a template, a transform or a reference reads them, so everything downstream sees the selected network only; nothing has been read through ``used:`` or computed by a ``producer:`` yet, since both are read on first access. The kept nodes stay in their order and are renumbered from 0 on copies, so node and edge objects a caller passed in keep their own numbering; an edge listed between two nodes is renumbered with them and goes when either of its nodes goes; every resident edge matrix, edge-parameter matrix and ``nodes/<name>`` array is cut to the kept nodes, but an array the network declares as a network parameter (a vocabulary, :func:`~tvbo.specify.sources.matrix_io.declared_arrays`), and the companion store is read through :class:`~tvbo.specify.sources.matrix_io.NodeSelectedStore` from here on.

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
        routed = [str(_edge_slot(edge, "label")) for edge in self.edges or [] if _is_route(edge)]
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

        from tvbo.specify.sources.matrix_io import NodeSelectedStore, select_edge_nodes, select_node_entries

        nodes, edges, n = list(self.nodes), list(self.edges or []), len(carried)
        undo = {"nodes": nodes, "edges": edges, "number_of_nodes": self.number_of_nodes}
        was_at, now_at = self.node_index_map(), {old: new for new, old in enumerate(positions)}
        kept_edges = []
        for edge in edges:
            if _is_listed_edge(edge) and edge.source is not None and edge.target is not None:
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
                            node.parameters[c] = _dm().Parameter(name=c, value=float(row[c]))
                        except (TypeError, ValueError):
                            pass

    def _resolve_from_parcellation(self) -> None:
        """Populate self from a parcellation + tractogram normative DB lookup.

        The curated network the database holds for them and the network's other BIDS entities (:func:`_normative_network`) gives the weights, the lengths and the labelled, positioned nodes, and each array it declares as its own, with its declaration (:meth:`_take_declarations`), such as each Schaefer2018 parcel's functional network. Each node's hemisphere then comes from its atlas's terminology (:meth:`_declare_hemispheres`). So the network describes itself as the atlas does, and a save of it reads back without the atlas. A lookup that matches no curated network is refused, naming the entities and what the database holds nearest (:func:`_no_curated_network_with`), and so is one that matches several, naming them and the entities that tell them apart (:func:`_several_curated_networks_with`), and a parcellation that names no atlas. It runs only on a network that lists no nodes of its own (:meth:`_resolve`), so the nodes it finds are at most the placeholders of a count, which the curated network's replace.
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

    def _template_parameters(self) -> dict:
        """The parameters of this network's ``node_template``, which is made when the network has none."""
        if self.node_template is None:
            self.node_template = _dm().NodeTemplate()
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
        self.parameters["hemispheres"] = _dm().Parameter(
            name="hemispheres", value=vocabulary, description="The hemispheres a region of the atlas lies in."
        )
        self._template_parameters()["hemisphere"] = _dm().Parameter(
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
        """Refuse an array declared on ``node_template`` (:func:`~tvbo.specify.sources.matrix_io.declared_arrays`) whose length, from the array in hand or the companion's header, is not the node count, naming the array, its length and the count. Node ``i`` takes its entry ``i``, so an array of another length gives some node another's value or none. An array the network declares on itself, such as a vocabulary, runs over no nodes and has no length rule, and a declared array the network does not hold is left to whatever reads it."""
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
            kept = [
                (name, p)
                for name, p in named_entries(spec["parameters"])
                if not (p.get("measure") if isinstance(p, dict) else getattr(p, "measure", None))
            ]
            spec = {**spec, "parameters": dict(kept) if isinstance(spec["parameters"], dict) else [p for _, p in kept]}
        for node in self.nodes:
            _merge_partial_node(node, spec, override=False)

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

    # -- Backward-compat properties: conduction_speed, global_coupling_strength --
    @property
    def conduction_speed(self):
        """Access conduction_speed from parameters dict."""
        if self.parameters and "conduction_speed" in self.parameters:
            return self.parameters["conduction_speed"]
        return None

    @conduction_speed.setter
    def conduction_speed(self, val):
        """Store `val` as the `conduction_speed` entry in the parameters dict."""
        self.parameters["conduction_speed"] = val

    @property
    def global_coupling_strength(self):
        """Access global_coupling_strength from parameters dict."""
        if self.parameters and "global_coupling_strength" in self.parameters:
            return self.parameters["global_coupling_strength"]
        return None

    @global_coupling_strength.setter
    def global_coupling_strength(self, val):
        """Store `val` as the `global_coupling_strength` entry in the parameters dict."""
        self.parameters["global_coupling_strength"] = val

    @property
    def parent_network_obj(self) -> Optional["Network"]:
        """The parent Network object, if assigned via object reference.

        Returns ``None`` when ``parent_network`` was set as a plain string path or was never set.
        """
        try:
            return object.__getattribute__(self, "_parent_network_obj")
        except AttributeError:
            return None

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
        nodes = [_dm().Node(id=i, label=labels[i]) for i in range(n_nodes)]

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

    @classmethod
    def from_bids(
        cls,
        bids_dir: str | Path,
        atlas: str | None = None,
        structural_measures: list[str] | None = None,
        observational_measures: list[str] | None = None,
        **kwargs: Any,
    ) -> "Network":
        """Create a Network from BEP017-compliant BIDS connectivity data.

        Loads structural connectivity (weights, lengths) and optionally observational targets (FC) from a BIDS derivatives directory using the BEP017 relationship matrix format (`_read_bids`).

        Parameters
        ----------
        bids_dir : str or Path
            Path to BEP017-compliant BIDS directory containing _relmat files.
        atlas : str, optional
            Atlas name to filter files (e.g., "DesikanKilliany").
            If None, uses the first atlas found.
        structural_measures : list of str, optional
            Measures to use for structural network.
            First is used as weights, second (if present) as lengths.
            If None, the weights (the measure ``primary_weight`` names, else ``weight``) and a tract length from the folder's ``meas-*`` relmat files (:func:`_discover_bids_measures`), which refuses a folder whose measures do not include the weights.
        observational_measures : list of str, optional
            Measures to load as observational targets for optimization (e.g., ["correlation"] for FC). Stored in network._observations.
        **kwargs : Any
            Additional keyword arguments passed to Network constructor.

        Returns:
        -------
        Network
            Network with matrices loaded from BEP017 files.
            Observational data accessible via network.observations dict.

        Examples:
        --------
        ```python
        from tvbo import Network

        # dk_average's weights are its streamline counts, so it names them
        network = Network.from_bids(
            "tvbo/explore/database/networks/bids/dk_average",
            structural_measures=["streamlineCount", "tractLength"],
            observational_measures=["BoldCorrelation"],
        )

        # Access structural connectivity
        print(network.matrix("weight").shape)  # (84, 84)
        ```
        """
        bids_dir = Path(bids_dir)
        read = _read_bids(bids_dir, atlas, structural_measures, observational_measures, kwargs.get("primary_weight"))
        if read.weights is None:
            raise ValueError(f"Could not load structural weights from {bids_dir}. Looked for measures: {read.structural}")
        n_nodes = read.weights.shape[0]
        labels = read.labels or [f"node_{i}" for i in range(n_nodes)]
        length_measure = read.structural[1] if len(read.structural) > 1 else None
        declared_length_unit = _declared_length_unit(read.measure_units, length_measure)
        if declared_length_unit:
            kwargs.setdefault("distance_unit", declared_length_unit)
        instance = cls(
            nodes=[_dm().Node(id=i, label=labels[i]) for i in range(n_nodes)],
            edges=[],
            number_of_nodes=n_nodes,
            label=read.atlas or bids_dir.name,
            observational_measures=list(read.observations) or None,
            **kwargs,
        )
        instance.set_array("edges/weight", read.weights)
        if read.lengths is not None:
            instance.set_array("edges/length", read.lengths)
        for measure, data in read.observations.items():
            instance.set_array(f"edges/{measure}", data)
        object.__setattr__(instance, "_bids_dir", str(bids_dir))
        object.__setattr__(instance, "_bids_measure_units", read.measure_units)
        _name_atlas(instance, read.atlas)
        return instance

    # NOTE: the canonical `observations` property is defined later in this class (source-agnostic: resolves BIDS-loaded and inline-store data, keyed by `observational_measures`).

    def load_from_bids(
        self,
        bids_dir: str | Path,
        structural_measures: list[str] | None = None,
        observational_measures: list[str] | None = None,
        atlas: str | None = None,
    ) -> "Network":
        """Load BEP017 data into existing network.

        Allows loading structural connectivity and/or observational targets independently into an already-configured network (preserves coupling). An empty ``structural_measures`` list reads no structural measure; ``None`` discovers them.

        Parameters
        ----------
        bids_dir : str or Path
            Path to BEP017-compliant BIDS directory.
        structural_measures : list of str, optional
            Measures for structural connectivity, weights first and the tract length second.
            If None, the weights (the measure ``primary_weight`` names, else ``weight``) and a tract length from the folder's ``meas-*`` relmat files (:func:`_discover_bids_measures`), which refuses a folder whose measures do not include the weights.
        observational_measures : list of str, optional
            Measures for observational targets (e.g., ["BoldCorrelation"]).
            If None, does not load observational data.
        atlas : str, optional
            Atlas name to filter files. Auto-detected if not provided.

        Returns:
        -------
        Network
            Self (for method chaining).

        Example:
        -------
        >>> network = Network()
        >>> network.load_from_bids(
        ...     "tvbo/explore/database/networks/bids/dk_average",
        ...     structural_measures=["streamlineCount", "tractLength"],
        ...     observational_measures=["BoldCorrelation"],
        ... )
        """
        bids_dir = Path(bids_dir)
        read = _read_bids(bids_dir, atlas, structural_measures, observational_measures, self.primary_weight)
        if read.weights is not None:
            n_nodes = read.weights.shape[0]
            self.set_array("edges/weight", read.weights)
            if read.lengths is not None:
                self.set_array("edges/length", read.lengths)
            self.number_of_nodes = n_nodes
            self.number_of_regions = n_nodes
            if read.labels:
                self.nodes = [_dm().Node(id=i, label=read.labels[i]) for i in range(n_nodes)]
            _name_atlas(self, read.atlas)
        if read.observations:
            for measure, data in read.observations.items():
                self.set_array(f"edges/{measure}", data)
            existing = list(self.observational_measures or [])
            self.observational_measures = existing + [m for m in read.observations if m not in existing]
        object.__setattr__(self, "_bids_dir", str(bids_dir))
        return self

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
        weights = _resident_form(weights)
        n_nodes = weights.shape[0]

        self.set_array("edges/weight", weights)
        if lengths is not None:
            self.set_array("edges/length", lengths)

        # Update node count
        self.number_of_nodes = n_nodes
        self.number_of_regions = n_nodes

        # Update nodes if labels provided
        if labels is not None:
            self.nodes = [_dm().Node(id=i, label=labels[i]) for i in range(n_nodes)]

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
        from tvbo.generate.backends.tvb.adapter import from_tvb_zip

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
        from tvbo.generate.backends.tvb.adapter import from_tvb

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
        from tvbo.generate.backends.tvb.adapter import from_tvb_surface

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

    def to_bep017(self, output_dir: str | Path):
        """Export to BEP017-compatible per-measure files.

        Each template edge becomes a separate TSV + JSON sidecar.

        Parameters
        ----------
        output_dir : str or Path
            Output directory for BEP017 files.
        """
        from tvbo.specify.sources.converters import to_bep017

        to_bep017(self, output_dir)

    # ── BIDS filename ─────────────────────────────────────────────

    @property
    def bids_filename(self) -> str:
        """Generate BIDS-compliant filename using pybids build_path (§6.5).

        Reads entities directly from Network attributes — no YAML serialization round-trip needed.  Sensor networks (descriptor ``"sensors"``) use ``SENSOR_PATTERNS``; all others use ``RELMAT_PATTERNS``.

        Returns:
        -------
        str
            BIDS-compliant filename for this network.

        Examples:
        --------
        >>> net.bids_filename
        'tpl-MNI152NLin2009cAsym_..._desc-SCFC_relmat.h5'
        """
        from bids.layout.writing import build_path

        if getattr(self, "descriptor", None) in ("sensors", "projection"):
            from tvbo.specify.sources.converters import sensor_entities
            from tvbo.specify.sources.network_io import SENSOR_PATTERNS

            return build_path(sensor_entities(self), SENSOR_PATTERNS)

        from tvbo.specify.sources.converters import relmat_entities
        from tvbo.specify.sources.network_io import RELMAT_PATTERNS

        return build_path(relmat_entities(self), RELMAT_PATTERNS)

    # ── Platform retrieval (§12.8) ────────────────────────────────

    TVBO_PLATFORM_URL: ClassVar[str] = "https://tvbo.charite.de"

    @classmethod
    def from_platform(
        cls,
        atlas: str,
        tractogram: str = "dTOR",
        base_url: str = TVBO_PLATFORM_URL,
        cache_dir: str | Path | None = None,
    ) -> "Network":
        """Download a normative connectivity network from the tvbo platform.

        Fetches the sidecar (YAML) and companion (HDF5) from the tvbo API and caches locally for subsequent loads. It hands out the one network the platform lists for *atlas* and *tractogram*, and refuses several, naming them. tvbo hands out no archived data (register AR1), so it reads the platform's listing with the networks the BIDS rename archived left out (:func:`_platform_networks`), and refuses an archived network the platform lists alone, by the id or the ``bids_filename`` the listing gives it, or once the name its sidecar's BIDS entities spell (:func:`~tvbo.specify.sources.converters.relmat_entities`) is an archived network's, with the refusal a lookup of its stem gets (:func:`~tvbo.explore.database.refuse_archived`): before anything is written to the cache, and again when the cache holds it from an earlier download. *atlas* is read as :meth:`from_db` reads one, so an older spelling of archived networks (``Schaefer1000``) is refused before the platform is asked, and an atlas the platform lists no network of raises naming the spellings it lists that match in any case (:func:`_no_platform_network`).

        Parameters
        ----------
        atlas : str
            Atlas name (e.g., "DesikanKilliany", "Schaefer2018").
        tractogram : str
            Tractogram name (default: "dTOR").
        base_url : str
            Platform base URL.
        cache_dir : str or Path or None
            Local cache directory (default: ``~/.tvbo/networks``).

        Returns:
        -------
        Network
            Network loaded from platform (cached locally).

        Raises:
        -------
        ValueError
            When no network or several answer to *atlas* and *tractogram*, or only networks the BIDS rename archived do, or the one that answers is such a network.
        """
        import requests
        import yaml as yaml_module
        from bids.layout.writing import build_path

        from tvbo.specify.sources.converters import relmat_entities
        from tvbo.specify.sources.network_io import RELMAT_PATTERNS, load_network

        if cache_dir is None:
            cache_dir = Path.home() / ".tvbo" / "networks"
        cache_dir = Path(cache_dir).expanduser()

        api = f"{base_url.rstrip('/')}/api/v1/networks"

        query = {"atlas": atlas, "tractogram": tractogram}
        matches = _platform_networks(api, query)
        if not matches:
            raise ValueError(_no_platform_network(api, query))
        if len(matches) > 1:
            raise ValueError(
                f"Several networks found for atlas={atlas}, tractogram={tractogram}: "
                f"{', '.join(str(match['id']) for match in matches)}; `from_platform` tells networks apart by atlas and tractogram alone, "
                'so load the one meant by its IRI, `Network(iri="tvbo:networks/<id>")`, from a tvbo installation that holds its data file.'
            )
        net_id = str(matches[0]["id"])

        cached_yaml = cache_dir / f"{net_id}.yaml"
        cached_h5 = cache_dir / f"{net_id}.h5"
        cached = cached_yaml.exists() and cached_h5.exists()
        if cached:
            sidecar = yaml_module.safe_load(cached_yaml.read_text())
        else:
            r = requests.get(f"{api}/{net_id}/sidecar")
            r.raise_for_status()
            sidecar = yaml_module.safe_load(r.text)
        if spelled := build_path(relmat_entities(sidecar), RELMAT_PATTERNS):
            refuse_archived("Network", NETWORK_DIR.name, lambda old: old.lower() == Path(spelled).stem.lower())

        if not cached:
            r = requests.get(f"{api}/{net_id}/data")
            r.raise_for_status()
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached_h5.write_bytes(r.content)
            cached_yaml.write_text(yaml_module.dump({**sidecar, "data_file": cached_h5.name}, sort_keys=False))
        return load_network(cached_yaml)

    @classmethod
    def list_platform_networks(cls, base_url: str = TVBO_PLATFORM_URL, **filters) -> list[dict]:
        """List the normative networks the tvbo platform holds, those the BIDS rename archived left out (register AR1-a, :func:`_platform_networks`).

        An atlas filter is read as :meth:`from_db` reads one, so an older spelling of archived networks is refused before the platform is asked, and filters the platform answers with archived networks alone are refused as a lookup of their stems is. Filters it answers with none give an empty list, as :meth:`list_db` gives one for entities no network carries.

        Parameters
        ----------
        base_url : str
            Platform base URL.
        **filters
            Filtering parameters (e.g., atlas="DesikanKilliany").

        Returns:
        -------
        list[dict]
            List of network summaries, empty when the platform lists none for *filters*.

        Raises:
        -------
        ValueError
            When *filters* name an older spelling of archived networks, or the platform answers them with archived networks alone.
        """
        return _platform_networks(f"{base_url.rstrip('/')}/api/v1/networks", filters)

    @classmethod
    def load(cls, source: str | Path | None = None, **entities) -> Union["Network", list["Network"]]:
        """Unified loader: file path, database name, or BIDS entities.

        Accepts any of:

        - **File path** (YAML, JSON, or HDF5): loads from disk.
          For HDF5, automatically finds the companion YAML sidecar.
        - **Short name**: resolves via the tvbo database (e.g. ``"Lobar"``, ``"DesikanKilliany"``).
        - **BIDS entities** as keyword arguments
          (e.g. ``atlas="Schaefer2018", scale="100"``).

        Parameters
        ----------
        source : str or Path, optional
            A file path or database name.  When omitted, BIDS entity kwargs are used to search the database.
        **entities
            BIDS key-value filters (``atlas``, ``rec``, ``scale``,
            ``desc``, ``seg``, ``cohort``, …).

        Returns:
        -------
        Network or list[Network]
            A single Network, or a list when multiple BIDS matches occur.

        Examples:
        --------
        >>> Network.load("Lobar")                               # database name
        >>> Network.load("networks/my_network.yaml")            # YAML file
        >>> Network.load("networks/my_network.h5")              # HDF5 companion
        >>> Network.load(atlas="Schaefer2018", scale="100")     # BIDS entities
        """
        if source is not None:
            p = Path(source)
            ext = p.suffix.lower()
            # HDF5 companion → itself when self-describing, else its YAML/JSON sidecar
            if ext in (".h5", ".hdf5"):
                from tvbo.specify.sources.network_io import read_embedded_metadata

                if read_embedded_metadata(p) is not None:
                    return cls.from_file(str(p))
                sidecar = p.with_suffix(".yaml")
                if not sidecar.exists():
                    sidecar = p.with_suffix(".json")
                if not sidecar.exists():
                    raise FileNotFoundError(f"No YAML/JSON sidecar found for {p}")
                return cls.from_file(str(sidecar))
            # Explicit sidecar path
            if ext in (".yaml", ".yml", ".json") or p.is_file():
                return cls.from_file(str(p))
            # No extension / not a file → treat as database name
            return cls.from_db(str(source), **entities)
        # No source → BIDS entity search
        if entities:
            return cls.from_db(**entities)
        raise ValueError("Provide a file path, database name, or BIDS entities.")

    @classmethod
    def from_db(cls, name: str | None = None, **entities) -> Union["Network", list["Network"]]:
        """Load a Network from the tvbo database by name or BIDS entities.

        Supports two modes:

        1. **By name** (existing): ``Network.from_db("DesikanKilliany")``
        2. **By BIDS key-values**: ``Network.from_db(atlas="DesikanKilliany", rec="dTOR")``

        BIDS entity keys match the ``key-value`` pairs in filenames, e.g. ``atlas``, ``rec``, ``scale``, ``seg``, ``desc``, ``cohort``.

        When entities match a single file, returns a Network. When multiple match, returns a list of Networks. When none matches, an atlas spelled as older records spell it that names networks the BIDS rename archived (``atlas="Schaefer1000"``) is refused as a lookup of their stems is, since tvbo hands out no archived data (register AR1, :func:`_retired_network`); any other query raises ``FileNotFoundError``.

        Parameters
        ----------
        name : str, optional
            Short name or atlas name (legacy mode). Ignored when entities are given.
        **entities
            BIDS key-value filters. All specified entities must match.

        Returns:
        -------
        Network or list[Network]

        Examples:
        --------
        >>> sc = Network.from_db("DesikanKilliany")        # by name
        >>> sc = Network.from_db(atlas="DesikanKilliany", rec="dTOR")
        >>> scs = Network.from_db(atlas="Schaefer2018", scale="100")  # list
        """
        if not entities:
            from tvbo.explore.database import resolve

            return cls.from_file(str(resolve("Network", name)))

        matches = _filter_networks_by_entities(entities)
        if len(matches) == 0:
            if (spelled := _older_spelling(entities)) is not None:
                _retired_network(spelled)
            available = [f.stem for f in NETWORK_DIR.glob("*.yaml")]
            raise FileNotFoundError(f"No network matching {entities}. Available: {sorted(available)}")
        if len(matches) == 1:
            return cls.from_file(str(matches[0]))
        return [cls.from_file(str(m)) for m in sorted(matches)]

    @classmethod
    def list_db(cls, **entities) -> list[str]:
        """List available networks in the tvbo database, optionally filtered.

        Parameters
        ----------
        **entities
            BIDS key-value filters (e.g. ``atlas="Schaefer2018"``).

        Returns:
        -------
        list[str]
            Sorted list of matching network stems.

        Examples:
        --------
        >>> Network.list_db()                            # all networks
        >>> Network.list_db(atlas="Schaefer2018")        # only Schaefer
        >>> Network.list_db(rec="dTOR", scale="100")     # dTOR at scale 100
        """
        if not entities:
            from tvbo.explore.database import list_entries

            return list_entries("Network")
        return sorted(m.stem for m in _filter_networks_by_entities(entities))

    # Keep nodes and regions synchronized on assignment
    def __setattr__(self, name: str, value: Any) -> None:
        # Accept Network objects for parent_network
        if name == "parent_network" and value is not None:
            if isinstance(value, _dm().Network):
                object.__setattr__(self, "_parent_network_obj", value)
                value = _network_ref_string(value)

        super_setattr = super().__setattr__

        super_setattr(name, value)

    def to_yaml(self, filepath: str | None = None, format: str = "tvbo") -> str:
        """Serialize Network to YAML format.

        Parameters
        ----------
        filepath : str, optional
            Path to save YAML file. If None, returns YAML string.
        format : str
            Output format: "tvbo" (default) or "pyrates".
            PyRates format generates a complete experiment YAML (network + dynamics).

        Returns:
        -------
        str
            YAML representation of the Network

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        yaml_str = sc.to_yaml()
        sc.to_yaml("connectome.yaml")  # Save to file
        sc.to_yaml("network.yaml", format="pyrates")  # PyRates format
        ```
        """
        if format.lower() == "pyrates":
            from tvbo.generate.backends.pyrates.circuit import to_pyrates_yaml_string
            from tvbo.generate.formats import refuse_code_in_record

            refuse_code_in_record(self, "pyrates-yaml")
            return to_pyrates_yaml_string(network=self, filepath=filepath)
        else:
            from tvbo.specify.records import to_yaml as _to_yaml

            with self._naming_files_from(Path(filepath).parent if filepath else None):
                return _to_yaml(self, filepath)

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

    # Back-compat pointer
    @property
    def metadata(self) -> "Network":
        """Back-compatible pointer that returns the network itself as its metadata."""
        return self

    # ---- Numeric accessors (compute on demand; no extra attributes) ----
    def _matrix_from_array(self, arr: np.ndarray | JaxArray) -> "Matrix":
        arr = jnp.array(arr)
        N0, N1 = arr.shape
        x = _dm().BrainRegionSeries(values=[str(i) for i in range(N0)])
        y = _dm().BrainRegionSeries(values=[str(i) for i in range(N1)])
        return _dm().Matrix(x=x, y=y, values=arr.reshape(-1).astype(jnp.float32).tolist())

    def node_index_map(self) -> dict[int, int]:
        """``{Node.id: row/column index}`` for the connectome matrices.

        ``Node.id`` is a *unique identifier* (``dcterms:identifier``), not a position: a network may declare ``[{id: 0}, {id: 2}]`` and its edges then address nodes by those ids, while the matrices are indexed by declaration order. Matrix-only networks (no ``nodes``) address rows directly, so the map is the identity there.
        """
        return {(i if getattr(nd, "id", None) is None else int(nd.id)): i for i, nd in enumerate(self.nodes or [])}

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
        return [_label_or_id(n.label, n.id) for n in self.nodes]  # type: ignore[union-attr]

    def node_order(self) -> tuple[list[str], dict[str, str]]:
        """This network's node labels in its own order with every alias that names one of them (:meth:`region_alias_map`): what a sourced array is laid out on by name (:func:`tvbo.specify.sources.dataref.on_node_order`)."""
        return self.node_labels, self.region_alias_map()

    def _atlas_terminology_entities(self) -> dict:
        """Parcellation-terminology entities for this network's atlas, or ``{}``.

        Reads the SANDS ``terminology.entities`` of the atlas :meth:`get_atlas` finds, by the name ``parcellation.atlas.name`` gives in any case and the ``seg`` and ``scale`` of the network's ``bids:`` block. Returns ``{}`` when the network declares no atlas or the atlas has no terminology. A network that DOES declare an atlas the database does not hold still returns ``{}`` (a custom parcellation is entitled to have no crosswalk) but warns, because the visible symptom is otherwise a reconciliation that silently matches only the labels that happen to agree verbatim; an atlas name several atlases answer to, with nothing stated to narrow it, raises.
        """
        parc = getattr(self, "parcellation", None)
        atlas = getattr(parc, "atlas", None) if parc is not None else None
        name = getattr(atlas, "name", None) if atlas is not None else None
        if not name:
            return {}
        found = self.get_atlas()
        if found.metadata_file is None:
            import logging

            logging.getLogger(__name__).warning(
                "Network declares atlas %r, which the database does not hold — region aliases unavailable, "
                "so a by_label reconciliation will match only labels that agree verbatim.",
                name,
            )
            return {}
        return getattr(getattr(found, "terminology", None), "entities", None) or {}

    def region_alias_map(self) -> dict[str, str]:
        """Map each node's canonical label AND every known alias -> canonical label.

        Aliases are alternative label strings that denote the SAME region under a different nomenclature. They come from two sources, unioned: each node's own ``alternateName`` (inline on the network) and, when the network declares a parcellation atlas, that atlas terminology's names per region. The atlas join is by NAME, never by position, and matches a region to a node whose label is either the region's canonical name or any of its ``alternateName`` entries — so a network that spells a region divergently (``Left-Thalamus-Proper`` where the atlas says ``L_Thalamus``) still inherits that region's whole crosswalk, keyed on the label the network itself uses. The identity ``label -> label`` is always included so exact matches still resolve.

        Used by ``by_label`` node reconciliation so a dataset-sourced target whose nodes carry a divergent convention (e.g. ``THALAMUS_LEFT`` for ``L_Thalamus``) aligns by name. Raises when one alias would map to two different canonical labels, or when one atlas region's names match several nodes — an ambiguous crosswalk must fail loudly rather than silently mis-assign a region (and, in particular, a hemisphere).
        """
        labels = self.node_labels
        canon_set = set(labels)
        index: dict[str, str] = {}

        def _add(alias: str, canonical: str) -> None:
            prev = index.get(alias)
            if prev is not None and prev != canonical:
                raise ValueError(
                    f"Ambiguous node alias {alias!r}: maps to both {prev!r} and "
                    f"{canonical!r}. A region alias must identify exactly one node."
                )
            index[alias] = canonical

        for lbl in labels:
            _add(str(lbl), str(lbl))
        for node in self.nodes or []:
            canonical = str(getattr(node, "label", "") or "")
            for alias in getattr(node, "alternateName", None) or []:
                _add(str(alias), canonical)
        for key, ent in self._atlas_terminology_entities().items():
            names = {str(getattr(ent, "name", None) or key)}
            names.update(str(alias) for alias in getattr(ent, "alternateName", None) or [])
            hits = sorted(names & canon_set)
            if not hits:
                continue  # atlas region not present in this (sub)network
            if len(hits) > 1:
                raise ValueError(
                    f"Ambiguous atlas region {key!r}: its names {hits} match more than "
                    f"one node of this network. A region must identify exactly one node."
                )
            for alias in sorted(names - {hits[0]}):
                _add(alias, hits[0])
        return index

    def as_data_file_reference(self, data_file: str):
        """A compact datamodel ``Network`` that points at *data_file* and still IS this network.

        Freezing a connectome writes its matrices to a companion file and replaces the network in the rendered spec with this reference, so what travels beside ``data_file`` has to be everything the reloaded network needs in order to behave identically: the inline coupling / transforms / parameters, the scalar identity, the measure declarations — ``Network.observations`` and the structural resolution gate on those, so a companion holding ``BoldCorrelation`` data is invisible unless the reference also declares ``observational_measures: [BoldCorrelation]`` — and the ``parcellation``, which names the atlas that a ``by_label`` node crosswalk resolves against. Carrying the parcellation cannot re-expand the node set, because ``data_file`` makes the loader defer connectivity to the companion store. The ``realisation`` travels too, and on a network realised per trial so does its ``graph_generator``: the companion holds trial 0's realisation, and each trial's realisation builds from the generator and the seeded transforms again (:meth:`trial_realisations`), so a kit run from the frozen spec integrates the realisations the recipe does.

        Note that ``observations`` is deliberately NOT copied: it is a runtime view over the companion's measures, not a schema slot, and ``observational_measures`` is what reconstructs it.

        A layer this network reads through ``used:`` and has not read under its current binding (:meth:`unread_sourced_layers`) has no values in the companion, so the reference keeps the declared template edges and the reloaded network reads that layer per run again. One that was read is in the companion as the bound subject's array, as a result's provenance needs it. An explicit edge between two nodes is never copied: it comes back from the companion's sidecar, and beside ``data_file`` it would read as connectivity already in hand, so the companion would not be opened.

        The reference is built as written: it names a companion that may not exist yet, and resolving it is the reloaded network's job.
        """
        from tvbo.specify.sources.origin import as_written

        with as_written():
            ref = _dm().Network(data_file=data_file)
        for key, value in keyed_items(getattr(self, "coupling", None), "coupling"):
            ref.coupling[key] = value
        if getattr(self, "transforms", None):
            ref.transforms = list(self.transforms)
        unread = set(self.unread_sourced_layers())
        if unread:
            ref.edges = [
                edge
                for edge in self.edges
                if _is_template_edge(edge)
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

    @property
    def atlas(self) -> Any:
        """Brain atlas associated with this connectome.

        Returns:
        -------
        Atlas
            Atlas object containing parcellation metadata

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        atlas = sc.atlas
        print(atlas.region_labels)
        ```
        """
        return self.get_atlas()

    def get_atlas(self) -> Any:
        """Retrieve the Atlas object for this connectome: the atlas its ``parcellation`` names, narrowed by the ``seg`` and ``scale`` its ``bids:`` block states, so a Schaefer2018 connectome has its own parcellation among the twenty (:meth:`~tvbo.specify.methods.atlas.BrainAtlasMethods.of`).

        Returns:
        -------
        Atlas
            Atlas instance with parcellation metadata and terminology

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        atlas = sc.get_atlas()
        ```
        """
        from tvbo.specify.datamodel import BrainAtlas as Atlas
        from tvbo.specify.sources.cohort import short_entities

        parc = getattr(self, "parcellation", None)
        atlas_data = parc.atlas if parc and hasattr(parc, "atlas") else None  # type: ignore[attr-defined]
        narrow = {key: value for key, value in short_entities(getattr(self, "bids", None)).items() if key in ("seg", "scale")}
        return Atlas.of(atlas_data, **narrow)

    def compute_delays(self, output_unit: str | None = None) -> np.ndarray | JaxArray:
        """Deprecated: use :meth:`calculate_delays` instead.

        Parameters
        ----------
        output_unit : str, optional
            Passed through to ``calculate_delays(output_unit=...)``.
        """
        import warnings

        warnings.warn(
            "compute_delays() is deprecated, use calculate_delays() instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.calculate_delays(output_unit=output_unit)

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

            For tvb, ``time_unit`` is the clock of the run the connectivity is built for (`tvbo.generate.backends.tvb.adapter.to_tvb`), ms unless given.

        Returns:
        -------
        Any
            Connectivity object in the specified format.
        """
        if format == "tvb":
            from tvbo.generate.backends.tvb.adapter import to_tvb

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
                    target = _dm().Network.from_file(str(NETWORK_DIR / ref))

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

    def calculate_delays(
        self,
        conduction_speed: float | None = None,
        output_unit: str | None = None,
        dt: float | None = None,
    ) -> np.ndarray | JaxArray:
        """The signal propagation delay of every connection, as the network declares it.

        The delay is read in this order, and the first source that answers is the one used (`delay_source` names it):

        1. **A stored ``delay`` layer**, an edge matrix of that name. It states its unit as ``unit:`` on its entry under ``edges:``, which must be a time; without one it is in the network's time unit.
        2. **Per-edge delays**, explicit edges that carry ``source``, ``target`` and a positive ``delay`` parameter, in the network's time unit.
        3. **Tract length over conduction speed**, ``lengths / conduction_speed``, in the distance unit over the speed's unit (ms for mm and mm/ms).

        The ``transforms:`` entries whose target is ``delay`` are then applied in declaration order. Inside such an equation ``delay`` is the value read above, any other edge layer is readable by name, and ``dt`` is the integration step of the experiment running the network, which the caller passes as *dt*.

        With *output_unit* the delays come back in that unit whatever their source. Each source is converted from the unit it is stated in before the transforms run, so ``delay`` and ``dt`` meet in one unit; the network's time unit is ms unless it declares one, and a conduction speed that states no unit is distance per that unit. Without *output_unit* a stored layer that states a ``unit:`` is brought to the network's time unit and the other two sources are returned as stated. `integrated_delays` is the read a run makes.

        Parameters
        ----------
        conduction_speed : float, optional
            Conduction speed for the third source. If *None*, uses ``self.conduction_speed``. A stored layer and per-edge delays do not depend on it.
        output_unit : str, optional
            The time unit the delays are returned in (e.g. ``"ms"``, ``"s"``), which is also the unit of *dt*.
        dt : float, optional
            The integration step for a transform on ``delay`` that names ``dt``, in *output_unit*, or in the network's time unit where none is asked for.

        Returns:
        -------
        np.ndarray or jax.Array
            Delay matrix (N x N). For edge-based networks, entries without an edge are ``NaN``.

        Raises:
        ------
        ValueError
            If no source answers, if the stored layer's unit is not a time, or if a transform on ``delay`` names ``dt`` and none was passed.

        Examples:
        --------
        ```python
        import matplotlib.pyplot as plt
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        delays = sc.calculate_delays(conduction_speed=3.0)
        plt.imshow(delays, cmap='viridis')
        plt.colorbar(label='Delay (ms)')
        ```
        """
        return self._delays_or_raise(conduction_speed=conduction_speed, dt=dt, unit=output_unit)

    def integrated_delays(self, dt: float | None = None, time_unit: str | None = None) -> np.ndarray | JaxArray:
        """The delay of every connection as a run integrates it, the one read every site that builds or sizes a delayed run makes.

        *dt* is the integration step and *time_unit* the clock it is in, ``None`` standing for the network's own time unit. Every network is read in that clock, as `calculate_delays` reads it with *dt* and *time_unit*, whether its delays are a ``delay`` layer, per-edge values or tract length over conduction speed, so the source, a function that rewrites it and the step that function names meet in one unit, and declaring a delay that changes no value changes no delay. A network that declares no time unit takes the clock for its own, as every scope without a unit takes the one outside it (`time_unit_of`). A backend that divides tract length by conduction speed in its own code scales the lengths by `derived_delay_clock_factor` first, so it divides the same numbers; where it divides in JAX or in single precision, a delay that falls exactly between two steps can round to the other step.
        """
        unit, home = self._clock_and_home(time_unit)
        return self._delays_or_raise(dt=dt, unit=unit, home=home)

    def _clock_and_home(self, time_unit: str | None = None) -> tuple[str, str]:
        """``(clock, home)``: the unit a read is asked in and the network's own time unit. A network that declares no time unit takes *time_unit* for its own, and a read that names no clock is in the network's."""
        from tvbo.specify.units import time_unit_of

        home = time_unit_of(self, {"time_unit": time_unit})
        return time_unit or home, home

    def length_over_speed_factor(self, time_unit: str | None = None) -> float:
        """The factor that brings this network's distance unit over its conduction speed's unit into *time_unit*, the network's own time unit when ``None``: 0.001 for mm over mm/ms on a clock of seconds.

        Decided from the units alone, for a caller whose tract lengths are not this network's to look at: lengths written later, or distances stated on single edges. Units that give no time, or that are not known, raise a ``ValueError`` naming them.
        """
        return self._length_over_speed_factor(*self._clock_and_home(time_unit))

    def derived_delay_clock_factor(self, time_unit: str | None = None) -> float:
        """The factor a reader that divides tract length by conduction speed scales the lengths by, so that the quotient is a delay in *time_unit*: `length_over_speed_factor`, or 1 where the units give no factor and the network holds no tract.

        A network whose lengths are absent, or of which none is above zero, integrates no delay from them, so units that give no time are no error there. The lengths are read only where the units fail, and lengths read through a reference no run has bound are taken to hold a tract.
        """
        return self._length_factor(
            *self._clock_and_home(time_unit), lambda: self.delays_await_binding() or _holds_tract(self.lengths_matrix)
        )

    def _length_factor(self, unit: str, home: str, holds_tract) -> float:
        """`_length_over_speed_factor`, or 1 where the units give no factor and *holds_tract*, called only then, answers no."""
        try:
            return self._length_over_speed_factor(unit, home)
        except ValueError:
            if holds_tract():
                raise
            return 1.0

    def _lengths_in(self, lengths, unit: str, home: str):
        """*lengths* times `_length_factor`, the array itself at a factor of 1."""
        factor = self._length_factor(unit, home, lambda: _holds_tract(lengths))
        return lengths if factor == 1.0 else lengths * factor

    def edge_delay_clock_factor(self, time_unit: str | None = None) -> float:
        """The factor that brings a delay stated on an explicit edge, which is in the network's time unit, into *time_unit*; for a writer that reads the edges one by one where `integrated_delays` returns the whole matrix."""
        return self._delay_unit_factor("edges", *self._clock_and_home(time_unit))

    def lengths_on_clock(self, lengths, time_unit: str | None = None):
        """*lengths*, an array of tract lengths of this network, scaled by the factor `derived_delay_clock_factor` gives for them, so that dividing them by the conduction speed gives delays in *time_unit*; the array itself where the factor is 1.

        `integrated_delays` and the adapters that hand a backend its lengths scale them here before the division, and generated code multiplies by the same factor first, so all of them compute a delay in one order of operations.
        """
        return self._lengths_in(lengths, *self._clock_and_home(time_unit))

    def _delays_or_raise(self, **read) -> np.ndarray | JaxArray:
        """`_delays` for a caller that needs an answer: the delays as an array, a ``delay`` layer stored sparse made dense, or `NoDelays` for a network that holds neither a delay nor a tract length."""
        from scipy import sparse

        delays, _ = self._delays(**read)
        if delays is None:
            raise NoDelays("Lengths matrix is not available")
        return delays.toarray() if sparse.issparse(delays) else delays

    def delay_source(self) -> str | None:
        """The source `calculate_delays` reads, in its order: ``"layer"`` for a ``delay`` layer, stored or declared under ``edges:``, ``"edges"`` for a positive delay on an explicit edge, ``"lengths"`` for tract lengths, ``None`` for a network that carries none of them.

        Decided from the header and the declaration, without reading a matrix. Every reader that has to know where the delays come from asks here, so the order is stated once.
        """
        if self._delay_layer_declared():
            return "layer"
        if any((edge_param(edge, "delay") or 0) > 0 for edge in self._placed_edges()):
            return "edges"
        return "lengths" if self.carries("length") else None

    def declares_delays(self) -> bool:
        """Whether this network states its delays itself instead of leaving them to tract length over conduction speed or to its explicit edges: by a ``delay`` layer, stored or declared under ``edges:``, or by a ``transforms:`` entry on ``delay``.

        What a backend asks before it derives delays from tract lengths in its own code, since a network that answers true here integrates other delays than that derivation gives.
        """
        return self.delay_declaration() is not None

    def delay_declaration(self) -> str | None:
        """How this network declares its delays, in the words a message uses: a ``delay`` layer, a transform on ``delay``, or both; ``None`` where it declares neither."""
        forms = []
        if self._delay_layer_declared():
            forms.append("a `delay` layer")
        if self.transforms_for("delay"):
            forms.append("a transform on `delay`")
        return " and ".join(forms) or None

    def states_delays(self) -> bool:
        """Whether this network states its delays itself, by declaring them (`declares_delays`) or on its explicit edges (`delay_source`), so that a reader has a delay matrix to take from it and not a tract length to divide."""
        return self.declares_delays() or self.delay_source() == "edges"

    def _delay_layer_declared(self) -> bool:
        """Whether a ``delay`` layer exists under either spelling: a matrix in hand or on file, or a layer entry under ``edges:`` of that label."""
        if set(_DELAY_TARGETS) & {str(n).lower() for n in self.matrix_names}:
            return True
        return self._delay_layer_edge() is not None

    def _delay_layer_edge(self):
        """The layer entry under ``edges:`` (no endpoints, no other network) that names the ``delay`` layer, or ``None``."""
        for edge in self.edges or []:
            if (
                _is_template_edge(edge)
                and not _is_route(edge)
                and str(getattr(edge, "label", "") or "").lower() in _DELAY_TARGETS
            ):
                return edge
        return None

    def _delays(
        self,
        conduction_speed: float | None = None,
        dt: float | None = None,
        apply_transforms: bool = True,
        unit: str | None = None,
        home: str | None = None,
    ):
        """``(delays, source)``: every connection's delay and the source that answered (`delay_source`), the one read `matrix`, `calculate_delays` and `integrated_delays` share.

        The delays are brought into *unit* from the unit their source states, *home* being the network's time unit for a source that states none (`_delay_unit_factor`), and the transforms on ``delay`` are applied there, with *dt* in the same unit, unless *apply_transforms* is off. ``(None, None)`` for a network with no delay and no tract length to derive one from. A ``delay`` layer declared without values raises instead of falling through to the next source.
        """
        from scipy import sparse

        source, delays = self.delay_source(), None
        if source == "layer":
            delays = self._stored("delay")[0]
            if delays is None:
                raise ValueError(
                    f"{self} declares a `delay` layer under `edges:` that carries no values. Store the matrix (the companion dataset edges/delay, set_matrix('delay', ...), or a `used:` reference), or drop the entry to derive delays from tract lengths."
                )
        elif source == "edges":
            delays = self._delays_from_edges()
        if delays is None:
            delays, source = self._delays_from_lengths(conduction_speed, unit, home), "lengths"
            if delays is None:
                return None, None
        else:
            factor = self._delay_unit_factor(source, unit, home)
            delays = delays if factor == 1.0 else delays * factor
        if apply_transforms:
            for transform in self.transforms_for("delay"):
                delays = self._apply_transform(
                    delays
                    if isinstance(delays, JaxArray)
                    else delays.toarray()
                    if sparse.issparse(delays)
                    else np.asarray(delays),
                    transform,
                    dt=dt,
                )
        return delays, source

    def _delays_from_lengths(self, conduction_speed: float | None = None, unit: str | None = None, home: str | None = None):
        """Tract length over *conduction_speed* (the network's own, else 3.0, when ``None``), in *unit* (`_lengths_in`, *home* being the network's time unit), or in the distance unit over the speed's unit when *unit* is ``None``; ``None`` for a network without tract lengths."""
        from tvbo.specify.units import time_unit_of

        lengths = self.lengths_matrix
        if lengths is None:
            return None
        if unit is not None:
            lengths = self._lengths_in(lengths, unit, home or time_unit_of(self))
        if conduction_speed is None:
            cs_param = getattr(self, "conduction_speed", None)
            conduction_speed = cs_param.value if cs_param and hasattr(cs_param, "value") else 3.0  # type: ignore[attr-defined]
        return lengths / conduction_speed  # type: ignore[operator]

    def _delay_unit_factor(self, source: str, unit: str | None, home: str | None = None) -> float:
        """The factor that brings the delays a ``delay`` layer or the explicit edges state (*source* ``"layer"`` or ``"edges"``) into *unit*, the network's time unit when ``None``.

        A stored layer is stated in the ``unit:`` of its entry under ``edges:``, else in the network's time unit, as per-edge delays are. *home* is the network's time unit as the caller resolved it, `time_unit_of` this network alone when ``None``.

        Raises:
            ValueError: The layer's unit is not a time.
        """
        from tvbo.specify.units import time_unit_factor, time_unit_of

        home = home or time_unit_of(self)
        edge = self._delay_layer_edge() if source == "layer" else None
        layer_unit = getattr(edge, "unit", None) if edge is not None else None
        try:
            return float(time_unit_factor({"unit": str(layer_unit) if layer_unit else home}, {"unit": unit or home}))
        except ValueError as error:
            if not layer_unit:
                raise
            raise ValueError(
                f"the `delay` layer of {self} declares unit {str(layer_unit)!r}, and a delay is a time: {error}. Give the layer a time unit (ms, s), or name the matrix for what it holds (a tract length is `length`)."
            ) from error

    def _delays_from_edges(self) -> np.ndarray | None:
        """Explicit per-edge delays, or ``None`` when no edge declares a positive one.

        Unconnected entries stay ``NaN`` (consumers such as ``adapters.tvboptim._build_graph`` zero them), which is what distinguishes "no edge" from "an edge with delay 0".
        """
        delays = self._edge_matrix(lambda edge, i, j: edge_param(edge, "delay"), fill=np.nan)
        if delays is None or not np.any(np.nan_to_num(delays) > 0):
            return None
        return delays

    def _length_over_speed_factor(self, unit: str, home: str) -> float:
        """The factor that brings this network's distance unit over its conduction speed's unit into *unit*, read from the unit table every other conversion uses (`tvbo.specify.units.unit_expression`); a conduction speed that states no unit is distance per *home*.

        Raises:
            ValueError: One of the units is not known, or distance over speed is not a time; the message names all three.
        """
        from tvbo.specify.units import unit_expression

        distance = str(getattr(self, "distance_unit", None) or "mm")
        speed = self.conduction_speed
        speed_unit = str(speed.unit) if speed is not None and speed.unit else None
        over = speed_unit or f"{distance} per {home}"
        expressions = [unit_expression(name) for name in (distance, speed_unit or home, unit)]
        unknown = [
            name
            for name, expression in zip((distance, speed_unit or home, unit), expressions, strict=True)
            if expression is None
        ]
        if unknown:
            raise ValueError(
                f"the delays of {self} are tract length over conduction speed, in {distance} over {over}, to be read in {unit}, and {', '.join(unknown)} is not a unit tvbo knows."
            )
        length, per, target = expressions
        factor = length / per / target if speed_unit else per / target
        if not factor.is_number:
            raise ValueError(
                f"the delays of {self} are tract length over conduction speed, in {distance} over {over}, which is not a time and cannot be brought into {unit}. State a distance unit and a conduction speed unit whose quotient is a time."
            )
        return float(factor)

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
            The clock *dt* is in. Both are passed on to `integrated_delays`, which a network that declares its delays (`declares_delays`) is read through.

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
        D = self.integrated_delays(dt, time_unit) if self.lengths_matrix is not None or self.declares_delays() else None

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
            declared_delays = None if D is None else np.nan_to_num(np.asarray(D))
            states_delay = declared_delays is None and any(edge_param(edge, "delay") for edge in kept)
            on_clock = self.edge_delay_clock_factor(time_unit) if states_delay else 1.0
            index = self.node_index_map()
            for edge in kept:
                source = edge.source
                target = edge.target
                weight = edge_param(edge, "weight") or 0.0
                if declared_delays is None:
                    delay = (edge_param(edge, "delay") or 0.0) * on_clock
                else:
                    delay = float(declared_delays[index.get(target, target), index.get(source, source)])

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
                    if declared_delays is not None:
                        edge_attrs = {
                            **edge_attrs,
                            "delay": float(declared_delays[index.get(source, source), index.get(target, target)]),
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
            _resolve_positions,
            _threshold_graph,
            plot_graph_bsplot,
            plot_graph_networkx,
        )

        G = self.graph

        # Threshold edges
        if threshold_percentile > 0:
            _threshold_graph(G, self._weights_matrix(), threshold_percentile)

        # Resolve node positions
        resolved_pos = _resolve_positions(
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

    # ── Node mapping (hierarchical composition) ─────────────────────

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

    # ── Generalized edge / matrix API ─────────────────────────────

    def _fill_produced_matrices(self, arrays: dict) -> None:
        """Resolve every Edge that declares a ``producer:`` into ``arrays``, once.

        A produced matrix is what lets a discrete differential operator or a rule-generated connectome be DECLARED — the recipe states the callable that builds it and stays the single source of truth — where a pre-built file needs a prep step run by hand before the spec can execute at all.

        Filling ``_arrays`` is what makes every accessor see it: they do not agree on one entry point (``matrix`` walks a resolution order, ``weights`` reads ``_arrays`` directly), so resolving in only one of them leaves the other silently falling through to whatever it does when a connectome is missing. A stored array still wins — this never overwrites an existing entry.

        Resolution is the shared one (:mod:`tvbo.specify.sources.param_io`), so a matrix producer caches, fingerprints and reports errors exactly as a parameter's does. One consequence differs from a hand-set matrix: the array is a read-only view of the resolve cache, which several Networks may share, so it is transformed by deriving a new array rather than written into.
        """
        from tvbo.specify.sources import param_io

        for edge in self.edges or []:
            label = str(getattr(edge, "label", "") or "")
            if label and getattr(edge, "used", None) is not None:
                if getattr(edge, "producer", None) is not None:
                    raise ValueError(
                        f"network edge {label!r} declares both `used:` and `producer:`; a layer is read or computed, not both."
                    )
                continue
            if not label or _array_key(label) in arrays or getattr(edge, "producer", None) is None:
                continue
            source_dir = getattr(self, "_source_dir", None)
            produced = param_io.resolve(edge, source_dir=Path(source_dir) if source_dir else None, context=self)
            if produced is None:
                raise ValueError(
                    f"network edge {label!r}: its `producer:` returned nothing. A matrix "
                    "producer must return the (n, n) array or sparse matrix itself, or a "
                    "dict from which `output:` names one."
                )
            self._check_produced_side(label, produced)
            arrays[_array_key(label)] = produced

    def _check_produced_side(self, label: str, produced) -> None:
        """Refuse a square layer a ``producer:`` built for another number of nodes than this network carries, with both counts; a layer that is not square, a projection onto other nodes, is not compared."""
        shape, n = tuple(getattr(produced, "shape", ())), len(self.nodes or [])
        if n and len(shape) == 2 and shape[0] == shape[1] != n:
            selected = getattr(self, "_selected_from", None)
            kept = f" (the {n} its `node_selection` keeps of {selected[1]})" if selected is not None else ""
            raise ValueError(
                f"network edge {label!r}: its `producer:` built a {shape[0]} x {shape[1]} layer for a network of {n} nodes{kept}. A produced layer has a row and a column for each node the network carries."
            )

    def _read_sourced_layers(self, names) -> None:
        """Make resident each layer among *names* that an edge declares with ``used:``, on the first read of that layer.

        Per layer and on demand, so reading a layer the companion holds asks nothing of a layer that needs the run's subject, and reading the sourced one before a subject is bound raises there instead of returning a stand-in.
        """
        resident = self._resident()
        wanted = {str(name).lower() for name in names}
        for edge in self.edges or []:
            label = str(getattr(edge, "label", "") or "")
            key = _array_key(label) if label else None
            if key is None or key in resident or getattr(edge, "used", None) is None or label.lower() not in wanted:
                continue
            resident[key] = self._sourced(edge.used, f"edge {label!r}")
            self._sourced_keys().add(key)

    def _sourced_keys(self) -> set:
        """The resident keys a ``used:`` edge filled, which a new :meth:`bind_references` drops."""
        try:
            return object.__getattribute__(self, "_sourced_array_keys")
        except AttributeError:
            object.__setattr__(self, "_sourced_array_keys", set())
            return object.__getattribute__(self, "_sourced_array_keys")

    def bind_references(self, *, subject=None, session=None, datasets=None, results_root=None, source_dir=None) -> "Network":
        """State what this network's ``used:`` references resolve against, and drop what an earlier binding read.

        A layer or a transform argument declared with ``used:`` names a cohort, an analysis or an experiment, and none of those can be found from the network alone: *datasets* are the study's (where a ``cohort`` is declared), *subject* is the run's own (the cohort member whose file a layer reads) and *session* the session of that subject it runs, *results_root* is where analysis and experiment containers lie, and *source_dir* resolves a relative ``bids_root``. Unset, the results directory is the one the study layout gives the study this network was loaded from. Binding a different subject re-reads every sourced layer, and recomputes every ``producer:`` layer since a producer may read one, so one network spec serves a whole cohort. Returns ``self``.
        """
        object.__setattr__(
            self,
            "_reference_binding",
            {
                "subject": subject,
                "session": session,
                "datasets": datasets,
                "results_root": results_root,
                "source_dir": source_dir,
            },
        )
        object.__setattr__(self, "_reference_cache", {})
        resident = self._resident()
        produced = {_array_key(str(e.label)) for e in self.edges or [] if getattr(e, "producer", None) is not None and e.label}
        for key in self._sourced_keys() | produced:
            resident.pop(key, None)
        self._sourced_keys().clear()
        object.__setattr__(self, "_producers_resolved", False)
        return self

    def _binding(self) -> dict:
        """What :meth:`bind_references` last named, or nothing."""
        try:
            return object.__getattribute__(self, "_reference_binding")
        except AttributeError:
            return {}

    def reference_results_root(self, source_dir=None):
        """Where an ``analysis`` or ``experiment`` reference of this network finds its container (:func:`tvbo.specify.sources.dataref.reference_results_root`): the bound results directory, else that of the study under *source_dir*, by default the bound one, else the one this network was loaded from."""
        from tvbo.specify.sources.dataref import reference_results_root

        binding = self._binding()
        return reference_results_root(
            binding.get("results_root"), source_dir or binding.get("source_dir") or getattr(self, "_source_dir", None)
        )

    def _sourced(self, ref, what: str):
        """The array a ``used:`` reference names, on this network's own nodes by name unless it asks for its stored order (:func:`tvbo.specify.sources.dataref.on_node_order`).

        *what* names the declaring layer or argument in an error. A cohort reference with no bound subject is the whole cohort, which is not a network layer, so it raises rather than handing a stack of connectomes to something expecting one.
        """
        from tvbo.specify.sources import dataref

        try:
            cache = object.__getattribute__(self, "_reference_cache")
        except AttributeError:
            cache = {}
            object.__setattr__(self, "_reference_cache", cache)
        held = cache.get(id(ref))
        if held is not None and held[0] is ref:  # an entry holds its reference, so a recycled id never answers for another
            return held[1]
        binding = self._binding()
        whole_cohort = (
            f"network {what} reads cohort {getattr(ref, 'cohort', None)!r} with no subject bound, which is every member's array at once. "
            "A network holds one subject's: run it per subject, or call `bind_references(subject=...)`."
        )
        from tvbo.specify.sources.cohort import find_cohort, follows_run

        if follows_run(ref) and binding.get("subject") is None:
            find_cohort(binding.get("datasets"), ref.cohort)  # an undeclared cohort is the error to report first
            raise ValueError(whole_cohort)  # before the read, which would open every member's file
        source_dir = binding.get("source_dir") or getattr(self, "_source_dir", None)
        da = dataref.resolve_dataref(
            ref,
            results_root=self.reference_results_root(),
            subject=binding.get("subject"),
            session=binding.get("session"),
            datasets=binding.get("datasets"),
            source_dir=source_dir,
            node_order=self.node_order,
        )
        if "subject" in getattr(da, "dims", ()):
            raise ValueError(whole_cohort)
        n = len(self.nodes or [])
        shape = tuple(da.shape)
        if n and any(size != n for size in shape):
            selected = getattr(self, "_selected_from", None)
            kept = f" (the {n} its `node_selection` keeps of {selected[1]})" if selected is not None else ""
            raise ValueError(
                f"network {what}: the referenced array has shape {shape} for a network of {n} nodes{kept}. "
                "An array whose axes carry the names of this network's nodes is laid out on them by name, unless its reference declares `reconcile: none`."
            )
        cache[id(ref)] = (ref, np.asarray(da.values))
        return cache[id(ref)][1]

    @staticmethod
    def _sourced_arguments(func) -> dict:
        """The arguments of the transform *func* declared with ``used:``, as ``{argument name: Argument}``."""
        return {
            str(key): arg
            for key, arg in keyed_items(getattr(func, "arguments", None), "arguments")
            if getattr(arg, "used", None) is not None
        }

    def sources_layer(self, name: str) -> bool:
        """Whether the layer *name* is read through a ``used:`` reference, so it has no values until :meth:`bind_references` names the run."""
        names = self._layer_names(name)
        return any(
            str(getattr(edge, "label", "") or "").lower() in names and getattr(edge, "used", None) is not None
            for edge in self.edges or []
        )

    def reads_references(self, name: str) -> bool:
        """Whether the values of the layer *name* depend on a ``used:`` reference: the layer is read through one (:meth:`sources_layer`), or a transform on it takes an argument through one (:meth:`sourced_transform_arguments`). Either way they cannot be computed until :meth:`bind_references` names the run."""
        return self.sources_layer(name) or bool(self.sourced_transform_arguments(name))

    def delays_read_references(self) -> bool:
        """Whether the tract lengths or the delays of this network read a ``used:`` reference."""
        return self.reads_references("length") or self.reads_references("delay")

    def delays_await_binding(self) -> bool:
        """Whether the tract lengths or the delays of this network read a ``used:`` reference that no run has bound (`bind_references`), so they have no values yet."""
        return self.delays_read_references() and not self._binding()

    def _own_references(self) -> list:
        """The ``used:`` references this network declares: its layers' in edge order, then its transform arguments'."""
        refs = [edge.used for edge in self.edges or [] if getattr(edge, "used", None) is not None]
        return refs + [arg.used for t in self.transforms or [] for arg in self._sourced_arguments(t).values()]

    def declared_references(self) -> list:
        """Every ``used:`` reference of this network: its own (:meth:`_own_references`), each followed by those a ``sel`` of it reads its labels from (:func:`tvbo.specify.sources.dataref.with_label_references`)."""
        from tvbo.specify.sources.dataref import with_label_references

        return with_label_references(self._own_references())

    def declares_references(self) -> bool:
        """Whether a layer or a transform argument of this network is declared with ``used:``, so reading it needs :meth:`bind_references` first."""
        return bool(self._own_references())

    def unread_sourced_layers(self) -> list[str]:
        """The layers declared with ``used:`` that the current binding has not read: a companion saved now holds no values for them, so a copy of this network that points at it must keep their references."""
        read = self._sourced_keys()
        return [
            str(edge.label)
            for edge in self.edges or []
            if getattr(edge, "used", None) is not None
            and getattr(edge, "label", None)
            and _array_key(str(edge.label)) not in read
        ]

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

    def _referenced(self, where: str) -> list[str]:
        """The distinct names the ``used:`` references of this network give for *where* (``cohort``, ``analysis``), in declaration order."""
        return list(dict.fromkeys(str(name) for ref in self.declared_references() if (name := getattr(ref, where, None))))

    def per_subject_cohorts(self) -> list[str]:
        """The cohorts a layer or a transform argument of this network reads the running subject's own member of (:func:`tvbo.specify.sources.cohort.follows_run`): a run needs a subject that belongs to each. A reference pinned to a named member needs none."""
        from tvbo.specify.sources.cohort import follows_run

        return list(dict.fromkeys(str(ref.cohort) for ref in self.declared_references() if follows_run(ref)))

    def referenced_analyses(self) -> list[str]:
        """The analyses whose containers a layer or a transform argument of this network reads, so a run needs them under :meth:`reference_results_root`."""
        return self._referenced("analysis")

    def sourced_transform_arguments(self, target: str) -> dict:
        """The ``used:`` arguments of the transforms on *target*, as ``{argument name: reference}``.

        Solver code generated for this network binds each by name from the arrays its run hands it, so within one target's chain a name means one reference; two transforms giving one name to different references raises.
        """
        refs: dict = {}
        for t in self.transforms_for(target):
            for name, arg in self._sourced_arguments(t).items():
                if name in refs and refs[name] != arg.used:
                    raise ValueError(
                        f"the transforms on {target!r} declare the argument {name!r} twice with different `used:` references; "
                        "give the second its own name."
                    )
                refs[name] = arg.used
        return refs

    def sourced_transform_data(self, target: str) -> dict:
        """The array each ``used:`` argument of the transforms on *target* resolves to under the current binding, keyed by argument name."""
        return {
            name: self._sourced(ref, f"transform {target!r}, argument {name!r}")
            for name, ref in self.sourced_transform_arguments(target).items()
        }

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

    def transforms_for(self, target: str):
        """The declared `transforms:` that retarget *target*, in declaration order.

        The one place the target name is matched, through the names `matrix` resolves the matrix itself by (:meth:`_matrix_names`), so a transform on ``weight`` and one on the edge ``primary_weight`` names both apply to the weights, and `matrix("weight")` and `matrix` of that edge cannot disagree about whether a transform applies. A transform aimed at a name a weight is often given and no layer of this network has (:data:`_FORMER_WEIGHT_NAMES`) is refused naming it, since it would apply to nothing. Both the runtime and the emitters that inline a transform into a generated script select through this.

        Args:
            target: Edge property a transform retargets, e.g. `"weight"` or `"length"`.

        Returns:
            List of `Function` transforms declared against *target*.
        """
        unheld = set(_FORMER_WEIGHT_NAMES) - {str(n).lower() for n in self.matrix_names}
        unheld -= {str(getattr(e, "label", "") or "").lower() for e in self.edges or []}
        aimed = [str(transform_target(t)) for t in self.transforms or []]
        stray = next((name for name in aimed if name.lower() in unheld), None)
        if stray is not None:
            raise ValueError(
                f"A transform of this network is aimed at {stray!r}, which no layer of it is: the weights are the 'weight' edge, or the edge "
                f"`primary_weight` names. Aim it at the weights with `name: weight`, or, for a transform after the first, a name of its own and `output: weight`."
            )
        names = self._matrix_names(target)
        return [t for t in (self.transforms or []) if str(transform_target(t)).lower() in names]

    def transform_expression(self, func):
        """A transform's equation as a sympy expression, with its arguments substituted.

        Shared by the runtime and by codegen so a spec resolves to the same expression on both paths. Scalar values come from `Function.arguments`, falling back to `Equation.parameters` for legacy specs.

        An argument declared without a value substitutes nothing and its symbol survives, so the caller reports it as an undeclared name. Substituting the `None` instead raises `SympifyError: None`, which names neither the transform nor the argument.

        Args:
            func: The `Function` transform.

        Returns:
            A `(expression, mask_bindings)` pair; the expression is `None` when *func* declares no equation (a callable-based transform) or it does not parse. Each mask binding is evaluated once, before the expression that reads it.
        """
        eq = getattr(func, "equation", None)
        if eq is None:
            return None, {}
        from tvbo.specify.equations.expression import parse_eq

        arg_values: dict = {}
        for name, a in (getattr(func, "arguments", {}) or {}).items():
            arg_values[name] = getattr(a, "value", None)
        if getattr(eq, "parameters", None):
            for pname, pval in eq.parameters.items():
                arg_values.setdefault(pname, getattr(pval, "value", pval))

        from tvbo.specify.elaboration.transforms import prepare

        exp = parse_eq(eq)
        if exp is None:
            return None, {}
        subs_map = {s: arg_values[str(s)] for s in exp.free_symbols if arg_values.get(str(s)) is not None}
        exp = exp.subs(mathematical_values(subs_map)) if subs_map else exp

        return prepare(exp, what=f"transform {transform_target(func) or '?'!r}")

    def _transform_operand(self, func, M, dt: float | None = None):
        """A resolver from a transform symbol to the live array it names.

        The transform's own target binds to *M*, the value flowing through the chain, so a second transform in a chain sees the first one's output — and so a length-target transform does not re-enter itself by asking the network for the matrix it is busy producing. An argument declared with ``used:`` binds to the array that reference names (:meth:`_sourced`), which is how a transform reads a cohort aggregate. In a transform on ``delay`` the name ``dt`` binds to *dt*, the integration step (`_integration_step`). Every other edge attribute binds to the network's stored matrix through the same :func:`tvbo.specify.elaboration.connections.edge_label` the emitters use, and a declared per-node parameter binds as an ``(n, 1)`` column, so ``weight / roi_size`` divides each target row by that region's size and broadcasts across the source axis.
        """
        from tvbo.specify.elaboration.connections import edge_label

        target = edge_label(transform_target(func)) or transform_target(func)
        own = set(self._matrix_names(target))
        sourced = self._sourced_arguments(func)

        def resolve(name):
            if str(name) in sourced:
                return self._sourced(sourced[str(name)].used, f"transform {target!r}, argument {name!r}")
            if str(name) == "dt" and _is_delay_name(target):
                return self._integration_step(dt)
            label = edge_label(name) or name
            if str(label).lower() in own:
                return M
            stored = self.matrix(label, format="dense")
            if stored is not None:
                return stored
            vec = self.node_parameter_vectors.get(name)
            if vec is None or vec.shape[0] != M.shape[0]:
                return None
            return jnp.asarray(vec).reshape(-1, 1)

        return resolve

    def _integration_step(self, dt: float | None) -> float:
        """*dt* as a transform on ``delay`` reads it, or a ``ValueError`` saying that the step is missing: a network asked on its own has none, and a stand-in would shift every delay without a trace."""
        if dt is None:
            raise ValueError(
                f"a transform on `delay` of {self} names `dt`, the integration step, and the network was asked for its delays without one. Ask through the experiment that runs the network, or pass the step: calculate_delays(dt=...)."
            )
        return float(dt)

    def refuse_transforms_without_a_layer(self) -> None:
        """Raise where a ``transforms:`` entry targets a layer this network does not have, since it would be accepted and never applied.

        A target has a layer when it is the weights (which a bare node set answers too), when it spells the length or the delay and the network carries tract lengths or delays, when a matrix of that name is in hand or on file, when an entry under ``edges:`` carries that label, or when an explicit edge declares a parameter of that name. Decided from the header and the declaration, without reading a value. A network whose graph is generated in the emitted code is not checked, because its layers do not exist before that code runs, and a target that is a name a weight is often given is left to `transforms_for`, which names the remedy.
        """
        if not self.transforms or getattr(self, "graph_generator", None) is not None:
            return
        from tvbo.specify.elaboration.connections import edge_label

        held = None
        for transform in self.transforms:
            target = edge_label(transform_target(transform)) or transform_target(transform)
            if target is None or str(target).lower() in _FORMER_WEIGHT_NAMES:
                continue
            names = self._layer_names(target)
            if "weight" in names:
                continue
            if held is None:
                held = {str(name).lower() for name in self.matrix_names} | {
                    str(getattr(edge, "label", "") or "").lower() for edge in self.edges or []
                }
            if set(names) & held:
                continue
            if (_is_delay_name(target) and self.delay_source() is not None) or self.carries(target):
                continue
            raise ValueError(
                f"{self} declares a transform on {str(target)!r} and has no layer of that name (it holds {', '.join(sorted(held - {''})) or 'no edge matrix'}), so the transform would never be applied. Name the layer it rewrites (weight, length, delay, or an edge matrix this network holds), or add that layer."
            )

    def _apply_transform(self, M, func, dt: float | None = None):
        """Apply a Function transform to matrix *M*, at *M*'s precision (`_precision_of`).

        Supports equation-based (symbolic) or callable-based (software) transforms via the Function class. *dt* is the integration step a transform on ``delay`` may name (`_transform_operand`); a callable on ``delay`` that takes a ``dt`` argument is handed it.
        """
        # Callable-based transform
        c = getattr(func, "callable", None)
        if c is not None:
            import importlib
            import inspect

            # Make the recipe's source dir importable so a transform callable can live beside the study YAML, mirroring the builder injection in _resolve_from_graph_generator.
            with _source_dir_on_path(getattr(self, "_source_dir", None)):
                mod = importlib.import_module(c.module)
                fn = getattr(mod, c.name)
                kwargs = {str(name): getattr(arg, "value", None) for name, arg in keyed_items(func.arguments, "arguments")}
                for name, arg in self._sourced_arguments(func).items():
                    kwargs[name] = self._sourced(arg.used, f"transform {transform_target(func)!r}, argument {name!r}")
                trial = _realised_trial(self)
                if trial is not None and kwargs.get("seed") is not None:
                    kwargs["seed"] = trial_seed(kwargs["seed"], trial)
                sig = inspect.signature(fn)
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if "network" in sig.parameters or accepts_var_kw:
                    kwargs.setdefault("network", self)
                # Inject L only when asked. For a length-target transform ``M`` IS the lengths, so use it directly — reading ``self.lengths_matrix`` here would re-enter this same transform (infinite recursion).
                if "L" in sig.parameters:
                    _is_length = transform_target(func) in _LENGTH_TARGETS
                    kwargs.setdefault("L", M if _is_length else self.lengths_matrix)
                if "dt" in sig.parameters and "dt" not in kwargs and _is_delay_name(transform_target(func)):
                    kwargs["dt"] = self._integration_step(dt)
                with _precision_of(M):
                    return fn(M, **kwargs)

        # Equation-based transform
        exp, masks = self.transform_expression(func)
        if exp is None:
            return M
        from tvbo.generate.printing.code import render_expression
        from tvbo.specify.elaboration.transforms import edge_symbols, runtime_env

        with _precision_of(M):
            env = runtime_env(self._transform_operand(func, M, dt), edge_symbols(exp, masks), jnp, jsp)
            for symbol, mask in masks.items():
                env[str(symbol)] = eval(render_expression(mask, format="jax"), env)
            code_str = render_expression(exp, format="jax")
            if isinstance(code_str, str):
                M = eval(code_str, env)
        return M

    def add_transform(self, target: str, equation_rhs: str | None = None) -> None:
        """Append a matrix transform for a named edge property.

        Transforms are applied in order when the matrix is accessed via ``matrix()`` or ``weights_matrix``.

        Parameters
        ----------
        target : str
            Edge property name (e.g. ``"weight"``, ``"length"``, ``"fc"``).
        equation_rhs : str, optional
            Right-hand side of the transform equation, written over the network's own edge attributes — ``weight``, ``length``, or ``network.edges.<label>``. The attribute named by *target* is the value under transform. Defaults to min-max normalisation of *target*. A reduction may be scoped by a boolean predicate, written either as a subscript or as a second argument.

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        sc.add_transform("weight", "weight / max(weight)")
        sc.add_transform("weight", "weight / mean(weight[weight > 0])")
        sc.add_transform("weight", "weight / mean(weight, weight > 0)")
        ```
        """
        if equation_rhs is None:
            equation_rhs = f"({target} - min({target})) / (max({target}) - min({target}))"
        if self.transforms is None:
            self.transforms = []
        self.transforms.append(
            _dm().Function(
                name=target,
                equation=_dm().Equation(rhs=equation_rhs),
            )
        )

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

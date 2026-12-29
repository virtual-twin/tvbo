"""The YAML beside a network's arrays: what it states of the network and where each array is."""

import json
from pathlib import Path

import yaml as _yaml

from tvbo.specify.records import to_dict
from tvbo.specify.sources.csv_arrays import (
    MESH_FIELDS,
    csv_link_slots,
    declared_arrays,
    edge_name,
    named_entries,
    template_edges,
)

SCHEMA_VERSION = "tvb-datamodel/0.7.0"


CONNECTIVITY_SLOTS = ("nodes", "edges", "number_of_nodes", "descriptor")
"""The slots a network takes from the file its `data_file` names in place of its own: its connectivity."""


def _nodes_are_placeholders(nodes, number_of_nodes) -> bool:
    """True when ``nodes`` is exactly what ``Network(number_of_nodes=N)`` would synthesise.

    A Network materialises `node_0 … node_{N-1}` whenever nodes are not authored, so such a list carries no information the node count does not already hold — and at mesh scale (32,492 vertices) writing it out makes the sidecar larger than the matrices it describes.
    """
    if not nodes or len(nodes) != (number_of_nodes or 0):
        return False
    for i, node in enumerate(nodes):
        if not isinstance(node, dict):
            return False
        extra = set(node) - {"id", "label", "record", "size"}
        if extra or node.get("id") != i or node.get("label") != f"node_{i}":
            return False
        if node.get("record", True) is not True or node.get("size", 1) != 1:
            return False
    return True


def _v07_postprocess(meta: dict) -> dict:
    """Transform a LinkML-dumped dict into strict v0.7 sidecar format.

    Applies the following transforms:
    1. Injects tvbo_class and schema_version at the top.
    2. Removes redundant inner name: from dict-keyed parameters.
    3. Drops a node list that is purely the default placeholders.
    4. Reorders top-level keys to match §4 of the v0.7 spec.
    """
    # 1. Inject header fields
    meta["tvbo_class"] = "tvbo:Network"
    meta["schema_version"] = SCHEMA_VERSION

    # 2. Parameters: remove redundant inner name (dict key IS the name)
    def _strip_param_name(params):
        if not isinstance(params, dict):
            return
        for body in params.values():
            if isinstance(body, dict):
                body.pop("name", None)

    _strip_param_name(meta.get("parameters"))
    for node in meta.get("nodes", []):
        if isinstance(node, dict):
            _strip_param_name(node.get("parameters"))
    for edge in meta.get("edges", []):
        if isinstance(edge, dict):
            _strip_param_name(edge.get("parameters"))

    # 3. Placeholder nodes: `number_of_nodes` alone reconstitutes them on load
    if _nodes_are_placeholders(meta.get("nodes"), meta.get("number_of_nodes")):
        meta.pop("nodes")

    # 4. Reorder keys: v0.7 §4 ordering
    key_order = [
        "tvbo_class",
        "schema_version",
        "label",
        "description",
        "number_of_nodes",
        "descriptor",
        "distance_unit",
        "time_unit",
        "data_file",
        "parent_network",
        "node_mapping",
        "provenance",
        "bids",
        "dynamics",
        "coupling",
        "parameters",
        "parcellation",
        "tractogram",
        "nodes",
        "edges",
    ]
    ordered = {}
    for k in key_order:
        if k in meta:
            ordered[k] = meta[k]
    # Append any remaining keys not in the order list
    for k, v in meta.items():
        if k not in ordered:
            ordered[k] = v
    return ordered


def write_v07_sidecar(network, sidecar_path: Path, sidecar_format: str, data_file: str = None, links: dict = None):
    """Write a strict v0.7-compliant YAML or JSON sidecar.

    Dumps the network as its record, post-processes to v0.7 form, and writes with controlled key ordering.

    The sidecar names *data_file*, the companion this save wrote, or none where it wrote none, and the network is left naming the files it was read from, so a record of it written after the save, such as an experiment's export, reads back as one written before. A ``data_file``-backed connectome is materialised — its arrays live in the companion file — so the directives that only rebuild them from a source, ``bids_dir`` and ``graph_generator``, are dropped and a reload uses the companion. ``parcellation`` and ``tractogram`` are kept: they state which atlas this network's node labels belong to, which is what a ``by_label`` crosswalk resolves against, and which tractography the connectome was reconstructed from. Keeping them is safe because ``load_network`` defers connectivity until the companion store is attached and ``data_file`` precedes both in ``Network.resolve``, so a reload never rebuilds from the atlas.

    *links* names the CSVs of a CSV save on the records of what they hold, and every save takes the CSV links a network read from CSVs carries off its records first (:func:`_place_links`).
    """
    meta = to_dict(network)
    meta.pop("data_file", None)
    if data_file:
        meta["data_file"] = data_file
        for _directive in ("bids_dir", "graph_generator"):
            meta.pop(_directive, None)
    _place_links(meta, links, len(network.nodes or []))
    meta = _v07_postprocess(meta)

    if sidecar_format == "json":
        import json

        with open(sidecar_path, "w") as f:
            json.dump(meta, f, indent=2)
    else:
        with open(sidecar_path, "w") as f:
            _yaml.dump(meta, f, default_flow_style=False, sort_keys=False, allow_unicode=True)


def carry_through(network) -> dict:
    """The mesh, per-node and declared datasets a re-save copies across, read while the source companion is still readable.

    ``save_network`` opens the destination with truncation, and a network saved back onto its own companion would then find every lazy dataset gone — silently, because a missing mesh is indistinguishable from a network that never had one. Carried are the mesh, the node mapping, every ``nodes/<name>`` dataset the companion holds or the network holds in memory, and every array the network declares as its own (:func:`~tvbo.specify.sources.csv_arrays.declared_arrays`), wherever its path.
    """
    if not hasattr(network, "array"):
        return {}
    nm_path = getattr(network, "node_mapping", None) or "/nodes/parent_index"
    paths = [*MESH_FIELDS, nm_path.lstrip("/")]
    src = getattr(network, "_store", None)
    if src is not None and hasattr(src, "dataset_keys"):
        try:
            paths.extend(src.dataset_keys("nodes"))
        except (AttributeError, OSError, KeyError):
            pass
    paths.extend(key for key in network.resident_arrays() if key.startswith("nodes/"))
    paths.extend(declared_arrays(network))
    out = {}
    for path in dict.fromkeys(paths):
        value = network.array(path)
        if value is not None:
            out[path] = value
    return out


def _place_links(meta: dict, links: dict | None, n_nodes: int) -> None:
    """Name each CSV of a CSV save on the sidecar record of the array it holds, once every CSV link is off the records, which is all an HDF5 or Zarr save does: its companion holds each array under its path.

    *links* maps each array's path to its CSV's ``file``, ``dtype``, ``shape`` and sparse ``format`` (:func:`_write_csv_arrays`). A layer's CSV becomes its template edge's ``data_file``, with the layer's dtype unless float64 and its format unless dense; an edge parameter's the parameter's ``source``, with its dtype unless float64; a mesh array's the ``mesh`` field :data:`~tvbo.specify.sources.csv_arrays.MESH_FIELDS` names; and any other array's the ``source`` of the parameter that declares it (:func:`~tvbo.specify.sources.csv_arrays.declared_arrays`), with its ``shape`` and its dtype unless float64. An array no record declares is declared with the least the save knows: a template edge for a layer, and otherwise a parameter named by the last part of its path, whose ``measure`` is that path, on ``node_template`` when the array has a row for each of the *n_nodes* nodes and on the network when it has not. A name another parameter already has is refused, naming both.
    """
    for _, record, slot, _ in csv_link_slots(meta):
        record.pop(slot)
    edges = {edge_name(e): e for e in template_edges(meta.get("edges"))}
    for edge in edges.values():
        edge.pop("data_file", None)
    if meta.get("mesh") == {}:
        meta.pop("mesh")
    declared = declared_arrays(meta)
    for path, link in (links or {}).items():
        dtype = {} if link["dtype"] == "float64" else {"dtype": link["dtype"]}
        group, _, rest = path.partition("/")
        if group == "edges":
            layer, _, param = rest.partition("/edge_parameters/")
            if layer not in edges:
                edges[layer] = {"label": layer}
                meta.setdefault("edges", []).append(edges[layer])
            if param:
                edges[layer].setdefault("parameters", {}).setdefault(param, {}).update(source=link["file"], **dtype)
            else:
                edges[layer].update(
                    data_file=link["file"], **dtype, **({} if link["format"] == "dense" else {"format": link["format"]})
                )
        elif path in MESH_FIELDS:
            meta.setdefault("mesh", {})[MESH_FIELDS[path][0]] = link["file"]
        else:
            record = declared[path][1] if path in declared else _declare_array(meta, path, link["shape"][0] == n_nodes)
            record.pop("dtype", None)
            record.update(source=link["file"], shape=str(link["shape"]), **dtype)


def _declare_array(meta: dict, path: str, per_node: bool) -> dict:
    """The parameter :func:`_place_links` declares an array at *path* no record declares with: named by the last part of the path, on ``node_template`` when it runs over the nodes (*per_node*) and on the network otherwise."""
    name = path.rpartition("/")[2]
    template = meta.get("node_template") or {}
    taken = {
        key: where
        for where, params in (("network", meta.get("parameters")), ("node_template", template.get("parameters")))
        for key, _ in named_entries(params)
    }
    if name in taken:
        raise ValueError(
            f"A CSV save declares the array {path}, which no record declares, as the parameter {name!r}, and the {taken[name]} has a parameter {name!r} already. Declare {path} under another name, with `measure: {path}`, or save with binary_format='h5' or 'zarr'."
        )
    owner = meta.setdefault("node_template", template) if per_node else meta
    record = owner.setdefault("parameters", {}).setdefault(name, {})
    record["measure"] = path
    return record


EMBEDDED_METADATA_ATTR = "tvbo_metadata"
"""Root attribute holding a self-describing companion's own sidecar, as JSON.

A companion carrying this attribute needs no sidecar file: ``load_network`` reads the
metadata out of the binary and uses the same file as its own array store. Written by
:func:`write_embedded_metadata` and read back by :func:`read_embedded_metadata`. Namespaced
like the module's other root attrs (``tvbo_class``, ``schema_version``) so a foreign tool's
generic ``metadata`` key cannot be mistaken for one of ours.
"""


def read_embedded_metadata(path) -> dict | None:
    """The sidecar dict embedded in a self-describing companion, or ``None``.

    ``None`` covers every "this is not a self-describing binary" case — a YAML/JSON sidecar path, a companion written without the attribute, an unreadable or non-JSON payload — so callers can treat it as a plain feature probe.
    """
    store = companion_store(path)
    if store is None:
        return None
    try:
        raw = store.attrs().get(EMBEDDED_METADATA_ATTR)
    except (ImportError, OSError, KeyError):
        # Missing backend, or a corrupt/foreign file: "not self-describing", not an error.
        return None
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, dict):
        # zarr decodes JSON attrs natively, so an externally-authored store may hand back the object rather than the string this module writes.
        return raw
    try:
        meta = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def write_embedded_metadata(companion_path, meta: dict) -> None:
    """Embed a sidecar dict into a companion so the file needs no sidecar.

    The dict is stored as JSON under the ``metadata`` root attribute; ``data_file`` is dropped because a self-describing file *is* its own array store.
    :func:`load_network` reads it back, so one path is the whole Network.
    """
    companion_path = Path(companion_path)
    payload = {k: v for k, v in meta.items() if k != "data_file"}
    blob = json.dumps(payload, sort_keys=False)
    store = companion_store(companion_path, mode="a")
    if store is None:
        raise ValueError(f"cannot embed metadata in {companion_path.suffix!r} companion")
    with store.open() as f:
        f.attrs[EMBEDDED_METADATA_ATTR] = blob


def companion_store(path, mode: str = "r"):
    """The store on ``path``, or ``None`` for a path in no array format, which a sidecar path is; a write mode on a format tvbo does not write is refused by name."""
    from tvbo.specify.sources.array_formats import ARRAY_FORMATS, array_format_for

    try:
        fmt = array_format_for(path)
    except ValueError:
        return None
    if mode != "r" and not fmt.writes:
        written = [f.key for f in ARRAY_FORMATS.values() if f.writes] + ["csv", "pconn"]  # companions written per array
        raise ValueError(f"tvbo writes {', '.join(written[:-1])} and {written[-1]} companions, not {fmt.key!r} ({path}).")
    return fmt.store(path, mode=mode)

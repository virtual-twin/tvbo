"""High-level Network I/O. Dispatches by companion file extension.

Supported companion formats:
  .h5 / .hdf5  — HDF5 (default, best compression)
  .zarr/        — Zarr (cloud-native, S3-compatible)
  .csv          — CSV (one file per array, each named on the sidecar record of what it holds)

Sidecars are parsed and built by tvbo's own loader (:func:`tvbo.specify.sources.yaml_loader.load_as_dict` + :func:`~tvbo.specify.sources.yaml_loader.construct`), the one SimulationExperiment and SimulationStudy load through, so a sidecar may use ``!include``, ``<<:`` merge keys and anchors, and construction goes through the generated classes. Never use raw yaml.safe_load → cls(**dict).

See §12.2 of the tvbo HDF5 format proposal v0.7.
"""

from contextlib import nullcontext
from pathlib import Path

import numpy as np

from tvbo.specify.records import to_dict
from tvbo.specify.sources import yaml_loader as tvbo_yaml_loader
from tvbo.specify.sources.companion_store import LazyArrayStore
from tvbo.specify.sources.csv_arrays import array_key, edge_name, file_slots, template_edges
from tvbo.specify.sources.network_arrays import load_mesh, write_companion, write_csv_arrays
from tvbo.specify.sources.network_sidecar import (
    carry_through,
    companion_store,
    read_embedded_metadata,
    write_v07_sidecar,
)
from tvbo.specify.sources.staged_saving import saving_into

# ── BIDS filename patterns (canonical definition, used by converters) ─

RELMAT_PATTERNS = [
    # Normative (template-level) connectome — tpl- replaces sub-
    "tpl-{template}[_cohort-{cohort}][_rec-{reconstruction}][_hemi-{hemi}]"
    "_atlas-{atlas}[_seg-{segmentation}][_scale-{scale}][_den-{density}]"
    "[_desc-{description}]_relmat{extension|.h5}",
    # Subject-specific connectome — sub- with space-
    "sub-{subject}[_ses-{session}][_rec-{reconstruction}][_hemi-{hemi}]_space-{space}"
    "_atlas-{atlas}[_seg-{segmentation}][_scale-{scale}][_den-{density}]"
    "[_desc-{description}]_relmat{extension|.h5}",
]

SENSOR_PATTERNS = [
    # Template-level sensor network with atlas (forward-model projection)
    "tpl-{template}_acq-{acquisition}[_atlas-{atlas}][_desc-{description}]_sensors{extension|.h5}",
    # Template-level sensor network without atlas
    "tpl-{template}_acq-{acquisition}[_desc-{description}]_sensors{extension|.h5}",
    # Sensor network without standard template
    "acq-{acquisition}[_desc-{description}]_sensors{extension|.h5}",
]

# ── Helpers ───────────────────────────────────────────────────────────


def _unholdable(binary_format: str, dtype) -> bool:
    """Whether *binary_format* cannot hold an array of *dtype*: an ``object`` array in any format, a datetime64 or timedelta64 in HDF5 and in CSV, whose arrays pass through HDF5 (:func:`write_csv_arrays`), a long double in Zarr, and a structured or void array in CSV. Text (``<U``) every format holds (:func:`_as_stored`)."""
    dtype = np.dtype(dtype)
    return (
        dtype.kind == "O"
        or (dtype.kind in "Mm" and binary_format in ("h5", "hdf5", "csv"))
        or (dtype.char in "gG" and binary_format == "zarr")
        or (dtype.kind == "V" and binary_format == "csv")
    )


def _refuse_unholdable(network, sidecar_path: Path, binary_format: str, arrays: dict, edge_params: dict, carried: dict):
    """Refuse a save of arrays *binary_format* cannot hold (:func:`_unholdable`) before anything is written, naming the network and each array with its dtype and the formats that hold it."""
    every = {
        **{array_key(name): value for name, value in arrays.items()},
        **{
            f"edges/{layer}/edge_parameters/{name}": value
            for layer, params in edge_params.items()
            for name, value in params.items()
        },
        **carried,
    }
    refused = {path: value.dtype for path, value in every.items() if _unholdable(binary_format, value.dtype)}
    if not refused:
        return

    def described(path, dtype) -> str:
        others = [repr(other) for other in ("h5", "zarr", "csv") if not _unholdable(other, dtype)]
        held = f"which binary_format={' or '.join(others)} holds" if others else "which no format holds"
        return f"{path} ({dtype.type.__name__ if dtype.char in 'gG' else dtype}), {held}"

    label = getattr(network, "label", None)
    named = f"{label!r} ({sidecar_path.name})" if label else sidecar_path.name
    advice = (
        " An object array holds Python objects, which no format stores: give text as a text array (np.asarray(values, dtype=str)), which every format holds, and numbers at a numeric dtype."
        if any(dtype.kind == "O" for dtype in refused.values())
        else ""
    )
    raise ValueError(
        f"The network {named} holds arrays binary_format={binary_format!r} cannot store, so nothing was written: {'; '.join(described(path, dtype) for path, dtype in refused.items())}.{advice}"
    )


def _as_stored(value, binary_format: str):
    """*value* as *binary_format* stores it: a text array (``<U``) as h5py's UTF-8 string type in HDF5 and in CSV, whose arrays pass through HDF5, which :func:`~tvbo.specify.sources.matrix_io.read_dataset_values` reads back as text; a mapping of arrays, as the edge parameters of each layer are held, with each array so; any other array as it is."""
    if isinstance(value, dict):
        return {key: _as_stored(item, binary_format) for key, item in value.items()}
    if binary_format == "zarr" or value.dtype.kind != "U":
        return value
    import h5py

    return value.astype(h5py.string_dtype())


# ── Load ──────────────────────────────────────────────────────────────


def _name_files_from(sidecar: Path, meta: dict) -> None:
    """Replace each BIDS URI among the files the sidecar *meta* names, its ``data_file`` and the file of each array that has its own (:func:`~tvbo.specify.sources.csv_arrays.file_slots`), by the name a record beside *sidecar* gives that file (``tvbo.specify.sources.files.reference_from``), which is how every reader of a sidecar takes a companion to be named."""
    for record, slot in file_slots(meta):
        name = record.get(slot)
        if isinstance(name, str) and name.startswith("bids:"):
            from tvbo.specify.sources.bids import bids_uri_path  # deferred: the BIDS adapter is slow to import
            from tvbo.specify.sources.files import reference_from

            record[slot] = reference_from(sidecar.resolve().parent, bids_uri_path(name, sidecar))


def load_declared_network(path):
    """The network the file at *path* declares, read the way whatever uses that file reads it.

    A sidecar names its companion relative to itself, so it is loaded where it stands (:func:`load_network`). A fragment in a study's spec directory is written to be included by the study's recipe, so its relative paths mean the study root: it is constructed as the recipe constructs it, with its ``data_file``, generator or parcellation resolved against that root.
    """
    from tvbo.specify.datamodel import Network
    from tvbo.specify.sources import study_layout
    from tvbo.specify.sources.origin import loading_from

    path = Path(path).resolve()
    try:
        root = study_layout.study_root(path)
    except (StopIteration, LookupError, OSError):
        return load_network(path)
    if study_layout.study_path("spec", root).resolve() not in path.parents:
        return load_network(path)
    with loading_from(root / path.name):
        net = tvbo_yaml_loader.construct(tvbo_yaml_loader.load_as_dict(path), Network)
        net.settle()
    return net


def load_network(path):
    """Load a tvbo Network from a sidecar, or from a self-describing companion.

    Parsed and built by the loader ``SimulationExperiment.from_file`` and ``SimulationStudy.from_file`` use: :func:`tvbo.specify.sources.yaml_loader.load_as_dict` expands ``!include``, ``<<:`` merge keys and anchors and normalises the document once, and :func:`~tvbo.specify.sources.yaml_loader.construct` builds the Network from that mapping without dumping and reparsing it. The load runs inside ``loading_from(path)``, so relative paths anywhere in the sidecar resolve against its own directory, as a recipe's do.

    Two layouts are accepted:

    - **sidecar + companion** — a ``.yaml``/``.json`` metadata file whose ``data_file`` names the binary, by its path from the sidecar or, in a BIDS dataset, by BIDS URI (:func:`_name_files_from`);
    - **single self-describing file** — a ``.h5``/``.zarr`` carrying its own sidecar in the ``metadata`` root attribute (see :data:`EMBEDDED_METADATA_ATTR`). The file is its own array store, so one path is the whole Network.

    A sidecar whose ``data_file`` names another network's sidecar (:data:`~tvbo.specify.sources.files.NETWORK_SIDECARS`), as the dump of a curated network does, is no companion: that network is read as a ``data_file`` network reads it (``Network._resolve_from_data_file``), so the two readers of the slot agree. A sidecar that names itself is refused. A sidecar whose ``iri`` names a curated network is read from that network, as a recipe's ``iri`` is, and one beside a ``data_file`` is refused naming both.

    Arrays are NOT loaded into memory. A LazyArrayStore is attached that loads arrays on first access (e.g., net.matrix("weight")).

    Parameters
    ----------
    path : str or Path
        Path to a YAML/JSON sidecar, or to a self-describing ``.h5``/``.zarr``.

    Returns:
    -------
    Network
        Fully constructed tvbo.Network with lazy array references.
    """
    from tvbo.specify.datamodel import Network
    from tvbo.specify.sources.files import NETWORK_SIDECARS
    from tvbo.specify.sources.origin import loading_from

    path = Path(path)

    embedded = read_embedded_metadata(path)
    if embedded is not None:
        meta_dict = tvbo_yaml_loader.load_as_dict(embedded)
        meta_dict.pop("data_file", None)
        data_file = path.name
    else:
        # `data_file` IS a schema slot, but `Network._resolve_from_data_file` treats it as an indirect reference to ANOTHER network's sidecar, so leaving it on the constructor kwargs would recurse.
        meta_dict = tvbo_yaml_loader.load_as_dict(path)
        _name_files_from(path, meta_dict)
        data_file = meta_dict.pop("data_file", None)
    # Extract non-schema fields that are YAML-only metadata
    bids_meta = meta_dict.pop("bids", None)
    descriptor = meta_dict.pop("descriptor", None)
    meta_dict = tvbo_yaml_loader.strip_envelope(meta_dict)
    if data_file and meta_dict.get("iri"):
        meta_dict["data_file"] = data_file  # beside an `iri` the constructor refuses it, naming both

    with loading_from(path):
        # Built unsettled, as a loader builds: `data_file` is stripped above (it is an INDIRECT reference — `_resolve_from_data_file` reads the companion's own sidecar, which would recurse into this very load), and a sidecar that also declares `parcellation:` would otherwise fall through to the normative-database branch and cache an atlas connectome that shadows this file's real matrices. `settle` runs below, once `_store` is in place.
        net = tvbo_yaml_loader.construct(meta_dict, Network)

        # Attach non-schema metadata as attributes (used by bids_filename)
        if bids_meta:
            net.bids = bids_meta
        if descriptor:
            net.descriptor = descriptor

        names_sidecar = bool(data_file) and Path(str(data_file)).suffix.lower() in NETWORK_SIDECARS
        if names_sidecar and (path.parent / data_file).resolve() == path.resolve():
            raise ValueError(
                f"{path.name} names itself as its `data_file`; a sidecar names the companion that holds its arrays."
            )
        if data_file and not names_sidecar:
            data_path = path.parent / data_file
            net._store = LazyArrayStore(data_path, meta_dict)
            net.data_file = data_file
            net.note_file_folder(path.parent)

            load_mesh(net)
        else:
            net._store = None
            net.data_file = data_file or net.data_file  # an `iri` the constructor resolved names the curated sidecar

        # With a store attached the network is materialised, so this expands node/edge templates and subnetworks without re-entering the connectivity branches; without one, a `data_file` or `iri` naming another sidecar and a bare `parcellation:` resolve here.
        net.settle(source_dir=path.parent)

    return net


# ── Save ──────────────────────────────────────────────────────────────


def save_network(network, yaml_path, binary_format: str = "h5", sidecar_format: str = "yaml"):
    """Save a tvbo Network as sidecar + binary companion.

    The sidecar is the network's own record (`to_dict`), so it is schema-valid without any manual field unpacking.

    The generic keys `weight` and `length` that `from_matrix` and a parcellation produce are two of arbitrarily many edge attributes a sidecar may bundle (`weight_NMF_*`, `fc`, `local_connectivity`), so each is saved under the edge the network declares for it. The resident `weight` is saved under the edge `primary_weight` names, unless the network holds that edge already, and stays `weight` without one. The resident `length` is saved under the edge `primary_length` names by the same rule, and without one under the sidecar's tract-length edge (`tractLength`), unless a template edge is named `length`, so a directly-named `length` edge is never renamed away; with neither it stays `length`, which the loader resolves directly.

    With ``binary_format="csv"`` every array an HDF5 companion would hold is written to a CSV of its own (:func:`write_csv_arrays`), which the sidecar names on the record of what it holds (:func:`_place_links`); the network's ``data_file`` names the first of them. ``binary_format="pconn"`` does the same and writes each dense node-by-node layer as a CIFTI-2 parcellated connectivity file (``.pconn.nii``) instead, the format the HCP pipelines exchange a parcellated connectome in.

    Every array is read, and an array declared per node whose length is not the node count refused (``Network.check_node_parameters``), as are a hierarchy of vocabularies that does not give each entry a parent (``Network._check_parents``) and an array the format cannot hold (:func:`_refuse_unholdable`), before anything is written. A text array is stored as text in every format (:func:`_as_stored`). The files are written beside the sidecar and moved onto their names once all are written (:func:`saving_into`), so a save that fails leaves the files it would have replaced as they were.

    Parameters
    ----------
    network : Network
        Network instance to save.
    yaml_path : str or Path
        Output path for sidecar (extension overridden by sidecar_format).
    binary_format : str
        "h5" (default) or "zarr", the companion suffixes whose format tvbo writes (`ArrayFormat.writes`), "csv", a CSV for each array, or "pconn", a CIFTI-2 parcellated connectivity file for each dense node-by-node layer and a CSV for every other array.
    sidecar_format : str
        "yaml" (default) or "json".
    """
    yaml_path = Path(yaml_path)
    sidecar_ext = ".json" if sidecar_format == "json" else ".yaml"
    sidecar_path = yaml_path.with_suffix(sidecar_ext)

    from tvbo.specify.sources.companion_store import read_held, unheld_weight

    # Every edge matrix, resident or still in the source companion (the resident one wins), keyed by edge name for the writer. Read under one open handle, and read BEFORE the companion is opened for writing: a save onto the network's own companion truncates it, and everything still lazy would be gone. A layer declared with `used:` is never read from the companion, under any spelling of its name: once frozen the companion holds no matrix for it, and its value is the one its binding read, if any. A layer the companion holds is read, and an error reading it is raised (`read_held`); a declared layer it does not hold is carried as in memory, declared and with no matrix, except a weight with nothing in memory either, which is refused below as `matrix()` refuses it.
    store = getattr(network, "_store", None)
    arrays, unheld = {}, []
    with store if hasattr(store, "__enter__") else nullcontext():
        for name in store.arrays if store else ():
            if network.sources_layer(name):
                continue
            if name in store:
                arrays[name] = read_held(store, name)
            else:
                unheld.append(name)
        edge_params = network.edge_parameter_arrays() if hasattr(network, "edge_parameter_arrays") else {}
        carried = carry_through(network)
    arrays.update(network.edge_arrays() if hasattr(network, "edge_arrays") else {})

    meta = to_dict(network)

    # Save the generic `weight`/`length` keys under the edges the network declares for them — see this function's docstring.
    primary = str(network.primary_weight or "weight")
    if arrays:
        from tvbo.specify.elaboration.connections import LENGTH_MEASURES

        names = [edge_name(te) for te in template_edges(meta.get("edges", []))]
        nameset = set(names)
        for layer, declared in (("weight", primary), ("length", network.primary_length)):
            if declared and layer in arrays and str(declared) not in arrays:
                arrays[str(declared)] = arrays.pop(layer)
        if "length" in arrays and "length" not in nameset and not network.primary_length:
            l_name = next((nm for nm in names if nm.lower() in LENGTH_MEASURES), None)
            if l_name:
                arrays[l_name] = arrays.pop("length")

    if unheld:
        missing = next((name for name in unheld if name.lower() in {"weight", primary.lower()} and name not in arrays), None)
        if missing is not None:
            raise unheld_weight(missing, store)

    unread = network.unread_sourced_layers() if hasattr(network, "unread_sourced_layers") else []
    for name in unread:
        arrays.pop(name, None)  # a stored matrix under a layer read per run would stand in for it on reload

    if hasattr(network, "check_node_parameters"):
        network.check_node_parameters()
    per_array = binary_format in ("csv", "pconn")
    stored_as = "csv" if per_array else binary_format
    _refuse_unholdable(network, sidecar_path, stored_as, arrays, edge_params, carried)
    arrays, edge_params, carried = (_as_stored(group, stored_as) for group in (arrays, edge_params, carried))

    with saving_into(sidecar_path.parent, sidecar_path.name) as staging:
        if not arrays and not carried and not unread:
            write_v07_sidecar(network, staging / sidecar_path.name, sidecar_format)
            return

        companion = staging / f"{sidecar_path.stem}.{binary_format}"
        meta["data_file"] = companion.name
        meta["_sidecar_name"] = sidecar_path.name
        data_file, links = companion.name, None

        if per_array:
            links = write_csv_arrays(
                network, sidecar_path, staging, meta, arrays, edge_params, carried, pconn=binary_format == "pconn"
            )
            data_file = next(link["file"] for link in links.values())
        else:
            with companion_store(companion, mode="w").open() as f:
                write_companion(f, network, meta, arrays, edge_params, carried)

        meta.pop("_sidecar_name", None)
        # Write v0.7-compliant sidecar
        write_v07_sidecar(network, staging / sidecar_path.name, sidecar_format, data_file=data_file, links=links)

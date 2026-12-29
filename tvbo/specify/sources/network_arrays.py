"""The arrays of a network in the file beside it: edges, nodes and meshes, as HDF5 or CSV."""

import json
from pathlib import Path

import numpy as np

from tvbo.specify.sources.csv_arrays import MESH_FIELDS, array_key, edge_name, template_edges
from tvbo.specify.sources.matrix_io import auto_format, create_ds, write_matrix


def _write_dimension_labels(dataset, meta: dict, column_labels: list[str]):
    """Attach HDF5 dimension scales to a dense matrix dataset, and nothing to a Zarr array, which has no dimension scales: dim 0 (rows) is labelled from the parent Network's node labels and dim 1 (columns) from the edge's ``dimension_labels``, the scale datasets created inside the same group as *dataset*."""
    import h5py

    if not isinstance(dataset, h5py.Dataset):
        return
    grp = dataset.parent

    # Row labels from network nodes
    nodes = meta.get("nodes", [])
    if nodes:
        row_labels = [str(n.get("label", f"node_{n.get('id', i)}")) for i, n in enumerate(nodes)]
        row_ds = grp.create_dataset(
            "_dim_row_labels",
            data=np.array(row_labels, dtype=h5py.string_dtype()),
        )
        row_ds.make_scale("row_labels")
        dataset.dims[0].attach_scale(row_ds)
        dataset.dims[0].label = "rows"

    # Column labels from dimension_labels
    if column_labels:
        col_ds = grp.create_dataset(
            "_dim_col_labels",
            data=np.array(column_labels, dtype=h5py.string_dtype()),
        )
        col_ds.make_scale("column_labels")
        dataset.dims[1].attach_scale(col_ds)
        dataset.dims[1].label = "columns"


def _write_edges(store, meta: dict, arrays: dict, edge_params: dict):
    """Write all template-edge matrices + edge parameters to a store."""
    edge_meta = {}
    for e in template_edges(meta.get("edges", [])):
        edge_meta[edge_name(e)] = e

    store.attrs["tvbo_class"] = "tvbo:Network"
    store.attrs["sidecar_file"] = str(meta.get("_sidecar_name", ""))
    store.attrs["schema_version"] = str(meta.get("schema_version", "tvb-datamodel/0.7.0"))

    for name, matrix in arrays.items():
        m = edge_meta.get(name, {})
        fmt = m.get("format", auto_format(matrix))
        dtype = m.get("dtype")
        grp = store.create_group(array_key(name))
        grp.attrs["tvbo_class"] = "tvbo:Matrix"
        for attr in ("directed", "unit"):
            if attr in m:
                grp.attrs[attr] = m[attr]
        write_matrix(grp, matrix, fmt=str(fmt), dtype=dtype)

        # HDF5 dimension scales for a dense layer's labelled axes (§12.2); a sparse layer's data holds its stored entries, not its axes
        dim_labels = m.get("dimension_labels")
        if dim_labels and str(fmt) == "dense":
            _write_dimension_labels(grp["data"], meta, dim_labels)

        for pname, pmatrix in edge_params.get(name, {}).items():
            pg = grp.require_group("edge_parameters").create_group(pname)
            pg.attrs["tvbo_class"] = "tvbo:Parameter"
            p_meta = (m.get("parameters") or {}).get(pname) if isinstance(m.get("parameters"), dict) else None
            p_meta = p_meta if isinstance(p_meta, dict) else {}
            write_matrix(pg, pmatrix, fmt=p_meta.get("format", fmt), dtype=p_meta.get("dtype", dtype))


def _write_nodes(store, network, carried: dict):
    """Write node-level data to a store.

    Persists:
    - ``nodes/parent_index``: hierarchical node mapping (if present)
    - ``nodes/coordinates``: (N,3) float32 array from Node.position (if present)
    - every other array :func:`_carry_through` carries but the mesh, copied through at its path

    The copy-through is what makes a re-save lossless. A companion may carry per-node arrays this writer knows nothing about — a study's own fitted intervals, a per-region scaling — and an observation may reference one as ``network.nodes.<name>``. Dropping them here turns a packed kit into a spec whose references cannot resolve on the target host.

    Called after ``_write_edges`` during ``save_network``.
    """
    written: set[str] = set()

    nm_path = getattr(network, "node_mapping", None) or "/nodes/parent_index"
    data = carried.get(nm_path.lstrip("/"))
    if data is not None:
        key = nm_path.lstrip("/")
        written.add(key)
        parts = key.rsplit("/", 1)
        if len(parts) == 2:
            grp_path, ds_name = parts
            grp = store.require_group(grp_path)
            create_ds(grp, ds_name, data=np.asarray(data, dtype="int32"))
        else:
            create_ds(store, key, data=np.asarray(data, dtype="int32"))

    # Node coordinates: prefer explicit Node.position (only when EVERY node has one — a partial list would misalign with node order). Otherwise fall back to network.get_centers(), which resolves centres from the atlas or by region-label mapping (e.g. DesikanKilliany), so BIDS connectomes without inline positions still ship coordinates in the companion file.
    nodes = getattr(network, "nodes", None) or []
    coords = []
    if nodes and all(getattr(node, "position", None) is not None for node in nodes):
        coords = [[float(n.position.x), float(n.position.y), float(n.position.z)] for n in nodes]
    elif nodes:
        try:
            centres = network.get_centers()
        except Exception:  # noqa: BLE001
            centres = None
        if centres and len(centres) == len(nodes) and all(i in centres for i in range(len(nodes))):
            coords = [list(centres[i]) for i in range(len(nodes))]
    if coords:
        import numpy as _np

        grp = store.require_group("nodes")
        create_ds(
            grp,
            "coordinates",
            data=_np.array(coords, dtype="float32"),
        )
        written.add("nodes/coordinates")

    # `written` holds what was ACTUALLY emitted, so a dataset with no in-memory value is carried across from the source rather than silently dropped.
    for key in (k for k in carried if k not in written and k not in MESH_FIELDS):
        group, _, name = key.rpartition("/")
        create_ds(store.require_group(group) if group else store, name, data=carried[key])


def write_companion(store, network, meta: dict, arrays: dict, edge_params: dict, carried: dict):
    """Write the layers (:func:`_write_edges`), the node arrays (:func:`_write_nodes`) and the mesh (:func:`_write_mesh`) to *store*, an HDF5 file or a Zarr group."""
    _write_edges(store, meta, arrays, edge_params)
    _write_nodes(store, network, carried)
    _write_mesh(store, meta.get("mesh"), carried)


def _write_mesh(store, record: dict | None, carried: dict):
    """Write mesh data (vertices, elements, normals) to ``/mesh/`` group, with the element type and counts of the sidecar's ``mesh`` *record*, as dumped, as the group's attributes.

    Each array comes from :func:`_carry_through` — resident if an adapter such as ``from_tvb_surface`` set it, read off the source companion before this store was opened otherwise — so a re-save of a surface network it never touched is lossless, including a re-save onto that same companion.
    """
    import numpy as _np

    vertices = carried.get("mesh/vertices")
    if vertices is None:
        return

    mesh_grp = store.require_group("mesh")

    if record:
        mesh_grp.attrs["tvbo_class"] = "tvbo:Mesh"
        for key in ("element_type", "number_of_vertices", "number_of_elements"):
            if record.get(key) is not None:
                mesh_grp.attrs[key] = json.loads(json.dumps(record[key]))  # h5py refuses a str subclass

    v = _np.asarray(vertices, dtype="float32")
    create_ds(mesh_grp, "vertices", data=v, chunks=(min(v.shape[0], 4096), 3), compression="gzip")

    elements = carried.get("mesh/elements")
    if elements is not None:
        e = _np.asarray(elements, dtype="int32")
        create_ds(mesh_grp, "elements", data=e, chunks=(min(e.shape[0], 4096), e.shape[1]), compression="gzip")

    normals = carried.get("mesh/normals")
    if normals is not None:
        n = _np.asarray(normals, dtype="float32")
        create_ds(mesh_grp, "normals", data=n, chunks=(min(n.shape[0], 4096), 3), compression="gzip")


def _csv_entities(path: str) -> list[str]:
    """The entities naming the CSV of the array at *path*: ``meas-<layer>`` (BEP017) for an edge layer, with ``param-<name>`` for one of its edge parameters, and ``<group>-<name>`` for any other array, each value cut to letters and digits as every BIDS entity value is."""
    from tvbo.specify.sources.bids import entity_value

    group, _, rest = path.partition("/")
    if group == "edges":
        layer, _, param = rest.partition("/edge_parameters/")
        return [f"meas-{entity_value(layer)}", *([f"param-{entity_value(param)}"] if param else [])]
    return [f"{entity_value(group)}-{entity_value(rest)}"]


def write_csv_arrays(
    network, sidecar_path: Path, into: Path, meta: dict, arrays: dict, edge_params: dict, carried: dict, *, pconn: bool
) -> dict:
    """Write every array an HDF5 companion would hold to a file of its own in *into*, named for the sidecar at *sidecar_path*, and return the links :func:`_place_links` names them by. The file is a CSV, or with *pconn* a CIFTI-2 parcellated connectivity file (``.pconn.nii``, :func:`~tvbo.specify.sources.cifti_arrays.write_pconn`) for each dense float32 or float64 matrix under ``edges/`` that has a row and a column for each node, when every node has a label to name its parcel by.

    The arrays are what :func:`_write_edges`, :func:`_write_nodes` and :func:`_write_mesh` store, written to an HDF5 file in memory and read back, so the CSVs hold the arrays an HDF5 save holds, at the same dtype and sparse format; a sparse matrix is written as one line per stored entry and never as the dense matrix (:func:`~tvbo.specify.sources.csv_arrays.write_csv_array`). The coordinates are left out when every node has a position, which the sidecar then holds them as. A file takes the sidecar's name with the entities of :func:`_csv_entities`: before the suffix of a BIDS name, where BEP017 places ``meas-`` in a relationship matrix's name (``exp-1_network.yaml`` gives ``exp-1_meas-weight_network.csv``), and at the end of any other name (``n.yaml`` gives ``n_nodes-parentindex.csv``). Declared layers come first, so the first file is the first declared layer's.

    Refused before any file is written, naming each: an array that is not 1-D or 2-D, which a CSV holds as no rows; a sparse layer that is not a row for each node by a column for each node or for each of its ``dimension_labels``, the shape it reads back at; and arrays whose names give one file name.
    """
    import io

    import h5py
    from scipy import sparse

    from tvbo.specify.sources.cifti_arrays import PCONN_SUFFIX, write_pconn
    from tvbo.specify.sources.csv_arrays import write_csv_array
    from tvbo.specify.sources.matrix_io import read_dataset_values, read_matrix

    held = {}
    with h5py.File(io.BytesIO(), "w") as f:
        write_companion(f, network, meta, arrays, edge_params, carried)

        def collect(path, node):
            if isinstance(node, h5py.Group) and "format" in node.attrs:
                held[path] = read_matrix(node)
            elif isinstance(node, h5py.Dataset) and "format" not in node.parent.attrs:
                held[path] = read_dataset_values(node)

        f.visititems(collect)
    nodes = network.nodes or []
    if nodes and all(getattr(node, "position", None) is not None for node in nodes):
        held.pop("nodes/coordinates", None)
    edges = {edge_name(e): e for e in template_edges(meta.get("edges", []))}
    rank = {array_key(name): i for i, name in enumerate(edges)}
    held = dict(sorted(held.items(), key=lambda item: (rank.get(item[0], len(rank)), item[0])))

    flat = [path for path, value in held.items() if np.ndim(value) not in (1, 2)]
    if flat:
        raise ValueError(
            f"A CSV holds an array as rows, so saving {sidecar_path.name} with CSV companions would lose {', '.join(flat)}, which {'is' if len(flat) == 1 else 'are'} not 1-D or 2-D. Save it with binary_format='h5' or 'zarr', which hold them."
        )
    n = len(nodes)
    misshapen = [
        f"{path} ({value.shape[0]} x {value.shape[1]})"
        for path, value in held.items()
        if sparse.issparse(value)
        and value.shape != (n, len((edges.get(path.split("/")[1]) or {}).get("dimension_labels") or []) or n)
    ]
    if misshapen:
        raise ValueError(
            f"A sparse layer's CSV holds its stored entries and not its shape, which reads back as a row for each of the {n} nodes by a column for each node or for each of its edge's dimension_labels, so saving {sidecar_path.name} with CSV companions would misread {', '.join(misshapen)}. Save it with binary_format='h5' or 'zarr'."
        )
    *head, suffix = sidecar_path.stem.split("_")
    bids = bool(head) and all("-" in part for part in head) and "-" not in suffix
    labels = [getattr(node, "label", None) for node in nodes]
    parcellated = {
        path
        for path, value in held.items()
        if path.startswith("edges/")
        and not sparse.issparse(value)
        and value.dtype in (np.float32, np.float64)  # the float types NIfTI holds on every platform
        and value.shape == (n, n)
    }
    if not pconn or None in labels:
        parcellated = set()
    files = {
        path: "_".join([*head, *_csv_entities(path), suffix] if bids else [sidecar_path.stem, *_csv_entities(path)])
        + (PCONN_SUFFIX if path in parcellated else ".csv")
        for path in held
    }
    clash = [path for path, file in files.items() if list(files.values()).count(file) > 1]
    if clash:
        raise ValueError(
            f"The arrays {clash} would share one file, since a file name keeps only the letters and digits of each name. Rename them, or save with binary_format='h5' or 'zarr'."
        )

    links = {}
    for path, value in held.items():
        if path in parcellated:
            write_pconn(into / files[path], value, labels)
        else:
            write_csv_array(into / files[path], value)
        links[path] = {
            "file": files[path],
            "dtype": str(value.dtype),
            "shape": tuple(value.shape),
            "format": value.format if sparse.issparse(value) else "dense",
        }
    return links


def load_mesh(network):
    """Fill the network's ``mesh`` record from its companion's ``/mesh/`` group attributes, an HDF5 or a Zarr companion's, when the sidecar declares none, as no curated surface network's does; its arrays stay on the store until asked for."""
    if getattr(network, "mesh", None) is not None:
        return
    attrs = network._store.attributes("mesh")
    if not attrs:
        return
    from tvbo.specify import datamodel as tvbo_datamodel

    et = attrs.get("element_type")
    nv, ne = attrs.get("number_of_vertices"), attrs.get("number_of_elements")
    network.mesh = tvbo_datamodel.Mesh(
        element_type=et.decode("utf-8") if isinstance(et, bytes) else et,
        number_of_vertices=None if nv is None else int(nv),
        number_of_elements=None if ne is None else int(ne),
    )

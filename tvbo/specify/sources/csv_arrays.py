"""The arrays a CSV companion holds, one per file, and the files a sidecar names for them."""

import ast
import csv
import os
from collections.abc import Mapping

import numpy as np
from scipy.sparse import coo_matrix

from tvbo.specify.records import slot_of
from tvbo.specify.sources.cifti_arrays import PCONN_SUFFIX, is_pconn


def array_key(name: str) -> str:
    """The companion dataset path an array is kept under: ``weight`` is ``edges/weight``, a path is itself."""
    return name if "/" in name else f"edges/{name}"


def layer_at(key: str) -> str | None:
    """The layer a companion path holds, or ``None`` where it holds something else: the inverse of :func:`array_key`.

    ``edges/weight`` is the layer ``weight``; ``mesh/vertices`` and ``edges/weight/edge_parameters/length`` are no edge matrices, and a caller that reads the resident keys as layers offers them as matrices nothing can serve.
    """
    return key[len("edges/") :] if key.startswith("edges/") and key.count("/") == 1 else None


def template_edges(edges) -> list:
    """Template edges = entries without source/target (matrix measures).

    Works with both dicts (from ``yaml_loader.load_as_dict``) and LinkML ``Edge`` objects (from ``Network.edges``).
    """
    if not edges:
        return []
    return [e for e in edges if (slot_of(e, "source")) is None]


def edge_name(e) -> str:
    """An edge's matrix name, from either spelling the sidecars use."""
    if isinstance(e, dict):
        return e.get("name") or e.get("label") or "weight"
    return getattr(e, "name", None) or getattr(e, "label", None) or "weight"


MESH_FIELDS = {
    "mesh/vertices": ("vertices_field", "float32"),
    "mesh/elements": ("elements", "int32"),
    "mesh/normals": ("normals", "float32"),
}
"""Each mesh array by its path in a companion: the ``Mesh`` field a CSV save names its CSV in, and the dtype every writer stores it at."""


def is_csv(path) -> bool:
    """Whether *path* names a CSV file."""
    return isinstance(path, str) and path.lower().endswith(".csv")


def is_array_file(path) -> bool:
    """Whether *path* names a file that holds one array of a network: a CSV, or a CIFTI-2 parcellated connectivity file."""
    return is_csv(path) or is_pconn(path)


def named_entries(collection) -> list:
    """``(name, entry)`` for each entry of a keyed collection, in either spelling: the mapping tvbo writes, or a list of entries that carry their ``name``."""
    if isinstance(collection, Mapping):
        return list(collection.items())
    return [(slot_of(entry, "name"), entry) for entry in collection or []]


def declared_arrays(network) -> dict:
    """``{path: (scope, parameter)}`` for each array *network* declares as its own: a parameter whose ``measure`` is the array's path in the network's companion, with no ``source`` but the CSV a CSV save writes for it.

    *scope* is ``"node"`` for a ``node_template`` parameter, whose array runs over the nodes, and ``"network"`` for a network parameter, such as the vocabulary a categorical attribute's ``levels`` names. *network* is a sidecar mapping or a ``Network``.
    """
    template = slot_of(network, "node_template")
    out = {}
    for scope, params in (
        ("node", slot_of(template, "parameters") if template is not None else None),
        ("network", slot_of(network, "parameters")),
    ):
        for _, param in named_entries(params):
            measure, source = slot_of(param, "measure"), slot_of(param, "source")
            if measure and (not source or is_csv(str(source))):
                out.setdefault(str(measure).lstrip("/"), (scope, param))
    return out


def csv_link_slots(network) -> list:
    """``(path, record, slot, extra)`` for each file holding one array (:func:`is_array_file`) that *network*, a sidecar mapping or a ``Network``, names on one of its records: a layer's on its template edge's ``data_file``, an edge parameter's on its ``source``, a declared array's (:func:`declared_arrays`) on its ``source``, and a mesh array's on the ``mesh`` field :data:`MESH_FIELDS` names. *path* is the array's path in an HDF5 companion, and *extra* what the file does not record: the ``dtype``, for a layer the sparse ``format``, and for a declared array the ``shape``."""
    slots = []
    for edge in template_edges(slot_of(network, "edges")):
        layer, fmt, dtype = edge_name(edge), slot_of(edge, "format"), slot_of(edge, "dtype")
        slots.append((array_key(layer), edge, "data_file", {"dtype": dtype, "format": fmt}))
        slots.extend(
            (
                f"edges/{layer}/edge_parameters/{name}",
                param,
                "source",
                {"dtype": slot_of(param, "dtype") or dtype, "format": fmt},
            )
            for name, param in named_entries(slot_of(edge, "parameters"))
        )
    slots.extend(
        (path, param, "source", {"dtype": slot_of(param, "dtype"), "shape": slot_of(param, "shape")})
        for path, (_, param) in declared_arrays(network).items()
    )
    mesh = slot_of(network, "mesh")
    if mesh is not None:
        slots.extend((path, mesh, field, {"dtype": dtype}) for path, (field, dtype) in MESH_FIELDS.items())
    return [entry for entry in slots if is_array_file(slot_of(entry[1], entry[2]))]


def file_slots(network) -> list:
    """``(record, slot)`` for each file *network*, a sidecar mapping or a ``Network``, names: its ``data_file``, and the file of each array that has its own (:func:`csv_link_slots`)."""
    return [(network, "data_file"), *((record, slot) for _, record, slot, _ in csv_link_slots(network))]


def csv_links(meta: Mapping) -> dict:
    """``{path: link}`` for each array the sidecar *meta* names a file of its own for (:func:`csv_link_slots`), keyed by the path the array has in an HDF5 companion. A link holds the ``file``, relative to the sidecar, and what the file does not record. A layer whose ``data_file`` names any other file is refused."""
    for edge in template_edges(meta.get("edges")):
        if edge.get("data_file") and not is_array_file(edge["data_file"]):
            raise ValueError(
                f"The layer {edge_name(edge)!r} names {edge['data_file']} as its `data_file`, which names the file holding that layer alone: a CSV, or a CIFTI-2 parcellated connectivity file ({PCONN_SUFFIX}). An HDF5 or Zarr companion holds every layer under its path and is the network's own `data_file`."
            )
    return {path: {"file": slot_of(record, slot), **extra} for path, record, slot, extra in csv_link_slots(meta)}


def parse_shape(text):
    """The shape *text* states, ``(100,)`` or ``(100, 3)``, as a tuple of ints, or ``None`` when it names a symbol (``(n_nodes,)``) or is unset."""
    try:
        value = ast.literal_eval(str(text))
    except (ValueError, SyntaxError):
        return None
    value = value if isinstance(value, (tuple, list)) else (value,)
    return tuple(value) if all(isinstance(side, int) for side in value) else None


def _text_rows(values):
    """The rows of a 1-D or 2-D array, a 1-D array one value to a row."""
    return values[:, None] if values.ndim == 1 else values


def _formatted(values) -> list[str]:
    """Each row of a numeric array as one line of space-separated fields: integers exactly, other numbers to 17 significant digits, which reads every float64 back exactly, and a complex number as ``<real><+imag>j``."""
    if values.dtype.kind == "c":
        return [" ".join(f"{v.real:.17g}{v.imag:+.17g}j" for v in row) for row in _text_rows(values)]
    fmt = "%d" if values.dtype.kind in "biu" else "%.17g"
    return [" ".join(fmt % v for v in row) for row in _text_rows(values).tolist()]


def write_csv_array(path, values) -> None:
    """Write a 1-D or 2-D array to *path* as rows of space-separated fields, a 1-D array one value to a line, or a scipy sparse matrix as one ``row column value`` line per stored entry, in row order.

    Numbers are written as :func:`_formatted` writes them. Text is written one value to a field through the ``csv`` module, quoted where it holds a space or a quote; bytes, fixed-width or the variable-length text h5py reads into an ``object`` array, as the UTF-8 text they encode. The rows record neither the dtype, nor the shape of one row or one column, nor a sparse matrix's shape, so the caller keeps them.
    """
    from scipy import sparse

    if sparse.issparse(values):
        coo = values.tocoo()
        cells = zip(coo.row.tolist(), coo.col.tolist(), _formatted(coo.data), strict=True)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(f"{r} {c} {v}\n" for r, c, v in cells)
        return
    values = np.asarray(values)
    if values.dtype.kind in "OSU":
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, delimiter=" ", lineterminator="\n").writerows(
                [v.decode("utf-8") if isinstance(v, bytes) else v for v in row] for row in _text_rows(values)
            )
    else:
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in _formatted(values))


def read_csv_array(path, shape=None, dtype=None, fmt=None):
    """The array :func:`write_csv_array` wrote to *path*, at *dtype*, float64 when ``None``.

    Dense, it comes back at *shape*, or 2-D as the rows give it when that is ``None``, a file that holds no value (an empty one, or the blank lines of an array with no column) as an empty array of as many rows as it has lines; text at a bytes or ``object`` dtype comes back as bytes, as h5py reads it. With *fmt* csr or coo the file holds one line per stored entry and the matrix comes back in that format at *shape*, which a sparse matrix needs; an entry outside it raises ``ValueError``, naming the file.
    """
    dtype = np.dtype(dtype or "float64")
    if fmt in ("csr", "coo"):
        cells = np.dtype([("row", np.int64), ("col", np.int64), ("value", dtype)])
        held = np.loadtxt(path, delimiter=" ", dtype=cells, ndmin=1) if os.path.getsize(path) else np.zeros(0, cells)
        outside = (held["row"] >= shape[0]) | (held["col"] >= shape[1])
        if outside.any():
            row, col = int(held["row"][outside][0]), int(held["col"][outside][0])
            raise ValueError(
                f"{path} holds an entry at row {row}, column {col}, outside the {shape[0]} x {shape[1]} matrix its sidecar gives."
            )
        matrix = coo_matrix((held["value"], (held["row"], held["col"])), shape=tuple(shape))
        return matrix.tocsr() if fmt == "csr" else matrix
    if dtype.kind in "OSU":
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f, delimiter=" "))
        values = np.array(rows if dtype.kind == "U" else [[v.encode("utf-8") for v in row] for row in rows], dtype=dtype)
    elif _first_line(path).split():
        values = np.loadtxt(path, delimiter=" ", ndmin=2, dtype=dtype)
    else:
        values = np.zeros((lines_and_fields(path)[0], 0), dtype)
    return values.reshape(shape) if shape is not None else values


def _first_line(path) -> bytes:
    """The first line of the file at *path*, empty for an empty file."""
    with open(path, "rb") as f:
        return f.readline()


def lines_and_fields(path) -> tuple[int, int]:
    """How many lines the CSV at *path* holds and how many fields its first line has, read without parsing a value."""
    with open(path, "rb") as f:
        first = f.readline()
        return (1 if first else 0) + sum(1 for _ in f), len(first.split())

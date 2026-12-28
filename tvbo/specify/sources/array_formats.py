"""The array file formats tvbo reads, each with the store that opens it (`tvbo.specify.sources.array_stores`, `tvbo.specify.sources.table_files`), and `read_array`, the one function every matrix read in tvbo takes.

A store answers `keys(prefix)`, `info(key)` and `attrs(key)` from the file's header and reads values only in `read(key)`, every value through `matrix_io.read_dataset_values`, the seam `tests/test_array_source.py` counts, and a network's CSV companion's through `tvbo.specify.sources.csv_arrays.read_csv_array`. `with store:` holds the file open across reads. A single-array format (NumPy `.npy`, delimited text) has no keys of its own: it holds the one array the caller names, under whatever key the caller asks for. Edge matrices are receiver-row, dims `(target, source)`: `W[i, j]` is the weight of the edge `j -> i`, the convention TVB, tvboptim and every tvbo backend reduce with.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from scipy import sparse

from tvbo.specify.records import slot_of
from tvbo.specify.sources.array_stores import ArrayStore, H5Store, NpyStore, NpzStore, ZarrStore, mat_store
from tvbo.specify.sources.cifti_arrays import is_pconn, pconn_info, read_pconn
from tvbo.specify.sources.companion_store import ArrayInfo
from tvbo.specify.sources.csv_arrays import array_key, edge_name, lines_and_fields, parse_shape, read_csv_array, template_edges
from tvbo.specify.sources.table_files import TEXT_DELIMITERS, TextStore

CANONICAL_EDGE_DIMS = ("target", "source")
"""The dims of every edge matrix a Network holds: row = receiving node, column = sending node."""

SYMMETRY_RTOL = 1e-9


class CsvCompanionStore(ArrayStore):
    """A network's companion of one file per array, each named on the sidecar's record of what it holds (`tvbo.specify.sources.csv_arrays.csv_links`): a space-separated CSV (`tvbo.specify.sources.csv_arrays.write_csv_array`), for which the link also gives the dtype, format and shape the file does not record, or for a dense node-by-node layer a CIFTI-2 parcellated connectivity file (`tvbo.specify.sources.cifti_arrays.write_pconn`), which records its own and is read onto the sidecar's node labels (`tvbo.specify.sources.cifti_arrays.read_pconn`). What it holds comes from those links, and a header answer from them and, where a CSV's link states no shape, the file's line and field counts, no value parsed.

    A CSV companion no record names was written when a CSV held one matrix: that of the sidecar's first template edge, or ``weight`` when none is declared. A linked companion also holds ``nodes/coordinates`` when every node the sidecar lists has a position, which those positions are.

    Args:
        path: The CSV the sidecar's ``data_file`` names.
        files: ``{array path: link}``, each link's ``path`` the CSV it names, resolved.
        meta: The raw sidecar dict.
    """

    def __init__(self, path, files: dict, meta: dict):
        super().__init__(path)
        self.files = files
        self.meta = meta
        self.edges = {edge_name(e): e for e in template_edges(meta.get("edges"))}

    @cached_property
    def links(self) -> dict:
        """``{array path: link}``: the sidecar's links, or the link of the one matrix a CSV companion no record names holds."""
        if self.files:
            return self.files
        name, edge = next(iter(self.edges.items()), ("weight", {}))
        return {array_key(name): {"path": self.path, "dtype": edge.get("dtype")}}

    @cached_property
    def positions(self):
        """The ``(n, 3)`` float32 positions of the sidecar's nodes, as every writer stores them, which a linked companion with no CSV of its own for ``nodes/coordinates`` holds there; ``None`` unless every node it lists has one."""
        if not self.files or "nodes/coordinates" in self.files:
            return None
        places = [slot_of(node, "position") for node in self.meta.get("nodes") or []]
        if not places or any(place is None for place in places):
            return None
        return np.array([[slot_of(place, axis) for axis in "xyz"] for place in places], dtype="float32")

    def _coordinates(self, key: str):
        return self.positions if key == "nodes/coordinates" else None

    @cached_property
    def labels(self) -> list | None:
        """The labels of the sidecar's nodes, which a file that names its rows is read onto; ``None`` unless every node it lists has one."""
        found = [slot_of(node, "label") for node in self.meta.get("nodes") or []]
        return found if found and all(label is not None for label in found) else None

    def _link(self, key: str) -> dict:
        if key not in self.links:
            raise KeyError(f"{self.path} holds no {key!r}")
        return self.links[key]

    def _sparse_shape(self, key: str) -> tuple:
        """The shape of the sparse layer, or of its edge parameter, at ``key``: a row for each node the sidecar lists, and a column for each of its edge's ``dimension_labels`` or, without them, for each node."""
        rows = int(self.meta.get("number_of_nodes") or len(self.meta.get("nodes") or []))
        edge = self.edges.get(key.split("/")[1], {})
        return rows, len(edge.get("dimension_labels") or []) or rows

    def holds(self, key: str) -> bool:
        """Whether a link names a CSV for ``key``, or the nodes' positions give it; no file is read."""
        return key in self.links or self._coordinates(key) is not None

    def keys(self, prefix: str = "") -> list[str]:
        """The arrays this companion holds directly under ``prefix``."""
        held = [*self.links, *(["nodes/coordinates"] if self.positions is not None else [])]
        return [key for key in held if key.rpartition("/")[0] == prefix]

    def info(self, key: str) -> ArrayInfo:
        """A sparse layer has the shape `_sparse_shape` gives and a stored entry for each line, a declared array the ``shape`` its link states, and any other array a row for each line and a column for each field."""
        coordinates = self._coordinates(key)
        if coordinates is not None:
            return ArrayInfo(key, coordinates.shape, coordinates.dtype, "dataset", int(coordinates.nbytes))
        link = self._link(key)
        dtype, fmt = np.dtype(link.get("dtype") or "float64"), link.get("format") or "dense"
        if is_pconn(str(link["path"])):
            shape, dtype = pconn_info(link["path"])
            return ArrayInfo(key, shape, dtype, fmt, int(np.prod(shape)) * dtype.itemsize)
        if fmt in ("csr", "coo"):
            lines, _ = lines_and_fields(link["path"])
            return ArrayInfo(key, self._sparse_shape(key), dtype, fmt, lines * dtype.itemsize)
        shape = parse_shape(link.get("shape")) or lines_and_fields(link["path"])
        return ArrayInfo(
            key, tuple(shape), dtype, fmt if key.startswith("edges/") else "dataset", int(np.prod(shape)) * dtype.itemsize
        )

    def read(self, key: str):
        """The array from the file holding it: a CSV's at the dtype, format and shape its link gives, a CIFTI-2 file's on the sidecar's node labels; ``OSError`` when that file cannot be read."""
        coordinates = self._coordinates(key)
        if coordinates is not None:
            return coordinates
        link = self._link(key)
        if is_pconn(str(link["path"])):
            return read_pconn(link["path"], self.labels)
        fmt = link.get("format")
        shape = self._sparse_shape(key) if fmt in ("csr", "coo") else parse_shape(link.get("shape"))
        return read_csv_array(link["path"], shape, link.get("dtype"), fmt)


def open_store(source, *, format: str | None = None, **options) -> ArrayStore:
    """The store that reads ``source``: by the registered format ``format`` names, else by the suffix. ``options`` are the store's constructor options (``mode``, a text store's ``delimiter``); one the format does not take is refused by name."""
    fmt = resolve_array_format(format) if format else array_format_for(source)
    try:
        return fmt.store(source, **options)
    except TypeError:
        raise ValueError(f"{source}: a {fmt.key!r} store takes none of the options {sorted(options)}.") from None


def is_symmetric(matrix, rtol: float = SYMMETRY_RTOL) -> bool:
    """Whether a square matrix equals its transpose to ``rtol`` of its largest magnitude, a sparse matrix against its own transpose without densifying."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False
    if sparse.issparse(matrix):
        m = matrix.tocsr()
        if not m.nnz:
            return True
        return abs(m - m.T).max() <= rtol * abs(m).max()
    scale = np.abs(matrix).max() if matrix.size else 0.0
    return bool(np.allclose(matrix, matrix.T, rtol=0.0, atol=rtol * scale))


def declare(data, dims, what: str) -> xr.DataArray:
    """``data`` as a DataArray under the declared ``dims``, an edge matrix transposed by name onto `CANONICAL_EDGE_DIMS`.

    Dims never come from the shape: with none declared, a square 2-D array is accepted when symmetric, where orientation cannot matter, and anything else is refused by name (``what`` says which read). An edge matrix, declared either way round or undeclared, must be square and finite.
    """
    if sparse.issparse(data):
        raise TypeError(f"{what}: a sparse matrix is read through its store, not as a DataArray.")
    data = np.asarray(data)
    if dims is None or set(dims) == set(CANONICAL_EDGE_DIMS):
        if data.ndim != 2 or data.shape[0] != data.shape[1]:
            raise ValueError(f"{what}: is not a square matrix: shape {data.shape}.")
        if not np.isfinite(data).all():
            raise ValueError(f"{what}: has non-finite entries.")
    if dims is None:
        if not is_symmetric(data):
            raise ValueError(
                f"{what}: no dims are declared for a matrix of shape {data.shape} that is not symmetric; declare them (`dims: [target, source]` for a receiver-row edge matrix, `[source, target]` for a sender-row one)."
            )
        dims = CANONICAL_EDGE_DIMS
    dims = tuple(dims)
    if len(dims) != data.ndim:
        raise ValueError(f"{what}: {len(dims)} dims {dims} are declared for an array of shape {data.shape}.")
    da = xr.DataArray(data, dims=dims)
    return da.transpose(*CANONICAL_EDGE_DIMS) if set(dims) == set(CANONICAL_EDGE_DIMS) else da


def sender_row(matrix):
    """A receiver-row edge matrix as the sender-row matrix a Graphs.jl ``SimpleWeightedDiGraph`` reads: ``M[i, j]`` is the weight of the edge ``i -> j``. The one place tvbo transposes a connectivity, by name."""
    return xr.DataArray(np.asarray(matrix), dims=CANONICAL_EDGE_DIMS).transpose("source", "target").values


def read_array(
    source, key: str | None = None, *, dims=None, format: str | None = None, delimiter: str | None = None
) -> xr.DataArray:
    """The array ``key`` of ``source`` under declared ``dims`` (`declare`), read through the store its format registers.

    ``source`` is a path, or an open binary file with ``format`` naming its format. ``key`` is the dataset path inside a keyed format and is ignored by a single-array one.
    """
    what = f"{getattr(source, 'name', source)}" + (f":{key}" if key else "")
    store = open_store(source, format=format, **({"delimiter": delimiter} if delimiter is not None else {}))
    if key is None and not store.single:
        raise ValueError(f"{what}: a {type(store).__name__} holds its arrays by key; name the one to read.")
    with store:
        data = store.read(key or "")
    return declare(data, dims, what)


@dataclass(frozen=True)
class ArrayFormat:
    """A file format arrays are read from: the suffixes that name it, the factory that opens a store on a file (`tvbo.specify.sources.array_formats`), and whether tvbo writes companions in it."""

    key: str
    extensions: tuple[str, ...]
    store: Callable[..., Any]
    writes: bool = False


ARRAY_FORMATS: dict[str, ArrayFormat] = {}


def register_array_format(fmt: ArrayFormat) -> ArrayFormat:
    """Register *fmt* under its key; a key or suffix already taken by another format raises."""
    taken = ARRAY_FORMATS.get(fmt.key)
    if taken is not None and taken is not fmt:
        raise ValueError(f"Array format key {fmt.key!r} is already registered.")
    for other in ARRAY_FORMATS.values():
        if other.key != fmt.key and set(other.extensions) & set(fmt.extensions):
            raise ValueError(f"Array format {fmt.key!r} claims a suffix {other.key!r} already claims.")
    ARRAY_FORMATS[fmt.key] = fmt
    return fmt


def resolve_array_format(key: str) -> ArrayFormat:
    """The array format registered under *key*."""
    try:
        return ARRAY_FORMATS[key]
    except KeyError:
        raise ValueError(f"No array format registered as {key!r}; known: {sorted(ARRAY_FORMATS)}.") from None


def array_format_for(path: str | Path) -> ArrayFormat:
    """The array format a file's suffix names; a suffix-less directory holding a Zarr marker is Zarr.

    Raises ``ValueError`` for a suffix no format claims, naming the suffixes that are claimed.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if not suffix and path.is_dir() and any((path / marker).exists() for marker in ("zarr.json", ".zgroup")):
        suffix = ".zarr"
    for fmt in ARRAY_FORMATS.values():
        if suffix in fmt.extensions:
            return fmt
    known = sorted(e for f in ARRAY_FORMATS.values() for e in f.extensions)
    raise ValueError(f"{path} is not an array file tvbo reads: no array format claims {suffix!r} (known: {known}).")


for _fmt in (
    ArrayFormat("hdf5", (".h5", ".hdf5"), H5Store, writes=True),
    ArrayFormat("zarr", (".zarr",), ZarrStore, writes=True),
    ArrayFormat("mat", (".mat",), mat_store),
    ArrayFormat("npy", (".npy",), NpyStore),
    ArrayFormat("npz", (".npz",), NpzStore),
    ArrayFormat("text", tuple(TEXT_DELIMITERS), TextStore),
):
    register_array_format(_fmt)

"""Reads and writes one matrix of an HDF5 or Zarr group, dense, CSR or COO; both libraries offer the same group interface, so one pair of functions serves them.

The arrays of a CSV companion are in `tvbo.specify.sources.csv_arrays`, the store a network reads through in `tvbo.specify.sources.companion_store`, and the file formats with the one `read_array` for a matrix outside a companion in `tvbo.specify.sources.array_formats`.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from tvbo.specify.sources.companion_store import LazyArrayStore


def resolve_staged_path(path) -> Path:
    """Resolve an artifact path against a packed kit's staging directory.

    A frozen backend script carries the absolute path its author read. A packed kit copies every artifact that script loads — sourced/produced observer constants and sourced model or coupling parameters alike — into its own ``constants/`` directory, keyed by basename.
    When the author's path is absent, as it is on any other machine, the file is looked up under ``$TVBO_CONSTANTS_DIR`` and then the run directory's ``constants/``.

    An existing path is returned untouched, so a run on the authoring machine never consults the staging directory and cannot pick up a same-named file by accident.
    """
    p = Path(path)
    if p.exists():
        return p
    for base in (os.environ.get("TVBO_CONSTANTS_DIR"), "constants"):
        if base and (Path(base) / p.name).is_file():
            return Path(base) / p.name
    return p


@dataclass(frozen=True, repr=False)
class StagedArray:
    """An array a generated module binds to the module constant *name*, read once from the file *path* holds it in under *key* (:func:`read_staged`). It spells itself as that name, so a template writes it where it writes a literal."""

    name: str
    path: str
    key: str = "value"

    def __repr__(self) -> str:
        return self.name

    __str__ = __repr__


def read_staged(path, key: str) -> np.ndarray:
    """The array *key* of the file *path*, looked up as a packed kit stages it when the author's path is absent (:func:`resolve_staged_path`): what a generated module reads a :class:`StagedArray` from."""
    return np.asarray(LazyArrayStore(resolve_staged_path(path), {}).read_dataset(key))


def create_ds(grp, name, *, data, **kwargs):
    """Create a dataset in an HDF5 or a Zarr v3 group, with h5py's keywords: ``compression="gzip"`` becomes Zarr's :class:`~zarr.codecs.GzipCodec`, and any other compression raises ``KeyError`` naming it."""
    try:
        import zarr

        if isinstance(grp, zarr.Group):
            if "compression" in kwargs:
                kwargs["compressors"] = {"gzip": zarr.codecs.GzipCodec()}[kwargs.pop("compression")]
            return grp.create_array(name, data=data, **kwargs)
    except ImportError:
        pass
    return grp.create_dataset(name, data=data, **kwargs)


# ── Format selection ──────────────────────────────────────────────────


def auto_format(matrix) -> str:
    """Select optimal storage format based on empirical analysis (§11).

    Rules (data-driven from tvbo corpus measurements):
    - N < 500 or fill > 30%: dense + gzip wins
    - Otherwise: CSR

    Handles both dense arrays and scipy sparse matrices without densifying the input.

    Parameters
    ----------
    matrix : array-like or scipy.sparse matrix
        Matrix to analyze.

    Returns:
    -------
    str
        "dense" or "csr"
    """
    from scipy import sparse

    if sparse.issparse(matrix):
        n = max(matrix.shape)
        fill = matrix.nnz / (matrix.shape[0] * matrix.shape[1]) if matrix.shape[0] > 0 else 0
    else:
        arr = np.asarray(matrix)
        n = max(arr.shape)
        fill = np.count_nonzero(arr) / arr.size if arr.size > 0 else 0
    if n < 500 or fill > 0.30:
        return "dense"
    return "csr"


# ── Write ─────────────────────────────────────────────────────────────


def _at_precision(matrix, dtype):
    """The matrix as it goes to disk: its own precision unless one is declared.

    A writer that picks the precision decides a numerical property of data it did not compute. Narrowing a measured connectome is a fair trade for half the file; narrowing a differential operator someone integrates at float64 is a different operator, and nothing downstream can tell it happened. So the cast is opt-in.
    """
    return matrix if dtype is None else matrix.astype(dtype)


def _write_dense(grp, matrix, dtype=None):
    from scipy import sparse

    arr = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    arr = _at_precision(arr, dtype)
    chunks = tuple(min(s, 128) for s in arr.shape)
    create_ds(grp, "data", data=arr, chunks=chunks)


def _write_csr(grp, matrix, dtype=None):
    m = _at_precision(csr_matrix(matrix), dtype)
    create_ds(grp, "data", data=m.data)
    create_ds(grp, "indices", data=m.indices)
    create_ds(grp, "indptr", data=m.indptr)


def _write_coo(grp, matrix, dtype=None):
    m = _at_precision(coo_matrix(matrix), dtype)
    create_ds(grp, "data", data=m.data)
    create_ds(grp, "row", data=m.row)
    create_ds(grp, "col", data=m.col)


_WRITERS = {"dense": _write_dense, "csr": _write_csr, "coo": _write_coo}


def write_matrix(grp, matrix, fmt: str = "dense", dtype=None):
    """Write a matrix to an HDF5/Zarr group in the specified format.

    Parameters
    ----------
    grp : h5py.Group or zarr.Group
        Target group.
    matrix : array-like
        Matrix data to write.
    fmt : str
        Storage format: "dense", "csr", or "coo".
    dtype : str or numpy.dtype, optional
        Store at this precision instead of the matrix's own. Index arrays of the sparse formats are unaffected — they keep the width scipy chose, which is int64 exactly when the matrix is too large for int32 to address.

    The shape is read off ``.shape`` directly, never via ``np.asarray`` — a scipy sparse matrix survives that call as a 0-d object array, which would record an empty shape.
    """
    grp.attrs["format"] = str(fmt)
    shape = matrix.shape if hasattr(matrix, "shape") else np.asarray(matrix).shape
    grp.attrs["shape"] = list(shape)
    _WRITERS[str(fmt)](grp, matrix, dtype)


# ── Read ──────────────────────────────────────────────────────────────


def read_dataset_values(dataset):
    """Every value read in this module, in one place, a variable-length HDF5 string read as text (``<U``), as a save writes a text array, where h5py reads it as bytes.

    The array layer's contract is that metadata questions read no values, and a contract nobody can measure is a wish. Routing each read through here gives a test one seam to count.
    """
    import h5py

    info = h5py.check_string_dtype(dataset.dtype) if isinstance(dataset, h5py.Dataset) else None
    if info is not None and info.length is None:
        return np.asarray(dataset.asstr()[()], dtype=str)
    return dataset[()]


def read_matrix(grp):
    """Read a matrix from an HDF5/Zarr group, in the format it is stored in.

    A csr or coo group comes back as the scipy sparse matrix it describes; a dense group as an ndarray. Densifying is the caller's decision — a 32k-vertex surface stored sparse is 8.4 GB dense, and a reader that made that decision on its own would make it for the consumer that cannot afford it.

    Parameters
    ----------
    grp : h5py.Group or zarr.Group
        Source group containing format/shape attrs and data datasets.

    Returns:
    -------
    np.ndarray or scipy.sparse matrix
    """
    fmt = grp.attrs["format"]
    shape = tuple(grp.attrs["shape"])
    if fmt == "dense":
        return np.asarray(read_dataset_values(grp["data"]))
    elif fmt == "csr":
        return csr_matrix(
            (read_dataset_values(grp["data"]), read_dataset_values(grp["indices"]), read_dataset_values(grp["indptr"])),
            shape=shape,
        )
    elif fmt == "coo":
        return coo_matrix(
            (read_dataset_values(grp["data"]), (read_dataset_values(grp["row"]), read_dataset_values(grp["col"]))), shape=shape
        )
    else:
        raise ValueError(f"Unknown matrix format: {fmt}")


# ── CSV ───────────────────────────────────────────────────────────────

# ── Lazy array store ──────────────────────────────────────────────────


# ── Node selection ────────────────────────────────────────────────────

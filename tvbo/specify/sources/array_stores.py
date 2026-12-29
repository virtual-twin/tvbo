"""One store class per binary array file format, each answering names, shapes and attributes from the file's header and reading values only when asked."""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from tvbo.specify.sources import matrix_io
from tvbo.specify.sources.companion_store import ArrayInfo


class ArrayStore:
    """What every store shares: the path, the open mode, and a handle held for the duration of a ``with`` block and opened per call outside one. ``single`` marks a format holding one array under whatever key is asked for."""

    single = False

    def __init__(self, path, *, mode: str = "r"):
        self.path = Path(path) if not hasattr(path, "read") else path
        self.mode = mode
        self._handle = None
        self._depth = 0

    def _open_handle(self):
        return None

    def _close_handle(self, handle) -> None:
        if hasattr(handle, "close"):
            handle.close()

    @contextmanager
    def open(self):
        """The open file, held for the block; the handle a surrounding ``with store:`` block holds when there is one."""
        with self:
            yield self._handle

    def __enter__(self):
        self._depth += 1
        if self._handle is None:
            self._handle = self._open_handle()
        return self

    def __exit__(self, *exc):
        self._depth = max(self._depth - 1, 0)
        if self._depth:
            return
        handle, self._handle = self._handle, None
        self._close_handle(handle)

    def keys(self, prefix: str = "") -> list[str]:
        """The array paths under ``prefix``, from the header; a single-array format lists none."""
        return []

    def attrs(self, key: str = "") -> dict:
        """The attributes stored on one node, the root's for ``""``; empty for a format that carries none."""
        return {}

    def info(self, key: str) -> ArrayInfo:
        """Shape, dtype and storage format of one array without reading its values; ``KeyError`` when the file holds no such array."""
        raise KeyError(f"{self.path} has no header to read; read {key!r} to learn its shape")

    def holds(self, key: str) -> bool:
        """Whether the file holds an array at ``key``, from its header."""
        try:
            self.info(key)
        except KeyError:
            return False
        return True

    def read(self, key: str):
        """One array in its stored form, an ndarray or a scipy sparse matrix; ``KeyError`` when the file holds no such array."""
        raise NotImplementedError


def _is_array(node) -> bool:
    return hasattr(node, "shape") and hasattr(node, "dtype")


def _is_matrix_group(node) -> bool:
    return hasattr(node, "attrs") and "format" in node.attrs


def _under(names, prefix: str) -> list[str]:
    """The names under ``prefix`` of a flat keyed file, all of them for ``""``."""
    return [n for n in names if not prefix or n.startswith(f"{prefix}/")]


class GroupStore(ArrayStore):
    """An HDF5 file or a Zarr group: datasets at paths, edge matrices as ``format``-attributed groups (`matrix_io.read_matrix`)."""

    def _node(self, handle, key: str):
        if key not in handle:
            raise KeyError(f"{self.path} holds no {key!r}")
        return handle[key]

    def keys(self, prefix: str = "") -> list[str]:
        """The datasets and matrix groups directly under ``prefix``, from one listing of the group."""
        with self.open() as handle:
            if prefix and prefix not in handle:
                return []
            grp = handle[prefix] if prefix else handle
            if _is_array(grp):
                return []
            children = grp.items() if hasattr(grp, "items") else grp.members()
            names = [name for name, node in children if _is_array(node) or _is_matrix_group(node)]
        return [f"{prefix}/{n}" if prefix else n for n in names]

    def holds(self, key: str) -> bool:
        """Whether the file lists a node at ``key``, so a matrix group that lost its ``data`` is held and raises when read."""
        with self.open() as handle:
            return key in handle

    def attrs(self, key: str = "") -> dict:
        """The attributes of one node, the root's for ``""``; empty when the file holds no such node."""
        with self.open() as handle:
            if key and key not in handle:
                return {}
            return dict((handle[key] if key else handle).attrs)

    def info(self, key: str) -> ArrayInfo:
        """The header of a dataset or matrix group, no value read."""
        with self.open() as handle:
            node = self._node(handle, key)
            if _is_matrix_group(node):
                data = node["data"]
                shape = tuple(int(s) for s in node.attrs["shape"])
                return ArrayInfo(key, shape, np.dtype(data.dtype), str(node.attrs["format"]), int(data.nbytes))
            if _is_array(node):
                return ArrayInfo(key, tuple(node.shape), np.dtype(node.dtype), "dataset", int(node.nbytes))
        raise KeyError(f"{self.path}: {key!r} is a group, not an array")

    def read(self, key: str):
        """A dataset as an ndarray, a matrix group in its stored format."""
        with self.open() as handle:
            node = self._node(handle, key)
            if _is_matrix_group(node):
                return matrix_io.read_matrix(node)
            if _is_array(node):
                return np.asarray(matrix_io.read_dataset_values(node))
        raise KeyError(f"{self.path}: {key!r} is a group, not an array")


class H5Store(GroupStore):
    """An HDF5 file."""

    def _open_handle(self):
        import h5py

        return h5py.File(self.path, self.mode)


class ZarrStore(GroupStore):
    """A Zarr group; the optional ``zarr`` dependency is imported on first open."""

    def _open_handle(self):
        import zarr

        return zarr.open(str(self.path), mode=self.mode)


class MatH5Store(H5Store):
    """A MATLAB v7.3 file: HDF5 whose matrices are stored column-major, so a dataset comes back transposed to the shape MATLAB holds."""

    def info(self, key: str) -> ArrayInfo:
        """The header with its shape in MATLAB's order."""
        info = super().info(key)
        return dataclasses.replace(info, shape=info.shape[::-1])

    def read(self, key: str):
        """The dataset in MATLAB's orientation."""
        return np.transpose(super().read(key))


class MatStore(ArrayStore):
    """A MATLAB v5 file through `scipy.io`; one open file serves the header listing and the reads."""

    def _open_handle(self):
        return open(self.path, "rb")

    def _variables(self, handle) -> list:
        from scipy.io import whosmat

        handle.seek(0)
        return whosmat(handle)

    def keys(self, prefix: str = "") -> list[str]:
        """The variables the file's header lists."""
        with self.open() as handle:
            return _under([name for name, _shape, _kind in self._variables(handle)], prefix)

    def info(self, key: str) -> ArrayInfo:
        """One variable's shape and class from the file's header."""
        with self.open() as handle:
            for name, shape, kind in self._variables(handle):
                if name == key:
                    dtype = np.dtype(_MAT_DTYPES.get(kind, "float64"))
                    nbytes = int(np.prod(shape)) * dtype.itemsize
                    return ArrayInfo(key, tuple(shape), dtype, "sparse" if kind == "sparse" else "dataset", nbytes)
        raise KeyError(f"{self.path} holds no {key!r}")

    def read(self, key: str):
        """One variable, loaded alone."""
        from scipy.io import loadmat

        with self.open() as handle:
            handle.seek(0)
            values = loadmat(handle, variable_names=[key], squeeze_me=False)
        if key not in values:
            raise KeyError(f"{self.path} holds no {key!r}")
        return matrix_io.read_dataset_values(values[key])


_MAT_DTYPES = {
    "double": "float64",
    "single": "float32",
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "uint8": "uint8",
    "logical": "bool",
}


def mat_store(path, **options) -> ArrayStore:
    """The store for a ``.mat`` file: v7.3 is HDF5 and reads through h5py, v5 through scipy."""
    with open(path, "rb") as f:
        header = f.read(128)
    return MatH5Store(path, **options) if b"MATLAB 7.3" in header else MatStore(path, **options)


class NpyStore(ArrayStore):
    """One NumPy array, memory-mapped; it holds the one key the caller asks for."""

    single = True

    def _open_handle(self):
        return np.load(self.path, mmap_mode="r")

    def info(self, key: str) -> ArrayInfo:
        """The array's header, from the memory map."""
        with self.open() as mm:
            return ArrayInfo(key, tuple(mm.shape), np.dtype(mm.dtype), "dataset", int(mm.nbytes))

    def read(self, key: str):
        """The memory-mapped array."""
        with self.open() as mm:
            return matrix_io.read_dataset_values(mm)


class NpzStore(ArrayStore):
    """A NumPy archive; each member is a key, its header read without its values."""

    def _open_handle(self):
        return np.load(self.path)

    def keys(self, prefix: str = "") -> list[str]:
        """The archive's members."""
        with self.open() as npz:
            return _under(npz.files, prefix)

    def info(self, key: str) -> ArrayInfo:
        """One member's header, read from the archive without its values."""
        with self.open() as npz:
            if key not in npz.files:
                raise KeyError(f"{self.path} holds no {key!r}")
            with npz.zip.open(f"{key}.npy") as member:
                version = np.lib.format.read_magic(member)
                read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, _fortran, dtype = read_header(member)
        return ArrayInfo(key, tuple(shape), np.dtype(dtype), "dataset", int(np.prod(shape)) * np.dtype(dtype).itemsize)

    def read(self, key: str):
        """One member."""
        with self.open() as npz:
            if key not in npz.files:
                raise KeyError(f"{self.path} holds no {key!r}")
            return matrix_io.read_dataset_values(npz[key])

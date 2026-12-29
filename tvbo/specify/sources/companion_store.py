"""The store a network reads its arrays through, each read when it is first asked for, whole or for some of the nodes."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from tvbo.specify.sources.csv_arrays import array_key, csv_links, declared_arrays, edge_name, is_array_file, template_edges


@dataclass(frozen=True)
class ArrayInfo:
    """What a companion says about one array without reading its values."""

    path: str
    shape: tuple
    dtype: np.dtype
    format: str
    nbytes: int


class _LazyView(Mapping):
    """A read-per-key view over a store: ``keys()`` from metadata, ``[]`` from the file."""

    def __init__(self, keys, read):
        self._keys = keys
        self._read = read

    def __getitem__(self, key):
        return self._read(key)

    def __iter__(self):
        return iter(self._keys())

    def __len__(self):
        return len(self._keys())

    def __contains__(self, key):
        return key in self._keys()

    def __repr__(self):
        return f"{type(self).__name__}({list(self)})"


class LazyArrayStore:
    """A companion array file, read one array at a time through the store its format registers (`tvbo.specify.sources.array_formats`).

    Holds the path and the sidecar's edge declarations and nothing else at construction. Names, shapes, dtypes and formats come from the sidecar and the file's header; a value is read the first time it is asked for and kept.

    A read returns the array in the format it is stored in — a csr companion yields a csr matrix. Every read routes through :func:`read_dataset_values`, the seam an I/O-counting test measures, a CSV companion's through :func:`read_csv_array`. A CSV holds one array and no header, so a CSV companion is one file per array, each named on the sidecar's record of what it holds (:func:`csv_links`), which also gives what the file does not record. What it holds is read from those links and no file, so ``"length" in store`` is answered from the sidecar, and a listed file that is missing raises when it is read.

    Use as a context manager to hold the file open across many reads; outside one, each read opens and closes the file, which is correct and safe and wrong under iteration.

    Args:
        companion_path: Path to the companion file, in any registered array format.
        meta_dict: Raw sidecar dict (from ``yaml_loader.load_as_dict``) for edge declarations.
    """

    def __init__(self, companion_path: Path, meta_dict: dict):
        from tvbo.specify.sources.origin import current_source_dir

        self._path = Path(companion_path)
        self._meta = meta_dict
        root = Path(current_source_dir() or self._path.parent)  # what a CSV's link is relative to
        self._files = {path: {**link, "path": root / link["file"]} for path, link in csv_links(meta_dict).items()}
        if self._files and not is_array_file(str(self._path)):
            raise ValueError(
                f"The sidecar of {self._path.name} names a file of its own for {sorted(self._files)}, and {self._path.name} holds every array under its path. A network keeps its arrays in one companion format: save it again with the format it is to have."
            )
        self._cache: dict[str, Any] = {}
        self._params_cache: dict[str, dict[str, Any]] = {}
        self._paths: dict[str, str] = {}
        self._names: list[str] | None = None

    @cached_property
    def _reader(self):
        """The format store on the companion, a CSV companion's its links (`tvbo.specify.sources.array_formats.CsvCompanionStore`), opened on first use. A path in no array format raises ``OSError``, as a file that cannot be opened does, so no reader takes it for a companion that lacks the array asked for."""
        from tvbo.specify.sources.array_formats import CsvCompanionStore, open_store

        if is_array_file(str(self._path)):
            return CsvCompanionStore(self._path, self._files, self._meta)
        try:
            return open_store(self._path)
        except ValueError as e:
            raise OSError(f"{self._path} is not an array store: {e}") from None

    def __enter__(self):
        """Hold the file open for the block. Nesting is counted, so an inner block cannot close the handle the outer one is still reading through."""
        self._reader.__enter__()
        return self

    def __exit__(self, *exc):
        self._reader.__exit__(*exc)

    @property
    def names(self) -> list[str]:
        """The edge matrices this companion carries, without reading a value.

        From the sidecar's template edges when it declares any; otherwise from the file's ``edges/`` listing, which is a header read, a CSV companion's from its links. A single-array companion carries exactly one, ``weight``; a keyed file with no ``edges/`` group carries none.
        """
        if self._names is None:
            names = [edge_name(e) for e in template_edges(self._meta.get("edges")) if self._backs(e)]
            if not names:
                names = [key.removeprefix("edges/") for key in self._reader.keys("edges")]
            self._names = names or (["weight"] if self._reader.single else [])
        return list(self._names)

    def _backs(self, edge: dict) -> bool:
        """Whether the matrix of a template edge is this companion's: one the edge reads through ``used:`` or computes by ``producer:`` is so only where the file holds it, which a kit frozen before the matrix exists does not and the companion of a finished run does."""
        return self._reader.single or not (edge.get("used") or edge.get("producer")) or edge_name(edge) in self

    def _path_of(self, key: str) -> str:
        """The stored path of ``key``: ``edges/<key>`` when the companion keys its edges that way, else ``key`` itself; probed once under one handle and kept. ``KeyError`` when the file holds neither."""
        if key not in self._paths:
            with self._reader:
                path = next((path for path in (f"edges/{key}", key) if self.holds(path)), None)
            if path is None:
                raise KeyError(f"{self._path} holds no {key!r}")
            self._paths[key] = path
        return self._paths[key]

    def info(self, key: str) -> ArrayInfo:
        """Shape, dtype and format of one array, from the file's header alone.

        ``key`` is an edge name (``"weight"``) or any dataset path (``"nodes/coordinates"``, ``"mesh/vertices"``). Raises ``KeyError`` when the file holds neither. A CSV companion answers from its links and from its file's lines and first line's fields, which reads no value.
        """
        with self._reader:
            return self._reader.info(self._path_of(key))

    def __contains__(self, key: str) -> bool:
        """Whether the companion holds the layer *key*, which a sidecar's declaration does not promise: ``edges/<key>`` or ``<key>`` in the file's header, or for a CSV companion in its links, read with no value."""
        if key in self._cache:
            return True
        try:
            self._path_of(key)
        except KeyError:
            return False
        return True

    def attributes(self, path: str) -> dict:
        """The attributes of the group or dataset at *path* (``mesh``), from the file's header: empty for a CSV companion, which records none, and when the file holds nothing at *path*."""
        return self._reader.attrs(path)

    def holds(self, path: str) -> bool:
        """Whether the companion holds an array at *path* (``edges/weight``, ``nodes/parent_index``), from the file's header, or for a CSV companion from its links, without reading a value; a single-array companion holds its one edge matrix."""
        if self._reader.single:
            return path == array_key(self.names[0])
        return self._reader.holds(path)

    def __getitem__(self, key: str):
        """One edge matrix, in its stored format, read on first access and kept."""
        if key not in self._cache:
            with self._reader:
                path = self._path_of(key)
                self._cache[key] = self._reader.read(path)
                self._params_cache[key] = {
                    param.rsplit("/", 1)[1]: self._reader.read(param) for param in self._reader.keys(f"{path}/edge_parameters")
                }
        return self._cache[key]

    def edge_params_of(self, key: str) -> dict:
        """The edge-parameter matrices stored beside one edge matrix."""
        self[key]
        return self._params_cache[key]

    @property
    def arrays(self) -> Mapping:
        """Edge matrices as a read-per-key mapping.

        ``dict(store.arrays)`` reads every matrix, which is what a caller spelling that asks for; ``store.arrays["weight"]`` reads one.
        """
        return _LazyView(lambda: self.names, self.__getitem__)

    @property
    def edge_params(self) -> Mapping:
        """Edge parameters as a read-per-key mapping, keyed like :attr:`arrays`."""
        return _LazyView(lambda: self.names, self.edge_params_of)

    @property
    def _loaded(self) -> bool:
        """True once every declared matrix is resident."""
        return bool(self._names is not None and all(n in self._cache for n in self._names))

    def dataset_keys(self, prefix: str = "") -> list[str]:
        """Dataset paths under ``prefix`` (e.g. ``"nodes"``), empty when it holds none.

        Lets a caller carry datasets across a re-save without modelling each one, which is what keeps a companion's per-node arrays alive through ``save_network``.
        """
        return self._reader.keys(prefix)

    def read_dataset(self, key: str):
        """Read an arbitrary dataset by path (e.g. ``"nodes/parent_index"``)."""
        return self._reader.read(key)


def select_edge_nodes(matrix, index, n_nodes: int, what: str):
    """The rows and columns *index* of an edge matrix over *n_nodes* nodes, in the storage format it came in. A matrix of another shape raises, naming it as *what*, since nothing then says which of its axes run over the nodes."""
    from scipy import sparse

    if tuple(matrix.shape) != (n_nodes, n_nodes):
        raise ValueError(
            f"{what} is {' x '.join(str(side) for side in matrix.shape)} on a network of {n_nodes} nodes, so a node selection cannot restrict it."
        )
    if sparse.issparse(matrix):
        return matrix.tocsr()[index][:, index].asformat(matrix.format)
    return matrix[np.ix_(index, index)]


def select_node_entries(array, index, n_nodes: int, what: str):
    """The entries *index* along the first axis of a per-node array over *n_nodes* nodes. An array whose first axis has another length raises, naming it as *what*."""
    if not getattr(array, "shape", ()) or array.shape[0] != n_nodes:
        raise ValueError(
            f"{what} has shape {tuple(getattr(array, 'shape', ()))} on a network of {n_nodes} nodes, so a node selection cannot restrict it."
        )
    return array[index]


class NodeSelectedStore:
    """A companion store read through a node selection: every array comes back for the kept nodes only.

    Stands in for the store a network's source attached (:class:`LazyArrayStore`) once the network's ``node_selection`` is applied, and answers the same calls, so nothing that reads the companion sees a dropped node. An edge matrix and its edge-parameter matrices lose the dropped rows and columns (:func:`select_edge_nodes`), a ``nodes/<name>`` dataset or an array the sidecar declares on its ``node_template`` loses the dropped entries (:func:`select_node_entries`), an array it declares as a network parameter, such as a vocabulary, is served whole (:func:`declared_arrays`), and :meth:`info` reports the selected shape beside the bytes the stored array costs to read. Any other dataset raises, since nothing says whether it runs over the nodes. An edge matrix is read and cut once and then kept, as the store it stands in for keeps what it reads.

    Args:
        store: The store to read from; its own selection, if it is one of these, is applied first.
        index: Positions of the kept nodes among the store's nodes, ascending.
        n_nodes: How many nodes the store's arrays run over.
    """

    def __init__(self, store, index, n_nodes: int):
        self._inner = store
        self._index = np.asarray(index, dtype=int)
        self._n_nodes = int(n_nodes)
        self._cut: dict[str, Any] = {}
        self._cut_params: dict[str, dict[str, Any]] = {}

    @property
    def _path(self) -> Path:
        return self._inner._path

    @property
    def _meta(self) -> dict:
        return self._inner._meta

    @property
    def _loaded(self) -> bool:
        return self._inner._loaded

    @property
    def names(self) -> list[str]:
        """The edge matrices the companion carries, without reading a value."""
        return self._inner.names

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, *exc):
        return self._inner.__exit__(*exc)

    def __contains__(self, key: str) -> bool:
        return key in self._inner

    def holds(self, path: str) -> bool:
        """Whether the companion holds an array at *path*, as the store it stands in for answers."""
        return self._inner.holds(path)

    def _scope(self, key: str) -> str | None:
        """``"node"`` or ``"network"`` for an array the sidecar declares (:func:`declared_arrays`), ``None`` for one it does not."""
        return declared_arrays(self._meta).get(key, (None,))[0]

    def __getitem__(self, key: str):
        """One edge matrix on the kept nodes, in its stored format."""
        if key not in self._cut:
            self._cut[key] = select_edge_nodes(self._inner[key], self._index, self._n_nodes, self._what(f"edges/{key}"))
        return self._cut[key]

    def edge_params_of(self, key: str) -> dict:
        """The edge-parameter matrices stored beside one edge matrix, on the kept nodes."""
        if key not in self._cut_params:
            self._cut_params[key] = {
                name: select_edge_nodes(matrix, self._index, self._n_nodes, self._what(f"edges/{key}/edge_parameters/{name}"))
                for name, matrix in self._inner.edge_params_of(key).items()
            }
        return self._cut_params[key]

    @property
    def arrays(self) -> Mapping:
        """Edge matrices on the kept nodes as a read-per-key mapping."""
        return _LazyView(lambda: self.names, self.__getitem__)

    @property
    def edge_params(self) -> Mapping:
        """Edge parameters on the kept nodes as a read-per-key mapping, keyed like :attr:`arrays`."""
        return _LazyView(lambda: self.names, self.edge_params_of)

    def info(self, key: str) -> ArrayInfo:
        """Shape, dtype and format of one array as this store serves it: the stored header with every node axis at the kept count."""
        stored = self._inner.info(key)
        node_axes = len(stored.shape) if stored.path.startswith("edges/") else int(self._scope(stored.path) != "network")
        shape = tuple(
            len(self._index) if axis < node_axes and side == self._n_nodes else side for axis, side in enumerate(stored.shape)
        )
        return ArrayInfo(stored.path, shape, stored.dtype, stored.format, stored.nbytes)

    def dataset_keys(self, prefix: str = "") -> list[str]:
        """Dataset paths under ``prefix``, as the companion lists them."""
        return self._inner.dataset_keys(prefix)

    def read_dataset(self, key: str):
        """A ``nodes/<name>`` dataset, or an array the sidecar declares on its ``node_template``, for the kept nodes, and an array it declares as a network parameter whole. A dataset the companion holds at any other path raises ``ValueError``, since nothing says whether it runs over the nodes; one it does not hold raises ``KeyError`` as on the store itself."""
        stored = self._inner.read_dataset(key)
        scope = self._scope(key)
        if scope == "network":
            return stored
        if not key.startswith("nodes/") and scope != "node":
            raise ValueError(
                f"{self._what(key)} is not a per-node dataset, so a node selection cannot say what is left of it."
            )
        return select_node_entries(stored, self._index, self._n_nodes, self._what(key))

    def _what(self, key: str) -> str:
        """How an error names one stored array: its path and the companion that holds it."""
        return f"`{key}` in {Path(self._path).name}"


def companion_name(store) -> str:
    """The file name of the companion *store* reads, for an error to name."""
    return getattr(getattr(store, "_path", None), "name", "its companion")


def unheld_weight(name, store) -> KeyError:
    """The error for a weight the sidecar declares as *name* and the companion *store* does not hold, which `matrix` raises rather than serve zeros and `save` rather than write a network without it."""
    return KeyError(f"The sidecar declares the layer {name!r}, and {companion_name(store)} does not hold it.")


def read_held(store, name):
    """The layer *name* from the companion *store*, which holds it.

    A layer the companion holds and cannot read, such as a group without its ``data``, raises ``OSError`` naming the layer and the companion, chained to the reader's error. h5py raises a ``KeyError`` for it, which a caller that takes a ``KeyError`` for an absent layer would read as one.
    """
    try:
        return store[name]
    except KeyError as exc:
        raise OSError(f"{companion_name(store)} holds the layer {name!r}, and it cannot be read: {exc}") from exc

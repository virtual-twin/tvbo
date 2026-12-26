"""The array file formats tvbo reads, one store class each, and `read_array`, the one function every matrix read in tvbo takes.

A store answers `keys(prefix)`, `info(key)` and `attrs(key)` from the file's header and reads values only in `read(key)`, every value through `matrix_io.read_dataset_values`, the seam `tests/test_array_source.py` counts, and a network's CSV companion's through `matrix_io.read_csv_array`. `with store:` holds the file open across reads. A single-array format (NumPy `.npy`, delimited text) has no keys of its own: it holds the one array the caller names, under whatever key the caller asks for. Edge matrices are receiver-row, dims `(target, source)`: `W[i, j]` is the weight of the edge `j -> i`, the convention TVB, tvboptim and every tvbo backend reduce with.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from scipy import sparse

from tvbo.specify.records import slot_of
from tvbo.specify.sources import matrix_io
from tvbo.specify.sources.matrix_io import ArrayInfo

CANONICAL_EDGE_DIMS = ("target", "source")
"""The dims of every edge matrix a Network holds: row = receiving node, column = sending node."""

TEXT_DELIMITERS = {".csv": ",", ".tsv": "\t", ".txt": None}
"""The delimiter a text suffix means; ``None`` is any run of whitespace."""

TABLE_SUFFIXES = (".xlsx", ".csv", ".tsv")
"""The file types read as a table with a header row (`SpreadsheetStore`, `read_table`): an Excel workbook, one table per sheet, and a delimited text file holding one table."""

SYMMETRY_RTOL = 1e-9


class _Store:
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


class GroupStore(_Store):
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


class MatStore(_Store):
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


def mat_store(path, **options) -> _Store:
    """The store for a ``.mat`` file: v7.3 is HDF5 and reads through h5py, v5 through scipy."""
    with open(path, "rb") as f:
        header = f.read(128)
    return MatH5Store(path, **options) if b"MATLAB 7.3" in header else MatStore(path, **options)


class NpyStore(_Store):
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


class NpzStore(_Store):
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


class TextStore(_Store):
    """One delimited text matrix, the one `np.loadtxt` a matrix is read with; the delimiter follows the suffix (`TEXT_DELIMITERS`) unless one is declared.

    The source may be an open binary file instead of a path (a member of a zip archive); the delimiter is then whitespace unless declared, since a file object has no suffix.
    """

    single = True

    def __init__(self, path, *, mode: str = "r", delimiter: str | None = None):
        super().__init__(path, mode=mode)
        if delimiter is None and isinstance(self.path, Path):
            delimiter = TEXT_DELIMITERS.get(self.path.suffix.lower())
        self.delimiter = delimiter

    def read(self, key: str):
        """The file's one matrix."""
        return matrix_io.read_dataset_values(np.loadtxt(self.path, delimiter=self.delimiter))


class SpreadsheetStore(_Store):
    """A table file with a header row (`TABLE_SUFFIXES`), read through pandas: an Excel workbook holds one table per sheet and is opened once for as long as a ``with`` block holds it, a delimited text file holds one table, split by what its suffix means (`TEXT_DELIMITERS`)."""

    def _open_handle(self):
        import pandas as pd

        return pd.ExcelFile(self.path) if self.path.suffix.lower() == ".xlsx" else None

    def table(self, sheet: str | None = None, cell_range: str | None = None):
        """The table as a DataFrame whose column labels are its header row, as text, and whose index is the row number a refusal names: the header is row 1, or, with *cell_range*, the sheet's row of its header, and each row pandas reads below it adds one (a workbook's blank rows are read; pandas skips a text file's blank lines, so there the numbers count the lines it keeps). The table is the workbook's sheet *sheet*, or the text file's one table, which takes no sheet, or with *cell_range*, an A1 range such as ``C3:I34``, that block of the sheet, its first row the header (`_sheet_block`).

        Refused: a sheet the workbook does not have (``KeyError`` naming the sheets it has), a header that repeats, which pandas would rename, and a range given for a text file.
        """
        import functools

        import pandas as pd

        where = self.path.name + (f", sheet {sheet!r}" if sheet is not None else "")
        with self.open() as book:
            if book is None:
                if sheet is not None:
                    raise ValueError(f"{self.path} is a delimited text file holding one table, so it has no sheet {sheet!r}.")
                if cell_range is not None:
                    raise ValueError(
                        f"{self.path} is a delimited text file holding one table, so it takes no `range`, which picks a block of a workbook sheet."
                    )
                read = functools.partial(pd.read_csv, self.path, sep=TEXT_DELIMITERS[self.path.suffix.lower()])
            elif sheet not in book.sheet_names:
                raise KeyError(f"{self.path} holds no sheet {sheet!r}; its sheets are {book.sheet_names}.")
            elif cell_range is not None:
                return _sheet_block(book, sheet, str(cell_range), where)
            else:
                read = functools.partial(book.parse, sheet)
            _refuse_repeated_header(read(header=None, nrows=1).iloc[0], where)
            frame = read().rename(columns=str)
            frame.index = pd.RangeIndex(2, 2 + len(frame))
            return frame


def _refuse_repeated_header(header, where: str):
    """Refuse a header row *header* that repeats a label, which pandas would rename; blank cells are no label."""
    import pandas as pd

    labels = [str(h) for h in header if not pd.isna(h)]
    repeated = next((h for i, h in enumerate(labels) if h in labels[:i]), None)
    if repeated is not None:
        raise ValueError(f"{where} repeats the header {repeated!r}, so a column cannot be named by it.")


def _sheet_block(book, sheet: str, cell_range: str, where: str):
    """The block *cell_range* of the workbook *book*'s sheet *sheet* (`SpreadsheetStore.table`), read as pandas reads it with ``skiprows``, ``nrows`` and ``usecols``, its first row the header, indexed by its rows' numbers on the sheet; a blank row inside it is read.

    Refused, naming the range: one that is not an A1 range of a header row over one or more rows, and one that does not start and end at cells of its table: a header row, a last row or a last column holding no cell of the block.
    """
    import pandas as pd
    from openpyxl.utils.cell import get_column_letter, range_boundaries

    try:
        c0, r0, c1, r1 = range_boundaries(cell_range)
        block = None not in (c0, r0, c1, r1) and c1 >= c0 and r1 > r0
    except ValueError:
        block = False
    if not block:
        raise ValueError(
            f"{where}: range {cell_range!r} is not an A1 range of a header row and the rows below it, such as 'C3:I34'."
        )

    def unread(edge: str, fix: str) -> ValueError:
        return ValueError(f"{where}: range {cell_range!r} {edge}, which holds no cell of it; {fix}.")

    header = book.parse(sheet, header=None, skiprows=r0 - 1, nrows=1).iloc[:1, c0 - 1 : c1]
    if header.isna().all(axis=None):
        raise unread(f"starts in row {r0}", "start it at its table's header row")
    _refuse_repeated_header(header.iloc[0], where)
    last_column = unread(f"ends in column {get_column_letter(c1)}", "end it at its table's last column")
    try:
        frame = book.parse(sheet, skiprows=r0 - 1, nrows=r1 - r0, usecols=list(range(c0 - 1, c1))).rename(columns=str)
    except pd.errors.ParserError as error:
        raise last_column from error
    if frame.columns[-1].startswith("Unnamed: ") and frame.iloc[:, -1].isna().all():
        raise last_column
    if len(frame) < r1 - r0 or frame.iloc[-1].isna().all():
        raise unread(f"ends in row {r1}", "end it at its table's last row")
    frame.index = pd.RangeIndex(r0 + 1, r1 + 1)
    return frame


def _text(value) -> str:
    """A declared value as text, an enum member by its value."""
    return str(getattr(value, "value", value))


def _cells(series, dtype, what: str):
    """The column *series* as the array holds it: real numbers, or text when *dtype* is ``str``, a blank cell missing either way. Any other cell is refused by its column, its row on the sheet (`SpreadsheetStore.table`), its kind and its value, so a stray text or date cell never turns a column of numbers into something else, and no number is stored as text."""
    import datetime
    import numbers

    import pandas as pd

    text = dtype == "str"
    if not text and series.dtype.kind in "biuf":
        return series
    for row, value in series.items():
        if pd.isna(value) or isinstance(value, str if text else numbers.Real):
            continue
        kind = (
            "text"
            if isinstance(value, str)
            else "a number"
            if isinstance(value, numbers.Real)
            else "a datetime"
            if isinstance(value, (datetime.date, datetime.time))
            else f"a {type(value).__name__}"
        )
        raise ValueError(
            f"{what}: column {series.name!r} holds {kind} at row {row} ({value!r}); "
            + (
                "an array declared `dtype: str` holds text cells only, so nothing else is turned into text."
                if text
                else "an array holds real numbers unless it declares `dtype: str`, so no cell is guessed into one kind or the other."
            )
        )
    return series if text or series.dtype != object else series.astype(float)


def _label_column(series, dim: str, what: str):
    """Refuse the column *series* as the labels of *dim*, naming it, where it has a blank cell, mixes numbers with text, or holds numbers as text, which would sort as text (``'10'`` before ``'9'``) and never equal a number."""
    import pandas as pd

    column = series.name
    blank = series.isna()
    if blank.any():
        raise ValueError(f"{what}: column {column!r} is blank at row {blank.idxmax()}, so it cannot index {dim!r}.")
    text = series.map(lambda v: isinstance(v, str))
    if text.any() and not text.all():
        raise ValueError(
            f"{what}: column {column!r} mixes numbers with text (row {(~text).idxmax()} holds {series[(~text).idxmax()]!r}), so its values cannot label {dim!r} in one order."
        )
    numeric = pd.to_numeric(series, errors="coerce").notna()
    if text.all() and numeric.any():
        raise ValueError(
            f"{what}: column {column!r} holds numbers as text (row {numeric.idxmax()} holds {series[numeric.idxmax()]!r}), which would sort as text, so it cannot index {dim!r}."
        )


def _refuse_repeats(frame, columns: list, what: str) -> None:
    """Refuse rows of *frame* that repeat a combination of the values of *columns*, which cannot then tell them apart, naming the columns, the combination and the first row that repeats it."""
    repeated = frame.duplicated(subset=columns)
    if repeated.any():
        row = repeated.idxmax()
        raise ValueError(
            f"{what}: rows repeat a value of {columns}, {frame.loc[row, columns].tolist()} again at row {row}, so it cannot index them."
        )


def _indexed(frame, keys: dict, what: str):
    """*frame* indexed by the columns *keys* names, ``{dim: column}``, its index levels named by the dims and sorted. Refused, naming the column: one that cannot label its dim (`_label_column`), and rows repeating a combination (`_refuse_repeats`)."""
    for dim, column in keys.items():
        _label_column(frame[column], dim, what)
    _refuse_repeats(frame, list(keys.values()), what)
    table = frame.set_index(list(keys.values())).sort_index()
    table.index = table.index.set_names(list(keys))
    return table


def _where(sheet: str | None, cell_range: str | None) -> str:
    """The table a ``sheet`` and ``range`` pick, in words, such as ``sheet 'Figure 3', range 'C3:E6'``; empty for a text file's one table."""
    return ", ".join(f"{slot} {value!r}" for slot, value in (("sheet", sheet), ("range", cell_range)) if value is not None)


def table_array(read, variable, what: str) -> xr.DataArray:
    """One array of a table file, as the mapping *variable* (`TableVariable`) declares it, never under dims taken from its shape; *read* gives the table a ``sheet`` and ``range`` pick (`SpreadsheetStore.table`), and *what* names the variable in a refusal.

    Each dim is labelled as its ``index`` entry says: by the values of a ``column`` under another header, ``positional``, by the integers 0 to n - 1, by ``labels`` given by position, the labels a reference carries (:func:`tvbo.run.analysis.table_import.convert_table`), or, where the entry names a ``sheet`` or ``range``, by position with the values of that table's ``column``, the variable's own sheet where it names a range alone, each value once (`_label_column`, `_refuse_repeats`), with the ``unit`` of its labels; a dim without an entry is indexed by the column whose header it spells, where there is one, and unlabelled otherwise. A dim indexed by a column takes that column's distinct values, sorted (`_indexed`). With ``column``, that column is the array: indexed by the columns every dim is indexed by, laid out on the grid of their values with NaN where a combination is absent, or, with one dim indexed by no column, row by row. Without it the whole table is the array, two dims: the rows, indexed by a column when the first dim is, then the remaining columns, labelled by their headers or by position. A column whose header is blank is refused, except within a ``range`` whose columns are labelled by position, where only the first column needs a header and every column holds a cell, as a panel with one header over many columns has. Its cells are numbers, or text with ``dtype: str`` (`_cells`).
    """
    column, dtype = variable.get("column"), variable.get("dtype")
    frame = read(variable.get("sheet"), variable.get("range"))
    dims = [str(d) for d in variable.get("dims") or ()]
    index = {str(dim): dict(spec or {}) for dim, spec in (variable.get("index") or {}).items()}
    stray = next((dim for dim in index if dim not in dims), None)
    if stray is not None:
        raise ValueError(f"{what}: `index` indexes {stray!r}, which is not among its dims {dims}.")
    if dtype not in (None, "str"):
        raise ValueError(f"{what}: `dtype` takes `str` or nothing, for an array of text or of numbers; got {dtype!r}.")
    keys, positional = {}, set()
    labelled = {dim: np.asarray(by["labels"]) for dim, by in index.items() if by.get("labels") is not None}
    origin = dict.fromkeys(labelled, "a reference")
    for dim in dims:
        by = index.get(dim, {})
        elsewhere = by.get("sheet") is not None or by.get("range") is not None
        ways = [
            way
            for way, given in (
                ("a column", by.get("column") is not None and not elsewhere),
                ("a column of another table", elsewhere),
                ("its position", by.get("positional")),
                ("a reference's labels", dim in labelled),
            )
            if given
        ]
        if len(ways) > 1:
            raise ValueError(
                f"{what}: dim {dim!r} is labelled by {' and '.join(ways)}; it is labelled by one of a column, a column of another table, its position or a reference's labels."
            )
        if elsewhere:
            picked = (by.get("sheet") or variable.get("sheet"), by.get("range"))
            where = _where(*picked)
            if by.get("column") is None:
                raise ValueError(f"{what}: `index` of {dim!r} names {where} and no `column` of it whose values label {dim!r}.")
            labels, label_column = read(*picked), _text(by["column"])
            if label_column not in labels.columns:
                raise KeyError(
                    f"{what}: {where} holds no column {label_column!r} to label {dim!r}; its columns are {list(labels.columns)}."
                )
            _label_column(labels[label_column], dim, f"{what}, `index` of {dim!r} on {where}")
            _refuse_repeats(labels, [label_column], f"{what}, `index` of {dim!r} on {where}")
            labelled[dim], origin[dim] = labels[label_column].to_numpy(), f"column {label_column!r} of {where}"
        if by.get("positional") or dim in labelled:
            positional.add(dim)
        elif by.get("column") is not None:
            keys[dim] = _text(by["column"])
            if keys[dim] not in frame.columns:
                raise KeyError(f"{what}: no column {keys[dim]!r} to index {dim!r}; its columns are {list(frame.columns)}.")
        elif dim in frame.columns:
            keys[dim] = dim

    if column is not None:
        if column not in frame.columns:
            raise KeyError(f"{what}: no column {column!r}; its columns are {list(frame.columns)}.")
        if not dims or column in keys.values() or not (len(keys) == len(dims) or (len(dims) == 1 and not keys)):
            raise ValueError(
                f"{what}: column {column!r} takes either one dim taken row by row (`dims: [sample]`) or the columns that index it (`dims: [G, w]`), never by itself; got {dims}."
            )
        frame = frame.assign(**{column: _cells(frame[column], dtype, what)})
        if keys:
            da = xr.DataArray.from_series(_indexed(frame, keys, what)[column])
        else:
            da = xr.DataArray(frame[column].to_numpy(), dims=dims)
    else:
        if len(dims) != 2 or dims[1] in keys:
            raise ValueError(
                f"{what}: a whole table takes two dims, its rows and then its columns, which are labelled by its headers or by position, never by a column; got {dims}."
            )
        columns = [c for c in frame.columns if c != keys.get(dims[0])]
        unnamed = next((c for c in columns if c.startswith("Unnamed: ")), None)
        if unnamed is not None and (variable.get("range") is None or dims[1] not in positional):
            raise ValueError(
                f"{what}: the columns label {dims[1]!r} by their headers, and column {unnamed!r} has none, a blank header or the one pandas writes for its index; read the other columns one by one."
            )
        stray = next((c for c in columns if c.startswith("Unnamed: ") and (c == columns[0] or frame[c].isna().all())), None)
        if stray is not None:
            raise ValueError(
                f"{what}: column {stray!r} has no header and {'comes first' if stray == columns[0] else 'holds no cell'}, so it is the column pandas writes for its index or a spacer, not one of the {dims[1]!r} a block labels by position after a first column with a header."
            )
        frame = frame.assign(**{c: _cells(frame[c], dtype, what) for c in columns})
        table = _indexed(frame, {dims[0]: keys[dims[0]]}, what) if dims[0] in keys else frame
        labels = np.arange(len(columns)) if dims[1] in positional else np.array(columns, dtype=str)
        da = xr.DataArray(table[columns].to_numpy(), dims=dims, coords={dims[1]: labels})
        if dims[0] in keys:
            da = da.assign_coords({dims[0]: table.index.to_numpy()})
    da = da.assign_coords({dim: np.arange(da.sizes[dim]) for dim in positional if dim not in da.coords})
    for dim, labels in labelled.items():
        if len(labels) != da.sizes[dim]:
            raise ValueError(
                f"{what}: `index` labels {dim!r} with the {len(labels)} labels of {origin[dim]}, and the table holds {da.sizes[dim]} along it."
            )
    da = da.assign_coords(labelled)
    for dim, by in index.items():
        if by.get("unit") is not None:
            if dim not in da.coords:
                raise ValueError(
                    f"{what}: `index` gives {dim!r} a unit, and nothing labels it; index it by a column or by position."
                )
            da[dim].attrs["units"] = _text(by["unit"])
    return da.assign_attrs(_FillValue="") if dtype == "str" else da


def import_table(path, variables) -> xr.Dataset:
    """The arrays *variables* declare in the table file *path*, as one Dataset: the importer the ``table`` format registers (`tvbo.generate.formats.builtin`), and what an analysis's ``table`` converts.

    Each variable is a mapping (`TableVariable`): its ``name``, unique among them, the ``sheet`` it is on (a workbook's; a text file has none) and the ``range`` of it holding its table, if the table does not start in cell A1, the ``column`` it is (absent for the whole sheet), its ``dims``, ``index`` and ``dtype`` (`table_array`) and, as the array's attributes, its ``unit`` (as ``units``), ``description`` and ``locus``. A text array carries ``_FillValue: ""``, so a blank cell is written to the container as the empty string and read back missing. Variables that share a dim name must agree on its length, its labels, an unlabelled one included, and their unit: one container holds one axis per name, so anything else is refused rather than padded or relabelled. A workbook is opened once and each sheet or range read once, however many variables and labels are on it.
    """
    if not variables:
        raise ValueError(
            f"{path}: a table converts by a declared mapping of its sheets and columns to named arrays, and none is given; declare it as the `table` of an analysis."
        )
    names = [str(var["name"]) for var in variables]
    repeated = next((name for i, name in enumerate(names) if name in names[:i]), None)
    if repeated is not None:
        raise ValueError(f"{path}: the mapping declares {repeated!r} twice, and each name is one array of the container.")
    store, arrays = SpreadsheetStore(path), {}
    read = cache(store.table)
    with store:
        for name, var in zip(names, variables, strict=True):
            what = ", ".join(
                part for part in (Path(path).name, _where(var.get("sheet"), var.get("range")), f"variable {name!r}") if part
            )
            attrs = {"units": var.get("unit"), "description": var.get("description"), "locus": var.get("locus")}
            arrays[name] = table_array(read, var, what).assign_attrs({k: _text(v) for k, v in attrs.items() if v is not None})
    axes: dict = {}
    for name, da in arrays.items():
        for dim in da.dims:
            labelled = dim in da.coords
            axis = (
                da.sizes[dim],
                tuple(da[dim].values.tolist()) if labelled else None,
                da[dim].attrs.get("units") if labelled else None,
            )
            first, held = axes.setdefault(dim, (name, axis))
            if held != axis:
                raise ValueError(
                    f"{path}: variables {first!r} and {name!r} share the dim {dim!r} with different lengths, labels or units, and one container holds one axis per dim name; name their dims apart."
                )
    return xr.Dataset(arrays)


class CsvCompanionStore(_Store):
    """A network's companion of one file per array, each named on the sidecar's record of what it holds (`matrix_io.csv_links`): a space-separated CSV (`matrix_io.write_csv_array`), for which the link also gives the dtype, format and shape the file does not record, or for a dense node-by-node layer a CIFTI-2 parcellated connectivity file (`matrix_io.write_pconn`), which records its own and is read onto the sidecar's node labels (`matrix_io.read_pconn`). What it holds comes from those links, and a header answer from them and, where a CSV's link states no shape, the file's line and field counts, no value parsed.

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
        self.edges = {matrix_io.edge_name(e): e for e in matrix_io.template_edges(meta.get("edges"))}

    @cached_property
    def links(self) -> dict:
        """``{array path: link}``: the sidecar's links, or the link of the one matrix a CSV companion no record names holds."""
        if self.files:
            return self.files
        name, edge = next(iter(self.edges.items()), ("weight", {}))
        return {f"edges/{name}": {"path": self.path, "dtype": edge.get("dtype")}}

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
        if matrix_io.is_pconn(str(link["path"])):
            shape, dtype = matrix_io.pconn_info(link["path"])
            return ArrayInfo(key, shape, dtype, fmt, int(np.prod(shape)) * dtype.itemsize)
        if fmt in ("csr", "coo"):
            lines, _ = matrix_io._lines_and_fields(link["path"])
            return ArrayInfo(key, self._sparse_shape(key), dtype, fmt, lines * dtype.itemsize)
        shape = matrix_io.parse_shape(link.get("shape")) or matrix_io._lines_and_fields(link["path"])
        return ArrayInfo(
            key, tuple(shape), dtype, fmt if key.startswith("edges/") else "dataset", int(np.prod(shape)) * dtype.itemsize
        )

    def read(self, key: str):
        """The array from the file holding it: a CSV's at the dtype, format and shape its link gives, a CIFTI-2 file's on the sidecar's node labels; ``OSError`` when that file cannot be read."""
        coordinates = self._coordinates(key)
        if coordinates is not None:
            return coordinates
        link = self._link(key)
        if matrix_io.is_pconn(str(link["path"])):
            return matrix_io.read_pconn(link["path"], self.labels)
        fmt = link.get("format")
        shape = self._sparse_shape(key) if fmt in ("csr", "coo") else matrix_io.parse_shape(link.get("shape"))
        return matrix_io.read_csv_array(link["path"], shape, link.get("dtype"), fmt)


def open_store(source, *, format: str | None = None, **options) -> _Store:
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

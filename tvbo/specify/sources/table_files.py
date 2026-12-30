"""Reads text tables and spreadsheets: labelled rows and columns, a block of a sheet, a table as an array."""

from __future__ import annotations

from functools import cache, partial
from pathlib import Path

import numpy as np
import xarray as xr

from tvbo.specify.sources import matrix_io
from tvbo.specify.sources.array_stores import ArrayStore, NpzStore

TEXT_DELIMITERS = {".csv": ",", ".tsv": "\t", ".txt": None}
"""The delimiter a text suffix means; ``None`` is any run of whitespace."""


TABLE_SUFFIXES = (".xlsx", ".csv", ".tsv")
"""The file types read as a table with a header row (`SpreadsheetStore`, `read_table`): an Excel workbook, one table per sheet, and a delimited text file holding one table."""


class TextStore(ArrayStore):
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


class SpreadsheetStore(ArrayStore):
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


def _refuse_stray_index(index, dims: list, what: str) -> None:
    """Refuse an ``index`` entry of a dim that is not among *dims*."""
    stray = next((dim for dim in index if dim not in dims), None)
    if stray is not None:
        raise ValueError(f"{what}: `index` indexes {stray!r}, which is not among its dims {dims}.")


def _labelled(da: xr.DataArray, labels: dict, origin: dict, index: dict, what: str) -> xr.DataArray:
    """*da* with each dim of *labels* labelled by position with its values, which *origin* names, and the ``unit`` an *index* entry gives on the labels of its dim."""
    for dim, values in labels.items():
        if values.shape != (da.sizes[dim],):
            raise ValueError(
                f"{what}: `index` labels {dim!r} with the {len(values)} labels of {origin[dim]}, and the table holds {da.sizes[dim]} along it."
            )
    da = da.assign_coords(labels)
    for dim, by in index.items():
        if by.get("unit") is not None:
            if dim not in da.coords:
                raise ValueError(
                    f"{what}: `index` gives {dim!r} a unit, and nothing labels it; index it by a column or by position."
                )
            da[dim].attrs["units"] = _text(by["unit"])
    return da


def table_array(read, variable, what: str) -> xr.DataArray:
    """One array of a table file, as the mapping *variable* (`TableVariable`) declares it, never under dims taken from its shape; *read* gives the table a ``sheet`` and ``range`` pick (`SpreadsheetStore.table`), and *what* names the variable in a refusal.

    Each dim is labelled as its ``index`` entry says: by the values of a ``column`` under another header, ``positional``, by the integers 0 to n - 1, by ``labels`` given by position, the labels a reference carries (:func:`tvbo.run.analysis.table_import.convert_table`), or, where the entry names a ``sheet`` or ``range``, by position with the values of that table's ``column``, the variable's own sheet where it names a range alone, each value once (`_label_column`, `_refuse_repeats`), with the ``unit`` of its labels; a dim without an entry is indexed by the column whose header it spells, where there is one, and unlabelled otherwise. A dim indexed by a column takes that column's distinct values, sorted (`_indexed`). With ``column``, that column is the array: indexed by the columns every dim is indexed by, laid out on the grid of their values with NaN where a combination is absent, or, with one dim indexed by no column, row by row. Without it the whole table is the array, two dims: the rows, indexed by a column when the first dim is, then the remaining columns, labelled by their headers or by position. A column whose header is blank is refused, except within a ``range`` whose columns are labelled by position, where only the first column needs a header and every column holds a cell, as a panel with one header over many columns has. Its cells are numbers, or text with ``dtype: str`` (`_cells`).
    """
    column, dtype = variable.get("column"), variable.get("dtype")
    frame = read(variable.get("sheet"), variable.get("range"))
    dims = [str(d) for d in variable.get("dims") or ()]
    index = {str(dim): dict(spec or {}) for dim, spec in (variable.get("index") or {}).items()}
    _refuse_stray_index(index, dims, what)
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
    da = _labelled(da, labelled, origin, index, what)
    return da.assign_attrs(_FillValue="") if dtype == "str" else da


def _declared_names(path, variables) -> list[str]:
    """The names of the arrays *variables* declare in the file *path*, refused where none is declared or one is declared twice."""
    if not variables:
        raise ValueError(
            f"{path}: a table converts by a declared mapping of its sheets and columns to named arrays, and none is given; declare it as the `table` of an analysis."
        )
    names = [str(var["name"]) for var in variables]
    repeated = next((name for i, name in enumerate(names) if name in names[:i]), None)
    if repeated is not None:
        raise ValueError(f"{path}: the mapping declares {repeated!r} twice, and each name is one array of the container.")
    return names


def _attrs(variable) -> dict:
    """What the mapping *variable* states of its array beside the values."""
    attrs = {"units": variable.get("unit"), "description": variable.get("description"), "locus": variable.get("locus")}
    return {key: _text(value) for key, value in attrs.items() if value is not None}


def _one_container(path, arrays: dict) -> xr.Dataset:
    """*arrays* as one Dataset, refused where two of them share a dim name with different lengths, labels or units."""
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


def import_table(path, variables) -> xr.Dataset:
    """The arrays *variables* declare in the table file *path*, a workbook, a delimited text file or a NumPy archive (:func:`import_archive`), as one Dataset: the importer the ``table`` format registers (`tvbo.generate.formats.builtin`), and what an analysis's ``table`` converts.

    Each variable is a mapping (`TableVariable`): its ``name``, unique among them, the ``sheet`` it is on (a workbook's; a text file has none) and the ``range`` of it holding its table, if the table does not start in cell A1, the ``column`` it is (absent for the whole sheet), its ``dims``, ``index`` and ``dtype`` (`table_array`) and, as the array's attributes, its ``unit`` (as ``units``), ``description`` and ``locus``. A text array carries ``_FillValue: ""``, so a blank cell is written to the container as the empty string and read back missing. Variables that share a dim name must agree on its length, its labels, an unlabelled one included, and their unit: one container holds one axis per name, so anything else is refused rather than padded or relabelled. A workbook is opened once and each sheet or range read once, however many variables and labels are on it.
    """
    if Path(path).suffix.lower() == ".npz":
        return import_archive(path, variables)
    names = _declared_names(path, variables)
    store, arrays = SpreadsheetStore(path), {}
    read = cache(store.table)
    with store:
        for name, var in zip(names, variables, strict=True):
            what = ", ".join(
                part for part in (Path(path).name, _where(var.get("sheet"), var.get("range")), f"variable {name!r}") if part
            )
            arrays[name] = table_array(read, var, what).assign_attrs(_attrs(var))
    return _one_container(path, arrays)


def _stored(store: NpzStore, key: str) -> np.ndarray:
    """The array *key* of a NumPy archive, text stored as bytes decoded, so a label equals the name written as text."""
    values = np.asarray(store.read(key))
    return np.char.decode(values, "utf-8") if values.dtype.kind == "S" else values


def _archive_array(read, variable, what: str) -> xr.DataArray:
    """The array of a NumPy archive the mapping *variable* names by its ``sheet``, unchanged along its declared ``dims``, each labelled by another array of the archive (``index: {node: {sheet: labels}}``), by position or by a reference's labels; *read* gives the array of a name."""
    unread = next((slot for slot in ("column", "range", "dtype") if variable.get(slot) is not None), None)
    if unread is not None:
        raise ValueError(f"{what}: an array of a NumPy archive is read whole and at its own type, so it takes no `{unread}`.")
    if variable.get("sheet") is None:
        raise ValueError(f"{what}: `sheet` names the array of the archive to read, and it names none.")
    dims = [str(dim) for dim in variable.get("dims") or ()]
    index = {str(dim): dict(by or {}) for dim, by in (variable.get("index") or {}).items()}
    _refuse_stray_index(index, dims, what)
    values = read(str(variable["sheet"]))
    if values.ndim != len(dims):
        raise ValueError(f"{what}: the array has the shape {values.shape}, and its dims are {dims}.")
    da, labels, origin = xr.DataArray(values, dims=dims), {}, {}
    for dim, by in index.items():
        given = [way for way in ("sheet", "positional", "labels") if by.get(way) is not None and by[way] is not False]
        if len(given) != 1 or by.get("column") is not None or by.get("range") is not None:
            raise ValueError(
                f"{what}: `index` labels {dim!r} by one of another array of the archive (`sheet`), its position (`positional`) or a reference's `labels`."
            )
        if given == ["sheet"]:
            labels[dim], origin[dim] = read(str(by["sheet"])), f"array {by['sheet']!r}"
            if len(np.unique(labels[dim])) != labels[dim].size:
                raise ValueError(f"{what}: {origin[dim]} repeats a label, so it cannot label {dim!r}.")
        elif given == ["labels"]:
            labels[dim], origin[dim] = np.asarray(by["labels"]), "a reference"
        else:
            labels[dim], origin[dim] = np.arange(da.sizes[dim]), "its position"
    return _labelled(da, labels, origin, index, what)


def import_archive(path, variables) -> xr.Dataset:
    """The arrays *variables* declare in the NumPy archive (``.npz``) *path*, as one Dataset, as :func:`import_table` reads them from a table file.

    Each variable is a mapping (`TableVariable`) whose ``sheet`` is the archive's name of the array (`_archive_array`).
    """
    names = _declared_names(path, variables)
    with NpzStore(path) as store:
        read = cache(partial(_stored, store))
        arrays = {
            name: _archive_array(read, var, f"{Path(path).name}, variable {name!r}").assign_attrs(_attrs(var))
            for name, var in zip(names, variables, strict=True)
        }
    return _one_container(path, arrays)

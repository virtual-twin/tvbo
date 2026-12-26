"""A table that sits below other cells of its sheet, read by an A1 `range` whose first row is its header (`TableVariable.range`).

A sheet that stacks panels under title rows holds several tables, each starting at its own header row and column; a range picks one, read as pandas reads that block, with refusals naming the sheet's own row numbers, and a range that does not start and end at cells of its table, or is given for a delimited text file, is refused; a column without a header is read only as part of a block labelled by position.
"""

import re

import numpy as np
import openpyxl
import pandas as pd
import pytest

from tvbo.run.analysis.table_import import convert_table
from tvbo.run.study_manifest import _analysis_fingerprint
from tvbo.specify.datamodel import Analysis
from tvbo.specify.sources.array_formats import import_table

PANEL_B = {"C": ["scale", 0.0, 0.5, 1.5], "D": ["median", -0.9, 0.1, 0.9], "E": ["lower", -0.95, 0.0, 0.85]}
PANEL_C = {"D": ["scale = 0", 1.0, 2.0], "E": ["scale = 1.5", 3.0, "n.s."]}
PANEL_E = {"D": ["Time slice", 1, 2], "E": ["cos(theta)", 0.5, 0.25], "F": [None, 0.75, 0.125], "G": [None, 1.0, 0.0625]}


def _place(ws, panel, header_row):
    for column, cells in panel.items():
        for offset, value in enumerate(cells):
            ws[f"{column}{header_row + offset}"] = value


@pytest.fixture
def stacked(tmp_path):
    """One sheet stacking three panels under title rows: panel b's header in row 3 over columns C:E, panel c's in row 9 over D:E with a text cell in row 11, and panel e's in row 14 over D:G with blank headers past its first two columns."""
    path = tmp_path / "Figures.xlsx"
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = "Figure 3"
    ws["A1"], ws["A8"], ws["A13"] = "Figure 3b", "Figure 3c", "Figure 3e"
    _place(ws, PANEL_B, 3)
    _place(ws, PANEL_C, 9)
    _place(ws, PANEL_E, 14)
    book.save(path)
    return path


def _convert(path, **variable):
    return import_table(path, [{"name": "x", "sheet": "Figure 3", **variable}])["x"]


def test_a_range_reads_the_table_below_its_title_rows_as_pandas_reads_that_block(stacked):
    median = _convert(stacked, range="C3:E6", column="median", dims=["scale"])
    block = pd.read_excel(stacked, sheet_name="Figure 3", header=2, nrows=3, usecols="C:E")
    np.testing.assert_array_equal(median.values, block["median"].to_numpy())
    np.testing.assert_array_equal(median.scale.values, [0.0, 0.5, 1.5])

    flat = _convert(stacked, range="D9:E10", column="scale = 0", dims=["sample"])
    np.testing.assert_array_equal(flat.values, [1.0])


def test_a_refused_cell_is_named_by_its_row_on_the_sheet(stacked):
    with pytest.raises(ValueError, match=r"column 'scale = 1.5' holds text at row 11 \('n.s.'\)"):
        _convert(stacked, range="D9:E11", column="scale = 1.5", dims=["sample"])


def test_a_block_whose_headers_are_blank_past_its_first_columns_reads_with_positional_columns(stacked):
    wave = _convert(
        stacked,
        range="D14:G16",
        dims=["time_slice", "node"],
        index={"time_slice": {"column": "Time slice"}, "node": {"positional": True}},
    )
    assert wave.dims == ("time_slice", "node") and list(wave.node.values) == [0, 1, 2]
    np.testing.assert_array_equal(wave.time_slice.values, [1, 2])
    np.testing.assert_array_equal(wave.values, [[0.5, 0.75, 1.0], [0.25, 0.125, 0.0625]])
    with pytest.raises(ValueError, match="has none"):
        _convert(stacked, range="D14:G16", dims=["time_slice", "node"], index={"time_slice": {"column": "Time slice"}})


def _sheet(path, cells):
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = "Figure 3"
    for ref, value in cells.items():
        ws[ref] = value
    book.save(path)
    return path


def test_a_block_reads_columns_that_only_its_lower_rows_reach(tmp_path):
    cells = {"A1": "Figure 3e", "B3": "t", "C3": "wave", "B4": 1, "C4": 0.1, "B5": 2, "C5": 0.4, "D5": 0.5, "E5": 0.6}
    wave = _convert(
        _sheet(tmp_path / "w.xlsx", cells),
        range="B3:E5",
        dims=["t", "node"],
        index={"t": {"column": "t"}, "node": {"positional": True}},
    )
    np.testing.assert_array_equal(wave.values, [[0.1, np.nan, np.nan], [0.4, 0.5, 0.6]])


def test_a_blank_row_inside_a_block_is_read_and_counted(tmp_path):
    path = _sheet(tmp_path / "g.xlsx", {"C3": "k", "D3": "v", "C4": 1, "D4": 5.0, "C6": 3, "D6": 7.0, "C7": 4, "D7": "n.s."})
    np.testing.assert_array_equal(_convert(path, range="C3:D6", column="v", dims=["sample"]).values, [5.0, np.nan, 7.0])
    with pytest.raises(ValueError, match=r"holds text at row 7"):
        _convert(path, range="C3:D7", column="v", dims=["sample"])


@pytest.mark.parametrize(
    ("cell_range", "refusal"),
    [
        ("C3:E40", "ends in row 40, which holds no cell of it; end it at its table's last row"),
        ("C3:E7", "ends in row 7, which holds no cell of it; end it at its table's last row"),
        ("C3:E8", "ends in row 8, which holds no cell of it; end it at its table's last row"),
        ("C3:K6", "ends in column K, which holds no cell of it; end it at its table's last column"),
        ("C3:F6", "ends in column F, which holds no cell of it; end it at its table's last column"),
        ("C30:E40", "starts in row 30, which holds no cell of it; start it at its table's header row"),
    ],
    ids=[
        "rows past the sheet",
        "last row blank across the sheet",
        "last row blank beside a title",
        "columns past the sheet",
        "last column blank",
        "header past the sheet",
    ],
)
def test_a_range_must_start_and_end_at_cells_of_its_table(stacked, cell_range, refusal):
    with pytest.raises(ValueError, match=re.escape(f"range {cell_range!r} {refusal}")):
        _convert(stacked, range=cell_range, column="median", dims=["scale"])


INDEXED = {"t": [1, 2], "n0": [0.5, 0.6], "n1": [0.7, 0.8]}
SPACED = {"C3": "t", "D3": "a", "F3": "b", "C4": 1, "D4": 0.1, "F4": 0.2, "C5": 2, "D5": 0.3, "F5": 0.4}


def _indexed_csv(path):
    pd.DataFrame(INDEXED).to_csv(path)
    return path


def _indexed_xlsx(path):
    pd.DataFrame(INDEXED).to_excel(path, sheet_name="Figure 3", startrow=2, startcol=2)
    return path


def _spaced_csv(path):
    path.write_text("t,a,,b\n1,0.1,,0.2\n2,0.3,,0.4\n")
    return path


@pytest.mark.parametrize(
    ("write", "name", "cell_range", "refusal"),
    [
        (_indexed_csv, "w.csv", None, "column 'Unnamed: 0' has none"),
        (_spaced_csv, "w.csv", None, "column 'Unnamed: 2' has none"),
        (_indexed_xlsx, "w.xlsx", "C3:F5", "has no header and comes first"),
        (lambda path: _sheet(path, SPACED), "w.xlsx", "C3:F5", "has no header and holds no cell"),
    ],
    ids=["pandas index", "spacer", "pandas index in a range", "spacer in a range"],
)
def test_a_headerless_column_that_is_not_part_of_a_positional_block_is_refused(tmp_path, write, name, cell_range, refusal):
    variable = {"name": "x", "dims": ["t", "node"], "index": {"t": {"column": "t"}, "node": {"positional": True}}}
    if cell_range is not None:
        variable.update(sheet="Figure 3", range=cell_range)
    with pytest.raises(ValueError, match=refusal):
        import_table(write(tmp_path / name), [variable])


@pytest.mark.parametrize("cell_range", ["C3", "C3:E3", "E3:C6", "3C:6E"])
def test_a_range_that_is_not_a_header_row_over_rows_is_refused(stacked, cell_range):
    with pytest.raises(ValueError, match="not an A1 range of a header row and the rows below it"):
        _convert(stacked, range=cell_range, column="median", dims=["scale"])


def test_a_range_on_a_delimited_text_file_is_refused(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("k,v\n1,2\n")
    with pytest.raises(ValueError, match="delimited text file.*`range`"):
        import_table(path, [{"name": "v", "range": "A1:B2", "column": "v", "dims": ["k"]}])


def test_the_range_is_part_of_the_declaration_and_reaches_the_importer(stacked, tmp_path):
    def analysis(cell_range):
        variable = {"name": "rho", "sheet": "Figure 3", "range": cell_range, "column": "median", "dims": ["scale"]}
        return Analysis(name="published", table={"source": stacked.name, "variables": [variable]})

    assert analysis("C3:E6").table.variables[0].range == "C3:E6"
    assert _analysis_fingerprint(analysis("C3:E6")) != _analysis_fingerprint(analysis("C3:E5"))
    ds = convert_table(analysis("C3:E5"), stacked.parent)
    np.testing.assert_array_equal(ds["rho"].values, [-0.9, 0.1])

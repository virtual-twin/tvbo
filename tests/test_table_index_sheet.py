"""A table dim labelled by the values of a column of another table (`TableIndex.sheet`, `TableIndex.range`).

A Source Data matrix often stands bare on its sheet, its frequencies and times listed on sheets of their own. Naming that sheet and its column labels the dim by position with the column's values, so a computed array on the same axis pairs with it by label, and a one-column variable lies on its own values. A range picks the block of a sheet holding that column, of the variable's own sheet where no sheet is named. A label column that cannot label the dim in one order, repeats a label, or holds another number of labels than the table holds along it, is refused by name.
"""

import numpy as np
import openpyxl
import pandas as pd
import pytest
import xarray as xr

from tvbo.run.analysis import analysis_io
from tvbo.specify.sources.array_formats import import_table
from tvbo.specify.datamodel import Analysis

MATRIX = np.arange(12.0).reshape(4, 3)
FREQUENCIES = [1.0, 2.0, 4.0, 8.0]
TIMES = [0.5, 1.5, 2.5]
SHEETS = {
    "Figure 5a": pd.DataFrame(MATRIX, columns=["0", "1", "2"]),
    "Figure 5a_freq_Hz": pd.DataFrame({"value": FREQUENCIES}),
    "Figure 5a_time_s": pd.DataFrame({"value": TIMES}),
    "short": pd.DataFrame({"value": FREQUENCIES[:3]}),
    "flawed": pd.DataFrame(
        {
            "blank": [1.0, None, 3.0, 4.0],
            "mixed": [1.0, "b", 3.0, 4.0],
            "texts": ["10", "9", "x", "y"],
            "repeated": [1.0, 2.0, 2.0, 4.0],
        }
    ),
}
FREQUENCY = {"sheet": "Figure 5a_freq_Hz", "column": "value", "unit": "Hz"}
SEGMENT = {"sheet": "Figure 5a_time_s", "column": "value"}


@pytest.fixture
def workbook(tmp_path):
    """A workbook holding a bare 4 by 3 matrix, its frequencies and segment times on sheets of their own, a shorter label sheet, a sheet of flawed label columns, and a sheet whose times stand below a title row in column B."""
    path = tmp_path / "SourceData.xlsx"
    with pd.ExcelWriter(path) as writer:
        for sheet, frame in SHEETS.items():
            frame.to_excel(writer, sheet_name=sheet, index=False)
    book = openpyxl.load_workbook(path)
    ws = book.create_sheet("stacked")
    ws["A1"], ws["B3"] = "Figure 5a times", "time"
    for row, value in enumerate(TIMES, start=4):
        ws[f"B{row}"] = value
    book.save(path)
    return path


def _matrix(**index):
    return {"name": "fig5a", "sheet": "Figure 5a", "dims": ["frequency", "segment"], "index": index}


def test_a_bare_matrix_takes_the_labels_its_label_sheets_list_in_their_order(workbook):
    da = import_table(workbook, [_matrix(frequency=FREQUENCY, segment=SEGMENT)])["fig5a"]
    np.testing.assert_array_equal(da.values, MATRIX)
    np.testing.assert_array_equal(da["frequency"].values, FREQUENCIES)
    np.testing.assert_array_equal(da["segment"].values, TIMES)
    assert da["frequency"].attrs["units"] == "Hz"


def test_a_one_column_variable_lies_on_its_own_values_beside_the_matrix_they_label(workbook):
    own = {
        "name": "frequencies",
        "sheet": "Figure 5a_freq_Hz",
        "column": "value",
        "dims": ["frequency"],
        "index": {"frequency": FREQUENCY},
    }
    ds = import_table(workbook, [_matrix(frequency=FREQUENCY, segment={"positional": True}), own])
    np.testing.assert_array_equal(ds["frequencies"]["frequency"].values, FREQUENCIES)
    np.testing.assert_array_equal(ds["frequencies"].values, FREQUENCIES)
    xr.testing.assert_identical(ds["frequencies"]["frequency"], ds["fig5a"]["frequency"])


def test_a_range_picks_the_block_of_the_named_sheet_holding_the_label_column(workbook):
    segment = {"sheet": "stacked", "range": "B3:B6", "column": "time"}
    da = import_table(workbook, [_matrix(frequency=FREQUENCY, segment=segment)])["fig5a"]
    np.testing.assert_array_equal(da["segment"].values, TIMES)


def test_a_range_without_a_sheet_is_a_block_of_the_variable_own_sheet(workbook):
    variable = {"name": "times", "sheet": "stacked", "range": "B3:B6", "column": "time", "dims": ["segment"]}
    da = import_table(workbook, [{**variable, "index": {"segment": {"range": "B3:B6", "column": "time"}}}])["times"]
    np.testing.assert_array_equal(da["segment"].values, TIMES)
    np.testing.assert_array_equal(da.values, TIMES)


def test_the_labels_convert_through_an_analysis_table(tmp_path, workbook):
    variable = _matrix(frequency=FREQUENCY, segment=SEGMENT)
    analysis = Analysis(name="source", table={"source": workbook.name, "variables": [variable]})
    path = analysis_io.run_analysis(analysis, tmp_path, source_dir=workbook.parent)
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        np.testing.assert_array_equal(ds["frequency"].values, FREQUENCIES)
        np.testing.assert_array_equal(ds["segment"].values, TIMES)


@pytest.mark.parametrize(
    ("frequency", "error", "message"),
    [
        (
            {"sheet": "Figure 5a_freq_Hz"},
            ValueError,
            r"`index` of 'frequency' names sheet 'Figure 5a_freq_Hz' and no `column` of it",
        ),
        ({**FREQUENCY, "positional": True}, ValueError, "labelled by a column of another table and its position"),
        ({"sheet": "Figure 5a_freq_Hz", "column": "Hz"}, KeyError, r"no column 'Hz' to label 'frequency'"),
        (
            {"sheet": "flawed", "column": "blank"},
            ValueError,
            r"column 'blank' is blank at row 3, so it cannot index 'frequency'",
        ),
        ({"sheet": "flawed", "column": "mixed"}, ValueError, r"column 'mixed' mixes numbers with text"),
        ({"sheet": "flawed", "column": "texts"}, ValueError, r"column 'texts' holds numbers as text"),
        (
            {"sheet": "flawed", "column": "repeated"},
            ValueError,
            r"`index` of 'frequency' on sheet 'flawed': rows repeat a value of \['repeated'\], \[2\] again at row 4",
        ),
        (
            {"sheet": "short", "column": "value"},
            ValueError,
            r"labels 'frequency' with the 3 labels of column 'value' of sheet 'short', and the table holds 4 along it",
        ),
        ({"sheet": "absent", "column": "value"}, KeyError, r"holds no sheet 'absent'"),
    ],
    ids=[
        "no-column",
        "beside-positional",
        "missing-column",
        "blank",
        "mixed",
        "numbers-as-text",
        "repeated",
        "other-length",
        "missing-sheet",
    ],
)
def test_a_label_column_that_cannot_label_the_dim_is_refused_by_name(workbook, frequency, error, message):
    with pytest.raises(error, match=message):
        import_table(workbook, [_matrix(frequency=frequency, segment={"positional": True})])

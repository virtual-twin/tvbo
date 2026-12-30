"""A table file the study did not compute, converted once into a tvbo result container by a declared mapping (`Analysis.table`).

A workbook's sheets and a delimited text file become named arrays under declared dims, equal element for element to what pandas reads; downstream analyses read the container with a plain `used: {analysis: ...}`; the file's digest enters the staleness digest; a mapping the table cannot satisfy, and a cell the array cannot hold, are refused by name.
"""

import functools
import hashlib
import threading
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import tvbo
from tvbo.generate import formats as export
from tvbo.run.analysis import execute
from tvbo.run.analysis.digests import source_digests, table_digest
from tvbo.run.analysis.execute import run_analysis
from tvbo.run.analysis.order import schedule
from tvbo.run.analysis.renderers import render_inprocess
from tvbo.run.study.manifest import analysis_fingerprint, stale_or_missing_analyses
from tvbo.specify.datamodel import Analysis
from tvbo.specify.elaboration.analyses import analysis_name
from tvbo.specify.sources import dataref
from tvbo.specify.sources.result_records import sidecar_path
from tvbo.specify.sources.table_files import import_table

pytest.importorskip("openpyxl")

MATRIX = np.array([[0.0, 0.5, 0.25], [0.5, 0.0, 1.0], [0.25, 1.0, 0.0]])
METRIC = "Metric \\ Strategy:"
SHEETS = {
    "matrix": pd.DataFrame(MATRIX, columns=["0", "1", "2"]),
    "columns": pd.DataFrame({"r": [0.3, 0.1, 0.2], "pdf": [3.0, 1.0, 2.0], "count": [7, 5, 6]}),
    "landscape": pd.DataFrame({"G": [1.0, 1.0, 2.0], "w": [0.1, 0.2, 0.1], "loss": [10.0, 20.0, 30.0]}),
    "series": pd.DataFrame({"0": [0.0, 4.0], "1": [1.0, 2.0], "2": [3.0, 4.0]}),
    "text": pd.DataFrame(
        {
            "Unnamed: 0": [0, 1],
            METRIC: ["mean (std)", "time [s]"],
            "fast": ["0.84 (0.05)", "910.0"],
            "slow": ["1.14 (0.53)", None],
        }
    ),
    "labels": pd.DataFrame({"k": ["b", "a", "c"], "label": ["x", None, "z"], "v": [1.0, "n.s.", 3.0]}),
}
TRACE = {
    "name": "trace",
    "sheet": "series",
    "dims": ["time", "node"],
    "index": {"time": {"column": "0", "unit": "ms"}, "node": {"positional": True}},
}
FAST = {
    "name": "fast",
    "sheet": "text",
    "column": "fast",
    "dims": ["metric"],
    "index": {"metric": {"column": METRIC}},
    "dtype": "str",
}
VARIABLES = [
    {"name": "weight", "sheet": "matrix", "dims": ["row", "column"], "unit": "1", "locus": "Fig. 8a"},
    {"name": "pdf", "sheet": "columns", "column": "pdf", "dims": ["r"], "description": "density by its bin"},
    {"name": "count", "sheet": "columns", "column": "count", "dims": ["sample"]},
    {"name": "loss", "sheet": "landscape", "column": "loss", "dims": ["G", "w"]},
    TRACE,
    FAST,
]


@pytest.fixture
def workbook(tmp_path):
    """A workbook with a matrix sheet, a column table, a landscape listed one row per cell with a cell missing, a time series headed by numbers, a text table with a column headed `Unnamed: 0`, and a sheet mixing text into numbers."""
    path = tmp_path / "SourceData.xlsx"
    with pd.ExcelWriter(path) as writer:
        for sheet, frame in SHEETS.items():
            frame.to_excel(writer, sheet_name=sheet, index=False)
    return path


def _read(path, sheet):
    return pd.read_excel(path, sheet_name=sheet)


def _convert(source, *variables):
    return import_table(source, [{"name": "x", **v} if "name" not in v else v for v in variables])


def test_every_kind_of_sheet_equals_what_pandas_reads(workbook):
    ds = import_table(workbook, VARIABLES)

    np.testing.assert_array_equal(ds["weight"].values, _read(workbook, "matrix").to_numpy())
    assert ds["weight"].dims == ("row", "column") and list(ds["weight"].column.values) == ["0", "1", "2"]
    assert "row" not in ds["weight"].coords

    columns = _read(workbook, "columns").sort_values("r")
    np.testing.assert_array_equal(ds["pdf"].values, columns["pdf"].to_numpy())
    np.testing.assert_array_equal(ds["pdf"].r.values, columns["r"].to_numpy())
    np.testing.assert_array_equal(ds["count"].values, _read(workbook, "columns")["count"].to_numpy())
    assert ds["count"].dims == ("sample",) and "sample" not in ds["count"].coords

    grid = _read(workbook, "landscape").pivot(index="G", columns="w", values="loss")
    np.testing.assert_array_equal(ds["loss"].values, grid.to_numpy())
    assert np.isnan(ds["loss"].sel(G=2.0, w=0.2).item())

    np.testing.assert_array_equal(ds["trace"].values, _read(workbook, "series").set_index("0").to_numpy())

    text = _read(workbook, "text").set_index(METRIC)
    assert list(ds["fast"].values) == list(text["fast"]) and list(ds["fast"].metric.values) == ["mean (std)", "time [s]"]


def test_a_dim_is_indexed_by_a_column_under_another_header_with_the_unit_of_its_labels(workbook):
    trace = _convert(workbook, TRACE)["trace"]
    assert trace.dims == ("time", "node")
    assert list(trace.time.values) == [0.0, 4.0] and trace.time.attrs == {"units": "ms"}
    assert list(trace.node.values) == [0, 1] and trace.node.dtype.kind == "i"


def test_a_matrix_is_labelled_by_position_on_both_dims(workbook):
    index = {"region": {"positional": True}, "region_j": {"positional": True}}
    weight = _convert(workbook, {"sheet": "matrix", "dims": ["region", "region_j"], "index": index})["x"]
    assert list(weight.region.values) == [0, 1, 2] and list(weight.region_j.values) == [0, 1, 2]
    np.testing.assert_array_equal(weight.values, MATRIX)


@pytest.mark.parametrize(
    ("index", "error", "match"),
    [
        ({"t": {"column": "0"}}, ValueError, "indexes 't', which is not among its dims"),
        ({"time": {"column": "absent"}}, KeyError, "no column 'absent'"),
        (
            {"time": {"column": "0", "positional": True}},
            ValueError,
            "labelled by one of a column, a column of another table, its position",
        ),
        ({"time": {"column": "0"}, "node": {"column": "1"}}, ValueError, "labelled by its headers or by position"),
    ],
    ids=["undeclared dim", "absent column", "column and position", "a column on the header axis"],
)
def test_an_index_the_table_cannot_satisfy_is_refused(workbook, index, error, match):
    with pytest.raises(error, match=match):
        _convert(workbook, {"sheet": "series", "dims": ["time", "node"], "index": index})


def test_a_blank_text_cell_stays_missing(workbook, tmp_path):
    label = _convert(workbook, {"sheet": "labels", "column": "label", "dims": ["k"], "dtype": "str"})["x"]
    assert list(label.k.values) == ["a", "b", "c"] and pd.isna(label.sel(k="a").item()) and label.sel(k="b").item() == "x"

    slow = {**FAST, "name": "slow", "column": "slow"}
    path = run_analysis(
        Analysis(name="src", table={"source": workbook.name, "variables": [slow]}),
        tmp_path / "results",
        source_dir=workbook.parent,
    )
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        stored = ds["observation__slow"].load()
    assert stored.sel(metric="mean (std)").item() == "1.14 (0.53)" and pd.isna(stored.sel(metric="time [s]").item())


@pytest.mark.parametrize(
    ("variable", "match"),
    [
        ({"sheet": "labels", "column": "v", "dims": ["k"]}, r"column 'v' holds text at row 3 \('n.s.'\)"),
        ({"sheet": "labels", "column": "label", "dims": ["k"]}, r"column 'label' holds text at row 2 \('x'\)"),
        ({"sheet": "labels", "column": "v", "dims": ["k"], "dtype": "str"}, r"column 'v' holds a number at row 2 \(1(\.0)?\)"),
        ({"sheet": "labels", "dims": ["k", "field"]}, r"column 'label' holds text at row 2"),
        ({"sheet": "columns", "column": "pdf", "dims": ["r"], "dtype": "float32"}, "takes `str` or nothing"),
    ],
    ids=["text in numbers", "text undeclared", "a number declared text", "whole sheet with a text column", "another dtype"],
)
def test_a_cell_of_the_other_kind_than_the_array_holds_is_refused_by_sheet_column_and_row(workbook, variable, match):
    with pytest.raises(ValueError, match=match) as raised:
        _convert(workbook, variable)
    assert f"sheet {variable['sheet']!r}" in str(raised.value)


def test_a_cell_that_is_neither_a_number_nor_text_is_refused_by_column_and_row(tmp_path):
    path = tmp_path / "dates.xlsx"
    pd.DataFrame({"v": [1.0, pd.Timestamp("2024-01-01")]}).to_excel(path, sheet_name="S", index=False)
    with pytest.raises(ValueError, match=r"sheet 'S'.*column 'v' holds a datetime at row 3"):
        _convert(path, {"sheet": "S", "column": "v", "dims": ["s"]})
    with pytest.raises(ValueError, match=r"column 'v' holds a number at row 2"):
        _convert(path, {"sheet": "S", "column": "v", "dims": ["s"], "dtype": "str"})


def test_a_whole_sheet_with_a_column_headed_unnamed_is_refused_and_its_columns_read_one_by_one(workbook):
    with pytest.raises(ValueError, match="'Unnamed: 0'"):
        _convert(
            workbook,
            {"sheet": "text", "dims": ["metric", "strategy"], "index": {"metric": {"column": METRIC}}, "dtype": "str"},
        )
    assert _convert(workbook, FAST)["fast"].dims == ("metric",)


def test_a_repeated_variable_name_is_refused(workbook):
    with pytest.raises(ValueError, match="declares 'x' twice"):
        _convert(
            workbook,
            {"sheet": "columns", "column": "pdf", "dims": ["s"]},
            {"sheet": "columns", "column": "count", "dims": ["s"]},
        )


@pytest.mark.parametrize(
    ("frame", "variable", "match"),
    [
        (
            pd.DataFrame({"G": [1.0, 2.0, None], "v": [10, 20, 30]}),
            {"column": "v", "dims": ["G"]},
            r"column 'G' is blank at row 4",
        ),
        (
            pd.DataFrame({"k": ["a", 1, "b"], "v": [1, 2, 3]}),
            {"column": "v", "dims": ["k"]},
            r"variable 'x'.*column 'k' mixes numbers with text",
        ),
        (
            pd.DataFrame({"G": ["10", "9", "x"], "v": [1, 2, 3]}),
            {"column": "v", "dims": ["G"]},
            r"column 'G' holds numbers as text",
        ),
        (
            pd.DataFrame([[1, 2, 3], [4, 5, 6]], columns=["a", "a", "b"]),
            {"column": "b", "dims": ["s"]},
            r"repeats the header 'a'",
        ),
    ],
    ids=["blank key", "mixed key", "numbers as text in a key", "repeated header"],
)
@pytest.mark.parametrize("suffix", [".xlsx", ".csv"])
def test_a_key_column_or_header_that_cannot_label_an_axis_is_refused(tmp_path, frame, variable, match, suffix):
    path = tmp_path / f"t{suffix}"
    if suffix == ".csv":
        if "text" in match:
            pytest.skip("a delimited text file does not tell a number from text")
        frame.to_csv(path, index=False)
    else:
        frame.to_excel(path, sheet_name="S", index=False)
        variable = {**variable, "sheet": "S"}
    with pytest.raises(ValueError, match=match):
        _convert(path, variable)


def test_a_delimited_text_file_converts_as_one_table(tmp_path):
    path = tmp_path / "landscape.csv"
    SHEETS["landscape"].to_csv(path, index=False)
    ds = export.load("table", path, variables=[{"name": "loss", "column": "loss", "dims": ["G", "w"]}])
    np.testing.assert_array_equal(ds["loss"].values, pd.read_csv(path).pivot(index="G", columns="w", values="loss").to_numpy())
    with pytest.raises(ValueError, match="no sheet"):
        _convert(path, {"sheet": "landscape", "column": "loss", "dims": ["G", "w"]})


def test_the_format_follows_the_suffix():
    assert {export.resolve_by_extension(s).key for s in (".xlsx", ".csv", ".tsv", ".npz")} == {"table"}


@pytest.mark.parametrize(
    ("variable", "error", "match"),
    [
        ({"sheet": "matrix", "dims": []}, ValueError, "two dims"),
        ({"sheet": "columns", "column": "pdf", "dims": []}, ValueError, "one dim taken row by row"),
        ({"sheet": "columns", "column": "pdf", "dims": ["pdf"]}, ValueError, "never by itself"),
        ({"sheet": "columns", "column": "pdf", "dims": ["r", "bin"]}, ValueError, "the columns that index it"),
        ({"sheet": "matrix", "dims": ["row"]}, ValueError, "two dims"),
        ({"sheet": "landscape", "dims": ["G", "w"]}, ValueError, "labelled by its headers or by position"),
        ({"sheet": "landscape", "column": "loss", "dims": ["G"]}, ValueError, "repeat a value"),
        ({"sheet": "columns", "column": "missing", "dims": ["sample"]}, KeyError, "no column"),
        ({"sheet": "absent", "dims": ["row", "column"]}, KeyError, "its sheets are"),
    ],
)
def test_a_mapping_the_table_cannot_satisfy_is_refused(workbook, variable, error, match):
    with pytest.raises(error, match=match):
        _convert(workbook, variable)


@pytest.mark.parametrize(
    "pair",
    [
        [{"sheet": "columns", "column": "pdf", "dims": ["sample"]}, {"sheet": "series", "column": "1", "dims": ["sample"]}],
        [{"sheet": "columns", "column": "pdf", "dims": ["r"]}, {"sheet": "landscape", "column": "loss", "dims": ["r"]}],
        [
            {"sheet": "series", "column": "1", "dims": ["time"], "index": {"time": {"column": "0", "unit": "ms"}}},
            {"sheet": "series", "column": "2", "dims": ["time"], "index": {"time": {"column": "0", "unit": "s"}}},
        ],
    ],
    ids=["another length", "unlabelled beside labelled", "another unit"],
)
def test_variables_sharing_a_dim_name_must_share_its_axis(workbook, pair):
    with pytest.raises(ValueError, match="name their dims apart"):
        _convert(workbook, *({"name": f"v{i}", **var} for i, var in enumerate(pair)))


def test_no_mapping_is_refused(workbook):
    with pytest.raises(ValueError, match="declared mapping"):
        export.load("table", workbook)


@pytest.fixture
def archive(tmp_path):
    """A NumPy archive holding a matrix, the labels of its rows and columns stored as bytes, and a histogram on an axis of its own."""
    path = tmp_path / "published.npz"
    np.savez(
        path,
        weights=MATRIX,
        regions=np.array([b"L.A", b"L.B", b"R.A"]),
        counts=np.array([4, 0, 2, 1]),
        repeated=np.array(list("abca")),
    )
    return path


REGIONS = {"node_i": {"sheet": "regions"}, "node_j": {"sheet": "regions"}}


def test_the_arrays_of_a_numpy_archive_convert_unchanged_on_their_labels(archive, tmp_path):
    variables = [
        {"name": "sc", "sheet": "weights", "dims": ["node_i", "node_j"], "index": REGIONS, "description": "Streamlines"},
        {"name": "hist", "sheet": "counts", "dims": ["bin"], "index": {"bin": {"positional": True, "unit": "1"}}},
    ]
    analysis = Analysis(name="published", table={"source": archive.name, "variables": variables})
    with xr.open_dataset(run_analysis(analysis, tmp_path / "results", source_dir=tmp_path), engine="h5netcdf") as ds:
        sc, hist = ds["observation__sc"].load(), ds["observation__hist"].load()
    np.testing.assert_array_equal(sc.values, MATRIX)
    assert sc.sel(node_i="L.B", node_j="R.A") == 1.0
    assert sc.attrs["description"] == "Streamlines"
    np.testing.assert_array_equal(hist.values, [4, 0, 2, 1])
    assert hist.dtype.kind == "i" and hist["bin"].values.tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "variable, error, match",
    [
        ({"sheet": "absent", "dims": ["bin"]}, KeyError, "absent"),
        ({"dims": ["bin"]}, ValueError, "`sheet`"),
        ({"sheet": "weights", "dims": ["node"]}, ValueError, r"shape \(3, 3\)"),
        ({"sheet": "counts", "dims": ["bin"], "column": "x"}, ValueError, "`column`"),
        ({"sheet": "counts", "dims": ["bin"], "index": {"bin": {"sheet": "regions"}}}, ValueError, "holds 4 along it"),
        ({"sheet": "counts", "dims": ["bin"], "index": {"bin": {"sheet": "repeated"}}}, ValueError, "repeats a label"),
        ({"sheet": "counts", "dims": ["bin"], "index": {"node": {"positional": True}}}, ValueError, "not among its dims"),
        ({"sheet": "counts", "dims": ["bin"], "index": {"bin": {"column": "x"}}}, ValueError, "by one of"),
        (
            {"sheet": "counts", "dims": ["bin"], "index": {"bin": {"sheet": "regions", "positional": True}}},
            ValueError,
            "by one of",
        ),
    ],
)
def test_an_archive_mapping_the_file_cannot_satisfy_is_refused(archive, variable, error, match):
    with pytest.raises(error, match=match):
        import_table(archive, [{"name": "v", **variable}])


def test_an_archive_array_takes_the_labels_a_reference_carries(archive):
    labels = np.array(["a", "b", "c", "d"])
    read = import_table(archive, [{"name": "hist", "sheet": "counts", "dims": ["bin"], "index": {"bin": {"labels": labels}}}])
    assert read["hist"].sel(bin="c") == 2


def test_an_archive_of_pickled_objects_is_refused(tmp_path):
    """Loading a pickle runs what it holds, so a fetched archive with an object array is never read."""
    np.savez(tmp_path / "objects.npz", objects=np.array([{}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        import_table(tmp_path / "objects.npz", [{"name": "v", "sheet": "objects", "dims": ["k"]}])


def _table_analysis(workbook, **table):
    return Analysis(name="source_data", table={"source": workbook.name, "variables": VARIABLES, **table})


def test_an_analysis_converts_once_and_a_downstream_reference_reads_the_container(workbook, tmp_path):
    results = tmp_path / "results"
    path = run_analysis(_table_analysis(workbook), results, source_dir=workbook.parent)

    with xr.open_dataset(path, engine="h5netcdf") as ds:
        assert sorted(ds.data_vars) == sorted(f"observation__{v['name']}" for v in VARIABLES)
        assert ds["observation__weight"].attrs == {"units": "dimensionless", "locus": "Fig. 8a"}
        assert ds["time"].attrs == {"units": "ms"}
    ref = SimpleNamespace(
        analysis="source_data", experiment=None, cohort=None, iri=None, output="loss", sel=None, transform=None, reconcile=None
    )
    loss = dataref.resolve_dataref(ref, results_root=results)
    np.testing.assert_array_equal(
        loss.values, _read(workbook, "landscape").pivot(index="G", columns="w", values="loss").to_numpy()
    )

    record = yaml.safe_load(sidecar_path(path).read_text())
    assert record["table"] == {
        "source": workbook.name,
        "digest": {"SHA-256": hashlib.sha256(workbook.read_bytes()).hexdigest()},
    }
    assert not {"callable", "class_call", "equation", "procedure"} & set(record)


def test_the_file_is_hashed_once_per_conversion(workbook, tmp_path, monkeypatch):
    calls = []
    hashed = table_digest
    monkeypatch.setattr(execute, "table_digest", lambda *a, **k: calls.append(a) or hashed(*a, **k))
    sha = hashlib.sha256(workbook.read_bytes()).hexdigest()
    run_analysis(_table_analysis(workbook, digest={"SHA-256": sha}), tmp_path / "results", source_dir=workbook.parent)
    assert len(calls) == 1


def test_the_table_is_read_from_a_study_recipe(workbook):
    spec = workbook.parent / "study.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "label": "toy",
                "analyses": [{"name": "source_data", "table": {"source": workbook.name, "variables": [TRACE, FAST]}}],
            }
        )
    )
    trace, fast = tvbo.SimulationStudy.from_file(str(spec)).analyses[0].table.variables
    assert trace.dims == ["time", "node"] and trace.index["time"].column == "0" and trace.index["node"].positional
    assert fast.dtype == "str"


def test_a_file_whose_checksum_differs_from_the_declared_one_is_refused(workbook, tmp_path):
    analysis = _table_analysis(workbook, digest={"SHA-256": "0" * 64})
    with pytest.raises(ValueError, match="not the one the declaration was written for"):
        run_analysis(analysis, tmp_path / "results", source_dir=workbook.parent)
    matching = _table_analysis(workbook, digest={"SHA-256": hashlib.sha256(workbook.read_bytes()).hexdigest()})
    assert run_analysis(matching, tmp_path / "results", source_dir=workbook.parent).is_file()


@pytest.mark.parametrize(
    "beside",
    [
        {"callable": {"name": "sum", "module": "numpy"}},
        {"equation": {"rhs": "a + 1"}},
        {"function": "f"},
        {"procedure": {"output": {"y": {"equation": {"rhs": "a + 1"}}}}},
        {"explorations": {"sweep": {"space": {"arguments.a": {"parameter": "arguments.a", "explored_values": [1, 2]}}}}},
        {"arguments": {"a": {"value": 1.0}}},
        {"execution": {"backend": "tvboptim"}},
        {"execution": {"timing": {"warmup": 0, "repeats": 1}}},
    ],
    ids=[
        "callable",
        "equation",
        "function",
        "procedure",
        "explorations",
        "arguments",
        "execution backend",
        "execution timing",
    ],
)
def test_a_table_beside_another_way_of_computing_the_container_is_refused(workbook, tmp_path, beside):
    analysis = Analysis(name="source_data", table={"source": workbook.name, "variables": VARIABLES}, **beside)
    with pytest.raises(ValueError, match=f"declares `table:` beside `{next(iter(beside))}`"):
        run_analysis(analysis, tmp_path / "results", source_dir=workbook.parent)
    assert not (tmp_path / "results").exists()


def test_the_in_process_renderer_names_any_form_it_does_not_run():
    with pytest.raises(ValueError, match="declares only `table:`"):
        render_inprocess(Analysis(name="t", table={"source": "t.csv", "variables": [FAST]}), {})


def test_any_two_invocation_forms_are_refused(tmp_path):
    analysis = Analysis(name="both", equation={"rhs": "a + 1"}, callable={"name": "sum", "module": "numpy"})
    with pytest.raises(ValueError, match="declares `equation:` beside `callable`"):
        run_analysis(analysis, tmp_path / "results")


def test_a_changed_file_marks_the_container_stale(workbook, tmp_path):
    results = tmp_path / "results"
    analysis = _table_analysis(workbook)
    study = SimpleNamespace(analyses=[analysis], datasets=None)
    spec = workbook.parent / "study.yaml"
    run_analysis(analysis, results, source_dir=workbook.parent)
    assert stale_or_missing_analyses(study, results, spec) == []

    with pd.ExcelWriter(workbook) as writer:
        for sheet, frame in SHEETS.items():
            (frame.iloc[::-1] if sheet == "columns" else frame).to_excel(writer, sheet_name=sheet, index=False)
    assert stale_or_missing_analyses(study, results, spec) == [
        f"source_data: its source {workbook.name} changed since its container was written (not re-run since)"
    ]


@pytest.fixture
def site(workbook, tmp_path):
    """The address of a server that offers the workbook in the archive ``data.zip``, with the requests it answered."""
    folder, asked = tmp_path / "site", []
    folder.mkdir()
    with zipfile.ZipFile(folder / "data.zip", "w") as archive:
        archive.write(workbook, "in/book.xlsx")

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            asked.append(self.path)

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=folder))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}/data.zip", asked=asked)
    server.shutdown()
    server.server_close()


def _published(workbook, site, **changes):
    """The analysis that converts the workbook the server offers, declared at a path this machine does not hold."""
    digest = {"SHA-256": hashlib.sha256(workbook.read_bytes()).hexdigest()}
    table = {"source": "sourcedata/book.xlsx", "url": site.url, "member": "in/book.xlsx", "digest": digest, **changes}
    return _table_analysis(workbook, **table)


def test_a_missing_file_is_fetched_once_from_its_address(workbook, site, tmp_path):
    study = tmp_path / "study"
    analysis = _published(workbook, site)
    before = source_digests(analysis, study)
    assert not site.asked and not study.exists(), "asking whether a result is current fetches nothing"
    run_analysis(analysis, study / "results", source_dir=study)
    assert (study / "sourcedata/book.xlsx").read_bytes() == workbook.read_bytes()
    run_analysis(analysis, study / "again", source_dir=study)
    assert len(site.asked) == 1
    assert source_digests(analysis, study) == before


@pytest.mark.parametrize(
    "changes, error, match",
    [
        ({"digest": {"SHA-256": "0" * 64}}, ValueError, "has SHA-256"),
        ({"digest": {}}, ValueError, "needs a `digest`"),
        ({"member": "other.xlsx"}, FileNotFoundError, "in/book.xlsx"),
        ({"url": None}, ValueError, "declares no `url`"),
        ({"url": "http://127.0.0.1:1/data.zip"}, FileNotFoundError, "is not on this machine"),
        ({"source": "../sourcedata/book.xlsx"}, ValueError, "only to a `source` inside the study"),
    ],
)
def test_a_file_that_cannot_be_fetched_as_declared_is_refused_and_not_kept(workbook, site, tmp_path, changes, error, match):
    with pytest.raises(error, match=match):
        run_analysis(_published(workbook, site, **changes), tmp_path / "results", source_dir=tmp_path / "study")
    assert not (tmp_path / "study/sourcedata/book.xlsx").exists()


def test_the_address_of_a_file_is_no_part_of_what_was_computed(workbook, site):
    here = {"source": workbook.name, "digest": {"SHA-256": hashlib.sha256(workbook.read_bytes()).hexdigest()}}
    fetched, held = _published(workbook, site, **here), _table_analysis(workbook, **here)
    assert analysis_fingerprint(fetched) == analysis_fingerprint(held)


def test_a_link_to_a_file_this_machine_lacks_is_left_as_it_is(workbook, site, tmp_path):
    link = tmp_path / "study/sourcedata/book.xlsx"
    link.parent.mkdir(parents=True)
    link.symlink_to("annex/objects/book.xlsx")
    with pytest.raises(FileNotFoundError):
        run_analysis(_published(workbook, site), tmp_path / "results", source_dir=tmp_path / "study")
    assert link.is_symlink() and not site.asked


def test_two_members_of_one_archive_come_from_one_download(workbook, site, tmp_path):
    for name in ("one.xlsx", "two.xlsx"):
        run_analysis(_published(workbook, site, source=name), tmp_path / name, source_dir=tmp_path / "study")
    assert len(site.asked) == 1


@pytest.mark.parametrize(
    "address", ["{site}?token=SECRET", "{site}.gone?token=SECRET", "http://me:SECRET@127.0.0.1:1/data.zip?token=SECRET"]
)
def test_a_refusal_shows_no_access_token(workbook, site, tmp_path, address):
    analysis = _published(workbook, site, url=address.format(site=site.url), digest={"SHA-256": "0" * 64})
    with pytest.raises((ValueError, FileNotFoundError), match="data.zip") as refused:
        run_analysis(analysis, tmp_path / "results", source_dir=tmp_path / "study")
    assert "SECRET" not in str(refused.value)


def test_an_address_that_gives_no_archive_is_refused_by_name(workbook, site, tmp_path):
    page = site.url.removesuffix("data.zip")
    with pytest.raises(FileNotFoundError, match=f"{page} gives no zip archive"):
        run_analysis(_published(workbook, site, url=page), tmp_path / "results", source_dir=tmp_path / "study")


def test_an_analysis_reading_no_table_digests_as_before():
    analysis = Analysis(name="plain", callable={"name": "sum", "module": "numpy"})
    assert source_digests(analysis) == {}
    assert analysis_fingerprint(analysis, {}, source_digests(analysis)) == analysis_fingerprint(analysis)


def test_the_conversion_runs_before_the_analyses_that_read_it(workbook):
    reader = Analysis(
        name="reader",
        callable={"name": "sum", "module": "numpy"},
        arguments={"a": {"used": {"analysis": "source_data", "output": "weight"}}},
    )
    before, after = schedule([reader, _table_analysis(workbook)])
    assert [analysis_name(a) for a in before] == ["source_data", "reader"] and after == []

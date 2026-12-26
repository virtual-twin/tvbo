"""A table axis labelled by a reference: `TableIndex.labels`, a DataRef whose coordinate along the dim labels the sheet's axis by position, a network's edge layer giving the labels its `<dim>_i` and `<dim>_j` axes share.

A Source Data sheet often holds its rows in the order of a published network and names none of them, so the converted container takes the labels of the array the sheet was written for and every curated comparison pairs it by label. The order assumption sits in that one declaration. The labels are those of the named axis's coordinate only: a reference of another length, one whose axis carries no coordinate and one without the axis are refused, rather than the axis being labelled by positions or by the reference's values.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tvbo.run.analysis import analysis_io
from tvbo.specify.datamodel import Analysis

REGIONS = ["L.A", "L.B", "R.A"]


@pytest.fixture
def study(tmp_path):
    """A study folder with a sheet of three unnamed rows and a results root holding `labeller`, an array on `node` labelled by region and a plain array of the region names."""
    pd.DataFrame({"value": [3.0, 1.0, 2.0]}).to_csv(tmp_path / "sheet.csv", index=False)
    results = tmp_path / "results"
    results.mkdir()
    xr.Dataset(
        {
            "observation__frequency": (("node",), [9.0, 8.0, 7.0]),
            "observation__names": (("entry",), np.array(REGIONS)),
        },
        coords={"node": REGIONS},
    ).to_netcdf(analysis_io.container_path("labeller", results), engine="h5netcdf")
    return tmp_path, results


def _sheet(labels, dim="node"):
    variable = {"name": "value", "column": "value", "dims": [dim], "index": {dim: {"labels": labels}}}
    return Analysis(name="sheet", table={"source": "sheet.csv", "variables": [variable]})


@pytest.mark.parametrize(
    ("labels", "want"),
    [
        ({"analysis": "labeller", "output": "frequency"}, REGIONS),
        ({"iri": "tvbo:networks/example_3node_network", "output": "weight"}, ["Node_A", "Node_B", "Node_C"]),
    ],
    ids=["coordinate-of-the-dim", "network-edge-layer"],
)
def test_the_sheet_axis_takes_the_labels_of_the_reference(study, labels, want):
    root, results = study
    path = analysis_io.run_analysis(_sheet(labels), results, source_dir=root)
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        np.testing.assert_array_equal(ds["node"].values, want)
        np.testing.assert_array_equal(ds["observation__value"].values, [3.0, 1.0, 2.0])


def test_a_reference_whose_axis_carries_no_coordinate_is_refused(study):
    root, results = study
    xr.Dataset({"observation__bare": (("node",), [1.0, 2.0, 3.0])}).to_netcdf(
        analysis_io.container_path("bare", results), engine="h5netcdf"
    )
    with pytest.raises(ValueError, match=r"the reference's axis 'node' carries no labels"):
        analysis_io.run_analysis(_sheet({"analysis": "bare", "output": "bare"}), results, source_dir=root)


def test_a_reference_on_one_other_axis_is_refused_rather_than_its_values_taken(study):
    """`names` lies on `entry`; its values are not taken as the labels of `node`."""
    root, results = study
    with pytest.raises(ValueError, match=r"carries no axis 'node' and has 1 axes \['entry'\]"):
        analysis_io.run_analysis(_sheet({"analysis": "labeller", "output": "names"}), results, source_dir=root)


def test_a_reference_read_from_outside_the_study_keeps_the_conversion_out_of_a_kit():
    assert analysis_io.reads_outside_study(_sheet({"iri": "tvbo:networks/example_3node_network", "output": "weight"}))


def test_the_reference_is_a_dependency_of_the_conversion():
    assert analysis_io.dependencies(_sheet({"analysis": "labeller", "output": "frequency"}))["analyses"] == {"labeller"}


def test_a_reference_of_another_length_is_refused(study):
    root, results = study
    labels = {"analysis": "labeller", "output": "frequency", "sel": {"node": ["L.A", "L.B"]}}
    with pytest.raises(ValueError, match=r"labels 'node' with the 2 labels of a reference, and the table holds 3 along it"):
        analysis_io.run_analysis(_sheet(labels), results, source_dir=root)


def test_a_reference_without_the_dim_and_of_several_axes_is_refused(study):
    root, results = study
    xr.Dataset({"observation__matrix": (("a", "b"), np.zeros((3, 3)))}).to_netcdf(
        analysis_io.container_path("square", results), engine="h5netcdf"
    )
    with pytest.raises(ValueError, match=r"carries no axis 'node' and has 2 axes \['a', 'b'\]"):
        analysis_io.run_analysis(_sheet({"analysis": "square", "output": "matrix"}), results, source_dir=root)


def test_labels_beside_a_column_or_a_position_are_refused(study):
    root, results = study
    variable = {
        "name": "value",
        "column": "value",
        "dims": ["node"],
        "index": {"node": {"labels": {"analysis": "labeller", "output": "frequency"}, "positional": True}},
    }
    with pytest.raises(
        ValueError, match="labelled by one of a column, a column of another table, its position or a reference's labels"
    ):
        analysis_io.run_analysis(
            Analysis(name="sheet", table={"source": "sheet.csv", "variables": [variable]}), results, source_dir=root
        )

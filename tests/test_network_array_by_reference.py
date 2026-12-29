"""A network array lies on the axes its parameter declares, and a reference reads it by the network and the array's name."""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("tvboptim")

from tvbo import Network
from tvbo.run.analysis.execute import run_analysis
from tvbo.specify.datamodel import Analysis, DataRef, Parameter
from tvbo.specify.sources import dataref

EDGES = np.linspace(-1.0, 1.0, 11)
COUNTS = np.arange(10.0)


@pytest.fixture
def histogram(tmp_path):
    """The file of a two-node network that holds a histogram: ``edges`` on ``edge`` and ``counts`` on ``bin``."""
    network = Network.from_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    for name, array, axis in (("edges", EDGES, "edge"), ("counts", COUNTS, "bin")):
        network.parameters[name] = Parameter(name=name, measure=f"histogram/{name}", dims=[axis])
        network.set_array(f"histogram/{name}", array)
    network.save(tmp_path / "histogram_relmat.yaml")
    return str(tmp_path / "histogram_relmat.yaml")


def test_a_reference_reads_a_network_array_on_its_declared_axis(histogram):
    for name, array, axis in (("edges", EDGES, "edge"), ("counts", COUNTS, "bin")):
        read = dataref.resolve_dataref(DataRef(iri=histogram, output=name))
        assert read.dims == (axis,) and read.dtype == np.float64
        np.testing.assert_array_equal(read.values, array)


def test_an_equation_names_the_axis_of_a_network_array(histogram, tmp_path):
    widths = Analysis(
        name="widths",
        execution={"backend": "tvboptim", "precision": "float64"},
        arguments={"edges": {"used": {"iri": histogram, "output": "edges"}}},
        equation={"rhs": "slice_from(edges, edge, 1) - slice_axis(edges, edge, 0, shape(edges, edge) - 1)"},
    )
    with xr.open_dataset(run_analysis(widths, tmp_path), engine="h5netcdf") as ds:
        assert ds["observation__widths"].dims == ("edge",)
        np.testing.assert_allclose(ds["observation__widths"].values, np.diff(EDGES))


def test_a_name_the_network_holds_nothing_under_is_refused_naming_its_network_arrays(histogram):
    with pytest.raises(KeyError, match=r"network arrays: \['counts', 'edges'\]|network arrays: \['edges', 'counts'\]"):
        dataref.resolve_dataref(DataRef(iri=histogram, output="density"))

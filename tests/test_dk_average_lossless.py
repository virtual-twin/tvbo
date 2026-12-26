"""tvbo's dk_average holds tvboptim's ``dk_average`` arrays exactly, and its empirical FCD-value histogram as a network array a study binds by IRI.

The curated network ``tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-avgMatrix_atlas-DesikanKilliany_desc-SCFC_relmat`` and the BEP017 folder ``networks/bids/dk_average`` are both imported from tvboptim's ``src/tvboptim/data/{connectivity,functional}/dk_average/data.npz``. Each array is read through tvbo's public loaders and compared with tvboptim's at exact equality, since network I/O is lossless and a study that fits to this network fits to tvboptim's numbers or to none.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("tvboptim")

import importlib.util  # noqa: E402
from importlib.resources import files  # noqa: E402
from pathlib import Path  # noqa: E402

from tvboptim.data import load_fcd_distribution  # noqa: E402

from tvbo import Network  # noqa: E402
from tvbo.run.analysis import analysis_io
from tvbo.specify.sources import dataref  # noqa: E402
from tvbo.specify.datamodel import Analysis, DataRef, Parameter  # noqa: E402

IRI = "tvbo:networks/tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-avgMatrix_atlas-DesikanKilliany_desc-SCFC_relmat"
BIDS = "tvbo/explore/database/networks/bids/dk_average"
SCRIPT = Path(__file__).parents[1] / "scripts" / "import_tvboptim_networks.py"
DATA = files("tvboptim.data")
STRUCTURAL = np.load(DATA / "connectivity" / "dk_average" / "data.npz")
FUNCTIONAL = np.load(DATA / "functional" / "dk_average" / "data.npz")
LAYERS = {"weight": STRUCTURAL["weights"], "length": STRUCTURAL["lengths"], "fc": FUNCTIONAL["fc"]}


@pytest.mark.parametrize("layer", sorted(LAYERS))
def test_every_layer_of_the_curated_network_is_tvboptims_array(layer):
    da = dataref.resolve_dataref(DataRef(iri=IRI, output=layer))
    assert da.dtype == np.float64
    np.testing.assert_array_equal(da.values, LAYERS[layer])
    assert list(da["node_i"].values) == [str(label) for label in STRUCTURAL["region_labels"]]


def test_the_curated_network_loads_with_tvboptims_layers():
    net = Network.from_db(IRI.rsplit("/", 1)[1])
    for layer, array in LAYERS.items():
        np.testing.assert_array_equal(net.matrix(layer, format="dense"), array)


def test_the_bids_folder_holds_the_same_arrays():
    net = Network.from_bids(
        BIDS, structural_measures=["streamlineCount", "tractLength"], observational_measures=["BoldCorrelation"]
    )
    np.testing.assert_array_equal(net.matrix("weight", format="dense"), STRUCTURAL["weights"])
    np.testing.assert_array_equal(net.matrix("length", format="dense"), STRUCTURAL["lengths"])
    np.testing.assert_array_equal(net.observations["BoldCorrelation"], FUNCTIONAL["fc"])


@pytest.mark.parametrize("name", ["fcd_edges", "fcd_hist"])
def test_the_fcd_histogram_is_a_network_array_a_reference_reads_by_iri(name):
    da = dataref.resolve_dataref(DataRef(iri=IRI, output=name))
    assert da.dtype == np.float64 and da.ndim == 1
    np.testing.assert_array_equal(da.values, FUNCTIONAL[name])


def test_the_fcd_arrays_lie_on_their_declared_axes_which_an_equation_names(tmp_path):
    """``fcd_hist`` lies on ``bin``, the axis a ``tvbo:functions/FCDDistribution`` density lies on, and ``fcd_edges`` on ``fcd_edge``, so an equation reads the bin widths by naming it."""
    edges, hist = (dataref.resolve_dataref(DataRef(iri=IRI, output=name)) for name in ("fcd_edges", "fcd_hist"))
    assert (edges.dims, hist.dims) == (("fcd_edge",), ("bin",))
    widths = Analysis(
        name="widths",
        execution={"backend": "tvboptim", "precision": "float64"},
        arguments={"edges": {"used": {"iri": IRI, "output": "fcd_edges"}}},
        equation={"rhs": "slice_from(edges, fcd_edge, 1) - slice_axis(edges, fcd_edge, 0, shape(edges, fcd_edge) - 1)"},
    )
    with xr.open_dataset(analysis_io.run_analysis(widths, tmp_path), engine="h5netcdf") as ds:
        assert ds["observation__widths"].dims == ("fcd_edge",)
        np.testing.assert_allclose(ds["observation__widths"].values, np.diff(FUNCTIONAL["fcd_edges"]))


def test_the_import_script_declares_each_network_array_as_the_curated_record_does():
    """``scripts/import_tvboptim_networks.py`` writes the record's network parameters from ``NETWORK_ARRAYS``, so running it again keeps the path, description and axes of each array."""
    spec = importlib.util.spec_from_file_location("import_tvboptim_networks", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    record = Network.from_db(IRI.rsplit("/", 1)[1]).parameters
    for name, declared in script.NETWORK_ARRAYS.items():
        written = Parameter(name=name, **declared)
        assert (written.measure, written.description, written.dims) == (
            record[name].measure,
            record[name].description,
            record[name].dims,
        )


def test_the_fcd_histogram_gives_tvboptims_fcd_target(jax_float64):
    """The midpoints and density ``load_fcd_distribution`` derives, derived the same way from tvbo's arrays."""
    edges, hist = (dataref.resolve_dataref(DataRef(iri=IRI, output=name)).values for name in ("fcd_edges", "fcd_hist"))
    midpoints, density = load_fcd_distribution("dk_average")
    np.testing.assert_array_equal((edges[1:] + edges[:-1]) / 2, np.asarray(midpoints))
    np.testing.assert_array_equal(hist / np.sum(hist) / float(edges[1] - edges[0]), np.asarray(density))


def test_a_name_the_network_holds_nothing_under_is_refused_naming_its_network_arrays():
    with pytest.raises(KeyError, match=r"network arrays: \['fcd_edges', 'fcd_hist'\]"):
        dataref.resolve_dataref(DataRef(iri=IRI, output="fcd_density"))

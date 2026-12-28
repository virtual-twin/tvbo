"""`coordinate:` on a reference hands over a coordinate of the array it resolves instead of its values, so the abscissae a scan lies at reach an argument: `LogLogSlope` of a run time against the `n_params` it was timed at, `ZeroCrossing` of a memory difference against them.

The coordinate comes after `sel`, as a labelled array along the dimensions it runs along; a dimension's coordinate and one that is no dimension read alike, and a name the array carries no coordinate of is refused.
"""

import numpy as np
import pytest
import xarray as xr

from tvbo.run.analysis.container import container_path
from tvbo.run.analysis.execute import run_analysis
from tvbo.specify.datamodel import Analysis, DataRef
from tvbo.specify.sources import dataref

N_PARAMS = np.array([10.0, 100.0, 1000.0, 10000.0])
SECONDS = 0.002 * N_PARAMS**1.5
"""Run times that grow as the 1.5th power of the number of parameters."""


@pytest.fixture
def results(tmp_path):
    """A results root holding `timing`'s seconds on (mode, n_params) and a per-model ratio with each model's state count as a coordinate that is no dimension."""
    seconds = xr.DataArray(
        np.stack([SECONDS, 2 * SECONDS]),
        dims=["mode", "n_params"],
        coords={"mode": ["forward", "reverse"], "n_params": N_PARAMS},
    )
    ratio = xr.DataArray([2.0, 3.0], dims=["model"], coords={"model": ["a", "b"], "n_state_vars": ("model", [2, 6])})
    xr.Dataset({"observation__seconds": seconds, "observation__ratio": ratio}).to_netcdf(
        container_path("timing", tmp_path), engine="h5netcdf"
    )
    return tmp_path


def _ref(**slots):
    return DataRef(analysis="timing", output="seconds", **slots)


def test_a_reference_reads_the_coordinate_of_a_dimension_after_its_selection(results):
    got = dataref.resolve_dataref(_ref(sel={"mode": "forward"}, coordinate="n_params"), results_root=results)
    assert got.dims == ("n_params",)
    np.testing.assert_array_equal(got.values, N_PARAMS)
    np.testing.assert_array_equal(got["n_params"].values, N_PARAMS)


def test_a_reference_reads_a_coordinate_that_is_no_dimension_along_its_axis(results):
    got = dataref.resolve_dataref(DataRef(analysis="timing", output="ratio", coordinate="n_state_vars"), results_root=results)
    assert got.dims == ("model",)
    np.testing.assert_array_equal(got.values, [2, 6])
    np.testing.assert_array_equal(got["model"].values, ["a", "b"])


def test_a_coordinate_the_array_does_not_carry_is_refused_naming_those_it_carries(results):
    with pytest.raises(
        ValueError, match=r"`coordinate: size` names no coordinate of the array, which carries \['mode', 'n_params'\]"
    ):
        dataref.resolve_dataref(_ref(coordinate="size"), results_root=results)


def test_a_log_log_slope_takes_its_abscissae_from_the_coordinate_of_its_ordinates(results):
    analysis = Analysis(
        name="slope",
        iri="tvbo:functions/LogLogSlope",
        execution={"backend": "tvboptim", "precision": "float64"},
        arguments={
            "x": {"used": {"analysis": "timing", "output": "seconds", "sel": {"mode": "forward"}, "coordinate": "n_params"}},
            "y": {"used": {"analysis": "timing", "output": "seconds", "sel": {"mode": "forward"}}},
        },
    )
    path = run_analysis(analysis, results)
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        assert float(next(iter(ds.data_vars.values()))) == pytest.approx(1.5, rel=1e-12)


def test_a_coordinate_on_a_figure_binding_is_refused_by_name(tmp_path):
    """A figure draws the values its binding reads, so a coordinate to hand over in their place would be ignored; it is refused before anything is opened."""
    import tvbo.specify.datamodel.pydantic as P
    from tvbo.report.figures.script import render_code

    layer = P.Layer(
        used=P.DataRef(analysis="timing", output="seconds", coordinate="n_params"),
        encoding=P.Encoding(x="n_params", y="seconds"),
    )
    figure = P.Figure(
        name="t", layout="a", panel_numbers=False, panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=[layer])}
    )
    with pytest.raises(ValueError, match=r"`coordinate: n_params` on the reference to analysis 'timing', output 'seconds'"):
        render_code(figure, str(tmp_path))

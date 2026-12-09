"""A triangle layer drawn on the colour scale of the whole matrix it is half of, as a paper scales one triangle of an asymmetric matrix.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import QuadMesh

import tvbo.datamodel.pydantic as P
from tvbo.adapters import bsplot

N = 4
MATRIX = np.arange(float(N * N)).reshape(N, N)
"""Rows increase downward, so the strict lower triangle spans 4 to 14 and the whole matrix 0 to 15."""


@pytest.fixture
def study(tmp_path):
    from tvbo.data.dataref import analysis_container_path
    from tvbo.utils.study_layout import study_path

    ds = xr.Dataset({"w": (("i", "j"), MATRIX)}, coords={"i": np.arange(N), "j": np.arange(N)})
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "weights"), engine="h5netcdf")
    return tmp_path


def _limits(study, **slots):
    layer = P.Layer(used=P.DataRef(analysis="weights", output="w"), encoding={"x": "j", "y": "i"}, **slots)
    panel = P.Panel(panel_key="a", kind="heatmap", layers=[layer])
    fig = bsplot.render(P.Figure(name="c", layout="a", panels={"a": panel}), str(study), str(study / "out.png"))
    (mesh,) = [c for c in fig.axes[0].collections if isinstance(c, QuadMesh)]
    return mesh.get_clim()


def test_whole_spans_the_matrix_the_triangle_is_half_of(study):
    """The lower triangle paints 4 to 14 and is scaled over 0 to 15."""
    assert _limits(study, triangle="lower", color_range="whole") == pytest.approx((0.0, 15.0))


def test_unset_the_scale_spans_the_painted_half(study):
    """Without a declaration the scale is the painted values' own."""
    assert _limits(study, triangle="lower") == pytest.approx((4.0, 14.0))


def test_a_declared_limit_still_wins(study):
    """A `vmax` the style declares stands; only the undeclared end comes from the whole matrix."""
    style = P.Style(opts={"vmax": P.Argument(name="vmax", value=10.0)})
    assert _limits(study, triangle="lower", color_range="whole", style=style) == pytest.approx((0.0, 10.0))


def test_whole_on_a_layer_that_masks_nothing_is_refused(study):
    """A layer drawn whole is already on the scale of its whole array."""
    with pytest.raises(ValueError, match="`color_range: whole`"):
        _limits(study, color_range="whole")

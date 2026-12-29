"""Horizontal error bars: an `errorbar` layer whose position is on its `y` channel draws each bar across x between its two edges, as a `bar` layer naming only `y` lies flat.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import LineCollection

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.script import render

MEAN_A = np.array([0.045, 0.06, 0.072])
MEAN_B = np.array([0.047, 0.058, 0.068])
SD_A = np.array([0.003, 0.004, 0.006])


@pytest.fixture
def study(tmp_path):
    """Each region's mean of two fitted parameters, and the mean ± sd edges of the first."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    edges = np.stack([MEAN_A - SD_A, MEAN_A + SD_A], axis=1)
    ds = xr.Dataset(
        {"a_edges": (("region", "edge"), edges), "b": ("region", MEAN_B)},
        coords={"region": ["r0", "r1", "r2"], "edge": ["lower", "upper"]},
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "spread"), engine="h5netcdf")
    return tmp_path


def _segments(study, encoding):
    layer = P.Layer(used=P.DataRef(analysis="spread", output="a_edges"), mark="errorbar", encoding=encoding)
    panel = P.Panel(panel_key="a", kind="cartesian", layers=[layer])
    fig = render(P.Figure(name="e", layout="a", panels={"a": panel}), str(study), str(study / "out.png"))
    (bars,) = [c for c in fig.axes[0].collections if isinstance(c, LineCollection)]
    return np.asarray(bars.get_segments())


def test_a_bar_placed_on_y_runs_across_x_between_its_edges(study):
    """Each region's bar stands at its mean of b and spans the mean of a ± sd."""
    segments = _segments(study, {"y": "b"})
    assert segments[:, 0, 1] == pytest.approx(MEAN_B) and segments[:, 1, 1] == pytest.approx(MEAN_B)
    assert segments[:, 0, 0] == pytest.approx(MEAN_A - SD_A) and segments[:, 1, 0] == pytest.approx(MEAN_A + SD_A)


def test_a_bar_placed_on_x_still_stands_upright(study):
    """With the position on `x` the bar spans y, as it always has."""
    segments = _segments(study, {"x": "b"})
    assert segments[:, 0, 0] == pytest.approx(MEAN_B) and segments[:, 1, 0] == pytest.approx(MEAN_B)
    assert segments[:, 0, 1] == pytest.approx(MEAN_A - SD_A)

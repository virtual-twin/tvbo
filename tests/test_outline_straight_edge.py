"""The outline of a split matrix's triangle traced as the straight diagonal a paper draws, rather than along the cells it paints.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.script import render, render_code

N = 4


@pytest.fixture
def study(tmp_path):
    """A study holding one square matrix."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset({"m": (("i", "j"), np.arange(float(N * N)).reshape(N, N))}, coords={"i": np.arange(N), "j": np.arange(N)})
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "matrix"), engine="h5netcdf")
    return tmp_path


def _layer(**slots):
    return P.Layer(used=P.DataRef(analysis="matrix", output="m"), encoding={"x": "j", "y": "i"}, **slots)


def _axes(study, layers, gap=0):
    panel = P.Panel(panel_key="a", kind="heatmap", triangle_gap=gap, layers=layers)
    return render(P.Figure(name="o", layout="a", panels={"a": panel}), str(study), str(study / "out.png")).axes[0]


def _corners(polygon):
    """The distinct vertices of a closed outline, as a set of points."""
    return {tuple(np.round(v, 6)) for v in polygon.get_xy()}


def test_each_triangle_is_outlined_by_three_straight_sides(study):
    """The lower half runs from its top-left corner down its left side, along its bottom and back up the diagonal in one straight line; the upper half mirrors it."""
    ax = _axes(study, [_layer(triangle=t, outline=P.Outline(edge="straight", width=1.2)) for t in ("lower", "upper")])
    lower, upper = [p for p in ax.patches if isinstance(p, Polygon)]
    assert _corners(lower) == {(-0.5, 0.5), (-0.5, N - 0.5), (N - 1.5, N - 0.5)}
    assert _corners(upper) == {(0.5, -0.5), (N - 0.5, -0.5), (N - 0.5, N - 1.5)}
    assert lower.get_linewidth() == pytest.approx(1.2) and not lower.get_fill()
    assert not [c for c in ax.collections if isinstance(c, LineCollection)]


def test_the_straight_edge_follows_the_gap_between_the_halves(study):
    """With a band of blank cells along the diagonal each half keeps its own corners, slid apart by the band."""
    ax = _axes(study, [_layer(triangle="lower", outline=P.Outline(edge="straight"))], gap=2)
    (lower,) = [p for p in ax.patches if isinstance(p, Polygon)]
    assert _corners(lower) == {(-0.5, 2.5), (-0.5, N + 1.5), (N - 1.5, N + 1.5)}


def test_a_straight_edge_on_a_whole_matrix_is_refused(study):
    """A matrix drawn whole has no diagonal edge to straighten."""
    with pytest.raises(ValueError, match="`edge: straight`"):
        render_code(
            P.Figure(
                name="o",
                layout="a",
                panels={"a": P.Panel(panel_key="a", kind="heatmap", layers=[_layer(outline=P.Outline(edge="straight"))])},
            ),
            str(study),
        )

"""A line traced around the cells a heatmap layer paints: the rim of a whole matrix, or the stepped edge of the one triangle a split-matrix layer fills.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba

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
    """A heatmap layer of the matrix."""
    return P.Layer(used=P.DataRef(analysis="matrix", output="m"), encoding={"x": "j", "y": "i"}, **slots)


def _outlines(study, layers, kind="heatmap"):
    """The outline collections the rendered panel holds."""
    figure = P.Figure(name="outline", layout="a", panels={"a": P.Panel(panel_key="a", kind=kind, layers=layers)})
    fig = render(figure, str(study), str(study / "out.png"))
    return [c for c in fig.axes[0].collections if isinstance(c, LineCollection)]


def _length(lines):
    """The summed length of a collection's segments, in cells."""
    return sum(float(np.hypot(*(s[1] - s[0]))) for s in lines.get_segments())


def test_a_whole_matrix_is_outlined_at_its_rim(study):
    """The line runs once around the matrix, in the declared colour and width."""
    (rim,) = _outlines(study, [_layer(outline=P.Outline(color="#000000", width=1.5))])
    assert _length(rim) == pytest.approx(4 * N)
    assert to_rgba(rim.get_colors()[0]) == to_rgba("#000000")
    assert rim.get_linewidths()[0] == pytest.approx(1.5)


def test_each_triangle_of_a_split_matrix_is_outlined_along_its_cells(study):
    """Each half traces the stepped edge of the cells it fills: the strict lower triangle of a 4 x 4 matrix runs 12 cell edges around, the bounding box of its three rows and columns."""
    halves = [_layer(triangle=t, outline=P.Outline()) for t in ("lower", "upper")]
    lower, upper = _outlines(study, halves)
    assert _length(lower) == pytest.approx(4 * (N - 1)) and _length(upper) == pytest.approx(4 * (N - 1))
    xs = np.concatenate([s[:, 0] for s in lower.get_segments()])
    ys = np.concatenate([s[:, 1] for s in lower.get_segments()])
    assert xs.min() == pytest.approx(-0.5) and xs.max() == pytest.approx(N - 1.5)
    assert ys.min() == pytest.approx(0.5) and ys.max() == pytest.approx(N - 0.5)


def test_an_undeclared_colour_and_width_take_the_ink_and_the_axes_weight(study):
    """Unset, the outline is drawn in the palette's ink at the axes' line weight."""
    from tvbo.report.plot import palette

    (rim,) = _outlines(study, [_layer(outline=P.Outline())])
    assert to_rgba(rim.get_colors()[0]) == pytest.approx(to_rgba(palette.color("ink")))
    assert rim.get_linewidths()[0] == pytest.approx(rim.axes.spines["left"].get_linewidth())


def test_an_outline_on_a_layer_that_paints_no_cells_is_refused(study):
    """A line or scatter layer has no cells to trace."""
    layer = P.Layer(
        used=P.DataRef(analysis="matrix", output="m", sel={"i": P.Argument(name="i", value=0)}),
        encoding={"x": "j"},
        outline=P.Outline(),
    )
    with pytest.raises(ValueError, match="`outline` traces the cells"):
        render_code(
            P.Figure(name="o", layout="a", panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=[layer])}), str(study)
        )

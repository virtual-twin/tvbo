"""The ``box`` mark: one box per category of a layer's categorical dimension, over the values along its other dimensions.

What a paper prints as the final loss of ten repetitions per method, or a speed-up per model over conditions. The box statistics are matplotlib's own (quartiles, median, whiskers to the furthest value within 1.5 interquartile ranges), each box sits at its category's label, the colour channel fills each box as a line fan colours its lines, and the lines take the theme's line width.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.script import render, render_code
from tvbo.report.figures.theme import fan_colors

METHODS = ["tuning", "gradient", "random"]
LOSS = np.array(
    [
        [0.074, 0.072, 0.073, 0.075, 0.068, 0.074, 0.073, 0.076, 0.072, 0.074],
        [0.073, 0.071, 0.077, 0.083, 0.068, 0.072, 0.075, 0.071, 0.077, 0.073],
        [0.090, 0.081, 0.085, 0.079, 0.088, 0.120, 0.084, 0.086, 0.083, 0.087],
    ]
)
"""Final losses of ten repetitions per method; the third method carries an outlier beyond its whiskers."""


@pytest.fixture
def study(tmp_path):
    """A study holding one analysis container with the losses on ``(method, repetition)``."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset(
        {"loss": (("method", "repetition"), LOSS)}, coords={"method": METHODS, "repetition": np.arange(LOSS.shape[1])}
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "losses"), engine="h5netcdf")
    return tmp_path


def _figure(encoding=None, style=None, theme=None):
    """One cartesian panel holding a box layer over the losses."""
    used = P.DataRef(analysis="losses", output="loss")
    layer = P.Layer(used=used, mark="box", encoding=P.Encoding(**(encoding or {"x": "method"})), style=style)
    return P.Figure(
        name="boxes",
        layout="a",
        theme=theme,
        panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=[layer])},
    )


def _boxes(fig):
    """The box patches the panel drew, left to right."""
    from matplotlib.patches import PathPatch

    ax = fig.axes[0]
    return sorted((p for p in ax.patches if isinstance(p, PathPatch)), key=lambda p: p.get_path().vertices[:, 0].min())


def test_one_box_per_category_at_its_label_with_matplotlibs_statistics(study):
    """Each category is one box at its own label, its median and quartiles those of the category's values, and its whiskers matplotlib's 1.5 interquartile-range rule."""
    fig = render(_figure(), str(study), str(study / "out.png"))
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == METHODS
    np.testing.assert_allclose(ax.get_xticks(), [0, 1, 2])
    boxes = _boxes(fig)
    assert len(boxes) == 3
    for i, values in enumerate(LOSS):
        q1, q3 = np.percentile(values, [25, 75])
        ys = boxes[i].get_path().vertices[:, 1]
        np.testing.assert_allclose([ys.min(), ys.max()], [q1, q3])
    medians = [line for line in ax.lines if len(line.get_ydata()) == 2 and line.get_ydata()[0] == line.get_ydata()[1]]
    assert any(np.isclose(m.get_ydata()[0], np.median(LOSS[2])) for m in medians)
    outliers = [line for line in ax.lines if line.get_marker() not in (None, "None", "") and len(line.get_ydata())]
    assert any(np.isclose(o.get_ydata(), 0.120).any() for o in outliers)


def test_the_colour_channel_fills_each_box_as_a_fan_colours_its_lines(study):
    """``color`` naming the categorical dimension fills each box in its entry's palette hue, the same hues a line fan over that dimension takes."""
    fig = render(_figure({"x": "method", "color": "method"}), str(study), str(study / "out.png"))
    expected = [to_rgba(c) for c in fan_colors(3)]
    np.testing.assert_allclose([b.get_facecolor() for b in _boxes(fig)], expected)


def test_a_layer_colour_fills_every_box(study):
    """``Style.color`` fills every box in the one colour, a palette role included."""
    fig = render(_figure(style=P.Style(color="highlight")), str(study), str(study / "out.png"))
    from tvbo.report.plot import palette

    assert {tuple(b.get_facecolor()) for b in _boxes(fig)} == {to_rgba(palette.highlight())}


def test_the_lines_take_the_themes_line_width(study):
    """Box, whiskers, caps and median are drawn at the theme's ``line_width``, not at matplotlib's own box-plot width."""
    fig = render(_figure(theme=P.Theme(line_width=2.5)), str(study), str(study / "out.png"))
    assert {b.get_linewidth() for b in _boxes(fig)} == {2.5}
    drawn = [line for line in fig.axes[0].lines if line.get_linestyle() != "None"]
    assert {line.get_linewidth() for line in drawn} == {2.5}
    fliers = [line for line in fig.axes[0].lines if line.get_linestyle() == "None"]
    assert {line.get_markeredgewidth() for line in fliers} == {2.5}


def test_a_layer_linewidth_draws_its_box_lines(study):
    """A layer's ``linewidth`` option draws box, whiskers, caps, median and outlier edges at that width over the theme's, as a published box plot drawn thinner than its lines asks."""
    style = P.Style(opts={"linewidth": {"value": 0.75}})
    fig = render(_figure(style=style, theme=P.Theme(line_width=2.5)), str(study), str(study / "out.png"))
    assert {b.get_linewidth() for b in _boxes(fig)} == {0.75}
    assert {line.get_linewidth() for line in fig.axes[0].lines if line.get_linestyle() != "None"} == {0.75}
    assert {line.get_markeredgewidth() for line in fig.axes[0].lines if line.get_linestyle() == "None"} == {0.75}


def test_a_box_layer_without_its_category_channel_is_refused(study):
    """A box is drawn per category along the dimension `x` names; without one there is nothing to draw it per."""
    with pytest.raises(ValueError, match="per category along"):
        render_code(_figure({"y": "loss"}), str(study), "out.png")


def test_a_colour_channel_on_another_dimension_is_refused(study):
    """A box summarises a category, so a colour that varies within it (one value per repetition) has no box to fill."""
    with pytest.raises(ValueError, match="repetition"):
        render(_figure({"x": "method", "color": "repetition"}), str(study), str(study / "out.png"))

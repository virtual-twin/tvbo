"""A table panel finished as a paper sets one: the row labels inside the panel's box, a heading row no taller than its headings need, the table's own type size and a fill under each column.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba
from matplotlib.table import Table

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot

STRATEGIES = ["exploration", "random", "guided"]


@pytest.fixture
def study(tmp_path):
    """A study holding one analysis container with two statistics along ``strategy``."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset(
        {"observation__mean": ("strategy", [0.842, 1.141, 0.753]), "observation__best": ("strategy", [0.767, 0.761, 0.698])},
        coords={"strategy": STRATEGIES},
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "strategies"), engine="h5netcdf")
    return tmp_path


COLUMNS = [
    {"label": "exploration", "title": "Best 1.0 %\nof Exploration", "color": "#d1ccb9", "fill": "#e2e0d4"},
    {"label": "random", "title": "Random ADAM", "color": "#ffea7f", "fill": "#fdf4b3"},
    {"label": "guided", "title": "Best 1.0 %\nADAM", "color": "#8095b2"},
]
ROWS = [{"label": "mean", "format": "{mean:.3f}"}, {"label": "best", "format": "{best:.3f}"}]


def _figure(height=60.0, **table):
    """A figure of one table panel *height* mm tall."""
    columns = table.pop("columns", COLUMNS)
    spec = {"dimension": "strategy", "columns": columns, "rows": ROWS, **table}
    return P.Figure(
        name="table",
        layout="a",
        width=120.0,
        height=height,
        panels={
            "a": P.Panel(panel_key="a", kind="table", table=spec, layers=[P.Layer(used=P.DataRef(analysis="strategies"))])
        },
    )


def _cells(study, height=60.0, **table):
    """The cells of one rendered table panel of *height* mm."""
    fig = bsplot.render(_figure(height, **table), str(study), str(study / "out.png"))
    (table,) = [c for ax in fig.axes for c in ax.get_children() if isinstance(c, Table)]
    return table.get_celld(), fig


def test_the_row_labels_stand_inside_the_panel_at_their_declared_width(study):
    """The label column takes the declared share of the panel from its left edge, and the columns share the rest equally."""
    cells, _ = _cells(study, row_label_width=0.25)
    assert cells[(1, -1)].get_x() == pytest.approx(0.0)
    assert cells[(1, -1)].get_width() == pytest.approx(0.25)
    assert [cells[(1, c)].get_x() for c in range(3)] == pytest.approx([0.25, 0.5, 0.75])
    assert cells[(1, 2)].get_x() + cells[(1, 2)].get_width() == pytest.approx(1.0)


def test_the_heading_row_is_one_row_tall_where_its_headings_fit(study):
    """Two-line headings that fit a body row's height leave the heading row at that height."""
    cells, _ = _cells(study, height=60.0)
    assert cells[(0, 0)].get_height() == pytest.approx(cells[(1, 0)].get_height())


def test_the_heading_row_grows_to_hold_headings_that_do_not_fit(study):
    """In a flat table two-line headings need more than a body row, and the heading row grows to hold them."""
    cells, fig = _cells(study, height=20.0)
    renderer = fig.canvas.get_renderer()
    heading, body = cells[(0, 0)], cells[(1, 0)]
    assert heading.get_height() > body.get_height()
    assert heading.get_text().get_window_extent(renderer).height <= heading.get_window_extent(renderer).height


def _beside_a_line(height):
    """A figure *height* mm tall of a titled table panel beside a titled line panel, which the layout engine shrinks after both are drawn."""
    table = P.Panel(
        panel_key="a",
        kind="table",
        title="Strategies",
        table={"dimension": "strategy", "columns": COLUMNS, "rows": ROWS},
        layers=[P.Layer(used=P.DataRef(analysis="strategies"))],
    )
    line = P.Panel(
        panel_key="b",
        kind="cartesian",
        title="Mean",
        xlabel="strategy",
        layers=[P.Layer(used=P.DataRef(analysis="strategies", output="mean"), mark="line", encoding={"x": "strategy"})],
    )
    return P.Figure(name="table", layout="ab", width=120.0, height=height, panels={"a": table, "b": line})


def test_the_heading_row_holds_its_headings_once_the_layout_has_placed_the_panel(study):
    """The heading row is sized to the panel the layout leaves each time the figure is drawn, so every heading keeps its margin of one line of its type inside its cell, measured on the draw that sized it."""
    fig = bsplot.render(_beside_a_line(35.0), str(study), str(study / "out.png"))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    (cells,) = [c.get_celld() for ax in fig.axes for c in ax.get_children() if isinstance(c, Table)]
    margin = renderer.points_to_pixels(cells[(0, 0)].get_text().get_fontsize())
    for column in range(len(COLUMNS)):
        heading = cells[(0, column)]
        room = heading.get_window_extent(renderer).height - heading.get_text().get_window_extent(renderer).height
        assert room == pytest.approx(margin) or room > margin


def test_headings_taller_than_the_laid_out_panel_are_refused(study):
    """The refusal judges the height the layout gives the panel, not the height it had when the table was drawn."""
    with pytest.raises(ValueError, match="no room for the body rows"):
        bsplot.render(_beside_a_line(25.0), str(study), str(study / "out.png"))


def test_the_table_text_takes_its_declared_scale(study):
    """`text_scale` sizes every cell's text as a multiple of the body size, the size of a table that declares none."""
    body = {c.get_text().get_fontsize() for c in _cells(study)[0].values()}
    cells, _ = _cells(study, text_scale=0.75)
    assert len(body) == 1
    assert [c.get_text().get_fontsize() for c in cells.values()] == pytest.approx([0.75 * body.pop()] * len(cells))


def test_each_columns_body_cells_take_its_fill(study):
    """A column's `fill` paints its body cells; its heading keeps its `color`, and a column without a fill stays unfilled."""
    cells, _ = _cells(study)
    assert cells[(1, 0)].get_facecolor() == pytest.approx(to_rgba("#e2e0d4"))
    assert cells[(2, 1)].get_facecolor() == pytest.approx(to_rgba("#fdf4b3"))
    assert cells[(0, 1)].get_facecolor() == pytest.approx(to_rgba("#ffea7f"))
    assert cells[(1, 2)].get_facecolor() == cells[(1, -1)].get_facecolor()


def test_a_row_label_width_outside_the_panel_is_refused(study):
    """The label column is a share of the panel, so a width of the whole panel or more leaves no room for the columns."""
    figure = _figure(row_label_width=1.0)
    with pytest.raises(ValueError, match="row_label_width"):
        bsplot.render(figure, str(study), str(study / "out.png"))


def test_unset_the_row_labels_stand_left_of_the_panel(study):
    """Without `row_label_width` the table fills the panel and its row labels stand outside, as the backend places them."""
    cells, _ = _cells(study)
    assert cells[(1, 0)].get_x() == pytest.approx(0.0)
    assert cells[(1, -1)].get_x() < 0.0
    assert np.isclose(sum(cells[(1, c)].get_width() for c in range(3)), 1.0)

"""The ``table`` panel: numbers set as a table, every cell read from a result by label.

What a paper prints as a comparison of strategies: one row per statistic, one column per strategy, each heading filled in its strategy's colour. The spec names the column dimension, the column labels and one format per row whose fields are the container's outputs, and nothing else, so every number in the table is read from the run.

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
STATS = {
    "mean": [0.842, 1.141, 0.753],
    "std": [0.056, 0.534, 0.065],
    "best": [0.767, 0.761, 0.698],
    "time": [910.0, 4460.0, 1470.0],
}
"""Per-strategy statistics, stored in the order of ``STRATEGIES``."""


@pytest.fixture
def study(tmp_path):
    """A study holding one analysis container with one output per statistic, each along ``strategy``."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset(
        {f"observation__{k}": ("strategy", np.asarray(v)) for k, v in STATS.items()}, coords={"strategy": STRATEGIES}
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "strategies"), engine="h5netcdf")
    return tmp_path


COLUMNS = [
    {"label": "guided", "title": "Best 1 % ADAM", "color": "palette.2"},
    {"label": "exploration", "title": "Best 1 % of Exploration", "color": "#d6d2c4"},
]
"""Two of the three strategies, declared in an order the container does not store them in."""

ROWS = [
    {"label": "mean (std)", "format": "{mean:.3f} ({std:.3f})"},
    {"label": "best", "format": "{best:.3f}"},
    {"label": "time [s]", "format": "{time:.1f}"},
]


def _figure(table=None, layers=None):
    """One table panel bound to the strategies container."""
    table = table or {"dimension": "strategy", "columns": COLUMNS, "rows": ROWS, "corner": "Metric \\ Strategy"}
    layers = layers if layers is not None else [P.Layer(used=P.DataRef(analysis="strategies"))]
    return P.Figure(
        name="table",
        layout="a",
        panels={"a": P.Panel(panel_key="a", kind="table", table=table, layers=layers)},
    )


def _table(fig) -> Table:
    """The one matplotlib table the figure holds."""
    tables = [c for ax in fig.axes for c in ax.get_children() if isinstance(c, Table)]
    assert len(tables) == 1
    return tables[0]


def test_every_cell_is_read_by_label_in_the_declared_order(study):
    """A column reads its numbers at its own label, whatever position the container stores it at; a row writes them in its declared format."""
    cells = _table(bsplot.render(_figure(), str(study), str(study / "out.png"))).get_celld()
    assert cells[(0, 0)].get_text().get_text() == "Best 1 % ADAM"
    assert cells[(0, 1)].get_text().get_text() == "Best 1 % of Exploration"
    assert [cells[(r, -1)].get_text().get_text() for r in (1, 2, 3)] == ["mean (std)", "best", "time [s]"]
    assert cells[(1, 0)].get_text().get_text() == "0.753 (0.065)"
    assert cells[(1, 1)].get_text().get_text() == "0.842 (0.056)"
    assert cells[(2, 0)].get_text().get_text() == "0.698"
    assert cells[(3, 1)].get_text().get_text() == "910.0"
    assert cells[(0, -1)].get_text().get_text() == "Metric \\ Strategy"


def test_each_heading_is_filled_in_its_columns_colour(study):
    """A heading's fill is its column's declared colour, a palette hue resolved against the palette in force."""
    from tvbo.report.plot import palette

    cells = _table(bsplot.render(_figure(), str(study), str(study / "out.png"))).get_celld()
    assert cells[(0, 0)].get_facecolor() == pytest.approx(to_rgba(palette.color("palette.2")))
    assert cells[(0, 1)].get_facecolor() == pytest.approx(to_rgba("#d6d2c4"))


def test_the_heading_row_holds_its_longest_heading(study):
    """A heading set on two lines stays inside its cell."""
    columns = [{"label": "guided", "title": "Best 1 %\nADAM"}, {"label": "exploration"}]
    fig = bsplot.render(_figure({"dimension": "strategy", "columns": columns, "rows": ROWS}), str(study), str(study / "o.png"))
    heading = _table(fig).get_celld()[(0, 0)]
    renderer = fig.canvas.get_renderer()
    assert heading.get_text().get_window_extent(renderer).height <= heading.get_window_extent(renderer).height


def test_a_positional_field_is_refused(study):
    """A format field is an output's name; ``{}`` or ``{0}`` would read whatever stands at a position."""
    rows = [{"label": "best", "format": "{:.3f}"}]
    with pytest.raises(ValueError, match="names no output"):
        bsplot.render(_figure({"dimension": "strategy", "columns": COLUMNS, "rows": rows}), str(study), str(study / "o.png"))


def test_a_label_the_dimension_does_not_hold_is_refused(study):
    """A column whose label is not along the dimension has no numbers to read."""
    columns = [{"label": "annealing"}]
    with pytest.raises(KeyError, match="annealing"):
        bsplot.render(_figure({"dimension": "strategy", "columns": columns, "rows": ROWS}), str(study), str(study / "o.png"))


def test_the_binding_is_one_layer_naming_where_and_nothing_else(study):
    """The rows name the outputs, so a layer's own `output`, a second layer or a mark would be accepted and then ignored; each is refused."""
    with pytest.raises(ValueError, match="output"):
        bsplot.render_code(_figure(layers=[P.Layer(used=P.DataRef(analysis="strategies", output="mean"))]), str(study))
    with pytest.raises(ValueError, match="one layer"):
        bsplot.render_code(_figure(layers=[P.Layer(used=P.DataRef(analysis="strategies"))] * 2), str(study))
    with pytest.raises(ValueError, match="mark"):
        bsplot.render_code(_figure(layers=[P.Layer(used=P.DataRef(analysis="strategies"), mark="line")]), str(study))


def test_a_table_on_another_kind_is_refused(study):
    """`table` says what a table panel prints; on a cartesian panel it would be accepted and ignored."""
    table = {"dimension": "strategy", "columns": COLUMNS, "rows": ROWS}
    panel = P.Panel(
        panel_key="a", kind="cartesian", table=table, layers=[P.Layer(used=P.DataRef(analysis="strategies", output="mean"))]
    )
    with pytest.raises(ValueError, match="sets what a `kind: table` panel prints"):
        bsplot.render_code(P.Figure(name="t", layout="a", panels={"a": panel}), str(study))

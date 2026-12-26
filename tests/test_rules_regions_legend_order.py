"""The marks a panel declares around its data: a region's outline drawn in its declared weight and dash, a rule drawn over the data, and a key listing its entries in a declared order.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot


@pytest.fixture
def study(tmp_path):
    """A study holding two rate traces over time."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    t = np.linspace(0.0, 1000.0, 50)
    ds = xr.Dataset(
        {"rate": (("series", "time"), np.stack([4 + np.sin(t / 50), 4 + np.cos(t / 70)]))},
        coords={"series": ["a", "b"], "time": t},
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "rates"), engine="h5netcdf")
    return tmp_path


def _layer(series, label=None):
    return P.Layer(
        used=P.DataRef(analysis="rates", output="rate", sel={"series": P.Argument(name="series", value=series)}),
        mark="line",
        label=label,
        encoding={"x": "time"},
    )


def _figure(layers, **panel):
    return P.Figure(name="r", layout="a", panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=layers, **panel)})


def _axes(study, layers, **panel):
    return bsplot.render(_figure(layers, **panel), str(study), str(study / "out.png")).axes[0]


def test_a_region_is_outlined_in_its_declared_weight_and_dash(study):
    """`width` and `dash` draw the window's outline, in its declared colour."""
    ax = _axes(
        study, [_layer("a")], regions=[{"bounds": [100, 300, 3.5, 4.5], "color": "#d3d3d3", "width": 1.5, "dash": "solid"}]
    )
    (box,) = [p for p in ax.patches if isinstance(p, Rectangle) and p is not ax.patch]
    assert box.get_linewidth() == pytest.approx(1.5)
    assert box.get_linestyle() == "solid"
    assert box.get_edgecolor() == pytest.approx(to_rgba("#d3d3d3"))


def test_an_undeclared_region_outline_keeps_its_fine_dash(study):
    """Unset, the outline is the 0.8 pt fine dash it always was."""
    ax = _axes(study, [_layer("a")], regions=[{"bounds": [100, 300, 3.5, 4.5]}])
    (box,) = [p for p in ax.patches if isinstance(p, Rectangle) and p is not ax.patch]
    assert box.get_linewidth() == pytest.approx(0.8) and box.get_linestyle() == (0, (3, 2))


def test_a_rule_above_the_data_is_drawn_over_the_traces(study):
    """`above: true` lifts the rule over every line; unset it stays beneath them."""
    rules = [
        {"orientation": "horizontal", "at": [4.0], "above": True, "label": "target"},
        {"orientation": "horizontal", "at": [3.0], "label": "floor"},
    ]
    ax = _axes(study, [_layer("a"), _layer("b")], rules=rules)
    rule = {line.get_label(): line for line in ax.lines}
    traces = [line for line in ax.lines if line.get_label() not in ("target", "floor")]
    assert rule["target"].get_zorder() > max(t.get_zorder() for t in traces)
    assert rule["floor"].get_zorder() < min(t.get_zorder() for t in traces)


def test_the_key_lists_its_declared_order_first(study):
    """A rule drawn after the traces is keyed first; the entries left out keep their drawn order."""
    rules = [{"orientation": "vertical", "at": [500.0], "label": "G = 15"}]
    ax = _axes(study, [_layer("a", "Max"), _layer("b", "Min")], rules=rules, legend={"loc": "upper left", "order": ["G = 15"]})
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["G = 15", "Max", "Min"]


def test_an_order_naming_no_entry_is_refused(study):
    """A label the key does not hold would be ordered nowhere."""
    figure = _figure([_layer("a", "Max")], legend={"order": ["Median"]})
    with pytest.raises(ValueError, match="Median"):
        bsplot.render(figure, str(study), str(study / "out.png"))

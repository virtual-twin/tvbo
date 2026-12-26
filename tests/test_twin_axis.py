"""A second y axis on a cartesian panel: layers declaring ``twin: true`` are drawn against it.

What a paper draws when two quantities over one abscissa need scales of their own, such as the largest Lyapunov exponent on the left and the FC correlation on the right over the coupling. The twin carries its own label, range, ticks, scale and colour, the theme's axis rule places it as it places the panel's own axes, and a legend on the panel keys the marks of both.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot

G = np.linspace(1.0, 30.0, 12)
LYAPUNOV = np.linspace(-0.016, 0.007, 12)
FC = np.linspace(0.01, 0.6, 12)


@pytest.fixture
def study(tmp_path):
    """A study holding one analysis container with both quantities over ``G``."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset({"lyapunov": ("G", LYAPUNOV), "fc": ("G", FC)}, coords={"G": G})
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "transition"), engine="h5netcdf")
    return tmp_path


def _figure(twin_y=None, twin=True, kind="cartesian", legend=None, theme=None):
    """One panel: the exponent on the panel's own axis and the correlation, with ``twin``, on the second one."""
    layers = [
        P.Layer(used=P.DataRef(analysis="transition", output="lyapunov"), mark="scatter", label="lambda", encoding={"x": "G"}),
        P.Layer(
            used=P.DataRef(analysis="transition", output="fc"), mark="scatter", label="r_FC", encoding={"x": "G"}, twin=twin
        ),
    ]
    panel = P.Panel(panel_key="a", kind=kind, ylabel="lambda_max", layers=layers, twin_y=twin_y, legend=legend)
    return P.Figure(name="twin", layout="a", theme=theme, panels={"a": panel})


def _host_and_twin(fig):
    """The panel's own axes and the second one sharing its x axis."""
    host = fig.axes[0]
    twins = [ax for ax in fig.axes if ax is not host and ax.get_shared_x_axes().joined(ax, host)]
    assert len(twins) == 1
    return host, twins[0]


def test_a_twin_layer_is_drawn_on_the_second_axis_with_its_declared_frame(study):
    """The correlation lands on the twin, the exponent stays on the panel's own axis, and the twin carries the label, range, ticks and colour declared for it."""
    twin_y = P.SecondAxis(label="r_FC", limits=[0.0, 0.75], ticks=[0.0, 0.25, 0.5, 0.75], color="#4169e1")
    fig = bsplot.render(_figure(twin_y), str(study), str(study / "out.png"))
    host, twin = _host_and_twin(fig)
    np.testing.assert_allclose(np.asarray(host.collections[0].get_offsets())[:, 1], LYAPUNOV)
    np.testing.assert_allclose(np.asarray(twin.collections[0].get_offsets())[:, 1], FC)
    assert twin.get_ylabel() == "r_FC" and host.get_ylabel() == "lambda_max"
    np.testing.assert_allclose(twin.get_ylim(), [0.0, 0.75])
    np.testing.assert_allclose(twin.get_yticks(), [0.0, 0.25, 0.5, 0.75])
    assert to_rgba(twin.yaxis.label.get_color()) == to_rgba("#4169e1")
    assert all(to_rgba(t.get_color()) == to_rgba("#4169e1") for t in twin.get_yticklabels())
    assert twin.yaxis.get_ticks_position() == "right"


def test_the_axis_rule_places_the_twin_as_it_places_the_panel(study):
    """Under a theme that re-places ticks on round values, the undeclared twin's ticks are re-placed too."""
    fig = bsplot.render(_figure(theme=P.Theme(ticks="round", max_ticks=4)), str(study), str(study / "out.png"))
    _host, twin = _host_and_twin(fig)
    ticks = [t for t in twin.get_yticks() if twin.get_ylim()[0] - 1e-9 <= t <= twin.get_ylim()[1] + 1e-9]
    assert 2 <= len(ticks) <= 4
    assert all(abs(t / 0.2 - round(t / 0.2)) < 1e-9 or abs(t / 0.1 - round(t / 0.1)) < 1e-9 for t in ticks)


def test_the_panels_legend_keys_the_marks_of_both_axes(study):
    """One key for the panel, holding the exponent and the correlation alike, drawn above the twin's marks."""
    fig = bsplot.render(_figure(legend="upper left"), str(study), str(study / "out.png"))
    host, twin = _host_and_twin(fig)
    keys = [ax.get_legend() for ax in (host, twin) if ax.get_legend() is not None]
    assert len(keys) == 1
    assert [t.get_text() for t in keys[0].get_texts()] == ["lambda", "r_FC"]


def test_a_second_axis_nothing_is_drawn_on_is_refused(study):
    """`twin_y` with no `twin: true` layer would describe an axis that is never drawn."""
    with pytest.raises(ValueError, match="twin"):
        bsplot.render_code(_figure(P.SecondAxis(label="r"), twin=None), str(study))


def test_a_twin_layer_off_a_cartesian_panel_is_refused(study):
    """Only a cartesian panel has a y axis to twin."""
    with pytest.raises(ValueError, match="cartesian"):
        bsplot.render_code(_figure(kind="heatmap"), str(study))

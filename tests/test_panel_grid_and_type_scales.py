"""One panel's own grid lines and type sizes, without changing any other panel of the figure.

``grid_lines`` stands horizontal or vertical lines at one panel's ticks, or clears the theme's grid from it; ``title_scale`` and ``legend_scale`` size one panel's title and legend as a multiple of the body size where the theme sizes every panel's.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot

BODY = 8.0


@pytest.fixture
def study(tmp_path):
    """A study holding two series in one analysis container."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset({"s": (("k", "t"), np.arange(10.0).reshape(2, 5))}, coords={"k": [0, 1], "t": np.arange(5)})
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "lines"), engine="h5netcdf")
    return tmp_path


def _layers():
    """Two labelled lines, one per entry of ``k``."""
    return [
        P.Layer(
            used=P.DataRef(analysis="lines", output="s", sel={"k": P.Argument(name="k", value=k)}),
            encoding={"x": "t"},
            label=f"k{k}",
        )
        for k in (0, 1)
    ]


def _figure(a=None, b=None, theme=None, kind_b="cartesian"):
    """Two titled line panels with a legend each; *a* and *b* add slots to each panel."""
    panel = {"kind": "cartesian", "layers": _layers(), "title": "title", "legend": "upper left"}
    second = panel if kind_b == "cartesian" else {"kind": kind_b, "colorbar": {"vmin": 0.0, "vmax": 1.0}}
    return P.Figure(
        name="panels",
        layout="ab",
        font_size=BODY,
        theme=theme or P.Theme(title_scale=1.0, legend_scale=1.0),
        panels={"a": P.Panel(panel_key="a", **{**panel, **(a or {})}), "b": P.Panel(panel_key="b", **{**second, **(b or {})})},
    )


def _gridded(ax):
    """Which of the axes' tick families carry grid lines, as ``(x, y)``."""
    return ax.xaxis.get_tick_params()["gridOn"], ax.yaxis.get_tick_params()["gridOn"]


def _render(study, figure):
    """Render *figure* and return its two panel axes."""
    fig = bsplot.render(figure, str(study), str(study / "out.png"))
    return fig.axes[0], fig.axes[1]


def test_horizontal_grid_lines_on_one_panel_alone(study):
    """`horizontal` grids the y ticks of its own panel; the panel beside it stays bare."""
    a, b = _render(study, _figure(a={"grid_lines": "horizontal"}))
    assert _gridded(a) == (False, True)
    assert _gridded(b) == (False, False)


def test_a_panel_clears_the_grid_the_theme_draws_everywhere(study):
    """Under a gridded theme, `none` clears one panel and `vertical` keeps only the lines at the x ticks of another."""
    theme = P.Theme(grid_lines=True, title_scale=1.0, legend_scale=1.0)
    a, b = _render(study, _figure(a={"grid_lines": "none"}, b={"grid_lines": "vertical"}, theme=theme))
    assert _gridded(a) == (False, False)
    assert _gridded(b) == (True, False)


def test_grid_lines_on_a_panel_without_data_axes_are_refused(study):
    """A colour bar has no ticks of its own to stand grid lines at."""
    with pytest.raises(ValueError, match="`grid_lines` stands lines"):
        bsplot.render_code(_figure(b={"grid_lines": "both"}, kind_b="colorbar"), str(study))


def test_a_panels_own_type_scales_size_its_title_and_legend_alone(study):
    """Panel a prints its title at 1.5 and its legend at 0.75 of the body size; panel b keeps the theme's sizes."""
    a, b = _render(study, _figure(a={"title_scale": 1.5, "legend_scale": 0.75}))
    assert a.title.get_fontsize() == pytest.approx(1.5 * BODY)
    assert [t.get_fontsize() for t in a.get_legend().get_texts()] == pytest.approx([0.75 * BODY] * 2)
    assert b.title.get_fontsize() == pytest.approx(BODY)
    assert [t.get_fontsize() for t in b.get_legend().get_texts()] == pytest.approx([BODY] * 2)


def test_a_scale_for_text_the_panel_does_not_print_is_refused(study):
    """A title scale on an untitled panel and a legend scale on a panel without a key would size nothing."""
    with pytest.raises(ValueError, match="`title_scale` sizes text this panel does not print"):
        bsplot.render_code(_figure(a={"title": None, "title_scale": 1.5}), str(study))
    with pytest.raises(ValueError, match="`legend_scale` sizes text this panel does not print"):
        bsplot.render_code(_figure(a={"legend": None, "legend_scale": 0.75}), str(study))

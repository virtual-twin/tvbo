"""The theme's line weights and tick direction reach the marks matplotlib does not take them from.

A colour bar is framed at a fixed weight and a standalone one ticked inward, a panel rule is drawn at a fixed weight, and a scatter point's outline takes neither the marker edge weight nor a marker edge colour from the rcParams those theme slots set. Each mark now takes the theme's ``axis_width``, ``tick_direction``, ``line_width``, ``marker_edge_width`` and ``marker_edge_color`` where the theme states them, and is drawn as before where it does not.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot


@pytest.fixture
def study(tmp_path):
    """A study holding a matrix and a series in one analysis container."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset(
        {"m": (("i", "j"), np.arange(16.0).reshape(4, 4)), "s": ("t", np.linspace(0.0, 1.0, 5))},
        coords={"i": np.arange(4), "j": np.arange(4), "t": np.arange(5)},
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "marks"), engine="h5netcdf")
    return tmp_path


def _series(**layer):
    """A layer drawing the series over ``t``."""
    return P.Layer(used=P.DataRef(analysis="marks", output="s"), encoding={"x": "t"}, **layer)


def _bars_figure(theme=None):
    """A heatmap with its own bar beside a standalone bar."""
    return P.Figure(
        name="bars",
        layout="ab",
        theme=theme,
        panels={
            "a": P.Panel(panel_key="a", kind="heatmap", layers=[P.Layer(used=P.DataRef(analysis="marks", output="m"))]),
            "b": P.Panel(panel_key="b", kind="colorbar", colorbar={"vmin": 0.0, "vmax": 1.0}),
        },
    )


def _bars(fig):
    """The attached bar's Colorbar and the standalone bar's axes."""
    attached = next(ax for ax in fig.axes if ax.get_label() == "<colorbar>")
    slot = next(ax for ax in fig.axes if ax.child_axes)
    return attached._colorbar, slot.child_axes[0]


def _render(study, figure):
    """Render *figure* and return the matplotlib figure."""
    return bsplot.render(figure, str(study), str(study / "out.png"))


def test_the_themes_axis_width_frames_every_colour_bar(study):
    """A declared axis weight frames a panel's bar and a standalone bar as it frames the axes."""
    attached, standalone = _bars(_render(study, _bars_figure(P.Theme(axis_width=0.88))))
    assert attached.outline.get_linewidth() == pytest.approx(0.88)
    assert standalone._colorbar.outline.get_linewidth() == pytest.approx(0.88)


def test_the_themes_tick_direction_ticks_a_standalone_bar(study):
    """A declared tick direction reaches the standalone bar, which is otherwise ticked inward."""
    _attached, standalone = _bars(_render(study, _bars_figure(P.Theme(tick_direction="out"))))
    assert standalone.yaxis.get_tick_params()["direction"] == "out"


def test_bars_under_a_theme_that_states_neither_are_drawn_as_before(study):
    """Unset, a panel's bar keeps its 0.5 pt frame and a standalone bar its 0.6 pt frame and inward ticks."""
    attached, standalone = _bars(_render(study, _bars_figure()))
    assert attached.outline.get_linewidth() == pytest.approx(0.5)
    assert standalone._colorbar.outline.get_linewidth() == pytest.approx(0.6)
    assert standalone.yaxis.get_tick_params()["direction"] == "in"


def _rules_figure(theme=None):
    """A line panel carrying one rule with no width and one with its own."""
    rules = [P.Rule(orientation="horizontal", at=[0.5]), P.Rule(orientation="vertical", at=[2.0], width=0.4)]
    return P.Figure(
        name="rules",
        layout="a",
        theme=theme,
        panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=[_series()], rules=rules)},
    )


def _rule_widths(fig):
    """The weights of the panel's horizontal and vertical rule."""
    ax = fig.axes[0]
    flat = [
        line
        for line in ax.lines
        if len(set(np.asarray(line.get_ydata(), dtype=float))) == 1 and line.get_transform() != ax.transData
    ]
    upright = [line for line in ax.lines if len(set(np.asarray(line.get_xdata(), dtype=float))) == 1 and line not in flat]
    return flat[0].get_linewidth(), upright[0].get_linewidth()


def test_a_rule_without_a_width_takes_the_themes_line_width(study):
    """`Rule.width` unset takes the theme's `line_width`, as the schema states; a width of its own wins."""
    assert _rule_widths(_render(study, _rules_figure(P.Theme(line_width=1.3)))) == pytest.approx((1.3, 0.4))


def test_a_rule_under_a_theme_without_a_line_width_is_drawn_as_before(study):
    """Unset on both, the rule keeps the renderer's 0.7 pt."""
    assert _rule_widths(_render(study, _rules_figure())) == pytest.approx((0.7, 0.4))


def _markers_figure(theme, scatter_opts=None):
    """A scatter of the series beside the same series as a line with markers."""
    scatter = _series(mark="scatter", style=P.Style(color="#4169e1", opts=scatter_opts or {}))
    line = _series(style=P.Style(opts={"marker": P.Argument(name="marker", value="o")}))
    return P.Figure(
        name="markers",
        layout="ab",
        theme=theme,
        panels={
            "a": P.Panel(panel_key="a", kind="cartesian", layers=[scatter]),
            "b": P.Panel(panel_key="b", kind="cartesian", layers=[line]),
        },
    )


def test_the_themes_marker_edge_outlines_scatter_points_and_line_markers(study):
    """`marker_edge_color` and `marker_edge_width` outline a scatter's points, coloured by their layer, and a line's markers alike, a palette role resolved to its colour."""
    from tvbo.report.plot import palette

    fig = _render(study, _markers_figure(P.Theme(marker_edge_color="highlight", marker_edge_width=0.9)))
    points, line = fig.axes[0].collections[0], fig.axes[1].lines[0]
    edge = to_rgba(palette.color("highlight"))
    assert to_rgba(points.get_edgecolor()[0]) == pytest.approx(edge)
    assert points.get_linewidths()[0] == pytest.approx(0.9)
    assert to_rgba(line.get_markeredgecolor()) == pytest.approx(edge)
    assert line.get_markeredgewidth() == pytest.approx(0.9)


def test_a_layers_own_outline_weight_wins_over_the_themes(study):
    """A scatter layer stating `linewidths` keeps it."""
    opts = {"linewidths": P.Argument(name="linewidths", value=0.2)}
    fig = _render(study, _markers_figure(P.Theme(marker_edge_width=0.9), opts))
    assert fig.axes[0].collections[0].get_linewidths()[0] == pytest.approx(0.2)


def test_a_figures_theme_does_not_reach_the_next_figure_rendered(tmp_path):
    """A study's figures render one after another in one process, so the settings one figure's script makes are undone before the next one starts."""
    import matplotlib

    def settings():
        return {k: v for k, v in matplotlib.rcParams.items() if k != "backend"}

    before = settings()
    figure = P.Figure(
        name="edge",
        layout="a",
        panel_numbers=False,
        theme={"opts": {"figure.subplot.left": 0.0, "figure.subplot.right": 1.0}},
        panels={"a": P.Panel(panel_key="a", kind="colorbar", colorbar={"colormap": "viridis", "vmin": 0.0, "vmax": 1.0})},
    )
    drawn = bsplot.render(figure, str(tmp_path), str(tmp_path / "edge.png"))
    assert (drawn.subplotpars.left, drawn.subplotpars.right) == (0.0, 1.0), "the figure itself is drawn under its theme"
    assert settings() == before

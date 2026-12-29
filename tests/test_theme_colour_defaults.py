"""Where a figure's default colour map and line colours come from.

A figure that names no colour takes its theme's: ``colormaps.sequential`` is the map an undeclared field is painted with, and ``[base] + palette`` is the cycle an undeclared line is drawn from, whether the theme is the figure's own or its study's. A study ``.mplstyle`` is a layer underneath the theme, so the colours it sets are replaced by the theme's, the shipped one included; a cycle the palette's ``[base] + palette`` shape cannot state is the theme's ``opts`` to give, which beats every slot.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.script import render
from tvbo.report.figures.theme import adopt_theme

CYCLE = ["#4169e1", "#ffd700", "#2f2f2f"]


@pytest.fixture
def study(tmp_path):
    """A study holding a matrix and two series, and a style sheet setting a colour map and a cycle of its own."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset(
        {"m": (("i", "j"), np.arange(9.0).reshape(3, 3)), "s": (("k", "t"), np.arange(6.0).reshape(2, 3))},
        coords={"i": np.arange(3), "j": np.arange(3), "k": [0, 1], "t": np.arange(3)},
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "colours"), engine="h5netcdf")
    (tmp_path / "study.mplstyle").write_text("image.cmap: magma\naxes.prop_cycle: cycler('color', ['ff0000', '00ff00'])\n")
    return tmp_path


def _figure(theme=None, style=None):
    """A heatmap with no colour map named, beside two unstyled lines."""
    lines = [
        P.Layer(used=P.DataRef(analysis="colours", output="s", sel={"k": P.Argument(name="k", value=k)}), encoding={"x": "t"})
        for k in (0, 1)
    ]
    return P.Figure(
        name="colours",
        layout="ab",
        theme=theme,
        style=style or [],
        panels={
            "a": P.Panel(panel_key="a", kind="heatmap", layers=[P.Layer(used=P.DataRef(analysis="colours", output="m"))]),
            "b": P.Panel(panel_key="b", kind="cartesian", layers=lines),
        },
    )


def _drawn(fig):
    """The colour map name of the heatmap and the colours of the two lines."""
    mesh = next(c for c in fig.axes[0].collections if type(c).__name__ == "QuadMesh")
    return mesh.get_cmap().name, [to_rgba(line.get_color()) for line in fig.axes[1].lines]


def test_the_figures_theme_sets_the_colour_map_and_the_cycle(study):
    """``colormaps.sequential`` paints the field and ``[base] + palette`` colours the lines."""
    theme = P.Theme(colormaps={"sequential": "cividis"}, base=CYCLE[0], palette=CYCLE[1:])
    cmap, lines = _drawn(render(_figure(theme), str(study), str(study / "out.png")))
    assert cmap == "cividis"
    assert lines == [to_rgba(c) for c in CYCLE[:2]]


def test_the_studys_theme_sets_them_for_every_figure(study):
    """A study's theme reaches each of its figures, which declares no colour of its own."""
    figure = adopt_theme(_figure(), P.Theme(colormaps={"sequential": "cividis"}, base=CYCLE[0], palette=CYCLE[1:]))
    cmap, lines = _drawn(render(figure, str(study), str(study / "out.png")))
    assert cmap == "cividis"
    assert lines == [to_rgba(c) for c in CYCLE[:2]]


def test_a_style_sheet_under_the_theme_does_not_set_them(study):
    """The colours a ``.mplstyle`` sets are replaced by the theme in force, the shipped one when the figure declares none."""
    from tvbo.report.plot import palette

    cmap, lines = _drawn(render(_figure(style=[str(study / "study.mplstyle")]), str(study), str(study / "out.png")))
    assert cmap == palette.DEFAULT["colormaps"]["sequential"]
    assert lines == [to_rgba(c) for c in palette.cycle()[:2]]


def test_the_themes_raw_settings_give_a_cycle_the_palette_cannot_state(study):
    """``opts`` beats every slot, so a cycle whose first colour is also a hue is stated there."""
    theme = P.Theme(
        opts={
            "axes.prop_cycle": P.Argument(name="axes.prop_cycle", value=f"cycler('color', {CYCLE!r})"),
            "image.cmap": P.Argument(name="image.cmap", value="cividis"),
        }
    )
    cmap, lines = _drawn(render(_figure(theme), str(study), str(study / "out.png")))
    assert cmap == "cividis"
    assert lines == [to_rgba(c) for c in CYCLE[:2]]

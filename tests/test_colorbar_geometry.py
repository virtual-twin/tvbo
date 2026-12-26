"""A colour bar's length and its clipped ends, declared on a panel's bar and on a standalone ``kind: colorbar`` slot alike.

``shrink`` is the bar's length as a fraction of what it would otherwise take, matplotlib's own word for it; ``extend`` ends the bar in an arrow where the colour scale is clipped, so a field whose largest values all take the top colour says so.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot

FIELD = np.linspace(0.0, 1.0, 36).reshape(6, 6)


@pytest.fixture
def study(tmp_path):
    """A study holding one analysis container with a single 2-D output."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset({"w": (("i", "j"), FIELD)}, coords={"i": np.arange(6), "j": np.arange(6)})
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "field"), engine="h5netcdf")
    return tmp_path


def _figure(bar=None, scale=None):
    """A heatmap clipped at 0.5 with its own bar (``bar``) beside a standalone scale slot (``scale``)."""
    layer = P.Layer(
        used=P.DataRef(analysis="field", output="w"), style=P.Style(opts={"vmax": P.Argument(name="vmax", value=0.5)})
    )
    return P.Figure(
        name="bars",
        layout="ab",
        layout_engine="none",
        panels={
            "a": P.Panel(panel_key="a", kind="heatmap", layers=[layer], colorbar=bar or {}),
            "b": P.Panel(panel_key="b", kind="colorbar", colorbar={"vmin": 0.0, "vmax": 0.5, **(scale or {})}),
        },
    )


def _bars(fig):
    """The panel's attached colour bar axes and the standalone slot's bar axes."""
    attached = next(ax for ax in fig.axes if ax.get_label() == "<colorbar>")
    slot = next(ax for ax in fig.axes if ax.child_axes)
    return attached, slot, slot.child_axes[0]


def _height(ax):
    """The drawn height of *ax* in figure fractions."""
    return ax.get_position().height


def test_shrink_shortens_the_panels_bar(study):
    """A bar declared at half length runs half the height of the cell its panel stands in, as matplotlib's ``shrink`` reads it."""
    fig = bsplot.render(_figure(bar={"shrink": 0.5}), str(study), str(study / "half.png"))
    cell = fig.axes[0].get_subplotspec().get_position(fig)
    assert _height(_bars(fig)[0]) == pytest.approx(0.5 * cell.height, rel=1e-3)


def test_shrink_sets_a_standalone_bars_length_within_its_cell(study):
    """A standalone bar's length is that fraction of its slot, centred in it."""
    _a, slot, bar = _bars(bsplot.render(_figure(scale={"shrink": 0.9}), str(study), str(study / "out.png")))
    assert _height(bar) == pytest.approx(0.9 * _height(slot), rel=1e-3)
    centre = slot.get_position().y0 + 0.5 * _height(slot)
    assert bar.get_position().y0 + 0.5 * _height(bar) == pytest.approx(centre, rel=1e-3)


@pytest.mark.parametrize("end", ["max", "both"])
def test_extend_ends_the_bar_in_an_arrow(study, end):
    """``extend`` is passed to the bar, on a panel's bar and on a standalone one alike."""
    fig = bsplot.render(_figure(bar={"extend": end}, scale={"extend": end}), str(study), str(study / "out.png"))
    attached, _slot, standalone = _bars(fig)
    assert attached._colorbar.extend == end
    assert standalone._colorbar.extend == end


def test_an_undeclared_bar_keeps_its_default_geometry(study):
    """Unset, neither slot changes what is drawn: the bar runs its default length and has no arrow."""
    attached, slot, bar = _bars(bsplot.render(_figure(), str(study), str(study / "out.png")))
    assert attached._colorbar.extend == "neither"
    assert _height(bar) == pytest.approx(0.64 * _height(slot), rel=1e-3)

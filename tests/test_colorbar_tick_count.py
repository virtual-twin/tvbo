"""A colour bar ticked by count: that many values evenly spaced from its lower end to its upper end, written to its declared decimals, as a paper marks the range of a landscape with ten ticks.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot

LOW, HIGH = 0.52, 0.97


@pytest.fixture
def study(tmp_path):
    """A study holding one landscape spanning 0.52 to 0.97."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    values = np.linspace(LOW, HIGH, 12).reshape(3, 4)
    ds = xr.Dataset({"loss": (("w", "G"), values)}, coords={"w": np.arange(3.0), "G": np.arange(4.0)})
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "landscape"), engine="h5netcdf")
    return tmp_path


def _used():
    return P.DataRef(analysis="landscape", output="loss")


def _bar(fig):
    """The colour-bar axes of a rendered figure, a panel's or the one inside a `kind: colorbar` slot."""
    return next(a for ax in fig.axes for a in (ax, *ax.child_axes) if hasattr(a, "_colorbar"))


def _drawn(study, figure):
    fig = bsplot.render(figure, str(study), str(study / "out.png"))
    bar = _bar(fig)
    return list(bar.get_yticks()), [t.get_text() for t in bar.get_yticklabels()]


def test_a_panels_bar_carries_the_counted_ticks_at_its_decimals(study):
    """Ten ticks run from the smallest to the largest value of the field, each written to two decimals."""
    layer = P.Layer(used=_used(), encoding={"x": "G", "y": "w"})
    panel = P.Panel(panel_key="a", kind="heatmap", colorbar={"tick_count": 10, "decimals": 2}, layers=[layer])
    ticks, labels = _drawn(study, P.Figure(name="c", layout="a", panels={"a": panel}))
    assert ticks == pytest.approx(np.linspace(LOW, HIGH, 10))
    assert labels == [f"{v:.2f}" for v in np.linspace(LOW, HIGH, 10)]


def test_a_standalone_bar_carries_the_counted_ticks(study):
    """A `kind: colorbar` slot counts its ticks over the scale it spans, its declared limits here."""
    panel = P.Panel(panel_key="a", kind="colorbar", colorbar={"vmin": 1.9, "vmax": 12.2, "tick_count": 10, "decimals": 1})
    ticks, labels = _drawn(study, P.Figure(name="c", layout="a", panels={"a": panel}))
    assert ticks == pytest.approx(np.linspace(1.9, 12.2, 10))
    assert labels[:3] == ["1.9", "3.0", "4.2"]


@pytest.mark.parametrize(
    ("bar", "match"), [({"tick_count": 4, "ticks": [0.6, 0.8]}, "`ticks`"), ({"tick_count": 1}, "at least 2")]
)
def test_a_count_beside_declared_ticks_or_below_two_is_refused(study, bar, match):
    """A count places the ticks a declared list would place, and one tick spans no range."""
    layer = P.Layer(used=_used(), encoding={"x": "G", "y": "w"})
    panel = P.Panel(panel_key="a", kind="heatmap", colorbar=bar, layers=[layer])
    with pytest.raises(ValueError, match=match):
        bsplot.render(P.Figure(name="c", layout="a", panels={"a": panel}), str(study), str(study / "out.png"))

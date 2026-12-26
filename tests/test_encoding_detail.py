"""The `detail` channel: a line layer split along a dimension into one line per entry, every one in the layer's own style and keyed once, as a paper draws the repetitions of a fit in the colour of their method.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot

REPS, STEPS = 4, 6


@pytest.fixture
def study(tmp_path):
    """Loss trajectories of four repetitions, each on its own wall-time axis."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    wall = np.arange(1, REPS + 1)[:, None] * np.linspace(0.0, 1.0, STEPS)[None, :]
    ds = xr.Dataset(
        {"loss": (("repetition", "step"), np.exp(-wall))},
        coords={"repetition": np.arange(REPS), "step": np.arange(STEPS), "wall_time": (("repetition", "step"), wall)},
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "trajectories"), engine="h5netcdf")
    return tmp_path


def _figure(encoding, mark="line"):
    layer = P.Layer(
        used=P.DataRef(analysis="trajectories", output="loss"),
        mark=mark,
        label="Loss-Based",
        encoding=encoding,
        style=P.Style(color="#4169e1", opacity=0.25),
    )
    return P.Figure(name="d", layout="a", panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=[layer], legend=True)})


def test_one_line_per_entry_in_one_colour_keyed_once(study):
    """Four repetitions draw four lines in the layer's colour and opacity, each against its own wall time, and the key holds the layer once."""
    ax = bsplot.render(_figure({"x": "wall_time", "detail": "repetition"}), str(study), str(study / "out.png")).axes[0]
    assert len(ax.lines) == REPS
    assert {to_rgba(line.get_color(), line.get_alpha()) for line in ax.lines} == {to_rgba("#4169e1", 0.25)}
    assert [line.get_xdata()[-1] for line in ax.lines] == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Loss-Based"]


@pytest.mark.parametrize(
    ("encoding", "mark", "match"),
    [
        ({"x": "wall_time", "detail": "repetition", "color": "repetition"}, "line", "`color`"),
        ({"x": "wall_time", "detail": "repetition"}, "scatter", "`line`"),
        ({"x": "wall_time", "detail": "seed"}, "line", "seed"),
    ],
)
def test_a_detail_that_cannot_split_the_layer_is_refused(study, encoding, mark, match):
    """Beside a colour channel the parts would be told apart after all, a scatter has no lines to split, and a missing dimension names nothing to split along."""
    with pytest.raises(ValueError, match=match):
        bsplot.render(_figure(encoding, mark), str(study), str(study / "out.png"))

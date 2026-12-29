"""Tick labels as a paper prints them: a category's own text in place of its stored label, each tick in the fewest digits that state it, and a tick label size per axis.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.script import render

NODES = ["L.A", "L.B", "R.A", "R.B"]
SHORTEST = P.Theme(tick_format="shortest")


@pytest.fixture
def study(tmp_path):
    """Runtime ratios of five models in two conditions, a series over a log-spaced count and a matrix over four named nodes."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset(
        {
            "ratio": (("condition", "model"), np.array([[40.0, 60.0, 90.0, 45.0, 52.0], [8.0, 12.0, 20.0, 11.0, 9.0]])),
            "time": ("n", [500.0, 120.0, 30.0]),
            "fc": (("node_i", "node_j"), np.arange(16.0).reshape(4, 4)),
        },
        coords={
            "condition": ["without_delay", "with_delay"],
            "model": list("ABCDE"),
            "n": [1.0, 10.0, 100.0],
            "node_i": NODES,
            "node_j": NODES,
        },
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "speedup"), engine="h5netcdf")
    return tmp_path


def _axes(study, layer, theme=None, kind="cartesian", **panel):
    figure = P.Figure(
        name="t", layout="a", theme=theme, panels={"a": P.Panel(panel_key="a", kind=kind, layers=[layer], **panel)}
    )
    return render(figure, str(study), str(study / "out.png")).axes[0]


def _boxes():
    return P.Layer(used=P.DataRef(analysis="speedup", output="ratio"), mark="box", encoding={"x": "condition"})


def _matrix():
    return P.Layer(used=P.DataRef(analysis="speedup", output="fc"), encoding={"x": "node_j", "y": "node_i"})


def _series():
    return P.Layer(used=P.DataRef(analysis="speedup", output="time"), mark="line", encoding={"x": "n"})


def test_a_category_prints_its_declared_text_at_its_own_tick(study):
    """Each category keeps its place; the text keyed by its label replaces the label, a newline breaking it."""
    texts = {"with_delay": "TVB/JAX\ndelay", "without_delay": "TVB/JAX\nno delay"}
    ax = _axes(study, _boxes(), xticklabels=texts)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["TVB/JAX\nno delay", "TVB/JAX\ndelay"]


def test_a_key_the_axis_does_not_print_is_refused(study):
    """A key naming no category would print nowhere."""
    with pytest.raises(ValueError, match="no_delay"):
        _axes(study, _boxes(), xticklabels={"no_delay": "TVB/JAX no delay"})


def test_shortest_writes_each_tick_in_the_digits_it_needs(study):
    """Integers lose their `.0` while a tick that needs a decimal keeps it."""
    ax = _axes(study, _boxes(), yticks=[0.0, 12.5, 47.6, 100.0], ytick_format="shortest")
    assert [t.get_text() for t in ax.get_yticklabels()] == ["0", "12.5", "47.6", "100"]


def test_shortest_on_a_log_axis_writes_plain_powers(study):
    """On a log axis the decades print as 1, 10, 100, not as powers of ten."""
    ax = _axes(study, _series(), xscale="log", xticks=[1.0, 10.0, 100.0], xtick_format="shortest")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "10", "100"]


def test_repr_writes_each_tick_as_python_prints_the_float(study):
    """`repr` prints a log axis's ticks as `str(float)` does, the labels seaborn draws from a float index: `1e-05`, `0.01`, `10.0`."""
    ax = _axes(study, _series(), xscale="log", xticks=[1.0e-05, 0.01, 10.0], xtick_format="repr")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1e-05", "0.01", "10.0"]


def test_a_theme_writes_every_axis_shortest(study):
    """A theme's `tick_format: shortest` reaches every axis that states no format of its own."""
    ax = _axes(study, _boxes(), theme=P.Theme(tick_format="shortest"), yticks=[0.0, 12.5, 100.0])
    assert [t.get_text() for t in ax.get_yticklabels()] == ["0", "12.5", "100"]


def test_a_theme_writes_every_axis_repr(study):
    """A theme's `tick_format: repr` reaches every axis that states no format of its own, as `shortest` does."""
    ax = _axes(study, _boxes(), theme=P.Theme(tick_format="repr"), yticks=[0.0, 12.5, 100.0])
    assert [t.get_text() for t in ax.get_yticklabels()] == ["0.0", "12.5", "100.0"]


def test_a_theme_writing_shortest_leaves_category_labels_as_printed(study):
    """The theme's number notation reaches the numeric axis of a box plot and leaves its category axis printing the categories."""
    ax = _axes(study, _boxes(), theme=SHORTEST, yticks=[0.0, 12.5, 100.0])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["without_delay", "with_delay"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["0", "12.5", "100"]


def test_a_theme_writing_shortest_leaves_a_heatmaps_node_labels_as_printed(study):
    """A matrix labelled by node keeps its node names on both axes under the theme's number notation."""
    ax = _axes(study, _matrix(), theme=SHORTEST, kind="heatmap")
    assert [t.get_text() for t in ax.get_xticklabels()] == NODES
    assert [t.get_text() for t in ax.get_yticklabels()] == NODES


def test_a_declared_shortest_leaves_category_labels_as_printed(study):
    """A panel's own `xtick_format: shortest` on a category axis has no numbers to write and leaves the categories printed."""
    ax = _axes(study, _boxes(), xtick_format="shortest")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["without_delay", "with_delay"]


def test_declared_category_texts_stand_under_a_theme_writing_shortest(study):
    """`xticklabels` keyed by category names finds them on the axis under the theme's number notation and prints its texts."""
    texts = {"with_delay": "TVB/JAX\ndelay", "without_delay": "TVB/JAX\nno delay"}
    ax = _axes(study, _boxes(), theme=SHORTEST, xticklabels=texts)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["TVB/JAX\nno delay", "TVB/JAX\ndelay"]


def test_each_axis_takes_its_own_tick_label_size(study):
    """`xtick_size` sizes the x tick labels alone, over the panel's `tick_size`, which the y axis keeps."""
    ax = _axes(study, _boxes(), tick_size=8.0, xtick_size=6.2)
    assert [t.get_fontsize() for t in ax.get_xticklabels()] == pytest.approx([6.2] * len(ax.get_xticklabels()))
    assert [t.get_fontsize() for t in ax.get_yticklabels()] == pytest.approx([8.0] * len(ax.get_yticklabels()))

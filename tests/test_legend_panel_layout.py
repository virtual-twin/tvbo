"""A ``kind: legend`` key takes no part in the layout, so the axes beside it keep their size whatever the key holds.

A key may spread into the margins around its slot, as Schirner2023 Fig. 3's "noise" key stands taller than the axes beside it. One that runs into another panel or off the figure is refused naming both, and a trimmed save keeps the whole key.

Self-contained: legend panels only, rendered under Agg.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import blocks
from tvbo.report.figures.blocks import _out_of_layout, refuse_colliding_blocks
from tvbo.report.figures.script import render


@pytest.fixture(autouse=True)
def _close_figures():
    """Each render leaves its figure open for the assertions; close them all after the test."""
    yield
    plt.close("all")


def _figure(entries: int, layout: str = "ab\n..", height: float = 40.0, a=None, **key):
    """Two slots in a constrained layout, the right one a key of *entries* entries hung from its slot's top, over an empty row it may spread into."""
    labels = [str(i) for i in range(entries)]
    return P.Figure(
        name="keys",
        layout=layout,
        layout_engine="constrained",
        width=60.0,
        height=height,
        panel_numbers=False,
        panels={
            "a": a or P.Panel(panel_key="a", kind="legend", legend={"labels": ["one"]}),
            "b": P.Panel(panel_key="b", kind="legend", legend={"labels": labels, "loc": "upper left", **key}),
        },
    )


def _render(tmp_path, figure, name="keys"):
    """Render *figure*, returning it and the size in pixels of the file it saved."""
    from PIL import Image

    fig = render(figure, str(tmp_path), str(tmp_path / f"{name}.png"))
    with Image.open(tmp_path / f"{name}.png") as saved:
        return fig, saved.size


def test_a_key_taller_than_its_slot_leaves_the_axes_beside_it_their_size(tmp_path):
    """The left slot is as tall beside a six-entry key, which hangs into the empty row below, as beside a one-entry key."""
    alone = _render(tmp_path, _figure(1), "one")[0].axes[0].get_position()
    beside = _render(tmp_path, _figure(6), "six")[0].axes[0].get_position()
    assert beside.height == pytest.approx(alone.height, rel=1e-6)
    assert beside.y0 == pytest.approx(alone.y0, rel=1e-6)


def test_the_key_takes_no_part_in_the_layout(tmp_path):
    assert not _render(tmp_path, _figure(3))[0].axes[1].get_legend().get_in_layout()


def test_a_trimmed_save_keeps_the_whole_key(tmp_path):
    """The empty row below is trimmed away unless the key hanging into it holds it in the file."""
    fig, (_, height) = _render(tmp_path, _figure(6), "six")
    key = fig.axes[1].get_legend().get_window_extent()
    assert height >= key.height * fig.get_dpi() / fig.dpi
    assert height > _render(tmp_path, _figure(1), "one")[1][1]


def test_a_key_that_runs_off_the_figure_is_refused(tmp_path):
    with pytest.raises(ValueError, match="panel b: its key runs off the figure"):
        _render(tmp_path, _figure(12, layout="ab", height=20.0))


def test_a_key_that_runs_into_another_panel_is_refused(tmp_path):
    """A key set right in its slot and wider than it reaches over the colour bar beside it."""
    bar = P.Panel(panel_key="a", kind="colorbar", colorbar={"colormap": "viridis", "vmin": 0.0, "vmax": 1.0})
    with pytest.raises(ValueError, match="panel b: its key runs into panel a"):
        _render(
            tmp_path,
            _figure(1, layout="ab", height=20.0, a=bar, labels=["an entry label wider than its slot"], loc="center right"),
        )


@pytest.mark.parametrize("y, refused", [(2.0, False), (3.5, True)])
def test_a_block_is_judged_against_each_piece_a_panel_prints(y, refused):
    """A block under a heading its neighbour carries well above its axes stands in a gap of that panel, not inside it; one over the heading runs into it."""
    fig = plt.figure(figsize=(4.0, 4.0), dpi=100)
    slot = fig.add_axes((0.05, 0.05, 0.4, 0.9), label="q")
    panel = fig.add_axes((0.55, 0.05, 0.4, 0.2), label="n")
    slot.set_axis_off()
    panel.text(0.5, 3.5, "heading", transform=panel.transAxes, ha="center", va="center")
    _out_of_layout(slot.text(0.5, y, "block", transform=panel.transAxes, ha="center", va="center"))
    if refused:
        with pytest.raises(ValueError, match="panel q: its equations run into panel n"):
            refuse_colliding_blocks(fig)
    else:
        refuse_colliding_blocks(fig)


def test_a_key_in_an_inset_stands_inside_the_panel_holding_it():
    """A key drawn in an inset over a panel's plotted line is the panel's own, not a neighbour's."""
    fig = plt.figure(figsize=(4.0, 4.0), dpi=100)
    host = fig.add_axes((0.1, 0.1, 0.8, 0.8), label="a")
    host.plot([0, 1], [0, 1])
    inset = host.inset_axes([0.6, 0.6, 0.35, 0.35])
    inset.set_axis_off()
    inset.plot([0], [0], label="one")
    _out_of_layout(inset.legend(loc="center"))
    refuse_colliding_blocks(fig)


@pytest.mark.parametrize("x, refused", [(0.5, False), (1.6, True)])
def test_a_block_in_a_grid_cell_is_judged_against_the_cells_beside_it(x, refused):
    """Equations in one cell of a grid stand inside the grid; reaching into the next cell runs into it, and the message names the grid's panel."""
    fig = plt.figure(figsize=(4.0, 2.0), dpi=100)
    grid = fig.add_axes((0.05, 0.05, 0.9, 0.9), label="b")
    grid.set_axis_off()
    first, second = grid.inset_axes([0.0, 0.0, 0.45, 1.0]), grid.inset_axes([0.55, 0.0, 0.45, 1.0])
    first.set_axis_off()
    second.plot([0, 1], [0, 1])
    _out_of_layout(first.text(x, 0.5, "equations", transform=first.transAxes, ha="center", va="center"))
    if refused:
        with pytest.raises(ValueError, match="panel b: its equations run into panel b"):
            refuse_colliding_blocks(fig)
    else:
        refuse_colliding_blocks(fig)


def test_a_movie_checks_its_key_on_its_first_frame_only(tmp_path, monkeypatch):
    """Every frame of a movie shares one layout, so the key is checked against its neighbours once, not once per frame."""
    import numpy as np
    import xarray as xr

    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    course = xr.Dataset({"v": (("t", "x"), np.arange(8.0).reshape(4, 2))}, coords={"t": np.arange(4), "x": [0.0, 1.0]})
    course.to_netcdf(analysis_container_path(results, "course"), engine="h5netcdf")
    calls = []
    check = refuse_colliding_blocks
    monkeypatch.setattr(blocks, "refuse_colliding_blocks", lambda fig: calls.append(check(fig)))
    line = P.Panel(
        panel_key="a",
        kind="cartesian",
        layers=[P.Layer(used=P.DataRef(analysis="course", output="v"), encoding=P.Encoding(x="x"))],
    )
    figure = P.Figure(
        name="course",
        layout="ab",
        width=60.0,
        height=30.0,
        panel_numbers=False,
        animation=P.Animation(over="t", frames=3),
        panels={"a": line, "b": P.Panel(panel_key="b", kind="legend", legend={"labels": ["one"]})},
    )
    render(figure, str(tmp_path), str(tmp_path / "course.gif"))
    assert len(calls) == 1

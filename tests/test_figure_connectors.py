"""A figure draws an arrow from the cell of a map where a run was simulated to the panel that draws that run.

Koller2024 Fig. 9 draws elbowed arrows from the best cells of its concordance heatmaps to the brain maps simulated there. The cell an arrow leaves is where a run was simulated, which the run's own container records as the coordinates of its ``point`` axis, so the start is bound to that point and placed through the heatmap's encoding, never typed. ``Figure.connectors`` lists the arrows: each a ``start`` and an ``end`` on a mosaic panel or a grid cell, by a binding or in axes fractions, ``via`` points in figure fractions whose unset coordinate keeps the one before, and the line's ``color``, ``width``, ``head`` and ``dot``.

Self-contained: synthetic containers in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import ArrowStyle, ConnectionPatch

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.script import render, render_code
from tvbo.report.figures.theme import resolve_color
from tvbo.run.workflow.kit import figures as figure_workflow

COUPLING = np.logspace(-8, -2, 7)
SPEED = np.arange(1.0, 6.0)
RUN_COUPLING = [COUPLING[2], COUPLING[5]]
RUN_SPEED = [2.0, 4.0]
"""The two cells of the sweep the runs were simulated at, in the order of their ``point`` axis."""


@pytest.fixture(autouse=True)
def _close_figures():
    """Each render leaves its figure open for the assertions; close them all after the test."""
    yield
    plt.close("all")


@pytest.fixture
def study(tmp_path):
    """A study holding ``fit`` (a map over coupling and speed) and ``runs`` (a value per node at each of two cells, the cells recorded as coordinates of the bare ``point`` axis, as a run's container records its explored values)."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    write = {
        "fit": xr.Dataset(
            {"ccc": (("KuramotoCoupling.a", "network.conduction_speed"), np.arange(35.0).reshape(7, 5))},
            coords={"KuramotoCoupling.a": COUPLING, "network.conduction_speed": SPEED},
        ),
        "runs": xr.Dataset(
            {"ef": (("point", "node"), np.arange(8.0).reshape(2, 4))},
            coords={"KuramotoCoupling.a": ("point", RUN_COUPLING), "network.conduction_speed": ("point", RUN_SPEED)},
        ),
    }
    for name, ds in write.items():
        ds.to_netcdf(analysis_container_path(results, name), engine="h5netcdf")
    return tmp_path


def _map_layer(analysis="fit"):
    """The map over speed (x) and coupling (y), its coupling shown at 1000 times its value."""
    return P.Layer(
        used=P.DataRef(analysis=analysis, output="ccc"),
        encoding=P.Encoding(x="network.conduction_speed", y="KuramotoCoupling.a", display={"y": {"factor": 1000}}),
    )


def _heatmap(key="g"):
    return P.Panel(panel_key=key, kind="heatmap", colorbar={"show": False}, layers=[_map_layer()])


def _grid(key="g", analysis="fit", **declared):
    """Two map cells side by side."""
    cell = {"kind": "heatmap", "colorbar": {"show": False}, "layers": [_map_layer(analysis)]}
    return P.Panel(panel_key=key, kind="grid", grid={"ncols": 2}, cells=[cell, cell], **declared)


def _trace(key="h"):
    """The runs' first point drawn over its nodes: x encoded, y the values."""
    layer = P.Layer(used=P.DataRef(analysis="runs", output="ef", sel={"point": 0}), encoding=P.Encoding(x="node"))
    return P.Panel(panel_key=key, kind="cartesian", layers=[layer])


def _run(point=1, **declared):
    """A binding to the run at *point*."""
    return {
        "used": {"analysis": "runs", "output": "ef", **({"sel": {"point": point}} if point is not None else {})},
        **declared,
    }


def _figure(*connectors, panels=None):
    panels = panels or [_heatmap(), _trace()]
    return P.Figure(
        name="arrows",
        layout="".join(p.panel_key for p in panels),
        panel_numbers=False,
        panels=panels,
        connectors=list(connectors),
    )


def _render(study, *connectors, panels=None):
    """Render the figure and return it with its mosaic axes by key."""
    panels = panels or [_heatmap(), _trace()]
    fig = render(_figure(*connectors, panels=panels), str(study), str(study / "out.png"))
    return fig, dict(zip((p.panel_key for p in panels), fig.axes, strict=False))


def _legs(fig):
    """The legs of every connector drawn on *fig*, in the order they were drawn."""
    return [a for a in fig.artists if isinstance(a, ConnectionPatch)]


def _ends(leg):
    """Where *leg* starts and ends, in display coordinates."""
    return leg.coords1.transform(leg.xy1), leg.coords2.transform(leg.xy2)


def _to_trace(**declared):
    return {"panel": "h", "x": 0.0, "y": 0.5, **declared}


# ------------------------------------------------------------------ where the line runs


def test_a_bound_start_stands_on_the_cell_the_run_records_as_the_map_shows_it(study):
    """The run at point 1 was simulated at speed 4 and coupling 1e-3; the map shows the coupling at 1000 times its value, so the arrow leaves (4, 1)."""
    fig, axes = _render(study, {"start": {"panel": "g", **_run(1)}, "end": _to_trace()})
    (leg,) = _legs(fig)
    start, end = _ends(leg)
    assert start == pytest.approx(axes["g"].transData.transform((RUN_SPEED[1], RUN_COUPLING[1] * 1000)))
    assert end == pytest.approx(axes["h"].transAxes.transform((0.0, 0.5)))


def test_a_start_on_a_grid_cell_stands_in_that_cell(study):
    """`cell: 1` places the point in the second map of the grid, not in its frame."""
    fig, axes = _render(study, {"start": {"panel": "g", "cell": 1, **_run(0)}, "end": _to_trace()}, panels=[_grid(), _trace()])
    (leg,) = _legs(fig)
    second = axes["g"].child_axes[1]
    assert _ends(leg)[0] == pytest.approx(second.transData.transform((RUN_SPEED[0], RUN_COUPLING[0] * 1000)))


@pytest.mark.parametrize(
    ("order", "layer", "cell"),
    [
        ([4, 0, 3, 1, 2], {}, (2, 2)),
        (["e", "a", "d", "b", "c"], {}, (2, 2)),
        ([4, 0, 3, 1, 2], {"triangle": "upper"}, (2, 2)),
    ],
    ids=["numbers in a clustering's order", "names", "triangle"],
)
def test_a_bound_end_stands_on_the_cell_a_heatmap_draws_by_index(tmp_path, order, layer, cell):
    """A matrix in the order of a clustering is drawn at the indices of its units, so an end bound to unit 3, third in that order, stands on the third row and not at 3."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    matrix = xr.Dataset({"r": (("unit", "unit_j"), np.arange(25.0).reshape(5, 5))}, coords={"unit": order, "unit_j": order})
    picked = xr.Dataset({"v": (("pick",), [1.0])}, coords={"unit": ("pick", [order[2]]), "unit_j": ("pick", [order[2]])})
    for name, ds in {"matrix": matrix, "picked": picked}.items():
        ds.to_netcdf(analysis_container_path(results, name), engine="h5netcdf")
    encoding = P.Encoding(x="unit_j", y="unit")
    layers = [P.Layer(used=P.DataRef(analysis="matrix", output="r"), encoding=encoding, **layer)]
    panel = P.Panel(panel_key="g", kind="heatmap", colorbar={"show": False}, layers=layers)
    start = {"panel": "g", "used": {"analysis": "picked", "output": "v"}}
    fig, axes = _render(tmp_path, {"start": start, "end": {"panel": "g", "x": 1.0, "y": 0.5}}, panels=[panel])
    (leg,) = _legs(fig)
    assert _ends(leg)[0] == pytest.approx(axes["g"].transData.transform(cell))


def test_an_end_on_a_grid_cell_stands_in_its_axes_fractions(study):
    """An end in fractions of a cell's axes stands at that fraction of the cell."""
    end = {"panel": "g", "cell": 0, "x": -0.1, "y": 0.5}
    fig, axes = _render(study, {"start": {"panel": "h", "x": 1.0, "y": 1.0}, "end": end}, panels=[_grid(), _trace()])
    (leg,) = _legs(fig)
    assert _ends(leg)[1] == pytest.approx(axes["g"].child_axes[0].transAxes.transform((-0.1, 0.5)))


def test_a_waypoint_keeps_the_coordinate_it_leaves_unset(study):
    """`{y: 0.9}` runs straight up from the start and `{x: 0.7}` straight across from there; the last leg runs to the end."""
    connector = {"start": {"panel": "g", **_run(1)}, "via": [{"y": 0.9}, {"x": 0.7}], "end": _to_trace()}
    fig, axes = _render(study, connector)
    first, second, last = _legs(fig)
    start = axes["g"].transData.transform((RUN_SPEED[1], RUN_COUPLING[1] * 1000))
    up = (start[0], fig.transFigure.transform((0.0, 0.9))[1])
    across = fig.transFigure.transform((0.7, 0.9))
    assert _ends(first)[0] == pytest.approx(start) and _ends(first)[1] == pytest.approx(up)
    assert _ends(second)[0] == pytest.approx(up) and _ends(second)[1] == pytest.approx(across)
    assert _ends(last)[0] == pytest.approx(across)
    assert _ends(last)[1] == pytest.approx(axes["h"].transAxes.transform((0.0, 0.5)))


# ------------------------------------------------------------------ how the line looks


def test_only_the_last_leg_carries_the_head_and_every_leg_the_declared_colour_and_weight(study):
    """Two legs, the first a bare line and the second ending in the declared open head, both orange at 1.2 pt."""
    connector = {
        "start": {"panel": "g", **_run(1)},
        "via": [{"y": 0.9}],
        "end": _to_trace(),
        "color": "#d88854",
        "width": 1.2,
        "head": "->",
    }
    first, last = _legs(_render(study, connector)[0])
    assert isinstance(first.get_arrowstyle(), ArrowStyle.Curve)
    assert isinstance(last.get_arrowstyle(), ArrowStyle.CurveB)
    assert all(to_rgba(leg.get_edgecolor()) == to_rgba("#d88854") for leg in (first, last))
    assert all(leg.get_linewidth() == pytest.approx(1.2) for leg in (first, last))


def test_unset_the_line_is_ink_at_the_axes_weight_with_a_filled_head(study):
    """Without a colour, a weight or a head the arrow is drawn as the axes are, ending in a filled head."""
    fig, axd = _render(study, {"start": {"panel": "g", **_run(1)}, "end": _to_trace()})
    (leg,) = _legs(fig)
    assert isinstance(leg.get_arrowstyle(), ArrowStyle.CurveFilledB)
    assert to_rgba(leg.get_edgecolor()) == to_rgba(resolve_color("ink"))
    assert leg.get_linewidth() == pytest.approx(axd["g"].spines["left"].get_linewidth())


def test_a_head_with_its_matplotlib_parameters_is_drawn_at_that_size(study):
    """An arrow style carries its own sizes, as matplotlib spells them."""
    connector = {"start": {"panel": "g", **_run(1)}, "end": _to_trace(), "head": "-|>,head_length=0.25,head_width=0.1"}
    (leg,) = _legs(_render(study, connector)[0])
    head = leg.get_arrowstyle()
    assert isinstance(head, ArrowStyle.CurveFilledB)
    assert (head.head_length, head.head_width) == pytest.approx((0.25, 0.1))


def test_a_dot_of_the_line_colour_marks_the_start(study):
    """`dot` sets a filled circle of that diameter on the start, in the line's colour and with no edge to widen it."""
    fig, axes = _render(study, {"start": {"panel": "g", **_run(1)}, "end": _to_trace(), "dot": 2.0, "color": "#64807c"})
    (dot,) = [a for a in fig.artists if isinstance(a, Line2D)]
    assert dot.get_marker() == "o" and dot.get_markersize() == pytest.approx(2.0)
    assert dot.get_markeredgewidth() == 0.0
    assert to_rgba(dot.get_color()) == to_rgba("#64807c")
    shown = dot.get_transform().transform(np.column_stack(dot.get_data()))[0]
    assert shown == pytest.approx(axes["g"].transData.transform((RUN_SPEED[1], RUN_COUPLING[1] * 1000)))


def test_a_connector_to_a_cell_drawn_as_its_placeholder_is_not_drawn(study):
    """A map whose run is missing is drawn as the grid's placeholder, and an arrow to it would point at nothing drawn."""
    panels = [_grid("g", "missing", placeholder="not run"), _trace()]
    fig, _ = _render(
        study,
        {"start": {"panel": "h", "x": 1.0, "y": 1.0}, "end": {"panel": "g", "cell": 0, "x": 0.5, "y": 0.5}},
        panels=panels,
    )
    assert not _legs(fig)


def test_a_connector_to_a_faceted_grid_drawn_as_its_placeholder_is_not_drawn(study):
    """A faceted grid has no cells until its container is on disk, and is its placeholder until then, so an arrow to one of its cells waits with it."""
    layer = P.Layer(used=P.DataRef(analysis="missing", output="maps"), encoding=P.Encoding(x="node"))
    grid = P.Panel(
        panel_key="g", kind="grid", grid={"facet": "unit"}, cell={"kind": "cartesian"}, layers=[layer], placeholder="not run"
    )
    end = {"panel": "g", "cell": 3, "x": 0.5, "y": 0.5}
    fig, _ = _render(study, {"start": {"panel": "h", "x": 1.0, "y": 1.0}, "end": end}, panels=[grid, _trace()])
    assert not _legs(fig)


# ------------------------------------------------------------------ refusals


@pytest.mark.parametrize(
    ("start", "match"),
    [
        ({"panel": "q", "x": 0.5, "y": 0.5}, r"connector 0: .*no panel 'q'"),
        ({"panel": "h", "cell": 0, "x": 0.5, "y": 0.5}, r"connector 0: .*`cell`.*no grid"),
        ({"panel": "g", **_run(1), "x": 0.5}, r"connector 0: .*binding.*`x`"),
        ({"panel": "g"}, r"connector 0: .*neither"),
        ({"panel": "g", "x": 0.5}, r"connector 0: .*both `x` and `y`"),
        ({"panel": "h", **_run(1)}, r"connector 0: .*panel 'h'.*`x` and `y`"),
    ],
)
def test_an_end_the_figure_cannot_place_is_refused_naming_the_connector(study, start, match):
    """A missing panel, a cell on a panel that is no grid, a binding beside a position or neither, half a position, and a binding on a panel whose layer encodes no `y` are each refused before anything is drawn."""
    with pytest.raises(ValueError, match=match):
        render_code(_figure({"start": start, "end": _to_trace()}), str(study))


def test_a_cell_beyond_the_grid_is_refused(study):
    """The grid draws two cells, so there is no cell 2."""
    with pytest.raises(ValueError, match=r"connector 0: .*cell 2.*2 cells"):
        render_code(
            _figure({"start": {"panel": "g", "cell": 2, **_run(1)}, "end": _to_trace()}, panels=[_grid(), _trace()]),
            str(study),
        )


def test_a_waypoint_stating_neither_coordinate_is_refused(study):
    """A waypoint that keeps both coordinates of the point before adds nothing to the line."""
    with pytest.raises(ValueError, match=r"connector 0: .*`via` 0"):
        render_code(_figure({"start": {"panel": "g", **_run(1)}, "via": [{}], "end": _to_trace()}), str(study))


def test_a_head_matplotlib_does_not_know_is_refused(study):
    """An arrow style is named as matplotlib names it."""
    with pytest.raises(ValueError, match=r"connector 0: .*`head` 'spear'"):
        render_code(_figure({"start": {"panel": "g", **_run(1)}, "end": _to_trace(), "head": "spear"}), str(study))


def test_a_binding_holding_more_than_one_point_is_refused_when_drawn(study):
    """Without `sel` the runs hold two cells, and an arrow leaves one."""
    with pytest.raises(ValueError, match=r"connector 0: .*'network.conduction_speed'.*2 values"):
        _render(study, {"start": {"panel": "g", **_run(None)}, "end": _to_trace()})


# ------------------------------------------------------------------ the workflow


def test_the_binding_of_a_connector_is_an_input_of_the_render():
    """A workflow kit's render rule waits for the run a connector's start reads, as for any layer's."""
    figure = _figure({"start": {"panel": "g", "used": {"analysis": "starts", "output": "ef"}}, "end": _to_trace()})
    assert "starts" in {str(ref.analysis) for ref in figure_workflow._figure_bindings(figure)}

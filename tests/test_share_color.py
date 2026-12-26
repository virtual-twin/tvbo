"""Heatmaps a figure lists in one `share_color` group are drawn on one colour scale, read from their pooled values.

A paper that prints two maps under one colour bar draws both at the limits of the two together: Koller2024 Fig. 9b centres two concordance maps on the largest magnitude of either, and Fig. 9c runs two from zero to the larger maximum. Each heatmap otherwise scales itself to its own data, so the spec typed the pooled numbers in as `vmin`/`vmax`, a value derived from a result. A group pools the values every heatmap layer in its panels paints, the cells and insets of a grid included, and the limits follow the rule a single map follows: an end a member declares is honoured, `symmetric` centres the scale on zero and `percentile` clips it. A colormap or centre one member declares is every member's, and every colour bar in the group keys that scale. A member whose data is not on disk yet adds nothing to the pool, so it falls back to its placeholder alone.

Self-contained: synthetic containers in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import QuadMesh

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot

LEFT = np.linspace(-0.2, 0.1, 9).reshape(3, 3)
RIGHT = np.linspace(-0.05, 0.4, 9).reshape(3, 3)
"""Two fields whose own ranges differ from the range of both, at either end and in magnitude."""

POOLED = np.concatenate([LEFT.ravel(), RIGHT.ravel()])

TRI = np.array([[1.0, 0.2, 0.3], [-0.5, 1.0, 0.4], [-0.6, -0.7, 1.0]])
"""A matrix whose diagonal and two triangles span three different ranges."""


@pytest.fixture(autouse=True)
def _close_figures():
    """Each render leaves its figure open for the assertions; close them all after the test."""
    yield
    plt.close("all")


@pytest.fixture
def study(tmp_path):
    """A study directory holding the analyses `left`, `right` and `tri`, each a 3 x 3 field `v` over `i` and `j`."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    for name, field in (("left", LEFT), ("right", RIGHT), ("tri", TRI)):
        ds = xr.Dataset({"v": (("i", "j"), field)}, coords={"i": np.arange(3), "j": np.arange(3)})
        ds.to_netcdf(analysis_container_path(results, name), engine="h5netcdf")
    return tmp_path


def _layer(name, **style):
    return P.Layer(used=P.DataRef(analysis=name, output="v"), encoding=P.Encoding(x="j", y="i"), style=style or None)


def _grid(insets=(), **style):
    """A grid panel of two heatmap cells, `left` and `right`, without bars of their own."""
    return P.Panel(
        panel_key="a",
        kind="grid",
        grid={"ncols": 2},
        cell={"kind": "heatmap", "colorbar": {"show": False}},
        layers=[_layer("left", **style), _layer("right", **style)],
        insets=list(insets),
    )


def _bar(key, **colorbar):
    return P.Panel(panel_key=key, kind="colorbar", colorbar={"colormap": "viridis", **colorbar})


def _inset_bar(**colorbar):
    return P.Inset(kind="colorbar", bounds=[1.02, 0.1, 0.04, 0.8], colorbar={"colormap": "viridis", **colorbar})


def _render(study, panels, share_color):
    """Render *panels* under *share_color*, which an empty list leaves undeclared; return the figure's axes in mosaic order."""
    figure = P.Figure(
        name="shared",
        layout="".join(panels),
        panel_numbers=False,
        panels=panels,
        **({"share_color": share_color} if share_color else {}),
    )
    return bsplot.render(figure, str(study), str(study / "out.png")).axes


def _mesh_limits(cell) -> tuple[float, float]:
    (mesh,) = cell.collections
    return float(mesh.norm.vmin), float(mesh.norm.vmax)


def _bar_limits(slot) -> tuple[float, float]:
    """The range the colour bar inside *slot* spans."""
    return tuple(sorted(float(v) for v in slot.child_axes[-1].yaxis.get_view_interval()))


def _bar_colours(slot):
    """The colour bar inside *slot*: the mesh of its swatches, which maps a value to its colour."""
    (swatches,) = [c for c in slot.child_axes[-1].collections if isinstance(c, QuadMesh)]
    return swatches


def test_the_cells_of_a_grid_share_the_limits_of_their_pooled_values(study):
    (grid,) = _render(study, {"a": _grid()}, ["a"])
    for cell in grid.child_axes:
        np.testing.assert_allclose(_mesh_limits(cell), [POOLED.min(), POOLED.max()])


def test_without_a_group_each_cell_keeps_its_own_limits(study):
    (grid,) = _render(study, {"a": _grid()}, [])
    np.testing.assert_allclose([_mesh_limits(c) for c in grid.child_axes], [[-0.2, 0.1], [-0.05, 0.4]])


def test_a_symmetric_bar_centres_the_group_on_its_largest_magnitude_and_keys_it(study):
    grid, slot = _render(study, {"a": _grid(), "b": _bar("b", symmetric=True)}, ["a,b"])
    for cell in grid.child_axes:
        np.testing.assert_allclose(_mesh_limits(cell), [-0.4, 0.4])
    np.testing.assert_allclose(_bar_limits(slot), [-0.4, 0.4])


def test_an_end_an_inset_bar_declares_is_honoured_and_the_other_spans_the_pool(study):
    (grid,) = _render(study, {"a": _grid(insets=[_inset_bar(vmin=0.0)])}, ["a"])
    *cells, bar = grid.child_axes
    for cell in cells:
        np.testing.assert_allclose(_mesh_limits(cell), [0.0, 0.4])
    np.testing.assert_allclose(sorted(bar.child_axes[0].yaxis.get_view_interval()), [0.0, 0.4])


def test_an_end_a_heatmap_layer_declares_is_the_group_s(study):
    grid, slot = _render(study, {"a": _grid(opts={"vmax": 1.0}), "b": _bar("b")}, ["a,b"])
    for cell in grid.child_axes:
        np.testing.assert_allclose(_mesh_limits(cell), [-0.2, 1.0])
    np.testing.assert_allclose(_bar_limits(slot), [-0.2, 1.0])


def test_a_percentile_clips_the_pooled_values(study):
    grid, slot = _render(study, {"a": _grid(), "b": _bar("b", percentile=90.0)}, ["a,b"])
    expected = np.percentile(POOLED, [10.0, 90.0])
    for cell in grid.child_axes:
        np.testing.assert_allclose(_mesh_limits(cell), expected)
    np.testing.assert_allclose(_bar_limits(slot), expected)


@pytest.mark.parametrize(
    "style,bar,why",
    [
        ({"opts": {"vmax": 1.0}}, {"vmax": 0.5}, r"vmax.*1\.0.*0\.5"),
        ({"opts": {"center": 0.0}}, {"center": 0.1}, r"center.*0\.0.*0\.1"),
        ({"colormap": "magma"}, {}, r"cmap.*magma.*viridis"),
    ],
)
def test_members_declaring_different_scales_are_refused(study, style, bar, why):
    with pytest.raises(ValueError, match=r"share_color group 'a,b'.*" + why):
        _render(study, {"a": _grid(**style), "b": _bar("b", **bar)}, ["a,b"])


def test_a_centre_and_colormap_one_member_declares_are_every_member_s(study):
    """A map centred on zero under a bar naming the colormap: map and bar draw each value in one colour."""
    grid, slot = _render(study, {"a": _grid(opts={"center": 0.0}), "b": _bar("b")}, ["a,b"])
    bar = _bar_colours(slot)
    for cell in grid.child_axes:
        (mesh,) = cell.collections
        np.testing.assert_allclose(mesh.cmap(mesh.norm(POOLED)), bar.cmap(bar.norm(POOLED)))


@pytest.mark.parametrize(
    "x,y,color_range,painted",
    [("j", "i", None, [0.2, 0.4]), ("i", "j", None, [-0.7, -0.5]), ("j", "i", "whole", [-0.7, 1.0])],
)
def test_a_triangle_is_scaled_by_the_cells_it_paints(study, x, y, color_range, painted):
    """The upper triangle as drawn, which the encoding orients, without the diagonal; over the whole matrix when `color_range: whole` says so. Alone and in a group alike."""
    layer = P.Layer(
        used=P.DataRef(analysis="tri", output="v"),
        encoding=P.Encoding(x=x, y=y),
        triangle="upper",
        **({"color_range": color_range} if color_range else {}),
    )
    tri = P.Panel(panel_key="a", kind="heatmap", colorbar={"show": False}, layers=[layer])
    for share_color in ([], ["a,b"]):
        cell, _ = _render(study, {"a": tri, "b": _bar("b")}, share_color)
        np.testing.assert_allclose(_mesh_limits(cell), painted)


@pytest.mark.parametrize(
    "dims,drawn",
    [(("t", "i", "j"), lambda course: course), (("t", "a", "b"), lambda course: course.transpose(0, 2, 1))],
    ids=["encoding-names-dims", "encoding-names-coordinates"],
)
def test_an_animated_triangle_in_a_group_is_scaled_by_what_every_frame_paints(study, dims, drawn):
    """One scale for the whole course: the upper triangle of each frame as the mesh orients it, pooled across frames."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    course = np.stack([TRI, -TRI, 2 * TRI])
    coords = {"t": np.arange(3), "i": (dims[1], np.arange(3)), "j": (dims[2], np.arange(3))}
    xr.Dataset({"v": (dims, course)}, coords=coords).to_netcdf(
        analysis_container_path(study_path("results", root=study), "course"), engine="h5netcdf"
    )
    layer = P.Layer(used=P.DataRef(analysis="course", output="v"), encoding=P.Encoding(x="j", y="i"), triangle="upper")
    figure = P.Figure(
        name="course",
        layout="ab",
        panel_numbers=False,
        animation=P.Animation(over="t", frames=2),
        panels={"a": P.Panel(panel_key="a", kind="heatmap", colorbar={"show": False}, layers=[layer]), "b": _bar("b")},
        share_color=["a,b"],
    )
    cell, slot = bsplot.render(figure, str(study), str(study / "course.png")).axes
    painted = drawn(course)[:, *np.triu_indices(3, 1)]
    np.testing.assert_allclose(_mesh_limits(cell), [painted.min(), painted.max()])
    np.testing.assert_allclose(_bar_limits(slot), [painted.min(), painted.max()])


def test_an_animated_matrix_scaled_off_its_diagonal_in_a_group_is_scaled_by_every_frame_s_values_off_it(study):
    """The frames stored last, as a course of FC matrices often is: each frame's diagonal is left out as the mesh orients it, and the values off it are pooled across frames."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    course = np.stack([TRI, -TRI, 2 * TRI], axis=-1)
    coords = {"i": np.arange(3), "j": np.arange(3), "t": np.arange(3)}
    xr.Dataset({"v": (("i", "j", "t"), course)}, coords=coords).to_netcdf(
        analysis_container_path(study_path("results", root=study), "course"), engine="h5netcdf"
    )
    layer = P.Layer(
        used=P.DataRef(analysis="course", output="v"), encoding=P.Encoding(x="j", y="i"), color_range="off_diagonal"
    )
    figure = P.Figure(
        name="course",
        layout="ab",
        panel_numbers=False,
        animation=P.Animation(over="t", frames=2),
        panels={"a": P.Panel(panel_key="a", kind="heatmap", colorbar={"show": False}, layers=[layer]), "b": _bar("b")},
        share_color=["a,b"],
    )
    cell, slot = bsplot.render(figure, str(study), str(study / "course.png")).axes
    off = np.moveaxis(course, -1, 0)[:, ~np.eye(3, dtype=bool)]
    np.testing.assert_allclose(_mesh_limits(cell), [off.min(), off.max()])
    np.testing.assert_allclose(_bar_limits(slot), [off.min(), off.max()])


def _late(key):
    """A heatmap panel reading an analysis that has not run, with a placeholder in its place."""
    return P.Panel(panel_key=key, kind="heatmap", placeholder="not run yet", colorbar={"show": False}, layers=[_layer("late")])


def test_a_member_whose_data_is_not_on_disk_falls_back_alone(study):
    grid, late, slot = _render(study, {"a": _grid(), "b": _late("b"), "c": _bar("c")}, ["a,b,c"])
    assert not late.collections
    for cell in grid.child_axes:
        np.testing.assert_allclose(_mesh_limits(cell), [POOLED.min(), POOLED.max()])
    np.testing.assert_allclose(_bar_limits(slot), [POOLED.min(), POOLED.max()])


def test_a_group_with_no_data_on_disk_draws_each_member_as_alone(study):
    alone = _bar_limits(_render(study, {"b": _late("b"), "c": _bar("c")}, [])[1])
    np.testing.assert_allclose(_bar_limits(_render(study, {"b": _late("b"), "c": _bar("c")}, ["b,c"])[1]), alone)


@pytest.mark.parametrize(
    "panels,group,why",
    [
        ({"a": None}, "a,z", "no panel 'z'"),
        ({"a": None, "b": P.Panel(panel_key="b", kind="cartesian")}, "a,b", "panel 'b' draws no heatmap"),
        ({"a": None, "b": P.Panel(panel_key="b", kind="surface")}, "a,b", "'b' is a surface panel"),
        (
            {
                "a": None,
                "b": P.Panel(panel_key="b", kind="custom", render="any", layers=[_layer("left")], insets=[_inset_bar()]),
            },
            "a,b",
            "'b' is a custom panel",
        ),
        (
            {"a": None, "b": P.Panel(panel_key="b", kind="line3d", layers=[_layer("left")], insets=[_inset_bar()])},
            "a,b",
            "'b' is a line3d panel",
        ),
    ],
)
def test_a_group_naming_what_it_cannot_scale_is_refused(study, panels, group, why):
    panels = {k: v or _grid() for k, v in panels.items()}
    with pytest.raises(ValueError, match=why):
        _render(study, panels, [group])


def test_a_panel_in_two_groups_is_refused(study):
    with pytest.raises(ValueError, match="panel 'a' is in two `share_color` groups"):
        _render(study, {"a": _grid(), "b": _bar("b"), "c": _bar("c")}, ["a,b", "a,c"])

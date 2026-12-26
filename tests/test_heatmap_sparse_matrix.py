"""A sparse matrix is printed as Koller2024 Fig. 3a prints its sheet's connectivity: its colour scale spans the weights it holds and not the zeros of the absent connections (``color_range: nonzero``), clipped at a percentile of them (``percentile`` in the layer's style), and the matrix is drawn as an image averaged down to the pixels it is printed on (``shading: averaged``), so a band of thin stripes reads as stripes.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.collections import QuadMesh  # noqa: E402
from matplotlib.image import AxesImage  # noqa: E402

import tvbo.specify.datamodel.pydantic as P  # noqa: E402
from tvbo.report.figures import bsplot  # noqa: E402

N = 6
BAND = np.where(np.abs(np.subtract.outer(np.arange(N), np.arange(N))) == 1, np.arange(N * N).reshape(N, N) + 1.0, 0.0)
"""Weights on the two diagonals next to the main one, zeros everywhere else: a ring's connectivity."""
HELD = BAND[BAND != 0]


@pytest.fixture(autouse=True)
def _close_figures():
    """Each render leaves its figure open for the assertions; close them all after the test."""
    yield
    plt.close("all")


@pytest.fixture
def study(tmp_path):
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds = xr.Dataset(
        {
            "w": (("i", "j"), BAND),
            "u": (("i", "k"), BAND),
            "s": (("i", "n"), BAND),
            "r": (("i", "d"), BAND),
            "v": (("i", "m"), BAND),
        },
        coords={
            "i": np.arange(N),
            "j": np.arange(N),
            "k": np.r_[0.0, 1.0, 3.0, 4.0, 5.0, 6.0],
            "n": [f"node_{k}" for k in range(N)],
            "d": np.arange(N)[::-1],
            "m": np.arange(N) + 10,
        },
    )
    ds.to_netcdf(analysis_container_path(results, "weights"), engine="h5netcdf")
    return tmp_path


def _style(**opts):
    return P.Style(opts={k: P.Argument(name=k, value=v) for k, v in opts.items()})


def _figure(output="w", x="j", **slots):
    layer = P.Layer(used=P.DataRef(analysis="weights", output=output), encoding={"x": x, "y": "i"}, **slots)
    return P.Figure(name="c", layout="a", panels={"a": P.Panel(panel_key="a", kind="heatmap", layers=[layer])})


def _drawn(study, **slots):
    """The artist the heatmap layer painted, a mesh or an image."""
    fig = bsplot.render(_figure(**slots), str(study), str(study / "out.png"))
    ax = fig.axes[0]
    (drawn,) = [a for a in (*ax.collections, *ax.images) if isinstance(a, (QuadMesh, AxesImage))]
    return ax, drawn


def test_nonzero_spans_the_weights_the_matrix_holds(study):
    assert _drawn(study, color_range="nonzero")[1].get_clim() == pytest.approx((HELD.min(), HELD.max()))


def test_a_percentile_clips_the_scale_of_a_heatmap(study):
    """From a declared zero to the median of the weights held, as the notebook's ``vmax=np.percentile(A[A != 0], 50)``."""
    clim = _drawn(study, color_range="nonzero", style=_style(vmin=0.0, percentile=50.0))[1].get_clim()
    assert clim == pytest.approx((0.0, np.percentile(HELD, 50.0)))


def test_a_percentile_without_a_range_clips_the_painted_values_at_both_ends(study):
    clim = _drawn(study, style=_style(percentile=90.0))[1].get_clim()
    assert clim == pytest.approx(tuple(np.percentile(BAND, [10.0, 90.0])))


@pytest.mark.parametrize("percentile", [50.0, 30.0])
def test_a_percentile_that_leaves_no_range_is_refused(study, percentile):
    """Clipping at the [100 - p, p] percentiles with neither end declared leaves nothing between the ends from p = 50 down."""
    with pytest.raises(ValueError, match=f"`percentile: {percentile:g}`.*no range"):
        _drawn(study, style=_style(percentile=percentile))


def test_a_declared_top_keeps_a_range_above_the_median(study):
    """The lower end at the median, the upper one declared, is a scale even at p = 50."""
    clim = _drawn(study, style=_style(vmax=float(BAND.max()), percentile=50.0))[1].get_clim()
    assert clim == pytest.approx((np.percentile(BAND, 50.0), BAND.max()))


def test_a_declared_bottom_above_the_clipped_top_is_refused(study):
    """A `vmin` above the 90th percentile would draw the scale upside down."""
    with pytest.raises(ValueError, match="`percentile: 90`.*no range"):
        _drawn(study, style=_style(vmin=float(BAND.max()), percentile=90.0))


def test_a_symmetric_heatmap_is_centred_on_zero(study):
    assert _drawn(study, style=_style(symmetric=True))[1].get_clim() == pytest.approx((-BAND.max(), BAND.max()))


def test_averaged_draws_the_matrix_as_an_image_averaged_on_its_values(study):
    """Each value is averaged with its neighbours before it is coloured, as matplotlib 3.4's ``imshow`` drew every image."""
    image = _drawn(study, shading="averaged")[1]
    assert isinstance(image, AxesImage)
    assert image.get_interpolation_stage() == "data"
    assert image.get_interpolation() in ("auto", "antialiased")


@pytest.mark.parametrize(("output", "x"), [("w", "j"), ("s", "n"), ("r", "d")], ids=["numbers", "labels", "descending"])
def test_averaged_cells_stand_where_the_mesh_puts_them(study, output, x):
    """Each cell covers the unit square around its coordinates, as the mesh's cell does, on axes that run as the mesh's do; nodes named by labels stand in their order, as the mesh's categories do, and a descending coordinate runs the cells right to left."""
    ax_mesh, mesh = _drawn(study, output=output, x=x)
    ax_image, image = _drawn(study, output=output, x=x, shading="averaged")
    x0, x1, y0, y1 = image.get_extent()
    values = np.asarray(image.get_array())
    column = ((np.array({"j": range(N), "n": range(N), "d": range(N)[::-1]}[x]) - x0) / (x1 - x0) * N).astype(int)
    row = ((np.arange(N) - y0) / (y1 - y0) * N).astype(int)
    assert values[np.ix_(row, column)] == pytest.approx(BAND)
    assert sorted((x0, x1)) == pytest.approx([-0.5, N - 0.5]) and sorted((y0, y1)) == pytest.approx([-0.5, N - 0.5])
    assert image.origin == "lower"
    assert ax_image.get_xlim() == pytest.approx(ax_mesh.get_xlim())
    assert ax_image.get_ylim() == pytest.approx(ax_mesh.get_ylim())
    assert image.get_clim() == pytest.approx(mesh.get_clim())


@pytest.mark.parametrize("order", [("w", "v"), ("v", "w")], ids=["image-first", "image-last"])
def test_averaged_leaves_the_limits_to_every_layer_of_the_panel(study, order):
    """An averaged matrix beside another layer leaves the axes spanning both, in either order."""
    layers = [
        P.Layer(
            used=P.DataRef(analysis="weights", output=o),
            encoding={"x": "j" if o == "w" else "m", "y": "i"},
            **({"shading": "averaged"} if o == "w" else {}),
        )
        for o in order
    ]
    figure = P.Figure(name="c", layout="a", panels={"a": P.Panel(panel_key="a", kind="heatmap", layers=layers)})
    ax = bsplot.render(figure, str(study), str(study / "out.png")).axes[0]
    assert ax.get_xlim() == pytest.approx((-0.5, N + 9.5))


def test_averaged_on_unevenly_spaced_cells_is_refused(study):
    with pytest.raises(ValueError, match="`shading: averaged`.*x coordinate"):
        _drawn(study, output="u", x="k", shading="averaged")


def test_averaged_beside_an_outline_is_refused(study):
    with pytest.raises(ValueError, match="`shading: averaged`.*`outline`"):
        bsplot.render_code(_figure(shading="averaged", outline={"color": "ink"}), str(study), "out.png")


def test_nonzero_scales_a_shared_colour_bar(study):
    """A colour bar in the map's `share_color` group keys the weights it holds too."""
    layer = P.Layer(used=P.DataRef(analysis="weights", output="w"), encoding={"x": "j", "y": "i"}, color_range="nonzero")
    panels = {
        "a": P.Panel(panel_key="a", kind="heatmap", colorbar={"show": False}, layers=[layer]),
        "b": P.Panel(panel_key="b", kind="colorbar", colorbar={"colormap": "viridis"}),
    }
    fig = bsplot.render(
        P.Figure(name="c", layout="ab", panels=panels, share_color=["a,b"]), str(study), str(study / "out.png")
    )
    (mesh,) = [c for c in fig.axes[0].collections if isinstance(c, QuadMesh)]
    assert mesh.get_clim() == pytest.approx((HELD.min(), HELD.max()))


def test_an_averaged_layer_refuses_a_style_key_an_image_does_not_take(study):
    """The mesh's cell edges have no counterpart on an image, so they are refused by name rather than by matplotlib."""
    with pytest.raises(ValueError, match="takes no `edgecolors`, `linewidth` from the layer's style"):
        _drawn(study, shading="averaged", style=_style(edgecolors="white", linewidth=0.1))


def test_a_centred_scale_over_no_values_draws_the_matrix(tmp_path):
    """A connectome thresholded to nothing holds no value that is not zero, so there is no scale to centre and the matrix is drawn as it is."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    xr.Dataset({"w": (("a", "b"), np.zeros((4, 4)))}).to_netcdf(analysis_container_path(results, "empty"), engine="h5netcdf")
    layer = P.Layer(
        used=P.DataRef(analysis="empty", output="w"),
        encoding=P.Encoding(x="b", y="a"),
        color_range="nonzero",
        style={"opts": {"center": 0.0}},
    )
    figure = P.Figure(name="empty", layout="a", panels=[P.Panel(panel_key="a", kind="heatmap", layers=[layer])])
    fig = bsplot.render(figure, str(tmp_path), str(tmp_path / "out.png"))
    assert fig.axes[0].collections

"""The ``sheet`` mark draws a surface given by two parameters: in depth on a ``line3d`` panel and from above on a ``cartesian`` one, as Stefanovski2019 Figs. 11 and 13 draw the equilibria over a parameter and the input that supports each potential.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import QuadMesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import tvbo.specify.datamodel.pydantic as P
from tests.test_encoding_size import render_panel, write
from tvbo.report.figures.script import render
from tvbo.specify.sources.array_transforms import TRANSFORMS

CONTROL, HEIGHT = np.array([0.0, 1.0, 2.0]), np.array([-1.0, 0.0, 1.0, 2.0])
DRIVE = HEIGHT**3 - HEIGHT + CONTROL[:, None]
"""The drive at each control and height: folded over the height, so no grid of control and drive holds the sheet."""


@pytest.fixture
def study(tmp_path):
    gappy = np.where((CONTROL[:, None] == 2) & (HEIGHT == 2), np.nan, DRIVE)
    rate = (("control", "height", "variable"), np.exp(DRIVE)[..., None])
    ds = xr.Dataset(
        {
            "drive": (("control", "height"), DRIVE),
            "gappy": (("control", "height"), gappy),
            "missing": (("control", "height"), np.full_like(DRIVE, np.nan)),
            "rate": rate,
        },
        coords={"control": CONTROL, "height": HEIGHT},
    )
    write(tmp_path, ds, "sheet")
    return tmp_path


def _axes(study, kind, encoding, output="drive", sel=None, **slots):
    layer = P.Layer(used=P.DataRef(analysis="sheet", output=output, sel=sel), mark="sheet", encoding=encoding, **slots)
    return render_panel(study, layer, kind=kind, colorbar={"show": True}).figure.axes


def _corners(ax):
    """The corners of the mesh on *ax*, as a plain array."""
    return np.ma.getdata(ax.collections[0].get_coordinates())


def test_from_above_the_cells_lie_at_the_two_named_quantities(study):
    """The mesh stands at the drive the output holds, coloured by the height."""
    ax, *bars = _axes(study, "cartesian", {"x": "control", "y": "drive", "color": "height"})
    (mesh,) = [c for c in ax.collections if isinstance(c, QuadMesh)]
    assert np.asarray(mesh.get_array()).reshape(DRIVE.shape) == pytest.approx(np.broadcast_to(HEIGHT, DRIVE.shape))
    corners = mesh.get_coordinates()
    assert corners[..., 1].min() < DRIVE.min() and corners[..., 1].max() > DRIVE.max()
    assert len(bars) == 1


def test_in_depth_the_faces_join_the_neighbours_of_the_two_parameters(study):
    """Three controls and four heights span two by three faces."""
    ax, *bars = _axes(study, "line3d", {"x": "control", "y": "drive", "z": "height", "color": "height"})
    (faces,) = [c for c in ax.collections if isinstance(c, Poly3DCollection)]
    assert len(faces.get_facecolor()) == 6
    assert ax.get_zlim()[0] <= HEIGHT.min() and ax.get_zlim()[1] >= HEIGHT.max()
    assert len(bars) == 1


@pytest.mark.parametrize("converted", ["x", "y"])
def test_a_conversion_reaches_one_channel_and_leaves_the_others(study, converted):
    """A unit on a swept parameter does not keep the variable beside it from being read at the stored values of that parameter."""
    encoding = {"x": "control", "y": "rate", "color": "height"}
    plain, shown = (
        _corners(_axes(study, "cartesian", {**encoding, **display})[0])
        for display in ({}, {"display": {converted: {"factor": 10}}})
    )
    assert shown == pytest.approx(plain * [10 if channel == converted else 1 for channel in "xy"])


def test_a_converted_output_keeps_the_layer_s_transform(study, monkeypatch):
    """The channel that names the output draws the layer's own values, transformed and then converted."""
    monkeypatch.setitem(TRANSFORMS, "negated", lambda da: -da)
    encoding = {"x": "control", "y": "drive", "color": "height"}
    plain = _corners(_axes(study, "cartesian", encoding)[0])
    ax, *_ = _axes(study, "cartesian", {**encoding, "display": {"y": {"factor": 10}}}, transform="negated")
    assert _corners(ax)[..., 1] == pytest.approx(-10 * plain[..., 1])


def test_a_missing_position_leaves_a_gap(study):
    """No cell is drawn where the quantity on an axis is missing, though its colour is known."""
    ax, *_ = _axes(study, "cartesian", {"x": "control", "y": "gappy", "color": "height"}, output="gappy")
    assert np.argwhere(np.ma.getmaskarray(ax.collections[0].get_array()).reshape(DRIVE.shape)).tolist() == [[2, 3]]


@pytest.mark.parametrize("kind", ["cartesian", "line3d"])
def test_a_sheet_without_any_position_draws_nothing(study, kind):
    """A result that holds no value leaves an empty panel and does not stop the figure."""
    ax, *_ = _axes(study, kind, {"x": "control", "y": "missing", "z": "height", "color": "height"}, output="missing")
    if kind == "cartesian":
        assert np.ma.getmaskarray(ax.collections[0].get_array()).all()


def test_a_colour_bar_names_the_unit_its_coordinate_is_converted_to(study, monkeypatch):
    """The height and the colour name one coordinate, which `display.z` converts for both."""
    monkeypatch.setattr("tvbo.run.results.units.unit_of", lambda container, name: "V" if name == "height" else None)
    layer = P.Layer(
        used=P.DataRef(analysis="sheet", output="drive"),
        mark="sheet",
        encoding={"x": "control", "y": "drive", "z": "height", "color": "height", "display": {"z": {"unit": "mV"}}},
    )
    panel = P.Panel(panel_key="a", kind="line3d", layers=[layer], colorbar={"show": True, "label": "potential"})
    figure = P.Figure(name="c", layout="a", theme=P.Theme(unit_format=" [{}]"), panels={"a": panel})
    ax, bar = render(figure, str(study), str(study / "out.png")).axes
    assert bar.get_ylim() == pytest.approx((1000 * HEIGHT.min(), 1000 * HEIGHT.max()))
    assert (ax.get_zlabel(), bar.get_ylabel()) == ("height [mV]", "potential [mV]")


@pytest.mark.parametrize("kind", ["cartesian", "line3d"])
@pytest.mark.parametrize("rule", [{"center": 0.0}, {"symmetric": True}, {"percentile": 90.0}])
def test_a_sheet_takes_the_scale_rules_of_a_mesh(study, kind, rule):
    """A centred, symmetric or clipped scale spans what it spans on a heatmap of the same values."""
    ((name, value),) = rule.items()
    style = P.Style(opts={name: P.Argument(name=name, value=value)})
    encoding = {"x": "control", "y": "height", "z": "drive", "color": "drive"}
    _, bar = _axes(study, kind, encoding, style=style)
    limits = {
        "center": (DRIVE.min(), DRIVE.max()),
        "symmetric": (-np.abs(DRIVE).max(), np.abs(DRIVE).max()),
    }
    if name in limits:
        assert bar.get_ylim() == pytest.approx(limits[name])
    else:
        assert DRIVE.min() <= bar.get_ylim()[0] < bar.get_ylim()[1] < DRIVE.max()


@pytest.mark.parametrize("kind", ["cartesian", "line3d"])
def test_a_colour_of_the_layer_leaves_the_shading(study, kind):
    """`color` in the style is one colour, and the channel shades every face."""
    encoding = {"x": "control", "y": "drive", "z": "height", "color": "height"}
    ax, *_ = _axes(study, kind, encoding, style=P.Style(color="red"))
    ax.figure.canvas.draw()
    assert len(np.unique(ax.collections[0].get_facecolor(), axis=0)) > 2


@pytest.mark.parametrize("kind", ["cartesian", "line3d"])
def test_a_declared_norm_holds_from_above_and_in_depth(study, kind):
    """A logarithmic scale shades the faces and spaces the bar, also for a variable that carries a single-entry axis of its own."""
    style = P.Style(opts={"norm": P.Argument(name="norm", value="log")})
    _, bar = _axes(study, kind, {"x": "control", "y": "drive", "z": "height", "color": "rate"}, style=style)
    assert bar.get_yscale() == "log"


@pytest.mark.parametrize(
    ("kind", "missing"), [("cartesian", "x"), ("cartesian", "y"), ("cartesian", "color"), ("line3d", "z")]
)
def test_a_sheet_without_a_channel_is_refused_by_its_name(study, kind, missing):
    channels = {"x": "control", "y": "drive", "z": "height", "color": "height"}
    del channels[missing]
    with pytest.raises(ValueError, match=f"names none for `{missing}`"):
        _axes(study, kind, channels)


def test_an_array_over_one_dimension_is_refused(study):
    """A sheet needs both of its parameters."""
    with pytest.raises(ValueError, match="same two parameters"):
        _axes(study, "cartesian", {"x": "control", "y": "drive", "color": "height"}, sel={"control": 1.0})

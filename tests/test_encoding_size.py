"""A scatter's ``size`` channel sets the diameter of each mark in proportion to a named quantity, as Stefanovski2019 Figs. 4 and 10 draw a region by its degree.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.script import render
from tvbo.specify.sources.array_transforms import TRANSFORMS

DEGREE = np.array([1.0, 2.0, 4.0, 0.0])
PART = ["left", "right"]


def write(root, ds, name="graph"):
    """*ds* as the container of the analysis *name*."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=root)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, name), engine="h5netcdf")


def render_panel(root, *layers, kind="cartesian", **slots):
    """The axes of a figure whose one panel holds *layers*."""
    panel = P.Panel(panel_key="a", kind=kind, layers=list(layers), **slots)
    return render(P.Figure(name="c", layout="a", panels={"a": panel}), str(root), str(root / "out.png")).axes[0]


@pytest.fixture
def study(tmp_path):
    height = np.array([[0.0, 1.0, np.nan, np.nan], [np.nan, np.nan, 2.0, 3.0]])
    ds = xr.Dataset(
        {
            "height": (("part", "node"), height),
            "degree": ("node", DEGREE),
            "signed": ("node", DEGREE - 1),
            "strength": (("part", "node"), np.outer([1.0, 2.0], DEGREE)),
            "below": ("node", DEGREE - 10),
            "none": ("node", 0 * DEGREE),
            "along": ("node", [0.0, 1.0, 2.0, 3.0]),
        },
        coords={"node": [10, 11, 12, 13], "part": PART},
    )
    write(tmp_path, ds)
    return tmp_path


def _areas(study, encoding, mark="scatter", part="left", opts=None):
    style = P.Style(opts={k: P.Argument(name=k, value=v) for k, v in (opts or {}).items()})
    used = P.DataRef(analysis="graph", output="height", sel={"part": part} if part else None)
    ax = render_panel(study, P.Layer(used=used, mark=mark, encoding=encoding, style=style))
    return [c.get_sizes() for c in ax.collections]


@pytest.mark.parametrize("shaded", [{}, {"color": "degree"}])
def test_the_diameter_is_proportional_and_s_is_the_largest_mark(study, shaded):
    """Half the largest value is half its diameter, a quarter of its area; zero draws no mark. A colour is a channel of its own."""
    (areas,) = _areas(study, {"x": "node", "size": "degree", **shaded}, opts={"s": 64.0})
    assert areas == pytest.approx([4.0, 16.0, 64.0, 0.0])


def test_the_scale_is_the_whole_quantity_s_where_a_layer_shows_a_part(study):
    """The left part holds half the values of the right one, so its largest mark has half the diameter."""
    left, right = (_areas(study, {"x": "node", "size": "strength"}, part=p, opts={"s": 64.0})[0] for p in PART)
    assert (left.max(), right.max()) == pytest.approx((16.0, 64.0))


@pytest.mark.parametrize("place", ["layer", "reference"])
def test_the_scale_is_the_stored_quantity_s_where_a_transform_cuts_the_array(study, monkeypatch, place):
    """A transform that keeps the two smallest regions, as an array of its own, leaves their marks as small as in the whole network."""
    monkeypatch.setitem(
        TRANSFORMS, "first_two", lambda da: xr.DataArray(da.values[..., :2], coords={"node": [10, 11]}, dims=da.dims)
    )
    used = {"analysis": "graph", "output": "along"}
    layer = P.Layer(
        used=P.DataRef(**used, **({"transform": "first_two"} if place == "reference" else {})),
        mark="scatter",
        encoding={"x": "node", "size": "degree"},
        style=P.Style(opts={"s": P.Argument(name="s", value=64.0)}),
        **({"transform": "first_two"} if place == "layer" else {}),
    )
    assert render_panel(study, layer).collections[0].get_sizes() == pytest.approx([4.0, 16.0])


def test_a_quantity_stored_on_a_prefixed_axis_reaches_its_points(tmp_path):
    """A saved result prefixes an axis with its variable's name where two variables carry it at different lengths."""
    ds = xr.Dataset(
        {
            "height": ("height__node", [1.0, 2.0, 3.0]),
            "degree": ("degree__node", [1.0, 2.0, 4.0]),
            "short": ("short__node", [1.0]),
        },
        coords={"height__node": [0, 1, 2], "degree__node": [0, 1, 2], "short__node": [0]},
    )
    write(tmp_path, ds)
    (areas,) = _areas(tmp_path, {"x": "node", "size": "degree"}, part=None, opts={"s": 16.0})
    assert areas == pytest.approx([1.0, 4.0, 16.0])


def test_the_sizes_are_the_stored_values_where_an_axis_shows_them_converted(tmp_path):
    """An axis in another unit moves the marks and leaves their size."""
    write(tmp_path, xr.Dataset({"height": ("node", DEGREE)}, coords={"node": [0, 1, 2, 3], "degree": ("node", DEGREE)}))
    (areas,) = _areas(
        tmp_path, {"x": "degree", "size": "degree", "display": {"x": {"factor": 10}}}, part=None, opts={"s": 64.0}
    )
    assert areas == pytest.approx([4.0, 16.0, 64.0, 0.0])


def test_over_two_dimensions_a_size_is_matched_by_label(tmp_path):
    """A quantity stored in the other axis order, or along one axis alone, reaches the point it belongs to."""
    weight = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    ds = xr.Dataset(
        {"height": (("a", "b"), weight), "turned": (("b", "a"), weight.T), "along": ("b", [1.0, 2.0, 4.0])},
        coords={"a": [0, 1], "b": [0, 1, 2]},
    )
    write(tmp_path, ds)
    channels = {"x": "b", "y": "a"}
    (turned,) = _areas(tmp_path, {**channels, "size": "turned"}, part=None, opts={"s": 25.0})
    assert turned == pytest.approx(weight.ravel() ** 2)
    (along,) = _areas(tmp_path, {**channels, "size": "along"}, part=None, opts={"s": 16.0})
    assert along == pytest.approx([1.0, 4.0, 16.0] * 2)


def test_a_component_of_a_coordinate_sizes_the_marks(tmp_path):
    """`size` takes the names every other channel takes, here one state variable beside another."""
    write(
        tmp_path,
        xr.Dataset(
            {"s": (("var", "node"), [[5.0, 6.0, 7.0], [1.0, 2.0, 4.0]])}, coords={"var": ["E", "x"], "node": [0, 1, 2]}
        ),
    )
    layer = P.Layer(
        used=P.DataRef(analysis="graph", output="s", sel={"var": "E"}),
        mark="scatter",
        encoding={"x": "node", "size": "x"},
        style=P.Style(opts={"s": P.Argument(name="s", value=16.0)}),
    )
    ax = render_panel(tmp_path, layer)
    assert ax.collections[0].get_sizes() == pytest.approx([1.0, 4.0, 16.0])


def test_a_quantity_that_is_zero_everywhere_draws_no_mark(study):
    (areas,) = _areas(study, {"x": "node", "size": "none"}, opts={"s": 64.0})
    assert areas == pytest.approx(np.zeros(4))


def test_without_s_the_largest_mark_has_the_theme_size(study):
    """The style's own marker size stands for the largest value."""
    (sized,) = _areas(study, {"x": "node", "size": "degree"})
    (plain,) = _areas(study, {"x": "node"})
    assert sized.max() == pytest.approx(plain[0])


@pytest.mark.parametrize("quantity", ["signed", "below"])
def test_a_negative_size_is_refused(study, quantity):
    """Also where no value is positive, so the largest one is negative too."""
    with pytest.raises(ValueError, match="`size`"):
        _areas(study, {"x": "node", "size": quantity})


def test_in_depth_the_points_may_be_components_of_the_array(tmp_path):
    """The three axes each name one state variable, and a mark is a node."""
    states = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]]
    coords = {"var": ["E", "I", "u"], "node": [0, 1, 2]}
    write(tmp_path, xr.Dataset({"s": (("var", "node"), states), "degree": ("node", [1.0, 2.0, 4.0])}, coords=coords))
    layer = P.Layer(
        used=P.DataRef(analysis="graph", output="s"),
        mark="scatter",
        encoding={"x": "E", "y": "I", "z": "u", "size": "degree"},
        style=P.Style(opts={"s": P.Argument(name="s", value=16.0)}),
    )
    areas = render_panel(tmp_path, layer, kind="line3d").collections[0].get_sizes()
    assert sorted(areas) == pytest.approx([1.0, 4.0, 16.0])


def test_a_region_without_a_value_draws_no_mark_in_a_cloud_of_its_own(tmp_path):
    """A cloud per region holds one mark, and the figure is drawn where that mark has no size."""
    ds = xr.Dataset({"height": ("node", [1.0, 2.0, 3.0]), "degree": ("node", [1.0, np.nan, 4.0])}, coords={"node": [0, 1, 2]})
    write(tmp_path, ds)
    areas = _areas(tmp_path, {"x": "node", "size": "degree", "color": "node"}, part=None, opts={"s": 16.0})
    assert np.concatenate(areas) == pytest.approx([1.0, 0.0, 16.0])


def test_a_layer_without_points_is_refused(study):
    with pytest.raises(ValueError, match="`size`"):
        _areas(study, {"x": "node", "size": "degree"}, mark="line")


@pytest.mark.parametrize("kind", ["cartesian", "line3d"])
@pytest.mark.parametrize("color", [None, "degree"])
def test_the_key_shows_every_layer_at_one_size_in_its_own_colour(study, kind, color):
    """A legend entry names a colour, so the size of a layer's marks does not reach it."""
    channels = {
        "x": "node",
        "size": "degree",
        **({"color": color} if color else {}),
        **({"y": "node", "z": "degree"} if kind == "line3d" else {}),
    }
    layers = [
        P.Layer(used=P.DataRef(analysis="graph", output="height", sel={"part": p}), mark="scatter", encoding=channels, label=p)
        for p in PART
    ]
    ax = render_panel(study, *layers, kind=kind, legend=True, colorbar={"show": bool(color)})
    keyed = ax.get_legend()
    assert [t.get_text() for t in keyed.get_texts()] == PART
    assert len({float(h.get_sizes()[0]) for h in keyed.legend_handles}) == 1
    if not color:
        assert [tuple(h.get_facecolor()[0, :3]) for h in keyed.legend_handles] == [
            tuple(c.get_facecolor()[0, :3]) for c in ax.collections if len(c.get_offsets())
        ]

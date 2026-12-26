"""A `mark: arrow` layer on a surface panel draws a vector field over the painted map: one 3-D vector per vertex, placed on the vertices by label and handed to bsplot as one arrow per vertex.

The painted layer and its colour limits are the other layer's alone; the arrows take the colour, size, width and head their style states and the theme's ink otherwise; a vertex the layer holds no vector for gets none, and the split of `shading: smooth` adds vertices that get none either. A mesh without named vertices, a second arrow layer, a style key an arrow does not take and a layer that is not one 3-D vector per node are refused.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from tvbo.report.figures import surfaces
from tvbo.report.figures.layers import _resolve_layer
from tvbo.report.figures.surfaces import surface_panel
from tvbo.report.figures.theme import resolve_color

_SQUARE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
_FACES = np.array([[0, 1, 2], [1, 3, 2]])
_LABELS = [f"r{i}" for i in range(4)]


def _mesh(tmp_path: Path) -> str:
    path = tmp_path / "mesh.h5"
    if path.exists():  # a test drawing twice reads the one mesh
        return str(path)
    xr.Dataset(
        {
            "vertices": xr.DataArray(_SQUARE, dims=("node", "axis"), coords={"node": _LABELS, "axis": ["x", "y", "z"]}),
            "faces": xr.DataArray(_FACES, dims=("face", "corner")),
        }
    ).to_netcdf(path, engine="h5netcdf")
    return str(path)


def _values(tmp_path: Path) -> dict:
    path = tmp_path / "values.h5"
    xr.Dataset({"v": xr.DataArray([1.0, 2.0, 3.0, 4.0], dims="node", coords={"node": _LABELS})}).to_netcdf(
        path, engine="h5netcdf"
    )
    return {"container": str(path), "output": "v", "mark": "line", "style": {}}


def _arrows(tmp_path: Path, vectors: dict, style=None, name="flow") -> dict:
    path = tmp_path / f"{name}.h5"
    array = xr.DataArray(list(vectors.values()), dims=("node", "axis"), coords={"node": list(vectors)})
    xr.Dataset({name: array}).to_netcdf(path, engine="h5netcdf")
    return {"container": str(path), "output": name, "mark": "arrow", "style": style or {}}


def _draw(tmp_path: Path, layers: list, mesh=True, **opts):
    ctx = {
        "layers": layers,
        "opts": {**({"mesh_result": _mesh(tmp_path)} if mesh else {"mesh": "unused"}), **opts},
        "key": "a",
        "base_dir": str(tmp_path),
    }
    fig, ax = plt.subplots(figsize=(3, 3), dpi=100)
    surface_panel(fig, ax, ctx)


@pytest.fixture
def drawn(monkeypatch):
    """The keyword arguments of every plot_surf call, captured instead of rendered."""
    import bsplot as backend

    calls = []
    monkeypatch.setattr(backend, "plot_surf", lambda **kw: calls.append(kw))
    yield calls
    plt.close("all")


def test_each_vector_lands_on_the_vertex_of_its_label_beside_the_painted_values(tmp_path, drawn):
    """Stored in another order than the mesh's and missing r2, the vectors are placed by label, r2 gets NaN, and the painted layer and its limits are the value layer's."""
    _draw(
        tmp_path, [_arrows(tmp_path, {"r3": [0.0, 1.0, 0.0], "r0": [1.0, 0.0, 0.0], "r1": [0.5, 0.5, 0.0]}), _values(tmp_path)]
    )
    (call,) = drawn
    np.testing.assert_array_equal(call["arrows"][[0, 1, 3]], [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 1.0, 0.0]])
    assert np.isnan(call["arrows"][2]).all()
    assert call["overlay"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert (call["vmin"], call["vmax"]) == (-4.0, 4.0)


def test_the_style_sets_colour_size_width_and_head_and_the_ink_is_the_default_colour(tmp_path, drawn):
    vectors = {label: [1.0, 0.0, 0.0] for label in _LABELS}
    values = _values(tmp_path)
    _draw(tmp_path, [values, _arrows(tmp_path, vectors, {"color": "#ff0000", "size": 0.1, "width": 0.8, "head": 4})])
    _draw(tmp_path, [values, _arrows(tmp_path, vectors, name="plain")])
    styled, plain = drawn
    assert (styled["arrow_colours"], styled["arrow_size"], styled["arrow_width"], styled["arrow_head"]) == (
        "#ff0000",
        0.1,
        0.8,
        4.0,
    )
    assert plain["arrow_colours"] == resolve_color("ink")
    assert not {"arrow_size", "arrow_width", "arrow_head"} & set(plain)


def test_the_vertices_smooth_shading_adds_carry_no_arrow(tmp_path, drawn):
    _draw(tmp_path, [_values(tmp_path), _arrows(tmp_path, {label: [1.0, 0.0, 0.0] for label in _LABELS})], shading="smooth")
    (call,) = drawn
    assert len(call["arrows"]) == len(call["vertices"]) > 4
    np.testing.assert_array_equal(call["arrows"][:4], np.tile([1.0, 0.0, 0.0], (4, 1)))
    assert np.isnan(call["arrows"][4:]).all()


def test_a_panel_without_an_arrow_layer_draws_no_arrows(tmp_path, drawn):
    _draw(tmp_path, [_values(tmp_path)])
    assert "arrows" not in drawn[0]


@pytest.mark.parametrize(
    "case, message",
    [
        ("two", "one vector field"),
        ("style", "does not take"),
        ("shape", "3-D vector per node"),
        ("stranger", "name no vertex"),
    ],
)
def test_arrow_layers_that_cannot_be_drawn_as_stated_are_refused(tmp_path, drawn, case, message):
    vectors = {label: [1.0, 0.0, 0.0] for label in _LABELS}
    layers = {
        "two": lambda: [_arrows(tmp_path, vectors), _arrows(tmp_path, vectors, name="again")],
        "style": lambda: [_arrows(tmp_path, vectors, {"alpha": 0.5})],
        "shape": lambda: [_arrows(tmp_path, {label: [1.0, 0.0] for label in _LABELS})],
        "stranger": lambda: [_arrows(tmp_path, {**vectors, "elsewhere": [1.0, 0.0, 0.0]})],
    }[case]()
    with pytest.raises(ValueError, match=message):
        _draw(tmp_path, [_values(tmp_path), *layers])


def test_an_arrow_layer_on_a_mesh_without_named_vertices_is_refused(tmp_path, monkeypatch, drawn):
    monkeypatch.setattr(surfaces, "_surface_mesh", lambda ctx: (_SQUARE, _FACES))
    with pytest.raises(ValueError, match="by label"):
        _draw(tmp_path, [_arrows(tmp_path, {label: [1.0, 0.0, 0.0] for label in _LABELS})], mesh=False, color="#cccccc")


@pytest.mark.parametrize("slots", [{"label": "flow"}, {"style": {"colormap": "viridis"}}, {"encoding": {"color": "axis"}}])
def test_an_arrow_layer_stating_what_an_arrow_does_not_draw_is_refused(tmp_path, slots):
    """A label, a colormap or a colour encoding on an arrow layer would be dropped, since all its arrows take the one `style.color`, so the layer is refused."""
    from tvbo.specify import datamodel as dm

    layer = dm.Layer(mark="arrow", used=dm.DataRef(iri="exp-1", output="gradient"), **slots)
    with pytest.raises(ValueError, match="would be dropped"):
        _resolve_layer(layer, "surface", tmp_path)

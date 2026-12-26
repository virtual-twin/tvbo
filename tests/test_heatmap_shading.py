"""A heatmap layer's declared `shading`: each cell in its own colour, or the colours blended between cell centres, as a paper smooths a sampled landscape.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import QuadMesh

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.script import render, render_code


@pytest.fixture
def study(tmp_path):
    """A study holding one 5 x 4 landscape over two swept parameters."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds = xr.Dataset(
        {"loss": (("w", "G"), np.arange(20.0).reshape(5, 4))}, coords={"w": np.linspace(0, 1, 5), "G": np.linspace(0, 1, 4)}
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "landscape"), engine="h5netcdf")
    return tmp_path


def _layer(**slots):
    return P.Layer(used=P.DataRef(analysis="landscape", output="loss"), encoding={"x": "G", "y": "w"}, **slots)


def _figure(*layers, kind="heatmap"):
    return P.Figure(name="s", layout="a", panels={"a": P.Panel(panel_key="a", kind=kind, layers=list(layers))})


def _mesh(study, layer):
    fig = render(_figure(layer), str(study), str(study / "out.png"))
    (mesh,) = [c for c in fig.axes[0].collections if isinstance(c, QuadMesh)]
    return mesh


@pytest.mark.parametrize("shading", ["gouraud", "nearest"])
def test_the_declared_shading_draws_the_mesh(study, shading):
    """The mesh is drawn with the declared shading; `nearest` places one cell on each value, `gouraud` blends between them."""
    mesh = _mesh(study, _layer(shading=shading))
    assert mesh._shading == ("gouraud" if shading == "gouraud" else "flat")
    assert np.asarray(mesh.get_array()).size == 20


def test_unset_the_cells_are_drawn_flat(study):
    """Without a declaration each cell is one colour, as before."""
    assert _mesh(study, _layer())._shading == "flat"


@pytest.mark.parametrize(
    ("layer", "match"),
    [
        (lambda: _layer(shading="gouraud", outline=P.Outline()), "outline"),
        (lambda: _layer(shading="gouraud", triangle="lower"), "triangle"),
    ],
)
def test_shading_beside_cells_it_cannot_show_is_refused(study, layer, match):
    """An outline traces cells a blended field does not show, and a triangle's masked half has no values to blend toward."""
    figure = _figure(layer())
    with pytest.raises(ValueError, match=match):
        render_code(figure, str(study))


def test_shading_on_a_mark_that_paints_no_cells_is_refused(study):
    """A line has no cells to shade."""
    layer = P.Layer(
        used=P.DataRef(analysis="landscape", output="loss", sel={"w": P.Argument(name="w", value=0.0)}),
        mark="line",
        encoding={"x": "G"},
        shading="gouraud",
    )
    with pytest.raises(ValueError, match="`shading`"):
        render_code(_figure(layer, kind="cartesian"), str(study))

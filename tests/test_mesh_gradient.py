"""The curated ``tvbo:functions/MeshGradient``: the gradient of a node field on a triangulated mesh, one vector per vertex in the surface's tangent plane, on geometry whose answer is known.

A linear field has one gradient everywhere, which every face and so every vertex mean must return exactly, on a jittered planar grid and on the same grid tilted in space; on a sphere the gradient of the height is the tangential part of the vertical, which the vertex means approach and lie in the tangent plane of exactly. Values meet vertices by label, a vertex the values miss is left out of the faces around it, and inputs that cannot be paired are refused by name.
"""

import numpy as np
import pytest
import xarray as xr

from tvbo.run.analysis.container import container_path
from tvbo.run.analysis.execute import run_analysis
from tvbo.specify.datamodel import Analysis

from .test_curated_statistics import _curated


def _labels(n: int) -> list[str]:
    return [f"n{i}" for i in range(n)]


def _vertices(positions) -> xr.DataArray:
    return xr.DataArray(positions, dims=("node", "axis"), coords={"node": _labels(len(positions)), "axis": ["x", "y", "z"]})


def _values(values, labels=None) -> xr.DataArray:
    return xr.DataArray(values, dims="node", coords={"node": labels or _labels(len(values))})


def _gradient(positions, faces, values, labels=None) -> np.ndarray:
    return _curated("MeshGradient")(_vertices(positions), faces, _values(values, labels))["gradient"].values


def _jittered_grid(nx: int = 7, ny: int = 6):
    """An *nx* by *ny* grid of unit cells in the xy plane, interior vertices moved by up to a fifth of a cell, each cell cut into two triangles wound toward +z."""
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    corner = (i[:-1, :-1] * ny + j[:-1, :-1]).ravel()
    faces = np.r_[np.c_[corner, corner + ny, corner + ny + 1], np.c_[corner, corner + ny + 1, corner + 1]]
    positions = np.c_[i.ravel(), j.ravel(), np.zeros(nx * ny)].astype(float)
    interior = (positions[:, :2] > 0).all(axis=1) & (positions[:, :2] < [nx - 1, ny - 1]).all(axis=1)
    positions[interior, :2] += np.random.default_rng(0).uniform(-0.2, 0.2, (interior.sum(), 2))
    return positions, faces


def _rotation() -> np.ndarray:
    """A fixed proper rotation that tilts the xy plane out of every coordinate plane."""
    q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


@pytest.mark.parametrize("tilted", [False, True])
def test_a_linear_field_has_its_own_gradient_at_every_vertex(tilted):
    """The field a . p on a plane has the gradient a less its normal part, on every face and so at every vertex, whatever the triangles' shapes."""
    positions, faces = _jittered_grid()
    rotation = _rotation() if tilted else np.eye(3)
    positions = positions @ rotation.T
    slope = np.array([0.7, -1.3, 2.0])
    normal = rotation @ [0.0, 0.0, 1.0]
    np.testing.assert_allclose(
        _gradient(positions, faces, positions @ slope),
        np.tile(slope - (slope @ normal) * normal, (len(positions), 1)),
        rtol=0,
        atol=1e-12,
    )


def test_on_a_sphere_the_gradient_of_the_height_is_the_tangential_vertical(icosphere):
    """On the unit sphere grad z = e_z - z n: each vertex vector lies in the tangent plane of the vertex normal exactly and points along that vector to within the mesh's resolution."""
    positions, faces = icosphere(3)
    gradient = _gradient(positions, faces, positions[:, 2])
    unit = positions / np.linalg.norm(positions, axis=1, keepdims=True)
    exact = np.array([0.0, 0.0, 1.0]) - unit[:, 2:] * unit
    away = np.linalg.norm(exact, axis=1) > 0.2  # the poles, where the exact gradient vanishes, have no direction to match
    g, e = gradient[away], exact[away]
    cosine = np.einsum("vd,vd->v", g, e) / (np.linalg.norm(g, axis=1) * np.linalg.norm(e, axis=1))
    assert np.abs(np.einsum("vd,vd->v", gradient, unit)).max() < 0.02
    assert cosine.min() > 0.99


def test_values_meet_the_vertices_by_label():
    positions, faces = _jittered_grid()
    field = positions[:, 0] ** 2 - positions[:, 1]
    order = np.random.default_rng(2).permutation(len(field))
    np.testing.assert_array_equal(
        _gradient(positions, faces, field[order], [_labels(len(field))[k] for k in order]), _gradient(positions, faces, field)
    )


def test_a_vertex_without_a_value_is_left_out_of_the_faces_around_it():
    """The faces at the missing vertex drop out of every mean they touched, the vertex itself is left with none and gets NaN, and a vertex none of whose faces it touches keeps its gradient."""
    positions, faces = _jittered_grid()
    field = np.sin(positions[:, 0]) * positions[:, 1]
    labels = _labels(len(field))
    missing = 20
    keep = np.arange(len(field)) != missing
    partial = _gradient(positions, faces, field[keep], [labels[k] for k in np.flatnonzero(keep)])
    whole = _gradient(positions, faces, field)
    touched = np.unique(faces[(faces == missing).any(axis=1)])
    assert np.isnan(partial[missing]).all()
    assert np.isfinite(np.delete(partial, missing, axis=0)).all()
    untouched = np.setdiff1d(np.arange(len(field)), touched)
    np.testing.assert_array_equal(partial[untouched], whole[untouched])


@pytest.mark.parametrize(
    "case, message",
    [
        ("unlabelled", "labelled on `node`"),
        ("flat", r"shape \(n, 3\)"),
        ("faces", "triangles"),
        ("no_faces", "triangles"),
        ("stranger", "no vertex has"),
        ("two_dims", "one number per node"),
        ("degenerate", "enclose no area"),
    ],
)
def test_inputs_that_cannot_be_paired_are_refused(case, message):
    positions, faces = _jittered_grid()
    vertices, values = _vertices(positions), _values(positions[:, 0])
    if case == "unlabelled":
        values = xr.DataArray(positions[:, 0])
    elif case == "flat":
        vertices = vertices.isel(axis=[0, 1])
    elif case == "faces":
        faces = faces[:, :2]
    elif case == "no_faces":
        faces = faces[:0]
    elif case == "stranger":
        values = _values(positions[:, 0], [*_labels(len(positions) - 1), "elsewhere"])
    elif case == "two_dims":
        values = values.expand_dims(trial=[0])
    elif case == "degenerate":
        faces = np.r_[faces, [[0, 0, 1]]]
    with pytest.raises(ValueError, match=message):
        _curated("MeshGradient")(vertices, faces, values)


def test_it_runs_as_a_study_analysis_and_stores_the_gradient_on_the_vertices(tmp_path):
    """Named by ``iri`` and run on seeded containers, a mesh result and a field result, it stores ``observation__gradient`` on node and axis, the vertices' labels kept."""
    positions, faces = _jittered_grid()
    mesh = container_path("mesh", tmp_path)
    mesh.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"observation__vertices": _vertices(positions), "observation__faces": (("face", "corner"), faces)}).to_netcdf(
        mesh, engine="h5netcdf"
    )
    xr.Dataset({"observation__field": _values(positions @ [1.0, 2.0, 0.0])}).to_netcdf(
        container_path("field", tmp_path), engine="h5netcdf"
    )
    analysis = Analysis(
        name="field_gradient",
        iri="tvbo:functions/MeshGradient",
        arguments={
            "vertices": {"used": {"analysis": "mesh", "output": "vertices"}},
            "faces": {"used": {"analysis": "mesh", "output": "faces"}},
            "values": {"used": {"analysis": "field", "output": "field"}},
        },
    )
    run_analysis(analysis, tmp_path)
    with xr.open_dataset(container_path("field_gradient", tmp_path), engine="h5netcdf") as stored:
        gradient = stored["observation__gradient"]
        assert gradient.dims == ("node", "axis")
        assert [str(n) for n in gradient["node"].values] == _labels(len(positions))
        np.testing.assert_allclose(gradient.values, np.tile([1.0, 2.0, 0.0], (len(positions), 1)), rtol=0, atol=1e-12)

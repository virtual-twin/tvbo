"""A glass brain drawn in a paper's outline ink and weight, and the regions below its scale set apart in their own colour.

Self-contained: a two-region synthetic atlas and container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba
from matplotlib.patches import PathPatch

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.script import render


def _write_distances(root, seed, target):
    """Write the value of each region into the container the panel reads."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=root)
    results.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"distance": ("region", [seed, target])}, coords={"region": ["seed", "target"]}).to_netcdf(
        analysis_container_path(results, "distances"), engine="h5netcdf"
    )


@pytest.fixture
def study(tmp_path):
    """A two-region atlas in MNI millimetres and a value per region, `seed` far below `target`."""
    import nibabel as nib
    import yaml

    seg = np.zeros((20, 24, 20), dtype=np.int16)
    seg[3:9, 6:18, 6:14] = 1
    seg[11:17, 6:18, 6:14] = 2
    affine = np.diag([8.0, 8.0, 8.0, 1.0])
    affine[:3, 3] = [-80.0, -110.0, -60.0]
    nib.save(nib.Nifti1Image(seg, affine), str(tmp_path / "atlas-two_dseg.nii.gz"))
    entities = {"seed": {"originalLookupLabel": 1}, "target": {"originalLookupLabel": 2}}
    (tmp_path / "atlas-two_dseg.yaml").write_text(yaml.safe_dump({"terminology": {"entities": entities}}))

    _write_distances(tmp_path, 0.5, 2.0)
    return tmp_path


def _axes(study, **volume):
    layer = P.Layer(used=P.DataRef(analysis="distances", output="distance"))
    panel = P.Panel(
        panel_key="a",
        kind="volume",
        layers=[layer],
        volume=P.Volume(atlas="atlas-two_dseg.yaml", view="coronal", vmin=1.0, vmax=2.0, **volume),
    )
    return render(P.Figure(name="v", layout="a", panels={"a": panel}), str(study), str(study / "out.png")).axes[0]


def _outline(ax):
    return [p for p in ax.patches if isinstance(p, PathPatch)]


def test_a_declared_ink_colours_every_stroke(study):
    """Every stroke of the brain outline is drawn in the declared colour."""
    assert {to_rgba(p.get_edgecolor()) for p in _outline(_axes(study, outline_color="#123456"))} == {to_rgba("#123456")}


def test_a_declared_weight_is_the_rim_and_the_finer_strokes_follow(study):
    """The heaviest stroke takes the declared weight, and every stroke keeps its colour and its proportion to the heaviest."""
    own, scaled = _outline(_axes(study)), _outline(_axes(study, outline_width=0.4))
    rim = max(p.get_linewidth() for p in own)
    assert [p.get_linewidth() for p in scaled] == pytest.approx([p.get_linewidth() * 0.4 / rim for p in own])
    assert [p.get_edgecolor() for p in scaled] == [p.get_edgecolor() for p in own]


def test_an_undeclared_outline_sets_the_main_lines_apart_from_the_minor_gyri(study):
    """Unset, the rim is black and heaviest, the sulci are black and fine, and the minor gyri are grey."""
    weights = {}
    for p in _outline(_axes(study)):
        weights.setdefault(to_rgba(p.get_edgecolor()), set()).add(round(p.get_linewidth(), 2))
    black, grey = weights.pop(to_rgba("black")), weights.pop(to_rgba("#a6a6a6"))
    assert not weights
    assert min(black) < max(grey) < max(black)


def test_the_rim_is_not_cut_at_the_edge_of_the_axes(study):
    """The axes end at the middle of the rim, so a clipped rim would lose its outer half there."""
    assert not any(p.get_clip_on() for p in _outline(_axes(study)))


def _colour_at(ax, x, z):
    """The colour of the topmost image of *ax* that covers the point, as drawn."""
    for image in reversed(ax.images):
        left, right, bottom, top = image.get_extent()
        data = image.get_array()
        row = round((z - bottom) / (top - bottom) * (data.shape[0] - 1))
        column = round((x - left) / (right - left) * (data.shape[1] - 1))
        if 0 <= row < data.shape[0] and 0 <= column < data.shape[1]:
            colour = image.to_rgba(data)[row, column]
            if colour[3] > 0:
                return colour
    return None


@pytest.fixture(params=["behind", "at zero", "tilted"])
def covered(request, study):
    """The study with `seed` wholly behind `target` along the view, plainly, at the value 0, or in a segmentation tilted against the world axes."""
    import nibabel as nib

    path = str(study / "atlas-two_dseg.nii.gz")
    affine = nib.load(path).affine
    seg = np.zeros((20, 24, 20), dtype=np.int16)
    seg[3:17, 6:12, 4:16] = 2
    seg[7:13, 14:18, 7:13] = 1
    if request.param == "tilted":
        angle = np.deg2rad(15.0)
        turn = np.eye(4)
        turn[1:3, 1:3] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        affine = turn @ affine
    nib.save(nib.Nifti1Image(seg, affine), path)
    if request.param == "at zero":
        _write_distances(study, 0.0, 2.0)
    centre = nib.affines.apply_affine(affine, [9.5, 15.5, 9.5])
    beside = nib.affines.apply_affine(affine, [4.0, 8.5, 9.5])
    return study, (centre[0], centre[2]), (beside[0], beside[2])


@pytest.mark.parametrize("projection", ["absmax", "max", "mean"])
def test_a_region_below_the_scale_is_drawn_in_front(covered, projection):
    """The region below `vmin` takes the declared colour over its whole outline though another region covers it, the other keeps its own, and the limits of the axes stay those of the panel without it."""
    study, seed, target = covered
    drawn, plain = (_axes(study, intensity_projection=projection, **volume) for volume in ({"under_color": "#c02020"}, {}))
    assert _colour_at(drawn, *seed) == pytest.approx(to_rgba("#c02020"))
    assert _colour_at(drawn, *target) == pytest.approx(_colour_at(plain, *target))
    assert (drawn.get_xlim(), drawn.get_ylim()) == (plain.get_xlim(), plain.get_ylim())


def test_the_layer_on_top_lies_on_the_same_voxels(study):
    """Bsplot fits an image to the voxels it holds, so a layer of the low region alone would be shifted against the map."""
    below, above = _axes(study, under_color="#c02020").images
    assert above.get_extent() == below.get_extent()
    assert above.get_array().shape == below.get_array().shape


@pytest.mark.parametrize("colour", ["none", "#c0202080"])
def test_a_translucent_under_colour_lies_on_the_page(study, colour):
    """The map leaves a region below the scale unpainted, so the declared colour is not mixed with the scale's lowest one."""
    below, above = _axes(study, under_color=colour).images
    assert below.cmap.get_under()[3] == 0
    assert above.cmap(1.0) == pytest.approx(to_rgba(colour))


def test_an_undeclared_under_colour_draws_no_second_image(study):
    """Unset, a region below the scale keeps the scale's lowest colour."""
    (image,) = _axes(study).images
    assert image.cmap.get_under() == pytest.approx(image.cmap(0.0))
